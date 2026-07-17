"""Hippocampus: long-term associative memory.

Each memory is a node carrying an embedding (for fuzzy/semantic recall) plus
typed, weighted edges to other nodes (for relational/spreading-activation
recall that vector search alone can't give). The design choices below map onto
real hippocampal mechanisms -- see ARCHITECTURE.md for the reasoning:

  * Edges are created only for the top-k most similar existing nodes above a
    threshold, never all-pairs. Everything has *some* cosine similarity to
    everything else, so linking on any similarity yields a fully-connected
    noise graph.
  * Edge weights follow a Hebbian rule: they strengthen when two nodes are
    retrieved together ("fire together, wire together"), decay when unused, and
    are pruned below a floor. One-time correlation is not enough.
  * Consolidation is a batch pass (not run live): clusters of near-duplicate
    episodic nodes are compressed into a single schema node with a count. This
    keeps routine, repeated experience from growing the graph without bound,
    mirroring Complementary Learning Systems theory.

Vector search here is a simple normalized-embedding matrix scan -- fine at this
scale, swappable for FAISS/Kuzu later without touching callers.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

import networkx as nx
import numpy as np

from .embeddings import Embedder, HashEmbedder, _normalize, _tokenize

# Provenance tags. The PFC's confidence scoring consumes these: a fact read once
# from an untrusted source must never carry the same weight as direct
# experience or something the user stated. (Relevant once the DMN can read
# external sources -- see the deferred/sensitive section in ARCHITECTURE.md.)
PROV_EXPERIENCE = "experience"
PROV_USER = "user"
PROV_TRUSTED = "trusted_source"
PROV_UNTRUSTED = "untrusted_source"


@dataclass
class RecognitionSignal:
    """A 'this is like before' match: the current cue strongly resembles a
    stored memory. Pattern completion (CA3) -- the complement to the pattern
    separation the dentate gyrus does at write time."""

    resembles: "MemoryNode"
    similarity: float   # raw cosine to the current cue
    familiarity: float  # similarity scaled by how established the pattern is


@dataclass
class MemoryNode:
    id: str
    content: str
    embedding: np.ndarray
    provenance: str = PROV_EXPERIENCE
    created_at: float = 0.0
    last_access: float = 0.0
    access_count: int = 0
    salience: float = 1.0
    # Emotional charge in [-1, 1]. Sign = valence (bad/good); magnitude =
    # arousal. Arousal is what the amygdala uses to modulate consolidation:
    # emotionally charged memories are laid down stronger and resist forgetting
    # (the "flashbulb memory" effect), and get a small pull toward recall.
    valence: float = 0.0
    # Base-level retention / availability of the trace itself, distinct from how
    # well it matches a given cue. Rehearsed (strengthened) each time it's
    # recalled -- the testing effect -- and decayed over time by forgetting.
    # Falls below `dormant_floor` -> the memory still exists but can no longer
    # be recalled (mirrors "savings": easier to relearn than to learn fresh).
    strength: float = 1.0
    # How many episodes this node represents. 1 for a raw episode; grows when
    # consolidation collapses near-duplicates into a schema.
    schema_count: int = 1
    meta: dict = field(default_factory=dict)


class Hippocampus:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        *,
        sim_threshold: float = 0.25,
        top_k_links: int = 5,
        hebbian_increment: float = 0.15,
        max_weight: float = 5.0,
        decay_rate: float = 0.10,
        prune_floor: float = 0.05,
        schema_sim_threshold: float = 0.95,
        # --- retrieval realism (how recall is ranked) ---------------------
        # Recall is NOT pure cue-match. Final score blends similarity with how
        # *available* the trace is (recency + frequency + strength), how
        # emotionally charged it is, and what it's *associated* with. These
        # weights are additive boosts on top of similarity, kept modest so a
        # strongly-cued memory usually still wins -- but a recent, emotional, or
        # associated one can jump the queue, the way it does for a person.
        recency_halflife: float = 3600.0,
        activation_weight: float = 0.30,
        emotion_weight: float = 0.20,
        assoc_weight: float = 0.25,
        # Hybrid retrieval: blend a lexical (shared-word) score with the dense
        # embedding score. Dense search captures meaning but blurs exact tokens
        # like names/IDs; the lexical term restores those. 0.0 = pure dense.
        lexical_weight: float = 0.0,
        # --- forgetting (applied by decay(), brainstem-scheduled) ---------
        node_decay_rate: float = 0.05,
        dormant_floor: float = 0.10,
        rehearsal_boost: float = 0.50,
        max_strength: float = 5.0,
        # How strongly emotion shields a memory from decay and boosts its
        # initial strength (amygdala -> hippocampus modulation).
        emotion_protection: float = 0.80,
        emotion_consolidation: float = 1.00,
        clock: Callable[[], float] = time.time,
    ):
        self.embedder: Embedder = embedder or HashEmbedder()
        self.sim_threshold = sim_threshold
        self.top_k_links = top_k_links
        self.hebbian_increment = hebbian_increment
        self.max_weight = max_weight
        self.decay_rate = decay_rate
        self.prune_floor = prune_floor
        self.schema_sim_threshold = schema_sim_threshold
        self.recency_halflife = recency_halflife
        self.activation_weight = activation_weight
        self.emotion_weight = emotion_weight
        self.assoc_weight = assoc_weight
        self.lexical_weight = lexical_weight
        self.node_decay_rate = node_decay_rate
        self.dormant_floor = dormant_floor
        self.rehearsal_boost = rehearsal_boost
        self.max_strength = max_strength
        self.emotion_protection = emotion_protection
        self.emotion_consolidation = emotion_consolidation
        self._clock = clock

        self.graph = nx.Graph()
        self._nodes: dict[str, MemoryNode] = {}
        # Parallel vector index kept in sync with self._nodes for fast search.
        self._ids: list[str] = []
        self._matrix: Optional[np.ndarray] = None  # shape (N, dim), rows normalized

    # ----- construction / index maintenance -------------------------------

    def _append_to_index(self, node: MemoryNode) -> None:
        self._ids.append(node.id)
        row = node.embedding.reshape(1, -1)
        self._matrix = row if self._matrix is None else np.vstack([self._matrix, row])

    def _rebuild_index(self) -> None:
        self._ids = list(self._nodes.keys())
        if not self._ids:
            self._matrix = None
            return
        self._matrix = np.vstack([self._nodes[i].embedding for i in self._ids])

    # ----- writing --------------------------------------------------------

    def add(
        self,
        content: str,
        *,
        provenance: str = PROV_EXPERIENCE,
        salience: float = 1.0,
        valence: float = 0.0,
        meta: Optional[dict] = None,
    ) -> str:
        """Store a new memory and link it to its most similar existing nodes.

        `valence` is the emotional charge in [-1, 1]: an emotionally intense
        event is consolidated at a higher initial strength, so it will both
        resist forgetting and surface more readily later.

        Note: writing is intentionally pure -- it always creates a node and does
        NOT collapse near-duplicates. Compression is consolidation's job (a
        batch 'sleep' pass), so hot-path writes stay cheap and separated.
        """
        now = self._clock()
        valence = max(-1.0, min(1.0, valence))
        node = MemoryNode(
            id=uuid.uuid4().hex,
            content=content,
            embedding=self.embedder.embed(content),
            provenance=provenance,
            created_at=now,
            last_access=now,
            access_count=0,
            salience=salience,
            valence=valence,
            strength=min(
                self.max_strength,
                salience + self.emotion_consolidation * abs(valence),
            ),
            meta=meta or {},
        )

        # Find links BEFORE inserting the new row so a node can't link to itself.
        links = self._top_k_similar(node.embedding, self.top_k_links)

        self._nodes[node.id] = node
        self.graph.add_node(node.id)
        self._append_to_index(node)

        for other_id, sim in links:
            if sim >= self.sim_threshold:
                # Initial weight is the similarity itself: a stronger initial
                # resemblance starts the association stronger.
                self.graph.add_edge(
                    node.id, other_id, weight=float(sim), type="assoc",
                    last_reinforced=now,
                )
        return node.id

    def _top_k_similar(
        self, query: np.ndarray, k: int
    ) -> list[tuple[str, float]]:
        if self._matrix is None or not self._ids:
            return []
        sims = self._matrix @ query  # rows are normalized, so dot == cosine
        if k >= len(self._ids):
            order = np.argsort(-sims)
        else:
            top = np.argpartition(-sims, k)[:k]
            order = top[np.argsort(-sims[top])]
        return [(self._ids[i], float(sims[i])) for i in order]

    # ----- reading --------------------------------------------------------

    def _availability(self, node: MemoryNode, now: float) -> float:
        """How 'ready to recall' a trace is, independent of the current cue.

        ACT-R-style base-level activation: recently and frequently accessed
        memories are more available, scaled by the trace's own strength.
        Recency decays with a half-life; frequency has diminishing returns.
        """
        recency = 0.5 ** ((now - node.last_access) / self.recency_halflife)
        frequency = math.log1p(node.access_count)
        return node.strength * (recency + 0.5 * frequency)

    def retrieve(
        self,
        query: str,
        k: int = 5,
        *,
        reinforce: bool = True,
        associative: bool = True,
    ) -> list[tuple[MemoryNode, float]]:
        """Recall the k best-matching memories -- human-style, not pure cosine.

        The final ranking blends four signals, so recall behaves the way a
        person's does rather than like a vector database:
          * similarity   -- how well the memory matches the cue;
          * availability  -- recency + frequency + trace strength (what's
                             'on your mind' comes back faster);
          * emotion       -- arousal pulls charged memories toward recall;
          * association   -- memories linked in the graph to strong hits get
                             surfaced too, even when they don't match the cue
                             themselves ("one thing reminds you of another").

        Dormant traces (strength below the floor -- effectively forgotten) are
        never returned. Recalling a memory rehearses it (strengthens the trace)
        and, when reinforce=True, Hebbian-strengthens the links among the
        co-recalled set: "fire together, wire together."
        """
        qvec = self.embedder.embed(query)
        now = self._clock()

        # Wider candidate pool than k so association/availability can re-rank.
        pool_size = min(len(self._ids), max(k * 4, 20)) if self._ids else 0
        raw = self._top_k_similar(qvec, pool_size) if pool_size else []
        sims: dict[str, float] = {i: s for i, s in raw}

        # Associative spread: seed from the strongest cue-matches, then pull in
        # whatever they're linked to -- including memories below the cue
        # threshold that would otherwise be invisible.
        assoc: dict[str, float] = {}
        if associative:
            seeds = [
                i for i, s in sorted(raw, key=lambda kv: -kv[1])[:3]
                if s >= self.sim_threshold
            ]
            if seeds:
                assoc = self.spreading_activation(seeds, max_hops=2)
                for nid in assoc:
                    sims.setdefault(nid, float(np.dot(qvec, self._nodes[nid].embedding)))

        # A memory is a candidate if it matches the cue OR was reached by
        # association -- but never if it's dormant (forgotten).
        candidates = [
            nid for nid, s in sims.items()
            if self._nodes[nid].strength >= self.dormant_floor
            and (s >= self.sim_threshold or assoc.get(nid, 0.0) > 0.0)
        ]
        if not candidates:
            return []

        avail = {nid: self._availability(self._nodes[nid], now) for nid in candidates}
        max_avail = max(avail.values()) or 1.0
        max_assoc = max([assoc.get(n, 0.0) for n in candidates] + [0.0]) or 1.0
        qtokens = set(_tokenize(query)) if self.lexical_weight else set()

        scored: list[tuple[MemoryNode, float]] = []
        for nid in candidates:
            node = self._nodes[nid]
            lexical = 0.0
            if qtokens:
                ntokens = set(_tokenize(node.content))
                if ntokens:
                    lexical = len(qtokens & ntokens) / len(qtokens)
            score = (
                sims[nid]
                + self.activation_weight * (avail[nid] / max_avail)
                + self.emotion_weight * abs(node.valence)
                + self.assoc_weight * (assoc.get(nid, 0.0) / max_assoc)
                + self.lexical_weight * lexical
            )
            scored.append((node, score))

        scored.sort(key=lambda ns: -ns[1])
        hits = scored[:k]

        # Recall rehearses the trace (testing effect) and updates access stats.
        for node, _ in hits:
            node.access_count += 1
            node.last_access = now
            node.strength = min(self.max_strength, node.strength + self.rehearsal_boost)

        if reinforce and len(hits) > 1:
            ids = [n.id for n, _ in hits]
            for a_idx in range(len(ids)):
                for b_idx in range(a_idx + 1, len(ids)):
                    self.reinforce(ids[a_idx], ids[b_idx])
        return hits

    def reinforce(self, a: str, b: str) -> None:
        """Strengthen the association between two nodes (create if absent)."""
        now = self._clock()
        if self.graph.has_edge(a, b):
            data = self.graph[a][b]
            data["weight"] = min(self.max_weight, data["weight"] + self.hebbian_increment)
            data["last_reinforced"] = now
        else:
            self.graph.add_edge(
                a, b, weight=self.hebbian_increment, type="assoc",
                last_reinforced=now,
            )

    def spreading_activation(
        self, seed_ids: list[str], *, max_hops: int = 2, hop_decay: float = 0.5,
        min_activation: float = 0.05,
    ) -> dict[str, float]:
        """Associative recall: spread activation outward from seed nodes.

        This is the relational recall vector search cannot do -- reaching nodes
        that are close in the *graph* (same conversation, causally linked)
        without being close in embedding space. Used by the DMN for wandering
        and by the PFC to expand context around a retrieval.
        """
        activation: dict[str, float] = {s: 1.0 for s in seed_ids if s in self._nodes}
        frontier = dict(activation)
        for _ in range(max_hops):
            next_frontier: dict[str, float] = {}
            for node_id, act in frontier.items():
                for nbr in self.graph.neighbors(node_id):
                    weight = self.graph[node_id][nbr]["weight"]
                    # Squash weight into (0,1) so strong edges conduct more but
                    # can't amplify activation without bound.
                    transmitted = act * (weight / (1.0 + weight)) * hop_decay
                    if transmitted < min_activation:
                        continue
                    combined = activation.get(nbr, 0.0) + transmitted
                    activation[nbr] = combined
                    next_frontier[nbr] = max(next_frontier.get(nbr, 0.0), transmitted)
            frontier = next_frontier
            if not frontier:
                break
        return dict(sorted(activation.items(), key=lambda kv: -kv[1]))

    # ----- maintenance (brainstem-scheduled) ------------------------------

    def decay(self) -> dict:
        """Forgetting pass: weaken associations AND memory traces over time.

        Two things fade in parallel, both protected against by use and emotion:
          * edges lose weight and are pruned below the floor (unused
            associations dissolve);
          * node strength decays (the Ebbinghaus curve), but emotionally
            charged memories are shielded -- a memory with |valence|=1 decays
            up to `emotion_protection` slower, so vivid/traumatic events persist
            while mundane ones fade. Traces that fall below `dormant_floor`
            aren't deleted; they become unrecallable but leave a trace (relearn
            'savings'), and can be hard-removed later by `forget_dormant()`.

        Returns counts for observability. Run periodically, not inline.
        """
        to_prune = []
        for a, b, data in self.graph.edges(data=True):
            data["weight"] *= (1.0 - self.decay_rate)
            if data["weight"] < self.prune_floor:
                to_prune.append((a, b))
        self.graph.remove_edges_from(to_prune)

        newly_dormant = 0
        for node in self._nodes.values():
            protection = self.emotion_protection * abs(node.valence)
            effective = self.node_decay_rate * (1.0 - protection)
            was_recallable = node.strength >= self.dormant_floor
            node.strength *= (1.0 - effective)
            if was_recallable and node.strength < self.dormant_floor:
                newly_dormant += 1

        return {
            "edges_pruned": len(to_prune),
            "newly_dormant": newly_dormant,
        }

    def forget_dormant(self) -> int:
        """Hard-remove traces that have decayed below the recall floor.

        Separate from decay() on purpose: fading out of recall is gradual and
        reversible-ish (savings), but actually reclaiming the storage is a
        deliberate, destructive cleanup step -- brainstem-scheduled, run rarely.
        """
        dead = [nid for nid, n in self._nodes.items() if n.strength < self.dormant_floor]
        for nid in dead:
            self.graph.remove_node(nid)
            del self._nodes[nid]
        if dead:
            self._rebuild_index()
        return len(dead)

    def consolidate(self) -> dict:
        """Compress clusters of near-duplicate episodes into schema nodes.

        Repeated routine experience ('had coffee') should not accrue thousands
        of near-identical nodes. This groups nodes whose similarity meets the
        (high) schema threshold and merges each group into one representative
        node: schema_count accumulates, edges are rewired to the survivor, and
        the redundant episodes are dropped. Runs as a batch pass, echoing how
        memory consolidation happens offline during sleep.
        """
        ids = list(self._nodes.keys())
        assigned: set[str] = set()
        merges = 0
        removed = 0

        for i, base_id in enumerate(ids):
            if base_id in assigned:
                continue
            base = self._nodes[base_id]
            cluster = [base_id]
            for other_id in ids[i + 1 :]:
                if other_id in assigned:
                    continue
                sim = float(np.dot(base.embedding, self._nodes[other_id].embedding))
                if sim >= self.schema_sim_threshold:
                    cluster.append(other_id)
            if len(cluster) == 1:
                continue

            # Survivor = most salient, tie-broken by most recent.
            survivor_id = max(
                cluster, key=lambda nid: (self._nodes[nid].salience, self._nodes[nid].created_at)
            )
            survivor = self._nodes[survivor_id]
            for nid in cluster:
                assigned.add(nid)
                if nid == survivor_id:
                    continue
                dup = self._nodes[nid]
                survivor.schema_count += dup.schema_count
                survivor.salience = max(survivor.salience, dup.salience)
                survivor.access_count += dup.access_count
                # Rewire the duplicate's edges onto the survivor (keep strongest).
                for nbr in list(self.graph.neighbors(nid)):
                    if nbr == survivor_id or nbr in cluster:
                        continue
                    w = self.graph[nid][nbr]["weight"]
                    if self.graph.has_edge(survivor_id, nbr):
                        edge = self.graph[survivor_id][nbr]
                        edge["weight"] = min(self.max_weight, max(edge["weight"], w))
                    else:
                        self.graph.add_edge(survivor_id, nbr, weight=w, type="assoc",
                                            last_reinforced=self._clock())
                self.graph.remove_node(nid)
                del self._nodes[nid]
                removed += 1
            merges += 1

        if removed:
            self._rebuild_index()
        return {"merges": merges, "removed": removed, "nodes_remaining": len(self._nodes)}

    # ----- introspection --------------------------------------------------

    def reembed(self, embedder: Optional[Embedder] = None) -> int:
        """Recompute every node's embedding and rebuild the vector index.

        This is the one real 'rewiring' operation: switching embedders (e.g.
        lexical HashEmbedder -> semantic OllamaEmbedder) changes the vector
        space, so previously stored memories must be re-encoded to stay
        comparable. It is data migration, not surgery on any model's weights.
        Learned associations (edges/weights) and all trace state are preserved
        -- only the coordinates change. Returns the number of nodes re-embedded.
        """
        if embedder is not None:
            self.embedder = embedder
        for node in self._nodes.values():
            node.embedding = self.embedder.embed(node.content)
        self._rebuild_index()
        return len(self._nodes)

    def save(self, path: str) -> None:
        """Persist the memory graph so the mind remembers across restarts.

        Written atomically (temp file + replace) so an interrupt or crash mid-
        save can never truncate the real file to garbage -- the previous good
        save survives until the new one is completely written. Only data is
        stored (nodes + associations), never the embedder (re-supplied on load).
        """
        import os
        import pickle
        import tempfile
        directory = os.path.dirname(path) or "."
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump({"nodes": self._nodes, "graph": self.graph}, f)
            os.replace(tmp, path)  # atomic on the same filesystem
        except BaseException:  # includes KeyboardInterrupt -- don't leave a temp
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def load(self, path: str) -> int:
        """Restore a saved memory graph onto this hippocampus. Returns node count.

        Assumes the current embedder matches the one the memories were written
        with (same vector space); if you switch embedders, call reembed() after.
        """
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._nodes = data["nodes"]
        self.graph = data["graph"]
        self._rebuild_index()
        return len(self._nodes)

    def recognize(
        self,
        query: str,
        *,
        threshold: float = 0.68,
        exclude_texts: Optional[set[str]] = None,
    ) -> Optional[RecognitionSignal]:
        """Pattern completion: does this cue strongly resemble a prior memory?

        Returns the strongest genuine resemblance above `threshold` (raw cosine,
        so it's structural resemblance, not the blended recall score), skipping
        anything in `exclude_texts` (e.g. the live conversation) so it recognizes
        the *past*, not what was just said. Familiarity scales the match by how
        established the pattern is -- a memory reinforced or seen many times
        (high schema_count/access_count) feels more strongly 'like before'.
        """
        if self._matrix is None or not self._ids:
            return None
        exclude = exclude_texts or set()
        qv = self.embedder.embed(query)
        for nid, sim in self._top_k_similar(qv, min(len(self._ids), 8)):
            if sim < threshold:
                break  # sorted descending -> nothing else can qualify
            node = self._nodes[nid]
            if node.content.strip().lower() in exclude or node.strength < self.dormant_floor:
                continue
            familiarity = sim * (
                1.0 + 0.10 * (node.schema_count - 1) + 0.05 * node.access_count
            )
            return RecognitionSignal(node, float(sim), float(familiarity))
        return None

    def recent(self, n: int = 3) -> list[MemoryNode]:
        """The most recently-touched recallable memories, cue-independent.

        Background awareness: what's been on your mind lately, available even
        when the current input doesn't semantically cue it. Lets the mind answer
        'do you remember me?' from recent life instead of a phrase match.
        """
        live = [x for x in self._nodes.values() if x.strength >= self.dormant_floor]
        live.sort(key=lambda x: (x.last_access, x.created_at), reverse=True)
        return live[:n]

    def get(self, node_id: str) -> Optional[MemoryNode]:
        return self._nodes.get(node_id)

    def __len__(self) -> int:
        return len(self._nodes)

    def stats(self) -> dict:
        recallable = sum(1 for n in self._nodes.values() if n.strength >= self.dormant_floor)
        return {
            "nodes": len(self._nodes),
            "edges": self.graph.number_of_edges(),
            "schema_nodes": sum(1 for n in self._nodes.values() if n.schema_count > 1),
            "recallable": recallable,
            "dormant": len(self._nodes) - recallable,
        }
