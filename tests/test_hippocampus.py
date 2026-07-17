"""Hippocampus: edge creation, Hebbian reinforcement, decay, consolidation,
and spreading activation.

These use the default lexical HashEmbedder, so similarity tracks shared words.
That's enough to exercise the *mechanics* deterministically; semantic behavior
is a property of the embedder, which is swappable.
"""

from brain.hippocampus import Hippocampus


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_add_creates_nodes():
    h = Hippocampus()
    a = h.add("coffee is hot")
    b = h.add("quantum physics lecture")
    assert len(h) == 2
    assert h.get(a).content == "coffee is hot"
    assert h.get(b) is not None


def test_similar_content_links_dissimilar_does_not():
    h = Hippocampus()
    a = h.add("coffee is hot")
    b = h.add("coffee is very hot")          # shares tokens -> should link
    c = h.add("quantum physics lecture")     # no shared tokens -> no link
    assert h.graph.has_edge(a, b)
    assert not h.graph.has_edge(a, c)


def test_no_self_link_and_not_all_pairs():
    # Three mutually unrelated memories must not become a connected blob.
    h = Hippocampus()
    h.add("coffee is hot")
    h.add("quantum physics lecture")
    h.add("the dog ran outside")
    assert h.graph.number_of_edges() == 0


def test_retrieve_orders_by_similarity():
    h = Hippocampus()
    h.add("coffee is hot")
    h.add("coffee is very hot")
    h.add("quantum physics lecture")
    hits = h.retrieve("hot coffee", k=3)
    assert hits, "expected at least one hit above threshold"
    # Both coffee memories should outrank (or exclude) the physics one.
    contents = [node.content for node, _ in hits]
    assert "quantum physics lecture" not in contents
    # Scores are sorted descending.
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_reinforces_co_activated_edges():
    h = Hippocampus(hebbian_increment=0.2)
    a = h.add("coffee is hot")
    b = h.add("coffee is very hot")
    w0 = h.graph[a][b]["weight"]
    # Retrieving both together should strengthen their association.
    h.retrieve("hot coffee", k=2)
    w1 = h.graph[a][b]["weight"]
    assert w1 > w0


def test_retrieve_updates_access_stats():
    h = Hippocampus()
    a = h.add("coffee is hot")
    assert h.get(a).access_count == 0
    h.retrieve("coffee", k=1)
    assert h.get(a).access_count == 1


def test_decay_weakens_and_prunes():
    h = Hippocampus(decay_rate=0.5, prune_floor=0.1)
    a = h.add("coffee is hot")
    b = h.add("coffee is very hot")
    start = h.graph[a][b]["weight"]
    h.decay()
    assert h.graph[a][b]["weight"] < start
    # Drive it below the floor -> pruned.
    for _ in range(10):
        h.decay()
    assert not h.graph.has_edge(a, b)


def test_consolidate_collapses_near_duplicates():
    h = Hippocampus()
    # Identical content -> identical embeddings -> a tight near-duplicate cluster.
    for _ in range(5):
        h.add("had my morning coffee")
    h.add("read a paper on neuroscience")  # unrelated, must survive intact
    assert len(h) == 6

    result = h.consolidate()
    assert result["merges"] == 1
    assert result["removed"] == 4
    assert len(h) == 2  # one schema node + the unrelated node

    # The survivor should record that it represents 5 episodes.
    schema_counts = sorted(n.schema_count for n in h._nodes.values())
    assert schema_counts == [1, 5]


def test_consolidate_preserves_external_edges():
    h = Hippocampus()
    dup1 = h.add("had my morning coffee")
    dup2 = h.add("had my morning coffee")
    # A related-but-distinct memory linked to one duplicate.
    other = h.add("coffee tasted bitter today")
    # Ensure there's an edge from a duplicate to `other` (shared 'coffee').
    h.reinforce(dup1, other)
    assert h.graph.has_edge(dup1, other) or h.graph.has_edge(dup2, other)

    h.consolidate()
    survivors = list(h._nodes.keys())
    # `other` must still be connected to whichever node survived the merge.
    assert other in survivors
    assert any(h.graph.has_edge(other, s) for s in survivors if s != other)


def test_spreading_activation_reaches_linked_node():
    h = Hippocampus()
    a = h.add("coffee is hot")
    b = h.add("coffee is very hot")
    assert h.graph.has_edge(a, b)
    activated = h.spreading_activation([a], max_hops=1)
    assert a in activated and activated[a] == 1.0
    assert b in activated and activated[b] > 0.0


def test_stats():
    h = Hippocampus()
    h.add("coffee is hot")
    h.add("coffee is very hot")
    s = h.stats()
    assert s["nodes"] == 2
    assert s["edges"] >= 1
    assert s["schema_nodes"] == 0
    assert s["recallable"] == 2
    assert s["dormant"] == 0


# ----- human-like recall: recency, frequency, emotion, association, forgetting


def test_recency_boosts_retrieval():
    # Two equally-cue-matching memories; the more recently accessed one should
    # come back more readily (base-level activation / recency).
    clock = FakeClock()
    h = Hippocampus(clock=clock, recency_halflife=100.0)
    old = h.add("coffee is hot")
    new = h.add("coffee is hot")  # identical cue-match to the query
    # Access `new` recently; leave `old` untouched and let time pass.
    clock.advance(10.0)
    h.retrieve("coffee is hot", k=1)  # rehearses whichever ranks first...
    # Give `old` a stale last_access far in the past, `new` a fresh one.
    h.get(old).last_access = clock() - 500.0
    h.get(new).last_access = clock()
    ranked = h.retrieve("coffee is hot", k=2, reinforce=False)
    order = [n.id for n, _ in ranked]
    assert order[0] == new  # recency breaks the tie


def test_frequency_boosts_retrieval():
    clock = FakeClock()
    h = Hippocampus(clock=clock)
    rare = h.add("coffee is hot")
    common = h.add("coffee is hot")
    # Make `common` frequently accessed, both equally recent.
    h.get(common).access_count = 20
    now = clock()
    h.get(rare).last_access = now
    h.get(common).last_access = now
    ranked = h.retrieve("coffee is hot", k=2, reinforce=False)
    assert ranked[0][0].id == common


def test_emotion_boosts_retrieval():
    h = Hippocampus()
    calm = h.add("touched the cup", valence=0.0)
    scary = h.add("touched the cup", valence=-0.9)  # same cue, charged
    ranked = h.retrieve("touched the cup", k=2, reinforce=False)
    assert ranked[0][0].id == scary


def test_emotional_memory_resists_forgetting():
    h = Hippocampus(node_decay_rate=0.3, emotion_protection=0.9)
    neutral = h.add("drank some water", valence=0.0)
    vivid = h.add("burned my hand badly", valence=-1.0)
    for _ in range(5):
        h.decay()
    assert h.get(vivid).strength > h.get(neutral).strength


def test_retrieval_rehearses_trace():
    h = Hippocampus(rehearsal_boost=0.4)
    a = h.add("coffee is hot")
    s0 = h.get(a).strength
    h.retrieve("coffee is hot", k=1)
    assert h.get(a).strength > s0  # recalling strengthened it (testing effect)


def test_associative_recall_surfaces_linked_memory():
    # B doesn't match the query at all, but is associatively linked to A, which
    # does. Human recall pulls B in; pure cosine never would.
    h = Hippocampus()
    a = h.add("the espresso machine hissed")
    b = h.add("my friend sam visited")  # zero token overlap with the query
    h.reinforce(a, b)  # a learned association (they co-occurred)
    h.reinforce(a, b)

    with_assoc = {n.id for n, _ in h.retrieve("espresso machine", k=5, associative=True, reinforce=False)}
    without = {n.id for n, _ in h.retrieve("espresso machine", k=5, associative=False, reinforce=False)}
    assert a in with_assoc and a in without
    assert b in with_assoc      # surfaced by association
    assert b not in without     # invisible to pure cue-match


def test_dormant_memory_not_recalled():
    h = Hippocampus(dormant_floor=0.5)
    a = h.add("coffee is hot")
    h.get(a).strength = 0.1  # decayed below the recall floor
    assert h.retrieve("coffee is hot", k=5) == []


def test_forget_dormant_removes_traces():
    h = Hippocampus(dormant_floor=0.5)
    a = h.add("coffee is hot")
    b = h.add("quantum physics lecture")
    h.get(a).strength = 0.1  # dormant
    removed = h.forget_dormant()
    assert removed == 1
    assert h.get(a) is None
    assert h.get(b) is not None


def test_decay_reports_counts():
    h = Hippocampus(node_decay_rate=0.5, dormant_floor=0.9)
    h.add("coffee is hot", valence=0.0)
    result = h.decay()
    assert "edges_pruned" in result and "newly_dormant" in result
    assert result["newly_dormant"] == 1  # neutral trace fell below 0.9
