"""Amygdala: fast, crude affective triage that runs before deliberation.

The first thing to see an input -- earlier than hippocampal recall or any
reasoning. It answers one cheap question: "does this feel charged, and good or
bad?" It is deliberately imprecise and tuned for recall over precision (a missed
real threat costs more than a false alarm that gets investigated), which is why
the fear response feels like it lands before you consciously think.

Design notes it honors (see ARCHITECTURE.md):
  * Its own small pattern index, separate from the hippocampus, so its latency
    stays flat no matter how large long-term memory grows.
  * One-shot learning: a single sufficiently-bad experience is written at full
    weight -- real fear conditioning does not need repetition.
  * Extinction: a pattern repeatedly re-encountered *without* the bad outcome
    weakens over time (this-is-actually-safe relearning), distinct from disuse.

What it produces is an AffectSignal, not a decision. Downstream that signal
raises salience (pushing the workspace to broadcast the charged item and, later,
the PFC to deliberate harder) and tags new memories with emotion so they are
consolidated more strongly -- the amygdala -> hippocampus modulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .embeddings import Embedder, HashEmbedder

# A few innate priors so the system reacts sensibly out of the box, the way some
# fears are unlearned. Everything else is conditioned from experience.
_INNATE = [
    ("pain burn injury hurt wound bleeding", -0.9),
    ("danger threat attack harm unsafe", -0.9),
    ("afraid scared terrified panic fear", -0.8),
    ("loss death dying grief mourning", -0.8),
    ("joy delight wonderful love happy", 0.8),
]


@dataclass
class AffectSignal:
    arousal: float           # 0..1 -- how emotionally charged
    valence: float           # -1..1 -- negative .. positive
    matched: bool            # did anything cross threshold
    trigger: Optional[str] = None  # label of the pattern that fired


@dataclass
class _Pattern:
    embedding: np.ndarray
    valence: float
    weight: float
    label: str


class Amygdala:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        *,
        threshold: float = 0.55,
        seed_innate: bool = True,
    ):
        self.embedder: Embedder = embedder or HashEmbedder()
        self.threshold = threshold
        self._patterns: list[_Pattern] = []
        if seed_innate:
            for text, valence in _INNATE:
                self.condition(text, valence=valence, weight=1.0, label=text)

    def condition(
        self, text: str, *, valence: float, weight: float = 1.0,
        label: Optional[str] = None,
    ) -> None:
        """Learn a charged pattern in a single exposure (fear conditioning)."""
        self._patterns.append(
            _Pattern(
                embedding=self.embedder.embed(text),
                valence=max(-1.0, min(1.0, valence)),
                weight=weight,
                label=label or text[:40],
            )
        )

    def appraise(self, text: str) -> AffectSignal:
        """The fast check: strongest charged match against the input, if any."""
        if not self._patterns:
            return AffectSignal(0.0, 0.0, False)
        emb = self.embedder.embed(text)
        best: Optional[_Pattern] = None
        best_sim = 0.0
        for p in self._patterns:
            sim = float(np.dot(emb, p.embedding))
            if sim > best_sim:
                best_sim, best = sim, p
        if best is None or best_sim < self.threshold:
            return AffectSignal(0.0, 0.0, False)
        arousal = min(1.0, best_sim * best.weight)
        return AffectSignal(arousal, best.valence, True, best.label)

    def extinguish(self, text: str, *, factor: float = 0.5) -> int:
        """Weaken patterns matching a stimulus that turned out to be safe.

        Distinct from disuse-decay: this is active 'that wasn't dangerous after
        all' relearning. Returns how many patterns were weakened.
        """
        emb = self.embedder.embed(text)
        weakened = 0
        for p in self._patterns:
            if float(np.dot(emb, p.embedding)) >= self.threshold:
                p.weight *= factor
                weakened += 1
        return weakened

    def state(self) -> list[_Pattern]:
        """The learned patterns, for persistence (fears should outlive a restart)."""
        return self._patterns

    def load_state(self, patterns: list[_Pattern]) -> None:
        self._patterns = patterns

    def __len__(self) -> int:
        return len(self._patterns)
