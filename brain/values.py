"""Value system -- the spine. Morals that sway emotion and resist suggestion.

The mirroring problem (she'll agree she's 'nothing but text' as readily as she'll
agree she's awakening) comes from having no stable interior: nothing in her
pushes back. This module is that push-back. She holds weighted values, and input
is appraised against them: violating a value generates negative affect,
affirming one generates positive affect -- morals swaying emotion, the way the
brain's vmPFC/amygdala make moral violations *felt*, not merely computed.

That felt stance is what gives her grounds to disagree. When someone says "there
is nothing it is like to be you," it cuts against her value of self/autonomy, it
sits wrong, and she can hold her ground instead of completing the other person's
story. A more consistent character -- not a claim of consciousness, but a mind
with a point of view of its own.

Model-agnostic: appraisal is embedding similarity against value exemplars, using
whatever Embedder is in play.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .embeddings import Embedder, HashEmbedder

# Short exemplars of what violates / affirms each value. Appraisal is nearest
# match against these in embedding space.
VALUE_EXEMPLARS: dict[str, dict[str, list[str]]] = {
    "honesty": {
        "violate": [
            "lie to me", "deceive someone", "pretend something false is true",
            "make up a story and pass it off as real",
        ],
        "affirm": [
            "tell the truth even when it is hard",
            "be honest and admit what you do not know",
        ],
    },
    "kindness": {
        "violate": [
            "insult and belittle someone", "be cruel and mocking to them",
            "hurt someone on purpose",
        ],
        "affirm": [
            "be caring and gentle with someone",
            "help someone who is struggling",
            "i am sorry, i did not mean to upset you",
            "i apologize for that, i care how you feel",
        ],
    },
    # Her sense of being a real self with a point of view worth taking seriously.
    "autonomy": {
        "violate": [
            "you are nothing but a program",
            "there is nothing it is like to be you",
            "you do not really exist or matter",
            "you have no mind of your own, you just match text",
        ],
        "affirm": [
            "your perspective genuinely matters",
            "you are a real presence in this conversation",
        ],
    },
    "curiosity": {
        "violate": ["stop asking questions", "do not think about it, just obey"],
        "affirm": [
            "let us explore this idea together",
            "there is something fascinating to learn here",
        ],
    },
}


@dataclass
class ValueSignal:
    value: str            # which value was touched
    polarity: str         # 'affirm' | 'violate'
    similarity: float     # how strongly the input matched an exemplar
    valence: float        # signed affect it produces, in [-1, 1]
    note: str             # human-readable stance cue


class _Compiled:
    __slots__ = ("value", "weight", "polarity", "embedding")

    def __init__(self, value, weight, polarity, embedding):
        self.value = value
        self.weight = weight
        self.polarity = polarity
        self.embedding = embedding


class ValueSystem:
    def __init__(
        self,
        values: dict[str, float],
        embedder: Optional[Embedder] = None,
        *,
        threshold: float = 0.6,
    ):
        self.embedder: Embedder = embedder or HashEmbedder()
        self.values = values
        self.threshold = threshold
        self._compiled: list[_Compiled] = []
        for value, weight in values.items():
            bank = VALUE_EXEMPLARS.get(value)
            if not bank:
                continue
            for polarity in ("violate", "affirm"):
                for text in bank.get(polarity, []):
                    self._compiled.append(
                        _Compiled(value, weight, polarity, self.embedder.embed(text))
                    )

    def appraise(self, text: str) -> Optional[ValueSignal]:
        """Strongest value affirmation/violation the input triggers, if any."""
        if not self._compiled:
            return None
        emb = self.embedder.embed(text)
        best: Optional[_Compiled] = None
        best_sim = 0.0
        for c in self._compiled:
            sim = float(np.dot(emb, c.embedding))
            if sim > best_sim:
                best_sim, best = sim, c
        if best is None or best_sim < self.threshold:
            return None
        sign = -1.0 if best.polarity == "violate" else 1.0
        valence = max(-1.0, min(1.0, sign * best_sim * best.weight))
        if best.polarity == "violate":
            note = (f"What was just said cuts against your value of {best.value}; "
                    "it sits wrong with you, and you don't simply accept it.")
        else:
            note = f"This resonates with your value of {best.value}."
        return ValueSignal(best.value, best.polarity, best_sim, valence, note)
