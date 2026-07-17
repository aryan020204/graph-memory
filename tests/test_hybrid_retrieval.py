"""Hybrid dense+lexical retrieval: exact terms (names) aren't blurred away.

Uses a stub embedder that makes every memory look semantically identical, so
the ONLY thing that can separate them is the lexical term. That isolates the
hybrid contribution cleanly and deterministically.
"""

import numpy as np

from brain import Hippocampus


class FlatEmbedder:
    """Every text maps to the same vector -> dense similarity is uninformative."""

    dim = 4

    def embed(self, text: str) -> np.ndarray:
        v = np.ones(self.dim, dtype=np.float32)
        return v / np.linalg.norm(v)


def test_lexical_term_breaks_dense_ties():
    # Pure dense (lexical_weight=0): the two memories are indistinguishable.
    dense = Hippocampus(embedder=FlatEmbedder(), sim_threshold=0.0, lexical_weight=0.0)
    dense.add("the meeting is on tuesday")
    dense.add("my account number is A7731")
    hits = dense.retrieve("what is my account number A7731", k=2, reinforce=False)
    # No lexical signal -> tie, order not meaningful; both score the same.
    assert abs(hits[0][1] - hits[1][1]) < 1e-6

    # Hybrid: the memory sharing the exact token 'a7731' must win.
    hybrid = Hippocampus(embedder=FlatEmbedder(), sim_threshold=0.0, lexical_weight=0.5)
    hybrid.add("the meeting is on tuesday")
    hybrid.add("my account number is A7731")
    top = hybrid.retrieve("what is my account number A7731", k=2, reinforce=False)[0][0]
    assert "A7731" in top.content


def test_lexical_weight_zero_is_backward_compatible():
    # Default behavior (no lexical weight) is unchanged.
    h = Hippocampus(embedder=FlatEmbedder(), sim_threshold=0.0)
    assert h.lexical_weight == 0.0
