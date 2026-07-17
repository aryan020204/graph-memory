"""Embedding backends.

The hippocampus needs to turn text into vectors so it can measure similarity.
That capability is deliberately pluggable: a real semantic model is a heavy,
sometimes-unavailable dependency (and on brand-new Python versions the wheels
may not exist yet), so the core ships with a dependency-free lexical embedder
and a clean interface to swap a real one in later.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps text to a fixed-length, L2-normalized vector."""

    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic, dependency-free embedder using the hashing trick.

    IMPORTANT: this is *lexical*, not semantic. Two texts are similar to the
    degree they share tokens, not meaning -- "car" and "automobile" are
    orthogonal here. It exists so the whole system runs offline with zero heavy
    dependencies, and so the hippocampus mechanics (edge creation, Hebbian
    reinforcement, decay, consolidation) can be exercised with predictable,
    reproducible similarity. Swap in a real semantic embedder for production
    behavior -- anything satisfying the Embedder protocol drops in unchanged.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _tokenize(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
            idx = int.from_bytes(h[:8], "big") % self.dim
            sign = 1.0 if h[8] & 1 else -1.0
            vec[idx] += sign
        return _normalize(vec)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return (vec / norm).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, safe against zero vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
