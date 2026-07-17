"""Working memory: the small, fast, decaying store of what is active *now*.

Not a semantic store. It holds current scratch content plus *pointers* (node
ids) into the hippocampus -- the things the rest of the system is actively
thinking about this moment. Decay is modeled as TTL expiry: an item stays
active for `ttl` seconds and, unless reinforced, simply expires. There is no
manual eviction policy because expiry *is* the forgetting curve.

This is the in-memory reference backend. It intentionally mirrors the subset of
Redis semantics it needs (set-with-expiry, get, touch/expire, delete, scan) so
a Redis-backed implementation can be dropped in behind the same interface once
that infra exists -- see ARCHITECTURE.md.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class _Entry:
    value: Any
    expires_at: float


class WorkingMemory:
    def __init__(
        self,
        default_ttl: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.default_ttl = default_ttl
        self._clock = clock
        self._store: dict[str, _Entry] = {}

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        ttl = self.default_ttl if ttl is None else ttl
        self._store[key] = _Entry(value, self._clock() + ttl)

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._store.get(key)
        if entry is None:
            return default
        if self._clock() >= entry.expires_at:
            del self._store[key]  # lazy expiry
            return default
        return entry.value

    def touch(self, key: str, ttl: Optional[float] = None) -> bool:
        """Reinforce an active item by resetting its TTL.

        This is what keeps something 'in mind': repeatedly attended items stay,
        neglected ones fade. Returns False if the key is already gone/expired.
        """
        entry = self._store.get(key)
        if entry is None:
            return False
        if self._clock() >= entry.expires_at:
            del self._store[key]
            return False
        ttl = self.default_ttl if ttl is None else ttl
        entry.expires_at = self._clock() + ttl
        return True

    def ttl(self, key: str) -> Optional[float]:
        """Seconds of life remaining, or None if absent/expired."""
        entry = self._store.get(key)
        if entry is None:
            return None
        remaining = entry.expires_at - self._clock()
        if remaining <= 0:
            del self._store[key]
            return None
        return remaining

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def active_keys(self) -> list[str]:
        now = self._clock()
        return [k for k, e in self._store.items() if now < e.expires_at]

    def sweep(self) -> int:
        """Drop all expired entries and report how many were removed.

        Reads expire lazily; this is the brainstem's periodic cleanup so dead
        keys don't accumulate between accesses.
        """
        now = self._clock()
        dead = [k for k, e in self._store.items() if now >= e.expires_at]
        for k in dead:
            del self._store[k]
        return len(dead)

    def __len__(self) -> int:
        return len(self.active_keys())

    def __contains__(self, key: str) -> bool:
        return self.get(key, _MISSING) is not _MISSING


_MISSING = object()
