"""Bounded KV / prefix cache with hard isolation between weights (spec section 09, stage S06).

The cache is keyed by :class:`~llm_optimizer.domain.resources.KvCacheKey`, which includes the model
weights digest, the adapter digest, the dtype and the access scope. Two consequences that the S06
gate depends on:

* a prefix computed against one set of weights is **never** served for different weights, a
  different adapter, a different dtype or a different scope - the key simply does not match;
* evaluator-scope entries are not readable by the optimizer, mirroring the S05 cache rule.

This is an accounting structure for the *integration* with a paged-KV engine, not an implementation
of paged attention: it stores opaque handles and byte sizes, never tensors, so core stays stdlib-only.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from ...domain.errors import InvariantViolation
from ...domain.job import CacheScope, CacheScopeViolation, scope_may_read
from ...domain.resources import KvCacheKey


@dataclass(frozen=True)
class CachedPrefix:
    key: str
    handle: str          # opaque block handle owned by the inference runtime
    size_bytes: int
    token_count: int
    weights_digest: str
    scope: str

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "handle": self.handle, "size_bytes": self.size_bytes,
                "token_count": self.token_count, "weights_digest": self.weights_digest, "scope": self.scope}


class PrefixCache:
    """LRU prefix cache bounded by total bytes. Eviction never crosses into another weights set."""

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise InvariantViolation("capacity_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        self._entries: "OrderedDict[str, CachedPrefix]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # ------------------------------------------------------------------ core
    @property
    def used_bytes(self) -> int:
        return sum(e.size_bytes for e in self._entries.values())

    def get(self, key: KvCacheKey, *, requester_scope: CacheScope = CacheScope.OPTIMIZER) -> CachedPrefix | None:
        digest = key.key()
        entry = self._entries.get(digest)
        if entry is None:
            self.misses += 1
            return None
        if not scope_may_read(CacheScope(entry.scope), CacheScope(requester_scope)):
            raise CacheScopeViolation(
                f"{CacheScope(requester_scope).value} scope may not read a {entry.scope}-private prefix")
        self._entries.move_to_end(digest)
        self.hits += 1
        return entry

    def put(self, key: KvCacheKey, *, handle: str, size_bytes: int, token_count: int) -> CachedPrefix:
        if size_bytes <= 0 or token_count <= 0:
            raise InvariantViolation("size_bytes and token_count must be positive")
        if size_bytes > self.capacity_bytes:
            raise InvariantViolation("a single prefix may not exceed the cache capacity")
        digest = key.key()
        entry = CachedPrefix(key=digest, handle=handle, size_bytes=size_bytes, token_count=token_count,
                             weights_digest=key.weights_digest, scope=key.scope)
        self._entries[digest] = entry
        self._entries.move_to_end(digest)
        self._evict_to_capacity()
        return entry

    def _evict_to_capacity(self) -> list[str]:
        evicted: list[str] = []
        while self.used_bytes > self.capacity_bytes and self._entries:
            oldest, _ = self._entries.popitem(last=False)
            evicted.append(oldest)
            self.evictions += 1
        return evicted

    def invalidate_weights(self, weights_digest: str) -> int:
        """Drop every entry for one weights set, e.g. when a candidate is superseded."""
        doomed = [k for k, e in self._entries.items() if e.weights_digest == weights_digest]
        for k in doomed:
            del self._entries[k]
        return len(doomed)

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> dict[str, Any]:
        lookups = self.hits + self.misses
        return {"entries": len(self._entries), "used_bytes": self.used_bytes,
                "capacity_bytes": self.capacity_bytes, "hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / lookups) if lookups else None, "evictions": self.evictions,
                "weights_sets": sorted({e.weights_digest for e in self._entries.values()})}
