"""Content-addressed cache with refcounted eviction and a byte-weighted bound.

Entries are keyed on ``(fingerprint, args)``, where ``fingerprint`` is a
label-free content digest of a source object (a ``System`` or ``Substrate``).
Distinct objects that share a fingerprint share entries. An entry set is
evicted when the last live source object carrying its fingerprint is
garbage-collected, so prompt release is preserved while equivalent objects
reuse results.

A second eviction path bounds occupancy while a source object stays alive: the
entries are held in a :class:`~pyphi.cache.cache_utils.ByteBoundedStore`, which
holds its byte weight steady once resident memory reaches the cache ceiling and
admits new entries by evicting least recently used ones. Occupancy is measured
in bytes rather than entries because cached repertoires vary in size by orders
of magnitude across purview orders.

Lookup, eviction, invalidation and byte accounting share the governor lock.
Misses compute outside the lock. Invalidation prevents a pending computation
from repopulating the cache with an entry from an earlier generation.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

from pyphi.cache.cache_utils import _MISSING
from pyphi.cache.cache_utils import ByteBoundedStore
from pyphi.cache.policy import _DictCacheAdapter
from pyphi.cache.registry import register as _register_policy


class ContentCache:
    def __init__(self, name: str) -> None:
        self.name = name
        self.hits = 0
        self.misses = 0
        self._keys_by_fp: dict[bytes, set[Any]] = {}
        self._store = ByteBoundedStore(on_evict=self._on_lru_evict)
        self._cache = self._store.data
        self._live: dict[bytes, int] = {}
        self._observed: set[int] = set()
        # Finalize handles by source id, so clear() can detach them; a
        # finalizer left armed across clear() would fire alongside the one
        # registered by a later re-observation and over-decrement the
        # refcount, evicting entries that still have live carriers.
        self._finalizers: dict[int, weakref.finalize] = {}
        # Separate global clear generation from per-fingerprint eviction
        # generations so garbage-collecting an unrelated carrier never drops
        # an in-flight computation for another fingerprint.
        self._clear_gen = 0
        self._fp_gen: dict[bytes, int] = {}
        self._lock = self._store._store_lock
        _register_policy(
            _DictCacheAdapter(
                name=name,
                backing=self._cache,
                stats=lambda: (self.hits, self.misses),
                weigh=lambda: (self._store.nbytes, self._store.evictions),
                reset=self.clear,
            )
        )

    def _on_lru_evict(self, key: Any) -> None:
        """Drop an LRU-evicted key from the per-fingerprint index (lock held)."""
        if key:
            bucket = self._keys_by_fp.get(key[0])
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._keys_by_fp.pop(key[0], None)

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def nbytes(self) -> int:
        """Estimated bytes held by this cache's entries."""
        return self._store.nbytes

    @property
    def evictions(self) -> int:
        """Entries discarded to stay within the byte bound."""
        return self._store.evictions

    def observe(self, source: Any, fingerprint: bytes) -> None:
        """Register ``source`` as a live carrier of ``fingerprint``."""
        sid = id(source)
        # Fast lock-free check: caller holds a strong reference to ``source``,
        # so its id cannot be reclaimed by ``_on_death`` during this check.
        if sid in self._observed:
            return
        with self._lock:
            if sid in self._observed:
                return
            self._observed.add(sid)
            self._live[fingerprint] = self._live.get(fingerprint, 0) + 1
            self._finalizers[sid] = weakref.finalize(
                source, self._on_death, sid, fingerprint
            )

    def _on_death(self, sid: int, fingerprint: bytes) -> None:
        with self._lock:
            self._observed.discard(sid)
            self._finalizers.pop(sid, None)
            remaining = self._live.get(fingerprint, 0) - 1
            if remaining <= 0:
                self._live.pop(fingerprint, None)
                self._evict_locked(fingerprint)
            else:
                self._live[fingerprint] = remaining

    def get_or_compute(
        self,
        fingerprint: bytes,
        args: tuple,
        compute: Callable[[], Any],
        *,
        store: bool = True,
    ) -> Any:
        """Return the cached value for ``(fingerprint, args)``, else compute it.

        On a miss, ``compute`` is called and its result returned. An exception
        from ``compute`` propagates and no entry is added. The result is stored
        when ``store`` is true, evicting least recently used entries to stay
        within the cache's byte bound once resident memory has reached the
        configured ceiling.

        Hits are lock-free and mark the entry recently used for eviction.
        """
        key = (fingerprint, args)
        value = self._store.lookup(key)
        if value is not _MISSING:
            self.hits += 1
            return value
        with self._lock:
            value = self._store.lookup(key)
            if value is not _MISSING:
                self.hits += 1
                return value
            self.misses += 1
            clear_gen = self._clear_gen
            fp_gen = self._fp_gen.get(fingerprint, 0)
        result = compute()
        if store:
            with self._store.lock, self._lock:
                if (
                    clear_gen == self._clear_gen
                    and fp_gen == self._fp_gen.get(fingerprint, 0)
                    and self._store.admit(key, result)
                ):
                    bucket = self._keys_by_fp.get(fingerprint)
                    if bucket is None:
                        self._keys_by_fp[fingerprint] = {key}
                    else:
                        bucket.add(key)
        return result

    def evict(self, fingerprint: bytes) -> None:
        with self._lock:
            self._evict_locked(fingerprint)

    def _evict_locked(self, fingerprint: bytes) -> None:
        self._fp_gen[fingerprint] = self._fp_gen.get(fingerprint, 0) + 1
        keys = self._keys_by_fp.pop(fingerprint, None)
        if keys:
            for key in keys:
                self._store.discard(key)

    def clear(self) -> None:
        with self._store.lock, self._lock:
            for handle in self._finalizers.values():
                handle.detach()
            self._finalizers.clear()
            self._keys_by_fp.clear()
            self._store.clear()
            self._live.clear()
            self._observed.clear()
            self._clear_gen += 1
            self._fp_gen.clear()
            self.hits = 0
            self.misses = 0
