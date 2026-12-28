"""A cache for results that belong to a system or a substrate.

Results are stored under a checksum of the system or substrate, its
*fingerprint*, which does not depend on the labels of the units. Equal systems
therefore share their results. These are removed when none of the systems exists
any more, or earlier if memory is short.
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
    """A cache for results that belong to a system or a substrate.

    Parameters
    ----------
    name : str
        The name under which :func:`pyphi.cache.info` lists the cache.

    Attributes
    ----------
    hits : int
        How often a result was found in the cache.
    misses : int
        How often it was not.
    """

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
                weigh=self._store.metrics,
                reset=self.clear,
            )
        )

    def _on_lru_evict(self, key: Any) -> None:
        """Forget the fingerprint of a removed entry. The lock must be held."""
        if key:
            bucket = self._keys_by_fp.get(key[0])
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._keys_by_fp.pop(key[0], None)

    @property
    def size(self) -> int:
        """The number of results in the cache."""
        return len(self._cache)

    @property
    def nbytes(self) -> int:
        """The estimated size of the results, in bytes."""
        return self._store.nbytes

    @property
    def evictions(self) -> int:
        """How many results were removed to make room for others."""
        return self._store.evictions

    def observe(self, source: Any, fingerprint: bytes) -> None:
        """Keep the results for ``fingerprint`` for as long as ``source`` exists.

        Parameters
        ----------
        source : object
            The system or substrate. The cache does not keep it alive.
        fingerprint : bytes
            Its fingerprint.
        """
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
        """Return a result from the cache, or compute it and add it.

        Parameters
        ----------
        fingerprint : bytes
            The fingerprint of the system or substrate.
        args : tuple
            What distinguishes this result from others for the same system. It
            must be hashable.
        compute : callable
            A function without arguments that computes the result. If it raises
            an error, nothing is added.
        store : bool, optional
            Whether to add a computed result to the cache (default ``True``).

        Returns
        -------
        object
            The result.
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
        """Remove the results for ``fingerprint``."""
        with self._lock:
            self._evict_locked(fingerprint)

    def _evict_locked(self, fingerprint: bytes) -> None:
        self._fp_gen[fingerprint] = self._fp_gen.get(fingerprint, 0) + 1
        keys = self._keys_by_fp.pop(fingerprint, None)
        if keys:
            for key in keys:
                self._store.discard(key)

    def clear(self) -> None:
        """Remove every result and reset the statistics."""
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
