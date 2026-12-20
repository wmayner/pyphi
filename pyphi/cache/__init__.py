# cache/__init__.py
"""Memoization and caching utilities.

Threading
---------
Module-level caches and content-addressed caches share a process-wide memory
budget. Their lock protects recency, byte accounting, statistics and
invalidation. Cache misses compute outside the lock.

Public surface
--------------
- ``info()``: dict of name -> _CacheInfo across every registered cache.
- ``clear_all()``: clear every registered in-memory cache. Persistent
  on-disk stores are skipped; clear those by name.
- ``clear(name)``: clear one cache by name (including persistent ones).
- ``register(policy)``: register a CachePolicy adapter.
- ``unregister(name)``: remove a registration.

See :mod:`pyphi.cache.policy` for the CachePolicy Protocol and
:mod:`pyphi.cache.registry` for the registry implementation.
"""

import threading
from functools import update_wrapper

from pyphi import constants

from .cache_utils import _MISSING
from .cache_utils import ByteBoundedStore
from .cache_utils import _CacheInfo
from .cache_utils import _make_key


class _DiskMemory:
    """An on-disk joblib cache whose directory is created on first use.

    ``joblib.Memory`` creates its directory when it is constructed and again
    when a function is decorated, so building it at import would write to the
    working directory of every program that imports PyPhi.
    """

    def cache(self, func):
        cached = None
        lock = threading.Lock()

        def wrapper(*args, **kwargs):
            nonlocal cached
            if cached is None:
                with lock:
                    if cached is None:
                        import joblib

                        memory = joblib.Memory(
                            location=constants.DISK_CACHE_LOCATION, verbose=0
                        )
                        cached = memory.cache(func)
            return cached(*args, **kwargs)

        return update_wrapper(wrapper, func)


joblib_memory = _DiskMemory()


def cache(typed: bool = False):
    """Memoization decorator bounded by bytes.

    Arguments to the cached function must be hashable. Entries are held in a
    :class:`pyphi.cache.cache_utils.ByteBoundedStore`, so the cache grows
    freely until resident memory reaches the configured ceiling and then holds
    its occupancy steady, evicting least recently used entries to admit new
    ones.

    The bound is on bytes rather than on entry count because a cached value
    may be anything from a scalar to an array whose size grows exponentially
    in the size of the system.

    Parameters
    ----------
    typed : bool, optional
        If ``True``, arguments of different types are cached separately: for
        example, ``f(3.0)`` and ``f(3)`` are treated as distinct calls with
        distinct results. Defaults to ``False``.

    Notes
    -----
    The decorated function exposes ``cache_info()``, which returns a
    ``(hits, misses, currsize, nbytes, evictions)`` named tuple;
    ``cache_clear()``, which empties the cache and resets its statistics; and
    ``__wrapped__``, the underlying function.
    """
    store = ByteBoundedStore()
    entries = store.data

    def decorating_function(user_function, hits=0, misses=0):
        def wrapper(*args, **kwds):
            nonlocal hits, misses
            key = _make_key(args, kwds, typed)
            result = store.lookup(key)
            if result is not _MISSING:
                hits += 1
                return result
            with store._store_lock:
                result = store.lookup(key)
                if result is not _MISSING:
                    hits += 1
                    return result
                misses += 1
                generation = store.generation
            result = user_function(*args, **kwds)
            with store.lock, store._store_lock:
                if generation == store.generation:
                    store.admit(key, result)
            return result

        def cache_info():
            """Report cache statistics."""
            with store._store_lock:
                return _CacheInfo(
                    hits, misses, len(entries), store.nbytes, store.evictions
                )

        def cache_clear():
            """Clear the cache and cache statistics."""
            nonlocal hits, misses
            with store.lock, store._store_lock:
                store.clear()
                hits = misses = 0

        # Cache controls are attached to the wrapper function, as functools does.
        wrapper.cache_info = cache_info  # pyright: ignore[reportFunctionMemberAccess]
        wrapper.cache_clear = cache_clear  # pyright: ignore[reportFunctionMemberAccess]

        # Register a CachePolicy adapter under '<module>.<qualname>'.
        from .policy import _DictCacheAdapter
        from .registry import register as _register_policy

        _register_policy(
            _DictCacheAdapter(
                name=f"{user_function.__module__}.{user_function.__qualname__}",
                backing=entries,
                stats=lambda: (hits, misses),
                weigh=lambda: (store.nbytes, store.evictions),
                reset=cache_clear,
            )
        )

        return update_wrapper(wrapper, user_function)

    return decorating_function


# Public registry surface — re-exports placed at the bottom of the module so
# the decorator above is defined before the submodules it shares helpers with
# are imported.
from .content import ContentCache as ContentCache  # noqa: E402
from .disk import DiskCache as DiskCache  # noqa: E402
from .registry import clear as clear  # noqa: E402
from .registry import clear_all as clear_all  # noqa: E402
from .registry import info as info  # noqa: E402
from .registry import register as register  # noqa: E402
from .registry import unregister as unregister  # noqa: E402
