# cache/__init__.py
"""Caches of results, and functions to inspect and empty them.

PyPhi keeps repertoires, candidate purviews and other intermediate results in
memory, so that each has to be computed only once. When the process reaches the
share of the memory that ``pyphi.config.memory_ceiling_percentage`` allows, new
results replace those that have gone unused for longest.

- :func:`~pyphi.cache.info` shows how many results each cache holds and how
  often they were used.
- :func:`~pyphi.cache.clear_all` empties the caches in memory, and
  :func:`~pyphi.cache.clear` empties one cache.

If ``pyphi.config.disk_cache_results`` is ``True``, complete results are also
kept on disk, in the folder ``__pyphi_cache__`` in the working directory. This
folder can also contain matrices of the distances between states, which the
earth mover's distance of IIT 3.0 uses for large repertoires.

Each process has its own caches in memory. All of its threads share them, and
can use them at the same time.

See :doc:`/howto/cache` for a guide.
"""

import threading
from functools import update_wrapper

from pyphi import constants

from .cache_utils import _MISSING
from .cache_utils import ByteBoundedStore
from .cache_utils import _CacheInfo
from .cache_utils import _make_key


class _DiskMemory:
    """A cache on disk whose directory is created when it is first used.

    ``joblib.Memory`` creates its directory at once, so using it directly would
    write to the working directory of every program that imports PyPhi.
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
    """Return a decorator that keeps the results of a function in memory.

    When the function is called again with the same arguments, the earlier
    result is returned. The arguments must be hashable. The cache follows the
    memory limit that is described in :mod:`pyphi.cache`, and
    :func:`~pyphi.cache.info` lists it under the module and name of the
    function.

    Parameters
    ----------
    typed : bool, optional
        Whether equal arguments of different types, such as ``3`` and ``3.0``,
        count as different (default ``False``).

    Returns
    -------
    callable
        The decorator, to be used as ``@cache()``.

    Notes
    -----
    The decorated function has three additional attributes. ``cache_info()``
    returns the statistics that :func:`~pyphi.cache.info` describes.
    ``cache_clear()`` empties the cache and resets them. ``__wrapped__`` is the
    original function.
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
                return _CacheInfo(hits, misses, len(entries), *store.metrics())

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
                weigh=store.metrics,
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
