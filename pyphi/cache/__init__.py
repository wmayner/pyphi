# cache/__init__.py
"""Caches of results, and functions to inspect and empty them.

PyPhi keeps repertoires, tables of partitions, and other intermediate results in
memory, so that each needs to be computed only once. What belongs to a system or a
substrate is deleted with it. When the process uses as much memory as
``pyphi.config.maximum_cache_memory_percentage`` allows, PyPhi keeps no more repertoires
and no more intermediate results of macro units, and computes further ones each time.
The other caches are small.

- :func:`~pyphi.cache.info` shows how many results each cache holds and how
  often they were used.
- :func:`~pyphi.cache.clear_all` empties the caches in memory, and
  :func:`~pyphi.cache.clear` empties one cache.

If ``pyphi.config.disk_cache_results`` is ``True``, complete results are also
kept on disk, in the ``__pyphi_cache__`` directory under the working directory.

Each process has its own caches in memory. All of its threads share them, and
can use them at the same time.

See :doc:`/howto/cache` for a guide.
"""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable
from typing import Any
from typing import NamedTuple

from pyphi.parallel import _resources

# Every cache, by name. Each has the methods ``cache_info`` and ``cache_clear``, like a
# function that is decorated with ``functools.lru_cache``.
_caches: dict[str, Any] = {}

_MISSING = object()


class CacheInfo(NamedTuple):
    """The statistics of a cache, as :func:`functools.lru_cache` gives them."""

    hits: int
    """How often a result was found in the cache."""
    misses: int
    """How often it was not, and had to be computed."""
    maxsize: int | None
    """The largest number of results that the cache can hold, or ``None``."""
    currsize: int
    """The number of results in the cache."""


def info() -> dict[str, CacheInfo]:
    """Return the statistics of every cache.

    Returns
    -------
    dict[str, CacheInfo]
        For each cache, by name, a named tuple with these fields:

        - ``hits``: how often a result was found in the cache.
        - ``misses``: how often it was not, and had to be computed.
        - ``maxsize``: the largest number of results that the cache can hold, or
          ``None`` if there is no such number.
        - ``currsize``: the number of results in the cache.
    """
    return {name: cache.cache_info() for name, cache in list(_caches.items())}


def clear(name: str) -> None:
    """Empty one cache.

    Parameters
    ----------
    name : str
        The name of the cache, as in :func:`info`.

    Raises
    ------
    KeyError
        If there is no cache with this name.
    """
    _caches[name].cache_clear()


def clear_all() -> None:
    """Empty every cache that is in memory.

    This frees the memory that they use. Results on disk are kept. To delete
    those as well, use ``pyphi.cache.clear("disk.results")``.
    """
    for cache in list(_caches.values()):
        if not getattr(cache, "persistent", False):
            cache.cache_clear()


def cache[T](
    maxsize: int | None = None,
) -> Callable[[Callable[..., T]], functools._lru_cache_wrapper[T]]:
    """Return a decorator that keeps the results of a function in memory.

    It is :func:`functools.lru_cache`, except that :func:`info` lists the cache, under
    the module and name of the function, and :func:`clear_all` empties it.

    Parameters
    ----------
    maxsize : int, optional
        The largest number of results to keep. The one that has gone unused for longest
        is removed first. By default, all are kept.

    Returns
    -------
    callable
        The decorator, to be used as ``@cache()``.
    """

    def decorate(function: Callable[..., T]) -> functools._lru_cache_wrapper[T]:
        cached = functools.lru_cache(maxsize)(function)
        _caches[f"{function.__module__}.{function.__qualname__}"] = cached
        return cached

    return decorate


class ObjectCache:
    """A cache for results that belong to an object, and are deleted with it.

    Parameters
    ----------
    name : str
        The name under which :func:`info` lists the cache.
    limited : bool, optional
        Whether to add no more results while the process uses as much memory as
        ``pyphi.config.maximum_cache_memory_percentage`` allows (default ``True``).

    Notes
    -----
    Objects are distinguished by their identity, so two equal systems do not share their
    results. If two threads need the same result at the same time, both compute it.
    """

    def __init__(self, name: str, *, limited: bool = True) -> None:
        self._limited = limited
        self._results: dict[int, dict[Any, Any]] = {}
        self._hits = self._misses = 0
        _caches[name] = self

    def get(self, owner: Any, key: Any, compute: Callable[[], Any]) -> Any:
        """Return a result from the cache, or compute and store it.

        Parameters
        ----------
        owner : object
            The object that the result belongs to. The cache does not keep it alive.
        key : hashable
            What distinguishes the result from others for the same object.
        compute : callable
            A function without arguments that computes the result.
        """
        results = self._results.get(id(owner))
        if results is None:
            results = self._results.setdefault(id(owner), {})
            weakref.finalize(owner, self._results.pop, id(owner), None)
        result = results.get(key, _MISSING)
        if result is not _MISSING:
            self._hits += 1
            return result
        self._misses += 1
        result = compute()
        if not (self._limited and _resources.memory_full()):
            results[key] = result
        return result

    def cache_info(self) -> CacheInfo:
        """Return the statistics that :func:`info` describes."""
        size = sum(map(len, list(self._results.values())))
        return CacheInfo(self._hits, self._misses, None, size)

    def cache_clear(self) -> None:
        """Delete every result and reset the statistics."""
        for results in list(self._results.values()):
            results.clear()
        self._hits = self._misses = 0

    def forget(self, owner: Any) -> None:
        """Delete the results of one object."""
        self._results.get(id(owner), {}).clear()


def forget(owner: Any) -> None:
    """Delete the results of one object from every :class:`ObjectCache`.

    Parameters
    ----------
    owner : object
        A system or substrate.
    """
    for cache in list(_caches.values()):
        if isinstance(cache, ObjectCache):
            cache.forget(owner)


# This adds the cache on disk to the list, also before anything is computed. It comes
# last because it uses the names above.
from . import disk as disk  # noqa: E402
