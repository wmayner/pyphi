"""What a cache needs so that :mod:`pyphi.cache` can list and empty it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from typing import Protocol
from typing import runtime_checkable

from .cache_utils import _CacheInfo
from .cache_utils import _lock


@runtime_checkable
class CachePolicy(Protocol):
    """A cache that :mod:`pyphi.cache` can list and empty.

    It is a protocol: any object with these members can be registered with
    :func:`pyphi.cache.register`. If it also has a ``persistent`` attribute that
    is true, :func:`pyphi.cache.clear_all` does not empty it.

    Attributes
    ----------
    name : str
        The name of the cache.
    """

    name: str

    def info(self) -> _CacheInfo:
        """Return the statistics that :func:`pyphi.cache.info` describes."""
        ...

    def clear(self) -> None:
        """Remove every entry."""
        ...


@dataclass
class _DictCacheAdapter:
    """A :class:`CachePolicy` for a cache whose entries are in a dictionary.

    Attributes
    ----------
    name : str
        The name of the cache.
    backing : dict
        The entries.
    stats : callable
        Returns the numbers of hits and misses.
    weigh : callable, optional
        Returns the size in bytes, and the numbers of evictions, admissions and
        rejections. Without it, these are 0.
    reset : callable, optional
        Empties the cache and resets its statistics. A cache with a memory limit
        needs this, because it also keeps track of its size. Without it, only
        ``backing`` is emptied.
    """

    name: str
    backing: dict[Any, Any]
    stats: Callable[[], tuple[int, int]]
    weigh: Callable[[], tuple[int, int] | tuple[int, int, int, int]] | None = None
    reset: Callable[[], None] | None = None

    def info(self) -> _CacheInfo:
        with _lock:
            hits, misses = self.stats()
            stats = self.weigh() if self.weigh else ()
            return _CacheInfo(hits, misses, len(self.backing), *stats)

    def clear(self) -> None:
        if self.reset is not None:
            self.reset()
        else:
            self.backing.clear()


@dataclass
class _FunctoolsCacheAdapter:
    """A :class:`CachePolicy` for a function with ``functools.lru_cache``."""

    name: str
    cached_fn: Any

    def info(self) -> _CacheInfo:
        ci = self.cached_fn.cache_info()
        return _CacheInfo(ci.hits, ci.misses, ci.currsize)

    def clear(self) -> None:
        self.cached_fn.cache_clear()
