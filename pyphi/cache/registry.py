"""The list of the caches in this process.

PyPhi's caches are added to it when they are created. The functions are also
available from :mod:`pyphi.cache`.
"""

from __future__ import annotations

from .cache_utils import _CacheInfo
from .cache_utils import _lock
from .policy import CachePolicy

_registry: dict[str, CachePolicy] = {}


def register(policy: CachePolicy) -> None:
    """Add a cache to those that :func:`info` lists and :func:`clear_all` empties.

    Parameters
    ----------
    policy : CachePolicy
        The cache. It takes the place of any cache with the same name.
    """
    with _lock:
        _registry[policy.name] = policy


def unregister(name: str) -> None:
    """Remove a cache from the list, without emptying it.

    Parameters
    ----------
    name : str
        The name of the cache.

    Raises
    ------
    KeyError
        If there is no cache with this name.
    """
    with _lock:
        del _registry[name]


def info() -> dict[str, _CacheInfo]:
    """Return the statistics of every cache.

    Returns
    -------
    dict[str, CacheInfo]
        For each cache, by name, a named tuple with these fields:

        - ``hits``: how often a result was found in the cache.
        - ``misses``: how often it was not, and had to be computed.
        - ``currsize``: the number of results in the cache.
        - ``nbytes``: their size in bytes, which is an estimate for caches in
          memory.
        - ``evictions``: how many results were removed to make room for others.
        - ``admissions``: how many results were added.
        - ``rejections``: how many were not added, because there was no room.

        The last four are 0 for caches that do not record them.
    """
    with _lock:
        policies = dict(_registry)
    return {name: policy.info() for name, policy in policies.items()}


def clear_all() -> None:
    """Empty every cache that is in memory.

    This frees the memory that they use. Results on disk are kept. To delete
    those as well, use ``pyphi.cache.clear("disk.results")``.
    """
    with _lock:
        policies = list(_registry.values())
    for policy in policies:
        if not getattr(policy, "persistent", False):
            policy.clear()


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
    with _lock:
        policy = _registry[name]
    policy.clear()
