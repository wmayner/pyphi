"""Process-local registry of cache policies.

Every PyPhi cache (kernel, module-level, instance-level) registers a
``CachePolicy`` adapter here at construction time. The registry exposes
a uniform ``info()`` / ``clear_all()`` / ``clear(name)`` surface,
re-exported from :mod:`pyphi.cache`.

Registrations are process-local. Worker threads share the in-memory caches.
"""

from __future__ import annotations

from .cache_utils import _CacheInfo
from .cache_utils import _lock
from .policy import CachePolicy

_registry: dict[str, CachePolicy] = {}


def register(policy: CachePolicy) -> None:
    """Register a cache policy. Replaces silently on duplicate name."""
    with _lock:
        _registry[policy.name] = policy


def unregister(name: str) -> None:
    """Remove a registration. ``KeyError`` if name unknown."""
    with _lock:
        del _registry[name]


def info() -> dict[str, _CacheInfo]:
    """Return per-cache stats for every registered policy."""
    with _lock:
        policies = dict(_registry)
    return {name: policy.info() for name, policy in policies.items()}


def clear_all() -> None:
    """Clear every registered in-memory cache.

    A policy whose ``persistent`` attribute is true (the durable on-disk
    result store) is skipped: this function's purpose is recovering memory,
    not discarding saved results. Clear a persistent cache explicitly with
    :func:`clear`.
    """
    with _lock:
        policies = list(_registry.values())
    for policy in policies:
        if not getattr(policy, "persistent", False):
            policy.clear()


def clear(name: str) -> None:
    """Clear one named cache. ``KeyError`` if unknown."""
    with _lock:
        policy = _registry[name]
    policy.clear()
