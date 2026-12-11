# cache/cache_utils.py
"""Common utilities for caching."""

from __future__ import annotations

import os
import threading
import time
import weakref
from collections import OrderedDict
from collections import namedtuple
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from pyphi.conf import config

_CacheInfo = namedtuple(
    "CacheInfo",
    ["hits", "misses", "currsize", "nbytes", "evictions"],
    defaults=(0, 0),
)


@lru_cache(maxsize=1)
def _process_handle(pid: int) -> psutil.Process:
    """The psutil handle for ``pid``, kept for reuse.

    Constructing the handle is far more expensive than reading resident
    memory from an existing one. A forked child obtains its own handle.
    """
    return psutil.Process(pid)


def _cgroup_memory_limit(
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    self_cgroup: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Resident-memory limit of this process's cgroup, or ``None`` if unconfined.

    Reads the memory limit at the process's own group and at every ancestor
    group up to the hierarchy root — ``memory.max`` under cgroup v2,
    ``memory.limit_in_bytes`` under v1 — and returns the smallest one found.
    An ancestor's limit binds every group below it, and scheduler-managed
    layouts (Slurm, systemd slices) commonly place the limit on a parent
    rather than on the process's own leaf group. A literal ``max``, or a value
    at or above total physical memory, means no limit at that level — cgroup
    v1 represents "unlimited" as a number near the word size rather than as a
    sentinel.

    Parameters
    ----------
    cgroup_root : pathlib.Path, optional
        Mount point of the cgroup hierarchy.
    self_cgroup : pathlib.Path, optional
        The file naming this process's groups.

    Returns
    -------
    int or None
        The limit in bytes, or ``None`` when the process may use the whole
        machine or the limit cannot be read.
    """
    candidates: list[Path] = []

    def walk_to_root(base: Path, relative: str, filename: str) -> None:
        """Collect ``filename`` at the group and at every ancestor group."""
        node = base / relative if relative else base
        while True:
            candidates.append(node / filename)
            if node in (base, node.parent):
                break
            node = node.parent

    try:
        for line in self_cgroup.read_text().splitlines():
            hierarchy, _, remainder = line.partition(":")
            controllers, _, relative = remainder.partition(":")
            relative = relative.strip().lstrip("/")
            if hierarchy == "0" and not controllers:
                walk_to_root(cgroup_root, relative, "memory.max")
            elif "memory" in controllers.split(","):
                walk_to_root(cgroup_root / "memory", relative, "memory.limit_in_bytes")
    except OSError:
        pass
    # The hierarchy root as seen from inside a container's cgroup namespace,
    # reachable even when the process's own groups cannot be read.
    candidates.append(cgroup_root / "memory.max")
    candidates.append(cgroup_root / "memory" / "memory.limit_in_bytes")

    total = psutil.virtual_memory().total
    limits = []
    for path in candidates:
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue  # "max" under v2
        if 0 < value < total:
            limits.append(value)
    return min(limits) if limits else None


@lru_cache(maxsize=1)
def memory_limit_bytes() -> int:
    """Resident memory this process may use.

    The process's cgroup allowance when it is confined to less than the
    machine — a scheduler-managed job, a container, a cgroup — and total
    physical memory otherwise. Cached, since the allowance is fixed when the
    process starts.
    """
    limit = _cgroup_memory_limit()
    return limit if limit is not None else psutil.virtual_memory().total


def memory_full():
    """Check if the memory is too full for further caching.

    Measures resident memory against ``memory_ceiling_bytes`` when that
    is set, and otherwise against ``memory_ceiling_percentage`` of the
    memory this process may use (see :func:`memory_limit_bytes`) — which is the
    machine's total only when the process is free to use all of it.
    """
    return _governor.resident_bytes() >= _ceiling_bytes()


def _ceiling_bytes() -> int:
    settings = config.infrastructure
    if settings.memory_ceiling_bytes is not None:
        return settings.memory_ceiling_bytes
    return memory_limit_bytes() * settings.memory_ceiling_percentage // 100


_lock = threading.RLock()


_ENTRY_OVERHEAD_BYTES = 512
"""Non-payload cost of one entry: its key, the value object, and a dict slot.

One constant rather than a per-entry measurement, since sizing each key exactly
would cost more than the admission it informs.
"""

_ARRAY_DIM_BYTES = 16
"""Per-dimension cost of an ndarray's shape and strides, one intp each."""

_MISSING = object()


def entry_weight(value: Any) -> int:
    """Estimated bytes one cached value occupies, including its key and slot.

    An ndarray view keeps its whole underlying buffer alive, and the cache may be that
    buffer's only owner, so a view is charged the buffer of the array it derives from. A
    base that is itself also cached is then charged twice, so the estimate is
    conservative. A sequence — the combinatorial index tables are lists of tuples — is
    charged per element, since its cost is the elements rather than any single buffer.
    """
    if isinstance(value, np.ndarray):
        owner = value
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        return _ENTRY_OVERHEAD_BYTES + _ARRAY_DIM_BYTES * value.ndim + owner.nbytes
    if isinstance(value, list | tuple):
        return _ENTRY_OVERHEAD_BYTES + sum(map(_element_weight, value))
    return _ENTRY_OVERHEAD_BYTES


_SEQUENCE_HEADER_BYTES = 56
"""Object header of a tuple or list, before its element pointers."""

_POINTER_BYTES = 8

_SCALAR_BYTES = 32
"""A small int or similar leaf, counted once rather than by identity.

Small integers are interned, so charging each occurrence overstates a table of
index tuples. The overstatement is uniform across entries, which is what the
bound compares.
"""

_MAX_WEIGHT_DEPTH = 4


def _element_weight(element: Any, depth: int = 0) -> int:
    """Bytes one element of a cached sequence occupies.

    Recurses through nested sequences to a fixed depth, since the index tables
    nest two or three levels.
    """
    if depth < _MAX_WEIGHT_DEPTH and isinstance(element, tuple | list):
        return (
            _SEQUENCE_HEADER_BYTES
            + _POINTER_BYTES * len(element)
            + sum(_element_weight(x, depth + 1) for x in element)
        )
    return _SCALAR_BYTES


class _MemoryGovernor:
    """Share the process's available cache bytes among all live stores."""

    def __init__(self) -> None:
        self.stores: weakref.WeakSet[ByteBoundedStore] = weakref.WeakSet()
        self.budget: int | None = None
        self.sample = -1.0
        self.sample_weight = 0
        self.occupied = 0
        self.next_sample = 0.0
        self.pid = -1
        self.rss = 0

    def resident_bytes(self) -> int:
        """Sample RSS every 50 ms, refreshing immediately after fork."""
        now = time.monotonic()
        pid = os.getpid()
        with _lock:
            if now >= self.next_sample or pid != self.pid:
                self.rss = _process_handle(pid).memory_info().rss
                self.next_sample = now + 0.05
                self.pid = pid
            return self.rss

    def make_room(self, weight: int) -> bool:
        ceiling = _ceiling_bytes()
        full = memory_full()
        if self.sample != self.next_sample:
            self.occupied = sum(s.nbytes for s in self.stores)
            self.sample_weight = self.occupied
            self.sample = self.next_sample
        if full:
            if self.budget is None:
                self.budget = sum(s.nbytes for s in self.stores)
            allowance = min(ceiling, self.budget)
        else:
            self.budget = None
            # A ceiling change takes effect immediately. All writes since
            # the RSS sample share the headroom measured at that sample.
            allowance = min(ceiling, self.sample_weight + max(0, ceiling - self.rss))

        fits = weight <= allowance
        charge = weight if fits else 0
        if self.occupied + charge > allowance:
            # Discards, clears and store destruction can have released some
            # of the bytes charged since the last sample.
            stores = list(self.stores)
            self.occupied = sum(s.nbytes for s in stores)
            while self.occupied + charge > allowance:
                donor = max(stores, key=lambda s: s.nbytes)
                self.occupied -= donor.evict_oldest()
        self.occupied += charge
        return fits


_governor = _MemoryGovernor()


class ByteBoundedStore:
    """A byte-weighted LRU store sharing the process-wide memory allowance.

    When resident memory reaches the configured ceiling, new entries displace
    the least recently used entries of the largest store. A newly active store
    can thus acquire space from an idle one.
    """

    lock = _lock

    def __init__(self, *, on_evict: Callable[[Any], None] | None = None) -> None:
        self.data: OrderedDict[Any, Any] = OrderedDict()
        self._weights: dict[Any, tuple[Any, int]] = {}
        self._on_evict = on_evict
        self.evictions = 0
        self.generation = 0
        self._weight = 0
        with self.lock:
            _governor.stores.add(self)

    @property
    def nbytes(self) -> int:
        """Estimated bytes held by this store's entries."""
        return self._weight

    def lookup(self, key: Any) -> Any:
        """Read and refresh an entry while holding the store lock."""
        entry = self._weights.get(key)
        if entry is None:
            return _MISSING
        # Recency and value lookups use the original key by identity. A
        # caller's equal but distinct key can be expensive to compare.
        stored_key, _ = entry
        self.data.move_to_end(stored_key)
        return self.data[stored_key]

    def admit(self, key: Any, value: Any) -> bool:
        """Store a computed miss if it fits the shared budget.

        Returns ``True`` if the entry was stored, ``False`` if it was already
        present or did not fit the budget.
        """
        with self.lock:
            if key in self.data:
                # Another worker admitted this same miss while it computed.
                return False
            weight = entry_weight(value)
            if _governor.make_room(weight):
                self._weights[key] = (key, weight)
                self._weight += weight
                self.data[key] = value
                return True
            return False

    def evict_oldest(self) -> int:
        """Free the least recently used entry under the governor lock."""
        key, _ = self.data.popitem(last=False)
        _, weight = self._weights.pop(key)
        self._weight -= weight
        self.evictions += 1
        if self._on_evict is not None:
            self._on_evict(key)
        return weight

    def discard(self, key: Any) -> None:
        """Remove an entry if present, crediting its original charge."""
        with self.lock:
            if self.data.pop(key, _MISSING) is not _MISSING:
                self._weight -= self._weights.pop(key)[1]

    def clear(self) -> None:
        with self.lock:
            self.generation += 1
            self.data.clear()
            self._weights.clear()
            self.evictions = 0
            self._weight = 0


class _HashedSeq(list):
    """This class guarantees that ``hash()`` will be called no more than once
    per element.  This is important because the ``lru_cache()`` will hash the
    key multiple times on a cache miss.
    """

    __slots__ = ("hashvalue",)

    def __init__(self, tup, hash=hash):
        super().__init__()
        self[:] = tup
        self.hashvalue = hash(tup)

    # ``list`` declares ``__hash__ = None``; this subclass is hashable.
    def __hash__(self):  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.hashvalue


def _make_key(
    args,
    kwds,
    typed,
    kwd_mark=(object(),),
    fasttypes=None,
    sorted=sorted,
    tuple=tuple,
    type=type,
    len=len,
):
    """Make a cache key from optionally typed positional and keyword arguments.

    The key is constructed in a way that is flat as possible rather than as a
    nested structure that would take more memory.

    If there is only a single argument and its data type is known to cache its
    hash value, then that argument is returned without a wrapper.  This saves
    space and improves lookup speed.
    """
    if fasttypes is None:
        fasttypes = {int, str, frozenset, type(None)}
    key = args
    sorted_items = None
    if kwds:
        sorted_items = sorted(kwds.items())
        key += kwd_mark
        for item in sorted_items:
            key += item
    if typed:
        key += tuple(type(v) for v in args)
        if kwds:
            assert sorted_items is not None  # Type narrowing: kwds is truthy
            key += tuple(type(v) for k, v in sorted_items)
    elif len(key) == 1 and type(key[0]) in fasttypes:
        return key[0]
    return _HashedSeq(key)
