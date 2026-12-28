# cache/cache_utils.py
"""The memory limit of the caches, and the store that keeps to it."""

from __future__ import annotations

import dataclasses
import os
import sys
import threading
import time
import weakref
from collections import namedtuple
from collections.abc import Callable
from collections.abc import Mapping
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from pyphi._cgroup import cgroup_hierarchy_dirs
from pyphi.conf import config
from pyphi.parallel._resources import job_memory_bytes

_CacheInfo = namedtuple(
    "CacheInfo",
    ["hits", "misses", "currsize", "nbytes", "evictions", "admissions", "rejections"],
    defaults=(0, 0, 0, 0),
)


@lru_cache(maxsize=1)
def _process_handle(pid: int) -> psutil.Process:
    """Return the ``psutil`` object for a process, which is slow to create."""
    return psutil.Process(pid)


def _cgroup_memory_limit(
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    self_cgroup: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Return the memory limit of the process's control group, or ``None``.

    A cluster's scheduler or a container sets such a limit, often on a group
    above that of the process. The smallest limit among these groups applies. A
    limit of ``max``, or one that is not below the memory of the computer,
    counts as none.

    Parameters
    ----------
    cgroup_root : pathlib.Path, optional
        Where the control groups are mounted.
    self_cgroup : pathlib.Path, optional
        The file that names the groups of the process.

    Returns
    -------
    int or None
        The limit in bytes. It is ``None`` if there is no limit or it cannot be
        read.
    """
    v2, v1 = cgroup_hierarchy_dirs(
        "memory",
        cgroup_root=cgroup_root,
        self_cgroup=self_cgroup,
    )
    candidates = [
        *(group / "memory.max" for group in v2),
        *(group / "memory.limit_in_bytes" for group in v1),
    ]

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


def _dask_memory_limit() -> int | None:
    """Return the memory limit of the Dask worker in this process, or ``None``."""
    distributed = sys.modules.get("distributed")
    if distributed is None:
        return None
    try:
        return distributed.get_worker().memory_manager.memory_limit
    except ValueError:  # There is no worker here.
        return None


@lru_cache(maxsize=1)
def memory_limit_bytes() -> int:
    """Return how much memory the process may use, in bytes.

    This is the smallest of the memory of the computer, the memory limit of a
    container, the allocation of a Slurm or HTCondor job, and the limit of a
    Dask worker. It is read once.
    """
    limits = (
        psutil.virtual_memory().total,
        _cgroup_memory_limit(),
        job_memory_bytes(),
        _dask_memory_limit(),
    )
    return min(limit for limit in limits if limit)


def memory_full():
    """Whether the process uses so much memory that the caches should not grow.

    The limit is ``pyphi.config.memory_ceiling_bytes`` if that is set. Otherwise
    it is ``pyphi.config.memory_ceiling_percentage`` of
    :func:`memory_limit_bytes`.
    """
    return _governor.resident_bytes() >= _ceiling_bytes()


# Set only during a task in a local process pool. Keep the runtime
# allowance separate from the configuration recorded on scientific results.
_worker_share: ContextVar[int | None] = ContextVar("pyphi_worker_share", default=None)


def _local_worker_share(num_workers: int, settings: Any) -> int | None:
    """Return how much memory each worker process may use before its caches stop growing.

    The workers share what the main process leaves of the limit. Returns
    ``None`` if ``memory_ceiling_bytes`` is set, because that already applies to
    each process.
    """
    if settings.memory_ceiling_bytes is not None:
        return None
    return max(0, _ceiling_bytes(settings) - _governor.resident_bytes()) // num_workers


def _ceiling_bytes(settings: Any = None) -> int:
    if settings is None:
        settings = config.infrastructure
    if settings.memory_ceiling_bytes is not None:
        return settings.memory_ceiling_bytes
    ceiling = memory_limit_bytes() * settings.memory_ceiling_percentage // 100
    share = _worker_share.get()
    return ceiling if share is None else min(share, ceiling)


_lock = threading.RLock()


_ENTRY_OVERHEAD_BYTES = 512
"""The estimated size of an entry apart from its value.

It covers the key, the value object and the place in the dictionary. Measuring
each key would take longer than it is worth."""

_ARRAY_DIM_BYTES = 16
"""The size of the shape and stride of an array, for each dimension."""

_MISSING = object()


def _ndarray_weight(value: np.ndarray) -> int:
    """Return the size of the memory that an array keeps in use, in bytes."""
    owner = value
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    return _ARRAY_DIM_BYTES * value.ndim + owner.nbytes


def entry_weight(value: Any) -> int:
    """Return the estimated size of a cache entry in bytes, including its key.

    The arrays inside a value are included, whether it is a sequence, a mapping,
    a set or a dataclass. A view of an array counts with the full size of the
    array that it belongs to, because it keeps that array in memory. If both are
    in a cache, the array is counted twice, so the estimate can be too high.

    Parameters
    ----------
    value : object
        The cached value.

    Returns
    -------
    int
        The size.
    """
    if isinstance(value, np.ndarray):
        return _ENTRY_OVERHEAD_BYTES + _ndarray_weight(value)
    if isinstance(value, list | tuple):
        return _ENTRY_OVERHEAD_BYTES + sum(map(_element_weight, value))
    if isinstance(value, Mapping):
        return _ENTRY_OVERHEAD_BYTES + _element_weight(value, 0)
    if isinstance(value, set | frozenset):
        return _ENTRY_OVERHEAD_BYTES + _element_weight(value, 0)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _ENTRY_OVERHEAD_BYTES + _element_weight(value, 0)
    return _ENTRY_OVERHEAD_BYTES


_SEQUENCE_HEADER_BYTES = 56
"""The size of an empty tuple or list."""

_MAPPING_HEADER_BYTES = 240
"""The size of an empty dictionary or set."""

_POINTER_BYTES = 8

_SCALAR_BYTES = 32
"""The size that is assumed for a number or any other small value.

Python keeps only one copy of each small integer, so the estimate is too high
for a table of indices. It is too high for all entries alike, and only their
relative sizes matter."""

_MAX_WEIGHT_DEPTH = 4


def _element_weight(element: Any, depth: int = 0) -> int:
    """Return the estimated size of a value inside a container.

    Containers inside it are followed for a few levels.
    """
    if isinstance(element, np.ndarray):
        return _ndarray_weight(element)
    if depth < _MAX_WEIGHT_DEPTH:
        if isinstance(element, tuple | list):
            return (
                _SEQUENCE_HEADER_BYTES
                + _POINTER_BYTES * len(element)
                + sum(_element_weight(x, depth + 1) for x in element)
            )
        if isinstance(element, Mapping):
            return _MAPPING_HEADER_BYTES + sum(
                _element_weight(k, depth + 1) + _element_weight(v, depth + 1)
                for k, v in element.items()
            )
        if isinstance(element, set | frozenset):
            return _MAPPING_HEADER_BYTES + sum(
                _element_weight(x, depth + 1) for x in element
            )
        if dataclasses.is_dataclass(element) and not isinstance(element, type):
            return _SEQUENCE_HEADER_BYTES + sum(
                _element_weight(getattr(element, f.name), depth + 1)
                for f in dataclasses.fields(element)
            )
    return _SCALAR_BYTES


class _Slot:
    """A cache entry, with its size and whether it was used recently."""

    __slots__ = ("key", "referenced", "value", "weight")

    def __init__(self, key: Any, value: Any, weight: int) -> None:
        self.key = key
        self.value = value
        self.weight = weight
        self.referenced = False


class _MemoryGovernor:
    """Divides the memory for caches among all the caches of the process."""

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
        """Return the memory that the process uses, measured at most every 50 ms."""
        now = time.monotonic()
        pid = os.getpid()
        with _lock:
            if now >= self.next_sample or pid != self.pid:
                self.rss = _process_handle(pid).memory_info().rss
                self.next_sample = now + 0.05
                self.pid = pid
            return self.rss

    def on_clear(self, freed_bytes: int) -> None:
        """Take note that a cache was emptied. The lock must be held."""
        self.occupied = max(0, self.occupied - freed_bytes)
        self.budget = None
        self.sample = -1.0
        self.next_sample = 0.0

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
                if donor.nbytes <= 0:
                    break
                self.occupied -= donor.evict_oldest()
        self.occupied += charge
        return fits


_governor = _MemoryGovernor()


class ByteBoundedStore:
    """The entries of a cache, which make room for new ones when memory is short.

    All of these stores share the limit that :func:`memory_full` describes. Once
    it is reached, an entry is added only if older ones can be removed, starting
    with the store that uses the most memory.

    Parameters
    ----------
    on_evict : callable, optional
        Called with the key of each entry that is removed to make room.

    Attributes
    ----------
    data : dict
        The entries.

    Notes
    -----
    Reading does not need a lock, so threads do not wait for one another.

    Entries are considered for removal in the order in which they were added.
    One that was used since it was last considered is kept and moves to the end
    of the queue. This is the CLOCK algorithm, which approximates the removal of
    the least recently used entry.
    """

    lock = _lock

    def __init__(self, *, on_evict: Callable[[Any], None] | None = None) -> None:
        self.data: dict[Any, Any] = {}
        self._entries: dict[Any, _Slot] = {}
        self._store_lock = threading.RLock()
        self._on_evict = on_evict
        self.evictions = self.admissions = self.rejections = 0
        self.generation = 0
        self._weight = 0
        with self.lock:
            _governor.stores.add(self)

    @property
    def nbytes(self) -> int:
        """The estimated size of the entries, in bytes."""
        return self._weight

    def metrics(self) -> tuple[int, int, int, int]:
        """Return the size in bytes and the evictions, admissions and rejections."""
        return self.nbytes, self.evictions, self.admissions, self.rejections

    def lookup(self, key: Any) -> Any:
        """Return an entry and mark it as used. If it is missing, return ``_MISSING``."""
        slot = self._entries.get(key)
        if slot is None:
            return _MISSING
        if not slot.referenced:
            slot.referenced = True
        return slot.value

    def admit(self, key: Any, value: Any) -> bool:
        """Add an entry, if there is room for it.

        Returns ``True`` if it was added, and ``False`` if it did not fit or was
        already there.
        """
        if key in self._entries:
            return False
        weight = entry_weight(value)
        with self.lock, self._store_lock:
            if key in self._entries:
                # Another worker admitted this same miss while it computed.
                return False
            if _governor.make_room(weight):
                slot = _Slot(key, value, weight)
                self._entries[key] = slot
                self.data[key] = value
                self._weight += weight
                self.admissions += 1
                return True
            self.rejections += 1
            return False

    def evict_oldest(self) -> int:
        """Remove the first entry not used recently, and return its size in bytes."""
        with self._store_lock:
            while self.data:
                key = next(iter(self.data))
                slot = self._entries[key]
                if slot.referenced:
                    slot.referenced = False
                    # Move to the tail of the insertion-ordered dict for a second chance.
                    val = self.data.pop(key)
                    self.data[key] = val
                    continue
                self.data.pop(key)
                self._entries.pop(key)
                self._weight -= slot.weight
                self.evictions += 1
                if self._on_evict is not None:
                    self._on_evict(key)
                return slot.weight
            return 0

    def discard(self, key: Any) -> None:
        """Remove an entry, if it is there."""
        with self._store_lock:
            slot = self._entries.pop(key, None)
            if slot is not None:
                self.data.pop(key, None)
                self._weight -= slot.weight

    def clear(self) -> None:
        """Remove every entry and reset the statistics."""
        with self.lock:
            with self._store_lock:
                freed = self._weight
                self.generation += 1
                self.data.clear()
                self._entries.clear()
                self.evictions = self.admissions = self.rejections = 0
                self._weight = 0
            _governor.on_clear(freed)


class _HashedSeq(list):
    """A list that computes its hash only once.

    A key is hashed several times when it is not found in the cache.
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
    """Return the key for a call with these arguments.

    A single argument of a simple type is used as the key itself, which saves
    memory and time.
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
