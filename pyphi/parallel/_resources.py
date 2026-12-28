# pyright: strict
"""The cores and memory of a process, and environment variables for its workers."""

import os
import sys
import time
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import psutil

from pyphi._cgroup import cgroup_hierarchy_dirs
from pyphi.conf import config

_DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
_DEFAULT_SELF_CGROUP = Path("/proc/self/cgroup")
_V1_CPU_MOUNTS = ("cpu", "cpu,cpuacct", "cpuacct,cpu")
_default_cgroup_cpu_cache: dict[int, int | None] = {}

BLAS_ENV = dict.fromkeys(
    (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ),
    "1",
)


def _positive_int(raw: str | None) -> int | None:
    try:
        value = int(raw or "")
    except ValueError:
        return None
    return value if value > 0 else None


def _condor_machine_ad(attribute: str) -> int | None:
    """Return a number from the machine ad of an HTCondor job, or ``None``."""
    path = os.environ.get("_CONDOR_MACHINE_AD")
    if path:
        try:
            for line in Path(path).read_text().splitlines():
                name, _, value = line.partition("=")
                if name.strip().lower() == attribute:
                    return _positive_int(value)
        except OSError:
            pass
    return None


def _read_cgroup_cpu_limit(root: Path, membership: Path) -> int | None:
    """Return the lowest CPU quota in the control group files, or ``None``."""
    v2, v1 = cgroup_hierarchy_dirs(
        "cpu",
        v1_mounts=_V1_CPU_MOUNTS,
        cgroup_root=root,
        self_cgroup=membership,
    )
    limits: list[int] = []
    for group in v2:
        try:
            quota, period = (group / "cpu.max").read_text().split()
        except (OSError, ValueError):
            continue
        q, p = _positive_int(quota), _positive_int(period)
        if q is not None and p is not None:
            limits.append((q + p - 1) // p)
    for group in v1:
        try:
            quota = (group / "cpu.cfs_quota_us").read_text()
            period = (group / "cpu.cfs_period_us").read_text()
        except (OSError, ValueError):
            continue
        q, p = _positive_int(quota), _positive_int(period)
        if q is not None and p is not None:
            limits.append((q + p - 1) // p)
    return min(limits, default=None)


def _cgroup_cpu_limit(
    root: Path = _DEFAULT_CGROUP_ROOT,
    membership: Path = _DEFAULT_SELF_CGROUP,
) -> int | None:
    """Return the CPU quota of the process's control group or of one above it.

    The quota is rounded up to whole cores. It is ``None`` if there is no quota.
    """
    if root == _DEFAULT_CGROUP_ROOT and membership == _DEFAULT_SELF_CGROUP:
        pid = os.getpid()
        if pid in _default_cgroup_cpu_cache:
            return _default_cgroup_cpu_cache[pid]
        limit = _read_cgroup_cpu_limit(root, membership)
        _default_cgroup_cpu_cache.clear()
        _default_cgroup_cpu_cache[pid] = limit
        return limit
    return _read_cgroup_cpu_limit(root, membership)


def cpu_budget() -> int:
    """Return how many cores the process may use.

    This is the smallest of the number of cores of the computer, the CPU
    affinity, the allocation of a Slurm or HTCondor job, and the CPU quota of a
    container.
    """
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity:
                limits.append(affinity)
        except OSError:
            pass
    limits.extend(
        limit
        for limit in (
            _positive_int(os.environ.get("SLURM_CPUS_PER_TASK")),
            _positive_int(os.environ.get("_CONDOR_REQUEST_CPUS")),
            _condor_machine_ad("cpus"),
            _cgroup_cpu_limit(),
        )
        if limit is not None
    )
    return min(limits)


def _job_memory_limit() -> int | None:
    """Return the memory of the Slurm or HTCondor job that runs this process.

    It is ``None`` outside such a job.
    """
    per_core = _positive_int(os.environ.get("SLURM_MEM_PER_CPU"))
    cores = _positive_int(os.environ.get("SLURM_CPUS_ON_NODE"))
    megabytes = (
        _positive_int(os.environ.get("SLURM_MEM_PER_NODE"))
        or (per_core * cores if per_core and cores else None)
        or _condor_machine_ad("memory")
    )
    return megabytes * 1024**2 if megabytes else None


def _cgroup_memory_limit(
    root: Path = _DEFAULT_CGROUP_ROOT,
    membership: Path = _DEFAULT_SELF_CGROUP,
) -> int | None:
    """Return the memory limit of the process's control group or of one above it.

    A cluster's scheduler or a container sets such a limit. It is ``None`` if there is
    no limit.
    """
    v2, v1 = cgroup_hierarchy_dirs("memory", cgroup_root=root, self_cgroup=membership)
    files = [group / "memory.max" for group in v2]
    files += [group / "memory.limit_in_bytes" for group in v1]
    limits: list[int] = []
    for file in files:
        try:
            limit = _positive_int(file.read_text())
        except OSError:
            continue
        if limit is not None:  # Version 2 writes "max" if there is no limit.
            limits.append(limit)
    return min(limits, default=None)


def _dask_memory_limit() -> int | None:
    """Return the memory limit of the Dask worker in this process, or ``None``."""
    distributed = sys.modules.get("distributed")
    if distributed is None:
        return None
    try:
        return distributed.get_worker().memory_manager.memory_limit
    except ValueError:  # There is no worker here.
        return None


@cache
def memory_limit() -> int:
    """Return how much memory the process may use, in bytes.

    This is the smallest of the memory of the computer, the memory limit of a
    container, the allocation of a Slurm or HTCondor job, and the limit of a
    Dask worker. It is read once.
    """
    limits = (
        psutil.virtual_memory().total,
        _cgroup_memory_limit(),
        _job_memory_limit(),
        _dask_memory_limit(),
    )
    return min(limit for limit in limits if limit)


_memory_sample = (0.0, 0)


def memory_in_use() -> int:
    """Return how much memory the process uses, in bytes, measured every 50 ms."""
    global _memory_sample  # noqa: PLW0603
    due, in_use = _memory_sample
    now = time.monotonic()
    if now >= due:
        in_use = psutil.Process().memory_info().rss
        _memory_sample = now + 0.05, in_use
    return in_use


worker_share: ContextVar[int | None] = ContextVar("pyphi_worker_share", default=None)
"""The memory that this process may use before its caches stop growing.

It is set in a worker process while that process runs something, and not in the settings,
because those are recorded with results.
"""


def memory_ceiling() -> int:
    """Return the memory that the process may use before its caches stop growing.

    This is ``pyphi.config.memory_ceiling_bytes`` if that is set. Otherwise it is
    ``pyphi.config.memory_ceiling_percentage`` of :func:`memory_limit`, or the share
    of a worker process if that is less.
    """
    settings = config.infrastructure
    if settings.memory_ceiling_bytes is not None:
        return settings.memory_ceiling_bytes
    ceiling = memory_limit() * settings.memory_ceiling_percentage // 100
    share = worker_share.get()
    return ceiling if share is None else min(share, ceiling)


def memory_full() -> bool:
    """Return whether the process uses so much memory that its caches should not grow."""
    return memory_in_use() >= memory_ceiling()


def share_memory(workers: int) -> int | None:
    """Return :data:`worker_share` for each of several worker processes.

    They share what this process leaves of the memory. It is ``None`` if
    ``pyphi.config.memory_ceiling_bytes`` is set, because that applies to each process.
    """
    if config.infrastructure.memory_ceiling_bytes is not None:
        return None
    return max(0, memory_ceiling() - memory_in_use()) // workers


def get_num_processes() -> int:
    """Return how many worker processes or threads PyPhi uses.

    This is ``pyphi.config.parallel_workers``, but at most the number of
    available cores, and at most the environment variable
    ``PYPHI_PARALLEL_WORKERS`` if that is set. A negative value counts down from
    the available cores: ``-1`` is all of them, ``-2`` is all but one, and so
    on. A cluster job, a container or CPU affinity can make fewer cores
    available than the computer has.

    Returns
    -------
    int
        The number of workers, at least 1.

    Raises
    ------
    ValueError
        If ``parallel_workers`` is negative and leaves no cores.
    """
    available = cpu_budget()
    requested = config.infrastructure.parallel_workers
    count = available + requested + 1 if requested < 0 else requested
    if count <= 0:
        raise ValueError(
            "Invalid parallel_workers; negative value is too negative: "
            f"requesting {count} workers, {available} CPUs available."
        )
    cap = _positive_int(os.environ.get("PYPHI_PARALLEL_WORKERS"))
    return min(count, available, cap if cap is not None else available)
