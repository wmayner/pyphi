# pyright: strict
"""The cores and memory of a process, and environment variables for its workers."""

import os
from pathlib import Path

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


def job_memory_bytes() -> int | None:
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
