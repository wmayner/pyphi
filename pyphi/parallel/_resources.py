# pyright: strict
"""CPU limits and environment settings shared by parallel workers."""

import os
from pathlib import Path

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


def _condor_cpus() -> int | None:
    """Read the CPU allocation of the execute slot from its machine ClassAd."""
    path = os.environ.get("_CONDOR_MACHINE_AD")
    if path:
        try:
            for line in Path(path).read_text().splitlines():
                name, _, value = line.partition("=")
                if name.strip().lower() == "cpus":
                    return _positive_int(value)
        except OSError:
            pass
    return None


def _cgroup_cpu_limit(
    root: Path = Path("/sys/fs/cgroup"),
    membership: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Return the tightest CPU quota at the process's group or an ancestor."""
    v2 = {root}
    v1 = {root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu"}
    try:
        groups = membership.read_text().splitlines()
    except OSError:
        groups = []
    for line in groups:
        hierarchy, _, rest = line.partition(":")
        controllers, delimiter, relative = rest.partition(":")
        if not delimiter:
            continue
        parts = Path(relative.lstrip("/")).parts
        if ".." in parts:
            continue
        if hierarchy == "0" and not controllers:
            v2.update(root.joinpath(*parts[:i]) for i in range(1, len(parts) + 1))
        elif "cpu" in controllers.split(","):
            v1.update(
                root / mount / Path(*parts[:i])
                for mount in ("cpu", "cpu,cpuacct", "cpuacct,cpu")
                for i in range(1, len(parts) + 1)
            )

    limits: list[int] = []
    for group in v2 | v1:
        try:
            if group in v2:
                quota, period = (group / "cpu.max").read_text().split()
            else:
                quota = (group / "cpu.cfs_quota_us").read_text()
                period = (group / "cpu.cfs_period_us").read_text()
        except (OSError, ValueError):
            continue
        q, p = _positive_int(quota), _positive_int(period)
        if q is not None and p is not None:
            limits.append((q + p - 1) // p)
    return min(limits, default=None)


def cpu_budget() -> int:
    """Return the available logical CPU budget for the current process."""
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
            _condor_cpus(),
            _cgroup_cpu_limit(),
        )
        if limit is not None
    )
    return min(limits)
