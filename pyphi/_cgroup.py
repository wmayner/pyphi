# pyright: strict
"""Shared cgroup v1/v2 hierarchy path traversal.

Used by :mod:`pyphi.parallel._resources` (CPU quota) and
:mod:`pyphi.cache.cache_utils` (memory allowance) so both follow identical
parsing, ancestor-chain walking, and path-traversal guards.
"""

from __future__ import annotations

from pathlib import Path


def cgroup_hierarchy_dirs(
    controller: str,
    *,
    v1_mounts: tuple[str, ...] = (),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    self_cgroup: Path = Path("/proc/self/cgroup"),
) -> tuple[list[Path], list[Path]]:
    """Return ``(v2_dirs, v1_dirs)`` covering the process's group and ancestors.

    Parameters
    ----------
    controller : str
        cgroup v1 controller name to match (e.g. ``"cpu"`` or ``"memory"``).
    v1_mounts : tuple[str, ...], optional
        Mount directory names under ``cgroup_root`` for v1 controllers.
        Defaults to ``(controller,)``.
    cgroup_root : pathlib.Path, optional
        Mount point of the cgroup filesystem.
    self_cgroup : pathlib.Path, optional
        File listing the process's cgroup memberships (``/proc/self/cgroup``).

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        Deduplicated cgroup v2 directories and cgroup v1 directories, each
        including the hierarchy root so container-namespaced limits are always
        consulted even when ``self_cgroup`` cannot be read.
    """
    mounts = v1_mounts or (controller,)
    v2: list[Path] = [cgroup_root]
    v2_seen: set[Path] = {cgroup_root}
    v1: list[Path] = [cgroup_root / mount for mount in mounts]
    v1_seen: set[Path] = set(v1)

    try:
        lines = self_cgroup.read_text().splitlines()
    except OSError:
        return v2, v1

    for line in lines:
        hierarchy, _, rest = line.partition(":")
        controllers, delimiter, relative = rest.partition(":")
        if not delimiter:
            continue
        parts = Path(relative.strip().lstrip("/")).parts
        if ".." in parts:
            continue
        if hierarchy == "0" and not controllers:
            for depth in range(len(parts), 0, -1):
                candidate = cgroup_root.joinpath(*parts[:depth])
                if candidate not in v2_seen:
                    v2_seen.add(candidate)
                    v2.append(candidate)
        elif controller in controllers.split(","):
            for mount in mounts:
                base = cgroup_root / mount
                for depth in range(len(parts), 0, -1):
                    candidate = base.joinpath(*parts[:depth])
                    if candidate not in v1_seen:
                        v1_seen.add(candidate)
                        v1.append(candidate)

    return v2, v1
