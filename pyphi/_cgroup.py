# pyright: strict
"""Where Linux keeps the CPU and memory limits of a process.

A container or a cluster's scheduler sets these limits by means of control
groups (cgroups), of which there are two versions.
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
    """Return the folders of the process's control groups and of all those above them.

    Parameters
    ----------
    controller : str
        The resource, ``"cpu"`` or ``"memory"``.
    v1_mounts : tuple of str, optional
        The folders in ``cgroup_root`` that version 1 can use for it. By
        default, only one with the name of the resource.
    cgroup_root : pathlib.Path, optional
        Where the control groups are mounted.
    self_cgroup : pathlib.Path, optional
        The file that names the groups of the process.

    Returns
    -------
    tuple of list of pathlib.Path
        The folders for version 2 and those for version 1. The highest folder is
        always included, because the limit of a container can be there, even if
        ``self_cgroup`` cannot be read.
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
