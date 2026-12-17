"""Execution backend protocol and shared staging helpers for campaigns."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import warnings
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Protocol
from typing import runtime_checkable

from pyphi.campaign.integrity import STAGED_INPUTS
from pyphi.campaign.integrity import staged_digest
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.store import _lock_output
from pyphi.campaign.store import atomic_write_text
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = [
    "CampaignBackend",
    "format_env_pairs",
    "resolve_task_ids",
    "stage_extra_files",
    "warn_unshipped_callables",
]

_RESERVED_CAMPAIGN_NAMES = frozenset(
    {
        STAGED_INPUTS,
        ".stage.lock",
        "code",
        "logs",
        "manifest.json",
        "outputs",
        "pyphi.sbatch",
        "pyphi.sub",
        "remaining.txt",
        "run_task.sh",
        "scope.json.gz",
        "scope_report.json",
        "shared.msgpack.gz",
        "sia.json.gz",
        "substrates",
        "tasks",
    }
)


@runtime_checkable
class CampaignBackend(Protocol):
    """Protocol implemented by every campaign execution backend.

    Backends either execute tasks directly (implementing ``run`` — e.g.
    :class:`LocalBackend`, :class:`DaskBackend`) or generate scheduler
    submission artifacts (implementing ``stage`` and optionally ``submit`` —
    e.g. :class:`HTCondorBackend`, :class:`SlurmBackend`). All backends
    operate over the same scheduler-agnostic campaign directory.
    """

    @property
    def name(self) -> str:
        """Short identifier for this backend (e.g. ``'local'``, ``'htcondor'``)."""
        ...

    def stage(self, campaign: Campaign) -> list[Path]:
        """Write scheduler artifacts for ``campaign`` and return their paths."""
        ...


def format_env_pairs(env: Mapping[str, str]) -> str:
    """Format environment key/value pairs as space-separated ``K=V`` tokens."""
    return " ".join(f"{key}={value}" for key, value in env.items())


def resolve_task_ids(campaign: Campaign, task_ids: Sequence[int] | None) -> list[int]:
    """Resolve explicit or remaining task IDs to a sorted, validated list."""
    if task_ids is None:
        st = campaign.sync()
        return sorted(set(st.pending) | set(st.failed))
    n = campaign.n_tasks
    resolved: set[int] = set()
    for raw in task_ids:
        tid = int(raw)
        if tid < 0 or tid >= n:
            raise ValueError(
                f"task_id {tid} is out of range for campaign with {n} tasks"
            )
        resolved.add(tid)
    return sorted(resolved)


def stage_extra_files(
    directory: Path,
    code_files: Sequence[Path | str] = (),
    extra_files: Sequence[Path | str] = (),
) -> tuple[list[str], list[str]]:
    """Pin the first submission's code and data for all jobs and retries."""
    directory = directory.resolve()
    sources: dict[str, Path] = {}
    code: list[str] = []
    extra: list[str] = []
    for items, is_code in ((code_files, True), (extra_files, False)):
        for item in items:
            src = Path(item).resolve(strict=True)
            if src == directory or src in directory.parents:
                raise ValueError(f"cannot stage a parent of the campaign: {src}")
            if is_code:
                name = f"code/{src.name}"
            else:
                name = (
                    src.relative_to(directory).as_posix()
                    if src.is_relative_to(directory)
                    else src.name
                )
                root = Path(name).parts[0]
                if root in _RESERVED_CAMPAIGN_NAMES or root.startswith(
                    ("resolution_state-", "slurm-")
                ):
                    raise ValueError(
                        f"extra_file {name!r} collides with a reserved campaign path"
                    )
            if name in sources:
                if sources[name] != src:
                    raise ValueError(f"duplicate staged file name {name!r}")
                continue
            sources[name] = src
            (code if is_code else extra).append(name)

    record = directory / STAGED_INPUTS
    with (directory / ".stage.lock").open("ab") as lock:
        _lock_output(lock)
        digests = {name: staged_digest(src) for name, src in sources.items()}
        if record.exists():
            if digests != json.loads(record.read_text(encoding="utf-8")):
                raise ValueError(
                    "staged code or data changed; prepare a new campaign directory"
                )
        elif sources and any((directory / "outputs").rglob("task-*.json.gz")):
            raise ValueError(
                "cannot add staged files to a campaign with existing results"
            )
        for name, src in sources.items():
            dst = directory / name
            if not dst.exists() and not record.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.is_dir():
                    shutil.copytree(
                        src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
                    )
                else:
                    shutil.copy2(src, dst)
            if not dst.exists() or staged_digest(dst) != digests[name]:
                raise ValueError(f"staged input digest mismatch for {name}")
        if not record.exists():
            atomic_write_text(record, json.dumps(digests, sort_keys=True))
    return code, extra


def _module_is_bundled_or_installed(top_module: str) -> bool:
    if top_module == "pyphi" or top_module in sys.stdlib_module_names:
        return True
    try:
        spec = importlib.util.find_spec(top_module)
    except (ImportError, ValueError):
        return False
    if spec is None:
        return False
    origin = spec.origin or ""
    if not origin:
        locations = list(spec.submodule_search_locations or ())
        origin = locations[0] if locations else ""
    normalized = origin.replace("\\", "/")
    return "/site-packages/" in normalized or "/dist-packages/" in normalized


def warn_unshipped_callables(
    manifest: CampaignManifest,
    code_files: Sequence[Path | str] = (),
) -> None:
    """Warn if a callable comes from a local module missing from ``code_files``."""
    refs = [ref for ref in (manifest.compute_ref, manifest.fn_ref) if ref]
    if not refs:
        return
    staged_modules = {Path(p).stem for p in code_files} | {
        Path(p).name for p in code_files
    }
    for ref in refs:
        module_name = ref.partition(":")[0]
        top_module = module_name.partition(".")[0]
        if top_module in staged_modules:
            continue
        if _module_is_bundled_or_installed(top_module):
            continue
        warnings.warn(
            f"campaign callable {ref!r} comes from local module {top_module!r}, "
            "which is not in code_files; remote workers will fail to import it "
            "unless that module is installed in the worker environment or "
            "staged via code_files=[...]",
            PyPhiWarning,
            stacklevel=3,
        )
