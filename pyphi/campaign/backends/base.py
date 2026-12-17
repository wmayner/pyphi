"""Execution backend protocol and shared staging helpers for campaigns."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import warnings
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Protocol
from typing import runtime_checkable

from pyphi.campaign.models import CampaignManifest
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


def _copy_entry(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    if dst.exists():
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def stage_extra_files(
    directory: Path,
    code_files: Sequence[Path | str] = (),
    extra_files: Sequence[Path | str] = (),
) -> tuple[list[str], list[str]]:
    """Copy ``code_files`` into ``code/`` and ``extra_files`` into the campaign root.

    Returns ``(code_relpaths, extra_relpaths)`` relative to ``directory``.
    """
    directory = Path(directory).resolve()
    code_relpaths: list[str] = []
    extra_relpaths: list[str] = []

    if code_files:
        code_dir = directory / "code"
        code_dir.mkdir(exist_ok=True)
        seen_code: dict[str, Path] = {}
        for item in code_files:
            src = Path(item).resolve()
            if not src.exists():
                raise FileNotFoundError(f"code_file does not exist: {item}")
            if src.name in seen_code and seen_code[src.name] != src:
                raise ValueError(
                    f"duplicate code_files entry name {src.name!r}: "
                    f"{seen_code[src.name]} vs {src}"
                )
            seen_code[src.name] = src
            dst = code_dir / src.name
            _copy_entry(src, dst)
            code_relpaths.append(f"code/{src.name}")

    if extra_files:
        seen_extra: dict[str, Path] = {}
        for item in extra_files:
            src = Path(item).resolve()
            if not src.exists():
                raise FileNotFoundError(f"extra_file does not exist: {item}")
            try:
                rel = src.relative_to(directory)
                extra_relpaths.append(rel.as_posix())
                continue
            except ValueError:
                pass
            if src.name in _RESERVED_CAMPAIGN_NAMES:
                raise ValueError(
                    f"extra_file {src.name!r} collides with reserved campaign "
                    "directory entry"
                )
            if src.name in seen_extra and seen_extra[src.name] != src:
                raise ValueError(
                    f"duplicate extra_files entry name {src.name!r}: "
                    f"{seen_extra[src.name]} vs {src}"
                )
            seen_extra[src.name] = src
            dst = directory / src.name
            _copy_entry(src, dst)
            extra_relpaths.append(src.name)

    return code_relpaths, extra_relpaths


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
