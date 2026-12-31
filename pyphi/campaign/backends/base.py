"""The campaign backend interface and shared helper functions."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import warnings
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Protocol
from typing import runtime_checkable

from pyphi._files import write_text
from pyphi.campaign.integrity import STAGED_INPUTS
from pyphi.campaign.integrity import staged_digest
from pyphi.campaign.models import CampaignManifest
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = [
    "CampaignBackend",
    "format_env_pairs",
    "resolve_task_ids",
    "run_submit_command",
    "stage_extra_files",
    "warn_unshipped_callables",
]

_RESERVED_CAMPAIGN_NAMES = frozenset(
    {
        STAGED_INPUTS,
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
    """The interface that a class needs in order to run campaigns.

    Every backend has a ``name`` and a ``stage`` method. One that runs tasks
    from this Python session, such as :class:`~pyphi.campaign.LocalBackend`,
    also has ``run(campaign, *, task_ids=None)``, which returns a
    :class:`~pyphi.campaign.CampaignStatus`. One that submits jobs, such as
    :class:`~pyphi.campaign.SlurmBackend`, can have ``submit(campaign)``, which
    returns a message.
    """

    @property
    def name(self) -> str:
        """A short name for the backend, such as ``"local"``."""
        ...

    def stage(self, campaign: Campaign) -> list[Path]:
        """Write the job files for a campaign's remaining tasks.

        Parameters
        ----------
        campaign : Campaign
            The campaign.

        Returns
        -------
        list of Path
            The files written, or an empty list if the backend does not require
            any.
        """
        ...


def format_env_pairs(env: Mapping[str, str]) -> str:
    """Join environment variables as ``NAME=value`` pairs separated by spaces."""
    return " ".join(f"{key}={value}" for key, value in env.items())


def resolve_task_ids(campaign: Campaign, task_ids: Sequence[int] | None) -> list[int]:
    """Return the tasks to run, in order.

    Parameters
    ----------
    campaign : Campaign
        The campaign.
    task_ids : sequence of int or None
        The tasks requested. ``None`` selects all failed and pending tasks.

    Raises
    ------
    ValueError
        If any task ID is out of range for the campaign.
    """
    if task_ids is None:
        st = campaign.status()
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
    """Copy the code and data that jobs need into the campaign directory.

    The first call records a checksum of each file. Later calls, for retries,
    must supply the same files so that all tasks in a campaign use the same
    inputs.

    Parameters
    ----------
    directory : Path
        The campaign directory.
    code_files : sequence of Path or str, optional
        Python modules or packages, copied to ``code/``.
    extra_files : sequence of Path or str, optional
        Data files, copied to the campaign directory.

    Returns
    -------
    tuple of (list of str, list of str)
        The copied code and data files, relative to ``directory``.

    Raises
    ------
    FileNotFoundError
        If one of the files does not exist.
    ValueError
        If the files differ from those of the first call, if they are added
        after some tasks have run, or if the name of one is already taken.
    """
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
                    "resolution_state-"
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
    digests = {name: staged_digest(src) for name, src in sources.items()}
    if record.exists():
        if digests != json.loads(record.read_text(encoding="utf-8")):
            raise ValueError(
                "staged code or data changed; prepare a new campaign directory"
            )
    elif sources and any((directory / "outputs").glob("task-*.json.gz")):
        raise ValueError("cannot add staged files to a campaign with existing results")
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
        write_text(record, json.dumps(digests, sort_keys=True))
    return code, extra


def run_submit_command(directory: Path, command: str, *arguments: str) -> str:
    """Submit jobs from the campaign directory and return the command's output.

    Raises
    ------
    FileNotFoundError
        If the command is not installed on this machine.
    subprocess.CalledProcessError
        If the command fails. Its standard error is attached as a note on the
        exception.
    """
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError(
            f"{command} not found on PATH; copy the campaign directory to a machine "
            "that can submit jobs, or run locally with LocalBackend"
        )
    try:
        job = subprocess.run(
            [executable, *arguments],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        exc.add_note(exc.stderr)
        raise
    return job.stdout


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
    """Warn if a campaign calls a function from a module unavailable to the jobs.

    Parameters
    ----------
    manifest : CampaignManifest
        The manifest of the campaign.
    code_files : sequence of Path or str, optional
        The modules and packages that are sent with the jobs.
    """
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
