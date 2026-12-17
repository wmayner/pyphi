"""HTCondor / CHTC campaign execution backend.

Generates ``pyphi.sub``, a portable POSIX ``run_task.sh``, and a 3-column
``remaining.txt`` (``task_id, memory, input_files``) so every Condor job
transfers only the task file and substrate(s) it actually reads, writes to a
shared ``logs/campaign.log``, avoids overwriting logs across retries, and
suppresses PyPhi's welcome banner.
"""

from __future__ import annotations

import shutil
import stat
import subprocess
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING

from pyphi.campaign.backends.base import format_env_pairs
from pyphi.campaign.backends.base import stage_extra_files
from pyphi.campaign.backends.base import warn_unshipped_callables
from pyphi.campaign.integrity import STAGED_INPUTS
from pyphi.campaign.integrity import file_digest
from pyphi.campaign.integrity import format_memory
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.store import atomic_write_text
from pyphi.campaign.store import write_remaining
from pyphi.parallel._resources import BLAS_ENV

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["HTCondorBackend"]

_TASK_ID_PAD = "$INT(task_id,%04d)"
_TRANSFER_DEST = "outputs/incoming/task-{pad}.$(ClusterId).$(ProcId).json.gz"


def _render_run_task_sh(
    *,
    has_code_dir: bool,
    python_executable: str | None,
) -> str:
    lines = [
        "#!/bin/sh",
        "set -e",
    ]
    if has_code_dir:
        lines.append('PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"')
        lines.append("export PYTHONPATH")
    if python_executable:
        lines.append(f'PY="{python_executable}"')
    else:
        lines.extend(
            [
                "if command -v python3 >/dev/null 2>&1; then",
                "    PY=python3",
                "else",
                "    PY=python",
                "fi",
            ]
        )
    lines.append(
        'exec "$PY" -m pyphi.campaign run "tasks/task-$1.json.gz" '
        "--substrates substrates --outputs ."
    )
    return "\n".join(lines) + "\n"


def _format_extra_submit(
    extra_submit: Mapping[str, str] | Sequence[str] | None,
) -> list[str]:
    if extra_submit is None:
        return []
    if isinstance(extra_submit, Mapping):
        return [f"{key} = {value}" for key, value in extra_submit.items()]
    return [str(line) for line in extra_submit]


@dataclass(frozen=True)
class HTCondorBackend:
    """Stage and optionally submit a campaign on HTCondor / CHTC.

    Parameters
    ----------
    container_image : str, optional
        Apptainer/Singularity/OSDF container image URI or filename.
    request_disk : str, optional
        Per-job disk request (e.g. ``"4GB"``).
    code_files : Sequence[Path or str], optional
        Local Python modules or package directories to copy into
        ``<campaign>/code/``, transfer to every execute node, and add to
        ``PYTHONPATH``.
    extra_files : Sequence[Path or str], optional
        Additional data files to transfer alongside each task.
    extra_submit : Mapping[str, str] or Sequence[str], optional
        Additional HTCondor submit lines appended before ``queue ...``
        (e.g. ``{"+LongJob": "true", "requirements": "..."}``).
    retry_request_memory : str, optional
        Higher memory ceiling passed as HTCondor's native
        ``retry_request_memory`` directive for jobs held on OOM.
    auto_memory_retry : bool, optional
        When true and ``retry_request_memory`` is omitted, sets
        ``retry_request_memory`` to ``max(2 × max_task_memory, 8GB)``.
    max_retries : int, optional
        HTCondor ``max_retries`` directive for non-zero exits.
    batch_name : str, optional
        HTCondor ``batch_name`` label shown in ``condor_q``.
    python_executable : str, optional
        Explicit Python interpreter path inside the execute container.
        Defaults to auto-detecting ``python3`` then ``python``.
    """

    container_image: str = "pyphi.sif"
    request_disk: str = "4GB"
    code_files: tuple[Path | str, ...] = ()
    extra_files: tuple[Path | str, ...] = ()
    extra_submit: Mapping[str, str] | Sequence[str] | None = None
    retry_request_memory: str | None = None
    auto_memory_retry: bool = False
    max_retries: int | None = None
    batch_name: str | None = None
    python_executable: str | None = None
    name: str = field(default="htcondor", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "code_files", tuple(self.code_files))
        object.__setattr__(self, "extra_files", tuple(self.extra_files))
        if self.retry_request_memory is not None:
            parse_memory(self.retry_request_memory)
        if self.max_retries is not None and (
            isinstance(self.max_retries, bool) or self.max_retries < 0
        ):
            raise ValueError(
                f"max_retries must be a non-negative integer; got {self.max_retries!r}"
            )

    def stage(self, campaign: Campaign) -> list[Path]:
        """Write ``remaining.txt``, ``run_task.sh``, and ``pyphi.sub``."""
        directory = campaign.directory
        manifest = campaign.manifest
        st = campaign.sync(write_remaining_file=False)
        (directory / "outputs" / "incoming").mkdir(parents=True, exist_ok=True)
        (directory / "logs").mkdir(exist_ok=True)

        code_relpaths, extra_relpaths = stage_extra_files(
            directory, self.code_files, self.extra_files
        )
        warn_unshipped_callables(manifest, self.code_files)

        remaining_ids = sorted(set(st.pending) | set(st.failed))
        remaining_path = write_remaining(directory, manifest, remaining_ids)

        run_task_path = directory / "run_task.sh"
        atomic_write_text(
            run_task_path,
            _render_run_task_sh(
                has_code_dir=bool(code_relpaths),
                python_executable=self.python_executable,
            ),
        )
        run_task_path.chmod(
            run_task_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )

        static_inputs = [*code_relpaths, *extra_relpaths]
        transfer_inputs = (
            ", ".join([*static_inputs, "$(input_files)", STAGED_INPUTS])
            if static_inputs
            else "$(input_files)"
        )

        env_str = format_env_pairs(
            {
                "PYPHI_SHARD_MEMORY": "$(memory)",
                "PYPHI_WELCOME_OFF": "1",
                **BLAS_ENV,
                **(
                    {"PYPHI_STAGED_INPUTS": file_digest(directory / STAGED_INPUTS)}
                    if static_inputs
                    else {}
                ),
            }
        )

        retry_mem = self.retry_request_memory
        if retry_mem is None and self.auto_memory_retry:
            max_mem = max((r.memory_bytes for r in manifest.tasks), default=0)
            retry_mem = format_memory(max(2 * max_mem, 8 * 1024**3))

        pad = _TASK_ID_PAD
        transfer_dest = _TRANSFER_DEST.format(pad=pad)
        lines = [
            "universe            = container",
            f"container_image     = {self.container_image}",
            "executable          = run_task.sh",
            f"arguments           = {pad}",
            f"transfer_input_files = {transfer_inputs}",
            f"transfer_output_files = task-{pad}.json.gz",
            f'transfer_output_remaps = "task-{pad}.json.gz = {transfer_dest}"',
            "should_transfer_files = YES",
            "preserve_relative_paths = true",
            "when_to_transfer_output = ON_EXIT",
            "request_cpus        = 1",
            "request_memory      = $(memory)",
        ]
        if retry_mem is not None:
            lines.append(f"retry_request_memory = {retry_mem}")
        lines.extend(
            [
                f'environment         = "{env_str}"',
                f"request_disk        = {self.request_disk}",
            ]
        )
        if self.max_retries is not None:
            lines.append(f"max_retries         = {self.max_retries}")
        if self.batch_name is not None:
            lines.append(f"batch_name          = {self.batch_name}")
        lines.extend(
            [
                "log                 = logs/campaign.log",
                f"output              = logs/task-{pad}.$(ClusterId).$(ProcId).out",
                f"error               = logs/task-{pad}.$(ClusterId).$(ProcId).err",
            ]
        )
        lines.extend(_format_extra_submit(self.extra_submit))
        lines.append("queue task_id, memory, input_files from remaining.txt")

        submit_path = directory / "pyphi.sub"
        atomic_write_text(submit_path, "\n".join(lines) + "\n")
        return [remaining_path, run_task_path, submit_path]

    def submit(self, campaign: Campaign) -> str:
        """Stage HTCondor files and submit ``pyphi.sub`` via ``condor_submit``."""
        self.stage(campaign)
        remaining_text = (campaign.directory / "remaining.txt").read_text(
            encoding="utf-8"
        )
        if not remaining_text.strip():
            return "No remaining tasks to submit."
        executable = shutil.which("condor_submit")
        if executable is None:
            raise FileNotFoundError(
                "condor_submit not found on PATH; copy the campaign directory "
                "to an HTCondor submit host or run locally with LocalBackend"
            )
        proc = subprocess.run(
            [executable, "pyphi.sub"],
            cwd=campaign.directory,
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout
