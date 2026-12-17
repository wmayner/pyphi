"""Slurm job-array campaign execution backend.

Generates ``pyphi.sbatch`` and ``remaining.txt`` so a campaign directory can
run on any Slurm HPC cluster using either a native Python environment or an
Apptainer/Singularity container image.
"""

from __future__ import annotations

import hashlib
import shutil
import stat
import subprocess
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING

from pyphi.campaign.backends.base import stage_extra_files
from pyphi.campaign.backends.base import warn_unshipped_callables
from pyphi.campaign.integrity import STAGED_INPUTS
from pyphi.campaign.integrity import file_digest
from pyphi.campaign.integrity import format_memory
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.store import atomic_write_text
from pyphi.campaign.store import read_remaining_memory
from pyphi.campaign.store import remaining_lines
from pyphi.parallel._resources import BLAS_ENV

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["SlurmBackend"]


def _format_extra_sbatch(
    extra_sbatch: Mapping[str, str] | Sequence[str] | None,
) -> list[str]:
    if extra_sbatch is None:
        return []
    if isinstance(extra_sbatch, Mapping):
        lines: list[str] = []
        for key, value in extra_sbatch.items():
            flag = key if key.startswith("-") else f"--{key}"
            lines.append(f"#SBATCH {flag}={value}")
        return lines
    return [
        line if str(line).startswith("#SBATCH") else f"#SBATCH {line}"
        for line in extra_sbatch
    ]


@dataclass(frozen=True)
class SlurmBackend:
    """Stage and optionally submit a campaign as a Slurm job array.

    Parameters
    ----------
    container_image : str, optional
        Optional Apptainer/Singularity ``.sif`` image. When omitted, jobs run
        in the active Python environment on compute nodes.
    time : str, optional
        Per-array-task wall-time limit (e.g. ``"24:00:00"``).
    partition : str, optional
        Slurm partition name (``--partition``).
    account : str, optional
        Slurm billing/allocation account (``--account``).
    cpus_per_task : int, optional
        CPUs per array element (default ``1``).
    memory : str, optional
        Memory per array element (e.g. ``"4GB"``). Defaults to the maximum
        per-task memory requirement among remaining tasks.
    code_files : Sequence[Path or str], optional
        Local Python modules or package directories copied into ``code/`` and
        prepended to ``PYTHONPATH`` inside every array task.
    extra_files : Sequence[Path or str], optional
        Additional data files copied into the campaign directory.
    extra_sbatch : Mapping[str, str] or Sequence[str], optional
        Extra ``#SBATCH`` directives appended to the header.
    job_name : str, optional
        Slurm ``--job-name`` (defaults to ``pyphi-<directory-name>``).
    python_executable : str, optional
        Explicit Python executable path on compute nodes (or inside the
        container). Defaults to auto-detecting ``python3`` then ``python``.
    """

    container_image: str | None = None
    time: str = "24:00:00"
    partition: str | None = None
    account: str | None = None
    cpus_per_task: int = 1
    memory: str | None = None
    code_files: tuple[Path | str, ...] = ()
    extra_files: tuple[Path | str, ...] = ()
    extra_sbatch: Mapping[str, str] | Sequence[str] | None = None
    job_name: str | None = None
    python_executable: str | None = None
    name: str = field(default="slurm", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "code_files", tuple(self.code_files))
        object.__setattr__(self, "extra_files", tuple(self.extra_files))
        if isinstance(self.cpus_per_task, bool) or self.cpus_per_task < 1:
            raise ValueError(f"cpus_per_task must be >= 1; got {self.cpus_per_task!r}")
        if self.memory is not None:
            parse_memory(self.memory)

    def stage(self, campaign: Campaign) -> list[Path]:
        """Write ``remaining.txt`` and ``pyphi.sbatch``."""
        directory = campaign.directory
        manifest = campaign.manifest
        st = campaign.sync(write_remaining_file=False)
        (directory / "outputs").mkdir(exist_ok=True)
        (directory / "logs").mkdir(exist_ok=True)

        code_relpaths, _extra_relpaths = stage_extra_files(
            directory, self.code_files, self.extra_files
        )
        warn_unshipped_callables(manifest, self.code_files)

        remaining_ids = sorted(set(st.pending) | set(st.failed))
        remaining_path = directory / "remaining.txt"
        content = remaining_lines(
            manifest, remaining_ids, edited_memory=read_remaining_memory(remaining_path)
        )
        # sbatch copies the script, but array elements read their row only
        # when they start. Sync and later submissions must not renumber it.
        snapshot = f"slurm-{hashlib.sha256(content.encode()).hexdigest()}.txt"
        atomic_write_text(directory / snapshot, content)
        atomic_write_text(remaining_path, content)

        if self.memory is not None:
            mem_str = self.memory
        elif remaining_ids:
            max_mem = max(manifest.tasks[tid].memory_bytes for tid in remaining_ids)
            mem_str = format_memory(max_mem)
        else:
            mem_str = manifest.request_memory

        job_name = self.job_name or f"pyphi-{directory.name}"
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={job_name}",
        ]
        if remaining_ids:
            lines.append(f"#SBATCH --array=1-{len(remaining_ids)}")
        else:
            lines.append("# No remaining tasks at stage time.")
        lines.extend(
            [
                f"#SBATCH --cpus-per-task={self.cpus_per_task}",
                f"#SBATCH --mem={mem_str}",
                f"#SBATCH --time={self.time}",
            ]
        )
        if self.partition is not None:
            lines.append(f"#SBATCH --partition={self.partition}")
        if self.account is not None:
            lines.append(f"#SBATCH --account={self.account}")
        lines.extend(
            [
                "#SBATCH --output=logs/slurm-%A_%a.out",
                "#SBATCH --error=logs/slurm-%A_%a.err",
            ]
        )
        lines.extend(_format_extra_sbatch(self.extra_sbatch))
        lines.extend(
            [
                "",
                "set -euo pipefail",
                f'LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {snapshot})',
                'if [ -z "$LINE" ]; then',
                (
                    '    echo "No task found for '
                    'SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2'
                ),
                "    exit 1",
                "fi",
                'TASK_ID=$(printf "%s" "$LINE" | cut -d, -f1 | tr -d " ")',
                'TASK_MEM=$(printf "%s" "$LINE" | cut -d, -f2 | tr -d " ")',
                'TASK_PAD=$(printf "%04d" "$TASK_ID")',
                'export PYPHI_SHARD_MEMORY="$TASK_MEM"',
                "export PYPHI_WELCOME_OFF=1",
            ]
        )
        for key, value in BLAS_ENV.items():
            lines.append(f"export {key}={value}")
        if code_relpaths or _extra_relpaths:
            lines.append(
                f"export PYPHI_STAGED_INPUTS={file_digest(directory / STAGED_INPUTS)}"
            )
        if code_relpaths:
            lines.append('export PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"')

        if self.python_executable:
            lines.append(f'PY="{self.python_executable}"')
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

        run_cmd = (
            '"$PY" -m pyphi.campaign run "tasks/task-${TASK_PAD}.json.gz" '
            "--substrates substrates --outputs outputs"
        )
        if self.container_image is not None:
            lines.append(f'exec apptainer exec "{self.container_image}" {run_cmd}')
        else:
            lines.append(f"exec {run_cmd}")

        sbatch_path = directory / "pyphi.sbatch"
        atomic_write_text(sbatch_path, "\n".join(lines) + "\n")
        sbatch_path.chmod(
            sbatch_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        return [remaining_path, sbatch_path]

    def submit(self, campaign: Campaign) -> str:
        """Stage Slurm files and submit ``pyphi.sbatch`` via ``sbatch``."""
        self.stage(campaign)
        if "#SBATCH --array=" not in (campaign.directory / "pyphi.sbatch").read_text(
            encoding="utf-8"
        ):
            return "No remaining tasks to submit."
        executable = shutil.which("sbatch")
        if executable is None:
            raise FileNotFoundError(
                "sbatch not found on PATH; copy the campaign directory to a "
                "Slurm login node or run locally with LocalBackend"
            )
        proc = subprocess.run(
            [executable, "pyphi.sbatch"],
            cwd=campaign.directory,
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout
