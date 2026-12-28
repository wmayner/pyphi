"""Run a campaign's tasks as a Slurm job array.

:meth:`SlurmBackend.stage` writes ``pyphi.sbatch``, the script to submit. It
lists the tasks that remain.
"""

from __future__ import annotations

import shlex
import stat
import warnings
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING

from pyphi.campaign.backends.base import run_submit_command
from pyphi.campaign.backends.base import stage_extra_files
from pyphi.campaign.backends.base import warn_unshipped_callables
from pyphi.campaign.integrity import STAGED_INPUTS
from pyphi.campaign.integrity import file_digest
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.store import atomic_write_text
from pyphi.campaign.store import read_remaining_memory
from pyphi.campaign.store import write_remaining
from pyphi.parallel._resources import BLAS_ENV
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["SlurmBackend"]

_ARRAY_SIZE = 1000  # By default, Slurm allows no index above 1000.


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
    """Run the tasks of a campaign as a Slurm job array.

    :meth:`stage` writes the job script, which you submit by running
    ``sbatch pyphi.sbatch`` in the campaign directory. :meth:`submit` does both.
    Each task is one element of the array. More than 1,000 tasks need several
    arrays, which :meth:`submit` takes care of. The compute nodes need access to
    the campaign directory and the version of PyPhi that planned the campaign.

    Parameters
    ----------
    container_image : str, optional
        An Apptainer image to run the tasks in. By default, they use the Python
        that is available in the job.
    time : str, optional
        The time limit of each task. Default ``"24:00:00"``.
    partition : str, optional
        The Slurm partition. By default, the cluster's own default.
    account : str, optional
        The Slurm account to charge. By default, the cluster's own default.
    cpus_per_task : int, optional
        The CPUs to request for each task. Default 1. If there are more, a task
        uses that many processes. They divide its systems, items or mechanisms
        among them. If it has fewer of these than CPUs, they divide the work on
        each one, as with ``parallel=True``.
    memory : str, optional
        The memory to request for each task, in MB or GB. By default, the
        largest request in ``remaining.txt``, since all the elements of an array
        have the same one.
    code_files : sequence of Path or str, optional
        Your own Python modules or packages that the tasks import. They are
        copied to ``code/`` in the campaign directory.
    extra_files : sequence of Path or str, optional
        Data files to copy to the campaign directory.
    extra_sbatch : mapping or sequence of str, optional
        More ``#SBATCH`` options, such as ``{"mail-type": "END"}``.
    job_name : str, optional
        The name of the job. By default, ``pyphi-`` and the name of the campaign
        directory.
    python_executable : str, optional
        The Python to use. Default ``"python3"``.

    Raises
    ------
    ValueError
        If ``memory`` is not in MB or GB, or ``cpus_per_task`` is less than 1.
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
    python_executable: str = "python3"
    name: str = field(default="slurm", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "code_files", tuple(self.code_files))
        object.__setattr__(self, "extra_files", tuple(self.extra_files))
        if isinstance(self.cpus_per_task, bool) or self.cpus_per_task < 1:
            raise ValueError(f"cpus_per_task must be >= 1; got {self.cpus_per_task!r}")
        if self.memory is not None:
            parse_memory(self.memory)

    def stage(self, campaign: Campaign) -> list[Path]:
        """Write the job script for a campaign's remaining tasks.

        If there are more than 1,000 tasks, a warning gives the commands that
        submit all of them.

        Parameters
        ----------
        campaign : Campaign
            The campaign.

        Returns
        -------
        list of Path
            ``remaining.txt`` and ``pyphi.sbatch``.
        """
        paths, arrays = self._write_script(campaign)
        if len(arrays) > 1:
            commands = "\n".join(shlex.join(["sbatch", *array]) for array in arrays)
            warnings.warn(
                f"these tasks need {len(arrays)} job arrays, because Slurm allows "
                f"{_ARRAY_SIZE} tasks in each by default. Submit them with\n{commands}",
                PyPhiWarning,
                stacklevel=3,
            )
        return paths

    def _write_script(self, campaign: Campaign) -> tuple[list[Path], list[list[str]]]:
        """Write the files, and return them with the arguments of each ``sbatch``."""
        directory = campaign.directory
        status = campaign.status()
        for name in ("outputs", "logs"):
            (directory / name).mkdir(exist_ok=True)
        code, data = stage_extra_files(directory, self.code_files, self.extra_files)
        warn_unshipped_callables(campaign.manifest, self.code_files)

        tasks = sorted({*status.pending, *status.failed})
        remaining_path = write_remaining(directory, campaign.manifest, tasks)
        memory = self.memory or max(
            read_remaining_memory(remaining_path).values(),
            key=parse_memory,
            default=campaign.manifest.request_memory,
        )
        starts = range(0, len(tasks), _ARRAY_SIZE)
        ranges = [f"0-{min(len(tasks) - i, _ARRAY_SIZE) - 1}" for i in starts]
        options = {
            "job-name": shlex.quote(self.job_name or f"pyphi-{directory.name}"),
            "array": ranges[0] if ranges else None,
            "cpus-per-task": self.cpus_per_task,
            "mem": f"{parse_memory(memory) // 1024**2}M",
            "time": self.time,
            "partition": self.partition,
            "account": self.account,
            "output": "logs/slurm-%A_%a.out",
            "error": "logs/slurm-%A_%a.err",
        }
        environment = {"PYPHI_WELCOME_OFF": "1", **BLAS_ENV}
        if code or data:
            environment["PYPHI_STAGED_INPUTS"] = file_digest(directory / STAGED_INPUTS)
        if code:
            environment["PYTHONPATH"] = '"code${PYTHONPATH:+:$PYTHONPATH}"'
        container = self.container_image
        prefix = "" if container is None else f'apptainer exec "{container}" '

        # Slurm keeps a copy of the script, so a submitted array has the same
        # tasks even if this file is written again before all of them start.
        lines = [
            "#!/bin/bash",
            *(f"#SBATCH --{k}={v}" for k, v in options.items() if v is not None),
            *_format_extra_sbatch(self.extra_sbatch),
            "",
            "set -euo pipefail",
            f"TASKS=({' '.join(f'{task:04d}' for task in tasks)})",
            "# The argument is the position of the first task of this array.",
            "TASK=${TASKS[SLURM_ARRAY_TASK_ID + ${1:-0}]}",
            *(f"export {k}={v}" for k, v in environment.items()),
            f'exec {prefix}"{self.python_executable}" -m pyphi.campaign run '
            '"tasks/task-$TASK.json.gz" --substrates substrates --outputs outputs'
            f" --workers {self.cpus_per_task}",
        ]
        script_path = directory / "pyphi.sbatch"
        atomic_write_text(script_path, "\n".join(lines) + "\n")
        script_path.chmod(
            script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        arrays = [
            [f"--array={indices}", script_path.name, str(start)]
            for start, indices in zip(starts, ranges, strict=True)
        ]
        return [remaining_path, script_path], arrays

    def submit(self, campaign: Campaign) -> str:
        """Write the job script and submit it with ``sbatch``.

        Parameters
        ----------
        campaign : Campaign
            The campaign.

        Returns
        -------
        str
            What ``sbatch`` printed, or a message that no tasks remain.

        Raises
        ------
        FileNotFoundError
            If ``sbatch`` is not installed on this machine.
        subprocess.CalledProcessError
            If ``sbatch`` fails. With more than 1,000 tasks, some of the arrays
            can have been submitted before.
        """
        _, arrays = self._write_script(campaign)
        if not arrays:
            return "No remaining tasks to submit."
        return "".join(
            run_submit_command(campaign.directory, "sbatch", *array) for array in arrays
        )
