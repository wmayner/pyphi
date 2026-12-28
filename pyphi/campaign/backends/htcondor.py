"""Run a campaign's tasks as HTCondor jobs.

:meth:`HTCondorBackend.stage` writes three files. ``pyphi.sub`` describes the
jobs, ``run_task.sh`` runs one task, and ``remaining.txt`` has a line for each
task with its number, its memory request and the files it reads, so that each
job receives only what it needs.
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
_TRANSFER_DEST = "outputs/task-{pad}.$(ClusterId).$(ProcId).json.gz"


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
    # HTCondor needs to know the name of the file that it transfers.
    lines.extend(
        [
            '"$PY" -m pyphi.campaign run "tasks/task-$1.json.gz" '
            "--substrates substrates --outputs outputs || failed=$?",
            'mv outputs/task-"$1".*.json.gz "task-$1.json.gz"',
            'exit "${failed:-0}"',
        ]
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
    """Run the tasks of a campaign as HTCondor jobs, for example at CHTC.

    :meth:`stage` writes the job files, which you submit by running
    ``condor_submit pyphi.sub`` in the campaign directory. :meth:`submit` does
    both. Each task is one job with one CPU, run in a container.

    Parameters
    ----------
    container_image : str, optional
        The Apptainer image to run the jobs in, as a file name or URL. It must
        have the version of PyPhi that planned the campaign. Default
        ``"pyphi.sif"``.
    request_disk : str, optional
        The disk space to request for each job. Default ``"4GB"``.
    code_files : sequence of Path or str, optional
        Your own Python modules or packages that the tasks import. They are
        copied to ``code/`` in the campaign directory and sent with every job.
    extra_files : sequence of Path or str, optional
        Data files to send with every job.
    extra_submit : mapping or sequence of str, optional
        More commands for the submit file, such as ``{"+LongJob": "true"}``.
    retry_request_memory : str, optional
        The memory to request when HTCondor runs a job again because it ran out
        of memory. This is HTCondor's command of the same name.
    auto_memory_retry : bool, optional
        If True, and ``retry_request_memory`` is not given, set it to twice the
        largest memory request in the campaign, and at least 8 GB. Default
        False.
    max_retries : int, optional
        How many times HTCondor may run a job again after an error. This is
        HTCondor's command of the same name.
    batch_name : str, optional
        The name to show in ``condor_q``.
    python_executable : str, optional
        The Python to use in the container. By default, ``python3`` if there is
        one, and otherwise ``python``.

    Raises
    ------
    ValueError
        If ``retry_request_memory`` is not in MB or GB, or ``max_retries`` is
        negative.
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
        """Write the job files for a campaign's remaining tasks.

        Parameters
        ----------
        campaign : Campaign
            The campaign.

        Returns
        -------
        list of Path
            ``remaining.txt``, ``run_task.sh`` and ``pyphi.sub``.
        """
        directory = campaign.directory
        manifest = campaign.manifest
        st = campaign.status()
        (directory / "outputs").mkdir(exist_ok=True)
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
        """Write the job files and submit them with ``condor_submit``.

        Parameters
        ----------
        campaign : Campaign
            The campaign.

        Returns
        -------
        str
            What ``condor_submit`` printed, or a message that no tasks remain.

        Raises
        ------
        FileNotFoundError
            If ``condor_submit`` is not installed on this machine.
        subprocess.CalledProcessError
            If ``condor_submit`` fails.
        """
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
