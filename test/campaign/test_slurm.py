"""Slurm job arrays, run by an imitation of ``sbatch``."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import SlurmBackend
from test.campaign.helpers import requires_slurm_shell

pytestmark = requires_slurm_shell


@pytest.fixture
def slurm(monkeypatch):
    """Imitate ``sbatch``, running the tasks of an array one after another.

    It accepts and refuses what Slurm does with its default settings. ``jobs``
    lists the options of the jobs that were submitted.
    """
    run = subprocess.run
    jobs = []

    def refuse(command, reason):
        raise subprocess.CalledProcessError(
            1, command, stderr=f"sbatch: error: {reason}"
        )

    def sbatch(command, *, cwd, **_):
        position = next(i for i, word in enumerate(command[1:], 1) if word[0] != "-")
        script, *arguments = command[position:]
        words = []
        for line in (cwd / script).read_text().splitlines():
            if line.startswith("#SBATCH"):
                words += shlex.split(line, comments=False)[1:]
            elif line and not line.startswith("#"):
                break
        options = {}
        for word in [*words, *command[1:position]]:
            if not word.startswith("--"):
                refuse(command, f"Invalid directive found in batch script: {word}")
            name, _, value = word.removeprefix("--").partition("=")
            options[name] = value
        first, last = map(int, options["array"].split("-"))
        if last > 1000:
            refuse(
                command, "Batch job submission failed: Invalid job array specification"
            )
        memory = re.fullmatch(r"(\d+)([MG])B?", options["mem"])
        if memory is None:
            refuse(command, "Invalid --mem specification")
        options["megabytes"] = int(memory[1]) * (1024 if memory[2] == "G" else 1)
        jobs.append(options)
        for index in range(first, last + 1):
            env = {
                **os.environ,
                "SLURM_ARRAY_TASK_ID": str(index),
                "SLURM_MEM_PER_NODE": str(options["megabytes"]),
            }
            run(["bash", script, *arguments], cwd=cwd, env=env, check=False)
        return subprocess.CompletedProcess(command, 0, stdout="Submitted batch job 1\n")

    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", sbatch)
    return SimpleNamespace(jobs=jobs)


def test_all_tasks_run_with_the_given_options(slurm, tmp_path):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        jobs=2,
    ).write(tmp_path / "camp")
    backend = SlurmBackend(
        partition="shared",
        account="proj123",
        time="02:00:00",
        extra_sbatch={"qos": "normal"},
        python_executable=sys.executable,
    )
    camp.submit(backend)
    options = {
        "partition": "shared",
        "account": "proj123",
        "time": "02:00:00",
        "qos": "normal",
    }
    assert options.items() <= slurm.jobs[0].items()
    assert len(camp.collect().df) == 2
    assert "No remaining tasks" in camp.submit(backend)
    assert len(slurm.jobs) == 1


def test_tasks_run_in_the_container(slurm, tmp_path, monkeypatch):
    apptainer = tmp_path / "bin" / "apptainer"
    apptainer.parent.mkdir()
    apptainer.write_text('#!/bin/sh\necho "$2" > container.txt\nshift 2\nexec "$@"\n')
    apptainer.chmod(0o755)
    monkeypatch.setenv("PATH", f"{apptainer.parent}:{os.environ['PATH']}")
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    camp.submit(SlurmBackend(container_image="my.sif", python_executable=sys.executable))
    assert (camp.directory / "container.txt").read_text() == "my.sif\n"
    assert camp.collect() == [1]


@pytest.mark.parametrize("memory", ["1GB", "1.5GB"])
def test_job_requests_the_given_memory(slurm, tmp_path, memory):
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    camp.submit(SlurmBackend(memory=memory, python_executable=sys.executable))
    assert slurm.jobs[0]["megabytes"] == float(memory.removesuffix("GB")) * 1024
    assert camp.collect() == [1]


def test_job_requests_the_memory_in_the_edited_task_list(slurm, tmp_path):
    camp = Campaign.map(abs, [-1, -2]).write(tmp_path / "camp")
    camp.stage(SlurmBackend())
    path = camp.directory / "remaining.txt"
    first, second = path.read_text().splitlines()
    path.write_text(f"{first}\n{second.replace('4096MB', '8GB')}\n")
    camp.submit(SlurmBackend(python_executable=sys.executable))
    assert slurm.jobs[0]["megabytes"] == 8 * 1024
    assert camp.collect() == [1, 2]
