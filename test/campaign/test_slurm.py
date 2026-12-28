"""Slurm job arrays, run by an imitation of ``sbatch``."""

import importlib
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
from pyphi.campaign.backends import slurm as slurm_backend
from pyphi.parallel._resources import cpu_budget
from pyphi.warnings import PyPhiWarning
from test.campaign.helpers import requires_slurm_shell

pytestmark = requires_slurm_shell


@pytest.fixture
def slurm(monkeypatch):
    """Imitate ``sbatch``. It accepts and refuses what Slurm does by default.

    ``jobs`` lists the options of the jobs that were submitted. Their tasks only
    run, one after another, if ``runs_tasks`` is set.
    """
    run = subprocess.run
    state = SimpleNamespace(jobs=[], runs_tasks=False)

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
        state.jobs.append(options)
        for index in range(first, last + 1) if state.runs_tasks else ():
            env = {
                **os.environ,
                "SLURM_ARRAY_TASK_ID": str(index),
                "SLURM_MEM_PER_NODE": str(options["megabytes"]),
            }
            run(["bash", script, *arguments], cwd=cwd, env=env, check=False)
        return subprocess.CompletedProcess(command, 0, stdout="Submitted batch job 1\n")

    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", sbatch)
    return state


def test_all_tasks_run_with_the_given_options(slurm, tmp_path):
    slurm.runs_tasks = True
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


@pytest.mark.skipif(cpu_budget() < 2, reason="needs two processors")
def test_task_uses_all_the_processors_of_its_job(slurm, tmp_path, monkeypatch):
    slurm.runs_tasks = True
    module = tmp_path / "where_it_runs.py"
    module.write_text(
        "from pyphi.parallel._workers import in_worker\n\n"
        "def in_a_worker(_):\n    return in_worker.get()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    in_a_worker = importlib.import_module("where_it_runs").in_a_worker
    camp = Campaign.map(in_a_worker, [1, 2], jobs=1).write(tmp_path / "camp")
    camp.submit(
        SlurmBackend(
            cpus_per_task=2, code_files=[module], python_executable=sys.executable
        )
    )
    assert slurm.jobs[0]["cpus-per-task"] == "2"
    assert camp.collect() == [True, True]


def test_tasks_run_in_the_container(slurm, tmp_path, monkeypatch):
    slurm.runs_tasks = True
    apptainer = tmp_path / "bin" / "apptainer"
    apptainer.parent.mkdir()
    apptainer.write_text('#!/bin/sh\necho "$2" > container.txt\nshift 2\nexec "$@"\n')
    apptainer.chmod(0o755)
    monkeypatch.setenv("PATH", f"{apptainer.parent}:{os.environ['PATH']}")
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    camp.submit(SlurmBackend(container_image="my.sif", python_executable=sys.executable))
    assert (camp.directory / "container.txt").read_text() == "my.sif\n"
    assert camp.collect() == [1]


def test_arrays_are_not_larger_than_slurm_allows(slurm, tmp_path):
    camp = Campaign.map(abs, range(1002), jobs=1002).write(tmp_path / "camp")
    camp.submit(SlurmBackend())
    assert [job["array"] for job in slurm.jobs] == ["0-999", "0-1"]


def test_commands_for_several_arrays_run_each_task_once(slurm, tmp_path, monkeypatch):
    slurm.runs_tasks = True
    monkeypatch.setattr(slurm_backend, "_ARRAY_SIZE", 2)
    camp = Campaign.map(abs, [-1, -2, -3], jobs=3).write(tmp_path / "camp")
    with pytest.warns(PyPhiWarning, match="2 job arrays") as warned:
        camp.stage(SlurmBackend(python_executable=sys.executable))
    _, *commands = str(warned[0].message).splitlines()
    for command in commands:
        subprocess.run(shlex.split(command), cwd=camp.directory, check=True)
    assert camp.collect() == [1, 2, 3]
    assert len(list((camp.directory / "outputs").iterdir())) == 3


def test_name_of_the_folder_can_have_spaces(slurm, tmp_path):
    camp = Campaign.map(abs, [-1]).write(tmp_path / "a cat's first try")
    camp.submit(SlurmBackend())
    assert slurm.jobs[0]["job-name"] == "pyphi-a cat's first try"


def test_error_has_the_reason_that_slurm_gives(slurm, tmp_path):
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    with pytest.raises(subprocess.CalledProcessError) as error:
        camp.submit(SlurmBackend(extra_sbatch={"mem": "lots"}))
    assert "Invalid --mem specification" in error.value.__notes__[0]


@pytest.mark.parametrize("memory", ["1GB", "1.5GB"])
def test_job_requests_the_given_memory(slurm, tmp_path, memory):
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    camp.submit(SlurmBackend(memory=memory))
    assert slurm.jobs[0]["megabytes"] == float(memory.removesuffix("GB")) * 1024


def test_job_requests_the_memory_in_the_edited_task_list(slurm, tmp_path):
    camp = Campaign.map(abs, [-1, -2]).write(tmp_path / "camp")
    camp.stage(SlurmBackend())
    path = camp.directory / "remaining.txt"
    first, second = path.read_text().splitlines()
    path.write_text(f"{first}\n{second.replace('4096MB', '8GB')}\n")
    camp.submit(SlurmBackend())
    assert slurm.jobs[0]["megabytes"] == 8 * 1024
