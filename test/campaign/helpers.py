"""Small real campaigns shared by the runner and collection tests."""

import os
import shutil

import pytest

from pyphi import serialize
from pyphi.campaign.runner import run_task

# On Windows, bash.exe may be a WSL launcher without a Linux distribution.
requires_slurm_shell = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None,
    reason="Slurm sbatch scripts require POSIX bash",
)

BASIC_STATE = (1, 0, 0)

# On basic_substrate, this divides the purviews of every mechanism and, under IIT 3.0,
# the partitions of the most expensive ones. test_shard_outputs_align_with_items asserts
# both, so that a change in the cost model is visible.
SPLIT_BUDGET = 110.0


def output_path(directory, task_id):
    """Return the output file of a task that has run once."""
    (path,) = (directory / "outputs").glob(f"task-{task_id:04d}.*json.gz")
    return path


def load_output(directory, task_id):
    """Load the output of a task that has run once."""
    return serialize.load(output_path(directory, task_id))


def _run_all(directory, workers=1):
    tasks = sorted((directory / "tasks").glob("task-*.json.gz"))
    assert tasks
    for task_file in tasks:
        rc = run_task(
            task_file,
            substrates_dir=directory / "substrates",
            outputs_dir=directory / "outputs",
            workers=workers,
        )
        assert rc == 0, task_file
