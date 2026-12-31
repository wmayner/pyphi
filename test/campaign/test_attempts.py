"""Every attempt at a task has a file of its own, and no success is ever lost."""

import errno
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import Campaign
from pyphi.campaign import HTCondorBackend
from pyphi.campaign.models import CellOutput
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import task_filename
from pyphi.campaign.store import write_output
from test.campaign.helpers import BASIC_STATE
from test.campaign.helpers import SPLIT_SECONDS
from test.campaign.helpers import load_output
from test.campaign.helpers import output_path
from test.campaign.helpers import requires_slurm_shell

ERROR = CellOutput(status="error", traceback="failure")


@pytest.fixture
def campaign(tmp_path):
    """A map over three items in one task, which has run once."""
    camp = Campaign.map(abs, [-1, -2, -3], jobs=1).write(tmp_path / "camp")
    assert camp.run(mode="sequential", progress=False).complete
    return camp


def test_outputs_need_no_file_locks(tmp_path, monkeypatch):
    """Lustre and NFS are often mounted without support for locks."""
    fcntl = pytest.importorskip("fcntl")

    def unsupported(*_args):
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", unsupported)
    camp = Campaign.map(abs, [-1, -2]).write(tmp_path / "camp")
    camp.stage(HTCondorBackend())
    assert camp.run(mode="sequential", progress=False).complete
    assert camp.collect() == [1, 2]


def test_failed_retries_hide_no_earlier_result(campaign):
    outputs = campaign.directory / "outputs"
    good = load_output(campaign.directory, 0)
    output_path(campaign.directory, 0).unlink()
    first, second, third = good.entries

    # Together, the first two attempts have a result for each item.
    write_output(replace(good, entries=(first, ERROR, ERROR)), outputs)
    assert campaign.status().failed == (0,)
    write_output(replace(good, entries=(ERROR, second, third)), outputs)
    assert campaign.status().done == (0,)
    assert campaign.collect() == [1, 2, 3]

    # The process of the third attempt died, so it has a single error for all.
    write_output(replace(good, entries=(ERROR,), metrics=None), outputs)
    assert campaign.status().done == (0,)
    assert campaign.collect() == [1, 2, 3]
    assert campaign.errors() == []
    assert len(list(outputs.glob("task-0000.*"))) == 3


def test_errors_are_those_of_the_newest_attempt(campaign):
    outputs = campaign.directory / "outputs"
    good = load_output(campaign.directory, 0)
    output_path(campaign.directory, 0).unlink()
    for age, reason in ((20, "old"), (10, "new")):
        failed = replace(ERROR, traceback=reason)
        path = write_output(
            replace(good, entries=(good.entries[0], failed, ERROR)), outputs
        )
        os.utime(path, (1e9 - age, 1e9 - age))
    assert [error.traceback for error in campaign.errors()] == ["new", "failure"]


def test_failed_searches_are_not_combined(tmp_path):
    """The processes of a task divide its purviews, and their number can change."""
    camp = Campaign.ces(
        examples.basic_substrate(), states=BASIC_STATE, seconds_per_job=SPLIT_SECONDS
    ).write(tmp_path / "camp")
    task_id = next(r.task_id for r in camp.manifest.tasks if r.kind == "purview_range")
    task_file = camp.directory / "tasks" / task_filename(task_id)
    failed = []
    for workers, process in ((3, -1), (2, 0)):
        assert run_task(task_file, workers=workers) == 0
        good = load_output(camp.directory, task_id)
        output_path(camp.directory, task_id).unlink()
        entries = list(good.entries)
        entries[process] = ERROR
        failed.append(replace(good, entries=tuple(entries)))
    for output in failed:
        write_output(output, camp.directory / "outputs")
    assert camp.status().failed == (task_id,)


def test_concurrent_attempts_are_all_kept(campaign):
    good = load_output(campaign.directory, 0)
    failed = replace(good, entries=(ERROR,) * 3)
    outputs = campaign.directory / "outputs"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda output: write_output(output, outputs), [failed, good] * 3))
    kept = [serialize.load(path) for path in outputs.glob("task-0000.*")]
    assert len(kept) == 7
    assert sum(output == failed for output in kept) == 3
    assert campaign.status().done == (0,)


def test_incomplete_transfer_is_ignored_until_it_is_whole(campaign):
    path = output_path(campaign.directory, 0)
    whole = path.read_bytes()
    path.unlink()
    arriving = path.with_name("task-0000.123.0.json.gz")
    for size in (0, 1, 20, len(whole) - 1):
        arriving.write_bytes(whole[:size])
        assert campaign.sync().pending == (0,)
        assert campaign.errors() == []
    arriving.write_bytes(whole)
    assert campaign.status().done == (0,)
    assert campaign.collect() == [1, 2, 3]


def test_damaged_output_is_a_failed_task(campaign):
    path = output_path(campaign.directory, 0)
    damaged = bytearray(path.read_bytes())
    damaged[len(damaged) // 2] ^= 0xFF
    path.write_bytes(damaged)
    assert campaign.status().failed == (0,)
    (error,) = campaign.errors()
    assert path.name in error.traceback
    assert campaign.run(mode="sequential", progress=False).complete


@pytest.mark.parametrize("mode", ["sequential", "process"])
def test_damaged_input_is_a_failed_task(tmp_path, mode):
    camp = Campaign.map(abs, [-1, -2, -3]).write(tmp_path / "camp")
    path = camp.directory / "tasks" / "task-0001.json.gz"
    path.write_bytes(path.read_bytes()[:-20])
    status = camp.run(mode=mode, progress=False)
    assert status.done == (0, 2)
    assert status.failed == (1,)
    assert "EOFError" in camp.errors()[0].traceback


@requires_slurm_shell
def test_htcondor_job_returns_its_output_even_if_it_fails(tmp_path):
    """Imitate how HTCondor moves files to and from the job's scratch folder."""
    camp = Campaign.map(math.sqrt, [4, -1]).write(
        tmp_path / "camp", backend=HTCondorBackend(python_executable=sys.executable)
    )
    submit = dict(
        map(str.strip, line.split("=", 1))
        for line in (camp.directory / "pyphi.sub").read_text().splitlines()
        if "=" in line
    )
    for task_id, code in ((0, 0), (1, 1)):

        def expand(value, task_id=task_id):
            for macro, replacement in {
                "$INT(task_id,%04d)": f"{task_id:04d}",
                "$(ClusterId)": "123",
                "$(ProcId)": str(task_id),
            }.items():
                value = value.replace(macro, replacement)
            return value.strip('"')

        row = (camp.directory / "remaining.txt").read_text().splitlines()[task_id]
        scratch = tmp_path / f"scratch-{task_id}"
        for name in (submit["executable"], *map(str.strip, row.split(",")[2:])):
            (scratch / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(camp.directory / name, scratch / name)
        job = subprocess.run(
            ["sh", submit["executable"], expand(submit["arguments"])],
            cwd=scratch,
            check=False,
        )
        assert job.returncode == code
        name, destination = expand(submit["transfer_output_remaps"]).split(" = ")
        assert name == expand(submit["transfer_output_files"])
        shutil.copy(scratch / name, camp.directory / destination)
    st = camp.sync()
    assert (st.done, st.failed) == ((0,), (1,))
    assert "ValueError" in camp.errors()[0].traceback
