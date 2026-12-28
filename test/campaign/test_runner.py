import subprocess
import sys

import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign.runner import run_task
from pyphi.parallel import _resources
from pyphi.parallel import _workers
from pyphi.serialize import load
from test.campaign.helpers import _run_all
from test.campaign.helpers import load_output

AXES = {"states": "all", "subsets": "full", "formalisms": ["IIT_4_0_2026"]}


@pytest.fixture()
def campaign_dir(tmp_path):
    directory = tmp_path / "camp"
    Campaign.sweep(examples.basic_substrate(), **AXES, jobs=2).write(directory)
    return directory


def test_run_task_writes_output(campaign_dir):
    rc = run_task(
        campaign_dir / "tasks" / "task-0000.json.gz",
    )
    assert rc == 0
    out = load_output(campaign_dir, 0)
    task = load(campaign_dir / "tasks" / "task-0000.json.gz")
    assert out.task_id == 0
    assert len(out.entries) == len(task.cells)
    assert all(e.status in ("ok", "skipped") for e in out.entries)
    assert any(e.status == "ok" for e in out.entries)


def test_the_command_uses_the_folder_of_the_task(campaign_dir, tmp_path):
    task = campaign_dir / "tasks" / "task-0001.json.gz"
    (elsewhere := tmp_path / "elsewhere").mkdir()
    proc = subprocess.run(
        [sys.executable, "-m", "pyphi.campaign", "run", str(task)],
        cwd=elsewhere,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert load_output(campaign_dir, 1).task_id == 1
    assert not list(elsewhere.iterdir())


def _exploding(system):
    raise RuntimeError("deliberate test failure")


def test_error_cell_recorded_and_exit_nonzero(tmp_path):
    directory = tmp_path / "camp"
    Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0), (0, 0, 0)],
        formalisms=["IIT_4_0_2026"],
        compute=_exploding,
        jobs=1,
    ).write(directory)
    rc = run_task(
        directory / "tasks" / "task-0000.json.gz",
    )
    assert rc == 1
    out = load_output(directory, 0)
    assert [e.status for e in out.entries] == ["error", "error"]
    assert "deliberate test failure" in out.entries[0].traceback


def test_config_overrides_recorded_in_task(tmp_path):
    # Prepare under a modified precision; the task file must carry it.
    import pyphi

    directory = tmp_path / "camp2"
    with pyphi.config.override(precision=7):
        Campaign.sweep(examples.basic_substrate(), **AXES, jobs=1).write(directory)
    task = load(directory / "tasks" / "task-0000.json.gz")
    assert task.config_overrides["precision"] == 7


def runs_in_a_worker(item):
    if item < 0:
        raise ValueError(item)
    return _workers.in_worker.get()


@pytest.mark.parametrize("workers", [1, 2])
def test_processes_divide_the_items_of_a_task(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(_resources, "cpu_budget", lambda: 2)
    camp = Campaign.map(runs_in_a_worker, [1, -1, 1], jobs=1).write(tmp_path / "camp")
    run_task(
        camp.directory / "tasks" / "task-0000.json.gz",
        workers=workers,
    )
    first, second, third = load_output(camp.directory, 0).entries
    assert first.result is third.result is (workers == 2)
    assert "ValueError" in second.traceback


def exits_if_negative(item):
    if item < 0:
        sys.exit("this item is negative")
    return item


def test_a_function_that_exits_fails_only_its_own_item(tmp_path):
    camp = Campaign.map(exits_if_negative, [1, -1, 2], jobs=1).write(tmp_path / "camp")
    assert camp.run(mode="sequential", progress=False).failed == (0,)
    (error,) = camp.errors()
    assert "this item is negative" in error.traceback
    entries = load_output(camp.directory, 0).entries
    assert [entry.status for entry in entries] == ["ok", "error", "ok"]


@pytest.mark.parametrize(
    "plan",
    [
        lambda: Campaign.sweep(
            examples.basic_substrate(),
            states="all",
            formalisms=["IIT_3_0", "IIT_4_0_2023"],
            compute="ces",
            jobs=2,
        ),
        lambda: Campaign.ces(
            examples.basic_substrate(),
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            seconds_per_job=3600,
        ),
        lambda: Campaign.ces(
            examples.basic_substrate(),
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            seconds_per_job=0.022,  # divides the purviews of some mechanisms
        ),
    ],
    ids=["sweep", "structure", "purviews"],
)
def test_several_processes_give_the_same_results(tmp_path, monkeypatch, plan):
    monkeypatch.setattr(_resources, "cpu_budget", lambda: 2)
    results = []
    for workers in (1, 2):
        camp = plan().write(tmp_path / f"workers-{workers}")
        _run_all(camp.directory, workers=workers)
        results.append(camp.collect().results)
    assert results[0] == results[1]
    assert any(len(structure) for structure in results[0] if structure is not None)
