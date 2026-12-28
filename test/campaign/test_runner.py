import subprocess
import sys

import pytest

from pyphi import examples
from pyphi import parallel
from pyphi.campaign import Campaign
from pyphi.campaign import prepare
from pyphi.campaign.runner import run_task
from pyphi.serialize import load
from test.campaign.helpers import _run_all
from test.campaign.helpers import load_output

AXES = {"states": "all", "subsets": "full", "formalisms": ["IIT_4_0_2026"]}


@pytest.fixture()
def campaign_dir(tmp_path):
    directory = tmp_path / "camp"
    prepare(examples.basic_substrate(), **AXES, directory=directory, jobs=2)
    return directory


def test_run_task_writes_output(campaign_dir):
    rc = run_task(
        campaign_dir / "tasks" / "task-0000.json.gz",
        substrates_dir=campaign_dir / "substrates",
        outputs_dir=campaign_dir / "outputs",
    )
    assert rc == 0
    out = load_output(campaign_dir, 0)
    task = load(campaign_dir / "tasks" / "task-0000.json.gz")
    assert out.task_id == 0
    assert len(out.entries) == len(task.cells)
    assert all(e.status in ("ok", "skipped") for e in out.entries)
    assert any(e.status == "ok" for e in out.entries)


def test_runner_cli_via_subprocess(campaign_dir):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyphi.campaign",
            "run",
            str(campaign_dir / "tasks" / "task-0001.json.gz"),
            "--substrates",
            str(campaign_dir / "substrates"),
            "--outputs",
            str(campaign_dir / "outputs"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert load_output(campaign_dir, 1).task_id == 1


def _exploding(system):
    raise RuntimeError("deliberate test failure")


def test_error_cell_recorded_and_exit_nonzero(tmp_path):
    from pyphi.warnings import PyPhiWarning

    directory = tmp_path / "camp"
    with pytest.warns(PyPhiWarning, match="not in code_files"):
        prepare(
            examples.basic_substrate(),
            states=[(1, 0, 0), (0, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            compute=_exploding,
            directory=directory,
            jobs=1,
        )
    rc = run_task(
        directory / "tasks" / "task-0000.json.gz",
        substrates_dir=directory / "substrates",
        outputs_dir=directory / "outputs",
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
        prepare(examples.basic_substrate(), **AXES, directory=directory, jobs=1)
    task = load(directory / "tasks" / "task-0000.json.gz")
    assert task.config_overrides["precision"] == 7


def runs_in_a_worker(item):
    if item < 0:
        raise ValueError(item)
    return parallel._in_worker.get()


@pytest.mark.parametrize("workers", [1, 2])
def test_processes_divide_the_items_of_a_task(tmp_path, monkeypatch, workers):
    monkeypatch.setattr(parallel, "cpu_budget", lambda: 2)
    camp = Campaign.map(runs_in_a_worker, [1, -1, 1], jobs=1).write(tmp_path / "camp")
    run_task(
        camp.directory / "tasks" / "task-0000.json.gz",
        outputs_dir=camp.directory / "outputs",
        workers=workers,
    )
    first, second, third = load_output(camp.directory, 0).entries
    assert first.result is third.result is (workers == 2)
    assert "ValueError" in second.traceback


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
            units_per_job=1e9,
        ),
    ],
    ids=["sweep", "structure"],
)
def test_several_processes_give_the_same_results(tmp_path, monkeypatch, plan):
    monkeypatch.setattr(parallel, "cpu_budget", lambda: 2)
    results = []
    for workers in (1, 2):
        camp = plan().write(tmp_path / f"workers-{workers}")
        _run_all(camp.directory, workers=workers)
        results.append(camp.collect().results)
    assert results[0] == results[1]
    assert any(len(structure) for structure in results[0] if structure is not None)
