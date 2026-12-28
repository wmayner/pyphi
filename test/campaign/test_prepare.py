import json
import os

import pandas as pd
import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import prepare
from pyphi.serialize import load
from pyphi.sweeps import sweep
from pyphi.warnings import PyPhiWarning

AXES = {"states": "all", "subsets": "full", "formalisms": ["IIT_4_0_2026"]}


def test_prepare_writes_campaign_directory(tmp_path):
    directory = tmp_path / "camp"
    camp = prepare(
        examples.basic_substrate(), **AXES, directory=directory, units_per_job=50.0
    )
    assert isinstance(camp, Campaign)
    cs = camp.status()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["kind"] == "sweep"
    assert len(manifest["cells"]) == 8  # 2**3 states x 1 subset x 1 formalism
    assert len(manifest["weights"]) == 8
    assert sorted(i for task in manifest["tasks"] for i in task["cell_indices"]) == list(
        range(8)
    )
    assert (directory / "substrates" / "substrate-0.msgpack.gz").exists()
    task = load(directory / "tasks" / "task-0000.json.gz")
    assert task.kind == "sweep_cells"
    assert task.skip_uncomputable is True
    assert (directory / "outputs").is_dir()
    if os.name == "posix":  # Windows has no executable bit to set
        assert (directory / "run_task.sh").stat().st_mode & 0o111
    submit = (directory / "pyphi.sub").read_text()
    assert "queue task_id, memory, input_files from remaining.txt" in submit
    assert "transfer_input_files = $(input_files)" in submit
    assert "PYPHI_WELCOME_OFF=1" in submit
    assert "log                 = logs/campaign.log" in submit
    assert "container_image" in submit
    assert "pyphi.sif" in submit
    remaining = (directory / "remaining.txt").read_text().splitlines()
    assert [line.split(",")[0].strip() for line in remaining] == [
        str(t) for t in range(cs.n_tasks)
    ]
    assert cs.pending == tuple(range(cs.n_tasks))
    assert cs.done == ()


def test_prepare_refuses_existing_directory(tmp_path):
    directory = tmp_path / "camp"
    directory.mkdir()
    with pytest.raises(FileExistsError):
        prepare(examples.basic_substrate(), **AXES, directory=directory)


def test_default_packing_is_one_cell_per_task(tmp_path):
    prepare(examples.basic_substrate(), **AXES, directory=tmp_path / "c")
    manifest = json.loads((tmp_path / "c" / "manifest.json").read_text())
    assert all(len(task["cell_indices"]) == 1 for task in manifest["tasks"])


def test_jobs_and_units_per_job_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match=r"jobs.*units_per_job|units_per_job.*jobs"):
        prepare(
            examples.basic_substrate(),
            **AXES,
            directory=tmp_path / "c",
            jobs=2,
            units_per_job=10.0,
        )


def test_jobs_packing_is_cost_balanced_and_deterministic(tmp_path):
    prepare(examples.basic_substrate(), **AXES, directory=tmp_path / "a", jobs=3)
    prepare(examples.basic_substrate(), **AXES, directory=tmp_path / "b", jobs=3)
    ma = json.loads((tmp_path / "a" / "manifest.json").read_text())
    mb = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert [t["cell_indices"] for t in ma["tasks"]] == [
        t["cell_indices"] for t in mb["tasks"]
    ]
    assert len(ma["tasks"]) == 3


def test_admission_control_warns_and_strict_raises(tmp_path):
    with pytest.warns(PyPhiWarning, match="exceeds"):
        prepare(
            examples.basic_substrate(),
            **AXES,
            directory=tmp_path / "warn",
            infeasible_threshold=1.0,
        )
    with pytest.raises(ValueError, match="exceeds"):
        prepare(
            examples.basic_substrate(),
            **AXES,
            directory=tmp_path / "strict",
            infeasible_threshold=1.0,
            strict=True,
        )


def test_a_cell_whose_work_cannot_be_counted_is_reported(monkeypatch):
    """A partial count says nothing about whether the cell is feasible."""
    from pyphi.campaign import plan as planning
    from pyphi.campaign.campaign import Campaign
    from pyphi.scope import CESScope
    from test.golden.perf_fixtures import noisy_ring

    count = planning.estimate_analysis
    monkeypatch.setattr(
        planning,
        "estimate_analysis",
        lambda *args, **kwargs: count(*args, **{**kwargs, "limit": 1_000}),
    )
    request = {
        "states": [(0,) * 7, (1,) * 7],
        "formalisms": "IIT_4_0_2026",
        "compute": "ces",
        "scope": CESScope.up_to_order(3),
    }
    ring = noisy_ring(7, seed=0)
    with pytest.warns(PyPhiWarning, match="could not be counted"):
        plan = Campaign.sweep(ring, **request)
    assert len(plan.warnings) == 2
    assert plan.total_units > 10_000
    with pytest.raises(ValueError, match="could not be counted"):
        Campaign.sweep(ring, strict=True, **request)


def _double_phi(system):
    return 2.0


@pytest.mark.parametrize("labels", [("T = 0.3, a/b", "T=0.3"), (0.3, 1)])
@pytest.mark.parametrize("compute", ["sia", "ces"])
def test_campaigns_accept_the_labels_of_a_sweep(tmp_path, labels, compute):
    substrates = dict(
        zip(labels, (examples.basic_substrate(), examples.xor_substrate()), strict=True)
    )
    request = {"states": [(0, 0, 0)], "formalisms": ["IIT_4_0_2023"]}
    plan = Campaign.sweep if compute == "sia" else Campaign.ces
    camp = plan(substrates, **request).write(tmp_path / "camp")
    camp.run(mode="sequential", progress=False)
    result = camp.collect()
    expected = sweep(substrates, compute=compute, progress=False, **request)
    pd.testing.assert_frame_equal(result.df, expected.df)
    assert result.provenance.wall_time == pytest.approx(camp.metrics()["wall_s"].sum())


def test_callable_compute_recorded_by_reference(tmp_path):
    with pytest.warns(PyPhiWarning, match="not in code_files"):
        prepare(
            examples.basic_substrate(),
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            compute=_double_phi,
            directory=tmp_path / "c",
        )
    task = load(tmp_path / "c" / "tasks" / "task-0000.json.gz")
    assert task.compute is None
    assert task.compute_ref == "test.campaign.test_prepare:_double_phi"


def test_lambda_compute_rejected(tmp_path):
    with pytest.raises(ValueError, match="importable"):
        prepare(
            examples.basic_substrate(),
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            compute=lambda _s: 0.0,
            directory=tmp_path / "c",
        )


def test_sweep_scaffold_writes_uniform_memory_column(tmp_path):
    directory = tmp_path / "camp"
    prepare(
        examples.basic_substrate(),
        **AXES,
        directory=directory,
        request_memory="2GB",
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["request_memory"] == "2GB"
    lines = (directory / "remaining.txt").read_text().splitlines()
    assert lines
    for line in lines:
        assert line.split(",")[1].strip() == "2048MB"


def test_iterator_states_survive_several_formalisms(tmp_path):
    import itertools

    camp = prepare(
        examples.basic_substrate(),
        states=itertools.product([0, 1], repeat=3),
        formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
        directory=tmp_path / "camp",
    )
    assert camp.n_cells == 2 * 8


def test_subsets_are_recorded_as_resolved_indices(tmp_path):
    prepare(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        subsets=[("A", "B"), (1, 0)],
        directory=tmp_path / "camp",
    )
    manifest = json.loads((tmp_path / "camp" / "manifest.json").read_text())
    assert [cell[2] for cell in manifest["cells"]] == [[0, 1]]


@pytest.mark.parametrize(
    ("packing", "match"),
    [
        ({"jobs": 0}, "jobs must be"),
        ({"jobs": -1}, "jobs must be"),
        ({"jobs": 2.5}, "jobs must be"),
        ({"jobs": True}, "jobs must be"),
        ({"units_per_job": 0}, "units_per_job must be a positive number"),
        ({"units_per_job": -5.0}, "units_per_job must be a positive number"),
    ],
)
def test_packing_options_are_range_checked(tmp_path, packing, match):
    with pytest.raises(ValueError, match=match):
        prepare(
            examples.basic_substrate(),
            states=(1, 0, 0),
            directory=tmp_path / "camp",
            **packing,
        )
    assert not (tmp_path / "camp").exists()
