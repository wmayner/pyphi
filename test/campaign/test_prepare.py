import json
import math
import os
import re
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from pyphi import Substrate
from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import SlurmBackend
from pyphi.campaign.store import substrate_filename
from pyphi.conf import config
from pyphi.exceptions import ConfigurationError
from pyphi.partition import directed_bipartitions
from pyphi.partition import system_partition_types
from pyphi.serialize import load
from pyphi.sweeps import sweep
from pyphi.warnings import PyPhiWarning

AXES = {"states": "all", "subsets": "full", "formalisms": ["IIT_4_0_2026"]}


def test_prepare_writes_campaign_directory(tmp_path):
    directory = tmp_path / "camp"
    camp = Campaign.sweep(
        examples.basic_substrate(), **AXES, seconds_per_job=0.0022
    ).write(directory, backend="htcondor")
    assert isinstance(camp, Campaign)
    cs = camp.status()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["kind"] == "sweep"
    assert len(manifest["cells"]) == 8  # 2**3 states x 1 subset x 1 formalism
    assert len(manifest["cell_seconds"]) == 8
    assert sorted(i for task in manifest["tasks"] for i in task["cell_indices"]) == list(
        range(8)
    )
    assert (directory / "substrates" / substrate_filename(0)).exists()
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
        Campaign.sweep(examples.basic_substrate(), **AXES).write(directory)


@pytest.mark.parametrize(
    ("backend", "error"),
    [
        ("slrum", ValueError),
        (SlurmBackend(code_files=["missing.py"]), FileNotFoundError),
    ],
)
def test_a_failed_write_can_be_repeated(tmp_path, backend, error):
    plan = Campaign.map(abs, [-1, -2])
    with pytest.raises(error):
        plan.write(tmp_path / "camp", backend=backend)
    assert plan.write(tmp_path / "camp", backend="slurm").status().pending == (0, 1)


@pytest.mark.parametrize("label", [math.inf, Fraction(1, 3)])
@pytest.mark.parametrize("plan", [Campaign.sweep, Campaign.ces])
def test_labels_that_a_campaign_cannot_store_are_refused(plan, label):
    with pytest.raises(ValueError, match=re.escape(f"the label {label!r}")):
        plan({label: examples.basic_substrate()}, states=(1, 0, 0))


def test_a_campaign_stays_in_its_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Campaign.map(abs, [-1, -2]).write("camp")
    camp = Campaign.open("camp")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir("elsewhere")
    assert camp.run(mode="sequential", progress=False).complete
    assert camp.collect() == [1, 2]
    assert not list(tmp_path.glob("elsewhere/*"))


def test_default_packing_is_one_cell_per_task(tmp_path):
    Campaign.sweep(examples.basic_substrate(), **AXES).write(tmp_path / "c")
    manifest = json.loads((tmp_path / "c" / "manifest.json").read_text())
    assert all(len(task["cell_indices"]) == 1 for task in manifest["tasks"])


def test_jobs_and_seconds_per_job_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match=r"jobs.*seconds_per_job|seconds_per_job.*jobs"):
        Campaign.sweep(
            examples.basic_substrate(), **AXES, jobs=2, seconds_per_job=60
        ).write(tmp_path / "c")


def test_jobs_packing_is_cost_balanced_and_deterministic(tmp_path):
    Campaign.sweep(examples.basic_substrate(), **AXES, jobs=3).write(tmp_path / "a")
    Campaign.sweep(examples.basic_substrate(), **AXES, jobs=3).write(tmp_path / "b")
    ma = json.loads((tmp_path / "a" / "manifest.json").read_text())
    mb = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert [t["cell_indices"] for t in ma["tasks"]] == [
        t["cell_indices"] for t in mb["tasks"]
    ]
    assert len(ma["tasks"]) == 3


def test_admission_control_warns_and_strict_raises(tmp_path):
    too_long = r"seconds, longer than warn_above \(0.0001 seconds\)"
    substrate = examples.basic_substrate()
    for plan, options in (
        (Campaign.sweep, AXES),
        (Campaign.ces, {"states": (1, 0, 0), "formalisms": "IIT_4_0_2026"}),
    ):
        with pytest.warns(PyPhiWarning, match=too_long):
            planned = plan(substrate, **options, warn_above=0.0001)
        assert planned.warnings
        with pytest.raises(ValueError, match=too_long):
            plan(substrate, **options, warn_above=0.0001, strict=True)


def test_a_cell_without_a_search_takes_some_time():
    """Its connections make φₛ zero, but finding that out takes about a millisecond."""
    unconnected = Substrate(np.full((4, 2), 0.5))
    plan = Campaign.sweep(unconnected, **AXES, seconds_per_job=60)
    assert plan.n_cells == 4
    assert plan.n_tasks == 1
    assert plan.estimated_seconds == pytest.approx(0.004)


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
    assert plan.estimated_seconds > 0.4
    with pytest.raises(ValueError, match="could not be counted"):
        Campaign.sweep(ring, strict=True, **request)


def _double_phi(system):
    return 2.0


@pytest.mark.parametrize(
    "labels",
    [("T = 0.3, a/b", "T=0.3"), (0.3, 1), (True, False), ("x" * 300, "X" * 300)],
    ids=["text", "numbers", "booleans", "long names"],
)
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
    Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        formalisms=["IIT_4_0_2026"],
        compute=_double_phi,
    ).write(tmp_path / "c")
    task = load(tmp_path / "c" / "tasks" / "task-0000.json.gz")
    assert task.compute is None
    assert task.compute_ref == "test.campaign.test_prepare:_double_phi"


@pytest.mark.parametrize("defined_in", ["script", "function"])
def test_a_function_that_tasks_cannot_import_is_refused(defined_in, monkeypatch):
    monkeypatch.setattr(_double_phi, "__module__", "__main__")
    function = _double_phi if defined_in == "script" else lambda _system: 0.0
    message = "must be defined at the top level of a module"
    with pytest.raises(ValueError, match=message):
        Campaign.sweep(examples.basic_substrate(), states="all", compute=function)
    with pytest.raises(ValueError, match=message):
        Campaign.map(function, [1, 2])


def test_sweep_scaffold_writes_uniform_memory_column(tmp_path):
    directory = tmp_path / "camp"
    Campaign.sweep(examples.basic_substrate(), **AXES, request_memory="2GB").write(
        directory, backend="htcondor"
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["request_memory"] == "2GB"
    lines = (directory / "remaining.txt").read_text().splitlines()
    assert lines
    for line in lines:
        assert line.split(",")[1].strip() == "2048MB"


def test_iterator_states_survive_several_formalisms(tmp_path):
    import itertools

    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=itertools.product([0, 1], repeat=3),
        formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
        on_unreachable="skip",
    ).write(tmp_path / "camp")
    assert camp.n_cells == 2 * 8


def test_subsets_are_recorded_as_resolved_indices(tmp_path):
    Campaign.sweep(
        examples.basic_substrate(), states=[(1, 0, 0)], subsets=[("A", "B"), (1, 0)]
    ).write(tmp_path / "camp")
    manifest = json.loads((tmp_path / "camp" / "manifest.json").read_text())
    assert [cell[2] for cell in manifest["cells"]] == [[0, 1]]


@pytest.mark.parametrize(
    ("packing", "match"),
    [
        ({"jobs": 0}, "jobs must be"),
        ({"jobs": -1}, "jobs must be"),
        ({"jobs": 2.5}, "jobs must be"),
        ({"jobs": True}, "jobs must be"),
        ({"seconds_per_job": 0}, "seconds_per_job must be a positive number"),
        ({"seconds_per_job": -5.0}, "seconds_per_job must be a positive number"),
    ],
)
def test_packing_options_are_range_checked(tmp_path, packing, match):
    with pytest.raises(ValueError, match=match):
        Campaign.sweep(examples.basic_substrate(), states=(1, 0, 0), **packing).write(
            tmp_path / "camp"
        )
    assert not (tmp_path / "camp").exists()


@pytest.mark.parametrize("name", ["DIRECTED_BIPARTITION", "MY_SCHEME"])
def test_a_users_own_scheme_is_refused(name, monkeypatch):
    """The tasks would use the scheme of PyPhi with this name, or find none."""

    def scheme(units, unit_labels=None):
        return list(directed_bipartitions(units, unit_labels=unit_labels))[:1]

    monkeypatch.setitem(system_partition_types.store, name, scheme)
    with (
        config.override(system_partition_scheme=name),
        pytest.raises(ConfigurationError, match=f"{name}.* is not part of PyPhi"),
    ):
        Campaign.sweep(examples.basic_substrate(), states=(1, 0, 0))
