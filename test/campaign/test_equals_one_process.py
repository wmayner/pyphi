"""A campaign gives what one process gives, and each result stays with its item."""

import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest

from pyphi import AxisScope
from pyphi import CESScope
from pyphi import Substrate
from pyphi import System
from pyphi import _progress
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi import sweep
from pyphi.campaign import MISSING
from pyphi.campaign import Campaign
from pyphi.campaign import DaskBackend
from pyphi.campaign import LocalBackend
from pyphi.campaign import SlurmBackend
from pyphi.campaign.__main__ import main
from pyphi.campaign.models import MANIFEST_VERSION
from pyphi.campaign.store import substrate_filename
from pyphi.conf import presets
from pyphi.cost import MechanismWorkload
from pyphi.warnings import PyPhiWarning
from test.campaign.helpers import load_output
from test.campaign.helpers import requires_slurm_shell


@pytest.fixture(autouse=True)
def pin_config():
    with config.override(
        **presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        yield


def execute(plan, tmp_path):
    camp = plan.write(tmp_path / "run")
    assert camp.run(mode="sequential", progress=False).complete, camp.errors()
    return camp


def check_distinctions(tmp_path, substrate, state, formalism="IIT_4_0_2026"):
    options = {"states": state, "formalisms": formalism, "compute": "distinctions"}
    reference = sweep(substrate, parallel=False, progress=False, **options)
    camp = execute(Campaign.ces(substrate, **options), tmp_path)
    assert all("sia" not in record.kind for record in camp.manifest.tasks)
    pd.testing.assert_frame_equal(camp.collect().df, reference.df)


def test_tied_specification_matches_sweep(tmp_path):
    check_distinctions(tmp_path, examples.iit3_2014_fig4_substrate(), (1, 0, 0))


def test_null_sia_matches_sweep(tmp_path):
    substrate = Substrate(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), cm=np.eye(2))
    check_distinctions(tmp_path, substrate, (1, 0))


def test_iit3_congruence_matches_sweep(tmp_path):
    check_distinctions(tmp_path, examples.basic_substrate(), (1, 0, 0), "IIT_3_0")


def test_wrong_state_sia_rejected_on_collect(tmp_path):
    substrate = examples.basic_substrate()
    camp = execute(
        Campaign.ces(substrate, states=(1, 0, 0), compute="distinctions"), tmp_path
    )
    other = System(substrate, (1, 1, 0)).sia()
    with pytest.raises(ValueError):
        camp.collect_one(sia=other)


def test_missing_precomputed_sia_does_not_become_zero(tmp_path):
    substrate = examples.mayner_2026_monad_substrate()
    sia = System(substrate, (1,)).sia()
    camp = execute(Campaign.ces(substrate, states=(1,), sia=sia), tmp_path)
    assert camp.collect_one().sia.phi == sia.phi
    assert sia.phi > 0
    (camp.directory / "sia.json.gz").unlink()
    with pytest.raises(FileNotFoundError, match=r"sia\.json\.gz"):
        camp.collect_one()


def test_limits_can_name_a_unit_outside_some_of_the_systems(tmp_path):
    substrate = examples.iit4_2023_fig1a_substrate()
    options = {
        "states": (0, 1, 1),
        "subsets": [("A", "B"), ("A", "B", "C")],
        "compute": "ces",
        "scope": CESScope(mechanisms=AxisScope(within=("A", "C"))),
    }
    collected = execute(Campaign.ces(substrate, **options), tmp_path).collect()
    reference = sweep(substrate, parallel=False, progress=False, **options)
    pd.testing.assert_frame_equal(collected.df, reference.df)
    mechanisms = [[d.mechanism for d in ces.distinctions] for ces in collected.results]
    assert mechanisms == [[(0,)], [(0,), (0, 2)]]


def test_scope_replacement_detected(tmp_path):
    substrate = examples.xor_substrate()
    scope = CESScope(mechanisms=AxisScope(explicit=((0,),)))
    camp = execute(Campaign.ces(substrate, states=(0, 0, 0), scope=scope), tmp_path)
    assert camp.collect_one().scope == scope
    serialize.save(CESScope(), camp.directory / "scope.json.gz")
    with pytest.raises(RuntimeError, match="digest mismatch"):
        camp.collect_one()


def test_custom_workload_cannot_silently_narrow_full_ces(tmp_path):
    substrate = examples.xor_substrate()
    state = (0, 0, 0)
    workloads = {(0,): MechanismWorkload(seconds=7, max_repertoire_cells=2)}
    plan = Campaign.ces(substrate, states=state, workloads=workloads)
    got = execute(plan, tmp_path).collect_one()
    assert got.scope.mechanisms.explicit == ((0,),)
    assert got.big_phi == System(substrate, state).ces(scope=got.scope).big_phi
    assert got.big_phi < System(substrate, state).ces().big_phi


def test_workload_outside_scope_rejected():
    with pytest.raises(ValueError, match="out-of-scope"):
        Campaign.ces(
            examples.basic_substrate(),
            states=(1, 0, 0),
            scope=CESScope.up_to_order(1),
            workloads={(0, 1): MechanismWorkload(seconds=7, max_repertoire_cells=2)},
        )


@requires_slurm_shell
def test_sync_keeps_submitted_slurm_indices_stable(tmp_path):
    campaign = Campaign.map(abs, [-10, -20, -30]).write(
        tmp_path / "slurm", backend=SlurmBackend(python_executable=sys.executable)
    )
    # Slurm retains the submitted script. Reproduce delayed starts of its tasks.
    script = tmp_path / "submitted.sh"
    shutil.copyfile(campaign.directory / "pyphi.sbatch", script)
    for index in (0, 1, 2):
        subprocess.run(
            ["bash", str(script)],
            cwd=campaign.directory,
            env={**os.environ, "SLURM_ARRAY_TASK_ID": str(index)},
            check=True,
        )
        campaign.sync()
    assert campaign.collect() == [10, 20, 30]


def test_cli_can_save_integer_map(tmp_path):
    camp = execute(Campaign.map(abs, [-1, -2]), tmp_path)
    target = tmp_path / "result.json.gz"
    assert main(["collect", str(camp.directory), "--output", str(target)]) == 0
    assert serialize.load(target) == [1, 2]


def test_partial_map_keeps_item_positions(tmp_path):
    camp = Campaign.map(abs, [-10, -20, -30]).write(tmp_path / "partial")
    camp.run(mode="sequential", task_ids=[0, 2], progress=False)
    with pytest.warns(PyPhiWarning):
        partial = camp.collect(partial=True)
    assert partial == [10, MISSING, 30]


def test_partial_map_has_the_results_of_failed_tasks(tmp_path):
    camp = Campaign.map(math.sqrt, [4, -1, 9], jobs=1).write(tmp_path / "partial")
    assert camp.run(mode="sequential", progress=False).failed == (0,)
    with pytest.raises(RuntimeError, match="incomplete"):
        camp.collect()
    with pytest.warns(PyPhiWarning, match="incomplete"):
        assert camp.collect(partial=True) == [2.0, MISSING, 3.0]


def phi_unless_all_off(system):
    if not any(system.state):
        raise ValueError("all units are off")
    return system.sia()


def test_partial_sweep_has_the_results_of_failed_tasks(tmp_path):
    states = [(1, 0, 0), (0, 0, 0), (1, 1, 0)]
    axes = {"formalisms": "IIT_4_0_2026", "compute": phi_unless_all_off}
    camp = Campaign.sweep(examples.basic_substrate(), states=states, jobs=1, **axes)
    camp = camp.write(tmp_path / "partial")
    assert camp.run(mode="sequential", progress=False).failed == (0,)
    with pytest.warns(PyPhiWarning, match="incomplete"):
        partial = camp.collect(partial=True)
    expected = sweep(
        examples.basic_substrate(), states=[states[0], states[2]], progress=False, **axes
    )
    pd.testing.assert_frame_equal(partial.df, expected.df)


def test_collect_one_checks_original_cardinality(tmp_path):
    camp = Campaign.map(abs, [-10, -20]).write(tmp_path / "partial")
    camp.run(mode="sequential", task_ids=[1], progress=False)
    with pytest.raises(ValueError):
        camp.collect_one(partial=True)


def multiply(item, *, multiplier):
    return item * multiplier


class InlineClient:
    """Run the real backend and worker function with synchronous transport."""

    @staticmethod
    def submit(fn, *args, **_kwargs):
        values = [
            {name: value.result() for name, value in arg.items()}
            if isinstance(arg, dict)
            else arg
            for arg in args
        ]
        future = Future()
        future.set_result(fn(*values))
        return future


@pytest.mark.parametrize("cluster", [False, True])
@pytest.mark.parametrize(
    ("setting", "argument", "shown"),
    [
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (False, True, True),
    ],
)
def test_progress_bar_follows_the_setting(
    tmp_path, monkeypatch, capsys, cluster, setting, argument, shown
):
    """A campaign shows a bar if ``progress_bars`` is on, unless it is told otherwise."""
    monkeypatch.setattr(_progress, "DELAY", 0)
    if cluster:
        distributed = pytest.importorskip("distributed")
        monkeypatch.setattr(distributed, "as_completed", iter)
        backend = DaskBackend(InlineClient(), progress=argument)
    else:
        backend = LocalBackend(mode="sequential", progress=argument)
    camp = Campaign.map(abs, [-1, -2]).write(tmp_path / "camp")
    with config.override(progress_bars=setting):
        assert camp.run(backend).complete
    assert ("Campaign" in capsys.readouterr().err) == shown


def test_dask_detects_a_replaced_shared_input(tmp_path, monkeypatch):
    distributed = pytest.importorskip("distributed")
    monkeypatch.setattr(distributed, "as_completed", iter)
    camp = Campaign.map(multiply, [2], shared={"multiplier": 3}).write(tmp_path / "a")
    other = Campaign.map(multiply, [2], shared={"multiplier": 9}).write(tmp_path / "b")
    shutil.copyfile(
        other.directory / "shared.msgpack.gz", camp.directory / "shared.msgpack.gz"
    )
    assert camp.run(DaskBackend(InlineClient(), progress=False)).failed == (0,)
    assert "changed after the campaign was prepared" in camp.errors()[0].traceback


def test_dask_distinguishes_campaigns_with_same_basename(tmp_path, monkeypatch):
    distributed = pytest.importorskip("distributed")
    monkeypatch.setattr(distributed, "as_completed", iter)

    class RetainingClient(InlineClient):
        """Simulate a shared scheduler retaining an explicitly named task."""

        def __init__(self):
            self.live = {}

        def submit(self, fn, *args, key=None, **kwargs):
            if key is None:
                return super().submit(fn, *args, **kwargs)
            if key not in self.live:
                self.live[key] = super().submit(fn, *args, **kwargs)
            return self.live[key]

    backend = DaskBackend(RetainingClient(), progress=False)
    for item in (1, 2):
        camp = Campaign.map(abs, [-item]).write(tmp_path / str(item) / "run")
        camp.run(backend)
        assert camp.collect() == [item]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{}", "Unsupported campaign manifest version None"),
        ('{"manifest_version": 999}', "Unsupported campaign manifest version 999"),
        (
            '{"manifest_version": ',
            r"manifest\.json is damaged: Input data was truncated",
        ),
        (f'{{"manifest_version": {MANIFEST_VERSION}}}', r"manifest\.json is damaged"),
    ],
)
def test_a_manifest_that_cannot_be_read_is_refused(tmp_path, text, message):
    camp = Campaign.map(abs, [1]).write(tmp_path / "campaign")
    (camp.directory / "manifest.json").write_text(text)
    with pytest.raises(ValueError, match=message):
        Campaign.open(camp.directory)


@requires_slurm_shell
def test_changed_code_does_not_mix_results_on_resume(tmp_path, monkeypatch, request):
    import importlib

    mod = tmp_path / "campaign_review_score.py"
    mod.write_text("def score(x): return x * 2\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    score = importlib.import_module(mod.stem).score
    request.addfinalizer(lambda: sys.modules.pop(mod.stem, None))
    backend = SlurmBackend(code_files=(mod,), python_executable=sys.executable)
    camp = Campaign.map(score, [3, 3]).write(tmp_path / "code", backend=backend)

    def run_first():
        subprocess.run(
            ["bash", "pyphi.sbatch"],
            cwd=camp.directory,
            env={**os.environ, "SLURM_ARRAY_TASK_ID": "0"},
            check=True,
        )
        camp.sync()

    run_first()
    mod.write_text("def score(x): return x * 100\n")
    with pytest.raises(ValueError, match="staged code or data changed"):
        camp.stage(backend)
    # The submitted script still sees the original module.
    subprocess.run(
        ["bash", "pyphi.sbatch"],
        cwd=camp.directory,
        env={**os.environ, "SLURM_ARRAY_TASK_ID": "1"},
        check=True,
    )
    assert camp.collect() == [6, 6]


def test_collect_uses_preparation_precision(tmp_path):
    sub = examples.mayner_2026_monad_substrate(p=0.5000001)
    with config.override(precision=12):
        camp = execute(Campaign.sweep(sub, states=(1,)), tmp_path)
        first = camp.collect().df
        assert first.iloc[0]["is_irreducible"]
    with config.override(precision=6):
        pd.testing.assert_frame_equal(camp.collect().df, first)


def test_good_inputs_round_trip(tmp_path):
    """Reopening a completed map keeps valid shared inputs and results."""
    camp = execute(Campaign.map(multiply, [2, 3], shared={"multiplier": 3}), tmp_path)
    assert Campaign.open(camp.directory).collect() == [6, 9]
    check_distinctions(tmp_path / "direct", examples.basic_substrate(), (1, 0, 0))


def identity(item):
    return item


def describe_system(system):
    return {"state": tuple(system.state), "data": [None, np.array([1, 2])]}


def unsupported(item):
    return object() if item == 2 else item


def test_unsupported_output_is_a_per_item_failure(tmp_path):
    camp = Campaign.map(unsupported, [1, 2, 3], jobs=1).write(tmp_path / "bad")
    assert camp.run(mode="sequential", progress=False).failed == (0,)
    (error,) = camp.errors()
    assert error.entry_index == 1
    assert "an object of type object can't be saved" in error.traceback
    output = load_output(camp.directory, 0)
    assert [e.status for e in output.entries] == ["ok", "error", "ok"]


def test_script_local_functions_rejected_at_planning(monkeypatch):
    monkeypatch.setattr(identity, "__module__", "__main__")
    with pytest.raises(ValueError, match="importable module"):
        Campaign.map(identity, [1])


def test_partial_result_preserves_none_in_export(tmp_path):
    camp = Campaign.map(identity, [None, 2]).write(tmp_path / "partial")
    camp.run(mode="sequential", task_ids=[0], progress=False)
    target = tmp_path / "out.msgpack.gz"
    with pytest.warns(PyPhiWarning):
        assert (
            main(["collect", str(camp.directory), "--partial", "--output", str(target)])
            == 0
        )
    assert serialize.load(target) == [None, MISSING]


@pytest.mark.parametrize("suffix", ["json.gz", "msgpack.gz"])
def test_callable_sweep_export(tmp_path, suffix):
    camp = execute(
        Campaign.sweep(
            examples.basic_substrate(), states=(1, 0, 0), compute=describe_system
        ),
        tmp_path,
    )
    target = tmp_path / f"out.{suffix}"
    assert main(["collect", str(camp.directory), "--output", str(target)]) == 0
    loaded = serialize.load(target)
    pd.testing.assert_frame_equal(loaded.df, camp.collect().df)
    (payload,) = loaded.results
    assert payload["state"] == (1, 0, 0)
    assert payload["data"][0] is None
    np.testing.assert_array_equal(payload["data"][1], [1, 2])


def test_staged_directory_is_pinned_across_submissions(tmp_path):
    from pyphi.campaign import HTCondorBackend

    data = tmp_path / "observations"
    data.mkdir()
    (data / "data.txt").write_text("original")
    backend = HTCondorBackend(extra_files=(data,))
    camp = Campaign.map(abs, [-1]).write(tmp_path / "submit", backend=backend)
    camp.stage(backend)
    (data / "data.txt").write_text("new")
    with pytest.raises(ValueError, match="staged code or data changed"):
        camp.stage(backend)
    assert (camp.directory / "observations/data.txt").read_text() == "original"


@requires_slurm_shell
def test_worker_detects_staged_input_changed_after_submission(tmp_path):
    data = tmp_path / "data.txt"
    data.write_text("original")
    backend = SlurmBackend(extra_files=(data,), python_executable=sys.executable)
    camp = Campaign.map(abs, [-1]).write(tmp_path / "submit", backend=backend)
    (camp.directory / "data.txt").write_text("changed")
    proc = subprocess.run(
        ["bash", "pyphi.sbatch"],
        cwd=camp.directory,
        env={**os.environ, "SLURM_ARRAY_TASK_ID": "0"},
        check=False,
    )
    assert proc.returncode == 1
    assert camp.status().failed == (0,)
    assert "staged input digest mismatch" in camp.errors()[0].traceback


def test_threaded_metrics(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pyphi.campaign import runner

    monkeypatch.setattr(
        runner,
        "time",
        SimpleNamespace(
            perf_counter=lambda: 0.0,
            thread_time=lambda: 0.0,
        ),
    )
    camp = Campaign.map(abs, [-1, -2]).write(tmp_path / "threads")
    assert camp.run(mode="thread", workers=2, progress=False).complete
    assert camp.metrics()["cache_hits"].isna().all()


@pytest.mark.parametrize("compute", ["ces", "distinctions"])
def test_declared_resolution_file_required_unless_overridden(tmp_path, compute):
    sub = examples.basic_substrate()
    state = (1, 0, 0)
    sia = System(sub, state).sia()
    resolution = sia.system_state
    camp = execute(
        Campaign.ces(sub, states=state, compute=compute, resolution_state=resolution),
        tmp_path,
    )
    expected = camp.collect().df
    (camp.directory / "resolution_state-0000.json.gz").unlink()
    with pytest.raises(FileNotFoundError, match="resolution_state"):
        camp.collect()
    pd.testing.assert_frame_equal(expected, camp.collect(resolution_state=resolution).df)
    with pytest.raises(ValueError, match="either sia or resolution_state"):
        camp.collect(sia=sia, resolution_state=resolution)


@pytest.mark.parametrize("artifact", ["task", "substrate"])
def test_dask_detects_replaced_sweep_inputs(tmp_path, monkeypatch, artifact):
    distributed = pytest.importorskip("distributed")
    monkeypatch.setattr(distributed, "as_completed", iter)
    camp = Campaign.sweep(examples.basic_substrate(), states=(1, 0, 0)).write(
        tmp_path / "run"
    )
    other = Campaign.sweep(examples.xor_substrate(), states=(0, 0, 0)).write(
        tmp_path / "other"
    )
    name = (
        "tasks/task-0000.json.gz"
        if artifact == "task"
        else f"substrates/{substrate_filename(0)}"
    )
    shutil.copyfile(other.directory / name, camp.directory / name)
    assert camp.run(DaskBackend(InlineClient(), progress=False)).failed == (0,)
    assert "changed after the campaign was prepared" in camp.errors()[0].traceback
