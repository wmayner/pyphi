import json

import pytest

from pyphi import examples
from pyphi.campaign import collect
from pyphi.campaign import prepare_ces
from pyphi.campaign import scope_report
from pyphi.campaign.runner import run_task
from pyphi.campaign.scope import AxisScope
from pyphi.campaign.scope import CESScope
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.serialize import load
from pyphi.system import System
from pyphi.warnings import PyPhiWarning
from test.campaign.helpers import BASIC_STATE
from test.campaign.helpers import SPLIT_BUDGET
from test.campaign.helpers import _run_all

PIN = {"parallel": False, "progress_bars": False}


def _resolution_state(system):
    from pyphi.conf import config as _config
    from pyphi.formalism.iit4 import system_intrinsic_specification
    from pyphi.measures.distribution import resolve_mechanism_measure

    return system_intrinsic_specification(
        system,
        specification_measure=resolve_mechanism_measure(
            _config.formalism.iit.specification_measure
        ),
    )


def _campaign(tmp_path, formalism, *, budget=SPLIT_BUDGET, **kwargs):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms=formalism,
        directory=directory,
        units_per_job=budget,
        **kwargs,
    )
    _run_all(directory)
    return directory


@pytest.mark.parametrize(
    "formalism, budget",
    [
        ("IIT_4_0_2026", 5.0),  # Keep one end-to-end check below the cost floor.
        ("IIT_4_0_2026", SPLIT_BUDGET),
        ("IIT_4_0_2023", SPLIT_BUDGET),
    ],
)
def test_sharded_equals_unsharded(tmp_path, formalism, budget):
    directory = _campaign(tmp_path, formalism, budget=budget)
    result = collect(directory)
    with config.override(**presets.by_name[formalism], **PIN):
        reference = System(examples.basic_substrate(), BASIC_STATE).ces()
    assert float(result.sia.phi) == float(reference.sia.phi)
    assert len(result.distinctions) == len(reference.distinctions)
    got = sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in result.distinctions
    )
    want = sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in reference.distinctions
    )
    assert got == want
    assert float(result.relations.sum_phi()) == float(reference.relations.sum_phi())


def test_iit3_campaign_completes_and_equals_unsharded(tmp_path):
    # IIT 3.0's sia takes no partition restriction, so its whole-system SIA
    # runs as one task; every task must succeed.
    directory = _campaign(tmp_path, "IIT_3_0")
    result = collect(directory)
    with config.override(**presets.by_name["IIT_3_0"], **PIN):
        reference = System(examples.basic_substrate(), BASIC_STATE).ces()
    assert float(result.sia.phi) == float(reference.sia.phi)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in result.distinctions
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in reference.distinctions
    )


def test_iit3_partial_collect_before_the_sia_finishes(tmp_path):
    """Without its SIA an IIT 3.0 campaign assembles the distinctions it has,
    with no congruence to resolve, instead of failing in IIT 4.0 congruence."""
    from pyphi.models import IIT3SystemIrreducibilityAnalysis
    from pyphi.relations import NullRelations

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_3_0",
        directory=directory,
        units_per_job=SPLIT_BUDGET,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    sia_tasks = {
        row["task_id"] for row in manifest["tasks"] if row["kind"] == "sia_shard"
    }
    assert sia_tasks
    for row in manifest["tasks"]:
        if row["task_id"] not in sia_tasks:
            run_task(
                directory / "tasks" / f"task-{row['task_id']:04d}.json.gz",
                substrates_dir=directory / "substrates",
                outputs_dir=directory / "outputs",
            )
    with pytest.warns(PyPhiWarning, match="incomplete"):
        partial = collect(directory, partial=True)
    assert isinstance(partial.sia, IIT3SystemIrreducibilityAnalysis)
    assert isinstance(partial.relations, NullRelations)
    _run_all(directory)
    complete = collect(directory)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in partial.distinctions
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in complete.distinctions
    )


def test_resolution_state_is_rejected_under_iit3(tmp_path):
    """IIT 3.0 resolves no congruence, so a resolution state has no meaning."""
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        state = _resolution_state(System(examples.basic_substrate(), BASIC_STATE))
    with pytest.raises(ValueError, match=r"IIT 3\.0"):
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_3_0",
            directory=tmp_path / "camp",
            units_per_job=SPLIT_BUDGET,
            resolution_state=state,
        )
    assert not (tmp_path / "camp").exists()
    directory = _campaign(tmp_path, "IIT_3_0")
    with pytest.raises(ValueError, match=r"IIT 3\.0"):
        collect(directory, resolution_state=state)


def test_scope_report_includes_the_rounded_self_relation():
    """The analytical density rounds before multiplication by the overlap."""
    from types import SimpleNamespace

    from pyphi.campaign import _build_scope_report
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import AnalyticalRelations
    from test.conftest import IIT_4_CONFIG
    from test.relations.oracle import make_distinctions

    with IIT_4_CONFIG:
        atoms = dict.fromkeys(range(11), 1)
        ds = make_distinctions([((0,), 0.1, atoms, atoms)], n_units=11)
        ces = CauseEffectStructure(None, ds, AnalyticalRelations(ds))
        assert ces.sum_phi_relations == (0.1 / 11) * 11 > 0.1
        report = _build_scope_report(
            {"mechanism_workloads": [(0,)]},
            SimpleNamespace(node_indices=tuple(atoms)),
            ces,
            set(),
            "shards",
            1,
        )
    assert report.sum_phi_r_upper >= report.sum_phi_r_observed
    assert report.big_phi_upper >= ces.big_phi


def test_scope_report_written_and_certified(tmp_path):
    scope = CESScope(mechanisms=AxisScope(containing=(0,)))
    directory = _campaign(tmp_path, "IIT_4_0_2026", scope=scope)
    result = collect(directory)
    report = scope_report(directory)
    assert report.mechanisms_possible == 7
    assert report.mechanisms_admitted == 4
    # Mechanism (0, 2) has no effect purview and therefore no effect tasks.
    assert not report.missing_groups
    assert report.mechanisms_computed == 4
    assert result.scope == result.distinctions.scope == scope
    assert report.resolved_distinctions == len(result.distinctions)
    assert report.sum_phi_r_observed == float(result.relations.sum_phi())
    assert report.sum_phi_r_lower == float(result.relations.sum_phi())
    assert report.sum_phi_r_upper is None or (
        report.sum_phi_r_upper >= report.sum_phi_r_lower
    )
    assert (directory / "scope_report.json").exists()

    # Delete one real output and ensure collection narrows the saved scope.
    manifest = json.loads((directory / "manifest.json").read_text())
    victim = next(
        row["task_id"] for row in manifest["tasks"] if row["kind"] == "ces_shard"
    )
    (directory / "outputs" / f"task-{victim:04d}.json.gz").unlink()
    with pytest.warns(PyPhiWarning):
        partial = collect(directory, partial=True)
    report = scope_report(directory)
    assert report.missing_groups
    assert partial.scope is not None
    assert partial.distinctions.scope == partial.scope
    assert partial.scope.mechanisms.explicit is not None
    assert report.sum_phi_r_lower is None


def test_precomputed_sia_mode(tmp_path):
    import pyphi

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        sia = pyphi.System(examples.basic_substrate(), BASIC_STATE).sia()
    directory = _campaign(tmp_path, "IIT_4_0_2026", sia=sia)
    result = collect(directory)
    assert float(result.sia.phi) == float(sia.phi)


def test_no_sia_mode_carries_no_phi_s(tmp_path):
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

    directory = tmp_path / "camp"
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = System(examples.basic_substrate(), BASIC_STATE)
        state = _resolution_state(system)
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=SPLIT_BUDGET,
        resolution_state=state,
    )
    _run_all(directory)
    result = collect(directory)
    assert isinstance(result.sia, NullSystemIrreducibilityAnalysis)
    assert len(result.distinctions) >= 1


def test_version_guard_refuses_mismatched_outputs(tmp_path):
    directory = _campaign(tmp_path, "IIT_4_0_2026")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["pyphi_version"] = "0.0.0.invalid.test"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="prepared under"):
        collect(directory)


def test_partial_collect_reports_missing_groups(tmp_path):
    directory = _campaign(tmp_path, "IIT_4_0_2026")
    # Removing the sole cause purview of (1,) must exclude that
    # distinction while leaving the other contributing mechanism intact.
    assert {d.mechanism for d in collect(directory).distinctions} == {(1,), (2,)}
    (victim,) = (
        path.name
        for path in (directory / "tasks").glob("task-*.json.gz")
        if (task := load(path)).kind == "ces_shard"
        and task.spec.mechanism == (1,)
        and task.spec.direction == "CAUSE"
    )
    (directory / "outputs" / victim).unlink()
    with pytest.raises(RuntimeError, match="incomplete"):
        collect(directory)
    with pytest.warns(PyPhiWarning):
        partial = collect(directory, partial=True)
    report = scope_report(directory)
    assert "range:(1,):CAUSE" in report.missing_groups
    assert {d.mechanism for d in partial.distinctions} == {(2,)}


def test_multi_state_collect_returns_sweep_result(tmp_path):
    import pyphi
    from pyphi.sweeps import SweepResult

    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=states,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    _run_all(directory)
    result = collect(directory)
    assert isinstance(result, SweepResult)
    assert len(result.results) == 2
    # each cell's structure equals the local computation
    for state, structure in zip(states, result.results, strict=True):
        with pyphi.config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
            local = pyphi.System(substrate, state).ces()
        assert sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in structure.distinctions
        ) == sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in local.distinctions
        )
    reports = scope_report(directory)
    assert set(reports) == {
        (0, "IIT_4_0_2026", (0, 1, 2), tuple(state)) for state in states
    }


def test_weakly_connected_subset_collects(tmp_path):
    """A subset without strong connectivity short-circuits its SIA; shards
    carry that result instead of failing."""
    import pyphi

    substrate = examples.basic_substrate()
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=BASIC_STATE,
        subsets=[(0, 1)],
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    _run_all(directory)
    result = collect(directory)
    with pyphi.config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        local = pyphi.System(substrate, BASIC_STATE, subset=(0, 1)).ces()
    assert float(result.sia.phi) == float(local.sia.phi)
    assert sorted(
        (tuple(d.mechanism), round(float(d.phi), 10)) for d in result.distinctions
    ) == sorted(
        (tuple(d.mechanism), round(float(d.phi), 10)) for d in local.distinctions
    )


def test_multi_subset_sweep_collects_each_cell(tmp_path):
    import pyphi
    from pyphi.sweeps import SweepResult

    substrate = examples.basic_substrate()
    subsets = [(0, 1, 2), (0, 1)]
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=BASIC_STATE,
        subsets=subsets,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    _run_all(directory)
    result = collect(directory)
    assert isinstance(result, SweepResult)
    for subset, structure in zip(subsets, result.results, strict=True):
        with pyphi.config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
            local = pyphi.System(substrate, BASIC_STATE, subset=subset).ces()
        assert sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in structure.distinctions
        ) == sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in local.distinctions
        )


@pytest.mark.parametrize("labeled_scope", [False, True])
def test_two_substrate_sweep_collects_per_label(tmp_path, labeled_scope):
    from pyphi import Substrate
    from pyphi.sweeps import SweepResult

    # The same request must resolve to different indices on each substrate.
    first = examples.iit4_2023_fig1a_substrate()
    second = Substrate(first.tpm, cm=first.cm, node_labels=("C", "B", "A"))
    state = (0, 1, 1)
    scope = None
    if labeled_scope:
        scope = CESScope(
            mechanisms=AxisScope(explicit=(("C",), ("A", "B"))),
            cause_purviews=AxisScope(within=("A", "B", "C")),
            effect_purviews=AxisScope(containing=("C",)),
        )
    directory = tmp_path / "camp"
    prepare_ces(
        {"a": first, "b": second},
        states=state,
        scope=scope,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    assert (directory / "substrates" / "substrate-a.msgpack.gz").exists()
    assert (directory / "substrates" / "substrate-b.msgpack.gz").exists()
    _run_all(directory)
    result = collect(directory)
    assert isinstance(result, SweepResult)
    assert len(result.results) == 2
    with config.override(**presets.iit4_2026, **PIN):
        for substrate, ces in zip((first, second), result.results, strict=True):
            direct = System(substrate, state).ces(scope=scope)
            assert ces == direct
            assert ces.scope == direct.scope
            assert ces.big_phi > 0


def test_assemble_without_sia_warns_when_resolution_state_missing(monkeypatch):
    """With no resolution state, collect computes
    system_intrinsic_specification itself — ~4^n, so large systems get a
    warning pointing at the escape hatches before the computation starts."""
    import pyphi.campaign as campaign_mod
    from pyphi.warnings import PyPhiWarning

    monkeypatch.setattr(campaign_mod, "_RESOLUTION_STATE_WARN_UNITS", 2)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = System(examples.basic_substrate(), (1, 0, 0))
        distinctions = system.distinctions()
        with pytest.warns(PyPhiWarning, match="resolution_state"):
            campaign_mod._assemble_without_sia(system, distinctions, None)


def test_multi_state_per_cell_resolution_matches_single_cell_campaigns(tmp_path):
    """One campaign spanning several states with per-cell resolution states
    plans the same shards the equivalent single-cell campaigns would and
    collects each structure congruence-resolved against its own state."""
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.sweeps import SweepResult

    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        resolution = {tuple(s): _resolution_state(System(substrate, s)) for s in states}

    multi_dir = tmp_path / "multi"
    prepare_ces(
        substrate,
        states=states,
        formalisms="IIT_4_0_2026",
        directory=multi_dir,
        units_per_job=SPLIT_BUDGET,
        resolution_state=resolution,
    )
    _run_all(multi_dir)
    result = collect(multi_dir)
    assert isinstance(result, SweepResult)

    multi_manifest = json.loads((multi_dir / "manifest.json").read_text())
    per_cell: dict = {}
    for row in multi_manifest["tasks"]:
        per_cell.setdefault(row["cell"], []).append((row["kind"], row["units"]))

    for i, s in enumerate(states):
        single_dir = tmp_path / f"single{i}"
        prepare_ces(
            substrate,
            states=s,
            formalisms="IIT_4_0_2026",
            directory=single_dir,
            units_per_job=SPLIT_BUDGET,
            resolution_state=resolution[tuple(s)],
        )
        _run_all(single_dir)
        single = collect(single_dir)
        structure = result.results[i]
        assert isinstance(structure.sia, NullSystemIrreducibilityAnalysis)
        got = sorted(
            (d.mechanism, d.cause.purview, d.effect.purview, round(float(d.phi), 12))
            for d in structure.distinctions
        )
        want = sorted(
            (d.mechanism, d.cause.purview, d.effect.purview, round(float(d.phi), 12))
            for d in single.distinctions
        )
        assert got == want
        assert float(structure.relations.sum_phi()) == float(single.relations.sum_phi())
        # Identical shard ladder, cell for cell.
        single_manifest = json.loads((single_dir / "manifest.json").read_text())
        assert per_cell[i] == [(r["kind"], r["units"]) for r in single_manifest["tasks"]]

    # The collect-time override accepts the same mapping form.
    again = collect(multi_dir, resolution_state=resolution)
    assert isinstance(again, SweepResult)
    assert len(again.results) == 2


@pytest.mark.parametrize("formalism", ["IIT_4_0_2026", "IIT_3_0"])
def test_unsharded_by_default(tmp_path, formalism):
    """Without units_per_job each cell's structure is one task."""
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms=formalism,
        directory=directory,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["units_per_job"] is None
    tasks = sorted((directory / "tasks").glob("task-*.json.gz"))
    assert 1 <= len(tasks) <= 2  # the structure, and the SIA under IIT 4.0
    _run_all(directory)
    result = collect(directory)
    with config.override(**presets.by_name[formalism], **PIN):
        reference = System(examples.basic_substrate(), BASIC_STATE).ces()
    assert float(result.sia.phi) == float(reference.sia.phi)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in result.distinctions
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in reference.distinctions
    )


def test_capped_purviews_do_not_certify_an_observed_sum(tmp_path):
    import pyphi

    directory = tmp_path / "capped"
    sub = examples.iit4_2023_fig1a_substrate()
    state = (0, 0, 0)
    scope = CESScope.up_to_order(3, max_purview_order=1)
    with config.override(**presets.iit4_2026, **PIN):
        prepare_ces(
            sub, states=state, scope=scope, directory=directory, units_per_job=1000
        )
        _run_all(directory)
        result = collect(directory)
        direct = pyphi.analyze(sub, state, scope=scope)
        full = pyphi.analyze(sub, state)
    report = scope_report(directory)
    assert result.scope == scope
    assert result.big_phi == pytest.approx(direct.big_phi)
    assert report.sum_phi_r_observed > full.ces.sum_phi_relations
    assert report.sum_phi_r_lower is None
    assert report.upper_target == "computed_distinctions"
    assert report.mechanisms_computed == 7
    assert report.resolved_distinctions == 3
    assert "Collected" in str(report)
    for fmt in ("json", "msgpack"):
        saved = pyphi.serialize.dumps(result, format=fmt)
        assert pyphi.serialize.loads(saved, format=fmt).scope == scope


def test_legacy_reports_have_unknown_bound_status(tmp_path):
    old = {
        "mechanisms_computed": 3,
        "mechanisms_admitted": 7,
        "mechanisms_possible": 7,
        "missing_groups": [],
        "sum_phi_r_lower": 0.42,
        "sum_phi_r_upper": 0.73,
        "big_phi_upper": 1.67,
        "sia_mode": "shards",
    }
    (tmp_path / "scope_report.json").write_text(json.dumps(old))
    report = scope_report(tmp_path)
    assert report.sum_phi_r_observed == old["sum_phi_r_lower"]
    assert report.sum_phi_r_lower is None
    assert report.resolved_distinctions == 3
    assert report.mechanisms_computed is None
