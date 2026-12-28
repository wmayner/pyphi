import json
import math

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import CESGroupRecord
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import substrate_filename
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.formalism import _queries
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.models.explanation import NullResultReason
from pyphi.relabel import relabel_sia
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.serialize import load
from pyphi.serialize import save
from pyphi.sweeps import SweepResult
from pyphi.system import System
from pyphi.warnings import PyPhiWarning
from test.campaign.helpers import BASIC_STATE
from test.campaign.helpers import SPLIT_SECONDS
from test.campaign.helpers import _run_all
from test.campaign.helpers import output_path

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


def _campaign(tmp_path, formalism, *, seconds_per_job=SPLIT_SECONDS, **kwargs):
    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms=formalism,
        seconds_per_job=seconds_per_job,
        **kwargs,
    ).write(directory)
    _run_all(directory)
    return directory


@pytest.mark.parametrize(
    "formalism, seconds",
    [
        ("IIT_4_0_2026", 0.0002),
        ("IIT_4_0_2026", SPLIT_SECONDS),
        ("IIT_4_0_2023", SPLIT_SECONDS),
    ],
)
def test_sharded_equals_unsharded(tmp_path, formalism, seconds):
    directory = _campaign(tmp_path, formalism, seconds_per_job=seconds)
    sweep_res = Campaign.open(directory).collect()
    assert isinstance(sweep_res, SweepResult)
    result = Campaign.open(directory).collect_one()
    assert result == sweep_res.results[0]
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
    assert result.provenance.wall_time is not None
    assert result.provenance.wall_time >= 0.0


def test_divided_system_search_equals_undivided(tmp_path, monkeypatch):
    """The search for φₛ is divided if it evaluates the partitions one by one."""
    directory = tmp_path / "enum-camp"
    with config.override(
        **presets.by_name["IIT_4_0_2026"],
        **PIN,
        system_partition_scheme="EDGE_CUT_ALL",
    ):
        Campaign.ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms=None,
            seconds_per_job=0.0002,
        ).write(directory)
        reference = System(examples.basic_substrate(), BASIC_STATE).ces()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["sia_mode"] == "shards"
    assert sum(1 for t in manifest["tasks"] if t["kind"] == "sia_range") > 1

    # ``System.sia`` can save its result in the disk cache, which must not have one
    # for a part of the partitions.
    def unexpected_full_search(*_args, **_kwargs):
        pytest.fail("a task for some of the partitions called System.sia")

    monkeypatch.setattr(System, "sia", unexpected_full_search)
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
    assert float(result.sia.phi) == float(reference.sia.phi)
    assert result.sia.partition == reference.sia.partition
    assert result.sia.runner_up == reference.sia.runner_up


def test_search_over_one_system_partition_is_not_divided(tmp_path):
    """One unit has a single partition, however short the tasks should be."""
    directory = tmp_path / "camp"
    substrate = Substrate(np.array([[0.2], [0.9]]))
    with config.override(
        **presets.by_name["IIT_4_0_2026"], **PIN, system_partition_scheme="EDGE_CUT_ALL"
    ):
        Campaign.ces(
            substrate, states=(0,), formalisms=None, seconds_per_job=1e-8
        ).write(directory)
        reference = System(substrate, (0,)).ces()
    _run_all(directory)
    assert Campaign.open(directory).collect_one() == reference


def test_iit3_campaign_completes_and_equals_unsharded(tmp_path):
    directory = _campaign(tmp_path, "IIT_3_0")
    result = Campaign.open(directory).collect_one()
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


@pytest.mark.parametrize("formalism", ["IIT_3_0", "IIT_4_0_2026"])
def test_partial_collect_before_the_sia_finishes(tmp_path, formalism):
    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms=formalism,
        seconds_per_job=SPLIT_SECONDS,
    ).write(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    sia_tasks = {
        row["task_id"] for row in manifest["tasks"] if row["kind"] == "whole_sia"
    }
    assert sia_tasks
    for row in manifest["tasks"]:
        if row["task_id"] not in sia_tasks:
            run_task(
                directory / "tasks" / f"task-{row['task_id']:04d}.json.gz",
            )
    with pytest.warns(PyPhiWarning, match="incomplete"):
        table = Campaign.open(directory).collect(partial=True).df
        partial = Campaign.open(directory).collect_one(partial=True)
    assert Campaign.open(directory).scope_report().missing_groups == ("sia",)
    _assert_phi_unknown(partial, table, tmp_path)
    _run_all(directory)
    complete = Campaign.open(directory).collect_one()
    assert not math.isnan(complete.sia.phi)
    assert type(partial.relations) is type(complete.relations)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in partial.distinctions
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi))
        for d in complete.distinctions
    )


def test_resolution_state_is_rejected_under_iit3(tmp_path):
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        state = _resolution_state(System(examples.basic_substrate(), BASIC_STATE))
    with pytest.raises(ValueError, match=r"IIT 3\.0"):
        Campaign.ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_3_0",
            seconds_per_job=SPLIT_SECONDS,
            resolution_state=state,
        ).write(tmp_path / "camp")
    assert not (tmp_path / "camp").exists()
    directory = _campaign(tmp_path, "IIT_3_0")
    with pytest.raises(ValueError, match=r"IIT 3\.0"):
        Campaign.open(directory).collect(resolution_state=state)


def test_scope_report_includes_the_rounded_self_relation():
    from types import SimpleNamespace

    from pyphi.campaign.collector import _build_scope_report
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import AnalyticalRelations
    from test.conftest import IIT_4_CONFIG
    from test.relations.oracle import make_distinctions

    group = CESGroupRecord(
        label=0,
        formalism="IIT_4_0_2026",
        subset=tuple(range(11)),
        mechanisms_admitted=1,
        mechanisms_connected=1,
    )
    with IIT_4_CONFIG:
        atoms = dict.fromkeys(range(11), 1)
        ds = make_distinctions([((0,), 0.1, atoms, atoms)], n_units=11)
        ces = CauseEffectStructure(None, ds, AnalyticalRelations(ds))
        assert ces.sum_phi_relations == (0.1 / 11) * 11 > 0.1
        report = _build_scope_report(
            group,
            SimpleNamespace(unit_indices=tuple(atoms)),
            ces,
            set(),
            "shards",
            1,
        )
    assert report.sum_phi_r_upper >= report.sum_phi_r_observed
    assert report.big_phi_upper >= ces.big_phi


@pytest.mark.parametrize("mip_search", ["EXACT", "UPPER_BOUND"])
def test_scope_report_written_and_certified(tmp_path, mip_search, monkeypatch):
    # By default, systems this small are always searched exactly.
    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
    directory = tmp_path / "camp"
    scope = CESScope(mechanisms=AxisScope(containing=(0,)))
    substrate, state = examples.grid3_substrate(), (0, 0, 0)
    with config.override(
        **presets.by_name["IIT_4_0_2026"], **PIN, mip_search=mip_search
    ):
        Campaign.ces(
            substrate,
            states=state,
            formalisms=None,
            seconds_per_job=SPLIT_SECONDS,
            scope=scope,
        ).write(directory)
        full = System(substrate, state).ces()
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
    report = Campaign.open(directory).scope_report()
    assert report.mechanisms_possible == 7
    assert report.mechanisms_admitted == 4
    assert report.mechanisms_connected == 4
    assert not report.missing_groups
    assert report.mechanisms_computed == 4
    assert result.scope == result.distinctions.scope == scope
    assert report.resolved_distinctions == len(result.distinctions)
    assert report.sum_phi_r_observed == float(result.relations.sum_phi())
    assert report.sum_phi_r_lower == float(result.relations.sum_phi())
    # The bound doesn't depend on how the partition of the system was found.
    assert result.sia.mip_search == mip_search
    assert result.sia.system_state == full.sia.system_state
    assert 0 < report.sum_phi_r_lower < float(full.relations.sum_phi())
    assert report.sum_phi_r_upper is None or (
        report.sum_phi_r_upper >= report.sum_phi_r_lower
    )
    assert (directory / "scope_report.json").exists()

    # Delete one real output and ensure collection narrows the saved scope.
    manifest = json.loads((directory / "manifest.json").read_text())
    victim = next(
        row["task_id"] for row in manifest["tasks"] if row["kind"] != "whole_sia"
    )
    output_path(directory, victim).unlink()
    with pytest.warns(PyPhiWarning):
        partial = Campaign.open(directory).collect_one(partial=True)
    report = Campaign.open(directory).scope_report()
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
    result = Campaign.open(directory).collect_one()
    assert float(result.sia.phi) == float(sia.phi)


def _assert_phi_unknown(structure, table, directory):
    """φₛ is NaN with a reason, everywhere that a user could read it as 0."""
    sia = structure.sia
    assert math.isnan(sia.phi)
    assert not sia
    assert list(sia.reasons) == [NullResultReason.NOT_COMPUTED]
    (row,) = table.to_dict("records")
    assert math.isnan(row["phi"])
    assert row["null_reason"] == "NOT_COMPUTED"
    assert "not computed" in str(structure)
    for text in (str(sia), str(sia.explain())):
        assert "not computed" in text
        assert NullResultReason.NOT_COMPUTED.description in text
    # Unlike NaN itself, a structure with an unknown φₛ equals its saved copy.
    save(structure, directory / "structure.json.gz")
    assert load(directory / "structure.json.gz") == structure


def test_no_sia_mode_carries_no_phi_s(tmp_path):
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

    directory = tmp_path / "camp"
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = System(examples.basic_substrate(), BASIC_STATE)
        state = _resolution_state(system)
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        seconds_per_job=SPLIT_SECONDS,
        resolution_state=state,
    ).write(directory)
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
    assert isinstance(result.sia, NullSystemIrreducibilityAnalysis)
    assert len(result.distinctions) >= 1
    _assert_phi_unknown(result, Campaign.open(directory).collect().df, tmp_path)
    assert math.isnan(relabel_sia(result.sia, (2, 0, 1)).phi)


def test_partial_collect_reports_missing_groups(tmp_path):
    directory = _campaign(tmp_path, "IIT_4_0_2026")
    assert {
        d.mechanism for d in Campaign.open(directory).collect_one().distinctions
    } == {(1,), (2,)}
    (victim,) = (
        task.task_id
        for path in (directory / "tasks").glob("task-*.json.gz")
        if getattr((task := load(path)).spec, "mechanism", None) == (1,)
        and task.spec.direction == "CAUSE"
    )
    output_path(directory, victim).unlink()
    with pytest.raises(RuntimeError, match="incomplete"):
        Campaign.open(directory).collect()
    with pytest.warns(PyPhiWarning):
        partial = Campaign.open(directory).collect_one(partial=True)
    report = Campaign.open(directory).scope_report()
    assert report.missing_groups == ("mechanism:(1,)",)
    assert {d.mechanism for d in partial.distinctions} == {(2,)}


def test_partial_collect_needs_every_range_of_partitions(tmp_path):
    directory = _campaign(tmp_path, "IIT_3_0")
    task = next(
        task
        for path in sorted((directory / "tasks").glob("task-*.json.gz"))
        if (task := load(path)).spec.kind == "partition_range"
    )
    output_path(directory, task.task_id).unlink()
    with pytest.warns(PyPhiWarning, match="incomplete"):
        partial = Campaign.open(directory).collect_one(partial=True)
    assert Campaign.open(directory).scope_report().missing_groups == (
        f"mechanism:{task.spec.mechanism}",
    )
    assert task.spec.mechanism not in partial.scope.mechanisms.explicit


def test_partial_structure_has_the_distinctions_of_failed_tasks(tmp_path, monkeypatch):
    """One mechanism that fails doesn't stop the others of its task."""
    distinction = _queries.distinction

    def fail_for_one(system, mechanism, **kwargs):
        if mechanism == (1,):
            raise MemoryError("the repertoire is too large")
        return distinction(system, mechanism, **kwargs)

    plan = Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    )
    camp = plan.write(tmp_path / "camp")
    with monkeypatch.context() as patch:
        patch.setattr(_queries, "distinction", fail_for_one)
        (failed,) = camp.run(mode="sequential", progress=False).failed
    (error,) = camp.errors()
    assert error.task_id == failed
    assert "too large" in error.traceback
    with pytest.warns(PyPhiWarning, match="incomplete"):
        partial = camp.collect_one(partial=True)
    report = camp.scope_report()
    assert report.missing_groups == ("mechanism:(1,)",)
    assert report.mechanisms_computed == report.mechanisms_admitted - 1
    assert {d.mechanism for d in partial.distinctions} == {(2,)}
    assert (1,) not in partial.scope.mechanisms.explicit

    assert camp.run(mode="sequential", progress=False).complete
    complete = camp.collect_one()
    assert {d.mechanism for d in complete.distinctions} == {(1,), (2,)}
    assert not camp.scope_report().missing_groups


def test_multi_state_collect_returns_sweep_result(tmp_path):
    import pyphi

    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    directory = tmp_path / "camp"
    Campaign.ces(
        substrate, states=states, formalisms="IIT_4_0_2026", seconds_per_job=3600
    ).write(directory)
    _run_all(directory)
    result = Campaign.open(directory).collect()
    assert isinstance(result, SweepResult)
    assert len(result.results) == 2
    with pytest.raises(ValueError, match="exactly 1"):
        Campaign.open(directory).collect_one()
    with pytest.raises(ValueError, match="single-cell"):
        Campaign.open(directory).scope_report()
    for state, structure in zip(states, result.results, strict=True):
        with pyphi.config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
            local = pyphi.System(substrate, state).ces()
        assert sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in structure.distinctions
        ) == sorted(
            (tuple(d.mechanism), round(float(d.phi), 10)) for d in local.distinctions
        )
    reports = Campaign.open(directory).scope_reports()
    assert set(reports) == {
        (0, "IIT_4_0_2026", (0, 1, 2), tuple(state)) for state in states
    }


def test_weakly_connected_subset_collects(tmp_path):
    import pyphi

    substrate = examples.basic_substrate()
    directory = tmp_path / "camp"
    Campaign.ces(
        substrate,
        states=BASIC_STATE,
        subsets=[(0, 1)],
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    ).write(directory)
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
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

    substrate = examples.basic_substrate()
    subsets = [(0, 1, 2), (0, 1)]
    directory = tmp_path / "camp"
    Campaign.ces(
        substrate,
        states=BASIC_STATE,
        subsets=subsets,
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    ).write(directory)
    _run_all(directory)
    result = Campaign.open(directory).collect()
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

    first = examples.iit4_2023_fig1a_substrate()
    second = Substrate(first.tpm, cm=first.cm, unit_labels=("C", "B", "A"))
    state = (0, 1, 1)
    scope = None
    if labeled_scope:
        scope = CESScope(
            mechanisms=AxisScope(explicit=(("C",), ("A", "B"))),
            cause_purviews=AxisScope(within=("A", "B", "C")),
            effect_purviews=AxisScope(containing=("C",)),
        )
    directory = tmp_path / "camp"
    Campaign.ces(
        {"a": first, "b": second},
        states=state,
        scope=scope,
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    ).write(directory)
    assert (directory / "substrates" / substrate_filename("a")).exists()
    assert (directory / "substrates" / substrate_filename("b")).exists()
    _run_all(directory)
    result = Campaign.open(directory).collect()
    assert isinstance(result, SweepResult)
    assert len(result.results) == 2
    with config.override(**presets.iit4_2026, **PIN):
        for substrate, ces in zip((first, second), result.results, strict=True):
            direct = System(substrate, state).ces(scope=scope)
            assert ces == direct
            assert ces.scope == direct.scope
            assert ces.big_phi > 0


def test_assemble_without_sia_warns_when_resolution_state_missing(monkeypatch):
    import pyphi.campaign.collector as collect_mod

    monkeypatch.setattr(collect_mod, "_RESOLUTION_STATE_WARN_UNITS", 2)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        system = System(examples.basic_substrate(), (1, 0, 0))
        distinctions = system.all_distinctions()
        with pytest.warns(PyPhiWarning, match="resolution_state"):
            collect_mod._assemble_without_sia(system, distinctions, None)


def test_multi_state_per_cell_resolution_matches_single_cell_campaigns(tmp_path):
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        resolution = {tuple(s): _resolution_state(System(substrate, s)) for s in states}

    multi_dir = tmp_path / "multi"
    Campaign.ces(
        substrate,
        states=states,
        formalisms="IIT_4_0_2026",
        seconds_per_job=SPLIT_SECONDS,
        resolution_state=resolution,
    ).write(multi_dir)
    _run_all(multi_dir)
    result = Campaign.open(multi_dir).collect()
    assert isinstance(result, SweepResult)

    multi_manifest = json.loads((multi_dir / "manifest.json").read_text())
    per_cell: dict = {}
    for row in multi_manifest["tasks"]:
        for cell_idx in row["cell_indices"]:
            times = per_cell.setdefault(cell_idx, [])
            times.append((row["kind"], row["estimated_seconds"]))

    for i, s in enumerate(states):
        single_dir = tmp_path / f"single{i}"
        Campaign.ces(
            substrate,
            states=s,
            formalisms="IIT_4_0_2026",
            seconds_per_job=SPLIT_SECONDS,
            resolution_state=resolution[tuple(s)],
        ).write(single_dir)
        _run_all(single_dir)
        single = Campaign.open(single_dir).collect_one()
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
        single_manifest = json.loads((single_dir / "manifest.json").read_text())
        assert per_cell[i] == [
            (row["kind"], row["estimated_seconds"]) for row in single_manifest["tasks"]
        ]

    again = Campaign.open(multi_dir).collect(resolution_state=resolution)
    assert isinstance(again, SweepResult)
    assert len(again.results) == 2


@pytest.mark.parametrize("formalism", ["IIT_4_0_2026", "IIT_3_0"])
def test_unsharded_by_default(tmp_path, formalism):
    """Without seconds_per_job each cell's structure is one task."""
    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(), states=BASIC_STATE, formalisms=formalism
    ).write(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["seconds_per_job"] is None
    tasks = sorted((directory / "tasks").glob("task-*.json.gz"))
    assert 1 <= len(tasks) <= 2
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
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
        Campaign.ces(sub, states=state, scope=scope, seconds_per_job=0.044).write(
            directory
        )
        _run_all(directory)
        result = Campaign.open(directory).collect_one()
        direct = pyphi.analyze(sub, state, scope=scope)
        full = pyphi.analyze(sub, state)
    report = Campaign.open(directory).scope_report()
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


def test_collecting_with_another_version_gives_a_warning(tmp_path, monkeypatch):
    """This version then computes the relations, but not the distinctions."""
    camp = Campaign.open(_campaign(tmp_path, "IIT_4_0_2026"))
    prepared = camp.manifest.pyphi_version
    monkeypatch.setattr("pyphi.campaign.collector._pyphi_version", lambda: "99.0")
    with pytest.warns(PyPhiWarning, match="99.0") as caught:
        structure = camp.collect_one()
    (warning,) = caught
    assert prepared in str(warning.message)
    assert json.loads(structure.provenance.note)["pyphi_version"] == prepared
