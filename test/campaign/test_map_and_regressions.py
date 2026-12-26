"""Tests for Campaign.map, sweep/CES parity, and all overhaul bug regressions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import Campaign
from pyphi.campaign import prepare_ces
from pyphi.campaign import prepare_map
from pyphi.campaign.runner import run_task
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.cost import mechanism_workloads
from pyphi.direction import Direction
from pyphi.formalism.queries import evaluate_mechanism_partition_stride
from pyphi.formalism.queries import find_mip
from pyphi.scope import CESScope
from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import ising
from pyphi.sweeps import SweepResult
from pyphi.sweeps import sweep
from pyphi.system import System

PIN = {"parallel": False, "progress_bars": False}


# ---- top-level helper callables ----


def _return_scalar_phi(system):
    return float(system.sia().phi) * 2.0


def _return_rich_payload(system):
    return {
        "phi": float(system.sia().phi),
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "tag": "ok",
        "raw": b"\x00\x01\x02",
        "arr": np.array([1.0, 2.5, 3.0]),
        "df": pd.DataFrame({"u": [0, 1], "v": [10.0, 20.0]}),
        "pair": (1, True, None),
    }


def _map_worker(item, *, bias=0.0, ref_substrate=None):
    size = ref_substrate.size if ref_substrate is not None else 0
    return {
        "x": item["x"] + bias + size,
        "sum": float(np.sum(item["vec"])),
        "bytes_len": len(item["blob"]),
        "special": item["special"],
    }


def _identity_map(item):
    return item


def _ring_substrate(n: int, radius: int = 1):
    weights = np.zeros((n, n))
    for i in range(n):
        for d in range(-radius, radius + 1):
            if d:
                weights[i, (i + d) % n] = 1.0
    return build_substrate([ising.probability] * n, weights, temperature=0.5)


# ---- Campaign.map tests ----


def test_campaign_map_rich_types_shared_and_weights(tmp_path):
    items = [
        {"x": 1, "vec": np.array([1.0, 2.0]), "blob": b"abc", "special": float("nan")},
        {"x": 2, "vec": np.array([3.0, 4.0]), "blob": b"de", "special": float("inf")},
        {"x": 3, "vec": np.array([5.0, 6.0]), "blob": b"", "special": float("-inf")},
    ]
    camp = prepare_map(
        _map_worker,
        items,
        shared={"bias": 0.5, "ref_substrate": examples.basic_substrate()},
        weights=[10.0, 2.0, 1.0],
        jobs=2,
        directory=tmp_path / "map-camp",
    )
    assert camp.kind == "map"
    assert camp.n_tasks == 2
    assert camp.n_cells == 3

    st = camp.run(mode="sequential", progress=False)
    assert st.complete is True
    results = camp.collect()
    assert isinstance(results, list)
    assert len(results) == 3
    assert results[0]["x"] == 4.5
    assert results[0]["sum"] == 3.0
    assert results[0]["bytes_len"] == 3
    assert math.isnan(results[0]["special"])
    assert results[1]["x"] == 5.5
    assert math.isinf(results[1]["special"]) and results[1]["special"] > 0
    assert math.isinf(results[2]["special"]) and results[2]["special"] < 0

    with pytest.raises(ValueError, match="exactly 1"):
        camp.collect_one()


def test_campaign_map_single_item_collect_one_and_validation(tmp_path):
    camp = Campaign.map(_identity_map, [42], request_memory="12GB").write(
        tmp_path / "one"
    )
    assert camp.manifest.request_memory == "12GB"
    camp.run(mode="sequential", progress=False)
    assert camp.collect() == [42]
    assert camp.collect_one() == 42

    with pytest.raises(ValueError, match="importable"):
        Campaign.map(lambda x: x, [1, 2])

    with pytest.raises(ValueError, match="items is empty"):
        Campaign.map(_identity_map, [])

    with pytest.raises(ValueError, match="weights has"):
        Campaign.map(_identity_map, [1, 2], weights=[1.0])

    # Unserializable item fails fast at plan time before writing anything.
    class _Unserializable:
        pass

    with pytest.raises(TypeError):
        Campaign.map(_identity_map, [_Unserializable()])


# ---- Bug 1: Callable compute= returning scalars & containers ----


def test_callable_compute_scalar_roundtrip(tmp_path):
    sub = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]

    # Scalar float output (previously crashed CellOutputSchema).
    camp = Campaign.sweep(
        sub,
        states=states,
        formalisms=["IIT_4_0_2026"],
        compute=_return_scalar_phi,
        jobs=1,
    ).write(tmp_path / "scalar")
    camp.run(mode="sequential", progress=False)
    got = camp.collect()
    ref = sweep(
        sub,
        states=states,
        formalisms=["IIT_4_0_2026"],
        compute=_return_scalar_phi,
        parallel=False,
        progress=False,
    )
    pd.testing.assert_frame_equal(got.df, ref.df)
    assert got.results == ref.results


@pytest.mark.usefixtures("parquet")
def test_callable_compute_rich_payload_roundtrip(tmp_path):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        formalisms=["IIT_4_0_2026"],
        compute=_return_rich_payload,
    ).write(tmp_path / "rich")
    camp.run(mode="sequential", progress=False)
    payload = camp.collect_one()
    assert math.isnan(payload["nan_val"])
    assert math.isinf(payload["inf_val"])
    assert payload["tag"] == "ok"
    assert payload["raw"] == b"\x00\x01\x02"
    np.testing.assert_array_equal(payload["arr"], np.array([1.0, 2.5, 3.0]))
    pd.testing.assert_frame_equal(
        payload["df"], pd.DataFrame({"u": [0, 1], "v": [10.0, 20.0]})
    )
    assert payload["pair"] == (1, True, None)


# ---- Bug 2 + P1 + P2: 70-unit UPPER_BOUND, DP SIA planning, connected workloads ----


def test_large_sparse_ring_upper_bound_and_connected_workloads(tmp_path):
    ring = _ring_substrate(70, radius=1)
    scope = CESScope.up_to_order(2)

    with config.override(
        **presets.by_name["IIT_4_0_2026"], mip_search="UPPER_BOUND", **PIN
    ):
        # P2: connected-mechanism pruning eliminates disconnected C(70, 2) pairs.
        wl = mechanism_workloads(ring, scope=scope)
        # Without self-loops, adjacent pairs have disjoint neighborhoods; only
        # 70 singletons + 70 distance-2 pairs sharing a neighbor survive = 140.
        assert len(wl) == 140

        # Bug 2: Campaign.ces under UPPER_BOUND for n > 64 must not crash with AssertionError
        # and must emit 1 whole-SIA task rather than striding over >2^64 partitions.
        ces_plan = Campaign.ces(
            ring,
            states=(0,) * 70,
            scope=scope,
            units_per_job=10_000.0,
        )
        assert ces_plan._sia_mode == "whole"
        assert ces_plan.task_kinds().get("whole_sia") == 1
        assert ces_plan.task_kinds().get("sia_stride", 0) == 0
        assert ces_plan._groups[0].mechanisms_admitted == 70 + 70 * 69 // 2
        assert ces_plan._groups[0].mechanisms_connected == 140

        # Bug 2: Campaign.sweep under UPPER_BOUND must assign positive solver-aware weight.
        sweep_plan = Campaign.sweep(
            ring,
            states=[(0,) * 70],
            compute="sia",
        )
        assert sweep_plan.total_units > 0.0

    # P1: 10-unit DP-eligible ring emits 1 whole SIA task, not hundreds of strides.
    ring10 = _ring_substrate(10, radius=1)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        dp_plan = Campaign.ces(
            ring10,
            states=(0,) * 10,
            scope=CESScope.up_to_order(1),
            units_per_job=100.0,
        )
        assert dp_plan._sia_mode == "whole"
        assert dp_plan.task_kinds().get("whole_sia") == 1


# ---- Bug 3: bottleneck_first actually prunes evaluations & stays bit-identical ----


def test_bottleneck_first_reduces_evaluations_and_matches_sequential():
    from pyphi.campaign.shards import bottleneck_order
    from pyphi.campaign.shards import enumerate_partition_stride
    from pyphi.formalism.iit4 import mechanism_state_pins

    # Sparse 4-unit chain: (0, 3) -> (1, 2) has zero-cut partitions far into
    # canonical enumeration order, so bottleneck_first finds φ = 0 immediately.
    cm = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    weights = cm.astype(float)
    sub = build_substrate([ising.probability] * 4, weights, temperature=0.5)
    state = (0, 0, 0, 0)

    with config.override(
        **presets.by_name["IIT_4_0_2026"],
        parallel=False,
        progress_bars=False,
        shortcircuit_sia=True,
    ):
        system = System(sub, state)
        mechanism, purview, direction = (0, 3), (1, 2), Direction.EFFECT
        full = find_mip(system, direction, mechanism, purview)
        parts, indices = enumerate_partition_stride(
            mechanism, purview, system.unit_labels, 0, 1
        )
        ord_parts, ord_indices = bottleneck_order(parts, indices, system.cm, direction)
        assert ord_indices != indices
        pins = list(mechanism_state_pins(system, direction, mechanism, purview))

        # Count evaluations for canonical vs bottleneck_first on the first pin.
        pin = pins[0]
        ria_plain, _eval_plain, cands_plain = evaluate_mechanism_partition_stride(
            system, direction, mechanism, purview, parts, indices, state=pin
        )
        ria_bn, _eval_bn, cands_bn = evaluate_mechanism_partition_stride(
            system, direction, mechanism, purview, ord_parts, ord_indices, state=pin
        )

        # Bottleneck-first prunes partitions with global index > stop_bound.
        assert len(cands_bn) < len(parts)
        assert len(cands_bn) <= len(cands_plain)
        assert float(ria_bn.phi) == float(ria_plain.phi) == float(full.phi)
        assert ria_bn.partition == ria_plain.partition
        assert [t.partition for t in ria_bn.partition_ties] == [
            t.partition for t in ria_plain.partition_ties
        ]


# ---- Bug 4: Worker pre-execution setup error (task_digest=None) ----


def test_worker_setup_error_is_reported_as_failed_without_crashing_status(tmp_path):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        formalisms=["IIT_4_0_2026"],
    ).write(tmp_path / "broken")

    # Simulate a missing substrate transfer on an execute node.
    (camp.directory / "substrates" / "substrate-0.msgpack.gz").unlink()
    rc = run_task(
        camp.directory / "tasks" / "task-0000.json.gz",
        substrates_dir=camp.directory / "substrates",
        outputs_dir=camp.directory / "outputs",
    )
    assert rc == 1
    out = serialize.load(camp.directory / "outputs" / "task-0000.json.gz")
    assert out.metrics["task_digest"] is None

    # status() and sync() must NOT crash; they must classify task 0 as failed.
    st = camp.status()
    assert st.failed == (0,)
    assert st.done == ()
    assert st.pending == ()
    assert camp.sync().failed == (0,)

    errs = camp.errors()
    assert len(errs) == 1
    assert errs[0].task_id == 0
    assert "FileNotFoundError" in errs[0].summary_line
    assert "FileNotFoundError" in errs[0]._describe(0).compact
    assert "TaskError" in str(errs[0])
    assert errs[0].to_pandas()["task_id"].iloc[0] == 0


# ---- Bug 5: collect(dir, sia=ub_sia) certification & superseded sia_shard skipping ----


def test_collect_with_upper_bound_sia_override_skips_pending_sia_and_withholds_bound(
    tmp_path,
):
    sub = examples.basic_substrate()
    state = (1, 0, 0)
    camp = prepare_ces(
        sub,
        states=state,
        formalisms="IIT_4_0_2026",
        directory=tmp_path / "camp",
        units_per_job=1e9,
    )
    # Run ONLY the CES shards, leaving SIA shard(s) pending!
    ces_ids = [r.task_id for r in camp.manifest.tasks if r.kind == "ces_shard"]
    sia_ids = [r.task_id for r in camp.manifest.tasks if r.kind == "sia_shard"]
    assert ces_ids and sia_ids
    camp.run(task_ids=ces_ids, mode="sequential", progress=False)
    assert camp.status().pending == tuple(sia_ids)

    with config.override(
        **presets.by_name["IIT_4_0_2026"], mip_search="UPPER_BOUND", **PIN
    ):
        ub_sia = System(sub, state).sia()
    assert ub_sia.config.formalism.iit.mip_search == "UPPER_BOUND"

    # collect_one(sia=ub_sia) succeeds WITHOUT partial=True even though sia_shard is pending!
    ces = camp.collect_one(sia=ub_sia)
    assert ces.sia == ub_sia
    report = camp.scope_report()
    assert report.sia_mode == "precomputed"
    # Must NOT certify sum_phi_r_lower when SIA came from UPPER_BOUND search!
    assert report.sum_phi_r_lower is None
    assert not report.missing_groups


# ---- Bug 6: validate_phi_bounds in shard merges + distributed provenance.wall_time ----


def test_shard_merges_invoke_phi_bounds_validation(monkeypatch):
    from pyphi.campaign.merge import merge_purview_rias
    from pyphi.formalism import iit4
    from pyphi.formalism.iit4 import bounds

    called_mech = []
    orig_check = bounds.check_phi_bound

    def spy_mech(value, *args, **kwargs):
        called_mech.append(value)
        return orig_check(value, *args, **kwargs)

    monkeypatch.setattr(bounds, "check_phi_bound", spy_mech)

    with config.override(
        **presets.by_name["IIT_4_0_2026"], validate_phi_bounds=True, **PIN
    ):
        system = System(examples.basic_substrate(), (1, 0, 0))
        purviews = list(system.potential_purviews(Direction.EFFECT, (0, 1)))
        rias = [find_mip(system, Direction.EFFECT, (0, 1), p) for p in purviews]
        called_mech.clear()
        merge_purview_rias(
            Direction.EFFECT, rias, purviews, system=system, mechanism=(0, 1)
        )
    assert called_mech

    called_sys = []
    orig_sys = iit4._check_system_phi_bounds

    def spy_sys(value, *args, **kwargs):
        called_sys.append(value)
        return orig_sys(value, *args, **kwargs)

    monkeypatch.setattr(iit4, "_check_system_phi_bounds", spy_sys)
    with config.override(
        **presets.by_name["IIT_4_0_2026"], validate_phi_bounds=True, **PIN
    ):
        system = System(examples.basic_substrate(), (1, 0, 0))
        sia = system.sia()
        called_sys.clear()
        iit4.merge_pair_minima(system, {(None, None): sia})
    assert called_sys


# ---- Sweep full parity & CES unfiltered distinctions ----


def test_sweep_parity_scope_congruent_and_on_unreachable(tmp_path):
    sub = examples.basic_substrate()
    scope = CESScope.up_to_order(1)

    # compute="distinctions", congruent=False, scope=scope
    camp = Campaign.sweep(
        sub,
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        compute="distinctions",
        scope=scope,
        congruent=False,
    ).write(tmp_path / "sweep-dist")
    camp.run(mode="sequential", progress=False)
    got = camp.collect()
    ref = sweep(
        sub,
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        compute="distinctions",
        scope=scope,
        congruent=False,
        parallel=False,
        progress=False,
    )
    pd.testing.assert_frame_equal(got.df, ref.df)

    # on_unreachable="skip" on explicit unreachable state (0, 1, 0).
    camp_skip = Campaign.sweep(
        sub,
        states=[(1, 0, 0), (0, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        on_unreachable="skip",
    ).write(tmp_path / "sweep-skip")
    camp_skip.run(mode="sequential", progress=False)
    res_skip = camp_skip.collect()
    assert len(res_skip.df) == 1
    assert len(res_skip.skipped) == 1


def test_ces_campaign_unfiltered_distinctions_skips_sia(tmp_path):
    sub = examples.basic_substrate()
    state = (1, 0, 0)
    scope = CESScope.up_to_order(2)

    camp = Campaign.ces(
        sub,
        states=state,
        formalisms="IIT_4_0_2026",
        scope=scope,
        compute="distinctions",
        congruent=False,
        units_per_job=110.0,
    ).write(tmp_path / "ces-dist")
    assert camp.manifest.sia_mode == "none"
    assert all(r.kind == "ces_shard" for r in camp.manifest.tasks)

    camp.run(mode="sequential", progress=False)
    res = camp.collect()
    assert isinstance(res, SweepResult)
    got = camp.collect_one()

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        ref = System(sub, state).distinctions(scope=scope, congruent=False)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi)) for d in got
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi)) for d in ref
    )


def test_metrics_and_calibration(tmp_path):
    camp = Campaign.ces(
        examples.basic_substrate(),
        states=(1, 0, 0),
        formalisms="IIT_4_0_2026",
        units_per_job=110.0,
    ).write(tmp_path / "cal-camp")
    # Before execution, calibrate raises cleanly.
    with pytest.raises(ValueError, match="no completed tasks"):
        camp.calibrate()

    camp.run(mode="sequential", progress=False)
    df = camp.metrics()
    assert len(df) == camp.n_tasks
    assert {"task_id", "kind", "payload_kind", "units", "wall_s", "cpu_s"} <= set(
        df.columns
    )
    cal = camp.calibrate()
    assert cal.n_tasks == camp.n_tasks
    assert cal.seconds_per_unit >= 0.0
    assert cal.total_units > 0.0
    assert "CalibrationResult" in str(cal)
    assert cal.to_pandas()["n_tasks"].iloc[0] == camp.n_tasks
    if cal.seconds_per_unit > 0:
        assert cal.units_for_runtime(3600) == pytest.approx(3600 / cal.seconds_per_unit)
