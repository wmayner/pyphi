"""Campaigns of functions, sweeps and structures, from the plan to the results."""

from __future__ import annotations

import math
from itertools import count
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import runner
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import substrate_filename
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.cost import mechanism_workloads
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.scope import CESScope
from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import ising
from pyphi.sweeps import SweepResult
from pyphi.sweeps import sweep
from pyphi.system import System
from test.campaign.helpers import SPLIT_SECONDS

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
    camp = Campaign.map(
        _map_worker,
        items,
        shared={"bias": 0.5, "ref_substrate": examples.basic_substrate()},
        weights=[10.0, 2.0, 1.0],
        jobs=2,
    ).write(tmp_path / "map-camp")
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


def test_weights_are_the_seconds_for_each_item():
    plan = Campaign.map(
        _identity_map, [1, 2, 3], weights=[30, 30, 60], seconds_per_job=60
    )
    assert plan.estimated_seconds == 120
    assert "about 2 minutes" in str(plan)
    assert {task.item_indices for task in plan._manifest.tasks} == {(0, 1), (2,)}


@pytest.mark.parametrize(
    "plan",
    [
        lambda **options: Campaign.map(_identity_map, [1, 2, 3], **options),
        lambda **options: Campaign.sweep(
            examples.basic_substrate(),
            states="all",
            compute=_return_scalar_phi,
            **options,
        ),
    ],
    ids=["map", "sweep"],
)
def test_the_time_of_a_function_is_unknown(tmp_path, plan):
    """It is not made up, so tasks can be limited in number but not in length."""
    planned = plan(jobs=2)
    assert planned.n_tasks == 2
    assert planned.estimated_seconds is None
    assert "unknown" in str(planned)

    camp = planned.write(tmp_path / "camp")
    camp.run(mode="sequential", progress=False)
    assert camp.status().estimated_seconds is None
    metrics = camp.metrics()
    assert metrics.cpu_s.notna().all()
    assert metrics.ratio.isna().all()
    with pytest.raises(ValueError, match="and an estimate"):
        camp.calibrate()

    with pytest.raises(ValueError, match="PyPhi can't estimate"):
        plan(seconds_per_job=60)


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


# ---- Callable compute= returning scalars & containers ----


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


# ---- Networks of 70 units, undivided searches, connected mechanisms ----


def test_large_sparse_ring_upper_bound_and_connected_workloads(tmp_path):
    ring = _ring_substrate(70, radius=1)
    scope = CESScope.up_to_order(2)

    with config.override(
        **presets.by_name["IIT_4_0_2026"], mip_search="UPPER_BOUND", **PIN
    ):
        # connected-mechanism pruning eliminates disconnected C(70, 2) pairs.
        wl = mechanism_workloads(ring, scope=scope)
        # Without self-loops, adjacent pairs have disjoint neighborhoods; only
        # 70 singletons + 70 distance-2 pairs sharing a neighbor survive = 140.
        assert len(wl) == 140

        # Campaign.ces under UPPER_BOUND for n > 64 must not crash with AssertionError
        # and must emit 1 whole-SIA task rather than divide >2^64 partitions.
        ces_plan = Campaign.ces(
            ring,
            states=(0,) * 70,
            scope=scope,
            seconds_per_job=0.44,
        )
        assert ces_plan.task_kinds().get("whole_sia") == 1
        (group,) = ces_plan._manifest.groups
        assert group.mechanisms_admitted == 70 + 70 * 69 // 2
        assert group.mechanisms_connected == 140

        # Campaign.sweep under UPPER_BOUND must estimate the time of this search.
        sweep_plan = Campaign.sweep(
            ring,
            states=[(0,) * 70],
            compute="sia",
        )
        assert sweep_plan.estimated_seconds > 0.0

    # The analysis of a ring of 10 units is one task, not hundreds of ranges.
    ring10 = _ring_substrate(10, radius=1)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        plan10 = Campaign.ces(
            ring10,
            states=(0,) * 10,
            scope=CESScope.up_to_order(1),
            seconds_per_job=0.0044,
        )
        assert plan10.task_kinds().get("whole_sia") == 1


# ---- Errors before a task's computation starts ----


def test_worker_setup_error_is_reported_as_failed_without_crashing_status(tmp_path):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        formalisms=["IIT_4_0_2026"],
    ).write(tmp_path / "broken")

    # Simulate a missing substrate transfer on an execute node.
    (camp.directory / "substrates" / substrate_filename(0)).unlink()
    rc = run_task(
        camp.directory / "tasks" / "task-0000.json.gz",
    )
    assert rc == 1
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


# ---- collect(sia=...) if the campaign's own search for φₛ is pending ----


def test_collect_with_upper_bound_sia_override_skips_pending_sia_and_withholds_bound(
    tmp_path, monkeypatch
):
    sub = examples.basic_substrate()
    state = (1, 0, 0)
    camp = Campaign.ces(
        sub, states=state, formalisms="IIT_4_0_2026", seconds_per_job=3600
    ).write(tmp_path / "camp")
    # Leave the search for φₛ pending.
    ces_ids = [r.task_id for r in camp.manifest.tasks if r.kind != "whole_sia"]
    sia_ids = [r.task_id for r in camp.manifest.tasks if r.kind == "whole_sia"]
    assert ces_ids and sia_ids
    camp.run(task_ids=ces_ids, mode="sequential", progress=False)
    assert camp.status().pending == tuple(sia_ids)

    with config.override(
        **presets.by_name["IIT_4_0_2026"], mip_search="UPPER_BOUND", **PIN
    ):
        monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
        ub_sia = System(sub, state).sia()
    assert ub_sia.mip_search == "UPPER_BOUND"

    # This works without partial=True.
    ces = camp.collect_one(sia=ub_sia)
    assert ces.sia == ub_sia
    report = camp.scope_report()
    assert report.sia_mode == "precomputed"
    # The report doesn't vouch for an analysis that the campaign didn't make.
    assert report.sum_phi_r_lower is None
    assert not report.missing_groups


# ---- Sweep full parity & CES unfiltered distinctions ----


def test_sweep_parity_scope_and_on_unreachable(tmp_path):
    sub = examples.basic_substrate()
    scope = CESScope.up_to_order(1)

    camp = Campaign.sweep(
        sub,
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        compute="all_distinctions",
        scope=scope,
    ).write(tmp_path / "sweep-dist")
    camp.run(mode="sequential", progress=False)
    got = camp.collect()
    ref = sweep(
        sub,
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        compute="all_distinctions",
        scope=scope,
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
        compute="all_distinctions",
        seconds_per_job=SPLIT_SECONDS,
    ).write(tmp_path / "ces-dist")
    assert camp.manifest.sia_mode == "none"
    assert all("sia" not in r.kind for r in camp.manifest.tasks)

    camp.run(mode="sequential", progress=False)
    res = camp.collect()
    assert isinstance(res, SweepResult)
    got = camp.collect_one()

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        ref = System(sub, state).all_distinctions(scope=scope)
    assert sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi)) for d in got
    ) == sorted(
        (d.mechanism, d.cause.purview, d.effect.purview, float(d.phi)) for d in ref
    )


def test_metrics_and_calibration(tmp_path, monkeypatch):
    plan = Campaign.ces(
        examples.basic_substrate(),
        states=(1, 0, 0),
        formalisms="IIT_4_0_2026",
        seconds_per_job=SPLIT_SECONDS,
    )
    camp = plan.write(tmp_path / "cal-camp")
    # Before execution, calibrate raises cleanly.
    with pytest.raises(ValueError, match="no completed task"):
        camp.calibrate()

    # Each task takes 0.25 seconds, of which 0.125 seconds are CPU time.
    clocks = SimpleNamespace(
        perf_counter=count(10, 0.25).__next__, process_time=count(20, 0.125).__next__
    )
    monkeypatch.setattr(runner, "time", clocks)
    camp.run(mode="sequential", progress=False)
    df = camp.metrics()
    assert len(df) == camp.n_tasks
    assert dict(df.kind.value_counts()) == plan.task_kinds()
    assert set(df.wall_s) == {0.25}
    assert set(df.cpu_s) == {0.125}
    assert list(df.estimated_s) == [t.estimated_seconds for t in camp.manifest.tasks]
    assert list(df.ratio) == [0.125 / seconds for seconds in df.estimated_s]

    cal = camp.calibrate()
    assert cal.n_tasks == camp.n_tasks
    assert cal.cpu_seconds == 0.125 * camp.n_tasks
    assert cal.estimated_seconds == pytest.approx(plan.estimated_seconds)
    assert cal.ratio == cal.cpu_seconds / cal.estimated_seconds
    assert cal.by_kind == dict(df.groupby("kind").ratio.median())
    assert "times as long as estimated" in str(cal)
    assert cal.to_pandas()["ratio"].iloc[0] == cal.ratio
