import json
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import pytest

from pyphi import examples
from pyphi.campaign import collect_one
from pyphi.campaign import prepare_ces
from pyphi.campaign import runner
from pyphi.campaign import shards
from pyphi.campaign.runner import _shard_config
from pyphi.serialize import load
from test.campaign.helpers import BASIC_STATE
from test.campaign.helpers import SPLIT_BUDGET
from test.campaign.helpers import _run_all
from test.campaign.helpers import load_output


@pytest.mark.parametrize(
    "budget, expected",
    [
        (SPLIT_BUDGET, {"purview_range", "partition_stride"}),
        (500.0, {"mechanisms", "purview_range"}),
    ],
    ids=["split", "packed"],
)
def test_shard_outputs_align_with_items(tmp_path, budget, expected):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=budget,
    )
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    seen = set()
    for row in manifest["tasks"]:
        task = load(directory / "tasks" / f"task-{row['task_id']:04d}.json.gz")
        out = load_output(directory, row["task_id"])
        seen.add("sia" if row["kind"] == "sia_shard" else task.spec.payload_kind)
        if row["kind"] == "sia_shard":
            assert len(out.entries) >= 1
            for entry in out.entries:
                assert entry.summary is not None
                assert (
                    entry.summary.tie_indices
                    or entry.summary.short_circuit
                    or entry.summary.whole_sia
                )
            if len(out.entries) > 1:
                assert all(entry.summary.pair_key is not None for entry in out.entries)
        elif task.spec.payload_kind == "mechanisms":
            assert len(out.entries) == len(task.spec.mechanisms)
        elif task.spec.payload_kind == "purview_range":
            assert len(out.entries) == len(task.spec.purviews)
        elif task.spec.payload_kind == "partition_stride":
            # One entry per specified-state pin.
            assert len(out.entries) >= 1
            for entry in out.entries:
                summary = entry.summary
                assert summary is not None
                assert summary.pin_key is not None
                assert len(summary.min_scores) <= 2
    assert seen == expected | {"sia"}


def test_shard_execution_bounds_caches_by_its_memory_request(tmp_path):
    """Every CES shard runs with a cache ceiling inside its own request."""
    from pyphi.cost import shard_cache_budget_bytes

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=SPLIT_BUDGET,
    )
    seen = 0
    for task_file in sorted((directory / "tasks").glob("task-*.json.gz")):
        task = load(task_file)
        if task.kind != "ces_shard":
            continue
        budget = _shard_config(task)["memory_ceiling_bytes"]
        assert budget == shard_cache_budget_bytes(task.spec.memory_bytes)
        assert 0 < budget < task.spec.memory_bytes
        # A ceiling configured at preparation time wins over the derived one.
        pinned = replace(
            task,
            config_overrides={
                **task.config_overrides,
                "memory_ceiling_bytes": 7,
            },
        )
        assert _shard_config(pinned)["memory_ceiling_bytes"] == 7
        seen += 1
    assert seen


def test_granted_memory_sets_the_cache_ceiling(tmp_path, monkeypatch):
    """The request the scheduler was asked for beats the planned one."""
    from pyphi.cache import cache_utils
    from pyphi.cost import shard_cache_budget_bytes

    monkeypatch.setattr(cache_utils, "_cgroup_memory_limit", lambda: None)

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=SPLIT_BUDGET,
        request_memory="1GB",
    )
    task = next(
        t
        for t in map(load, sorted((directory / "tasks").glob("task-*.json.gz")))
        if t.kind == "ces_shard"
    )
    monkeypatch.setenv("PYPHI_SHARD_MEMORY", "8GB")
    assert _shard_config(task)["memory_ceiling_bytes"] == shard_cache_budget_bytes(
        8 * 1024**3
    )
    # Anything unparseable falls back to the planned request rather than
    # leaving the caches unbounded.
    monkeypatch.setenv("PYPHI_SHARD_MEMORY", "lots")
    assert _shard_config(task)["memory_ceiling_bytes"] == shard_cache_budget_bytes(
        task.spec.memory_bytes
    )


def test_shard_results_are_unchanged_by_a_binding_cache_ceiling(tmp_path):
    """A ceiling that evicts throughout a shard's run does not alter results."""
    from pyphi.cache import cache_utils
    from pyphi.core import repertoire_algebra

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=SPLIT_BUDGET,
    )
    _run_all(directory)
    n_tasks = len(list((directory / "tasks").glob("task-*.json.gz")))
    unbounded = {task_id: load_output(directory, task_id) for task_id in range(n_tasks)}

    bounded_dir = tmp_path / "camp_bounded"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=bounded_dir,
        units_per_job=SPLIT_BUDGET,
    )
    repertoire_algebra.clear_caches()
    real_memory_full = cache_utils.memory_full
    cache_utils.memory_full = lambda: True
    try:
        _run_all(bounded_dir)
    finally:
        cache_utils.memory_full = real_memory_full
        repertoire_algebra.clear_caches()

    for task_id, expected in unbounded.items():
        got = load_output(bounded_dir, task_id)
        assert [e.status for e in got.entries] == [e.status for e in expected.entries]
        assert [str(e.result) for e in got.entries] == [
            str(e.result) for e in expected.entries
        ]


def test_a_shard_allowed_too_little_memory_to_cache_still_runs(tmp_path, monkeypatch):
    """An allowance below the reserve leaves a cache ceiling of 0, which keeps
    the caches empty; every task must still run and give the same results."""
    from pyphi.cache import cache_utils
    from pyphi.cost import shard_cache_budget_bytes

    directories = {}
    for name, granted in (("unbounded", None), ("small", "128MB")):
        directory = tmp_path / name
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=directory,
            units_per_job=SPLIT_BUDGET,
        )
        if granted is not None:
            monkeypatch.setattr(cache_utils, "_cgroup_memory_limit", lambda: None)
            monkeypatch.setenv("PYPHI_SHARD_MEMORY", granted)
            assert shard_cache_budget_bytes(128 * 1024**2) == 0
        _run_all(directory)
        directories[name] = directory
    n_tasks = len(list((directories["unbounded"] / "tasks").glob("task-*.json.gz")))
    for task_id in range(n_tasks):
        expected = load_output(directories["unbounded"], task_id)
        got = load_output(directories["small"], task_id)
        assert [str(e.result) for e in got.entries] == [
            str(e.result) for e in expected.entries
        ]


def test_bottleneck_ordering_gives_same_results(tmp_path, monkeypatch):
    original = shards.bottleneck_order
    changed = False

    def track_order(parts, indices, cm, direction):
        nonlocal changed
        result = original(parts, indices, cm, direction)
        changed |= result[1] != indices
        return result

    monkeypatch.setattr(shards, "bottleneck_order", track_order)
    a = tmp_path / "plain"
    b = tmp_path / "ordered"
    for directory, ordering in ((a, None), (b, "bottleneck_first")):
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=directory,
            units_per_job=SPLIT_BUDGET,
            ordering=ordering,
        )
        _run_all(directory)
        assert changed is (ordering is not None)
    assert collect_one(a) == collect_one(b)
    manifest = json.loads((a / "manifest.json").read_text())
    for row in manifest["tasks"]:
        oa = load_output(a, row["task_id"])
        ob = load_output(b, row["task_id"])
        for ea, eb in zip(oa.entries, ob.entries, strict=True):
            assert ea.status == eb.status == "ok"
            assert float(ea.result.phi) == float(eb.result.phi)


def test_order_cap_agrees_between_planning_and_execution(tmp_path):
    """Every collected distinction's purviews obey the per-order cap."""
    from pyphi.scope import CESScope

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        scope=CESScope(max_purview_order_by_mechanism_order=((1, 1), (2, 2))),
        directory=directory,
        units_per_job=1e9,
    )
    _run_all(directory)
    result = collect_one(directory)
    caps = {1: 1, 2: 2}
    for d in result.distinctions:
        cap = caps.get(len(d.mechanism))
        if cap is not None:
            assert len(d.cause.purview) <= cap
            assert len(d.effect.purview) <= cap


def test_shard_output_records_what_the_shard_cost(tmp_path, monkeypatch):
    """Every task's output carries the observed cost of running it."""
    # A short shard can finish in less than one process clock tick on
    # Windows. Give the two clocks distinct, exact steps and test both deltas.
    monkeypatch.setattr(
        runner,
        "time",
        SimpleNamespace(
            perf_counter=count(10, 0.25).__next__,
            process_time=count(20, 0.125).__next__,
        ),
    )
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    seen_kinds = set()
    for row in manifest["tasks"]:
        out = load_output(directory, row["task_id"])
        metrics = out.metrics
        assert metrics is not None
        assert metrics["cpu_s"] == 0.125
        assert metrics["wall_s"] == 0.25
        assert metrics["cache_hits"] >= 0
        assert metrics["cache_misses"] > 0
        assert metrics["cache_evictions"] == 0
        if row["kind"] == "ces_shard":
            assert metrics["units"] == row["units"]
            assert metrics["memory_bytes"] == row["memory_bytes"]
            seen_kinds.add(metrics["payload_kind"])
    assert "mechanisms" in seen_kinds


def _ring_substrate(units, radius=2):
    """Periodic Ising chain — mechanisms local enough to have small purviews."""
    import numpy as np

    from pyphi.substrate_generator import build_substrate
    from pyphi.substrate_generator import ising

    weights = np.zeros((units, units))
    for i in range(units):
        for d in range(-radius, radius + 1):
            if d:
                weights[i, (i + d) % units] = 1.0
    return build_substrate([ising.probability] * units, weights, temperature=0.25)


@pytest.mark.slow
def test_planned_units_predict_runtime_across_shard_forms(tmp_path):
    """Shards packed to one budget take comparable time per unit."""
    from pyphi.cost import runtime_seconds
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope

    directory = tmp_path / "camp"
    units = 6
    prepare_ces(
        _ring_substrate(units),
        states=(0,) * units,
        formalisms="IIT_4_0_2026",
        scope=CESScope(
            mechanisms=AxisScope(max_order=4),
            cause_purviews=AxisScope(max_order=3),
            effect_purviews=AxisScope(max_order=3),
        ),
        directory=directory,
        units_per_job=4000.0,
    )
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    observed = {}
    for row in manifest["tasks"]:
        if row["kind"] != "ces_shard":
            continue
        metrics = load_output(directory, row["task_id"]).metrics
        observed.setdefault(metrics["payload_kind"], []).append(
            metrics["cpu_s"] / metrics["units"]
        )
    assert {"mechanisms", "purview_range"} <= set(observed), sorted(observed)
    per_form = {kind: sorted(rates)[len(rates) // 2] for kind, rates in observed.items()}
    slowest, fastest = max(per_form.values()), min(per_form.values())
    assert slowest / fastest < 4.0, per_form
    assert 0.05 < runtime_seconds(1.0) / slowest < 20.0, per_form
