import json
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

import pytest

from pyphi import config
from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import runner
from pyphi.serialize import load
from test.campaign.helpers import BASIC_STATE
from test.campaign.helpers import SPLIT_SECONDS
from test.campaign.helpers import _run_all
from test.campaign.helpers import load_output


@pytest.mark.parametrize(
    "formalism, seconds, expected",
    [
        ("IIT_3_0", SPLIT_SECONDS, {"purview_range", "partition_range"}),
        ("IIT_4_0_2026", SPLIT_SECONDS, {"purview_range"}),
        ("IIT_4_0_2026", 0.0044, {"mechanisms", "purview_range"}),
    ],
)
def test_shard_outputs_align_with_items(tmp_path, formalism, seconds, expected):
    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms=formalism,
        seconds_per_job=seconds,
    ).write(directory)
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    seen = set()
    for row in manifest["tasks"]:
        task = load(directory / "tasks" / f"task-{row['task_id']:04d}.json.gz")
        out = load_output(directory, row["task_id"])
        seen.add(row["kind"])
        if row["kind"] == "mechanisms":
            assert len(out.entries) == len(task.spec.mechanisms)
        else:
            assert len(out.entries) == 1
        if row["kind"] == "purview_range":
            analyses, _ = out.entries[0].result
            assert {analysis.purview for analysis in analyses} <= {*task.spec.purviews}
    assert seen == expected | {"whole_sia"}


def test_a_purview_without_a_task_is_an_error(tmp_path):
    plan = Campaign.ces(
        examples.basic_substrate(), states=BASIC_STATE, seconds_per_job=SPLIT_SECONDS
    )
    tasks = list(plan._tasks)
    index = next(i for i, t in enumerate(tasks) if t.spec.kind == "purview_range")
    spec = tasks[index].spec
    tasks[index] = replace(tasks[index], spec=replace(spec, purviews=spec.purviews[1:]))
    camp = replace(plan, _tasks=tuple(tasks)).write(tmp_path / "camp")
    _run_all(camp.directory)
    with pytest.raises(RuntimeError, match=r"purviews .* no task"):
        camp.collect_one()


def test_results_are_the_same_if_memory_is_too_short_for_caches(tmp_path):
    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        seconds_per_job=SPLIT_SECONDS,
    ).write(directory)
    _run_all(directory)
    n_tasks = len(list((directory / "tasks").glob("task-*.json.gz")))
    unbounded = {task_id: load_output(directory, task_id) for task_id in range(n_tasks)}

    bounded_dir = tmp_path / "camp_bounded"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        seconds_per_job=SPLIT_SECONDS,
    ).write(bounded_dir)
    with config.override(maximum_cache_memory_bytes=1):
        _run_all(bounded_dir)

    for task_id, expected in unbounded.items():
        got = load_output(bounded_dir, task_id)
        assert [e.status for e in got.entries] == [e.status for e in expected.entries]
        assert [str(e.result) for e in got.entries] == [
            str(e.result) for e in expected.entries
        ]


def test_order_cap_agrees_between_planning_and_execution(tmp_path):
    """Every collected distinction's purviews obey the per-order cap."""
    from pyphi.scope import CESScope

    directory = tmp_path / "camp"
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        scope=CESScope(max_purview_order_by_mechanism_order=((1, 1), (2, 2))),
        seconds_per_job=3600,
    ).write(directory)
    _run_all(directory)
    result = Campaign.open(directory).collect_one()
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
    Campaign.ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    ).write(directory)
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for row in manifest["tasks"]:
        out = load_output(directory, row["task_id"])
        metrics = out.metrics
        assert metrics is not None
        assert metrics["cpu_s"] == 0.125
        assert metrics["wall_s"] == 0.25
        assert metrics["cache_hits"] >= 0
        assert metrics["cache_misses"] > 0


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
def test_estimates_predict_the_time_of_each_kind_of_task(tmp_path):
    """The time divided by the estimate is similar for all kinds of tasks."""
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope

    directory = tmp_path / "camp"
    units = 6
    Campaign.ces(
        _ring_substrate(units),
        states=(0,) * units,
        formalisms="IIT_4_0_2026",
        scope=CESScope(
            mechanisms=AxisScope(max_order=4),
            cause_purviews=AxisScope(max_order=3),
            effect_purviews=AxisScope(max_order=3),
        ),
        seconds_per_job=0.066,
    ).write(directory)
    _run_all(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    observed = {}
    for row in manifest["tasks"]:
        if row["kind"] == "whole_sia":
            continue
        metrics = load_output(directory, row["task_id"]).metrics
        ratio = metrics["cpu_s"] / row["estimated_seconds"]
        observed.setdefault(row["kind"], []).append(ratio)
    assert {"mechanisms", "purview_range"} <= set(observed), sorted(observed)
    per_kind = {kind: sorted(found)[len(found) // 2] for kind, found in observed.items()}
    slowest, fastest = max(per_kind.values()), min(per_kind.values())
    assert slowest / fastest < 4.0, per_kind
    assert 0.05 < slowest < 20.0, per_kind
