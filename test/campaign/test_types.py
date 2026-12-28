import math

import numpy as np
import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import MISSING
from pyphi.campaign import CampaignTask
from pyphi.campaign import CampaignTaskOutput
from pyphi.campaign import CellOutput
from pyphi.campaign import CESShardTask
from pyphi.campaign import MapSharedPayload
from pyphi.campaign import MapTask
from pyphi.campaign import MechanismsShardSpec
from pyphi.campaign import PartitionStrideShardSpec
from pyphi.campaign import PurviewRangeShardSpec
from pyphi.campaign import RunnerCandidate
from pyphi.campaign import SIAShardSpec
from pyphi.campaign import SIAShardTask
from pyphi.campaign import StrideSummary
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.measures.distribution import DistanceResult
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.serialize import load
from pyphi.serialize import save
from pyphi.system import System


def test_campaign_task_roundtrip(tmp_path):
    task = CampaignTask(
        task_id=3,
        pyphi_version="test",
        compute="sia",
        compute_ref=None,
        config_overrides={"precision": 13},
        cells=(("basic", "IIT_4_0_2026", (0, 1, 2), (1, 0, 0)),),
        skip_uncomputable=True,
        scope=CESScope.up_to_order(2),
        congruent=False,
    )
    path = tmp_path / "task-0003.json.gz"
    save(task, path)
    loaded = load(path)
    assert loaded == task


def test_map_task_and_shared_roundtrip(tmp_path):
    task = MapTask(
        task_id=1,
        pyphi_version="test",
        fn_ref="builtins:len",
        config_overrides={"precision": 13},
        item_indices=(0, 2),
        items=({"a": [1, 2, float("nan")], "b": b"raw"}, (1, "two", 3.5)),
        has_shared=True,
    )
    save(task, tmp_path / "map.json.gz")
    loaded = load(tmp_path / "map.json.gz")
    assert loaded.task_id == 1
    assert loaded.fn_ref == "builtins:len"
    assert loaded.item_indices == (0, 2)
    assert loaded.items[0]["b"] == b"raw"
    assert loaded.items[1] == (1, "two", 3.5)

    shared = MapSharedPayload(kwargs={"sub": examples.basic_substrate(), "k": 5})
    save(shared, tmp_path / "shared.msgpack.gz")
    loaded_shared = load(tmp_path / "shared.msgpack.gz")
    assert loaded_shared.kwargs["k"] == 5
    assert loaded_shared.kwargs["sub"].size == 3


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_nested_campaign_values_preserve_types_and_missing_results(fmt):
    item = {"results": [DistanceResult(math.inf, method="KLD"), (np.int64(3), True)]}
    task = MapTask(
        task_id=0,
        pyphi_version="test",
        fn_ref="builtins:len",
        config_overrides={},
        item_indices=(0, 1),
        items=(item, None),
    )
    values = (task, [None, MISSING, CellOutput(status="ok", result=item)])
    restored, collected = serialize.loads(
        serialize.dumps(values, format=fmt), format=fmt
    )
    assert restored.items[1] is None
    assert collected[0] is None and collected[1] is MISSING
    for result in (restored.items[0], collected[2].result):
        distance, pair = result["results"]
        assert isinstance(distance, DistanceResult)
        assert distance == math.inf and distance.method == "KLD"
        assert pair == (3, True)
        assert type(pair[0]) is int and pair[1] is True


def test_campaign_configuration_rejects_lossy_json():
    task = MapTask(
        task_id=0,
        pyphi_version="test",
        fn_ref="builtins:abs",
        config_overrides={"limit": math.inf},
        item_indices=(0,),
        items=(-1,),
    )
    with pytest.raises(ValueError, match=r"config_overrides.limit.*msgpack"):
        serialize.dumps(task)
    assert (
        serialize.loads(serialize.dumps(task, format="msgpack"), format="msgpack")
        == task
    )


def test_campaign_task_output_roundtrip_with_embedded_result(tmp_path):
    with config.override(
        **presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        sia = System(examples.basic_substrate(), (1, 0, 0)).sia()
    out = CampaignTaskOutput(
        task_id=3,
        entries=(
            CellOutput(status="ok", result=sia, traceback=None),
            CellOutput(status="skipped", result=None, traceback=None),
            CellOutput(status="error", result=None, traceback="Traceback: boom"),
        ),
    )
    path = tmp_path / "task-0003.json.gz"
    save(out, path)
    loaded = load(path)
    assert loaded.task_id == 3
    assert [e.status for e in loaded.entries] == ["ok", "skipped", "error"]
    assert float(loaded.entries[0].result.phi) == float(sia.phi)
    assert loaded.entries[2].traceback == "Traceback: boom"


def test_ces_shard_task_roundtrip(tmp_path):
    for spec in (
        MechanismsShardSpec(mechanisms=((0,), (1, 2)), units=12.0, memory_bytes=1024),
        PurviewRangeShardSpec(
            mechanism=(0, 1),
            direction="CAUSE",
            purviews=((0,), (1, 2)),
            units=8.0,
            memory_bytes=2048,
        ),
        PartitionStrideShardSpec(
            mechanism=(0, 1),
            direction="EFFECT",
            purview=(0, 2),
            stride=(1, 3),
            units=4.0,
            memory_bytes=4096,
        ),
    ):
        task = CESShardTask(
            task_id=1,
            pyphi_version="test",
            substrate_label="sys",
            state=(1, 0, 0),
            subset=(0, 1, 2),
            scope=CESScope(mechanisms=AxisScope(max_order=2)),
            config_overrides={"precision": 13},
            formalism="IIT_4_0_2026",
            spec=spec,
            ordering="bottleneck_first",
        )
        path = tmp_path / f"{spec.payload_kind}.json.gz"
        save(task, path)
        assert load(path) == task


def test_sia_shard_task_roundtrip(tmp_path):
    for mode, stride in (("stride", (0, 2)), ("whole", None)):
        task = SIAShardTask(
            task_id=2,
            pyphi_version="test",
            substrate_label="sys",
            state=(1, 0, 0),
            subset=None,
            config_overrides={},
            formalism="IIT_4_0_2026",
            mode=mode,
            stride=stride,
        )
        path = tmp_path / f"sia-{mode}.json.gz"
        save(task, path)
        assert load(path) == task

    assert SIAShardSpec(mode="whole").payload_kind == "whole_sia"
    assert SIAShardSpec(mode="stride", stride=(0, 3)).payload_kind == "sia_stride"


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_nonfinite_shard_costs_and_summary_scores_roundtrip(fmt):
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        partition = System(examples.basic_substrate(), (1, 0, 0)).sia().partition
    specs = (
        MechanismsShardSpec(((0,),), units=math.inf),
        PurviewRangeShardSpec((0,), "CAUSE", ((1,),), units=math.inf),
        PartitionStrideShardSpec((0,), "CAUSE", (1,), (0, 2), units=math.inf),
        SIAShardSpec(mode="whole", units=math.inf),
    )
    summary = StrideSummary(
        stride=(0, 2),
        partition_count=2,
        evaluated_count=1,
        min_scores=((0, math.inf),),
        runner_candidates=(RunnerCandidate(0, math.inf, math.nan, partition),),
    )
    cell = CellOutput(status="ok", result=specs, summary=summary)
    restored = serialize.loads(serialize.dumps(cell, format=fmt), format=fmt)
    assert restored.result == specs
    assert restored.summary.min_scores == summary.min_scores
    (runner,) = restored.summary.runner_candidates
    assert runner.phi == math.inf and math.isnan(runner.normalized_phi)
    assert runner.partition == partition


def test_stride_summary_roundtrip(tmp_path):
    with config.override(
        **presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        sia = System(examples.basic_substrate(), (1, 0, 0)).sia()
    summary = StrideSummary(
        stride=(0, 2),
        partition_count=5,
        evaluated_count=5,
        tie_indices=(0, 2),
        min_scores=((0, 0.1), (2, 0.25)),
        all_scores_present=True,
        stop_index=None,
        runner_candidates=(
            RunnerCandidate(
                index=2,
                phi=float(sia.phi),
                normalized_phi=float(sia.normalized_phi),
                partition=sia.partition,
            ),
        ),
        scheme="DIRECTED_BI_CUT",
        pair_key=((1, 0, 0), (0, 1, 1)),
    )
    out = CampaignTaskOutput(
        task_id=0,
        entries=(CellOutput(status="ok", result=sia, summary=summary),),
    )
    save(out, tmp_path / "o.json.gz")
    loaded = load(tmp_path / "o.json.gz")
    got = loaded.entries[0].summary
    assert got is not None
    assert got.stride == (0, 2)
    assert got.tie_indices == (0, 2)
    assert got.min_scores == ((0, 0.1), (2, 0.25))
    assert got.pair_key == ((1, 0, 0), (0, 1, 1))
    assert len(got.runner_candidates) == 1
    assert got.runner_candidates[0].partition == sia.partition
