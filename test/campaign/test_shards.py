import numpy as np

from pyphi import examples
from pyphi.campaign.scope import AxisScope
from pyphi.campaign.scope import CESScope
from pyphi.campaign.shards import bottleneck_order
from pyphi.campaign.shards import cut_present_edges
from pyphi.campaign.shards import enumerate_partition_stride
from pyphi.campaign.shards import plan_ces_shards
from pyphi.campaign.shards import plan_sia_shards
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.partition import mechanism_partitions
from pyphi.system import System

PIN = {"parallel": False, "progress_bars": False}


def _system():
    return System(examples.basic_substrate(), (1, 0, 0))


def test_generous_budget_yields_mechanism_shards():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_ces_shards(_system(), CESScope(), units_per_job=1e9)
    assert all(s.payload_kind == "mechanisms" for s in specs)
    covered = sorted(m for s in specs for m in s.mechanisms)
    assert covered == sorted([(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])


def test_tiny_budget_descends_the_ladder():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_ces_shards(_system(), CESScope(), units_per_job=2.0)
    kinds = {s.payload_kind for s in specs}
    assert "partition_stride" in kinds
    strides = [
        s for s in specs if s.payload_kind == "partition_stride" and s.stride is not None
    ]
    assert strides, "expected stride shards under a tiny budget"
    i, k = strides[0].stride
    assert 0 <= i < k


def test_plan_is_deterministic():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        a = plan_ces_shards(_system(), CESScope(), units_per_job=5.0)
        b = plan_ces_shards(_system(), CESScope(), units_per_job=5.0)
    assert a == b


def test_scope_restricts_the_plan():
    scope = CESScope(mechanisms=AxisScope(explicit=((0,),)))
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_ces_shards(_system(), scope, units_per_job=1e9)
    covered = [m for s in specs for m in s.mechanisms]
    assert covered == [(0,)]


def test_stride_enumeration_partitions_the_enumeration():
    system = _system()
    mechanism, purview = (0, 1), (0, 2)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        full = list(mechanism_partitions(mechanism, purview, system.node_labels))
        k = 3
        seen_indices = []
        seen_parts = []
        for i in range(k):
            parts, indices = enumerate_partition_stride(
                mechanism, purview, system.node_labels, i, k
            )
            assert indices == list(range(i, len(full), k))
            seen_indices.extend(indices)
            seen_parts.extend(str(p) for p in parts)
    assert sorted(seen_indices) == list(range(len(full)))
    assert sorted(seen_parts) == sorted(str(p) for p in full)


def test_bottleneck_order_finds_zero_cut_first():
    # Sparse chain 0 -> 1 -> 2 -> 3 (with self-loops): far-apart mechanism
    # and purview admit partitions that cut no present connection.
    cm = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        parts = list(mechanism_partitions((0, 3), (1, 2)))
        ordered, indices = bottleneck_order(
            parts, list(range(len(parts))), cm, Direction.EFFECT
        )
    counts = [cut_present_edges(p, cm, Direction.EFFECT) for p in ordered]
    assert counts == sorted(counts)
    assert counts[0] == 0
    assert len(indices) == len(parts)


def test_sia_shards_cover_system_partitions():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_sia_shards(_system(), units_per_job=5.0)
    assert all(s.payload_kind == "partition_stride" for s in specs)
    assert all(s.mechanism is None for s in specs)
    ks = {s.stride[1] for s in specs}
    assert len(ks) == 1
    assert sorted(s.stride[0] for s in specs) == list(range(ks.pop()))


def test_precomputed_workloads_match_internal_walk():
    from pyphi.cost import mechanism_workloads

    system = _system()
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        workloads = mechanism_workloads(
            system.substrate, subset=system.node_indices, scope=CESScope()
        )
        a = plan_ces_shards(_system(), CESScope(), units_per_job=5.0)
        b = plan_ces_shards(
            _system(), CESScope(), units_per_job=5.0, workloads=workloads
        )
    assert a == b


def test_order_cap_restricts_planned_purviews():
    capped = CESScope(max_purview_order_by_mechanism_order=((1, 1),))
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        base = plan_ces_shards(_system(), CESScope(), units_per_job=1e9)
        capped_specs = plan_ces_shards(_system(), capped, units_per_job=1e9)
    total = sum(s.units for s in base)
    capped_total = sum(s.units for s in capped_specs)
    assert capped_total < total


def test_shards_carry_memory_and_respect_floor():
    floor = 4 * 1024**3
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_ces_shards(
            _system(), CESScope(), units_per_job=1e9, memory_floor_bytes=floor
        )
        sia = plan_sia_shards(_system(), 1e9, memory_floor_bytes=floor)
    # tiny 3-unit system: every estimate is below the floor
    assert all(s.memory_bytes == floor for s in specs + sia)


def test_packing_never_mixes_memory_classes():
    from pyphi.campaign.shards import ShardSpec
    from pyphi.campaign.shards import _pack_specs

    small = [
        ShardSpec(
            payload_kind="mechanisms",
            mechanisms=((i,),),
            units=1.0,
            memory_bytes=2 * 1024**3,
        )
        for i in range(4)
    ]
    big = [
        ShardSpec(
            payload_kind="mechanisms",
            mechanisms=((10 + i,),),
            units=1.0,
            memory_bytes=8 * 1024**3,
        )
        for i in range(2)
    ]
    packed = _pack_specs(small + big, units_per_job=100.0)
    for spec in packed:
        members = set(spec.mechanisms)
        source_memories = {
            s.memory_bytes for s in small + big if set(s.mechanisms) & members
        }
        assert len(source_memories) == 1
        assert spec.memory_bytes == source_memories.pop()


def test_memory_classes_stratify_purview_ranges():
    """Purview-range shards carry the memory of their own purviews, not the
    global maximum."""
    import math as _math

    from pyphi.cost import round_memory_bytes
    from pyphi.cost import shard_memory_bytes

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        # A budget above the costliest single purview but below any whole
        # mechanism forces rung 2 (purview-range) splitting.
        specs = plan_ces_shards(
            _system(), CESScope(), units_per_job=200.0, memory_floor_bytes=0
        )
    ranges = [s for s in specs if s.payload_kind == "purview_range"]
    assert ranges
    alphabet = _system().substrate.factored_tpm.alphabet_sizes
    for s in ranges:
        for p in s.purviews:
            cells = _math.prod(alphabet[u] for u in p)
            assert round_memory_bytes(shard_memory_bytes(cells)) == s.memory_bytes


def test_plan_bounds_the_purview_enumeration(monkeypatch):
    """The planner's purview enumerations carry the scope's order bound."""
    from pyphi.core import repertoire_algebra as ra

    calls = []
    orig = ra.potential_purviews

    def spy(cs, direction, mechanism, purviews=None, max_order=None):
        calls.append(max_order)
        return orig(cs, direction, mechanism, purviews=purviews, max_order=max_order)

    monkeypatch.setattr(ra, "potential_purviews", spy)
    scope = CESScope(
        cause_purviews=AxisScope(max_order=2),
        effect_purviews=AxisScope(max_order=2),
    )
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        plan_ces_shards(_system(), scope, units_per_job=2.0)
    assert calls
    assert all(mo == 2 for mo in calls)
