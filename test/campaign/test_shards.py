import math
from collections import defaultdict

import numpy as np

from pyphi import examples
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import SIAShardSpec
from pyphi.campaign.shards import _pack_mechanism_specs
from pyphi.campaign.shards import bottleneck_order
from pyphi.campaign.shards import cut_present_edges
from pyphi.campaign.shards import enumerate_partition_stride
from pyphi.campaign.shards import plan_ces_shards
from pyphi.campaign.shards import plan_sia_shards
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.partition import mechanism_partitions
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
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
    strides = [s for s in specs if s.payload_kind == "partition_stride"]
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
        full = list(mechanism_partitions(mechanism, purview, system.unit_labels))
        k = 3
        seen_indices = []
        seen_parts = []
        for i in range(k):
            parts, indices = enumerate_partition_stride(
                mechanism, purview, system.unit_labels, i, k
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


def test_sia_shards_solver_aware_dp_vs_enumerated():
    # Enumerated schemes (e.g. DIRECTED_BIPARTITION) stride cleanly under a tiny budget.
    with config.override(
        **presets.by_name["IIT_4_0_2026"],
        system_partition_scheme="DIRECTED_BIPARTITION",
        **PIN,
    ):
        enum_specs = plan_sia_shards(_system(), units_per_job=5.0)
    assert len(enum_specs) > 1
    assert all(s.mode == "stride" and s.payload_kind == "sia_stride" for s in enum_specs)
    ks = {s.stride[1] for s in enum_specs}
    assert len(ks) == 1
    assert sorted(s.stride[0] for s in enum_specs) == list(range(ks.pop()))

    # Tabulated IIT 4.0 systems (n <= 8) stay a single vectorized whole-SIA task.
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        tab_specs = plan_sia_shards(_system(), units_per_job=5.0)
    assert len(tab_specs) == 1
    assert tab_specs[0].mode == "whole"
    assert tab_specs[0].payload_kind == "whole_sia"

    # DP-eligible 10-unit ring uses a single whole-SIA DP task instead of hundreds of strides.
    from pyphi.substrate_generator import build_substrate
    from pyphi.substrate_generator import ising

    n = 10
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i - 1) % n] = 1.0
        w[i, (i + 1) % n] = 1.0
    ring10 = build_substrate([ising.probability] * n, w, temperature=0.5)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        dp_specs = plan_sia_shards(System(ring10, (0,) * n), units_per_job=100.0)
    assert len(dp_specs) == 1
    assert isinstance(dp_specs[0], SIAShardSpec)
    assert dp_specs[0].mode == "whole"
    assert dp_specs[0].payload_kind == "whole_sia"


def test_precomputed_workloads_match_internal_walk():
    from pyphi.cost import mechanism_workloads

    system = _system()
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        workloads = mechanism_workloads(
            system.substrate, subset=system.unit_indices, scope=CESScope()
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
    assert all(s.memory_bytes == floor for s in [*specs, *sia])


def test_packing_never_mixes_memory_classes():
    small = [
        MechanismsShardSpec(
            mechanisms=((i,),),
            units=1.0,
            memory_bytes=2 * 1024**3,
        )
        for i in range(4)
    ]
    big = [
        MechanismsShardSpec(
            mechanisms=((10 + i,),),
            units=1.0,
            memory_bytes=8 * 1024**3,
        )
        for i in range(2)
    ]
    packed = _pack_mechanism_specs(small + big, units_per_job=100.0)
    for spec in packed:
        members = set(spec.mechanisms)
        source_memories = {
            s.memory_bytes for s in small + big if set(s.mechanisms) & members
        }
        assert len(source_memories) == 1
        assert spec.memory_bytes == source_memories.pop()


def test_memory_classes_stratify_purview_ranges():
    """Purview-range shards carry the memory of their own purviews, not the
    global maximum. There are only as many as the work in each group needs."""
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
    units = defaultdict(list)
    for s in ranges:
        for p in s.purviews:
            cells = math.prod(alphabet[u] for u in p)
            assert round_memory_bytes(shard_memory_bytes(cells)) == s.memory_bytes
        units[s.mechanism, s.direction, s.memory_bytes].append(s.units)
    assert any(len(group) > 1 for group in units.values())
    for group in units.values():
        assert len(group) == math.ceil(sum(group) / 200)


def test_plan_bounds_the_purview_enumeration(monkeypatch):
    """The planner never lists a purview that is larger than the scope allows."""
    from pyphi.core import repertoire_algebra as ra

    listed = []
    orig = ra.potential_purviews

    def spy(cs, direction, mechanism, purviews):
        listed.extend(purviews)
        return orig(cs, direction, mechanism, purviews)

    monkeypatch.setattr(ra, "potential_purviews", spy)
    scope = CESScope(
        cause_purviews=AxisScope(max_order=2),
        effect_purviews=AxisScope(max_order=2),
    )
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        plan_ces_shards(_system(), scope, units_per_job=2.0)
    assert {len(purview) for purview in listed} == {1, 2}


def test_shards_preserve_fast_tabulated_sia_and_separable_mechanism_kernels():
    """Fast tabulated 8u SIA and separable (6, 6) pairs are not shattered into scalar strides."""
    from pyphi import Substrate
    from test.golden.perf_fixtures import noisy_ring

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        r8 = noisy_ring(8, seed=0)
        sia_specs = plan_sia_shards(System(r8, (0,) * 8), units_per_job=1_000.0)
        assert len(sia_specs) == 1
        assert sia_specs[0].mode == "whole"

        d6 = Substrate(np.full((64, 6), 0.5), cm=np.ones((6, 6), dtype=int))
        scope6 = CESScope(mechanisms=AxisScope(explicit=((0, 1, 2, 3, 4, 5),)))
        ces_specs = plan_ces_shards(
            System(d6, (0,) * 6), scope6, units_per_job=100_000.0
        )
        assert ces_specs
        assert all(s.payload_kind != "partition_stride" for s in ces_specs)


def test_state_tie_reserve_prices_multiple_mips_and_only_one_unrestricted_sweep():
    from pyphi.campaign.plan import _cell_weights
    from pyphi.cost import estimate_analysis
    from test.formalism.test_state_tie_escalation import _noisy_xor_substrate

    sub = _noisy_xor_substrate()
    state = (0, 0, 0)
    cells = [("xor", "IIT_4_0_2026", sub.unit_indices, state)]
    with config.override(**presets.iit4_2026, **PIN):
        system = System(sub, state)
        base = estimate_analysis(sub, compute="sia")
        full = estimate_analysis(sub, compute="ces")
        (spec,) = plan_sia_shards(system, units_per_job=1e12)
        assert spec.units == 2 * base.system_partition_units + full.distinction_units
        for compute, scope in (
            ("sia", None),
            ("ces", None),
            ("ces", CESScope.up_to_order(1)),
        ):
            weights, capped, uncounted = _cell_weights(
                cells, {"xor": sub}, compute, scope, True
            )
            requested = estimate_analysis(sub, compute=compute, scope=scope)
            expected = requested.total_units + base.system_partition_units
            if compute == "sia" or scope is not None:
                expected += full.distinction_units
            assert weights == [expected]
            assert capped == uncounted == [False]


def test_networks_without_declared_connections_have_their_own_weights():
    from pyphi import Substrate
    from pyphi.campaign.plan import _cell_weights
    from pyphi.cost import estimate_analysis
    from pyphi.utils import all_states
    from test.example_substrates import dense_substrate

    copies = Substrate([(0.8 * c + 0.1, 0.8 * a + 0.1, b) for a, b, c in all_states(3)])
    networks = {"copies": copies, "dense": dense_substrate(3)}
    cells = [(label, "IIT_4_0_2026", (0, 1, 2), (0, 0, 0)) for label in networks]
    with config.override(**presets.iit4_2026, **PIN):
        weights, _, _ = _cell_weights(cells, networks, "distinctions", None, False)
        assert weights == [
            estimate_analysis(
                substrate, compute="distinctions", congruent=False
            ).total_units
            for substrate in networks.values()
        ]
    assert weights[0] < weights[1]
