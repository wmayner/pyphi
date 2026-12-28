import math
from collections import defaultdict

import numpy as np
import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.shards import _pack_mechanism_specs
from pyphi.campaign.shards import plan_ces_shards
from pyphi.campaign.shards import plan_sia_shards
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.cost import estimate_analysis
from pyphi.cost import partition_sweep_count
from pyphi.direction import Direction
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.system import System
from pyphi.utils import powerset
from pyphi.warnings import PyPhiWarning

PIN = {"parallel": False, "progress_bars": False}


def _system():
    return System(examples.basic_substrate(), (1, 0, 0))


def test_generous_budget_yields_mechanism_shards():
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = plan_ces_shards(_system(), CESScope(), units_per_job=1e9)
    assert all(s.kind == "mechanisms" for s in specs)
    covered = sorted(m for s in specs for m in s.mechanisms)
    assert covered == sorted([(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])


def _plan_sia(system, units_per_job, **kwargs):
    estimate = estimate_analysis(
        system.substrate, subset=system.unit_indices, compute="sia"
    )
    return plan_sia_shards(system, estimate, units_per_job, **kwargs)


def _assert_covered(ranges, count):
    """The ranges follow each other without gaps, and the last has no end."""
    starts = [start for start, _ in ranges]
    assert [end for _, end in ranges] == [*starts[1:], None]
    assert starts == sorted(set(starts))
    assert starts[0] == 0
    assert starts[-1] < count


@pytest.mark.parametrize(
    "settings",
    [
        presets.iit3,
        {**presets.iit4_2026, "iit.mechanism_partition_scheme": "WEDGE_TRIPARTITION"},
    ],
    ids=["IIT 3.0", "another partition scheme"],
)
def test_tiny_budget_divides_the_partitions_of_a_purview(settings):
    with config.override({**settings, **PIN}):
        system = _system()
        specs = plan_ces_shards(system, CESScope(), units_per_job=70.0)
        ranges = {}
        for spec in specs:
            if spec.kind == "partition_range":
                key = spec.mechanism, spec.direction, spec.purview
                ranges.setdefault(key, []).append(spec.partitions)
        assert len(ranges[(0, 1, 2), "EFFECT", (0, 1, 2)]) > 1
        for (mechanism, _, purview), found in ranges.items():
            _assert_covered(found, partition_sweep_count(len(mechanism), len(purview)))
        whole = [
            (spec.mechanism, spec.direction, purview)
            for spec in specs
            if spec.kind == "purview_range"
            for purview in spec.purviews
        ]
        assert sorted([*whole, *ranges]) == sorted(
            (mechanism, direction.name, purview)
            for mechanism in powerset(system.unit_indices, nonempty=True)
            for direction in Direction.both()
            for purview in system.potential_purviews(direction, mechanism)
        )


def test_faster_searches_are_not_divided():
    """Every task would do the whole search. A warning says that one is too long."""
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        with pytest.warns(PyPhiWarning, match=r"units_per_job=2 is too small") as seen:
            specs = plan_ces_shards(_system(), CESScope(), units_per_job=2.0)
        assert len(seen) == 1
        assert {spec.kind for spec in specs} == {"purview_range"}
        assert [spec.partitions for spec in _plan_sia(_system(), 2.0)] == [None]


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


def test_system_search_is_divided_only_if_it_enumerates_the_partitions():
    with config.override(
        **presets.by_name["IIT_4_0_2026"],
        system_partition_scheme="DIRECTED_BIPARTITION",
        **PIN,
    ):
        specs = _plan_sia(_system(), units_per_job=80.0)
        assert len(specs) == 3
        _assert_covered([spec.partitions for spec in specs], 6)
        assert all(spec.units <= 80 for spec in specs)

    # The search for a 10-unit ring doesn't go through the partitions one by one.
    from pyphi.substrate_generator import build_substrate
    from pyphi.substrate_generator import ising

    n = 10
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i - 1) % n] = 1.0
        w[i, (i + 1) % n] = 1.0
    ring10 = build_substrate([ising.probability] * n, w, temperature=0.5)
    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        specs = _plan_sia(System(ring10, (0,) * n), units_per_job=100.0)
    assert [spec.partitions for spec in specs] == [None]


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
        sia = _plan_sia(_system(), 1e9, memory_floor_bytes=floor)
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
            _system(), CESScope(), units_per_job=40.0, memory_floor_bytes=0
        )
    ranges = [s for s in specs if s.kind == "purview_range"]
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
        assert len(group) == math.ceil(sum(group) / 40)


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


def test_searches_that_do_not_list_the_partitions_are_not_divided():
    """The table of 8 units and the search over (6, 6) pairs are not divided."""
    from pyphi import Substrate
    from test.golden.perf_fixtures import noisy_ring

    with config.override(**presets.by_name["IIT_4_0_2026"], **PIN):
        r8 = noisy_ring(8, seed=0)
        sia_specs = _plan_sia(System(r8, (0,) * 8), units_per_job=1_000.0)
        assert [spec.partitions for spec in sia_specs] == [None]

        d6 = Substrate(np.full((64, 6), 0.5), cm=np.ones((6, 6), dtype=int))
        scope6 = CESScope(mechanisms=AxisScope(explicit=((0, 1, 2, 3, 4, 5),)))
        ces_specs = plan_ces_shards(
            System(d6, (0,) * 6), scope6, units_per_job=100_000.0
        )
        assert ces_specs
        assert all(s.kind != "partition_range" for s in ces_specs)


def test_state_tie_reserve_prices_multiple_mips_and_only_one_unrestricted_sweep():
    from pyphi.campaign.plan import _cell_weights
    from pyphi.cost import estimate_analysis
    from pyphi.cost import units_for_runtime
    from test.formalism.test_state_tie_escalation import _noisy_xor_substrate

    sub = _noisy_xor_substrate()
    state = (0, 0, 0)
    cells = [("xor", "IIT_4_0_2026", sub.unit_indices, state)]
    with config.override(**presets.iit4_2026, **PIN):
        base = estimate_analysis(sub, compute="sia")
        full = estimate_analysis(sub, compute="ces")
        # The second pair of states, and the structures that are compared.
        search = units_for_runtime(base.system_partition_seconds)
        distinctions = units_for_runtime(full.distinction_seconds)
        plan = Campaign.ces(sub, states=state, units_per_job=1e12)
        (task,) = plan._manifest.tasks[1:]
        assert task.units == pytest.approx(base.total_units + search + distinctions)
        for compute, scope in (
            ("sia", None),
            ("ces", None),
            ("ces", CESScope.up_to_order(1)),
        ):
            weights, capped, uncounted = _cell_weights(
                cells, {"xor": sub}, compute, scope
            )
            requested = estimate_analysis(sub, compute=compute, scope=scope)
            expected = requested.total_units + search
            if compute == "sia" or scope is not None:
                expected += distinctions
            assert weights == [pytest.approx(expected)]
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
        weights, _, _ = _cell_weights(cells, networks, "all_distinctions", None)
        assert weights == [
            estimate_analysis(substrate, compute="all_distinctions").total_units
            for substrate in networks.values()
        ]
    assert weights[0] < weights[1]
