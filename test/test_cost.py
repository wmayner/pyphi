"""Tests for pyphi.cost: the single-system analysis workload pre-flight."""

import math
import time
from math import comb

import numpy as np
import pytest

import pyphi
from pyphi import cost
from pyphi import examples
from pyphi.conf import presets
from pyphi.core.tpm import marginalization
from pyphi.cost import _Counter
from pyphi.cost import _system_partition_count
from pyphi.cost import estimate_analysis
from pyphi.cost import partition_sweep_count
from pyphi.exceptions import IntractableCauseInversionError
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partitions
from pyphi.scope import CESScope
from test.conftest import IIT_3_CONFIG
from test.example_substrates import counting_factor
from test.example_substrates import dense_substrate
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_grid


@pytest.fixture(autouse=True)
def _pin_formalism():
    with pyphi.config.override(presets.iit4_2026, progress_bars=False):
        yield


def _dense3():
    return dense_substrate(3)


SYSTEM_SIZES = {
    "DIRECTED_SET_PARTITION": 7,
    "DIRECTED_BIPARTITION": 6,
    "DIRECTED_BIPARTITION_CUT_ONE": 6,
    "DIRECTED_BIPARTITION_SEQUENTIAL": 6,
    "EDGE_CUT_ALL": 3,
    "EDGE_CUT_BIDIRECTIONAL": 5,
}


@pytest.mark.parametrize(
    "scheme,n",
    [
        (scheme, n)
        for scheme, maximum in SYSTEM_SIZES.items()
        for n in range(1, maximum + 1)
    ],
)
def test_system_formulas_match_generator(scheme, n):
    with pyphi.config.override(system_partition_scheme=scheme):
        assert _system_partition_count(n, _Counter(0)) == sum(
            1 for _ in system_partitions(tuple(range(n)))
        )


MECHANISM_SIZES = {
    "JOINT_PARTITION_ALL": 6,
    "JOINT_BIPARTITION": 6,
    "WEDGE_TRIPARTITION": 6,
}


@pytest.mark.parametrize(
    "scheme,m,p",
    [
        (scheme, m, p)
        for scheme, maximum in MECHANISM_SIZES.items()
        for m in range(1, maximum + 1)
        for p in range(1, maximum + 1)
        if m + p <= 11
    ],
)
def test_mechanism_formulas_match_generator(scheme, m, p):
    with pyphi.config.override(mechanism_partition_scheme=scheme):
        assert partition_sweep_count(m, p) == sum(
            1 for _ in mechanism_partitions(tuple(range(m)), tuple(range(p)))
        )


class TestCounts:
    def test_counts_match_direct_enumeration(self):
        est = estimate_analysis(_dense3())
        assert est.n_units == 3
        assert est.compute is None
        assert est.state_space_size == 8
        assert est.mechanisms == 7
        assert est.system_partitions == sum(1 for _ in system_partitions((0, 1, 2)))
        # Fully connected: every nonempty purview is a candidate for every
        # mechanism in both directions.
        assert est.purview_evaluations == 7 * 2 * 7
        expected = sum(
            comb(3, a)
            * comb(3, b)
            * 2
            * sum(
                1 for _ in mechanism_partitions(tuple(range(a)), tuple(range(a, a + b)))
            )
            for a in (1, 2, 3)
            for b in (1, 2, 3)
        )
        assert est.mechanism_partition_sweeps == expected
        assert est.relations_closed_form is True
        assert est.possible_distinctions == 7
        assert est.possible_relations == 2**7 - 1
        assert est.walk_capped is False

    def test_dense_3unit_reference_values(self):
        est = estimate_analysis(_dense3())
        assert est.system_partitions == 22
        assert est.purview_evaluations == 98
        assert est.mechanism_partition_sweeps == 890

    def test_sparse_connectivity_prunes_purviews(self):
        sparse = estimate_analysis(examples.basic_substrate())
        dense = estimate_analysis(_dense3())
        assert sparse.purview_evaluations == 30
        assert sparse.mechanism_partition_sweeps == 438
        assert sparse.purview_evaluations < dense.purview_evaluations
        assert sparse.mechanism_partition_sweeps < dense.mechanism_partition_sweeps

    def test_subset_restricts_the_walk(self):
        est = estimate_analysis(_dense3(), subset=(0, 1))
        assert est.n_units == 2
        assert est.state_space_size == 4
        assert est.mechanisms == 3
        assert est.purview_evaluations == 3 * 2 * 3
        assert est.system_partitions == sum(1 for _ in system_partitions((0, 1)))


class TestScope:
    def test_sia_scope(self):
        est = estimate_analysis(_dense3(), compute="sia")
        assert est.compute == "sia"
        assert est.system_partitions == 22
        assert est.mechanisms is None
        assert est.purview_evaluations is None
        assert est.mechanism_partition_sweeps is None
        assert est.relations_closed_form is None
        assert est.possible_distinctions is None
        assert est.possible_relations is None

    def test_ces_scope_charges_the_iit4_system_partition_axis(self):
        # Under IIT 4.0 unfolding a cause-effect structure computes a system
        # irreducibility analysis first (Eq. 57), so a 'ces' estimate that
        # left this axis out would undercount by the entire partition sweep —
        # unboundedly, for a sparse substrate whose distinction axis is small.
        est = estimate_analysis(_dense3(), compute="ces")
        assert est.compute == "ces"
        assert est.system_partitions == 22
        assert est.mechanism_partition_sweeps == 890

    def test_ces_scope_charges_the_axis_under_iit3(self):
        # The IIT 3.0 cause-effect structure embeds its system irreducibility
        # analysis too.
        with IIT_3_CONFIG:
            est = estimate_analysis(_dense3(), compute="ces")
        assert est.system_partitions is not None
        assert est.mechanism_partition_sweeps is not None

    def test_distinctions_scope(self):
        est = estimate_analysis(_dense3(), compute="distinctions")
        assert est.compute == "distinctions"
        assert est.system_partitions is None
        assert est.mechanism_partition_sweeps == 890
        # Distinctions stop before relations.
        assert est.relations_closed_form is None
        assert est.possible_relations is None
        assert est.possible_distinctions == 2**3 - 1

    def test_preflight_rejects_the_same_combinations_as_analyze(self):
        sub = _dense3()
        with pytest.raises(ValueError, match="compute='sia'"):
            estimate_analysis(sub, compute="sia", scope=pyphi.CESScope.up_to_order(1))

    def test_unknown_compute_raises(self):
        with pytest.raises(ValueError, match="compute"):
            estimate_analysis(_dense3(), compute="everything")


class TestConfigSensitivity:
    def test_system_partition_scheme_changes_the_count(self):
        with pyphi.config.override(system_partition_scheme="DIRECTED_BIPARTITION"):
            est = estimate_analysis(_dense3(), compute="sia")
            direct = sum(1 for _ in system_partitions((0, 1, 2)))
            assert est.system_partitions == direct
        default = estimate_analysis(_dense3(), compute="sia")
        assert est.system_partitions != default.system_partitions

    def test_concrete_relations_backend_reports_enumeration(self):
        with pyphi.config.override(relation_computation="CONCRETE"):
            est = estimate_analysis(_dense3())
        assert est.relations_closed_form is False
        assert est.possible_relations == 2**7 - 1

    def test_iit3_counts_without_iit4_context(self):
        with IIT_3_CONFIG:
            est = estimate_analysis(_dense3())
            direct = sum(1 for _ in system_partitions((0, 1, 2)))
            assert est.system_partitions == direct
            assert est.mechanism_partition_sweeps is not None
            assert est.mechanism_solver == "enumerated"
            assert est.relations_closed_form is None
            assert est.possible_distinctions is None
            assert est.possible_relations is None

    def test_kary_work_axes_without_binary_context(self):
        rng = np.random.default_rng(2026)
        f0 = rng.uniform(size=(3, 3, 3))
        f0 = f0 / f0.sum(axis=-1, keepdims=True)
        f1 = rng.uniform(size=(3, 3, 3))
        f1 = f1 / f1.sum(axis=-1, keepdims=True)
        sub = pyphi.Substrate(marginals=[f0, f1], state_space=("LOW", "MID", "HIGH"))
        est = estimate_analysis(sub)
        assert est.state_space_size == 9
        assert est.mechanisms == 3
        assert est.purview_evaluations is not None
        assert est.relations_closed_form is not None
        assert est.possible_distinctions is None
        assert est.possible_relations is None


class TestBudget:
    def test_limit_truncates_the_walk(self):
        est = estimate_analysis(examples.basic_substrate(), limit=5)
        assert est.walk_capped is True
        assert est.purview_evaluations is not None
        assert est.purview_evaluations < 98
        assert est.mechanism_partition_sweeps < 1102

    @pytest.mark.parametrize(
        ("scheme", "scope"),
        [
            ("JOINT_PARTITION_ALL", None),
            ("JOINT_PARTITION_ALL", CESScope.up_to_order(3)),
            ("ONLY_ONE_PARTITION", None),
        ],
    )
    def test_counts_reached_before_the_limit_are_kept(self, scheme, scope, monkeypatch):
        """A count that stops early is a lower bound that grows with the limit."""
        from pyphi import partition
        from test.golden.perf_fixtures import noisy_ring

        def one_partition(mechanism, purview, unit_labels=None):
            yield mechanism, purview

        monkeypatch.setitem(
            partition.partition_types.store, "ONLY_ONE_PARTITION", one_partition
        )
        ring = noisy_ring(6, seed=0)
        with pyphi.config.override(mechanism_partition_scheme=scheme):
            exact = estimate_analysis(ring, scope=scope)
            partial = [
                estimate_analysis(ring, scope=scope, limit=limit)
                for limit in (100, 200, 400)
            ]
        assert exact.walk_capped is False
        assert all(est.walk_capped for est in partial)
        assert all(est.mechanisms == exact.mechanisms for est in partial)
        for counted in (
            "purview_evaluations",
            "mechanism_partition_sweeps",
            "estimated_seconds",
        ):
            values = [getattr(est, counted) for est in (*partial, exact)]
            assert values[0] > 0
            assert values == sorted(set(values))

    def test_exact_system_count_exceeds_budget_without_enumerating(self, monkeypatch):
        import pyphi.partition

        def refuse(*args, **kwargs):
            raise AssertionError("enumerated system partitions")

        monkeypatch.setattr(pyphi.partition, "system_partitions", refuse)
        substrate = majority_ring_substrate(10)
        est = estimate_analysis(substrate, compute="sia", limit=1_000_000)
        assert est.walk_capped is False
        assert est.system_partitions == 40_124_922

    def test_memoized_counts_do_not_consume_budget(self):
        # The closed form resolves even under a unit budget.
        est = estimate_analysis(_dense3(), compute="sia", limit=1)
        assert est.system_partitions == 22
        assert est.walk_capped is False


class TestPresentation:
    def test_pandas_record(self):
        record = estimate_analysis(_dense3()).to_pandas().iloc[0]
        assert record["n_units"] == 3
        assert record["mechanisms"] == 7
        assert bool(record["walk_capped"]) is False

    def test_card_renders(self):
        card = str(estimate_analysis(_dense3()))
        assert "AnalysisEstimate" in card
        assert "System partitions             22 " in card
        assert "Counting stopped early" not in card

    def test_capped_card_uses_lower_bound_qualifier(self):
        card = str(estimate_analysis(examples.basic_substrate(), limit=5))
        assert "Purview evaluations           ≥ " in card
        assert "Counting stopped early" in card


class TestScopedEstimation:
    def test_scope_narrows_counts(self):
        from pyphi.scope import AxisScope
        from pyphi.scope import CESScope

        substrate = examples.basic_substrate()
        full = estimate_analysis(substrate, compute="ces")
        scoped = estimate_analysis(
            substrate,
            compute="ces",
            scope=CESScope(mechanisms=AxisScope(max_order=1)),
        )
        assert scoped.mechanisms == 3  # singletons only
        assert scoped.purview_evaluations < full.purview_evaluations
        assert scoped.mechanism_partition_sweeps < full.mechanism_partition_sweeps

    def test_purview_scope_narrows_purview_axis(self):
        from pyphi.scope import AxisScope
        from pyphi.scope import CESScope

        substrate = examples.basic_substrate()
        scope = CESScope(
            cause_purviews=AxisScope(max_order=1),
            effect_purviews=AxisScope(max_order=1),
        )
        full = estimate_analysis(substrate, compute="ces")
        scoped = estimate_analysis(substrate, compute="ces", scope=scope)
        assert scoped.mechanisms == full.mechanisms
        assert scoped.purview_evaluations < full.purview_evaluations

    def test_mechanism_workloads_sum_matches_estimate(self):
        from pyphi.cost import mechanism_workloads
        from pyphi.scope import AxisScope
        from pyphi.scope import CESScope

        substrate = examples.basic_substrate()
        scope = CESScope(mechanisms=AxisScope(containing=(0,)))
        workloads = mechanism_workloads(substrate, scope=scope)
        scoped = estimate_analysis(substrate, compute="ces", scope=scope)
        assert set(workloads) == {(0,), (0, 1), (0, 2), (0, 1, 2)}
        assert sum(w.seconds for w in workloads.values()) == pytest.approx(
            scoped.distinction_seconds
        )

    def test_partition_sweep_count_matches_enumeration(self):
        from pyphi.cost import partition_sweep_count

        count = partition_sweep_count(2, 2)
        enumerated = len(list(mechanism_partitions((0, 1), (0, 2))))
        assert count == enumerated


def test_estimate_analysis_respects_order_caps():
    from pyphi import examples
    from pyphi.cost import estimate_analysis
    from pyphi.scope import CESScope

    substrate = examples.basic_substrate()
    base = estimate_analysis(substrate, compute="ces", scope=CESScope())
    capped = estimate_analysis(
        substrate,
        compute="ces",
        scope=CESScope(max_purview_order_by_mechanism_order=((1, 1),)),
    )
    assert capped.purview_evaluations < base.purview_evaluations


def test_mechanism_workloads_records_max_repertoire_cells():
    from pyphi import examples
    from pyphi.cost import mechanism_workloads

    substrate = examples.basic_substrate()  # 3 binary units
    workloads = mechanism_workloads(substrate)
    # connectivity restricts (0,) to cause purviews of size <= 2
    assert workloads[(0,)].max_repertoire_cells == 2**2
    assert workloads[(0, 1, 2)].max_repertoire_cells == 2**3
    total = sum(w.seconds for w in workloads.values())
    assert total > 0


def test_shard_memory_bytes_and_rounding():
    from pyphi.cost import BASE_MEMORY_BYTES
    from pyphi.cost import CACHE_HEADROOM_BYTES
    from pyphi.cost import REPERTOIRE_FACTOR
    from pyphi.cost import round_memory_bytes
    from pyphi.cost import shard_memory_bytes

    floor = BASE_MEMORY_BYTES + CACHE_HEADROOM_BYTES
    assert shard_memory_bytes(0) == floor
    assert shard_memory_bytes(100) == REPERTOIRE_FACTOR * 8 * 100 + floor
    half_gb = 512 * 1024**2
    assert round_memory_bytes(1) == half_gb
    assert round_memory_bytes(half_gb) == half_gb
    assert round_memory_bytes(half_gb + 1) == 2 * half_gb


def test_a_limit_on_purview_size_bounds_the_walk():
    """The walk visits only the purviews that the scope allows: 78 + 12 here,
    where each direction has 4,095."""
    from pyphi.cost import mechanism_workloads
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope

    substrate = dense_substrate(12)
    scope = CESScope(
        mechanisms=AxisScope(explicit=((0, 1, 2),)),
        cause_purviews=AxisScope(max_order=2),
        effect_purviews=AxisScope(max_order=1),
    )
    estimate = estimate_analysis(substrate, scope=scope, limit=200)
    assert not estimate.walk_capped
    assert estimate.purview_evaluations == 78 + 12
    assert set(mechanism_workloads(substrate, scope=scope, limit=200)) == {(0, 1, 2)}


def test_mechanisms_do_not_use_up_the_limit_before_any_purview():
    """The 4,095 mechanisms alone need more steps than the limit allows."""
    from pyphi.scope import AxisScope

    substrate = dense_substrate(12)
    one = AxisScope(max_order=1)
    scope = CESScope(cause_purviews=one, effect_purviews=one)
    estimate = estimate_analysis(substrate, scope=scope, limit=1000)
    assert estimate.walk_capped
    assert estimate.purview_evaluations > 500


@pytest.mark.parametrize("seed", range(8))
def test_counts_match_the_purviews_that_the_analysis_considers(seed):
    """Counting groups of units gives the same as listing every mechanism and
    purview, for random connections and for a scope that allows everything."""
    from pyphi.cost import _pair_seconds

    rng = np.random.default_rng(seed)
    n = 5
    cm = (rng.random((n, n)) < [0.15, 0.3, 0.5, 0.8][seed % 4]).astype(int)
    on = [
        rng.uniform(0.1, 0.9, [2 if used else 1 for used in cm[:, j]]) for j in range(n)
    ]
    factors = [np.stack([1 - p, p], axis=-1) for p in on]
    substrate = pyphi.Substrate(marginals=factors, cm=cm)
    pairs = [
        (len(mechanism), len(purview), direction)
        for mechanism in pyphi.utils.powerset(range(n), nonempty=True)
        for direction in pyphi.Direction.both()
        for purview in substrate.potential_purviews(direction, mechanism)
    ]
    expected = (
        len(pairs),
        sum(partition_sweep_count(m, p) for m, p, _ in pairs),
        pytest.approx(sum(_pair_seconds(*pair) for pair in pairs)),
    )
    everything = CESScope(max_purview_order_by_mechanism_order=((1, n),))
    for scope in (None, everything):
        estimate = estimate_analysis(substrate, scope=scope)
        assert not estimate.walk_capped
        assert expected == (
            estimate.purview_evaluations,
            estimate.mechanism_partition_sweeps,
            estimate.distinction_seconds,
        )


def test_large_networks_are_counted_exactly():
    """Neither a ring nor a dense network needs a step for every purview."""
    from test.golden.perf_fixtures import noisy_ring

    ring = estimate_analysis(noisy_ring(12, seed=0))
    assert not ring.walk_capped
    assert ring.system_partitions == 3_779_988_570
    # Counted by going through all 1,076,206 one by one.
    assert ring.purview_evaluations == 1_076_206

    n = 12
    dense = estimate_analysis(dense_substrate(n), compute="distinctions", limit=20_000)
    assert not dense.walk_capped
    assert dense.purview_evaluations == 2 * (2**n - 1) ** 2

    # Without self-loops, a single unit can only be paired with sets of other units.
    # Of the pairs of larger sets, only two units with themselves are reducible:
    # each of the two is connected with the other alone.
    others = [tuple(j for j in range(n) if j != i) for i in range(n)]
    substrate = pyphi.Substrate.from_factors([counting_factor(n - 1)] * n, others)
    no_loops = estimate_analysis(substrate, compute="distinctions", limit=20_000)
    assert not no_loops.walk_capped
    single = n * (2 ** (n - 1) - 1) + n * (2 ** (n - 1) - n)
    larger = (2**n - 1 - n) ** 2 - comb(n, 2)
    assert no_loops.purview_evaluations == 2 * (single + larger)


class TestSpecifiedStateAxis:
    """The specified-state search is an axis of its own.

    Its cost grows with the size of the system rather than of any mechanism,
    so none of the mechanism-oriented axes bound it.
    """

    def test_counted_for_analyses_that_search_for_a_specified_state(self):
        for compute in (None, "sia", "ces", "distinctions"):
            est = estimate_analysis(_dense3(), compute=compute)
            assert est.specified_state_evaluations == 2 * est.state_space_size

    def test_not_counted_for_a_bare_distinction_sweep(self):
        assert (
            estimate_analysis(
                _dense3(), compute="all_distinctions"
            ).specified_state_evaluations
            is None
        )

    def test_not_counted_under_iit_3(self):
        with IIT_3_CONFIG:
            for compute in (None, "distinctions"):
                est = estimate_analysis(_dense3(), compute=compute)
                assert est.specified_state_evaluations is None

    def test_appears_in_the_record_and_the_card(self):
        est = estimate_analysis(_dense3())
        assert est.to_pandas().iloc[0]["specified_state_evaluations"] == 16
        assert "Specified-state evaluations" in str(est)

    @pytest.mark.parametrize("n", [3, 4, 5])
    def test_estimate_matches_the_evaluations_actually_performed(self, n, monkeypatch):
        """Pin the axis against the real specified-state search.

        ``specified_state_evaluations`` counts the candidate states scored
        across the cause and effect repertoires (``2 * state_space_size``),
        while the search evaluates all states with a fixed number of calls
        of ``effect_repertoire``.
        """
        from pyphi.core import repertoire_algebra as ra
        from pyphi.formalism.iit4 import system_intrinsic_specification
        from pyphi.measures.distribution import resolve_mechanism_measure
        from pyphi.system import System
        from test.golden.perf_fixtures import noisy_ring

        calls = []
        original = ra.effect_repertoire
        monkeypatch.setattr(
            ra,
            "effect_repertoire",
            lambda *a, **kw: (calls.append(1), original(*a, **kw))[1],
        )

        substrate = noisy_ring(n, seed=11)
        system = System(substrate, (0,) * n, subset=substrate.unit_indices)
        spec = system_intrinsic_specification(
            system,
            specification_measure=resolve_mechanism_measure(
                pyphi.config.specification_measure
            ),
        )

        estimated = estimate_analysis(
            substrate, compute="sia"
        ).specified_state_evaluations
        scored_states = spec.cause.repertoire.size + spec.effect.repertoire.size
        assert estimated == scored_states
        assert len(calls) <= 4


def test_system_partition_include_total_changes_the_count():
    """The partition-count memo is keyed on system_partition_include_total:
    toggling the option changes the reported count, and the memo is not
    cross-poisoned between settings."""
    from pyphi import examples
    from pyphi.conf import config

    substrate = examples.basic_substrate()
    with config.override(system_partition_include_total=False):
        off_1 = pyphi.cost.estimate_analysis(substrate).system_partitions
    with config.override(system_partition_include_total=True):
        on = pyphi.cost.estimate_analysis(substrate).system_partitions
    with config.override(system_partition_include_total=False):
        off_2 = pyphi.cost.estimate_analysis(substrate).system_partitions
    assert on == off_1 + 1  # the total cut is one extra partition
    assert off_2 == off_1  # no cross-poisoning


def test_estimate_analysis_subset_is_keyword_only():
    """A state passed positionally must not bind to ``subset``."""
    substrate = examples.iit4_2023_fig1a_substrate()
    state = (0,) * substrate.size
    assert estimate_analysis(substrate, state).n_units == substrate.size
    assert estimate_analysis(substrate, subset=(0, 1)).n_units == 2


@pytest.mark.parametrize("compute", [None, "sia", "ces", "distinctions"])
def test_an_empty_system_has_nothing_to_count(compute):
    """``analyze`` accepts a system without units, so its estimate must as well."""
    estimate = estimate_analysis(_dense3(), subset=(), compute=compute)
    assert estimate.n_units == 0
    assert not estimate.mechanisms
    assert estimate.estimated_seconds < 1e-3


def test_estimate_analysis_does_not_need_the_all_zeros_state_reachable():
    """Unit A is always ON, so (0, 0, 0) is unreachable; the counts do not
    depend on the state, so the estimate must still succeed."""
    from pyphi.cost import mechanism_workloads

    states = pyphi.utils.all_states(3)
    tpm = np.array(
        [[1.0, 0.9 if a else 0.1, 0.8 if (b and c) else 0.2] for a, b, c in states]
    )
    substrate = pyphi.Substrate(tpm, unit_labels=("A", "B", "C"))
    reachable = estimate_analysis(substrate, (1, 0, 1))
    assert reachable == estimate_analysis(substrate)
    assert reachable.mechanisms == 7
    assert mechanism_workloads(substrate)


def test_rejected_purviews_consume_the_budget():
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope

    # Mechanism (0, 1) connects to all 3 units via unit 2 (so the full
    # neighbor set is irreducible), while singletons (0,) and (1,) and pair
    # (0, 1) are block-reducible and rejected — each rejected candidate still
    # consumes the work budget.
    tpm = [(a, b, a ^ b) for a, b, _ in pyphi.utils.all_states(3)]
    substrate = pyphi.Substrate(tpm)
    scope = CESScope(mechanisms=AxisScope(explicit=((0, 1),)))
    estimate = estimate_analysis(substrate, limit=4, scope=scope)
    assert estimate.walk_capped and estimate.purview_evaluations == 0


def test_replacing_a_builtin_generator_disables_its_formula(monkeypatch):
    from pyphi import partition

    def only_one(nodes, unit_labels=None):
        yield tuple(nodes)

    def by_node(mechanism, purview, unit_labels=None):
        if mechanism == purview:
            yield mechanism

    monkeypatch.setitem(
        partition.system_partition_types.store, "DIRECTED_SET_PARTITION", only_one
    )
    monkeypatch.setitem(partition.partition_types.store, "JOINT_PARTITION_ALL", by_node)
    estimate = estimate_analysis(_dense3(), subset=(1, 2))
    assert estimate.system_partitions == 1
    assert estimate.mechanism_partition_sweeps == 6


def test_relation_ceiling_respects_the_representation_budget():
    n = 40
    factors = [np.array([0.5, 0.5]).reshape((1,) * n + (2,))] * n
    substrate = pyphi.Substrate(marginals=factors, cm=np.zeros((n, n), dtype=int))
    estimate = estimate_analysis(substrate)
    assert not estimate.walk_capped
    assert estimate.possible_distinctions == 2**n - 1
    assert estimate.possible_relations is None
    assert estimate.purview_evaluations == estimate.mechanism_partition_sweeps == 0


def test_estimate_of_a_search_that_leaves_most_partitions_out():
    """Its work doesn't grow with the number of partitions."""
    sub = majority_ring_substrate(14)
    with pyphi.config.override(pyphi.iit4_2026):
        searched = estimate_analysis(sub, compute="sia")
        assert searched.system_solver == "searched"
        assert "exact search" in str(searched)
        assert searched.system_partition_seconds < 10

    with pyphi.config.override(pyphi.iit4_2026, system_partition_tie_resolution="PHI"):
        est_enum = estimate_analysis(sub, compute="sia")
        assert est_enum.system_solver == "enumerated"
        assert est_enum.system_partition_seconds > 1e-4 * est_enum.system_partitions

    # compute="full" is accepted as an alias for None.
    assert estimate_analysis(_dense3(), compute="full") == estimate_analysis(_dense3())


def test_estimate_analysis_upper_bound_and_past_63u_scoped_ring():
    """Count the states or table entries of the faster search, and a scope's purviews."""
    from pyphi.scope import CESScope

    # The states of 14 units are listed.
    ring14 = majority_ring_substrate(14)
    with pyphi.config.override(pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est14 = estimate_analysis(ring14, compute="sia")
    assert est14.system_solver == "upper_bound"
    assert "faster search (can miss the minimum)" in str(est14)
    assert est14.specified_state_evaluations == 2 * (1 << 14)

    # Those of 100 units can't be. The connections allow to find the specified ones.
    ring100 = majority_ring_substrate(100)
    scope = CESScope.up_to_order(3)
    with pyphi.config.override(pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est100 = estimate_analysis(ring100, compute="full", scope=scope)
    assert est100.system_solver == "upper_bound"
    assert est100.system_partition_seconds < 5
    assert est100.walk_capped is False
    assert est100.mechanisms == comb(100, 1) + comb(100, 2) + comb(100, 3)
    assert est100.purview_evaluations == 27_000
    assert est100.specified_state_evaluations == 6_204

    # Congruence uses the same elimination tables even without a MIP search.
    dists = estimate_analysis(
        ring100, compute="distinctions", scope=CESScope.up_to_order(1)
    )
    assert dists.system_solver is dists.system_partitions is None
    assert dists.specified_state_evaluations == est100.specified_state_evaluations


def test_high_treewidth_grid_exceeds_the_factored_search_limit():
    """A 12×12 grid exceeds the elimination budget despite its small factors."""
    from pyphi.scope import CESScope

    grid, _ = noisy_copy_grid(12)
    with pyphi.config.override(pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        sia = estimate_analysis(grid, compute="sia")
        distinctions = estimate_analysis(
            grid, compute="distinctions", scope=CESScope.up_to_order(2)
        )
    assert sia.system_solver == "upper_bound"
    assert sia.specified_state_evaluations == 2 * (1 << grid.size)
    assert distinctions.specified_state_evaluations == sia.specified_state_evaluations
    assert distinctions.walk_capped is False
    assert distinctions.mechanisms == comb(144, 1) + comb(144, 2)


@pytest.mark.parametrize("version", ["IIT_4_0_2026", "IIT_3_0"])
def test_a_system_that_is_not_strongly_connected_needs_no_search(version):
    """φₛ is zero because of the connections. A structure still needs the other steps."""
    n = 16
    copy = np.array([[0.9, 0.1], [0.2, 0.8]])
    chain = pyphi.Substrate.from_factors(
        [np.array([0.5, 0.5]), *[copy] * (n - 1)], [(), *((i,) for i in range(n - 1))]
    )
    phi = estimate_analysis(chain, compute="sia", formalism=version)
    assert phi.system_partitions == phi.estimated_seconds == 0
    assert phi.system_solver is None
    assert not phi.conditional_composition

    structure = estimate_analysis(chain, formalism=version)
    distinctions = estimate_analysis(
        chain, compute="all_distinctions", formalism=version
    )
    assert structure.system_partitions == 0
    assert structure.distinction_seconds == distinctions.distinction_seconds > 0
    states = None if version == "IIT_3_0" else 2 * 2**n
    assert structure.specified_state_evaluations == states


def test_inputs_in_common_take_most_of_the_search_for_the_specified_state():
    """The average of the effect repertoire over all states then takes long (Eq. 31)."""

    def seconds(n, k):
        parents = [tuple(sorted((i + d) % n for d in range(k))) for i in range(n)]
        ring = pyphi.Substrate.from_factors([counting_factor(k)] * n, parents)
        with pyphi.config.override(mip_search="UPPER_BOUND"):
            return estimate_analysis(ring, compute="sia").estimated_seconds

    assert seconds(20, 3) < 2
    assert 10 < seconds(20, 10) < seconds(20, 12)


def _random_inputs(n_units, n_inputs):
    """Units with the same number of inputs, chosen at random. Units 0 to 2 are a ring."""
    rng = np.random.default_rng(0)
    parents = []
    for i in range(n_units):
        own = [(i + 1) % 3] if i < 3 else []
        others = [u for u in range(n_units) if u not in own]
        chosen = rng.choice(others, n_inputs - len(own), replace=False)
        parents.append(tuple(sorted([*own, *map(int, chosen)])))
    table = rng.dirichlet((1, 1), size=(2,) * n_inputs)
    return pyphi.Substrate.from_factors([table] * n_units, parents=parents)


def test_the_average_over_the_other_units_is_part_of_the_estimate():
    """For causes, IIT 4.0 averages over their previous states (Eq. 4)."""

    def estimate(n_inputs, **kwargs):
        substrate = _random_inputs(30, n_inputs)
        return estimate_analysis(substrate, subset=(0, 1, 2), compute="sia", **kwargs)

    few, many = estimate(3), estimate(8)
    assert few.estimated_seconds < 0.1
    assert many.estimated_seconds > 1
    assert many.background_seconds == pytest.approx(many.estimated_seconds, rel=0.1)
    # IIT 3.0 holds the other units in their current states.
    assert estimate(8, formalism="IIT_3_0").background_seconds is None
    assert estimate_analysis(_dense3()).background_seconds == 0


def test_an_intractable_analysis_has_no_estimate(monkeypatch):
    """The estimate raises the same error as the analysis."""
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", 2**12)
    substrate = _random_inputs(30, 6)
    for function in (pyphi.analyze, estimate_analysis):
        with pytest.raises(IntractableCauseInversionError, match="more than 4,096 num"):
            function(substrate, (0,) * 30, subset=(0, 1, 2), compute="sia")
        function(substrate, (0,) * 30, subset=(0, 1, 2), formalism="IIT_3_0")


def test_estimates_grow_with_the_system_whatever_the_method():
    """They don't jump or fall where another method takes over."""
    from test.golden.perf_fixtures import noisy_ring

    seconds = []
    for n in (4, 6, 8, 9, 10, 12):
        est = estimate_analysis(noisy_ring(n, seed=0), compute="sia")
        assert est.system_solver == ("tabulated" if n < 8 else "searched")
        seconds.append(est.estimated_seconds)
    assert seconds == sorted(set(seconds))


def test_iit3_computes_the_distinctions_for_every_partition():
    with IIT_3_CONFIG:
        phi = estimate_analysis(_dense3(), compute="sia")
        structure = estimate_analysis(_dense3(), compute="full")
    assert phi.system_solver == structure.system_solver == "iit3"
    assert "IIT 3.0" in str(phi)
    # The 6 partitions change only a part of the distinctions.
    assert phi.system_partitions == 6
    assert 1 < phi.system_partition_seconds / structure.distinction_seconds < 6
    assert phi.system_partition_seconds == structure.system_partition_seconds


def test_iit3_cuts_cost_all_distinctions_whatever_the_scope():
    # A cut is compared by all distinctions of the system. A scope restricts only
    # those in the result.
    with IIT_3_CONFIG:
        full = estimate_analysis(_dense3(), compute="full")
        scoped = estimate_analysis(
            _dense3(), compute="full", scope=CESScope.up_to_order(1)
        )
    assert scoped.distinction_seconds < full.distinction_seconds
    assert scoped.system_partition_seconds == full.system_partition_seconds


@pytest.mark.parametrize("max_sources", [16, 3])
def test_workloads_of_the_mechanisms_add_up_to_the_estimate(max_sources, monkeypatch):
    """The workloads are counted one by one, and the estimate by the sizes of the pairs.

    A pair with more than 16 sources can't be searched and takes longer. A lower limit
    shows this in a small network.
    """
    from pyphi.cost import mechanism_workloads
    from pyphi.formalism.iit4 import _mechanism_mip

    monkeypatch.setattr(_mechanism_mip, "MAX_SOURCES", max_sources)
    monkeypatch.setattr(_mechanism_mip, "MAX_TABULATED_PARTITIONS", 0)
    # Two units with five inputs each. A cause can have more units here than an effect.
    two_targets = pyphi.Substrate.from_factors(
        [*[counting_factor(5)] * 2, *[[0.5, 0.5]] * 3], [range(5)] * 2 + [()] * 3
    )
    for sub in (
        examples.iit4_2023_fig6a_substrate(),
        examples.iit4_2023_fig6d_substrate(),
        two_targets,
    ):
        est = estimate_analysis(sub, compute="ces")
        wl = mechanism_workloads(sub)
        assert sum(w.seconds for w in wl.values()) == pytest.approx(
            est.distinction_seconds
        )


@pytest.mark.parametrize(("n_units", "solver"), [(12, "searched"), (13, "upper_bound")])
def test_mip_search_changes_only_the_estimate_for_a_large_system(n_units, solver):
    substrate, scope = dense_substrate(n_units), CESScope.up_to_order(1)
    exact = estimate_analysis(substrate, compute="full", scope=scope)
    with pyphi.config.override(mip_search="UPPER_BOUND"):
        bound = estimate_analysis(substrate, compute="full", scope=scope)
    assert exact.system_solver == "searched"
    assert bound.system_solver == solver
    assert bound.mechanism_solver == exact.mechanism_solver == "fast"
    assert bound.distinction_seconds == exact.distinction_seconds > 0


@pytest.mark.parametrize("n_inputs", [2, 4, 9])
def test_the_specified_state_needs_as_many_multiplications_as_estimated(
    n_inputs, monkeypatch
):
    """For the average of the effects over all states of the system."""
    from pyphi.core import _mean_product
    from pyphi.core.repertoire_algebra import unconstrained_forward_effect_repertoire

    n = 10
    rng = np.random.default_rng(n_inputs)
    parents = [rng.permutation(n)[:n_inputs].tolist() for _ in range(n)]
    on = rng.random((n, *(2,) * n_inputs))
    substrate = pyphi.Substrate.from_factors(
        [np.stack([1 - p, p], axis=-1) for p in on], parents
    )
    estimated = []
    count = _mean_product.multiplications
    monkeypatch.setattr(
        cost, "multiplications", lambda *a: estimated.append(count(*a)) or 0
    )
    single_units = CESScope.up_to_order(1)
    estimate_analysis(substrate, compute="distinctions", scope=single_units)

    monkeypatch.setattr(_mean_product, "MAX_COST", 0)
    system = pyphi.System(substrate, (0,) * n)
    with pytest.raises(ValueError, match=f"about {estimated[0]:,} multiplications"):
        unconstrained_forward_effect_repertoire(system, tuple(range(n)), tuple(range(n)))


def test_a_count_that_is_too_large_for_a_float_has_a_finite_time():
    estimate = estimate_analysis(majority_ring_substrate(400), compute="sia")
    assert estimate.system_partitions > 10**308
    assert math.isfinite(estimate.estimated_seconds)


def _random_network(n, k=2):
    """Every unit depends on every unit, with random probabilities."""
    rng = np.random.default_rng(n)
    return pyphi.Substrate(
        marginals=[rng.dirichlet(np.ones(k), size=(k,) * n) for _ in range(n)]
    )


@pytest.mark.slow
def test_estimated_times_agree_with_measured_ones():
    """For each method, and for networks of different sizes and connections.

    If a computation has become faster or slower, the prices in :mod:`pyphi.cost` have to
    be measured again.
    """
    from pyphi import cache
    from test.golden.perf_fixtures import noisy_ring

    one_by_one = {
        "mechanism_partition_scheme": "WEDGE_TRIPARTITION",
        "system_partition_scheme": "DIRECTED_BIPARTITION",
    }
    up_to_3 = CESScope.up_to_order(3)
    cases = {
        "4 units": (_random_network(4), None, None, {}),
        "6 units": (_random_network(6), None, None, {}),
        "3 ternary units": (_random_network(3, k=3), None, None, {}),
        "ring of 6": (noisy_ring(6, seed=0), None, None, {}),
        "ring of 10, small mechanisms": (noisy_ring(10, seed=0), None, up_to_3, {}),
        "partitions one by one": (_random_network(4), None, None, one_by_one),
        "IIT 3.0, 3 units": (_random_network(3), None, None, presets.iit3),
        "IIT 3.0, 4 units": (_random_network(4), None, None, presets.iit3),
        "φₛ of 5 units": (_random_network(5), "sia", None, {}),
        "φₛ of 8 units": (_random_network(8), "sia", None, {}),
        "φₛ of 11 units": (_random_network(11), "sia", None, {}),
        "φₛ of a ring of 14": (majority_ring_substrate(14), "sia", None, {}),
    }
    ratios = {}
    for name, (substrate, compute, scope, settings) in cases.items():
        with pyphi.config.override(settings, parallel=False):
            estimate = estimate_analysis(substrate, compute=compute, scope=scope)
            cache.clear_all()
            start = time.process_time()
            pyphi.analyze(substrate, (0,) * substrate.size, compute=compute, scope=scope)
            measured = time.process_time() - start
        ratios[name] = estimate.estimated_seconds / measured
    # Another computer can be several times as fast as the one that was measured, but
    # then for all of them. Other programs on it can double the time of a computation.
    typical = float(np.median(list(ratios.values())))
    assert 1 / 8 < typical < 8
    assert {k: r for k, r in ratios.items() if not 1 / 5 < r / typical < 5} == {}


def test_modular_sparse_unscoped_is_exact():
    """Disconnected modular substrates count unscoped purviews exactly past 2^n > limit."""
    # 6 isolated reciprocal pairs (12 units, 2^12 * 2^12 > 1e6).
    sub12 = pyphi.Substrate.from_factors(
        [counting_factor(1)] * 12,
        [(k ^ 1,) for k in range(12)],
    )
    est = estimate_analysis(sub12, compute="all_distinctions")
    assert est.walk_capped is False
    assert est.purview_evaluations == 24
    assert est.mechanism_partition_sweeps == 24


def test_estimate_analysis_grains_delegates_to_estimate_search():
    """estimate_analysis(..., grains=...) mirrors analyze(..., grains=...)."""
    from pyphi.macro.estimate import SearchEstimate
    from pyphi.macro.estimate import estimate_search
    from pyphi.macro.search import SearchBounds

    sub = examples.basic_substrate()
    bounds = SearchBounds(max_depth=0)
    est = estimate_analysis(sub, (1, 0, 0), grains=bounds)
    assert isinstance(est, SearchEstimate)
    assert est == estimate_search(sub, bounds=bounds)
    assert estimate_analysis(sub, grains=True) == estimate_search(sub)
    # The states are those that analyze accepts, which can be more than it needs.
    history = [(1, 0, 0), (0, 0, 1)]
    assert estimate_analysis(sub, history, grains=bounds) == est

    assert estimate_analysis(sub, subset=(0, 1), grains=True) == estimate_search(
        sub, subset=(0, 1)
    )
    assert estimate_analysis(sub, subset=("B", "A"), grains=bounds) == estimate_search(
        sub, subset=(0, 1), bounds=bounds
    )
    assert estimate_analysis(sub, subset=(0, 1, 2), grains=True) == estimate_search(sub)
    with pytest.raises(ValueError, match="grains cannot be combined with compute"):
        estimate_analysis(sub, compute="sia", grains=True)
    with pytest.raises(ValueError, match="grains cannot be combined with scope"):
        estimate_analysis(sub, scope=pyphi.CESScope.up_to_order(1), grains=True)
    with pytest.raises(ValueError, match="SearchBounds"):
        estimate_analysis(sub, grains="bad")


def test_full_analysis_estimate_reports_none_like_its_argument():
    substrate = examples.basic_substrate()
    estimate = pyphi.estimate_analysis(substrate, (1, 0, 0))
    assert estimate.compute is None
    again = pyphi.estimate_analysis(substrate, (1, 0, 0), compute=estimate.compute)
    assert again == estimate
    assert pyphi.estimate_analysis(substrate, compute="sia").compute == "sia"
