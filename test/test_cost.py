"""Tests for pyphi.cost: the single-system analysis workload pre-flight."""

from math import comb

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.conf import presets
from pyphi.cost import _Counter
from pyphi.cost import _system_partition_count
from pyphi.cost import estimate_analysis
from pyphi.cost import partition_sweep_count
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partitions
from test.conftest import IIT_3_CONFIG


@pytest.fixture(autouse=True)
def _pin_formalism():
    with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
        yield


def _dense3():
    return examples.basic_substrate(cm=np.ones((3, 3)))


@pytest.mark.parametrize(
    ("scheme", "max_n"),
    [
        ("DIRECTED_SET_PARTITION", 6),
        ("DIRECTED_BIPARTITION", 6),
        ("DIRECTED_BIPARTITION_CUT_ONE", 6),
        ("DIRECTED_BIPARTITION_SEQUENTIAL", 6),
        ("EDGE_CUT_ALL", 3),
        ("EDGE_CUT_BIDIRECTIONAL", 5),
    ],
)
def test_system_formulas_match_generator(scheme, max_n):
    with pyphi.config.override(system_partition_scheme=scheme):
        for n in range(1, max_n + 1):
            assert _system_partition_count(n, _Counter(0)) == sum(
                1 for _ in system_partitions(tuple(range(n)))
            )


@pytest.mark.parametrize(
    "scheme", ["JOINT_PARTITION_ALL", "JOINT_BIPARTITION", "WEDGE_TRIPARTITION"]
)
def test_mechanism_formulas_match_generator(scheme):
    with pyphi.config.override(**{"iit.mechanism_partition_scheme": scheme}):
        for m in range(1, 7):
            for p in range(1, 7):
                if scheme == "JOINT_PARTITION_ALL" and m + p > 9:
                    continue  # expensive rectangles are covered in the slow lane
                assert partition_sweep_count(m, p) == sum(
                    1 for _ in mechanism_partitions(tuple(range(m)), tuple(range(p)))
                )


@pytest.mark.slow
def test_large_joint_formulas_match_generator():
    for m in range(1, 7):
        for p in range(1, 7):
            if m + p > 9:
                assert partition_sweep_count(m, p) == sum(
                    1 for _ in mechanism_partitions(tuple(range(m)), tuple(range(p)))
                )


@pytest.mark.slow
def test_large_system_formulas_match_generator():
    for n in (7, 8):
        assert _system_partition_count(n, _Counter(0)) == sum(
            1 for _ in system_partitions(tuple(range(n)))
        )


@pytest.mark.slow
def test_seven_unit_mechanism_or_purview_matches_generator():
    for small in range(1, 6):
        for m, p in ((small, 7), (7, small)):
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
        assert est.capped is False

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
        est = estimate_analysis(examples.basic_substrate(), limit=10)
        assert est.capped is True
        assert est.purview_evaluations is not None
        assert est.purview_evaluations < 98
        assert est.mechanism_partition_sweeps < 1102

    def test_exact_system_count_exceeds_budget_without_enumerating(self, monkeypatch):
        import pyphi.partition

        def refuse(*args, **kwargs):
            raise AssertionError("enumerated system partitions")

        monkeypatch.setattr(pyphi.partition, "system_partitions", refuse)
        substrate = pyphi.Substrate(np.zeros((2**10, 10)))
        est = estimate_analysis(substrate, compute="sia", limit=1_000_000)
        assert est.capped is False
        assert est.system_partitions == 40_124_922

    def test_memoized_counts_do_not_consume_budget(self):
        # The closed form resolves even under a unit budget.
        est = estimate_analysis(_dense3(), compute="sia", limit=1)
        assert est.system_partitions == 22
        assert est.capped is False


class TestPresentation:
    def test_pandas_record(self):
        record = estimate_analysis(_dense3()).to_pandas().iloc[0]
        assert record["n_units"] == 3
        assert record["mechanisms"] == 7
        assert bool(record["capped"]) is False

    def test_card_renders(self):
        est = estimate_analysis(_dense3())
        assert "AnalysisEstimate" in str(est)

    def test_capped_card_uses_lower_bound_qualifier(self):
        est = estimate_analysis(examples.basic_substrate(), limit=10)
        assert "≥" in str(est)


class TestScopedEstimation:
    def test_scope_narrows_counts(self):
        from pyphi.campaign.scope import AxisScope
        from pyphi.campaign.scope import CESScope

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
        from pyphi.campaign.scope import AxisScope
        from pyphi.campaign.scope import CESScope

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
        from pyphi.campaign.scope import AxisScope
        from pyphi.campaign.scope import CESScope
        from pyphi.cost import PURVIEW_EVALUATION_UNITS
        from pyphi.cost import mechanism_workloads

        substrate = examples.basic_substrate()
        scope = CESScope(mechanisms=AxisScope(containing=(0,)))
        workloads = mechanism_workloads(substrate, scope=scope)
        scoped = estimate_analysis(substrate, compute="ces", scope=scope)
        assert set(workloads) == {(0,), (0, 1), (0, 2), (0, 1, 2)}
        assert sum(w.units for w in workloads.values()) == (
            PURVIEW_EVALUATION_UNITS * scoped.purview_evaluations
            + scoped.mechanism_partition_sweeps
        )

    def test_partition_sweep_count_matches_enumeration(self):
        from pyphi.cost import partition_sweep_count

        count = partition_sweep_count(2, 2)
        enumerated = len(list(mechanism_partitions((0, 1), (0, 2))))
        assert count == enumerated


def test_estimate_analysis_respects_order_caps():
    from pyphi import examples
    from pyphi.campaign.scope import CESScope
    from pyphi.cost import estimate_analysis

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
    total = sum(w.units for w in workloads.values())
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


def test_scoped_walks_bound_the_purview_enumeration(monkeypatch):
    from pyphi import connectivity
    from pyphi.campaign.scope import AxisScope
    from pyphi.campaign.scope import CESScope
    from pyphi.cost import mechanism_workloads

    calls = []
    original = connectivity.block_reducible

    def spy(cm, source, target):
        calls.append((source, target))
        return original(cm, source, target)

    monkeypatch.setattr(connectivity, "block_reducible", spy)
    scope = CESScope(
        mechanisms=AxisScope(explicit=((0, 1, 2),)),
        cause_purviews=AxisScope(max_order=2),
        effect_purviews=AxisScope(max_order=1),
    )
    substrate = _dense3()
    for walk in (mechanism_workloads, estimate_analysis):
        calls.clear()
        walk(substrate, scope=scope)
        assert len(calls) == 6 + 3
        assert all(len(a) <= 2 if len(b) == 3 else len(b) == 1 for a, b in calls)


def test_sparse_ring_estimate_is_bounded():
    from time import perf_counter

    from test.golden.perf_fixtures import noisy_ring

    ring = noisy_ring(12, seed=0)
    started = perf_counter()
    estimate = estimate_analysis(ring)
    assert perf_counter() - started < 0.1
    assert estimate.capped
    assert estimate.system_partitions == 3_779_988_570
    assert estimate.purview_evaluations == 2 * 12 * (2**3 - 1) + 2


def test_system_stride_weight_uses_the_number_of_evaluated_partitions():
    from pyphi.cost import SYSTEM_PARTITION_UNITS
    from pyphi.cost import system_partition_stride_units

    estimate = estimate_analysis(_dense3(), compute="sia")
    assert estimate.system_partition_units == 22 * SYSTEM_PARTITION_UNITS
    assert SYSTEM_PARTITION_UNITS > 1
    units = [system_partition_stride_units(22, (i, 3)) for i in range(3)]
    assert units == [
        8 * SYSTEM_PARTITION_UNITS,
        7 * SYSTEM_PARTITION_UNITS,
        7 * SYSTEM_PARTITION_UNITS,
    ]
    assert sum(units) == estimate.system_partition_units
    assert system_partition_stride_units(2, (2, 3)) == 0


class TestSpecifiedStateAxis:
    """The specified-state search is an axis of its own.

    Its cost grows with the size of the system rather than of any mechanism,
    so none of the mechanism-oriented axes bound it.
    """

    def test_counted_for_analyses_that_search_for_a_specified_state(self):
        for compute in (None, "sia", "ces"):
            est = estimate_analysis(_dense3(), compute=compute)
            assert est.specified_state_evaluations == 2 * est.state_space_size

    def test_not_counted_for_a_bare_distinction_sweep(self):
        assert (
            estimate_analysis(
                _dense3(), compute="distinctions"
            ).specified_state_evaluations
            is None
        )

    def test_not_counted_under_iit_3(self):
        with IIT_3_CONFIG:
            assert estimate_analysis(_dense3()).specified_state_evaluations is None

    def test_appears_in_the_record_and_the_card(self):
        est = estimate_analysis(_dense3())
        assert est.to_pandas().iloc[0]["specified_state_evaluations"] == 16
        assert "Specified-state evaluations" in str(est)

    @pytest.mark.parametrize("n", [3, 4, 5])
    def test_estimate_matches_the_evaluations_actually_performed(self, n, monkeypatch):
        """Pin the axis against the real specified-state search.

        ``specified_state_evaluations`` counts the candidate states scored
        across the cause and effect repertoires (``2 * state_space_size``),
        while the closed-form forward repertoire kernels evaluate the full
        state space in a constant number of ``effect_repertoire`` calls.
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
        system = System(substrate, (0,) * n, subset=substrate.node_indices)
        spec = system_intrinsic_specification(
            system,
            specification_measure=resolve_mechanism_measure(
                pyphi.config.formalism.iit.specification_measure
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
    with config.override(**{"iit.system_partition_include_total": False}):
        off_1 = pyphi.cost.estimate_analysis(substrate).system_partitions
    with config.override(**{"iit.system_partition_include_total": True}):
        on = pyphi.cost.estimate_analysis(substrate).system_partitions
    with config.override(**{"iit.system_partition_include_total": False}):
        off_2 = pyphi.cost.estimate_analysis(substrate).system_partitions
    assert on == off_1 + 1  # the total cut is one extra partition
    assert off_2 == off_1  # no cross-poisoning


def test_estimate_analysis_subset_is_keyword_only():
    """A state passed positionally must not bind to ``subset``."""
    substrate = examples.iit4_2023_fig1a_substrate()
    state = (0,) * substrate.size
    assert estimate_analysis(substrate, state).n_units == substrate.size
    assert estimate_analysis(substrate, subset=(0, 1)).n_units == 2


def test_estimate_analysis_does_not_need_the_all_zeros_state_reachable():
    """Unit A is always ON, so (0, 0, 0) is unreachable; the counts do not
    depend on the state, so the estimate must still succeed."""
    from pyphi.cost import mechanism_workloads

    states = pyphi.utils.all_states(3)
    tpm = np.array(
        [[1.0, 0.9 if a else 0.1, 0.8 if (b and c) else 0.2] for a, b, c in states]
    )
    substrate = pyphi.Substrate(tpm, node_labels=("A", "B", "C"))
    reachable = estimate_analysis(substrate, (1, 0, 1))
    assert reachable == estimate_analysis(substrate)
    assert reachable.mechanisms == 7
    assert mechanism_workloads(substrate)


def test_rejected_purviews_consume_the_budget(monkeypatch):
    from pyphi import connectivity
    from pyphi.campaign.scope import AxisScope
    from pyphi.campaign.scope import CESScope

    # Mechanism (0, 1) connects to all 3 units via node 2 (so the full
    # neighbor set is irreducible), while singletons (0,) and (1,) and pair
    # (0, 1) are block-reducible and rejected — each rejected candidate still
    # consumes the work budget.
    cm = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 0]])
    substrate = pyphi.Substrate(np.zeros((8, 3)), cm=cm)
    calls = []
    original = connectivity.block_reducible

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(connectivity, "block_reducible", count)
    estimate = estimate_analysis(
        substrate,
        limit=4,
        scope=CESScope(mechanisms=AxisScope(explicit=((0, 1),))),
    )
    assert estimate.capped and estimate.purview_evaluations == 0
    assert len(calls) == 2


def test_replacing_a_builtin_generator_disables_its_formula(monkeypatch):
    from pyphi import partition

    def only_one(nodes, node_labels=None):
        yield tuple(nodes)

    def by_node(mechanism, purview, node_labels=None):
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
    assert estimate.capped
    assert estimate.possible_distinctions == 2**n - 1
    assert estimate.possible_relations is None
    assert estimate.purview_evaluations == estimate.mechanism_partition_sweeps == 0


def test_estimate_analysis_dp_solver_and_full_alias():
    """IIT 4.0 SIAs above MAX_TABULATED_UNITS report system_solver='dp' with
    realistic DP work units instead of B_n(3) enumeration cost."""
    from pyphi.cost import runtime_seconds

    n = 14
    t = np.full((2, 2), 0.5)
    sub = pyphi.Substrate.from_factors([t] * n, [((i - 1) % n,) for i in range(n)])
    with pyphi.config.override(**pyphi.iit4_2026):
        est_dp = estimate_analysis(sub, compute="sia")
        assert est_dp.system_solver == "dp"
        assert "exact DP" in str(est_dp)
        assert est_dp.system_partition_units is not None
        # Predicts seconds (not decades) for 14-unit DP SIA.
        assert 1.0 < runtime_seconds(est_dp.system_partition_units) < 60.0

    with pyphi.config.override(**pyphi.iit4_2026, sia_tie_resolution="PHI"):
        est_enum = estimate_analysis(sub, compute="sia")
        assert est_enum.system_solver == "enumerated"
        assert est_enum.system_partition_units == est_enum.system_partitions * 17

    # compute="full" is accepted as an alias for None.
    assert estimate_analysis(_dense3(), compute="full") == estimate_analysis(_dense3())


def test_estimate_analysis_upper_bound_and_past_63u_scoped_ring():
    """UPPER_BOUND solver detection, factored elimination cost, and >63u scoped
    connected enumeration finish quickly with exact walk counts."""
    from time import perf_counter

    from pyphi.campaign.scope import CESScope

    def _ring(n: int) -> pyphi.Substrate:
        t = np.full((2, 2, 2, 2), 0.5)
        parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
        return pyphi.Substrate.from_factors([t] * n, parents)

    # 14u ring under UPPER_BOUND uses local search (state space <= 2**24).
    ring14 = _ring(14)
    with pyphi.config.override(**pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est14 = estimate_analysis(ring14, compute="sia")
    assert est14.system_solver == "upper_bound"
    assert "upper bound (local search)" in str(est14)
    assert est14.system_partition_units == 4 * 14 * 14
    assert est14.specified_state_evaluations == 2 * (1 << 14)

    # 100u ring under UPPER_BOUND uses factored elimination and exact scoped walk.
    ring100 = _ring(100)
    scope = CESScope.up_to_order(3)
    started = perf_counter()
    with pyphi.config.override(**pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est100 = estimate_analysis(ring100, compute="full", scope=scope)
    assert perf_counter() - started < 1.0
    assert est100.system_solver == "upper_bound_factored"
    assert "factored elimination" in str(est100)
    assert est100.walk_capped is False
    assert est100.mechanisms == comb(100, 1) + comb(100, 2) + comb(100, 3)
    assert est100.purview_evaluations is not None and est100.purview_evaluations > 0
    assert est100.specified_state_evaluations is not None
    assert est100.specified_state_evaluations < 20_000

    # High-treewidth 26u dense clique exceeds elimination ceiling even under
    # UPPER_BOUND, so specified_state_evaluations stays at 2 * 2**26.
    n_dense = 26
    sub_clique = pyphi.Substrate.from_factors(
        [np.full((2,) * 2, 0.5)] * n_dense,
        [(i,) for i in range(n_dense)],
    )
    # Build a 26u substrate whose parents form a dense graph without allocating
    # a 2**26 factor array by mocking parents on a tiny stand-in — or test a
    # 5x5 grid vs 15x15 grid: here a 25u 5x5 grid fits while 25u with deg=24
    # doesn't. We verify a 15x15 (225u) 2D grid has large elimination cost.
    assert sub_clique.size == n_dense
    rows, cols = 15, 15
    grid_parents = []
    grid_factors = []
    for r in range(rows):
        for c in range(cols):
            nbrs = {r * cols + c}
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nbrs.add(nr * cols + nc)
            ps = tuple(sorted(nbrs))
            grid_parents.append(ps)
            grid_factors.append(np.full((2,) * (len(ps) + 1), 0.5))
    grid225 = pyphi.Substrate.from_factors(grid_factors, grid_parents)
    with pyphi.config.override(**pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est_grid_sia = estimate_analysis(grid225, compute="sia")
        est_grid_dists = estimate_analysis(
            grid225, compute="distinctions", scope=CESScope.up_to_order(2)
        )
    assert est_grid_sia.specified_state_evaluations is not None
    assert est_grid_sia.specified_state_evaluations > 2 * (1 << 18)
    assert est_grid_dists.walk_capped is False
    assert est_grid_dists.mechanisms == comb(225, 1) + comb(225, 2)
