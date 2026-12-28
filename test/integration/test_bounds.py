"""Tests for pyphi.formalism.iit4.bounds (Zaeemzadeh & Tononi 2024).

Validation batteries per the design spec:
(a) independent recomputation of the formulas (brute force, linprog);
(b) property tests against the real pipeline = domain-whitelist evidence;
(d) Bound III end-to-end measure parity via the construction TPM.
Battery (c), reference goldens, lives in test_bounds_reference_golden.py.
"""

import dataclasses
import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
import scipy.optimize
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.examples import EXAMPLES
from pyphi.exceptions import StateUnreachableError
from pyphi.formalism import iit4 as new_big_phi
from pyphi.formalism.iit4 import bounds
from pyphi.macro import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.relations import AnalyticalRelations
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.utils import all_states
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import small_system


class TestUpperBound:
    def test_float_protocol(self):
        bound = bounds.UpperBound(
            value=6, certified=True, assumptions=("binary units",), citation="Eq 6"
        )
        assert float(bound) == 6.0
        assert isinstance(float(bound), float)

    def test_float_conversion_rounds_an_exact_ceiling_up(self):
        with config.override(**presets.iit4_2026):
            integer = bounds.sum_phi_relations_upper_bound(6, bound="I")
            general = bounds.sum_phi_relations_upper_bound(2, bound="GENERAL")
        for bound, exact in [(integer, integer.value), (general, Fraction(88, 3))]:
            assert math.nextafter(float(bound), -math.inf) < exact <= float(bound)

    def test_frozen(self):
        bound = bounds.UpperBound(
            value=6, certified=True, assumptions=(), citation="Eq 6"
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            bound.value = 7  # pyright: ignore[reportAttributeAccessIssue]

    def test_integral_values_stay_int(self):
        bound = bounds.UpperBound(
            value=6, certified=True, assumptions=(), citation="Eq 6"
        )
        assert isinstance(bound.value, int)


class TestCounts:
    @pytest.mark.parametrize("n,expected", [(1, 1), (2, 3), (3, 7), (10, 1023)])
    def test_number_of_possible_distinctions(self, n, expected):
        assert bounds.number_of_possible_distinctions(n) == expected

    def test_number_of_possible_distinctions_of_order(self):
        assert bounds.number_of_possible_distinctions_of_order(4, 2) == 6
        total = sum(
            bounds.number_of_possible_distinctions_of_order(4, k) for k in range(1, 5)
        )
        assert total == bounds.number_of_possible_distinctions(4)

    @pytest.mark.parametrize("n,expected", [(1, 1), (2, 7), (3, 127)])
    def test_number_of_possible_relations(self, n, expected):
        # 2 ** (2 ** n - 1) - 1: nonempty subsets of candidate distinctions.
        assert bounds.number_of_possible_relations(n) == expected

    def test_numpy_sizes_use_unbounded_integer_arithmetic(self):
        n = np.int64(7)
        assert bounds.number_of_possible_relations(n) == (1 << 127) - 1
        faces = bounds.number_of_possible_relation_faces_with_unique_purviews_of_order
        assert faces(n, np.int64(1)) == faces(7, 1)
        with config.override(**presets.iit4_2026):
            assert bounds.report(n=n) == bounds.report(n=7)

    def test_numpy_size_does_not_wrap_distinction_count(self):
        assert bounds.number_of_possible_distinctions(np.int64(70)) == (1 << 70) - 1

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError, match="positive"):
            bounds.number_of_possible_distinctions(0)
        with pytest.raises(ValueError, match="order"):
            bounds.number_of_possible_distinctions_of_order(3, 4)

    @staticmethod
    def _brute_force_face_counts(n):
        """Enumerate size->count of purview-slot subsets by exact overlap.

        Slots: every nonempty subset of units appears as exactly one cause
        purview and one effect purview (unique purviews). A candidate
        relation face is a subset of at least two slots with nonempty
        common overlap.
        """
        subsets = [
            frozenset(combo)
            for r in range(1, n + 1)
            for combo in itertools.combinations(range(n), r)
        ]
        slots = [*subsets, *subsets]  # cause slot + effect slot per purview
        counts = {}
        for r in range(2, len(slots) + 1):
            for combo in itertools.combinations(range(len(slots)), r):
                overlap = frozenset.intersection(*(slots[i] for i in combo))
                if overlap:
                    counts[len(overlap)] = counts.get(len(overlap), 0) + 1
        return counts

    @pytest.mark.parametrize("n", [2, 3])
    def test_relation_faces_with_unique_purviews_match_brute_force(self, n):
        expected = self._brute_force_face_counts(n)
        for k in range(1, n + 1):
            actual = (
                bounds.number_of_possible_relation_faces_with_unique_purviews_of_order(
                    n, k
                )
            )
            assert actual == expected.get(k, 0), f"n={n}, k={k}"
        assert bounds.number_of_possible_relation_faces_with_unique_purviews(n) == sum(
            expected.values()
        )

    def test_relation_faces_hand_values_n2(self):
        assert (
            bounds.number_of_possible_relation_faces_with_unique_purviews_of_order(2, 1)
            == 20
        )
        assert (
            bounds.number_of_possible_relation_faces_with_unique_purviews_of_order(2, 2)
            == 1
        )


class TestDomainGuard:
    def test_default_config_is_in_domain(self):
        # Default: IIT_4_0_2023 + GENERALIZED_INTRINSIC_DIFFERENCE.
        bound = bounds.distinction_phi_upper_bound((0, 1), (0, 1, 2))
        assert bound.value == 6

    def test_iit3_raises(self):
        with (
            config.override(**presets.iit3),
            pytest.raises(ValueError, match="Zaeemzadeh"),
        ):
            bounds.distinction_phi_upper_bound((0,), (0,))

    def test_unsupported_mechanism_measure_raises(self):
        # validate_config=False: deliberately set an off-formalism measure to
        # exercise the bounds-domain guard (configuration checks would otherwise reject it).
        with (
            config.override(mechanism_phi_measure="EMD", validate_config=False),
            pytest.raises(ValueError, match="EMD"),
        ):
            bounds.distinction_phi_upper_bound((0,), (0,))

    def test_system_guard_checks_partition_scheme(self):
        with (
            config.override(system_partition_scheme="DIRECTED_BIPARTITION"),
            pytest.raises(ValueError, match="partition scheme"),
        ):
            bounds.system_phi_upper_bound(3)

    def test_counts_are_measure_free(self):
        with config.override(**presets.iit3):
            assert bounds.number_of_possible_distinctions(3) == 7


class TestObjectBounds:
    def test_distinction_phi_upper_bound(self):
        bound = bounds.distinction_phi_upper_bound((0, 1), (1, 2, 3))
        assert bound.value == 6
        assert bound.certified
        assert bound.citation == "Theorem 1"
        assert "binary units" in bound.assumptions

    def test_distinction_phi_upper_bound_empty_raises(self):
        with pytest.raises(ValueError, match="nonempty"):
            bounds.distinction_phi_upper_bound((), (0,))
        with pytest.raises(ValueError, match="nonempty"):
            bounds.distinction_phi_upper_bound((0,), ())

    def test_partition_phi_upper_bound(self):
        # Bipartition of a 2-mechanism over itself severs 2 connections.
        partition = JointPartition(Part((0,), (0,)), Part((1,), (1,)))
        bound = bounds.partition_phi_upper_bound(partition)
        assert bound.value == partition.num_connections_cut() == 2
        assert bound.certified
        assert bound.citation == "Lemma 2"

    def test_relation_phi_upper_bound(self):
        bound = bounds.relation_phi_upper_bound([0.5, 2.0, 1.25])
        assert bound.value == 0.5
        assert bound.certified

    def test_relation_phi_upper_bound_empty_raises(self):
        with pytest.raises(ValueError, match="nonempty"):
            bounds.relation_phi_upper_bound([])

    def test_system_phi_upper_bound(self):
        bound = bounds.system_phi_upper_bound(4)
        assert bound.value == 12
        assert bound.certified
        assert bound.citation == "Table 2"
        assert any("self-connections" in a for a in bound.assumptions)


class TestSumPhiDistinctions:
    @pytest.mark.parametrize("n", range(1, 13))
    def test_bound_i_matches_brute_force(self, n):
        # Eq 6: every mechanism at phi = |M| * n (purview = whole system).
        brute = sum(
            len(mechanism) * n
            for r in range(1, n + 1)
            for mechanism in itertools.combinations(range(n), r)
        )
        bound = bounds.sum_phi_distinctions_upper_bound(n, bound="I")
        assert bound.value == brute == n * n * 2 ** (n - 1)
        assert bound.certified
        assert bound.citation == "Eq 6"
        assert isinstance(bound.value, int)

    @pytest.mark.parametrize("n", range(1, 13))
    def test_bound_ii_matches_brute_force(self, n):
        # Eq 7: every mechanism at phi = |M| ** 2 (purview = mechanism).
        brute = sum(
            len(mechanism) ** 2
            for r in range(1, n + 1)
            for mechanism in itertools.combinations(range(n), r)
        )
        bound = bounds.sum_phi_distinctions_upper_bound(n, bound="II")
        assert bound.value == brute == n * (n + 1) * 2**n // 4
        assert not bound.certified
        assert any("unique purviews" in a for a in bound.assumptions)
        assert bound.citation == "Eq 7"

    def test_phi_e_star_endpoints(self):
        # K = 1: a single self-copy unit; severing the self-connection
        # halves the probability: phi = 1. K = N: complete partition fully
        # marginalizes every unit: phi = N ** 2.
        for n in range(1, 8):
            assert bounds._phi_e_star(n, 1) == pytest.approx(1.0)
            assert bounds._phi_e_star(n, n) == pytest.approx(float(n * n))

    def test_phi_e_star_hand_value(self):
        # N=3, K=2: MIP is the non-self-cutting bipartition;
        # phi = -2 * log2(3/4). Verified against the 2.0 pipeline.
        assert bounds._phi_e_star(3, 2) == pytest.approx(0.8300749985576875, abs=1e-12)

    def test_phi_e_star_below_theorem_1(self):
        # Theorem 3: for 1 < K < N the construction cannot achieve K ** 2.
        for n in range(3, 9):
            for k in range(2, n):
                assert bounds._phi_e_star(n, k) < k * k

    def test_bound_iii_hand_values(self):
        assert bounds.sum_phi_distinctions_upper_bound(2, bound="III").value == (
            pytest.approx(6.0)
        )
        assert bounds.sum_phi_distinctions_upper_bound(3, bound="III").value == (
            pytest.approx(12 + 3 * 0.8300749985576875)
        )

    def test_bound_iii_certificate(self):
        bound = bounds.sum_phi_distinctions_upper_bound(4, bound="III")
        assert not bound.certified
        assert any("can exceed this profile" in a for a in bound.assumptions)
        assert bound.citation == "Sec 2.1.3"

    @pytest.mark.parametrize("n", range(2, 9))
    def test_bound_ordering(self, n):
        # Fig 3: Bound III <= Bound II <= Bound I (equality at n = 2).
        bound_i = float(bounds.sum_phi_distinctions_upper_bound(n, bound="I"))
        bound_ii = float(bounds.sum_phi_distinctions_upper_bound(n, bound="II"))
        bound_iii = float(bounds.sum_phi_distinctions_upper_bound(n, bound="III"))
        assert bound_iii <= bound_ii + 1e-9
        assert bound_ii <= bound_i

    def test_invalid_bound_id_raises(self):
        with pytest.raises(ValueError, match="bound"):
            bounds.sum_phi_distinctions_upper_bound(3, bound="IV")


def _naive_subset_min_sum(values):
    """Brute force: sum of the minimum over all subsets of size >= 2."""
    values = list(values)
    total = 0.0
    for r in range(2, len(values) + 1):
        for combo in itertools.combinations(range(len(values)), r):
            total += min(values[i] for i in combo)
    return total


def _weighted_sorted_sum(values):
    """Eq 11 inner sum, expanded: ascending sort, i-th smallest element
    (0-based) is the minimum of 2**(R - 1 - i) - 1 subsets."""
    values = sorted(values)
    count = len(values)
    return sum(v * (2 ** (count - 1 - i) - 1) for i, v in enumerate(values))


def _table3_bound_i_nonself(n):
    """Verbatim Table 3 Bound I sum-of-relation-phi formula (no self term)."""
    total = 0
    for k in range(1, n + 1):
        exponent = sum(math.comb(n, i) for i in range(k, n + 1))
        group = math.comb(n, k)
        total += k * (2**exponent - 2 ** (exponent - group) - group)
    return n * total


def _table3_bound_ii_nonself(n):
    """Verbatim Table 3 Bound II sum-of-relation-phi formula (no self term)."""
    total = 0
    for k in range(1, n + 1):
        exponent = sum(math.comb(n - 1, i) for i in range(k - 1, n))
        group = math.comb(n - 1, k - 1)
        total += k * (2**exponent - 2 ** (exponent - group) - group)
    return n * total


class TestByOrder:
    """Use explicit random walks and subsets as an independent reference."""

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 9, 10, 11])
    def test_order_means_and_subset_weights(self, n):
        means = []
        for k in range(1, n + 1):
            free = n - k + 1
            walks = itertools.product((-1, 1), repeat=free)
            distance = sum(abs(sum(walk)) for walk in walks)
            mean = Fraction(n * k * distance, free * 2**free)
            means.extend([mean] * math.comb(n, k))

        distinctions = sum(means)
        relations = distinctions + _weighted_sorted_sum(means)
        if n <= 4:
            assert relations == distinctions + _naive_subset_min_sum(means)

        with config.override(**presets.iit4_2026):
            for compute, exact in (
                (bounds.sum_phi_distinctions_upper_bound, distinctions),
                (bounds.sum_phi_relations_upper_bound, relations),
                (bounds.big_phi_upper_bound, distinctions + relations),
            ):
                bound = compute(n, "BY_ORDER")
                assert bound.certified
                assert exact <= bound.value <= math.ceil(exact)
                assert math.nextafter(float(bound), -math.inf) < exact <= float(bound)
                if n > 1:
                    assert bound.value < compute(n, "I").value

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 9, 10, 11])
    def test_joint_effect_ceilings(self, n):
        # Enclose 1/e by adjacent alternating sums, independently of the
        # reciprocal used in the implementation. Apply the minimum per order.
        low = sum(Fraction((-1) ** j, math.factorial(j)) for j in range(30))
        high = low + Fraction(1, math.factorial(30))
        lower = upper = Fraction()
        levels = []
        for k in range(1, n + 1):
            count = math.comb(n, k)
            free = n - k + 1
            h = free // 2
            walk = Fraction(n * k * math.comb(2 * h, h), 4**h)
            level = Fraction(n * k, free)
            lower += count * min(walk, level + k * low)
            upper += count * min(walk, level + k * high)
            levels.extend([level] * count)

        total = sum(levels)
        relations = total + _weighted_sorted_sum(levels)
        with config.override(**presets.iit4_2026):
            for compute, lo, hi in (
                (bounds.sum_phi_distinctions_upper_bound, lower, upper),
                (bounds.sum_phi_relations_upper_bound, relations, relations),
                (bounds.big_phi_upper_bound, total + relations, total + relations),
            ):
                bound = compute(n, "JOINT")
                assert bound.certified
                assert hi <= bound.value <= math.ceil(lo)
                assert math.nextafter(float(bound), -math.inf) < lo <= float(bound)
                by_order = compute(n, "BY_ORDER").value
                if n >= 3:
                    assert bound.value < by_order
                else:
                    assert bound.value == by_order

    @pytest.mark.parametrize("inputs", [1, 2, 3, 4])
    def test_the_inequality_for_one_output(self, inputs):
        """For every Boolean function, the sum of max(0, t) over its inputs is at most 1."""
        signs = np.array(list(itertools.product((-1, 1), repeat=inputs)))
        rows = len(signs)
        # Every output that is not constant, as the states in which it is ON.
        on = (np.arange(1, 2**rows - 1)[:, None] >> np.arange(rows)) & 1
        q = on.mean(axis=1, keepdims=True)
        p = q + on @ signs / rows
        with np.errstate(divide="ignore"):
            terms = [
                np.log2(after / before) + np.log(after)
                for before, after in ((q, p), (1 - q, 1 - p))
            ]
        total = np.maximum(0, np.maximum(*terms)).sum(axis=1)
        assert total.max() == 1
        # An output that copies or negates one input.
        assert np.count_nonzero(total == 1) == 2 * inputs

    def test_the_estimate_for_two_or_more_inputs(self):
        """The inequality for any number of inputs, as in the derivation of JOINT."""
        c = 1 + math.log(2)
        rest = np.linspace(1e-5, 0.5, 5000)
        u = 1 - rest
        g = np.maximum(0, c * np.log2(2 * rest) + np.log2(u / rest))

        def estimate(d, mean):
            return d * (c * np.log2(u + mean) - np.log2(u) + g)

        for d in range(2, 17):
            # h is 1 for the largest values of the sum of d signs.
            left, moment = rest, 0
            for minus in range(d + 1):
                part = np.minimum(math.comb(d, minus) / 2**d, left)
                left, moment = left - part, moment + part * (d - 2 * minus)
            assert estimate(d, moment / d).max() < 0.9
        for d in (17, 100, 10_000, 1_000_000):
            values = estimate(d, np.sqrt(rest / (2 * d)))
            assert values[u >= 0.75].max() < 0.96
            assert values[u < 0.75].max() < 0

    def test_joint_large_distinction_sum(self, monkeypatch):
        def unexpected_relations(*args, **kwargs):
            pytest.fail("The relation count at 77 units is too large to construct")

        monkeypatch.setattr(bounds, "_order_relations", unexpected_relations)
        with config.override(**presets.iit4_2023):
            value = bounds.sum_phi_distinctions_upper_bound(77, "JOINT").value
        # The degree-24 rational bound crosses one more integer than 1/e here.
        assert isinstance(value, int)
        assert value == 13_776_217_234_427_802_071_112_319

    def test_report_includes_order_ceilings(self):
        with config.override(**presets.iit4_2023):
            report = bounds.report(n=np.int64(4))
        assert report["sum_phi_distinctions:BY_ORDER"].value == 70
        assert report["sum_phi_relations:BY_ORDER"].value == 54_340
        assert report["big_phi:BY_ORDER"].value == 54_410
        assert report["sum_phi_distinctions:JOINT"].value == pytest.approx(
            60 + 16 / math.e
        )
        assert report["sum_phi_relations:JOINT"].value == 36_292
        assert report["big_phi:JOINT"].value == 36_352

    @pytest.mark.parametrize(
        "setting",
        [
            {"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"},
            {"distinction_phi_normalization": "NONE"},
            {"mip_tie_resolution": ("NEGATIVE_PHI",)},
        ],
    )
    @pytest.mark.parametrize("profile", ["BY_ORDER", "JOINT"])
    def test_requires_normalized_effect_minimum(self, setting, profile):
        with config.override(**presets.iit4_2026), config.override(setting):
            for compute in (
                bounds.sum_phi_distinctions_upper_bound,
                bounds.sum_phi_relations_upper_bound,
                bounds.big_phi_upper_bound,
            ):
                with pytest.raises(ValueError, match=profile):
                    compute(3, profile)
            report = bounds.report(n=3)
            assert report["big_phi:I"].certified
            assert not any(key.endswith(f":{profile}") for key in report)


class TestGroupedSubsetMinSum:
    @pytest.mark.parametrize("n", [2, 3, 4])
    def test_matches_brute_force_bound_i_profile(self, n):
        expanded = [k for k in range(1, n + 1) for _ in range(math.comb(n, k))]
        grouped = bounds._grouped_subset_min_sum(
            [(k, math.comb(n, k)) for k in range(1, n + 1)]
        )
        assert grouped == _naive_subset_min_sum(expanded)
        assert grouped == _weighted_sorted_sum(expanded)

    @pytest.mark.parametrize("n", range(2, 9))
    def test_matches_weighted_sum_float_profile(self, n):
        # Bound III ratios are floats; agreement within float tolerance.
        ratios = [bounds._phi_e_star(n, k) / k for k in range(1, n + 1)]
        expanded = [
            ratios[k - 1] for k in range(1, n + 1) for _ in range(math.comb(n, k))
        ]
        grouped = bounds._grouped_subset_min_sum(
            [(ratios[k - 1], math.comb(n, k)) for k in range(1, n + 1)]
        )
        assert grouped == pytest.approx(_weighted_sorted_sum(expanded), rel=1e-12)


class TestSumPhiRelations:
    @pytest.mark.parametrize("n", range(1, 11))
    def test_bound_i_matches_table3_verbatim(self, n):
        bound = bounds.sum_phi_relations_upper_bound(n, bound="I")
        self_term = n * n * 2 ** (n - 1)
        assert bound.value == _table3_bound_i_nonself(n) + self_term
        assert isinstance(bound.value, int)
        assert bound.certified

    @pytest.mark.parametrize("n", range(1, 5))
    def test_bound_i_matches_direct_mechanism_subset_ceiling(self, n):
        orders = [mask.bit_count() for mask in range(1, 2**n)]
        total = sum(
            n * min(combo)
            for k in range(1, len(orders) + 1)
            for combo in itertools.combinations(orders, k)
        )
        assert bounds.sum_phi_relations_upper_bound(n, "I").value == total
        assert bounds.big_phi_upper_bound(n, "I").certified

    @pytest.mark.parametrize("n", range(1, 11))
    def test_bound_ii_matches_table3_verbatim(self, n):
        bound = bounds.sum_phi_relations_upper_bound(n, bound="II")
        self_term = n * (n + 1) * 2**n // 4
        assert bound.value == _table3_bound_ii_nonself(n) + self_term

    def test_hand_values_n2(self):
        assert bounds.sum_phi_relations_upper_bound(2, bound="I").value == 16
        assert bounds.sum_phi_relations_upper_bound(2, bound="II").value == 8
        assert bounds.sum_phi_relations_upper_bound(2, bound="III").value == (
            pytest.approx(14.0)
        )
        general = bounds.sum_phi_relations_upper_bound(2, bound="GENERAL")
        assert float(general) == pytest.approx(88 / 3)
        assert general.certified

    def test_profile_bounds_are_conditional(self):
        for bound_id in ("II", "III"):
            bound = bounds.sum_phi_relations_upper_bound(3, bound=bound_id)
            assert not bound.certified
            assert any("profile" in a for a in bound.assumptions)

    @pytest.mark.parametrize("n", range(2, 9))
    def test_general_dominates_profile_bound_i(self, n):
        # Eq 16 uses the LP maximum, which dominates any specific profile.
        general = float(bounds.sum_phi_relations_upper_bound(n, bound="GENERAL"))
        profile = float(bounds.sum_phi_relations_upper_bound(n, bound="I"))
        assert general >= profile

    def test_lp_closed_form_matches_linprog(self):
        # Eq 14: max sum(y_i (2**(R - i) - 1)) over ascending y >= 0 with
        # sum(y) <= S equals S ((2**R - 1) / R - 1).
        rng = np.random.default_rng(20260610)
        for _ in range(20):
            num_relata = int(rng.integers(2, 9))
            budget = float(rng.uniform(0.5, 50.0))
            coeffs = np.array(
                [2.0 ** (num_relata - i) - 1 for i in range(1, num_relata + 1)]
            )
            constraints = np.zeros((num_relata, num_relata))
            constraints[0] = 1.0  # budget row
            for i in range(1, num_relata):
                constraints[i, i - 1] = 1.0  # y_{i-1} <= y_i  (ascending)
                constraints[i, i] = -1.0
            limits = np.zeros(num_relata)
            limits[0] = budget
            result = scipy.optimize.linprog(
                c=-coeffs,
                A_ub=constraints,
                b_ub=limits,
                bounds=[(0, None)] * num_relata,
            )
            assert result.success
            expected = budget * ((2.0**num_relata - 1) / num_relata - 1)
            assert -result.fun == pytest.approx(expected, rel=1e-9)


class TestBigPhi:
    def test_general_is_certified(self):
        bound = bounds.big_phi_upper_bound(3, bound="GENERAL")
        assert bound.certified
        expected = float(bounds.sum_phi_distinctions_upper_bound(3, bound="I")) + (
            float(bounds.sum_phi_relations_upper_bound(3, bound="GENERAL"))
        )
        assert float(bound) == pytest.approx(expected)

    def test_profile_bounds_are_conditional(self):
        for bound_id in ("II", "III"):
            assert not bounds.big_phi_upper_bound(3, bound=bound_id).certified


class TestReport:
    def test_report_by_size(self):
        result = bounds.report(n=3)
        assert float(result["system_phi"]) == 6
        assert result["sum_phi_distinctions:I"].value == 36
        assert result["sum_phi_distinctions:II"].value == 24
        assert float(result["sum_phi_distinctions:III"]) == pytest.approx(
            12 + 3 * 0.8300749985576875
        )
        assert result["sum_phi_relations:GENERAL"].certified
        assert result["big_phi:GENERAL"].certified
        assert result["number_of_possible_distinctions"] == 7
        assert result["number_of_possible_relations"] == 127

    def test_report_requires_exactly_one_input(self):
        with pytest.raises(ValueError, match="exactly one"):
            bounds.report()
        with pytest.raises(ValueError, match="exactly one"):
            bounds.report(n=3, substrate=object())  # pyright: ignore[reportArgumentType]

    def test_report_from_substrate(self):
        substrate = EXAMPLES["substrate"]["basic"]()
        result = bounds.report(substrate=substrate)
        assert float(result["system_phi"]) == 6  # 3 binary units

    def test_report_rejects_nonbinary_substrate(self):
        class FakeTPM:
            alphabet_sizes = (2, 3)

        class FakeSubstrate:
            tpm = FakeTPM()
            size = 2

        with pytest.raises(ValueError, match="binary"):
            bounds.report(substrate=FakeSubstrate())  # pyright: ignore[reportArgumentType]


# The whitelist admission evidence: under every (version, measure)
# combination shipped in the domain frozensets, structures computed by the
# real pipeline never exceed the certified bounds. A combination whose
# tests are not green here must be removed from the domain.
DOMAIN_CONFIGS = {
    "iit4_2023": presets.iit4_2023,
    "iit4_2026": presets.iit4_2026,  # system measure: INTRINSIC_INFORMATION
}

PROPERTY_SETTINGS = settings(max_examples=example_budget(10), deadline=None)

TOL = 1e-9


def _ces(system):
    return new_big_phi.ces(
        system,
        system_measure=resolve_system_measure(config.formalism.iit.system_phi_measure),
        specification_measure=resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        ),
    )


def _assert_certified_bounds_hold(system):
    """Check the certified bounds against a real pipeline computation.

    Enumerates individual relations to check the per-relation bound, so it
    pins the concrete backend regardless of the ambient default.
    """
    n = len(system.unit_indices)
    with config.override(relation_computation="CONCRETE"):
        ces = _ces(system)
    sum_phi_d = 0.0
    for distinction in ces.distinctions:
        phi = float(distinction.phi)
        sum_phi_d += phi
        for side in (distinction.cause, distinction.effect):
            side_phi = float(side.phi)
            # Theorem 1.
            theorem_1 = bounds.distinction_phi_upper_bound(
                distinction.mechanism, side.purview
            )
            assert side_phi <= float(theorem_1) + TOL
            # Lemma 2: phi is bounded by the connections the MIP severed.
            lemma_2 = bounds.partition_phi_upper_bound(side.partition)
            assert side_phi <= float(lemma_2) + TOL
    # Eq 6.
    assert sum_phi_d <= float(bounds.sum_phi_distinctions_upper_bound(n, bound="I")) + (
        TOL
    )
    # Relation bound. Partially structural in 2.0: Relation.phi is
    # |overlap| * min(phi_d / |purview union|), which is min-based by
    # construction; this is a consistency check, not independent evidence.
    sum_phi_r = 0.0
    for relation in ces.relations:  # pyright: ignore[reportGeneralTypeIssues]
        sum_phi_r += float(relation.phi)
        relata_phis = [float(distinction.phi) for distinction in relation]
        assert (
            float(relation.phi)
            <= float(bounds.relation_phi_upper_bound(relata_phis)) + TOL
        )
    assert sum_phi_r <= float(bounds.sum_phi_relations_upper_bound(n, "I")) + TOL
    assert sum_phi_d + sum_phi_r <= float(bounds.big_phi_upper_bound(n, "I")) + TOL
    for profile in ("BY_ORDER", "JOINT"):
        assert sum_phi_d <= bounds.sum_phi_distinctions_upper_bound(n, profile).value
        assert sum_phi_r <= bounds.sum_phi_relations_upper_bound(n, profile).value
        assert sum_phi_d + sum_phi_r <= bounds.big_phi_upper_bound(n, profile).value
    # Eq 6 + Eq 16.
    assert (
        sum_phi_d + sum_phi_r
        <= float(bounds.big_phi_upper_bound(n, bound="GENERAL")) + TOL
    )
    return ces


class TestCertifiedBoundsAgainstPipeline:
    @pytest.mark.parametrize("config_name", sorted(DOMAIN_CONFIGS))
    @pytest.mark.parametrize("example_name", ["basic", "xor", "grid3"])
    def test_examples(self, config_name, example_name):
        system = EXAMPLES["system"][example_name]()
        with config.override(**DOMAIN_CONFIGS[config_name]):
            _assert_certified_bounds_hold(system)

    @pytest.mark.parametrize("config_name", sorted(DOMAIN_CONFIGS))
    def test_system_phi_bound_on_examples(self, config_name):
        system = EXAMPLES["system"]["basic"]()
        n = len(system.unit_indices)
        with config.override(**DOMAIN_CONFIGS[config_name]):
            sia = new_big_phi.sia(
                system,
                system_measure=resolve_system_measure(
                    config.formalism.iit.system_phi_measure
                ),
                specification_measure=resolve_mechanism_measure(
                    config.formalism.iit.specification_measure
                ),
            )
            assert float(sia.phi) <= float(bounds.system_phi_upper_bound(n)) + TOL

    @pytest.mark.parametrize("config_name", sorted(DOMAIN_CONFIGS))
    @PROPERTY_SETTINGS
    @given(data=st.data())
    def test_random_systems(self, config_name, data):
        with config.override(**DOMAIN_CONFIGS[config_name]):
            system = data.draw(small_system(min_size=2, max_size=3))
            n = len(system.unit_indices)
            sum_phi_d = 0.0
            for distinction in system.all_distinctions():
                phi = float(distinction.phi)
                sum_phi_d += phi
                for side in (distinction.cause, distinction.effect):
                    theorem_1 = bounds.distinction_phi_upper_bound(
                        distinction.mechanism, side.purview
                    )
                    assert float(side.phi) <= float(theorem_1) + TOL
                    lemma_2 = bounds.partition_phi_upper_bound(side.partition)
                    assert float(side.phi) <= float(lemma_2) + TOL
            assert (
                sum_phi_d
                <= float(bounds.sum_phi_distinctions_upper_bound(n, bound="I")) + TOL
            )


class TestMeasuredBounds:
    """The measured state-keyed certificates: Eq 14's linear-program maximum
    evaluated on the measured per-atom profile, plus the exact Eq 9
    self-relation sum."""

    @staticmethod
    def _concrete(system):
        """CES with enumerated relations; returns (distinctions, Σφ_r)."""
        with config.override(relation_computation="CONCRETE"):
            ces = _ces(system)
        sum_phi_r = math.fsum(
            float(r.phi)
            for r in ces.relations  # pyright: ignore[reportGeneralTypeIssues]
        )
        return list(ces.distinctions), sum_phi_r

    @pytest.mark.parametrize("config_name", sorted(DOMAIN_CONFIGS))
    @pytest.mark.parametrize("example_name", ["basic", "grid3"])
    def test_soundness_on_examples(self, config_name, example_name):
        system = EXAMPLES["system"][example_name]()
        with config.override(**DOMAIN_CONFIGS[config_name]):
            distinctions, sum_phi_r = self._concrete(system)
            measured = bounds.sum_phi_relations_measured_bound(distinctions)
        assert sum_phi_r <= float(measured) + TOL
        assert measured.certified
        assert measured.citation == "Eqs 9, 14"

    def test_pqr_bound_dominates_concrete(self):
        """pqr's resolved CES carries one relation under the S1 cascade's
        largest-congruent-purview selection (it had none under the earlier
        selection, where the measured bound collapsed to 0 exactly); the
        bound must still dominate the concrete value."""
        system = examples.pqr_system()
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            distinctions, sum_phi_r = self._concrete(system)
            measured = bounds.sum_phi_relations_measured_bound(distinctions)
        assert sum_phi_r == pytest.approx(0.125, abs=TOL)
        assert float(measured) == pytest.approx(0.1875, abs=TOL)
        assert float(measured) >= sum_phi_r - TOL

    def test_dominance_chain(self):
        system = EXAMPLES["system"]["grid3"]()
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            with config.override(relation_computation="CONCRETE"):
                ces = _ces(system)
            distinctions = list(ces.distinctions)
            exact_concrete = math.fsum(
                float(r.phi)
                for r in ces.relations  # pyright: ignore[reportGeneralTypeIssues]
            )
            exact_analytical = float(AnalyticalRelations(ces.distinctions).sum_phi())
            measured = bounds.sum_phi_relations_measured_bound(distinctions)
            general = bounds.sum_phi_relations_upper_bound(
                len(system.unit_indices), bound="GENERAL"
            )
        # Identity: the analytical closed form equals the enumerated sum.
        assert exact_analytical == pytest.approx(exact_concrete, abs=TOL)
        # Chain: exact <= measured certificate <= worst-case ceiling.
        assert exact_concrete <= float(measured) + TOL
        assert float(measured) <= float(general) + TOL
        # The measured certificate is far below the worst case on grid3
        # (~9.94 vs 1270.29, a ~128x gap; assert a conservative 50x).
        assert float(measured) < float(general) / 50

    def test_big_phi_composition(self):
        system = EXAMPLES["system"]["basic"]()
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            distinctions, sum_phi_r = self._concrete(system)
            sum_phi_d = math.fsum(float(d.phi) for d in distinctions)
            relation_bound = bounds.sum_phi_relations_measured_bound(distinctions)
            big = bounds.big_phi_measured_bound(distinctions)
        assert float(big) == pytest.approx(sum_phi_d + float(relation_bound), abs=1e-12)
        # Dominates the structure's actual Φ = Σφ_d + Σφ_r.
        assert sum_phi_d + sum_phi_r <= float(big) + TOL
        assert big.certified
        assert big.citation == "exact Σφ_d + Eqs 9, 14"

    def test_empty_distinctions(self):
        for fn in (
            bounds.sum_phi_relations_measured_bound,
            bounds.big_phi_measured_bound,
        ):
            result = fn(())
            assert float(result) == 0.0
            assert result.certified

    def test_accepts_plain_iterable(self):
        system = EXAMPLES["system"]["basic"]()
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            distinctions, _ = self._concrete(system)
            from_list = bounds.sum_phi_relations_measured_bound(distinctions)
            from_generator = bounds.sum_phi_relations_measured_bound(
                d for d in distinctions
            )
        assert float(from_list) == float(from_generator)

    def test_kary_system_no_guard(self):
        # A ternary 2-unit substrate: the theorem has no binary-units
        # assumption, so the measured bound must compute and hold where
        # the size-based bounds refuse the substrate outright.
        rng = np.random.default_rng(2027)
        marginals = []
        for _ in range(2):
            f = rng.uniform(size=(3, 3, 3))
            marginals.append(f / f.sum(axis=-1, keepdims=True))
        substrate = Substrate(marginals=marginals, state_space=("LOW", "MID", "HIGH"))
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            system = System(substrate, (0, 0), subset=substrate.unit_indices)
            distinctions, sum_phi_r = self._concrete(system)
            measured = bounds.sum_phi_relations_measured_bound(distinctions)
        assert distinctions, "fixture must yield distinctions; adjust seed/state"
        assert sum_phi_r <= float(measured) + TOL
        with pytest.raises(ValueError, match="binary"):
            bounds.report(substrate=substrate)

    def test_no_measure_domain_guard(self):
        # The distinctions are computed under a pinned in-domain config;
        # the bound call then happens under an out-of-domain mechanism
        # measure. The measured bound reads no config, so it returns the
        # same value; the size-based bound refuses.
        system = EXAMPLES["system"]["basic"]()
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            distinctions, _ = self._concrete(system)
            in_domain = bounds.sum_phi_relations_measured_bound(distinctions)
        # The IIT 3.0 preset is a valid configuration outside the bounds'
        # confirmed (version, mechanism measure) set.
        with config.override(**presets.iit3):
            out_of_domain = bounds.sum_phi_relations_measured_bound(distinctions)
            assert float(out_of_domain) == float(in_domain)
            with pytest.raises(ValueError, match="not confirmed"):
                bounds.sum_phi_relations_upper_bound(3, bound="GENERAL")


class TestMeasuredBoundProperty:
    """Soundness of the measured certificate on random small systems."""

    @settings(max_examples=example_budget(25), deadline=None)
    @given(data=st.data())
    def test_random_systems(self, data):
        with config.override(**DOMAIN_CONFIGS["iit4_2023"]):
            system = data.draw(small_system(min_size=2, max_size=3))
            with config.override(relation_computation="CONCRETE"):
                ces = _ces(system)
            distinctions = list(ces.distinctions)
            sum_phi_r = math.fsum(
                float(r.phi)
                for r in ces.relations  # pyright: ignore[reportGeneralTypeIssues]
            )
            measured = bounds.sum_phi_relations_measured_bound(distinctions)
            exact = float(AnalyticalRelations(ces.distinctions).sum_phi())
        assert sum_phi_r <= float(measured) + TOL
        assert exact <= float(measured) + TOL


class TestConjectureProbes:
    """Record when sampled systems exceed the conditional profiles.

    Report deviations for analysis.
    """

    @staticmethod
    def _sum_phi_d_first_reachable_state(substrate, n):
        """Sum of distinction phi at the first state computable both ways.

        Mirrors the reachable-state scan in the paper's experiment code;
        returns None if no state of the random TPM supports a full
        cause-and-effect analysis.
        """
        for state in all_states(n):
            try:
                with config.override(validate_system_states=False):
                    system = System(substrate, state=state, subset=(0, 1, 2))
                    return sum(float(d.phi) for d in system.all_distinctions())
            except StateUnreachableError:
                continue
        return None

    def test_random_deterministic_systems(self):
        rng = np.random.default_rng(20260610)
        n = 3
        bound_values = {
            bound_id: float(bounds.sum_phi_distinctions_upper_bound(n, bound=bound_id))
            for bound_id in ("I", "II", "III")
        }
        violations = {"II": [], "III": []}
        analyzed = 0
        for trial in range(20):
            tpm = (rng.random((2**n, n)) > rng.random()).astype(float)
            substrate = Substrate(tpm, cm=np.ones((n, n)))
            sum_phi_d = self._sum_phi_d_first_reachable_state(substrate, n)
            if sum_phi_d is None:
                continue
            analyzed += 1
            # This bound is certified, so an excess is an error.
            assert sum_phi_d <= bound_values["I"] + TOL
            for bound_id in ("II", "III"):
                if sum_phi_d > bound_values[bound_id] + TOL:
                    violations[bound_id].append((trial, sum_phi_d))
        assert analyzed >= 10, f"only {analyzed}/20 random systems were analyzable"
        for bound_id, found in violations.items():
            if found:
                warnings.warn(
                    f"Bound {bound_id} exceeded by {len(found)}/20 random "
                    f"deterministic 3-unit systems: {found}. The bound is "
                    f"not certified; this is a data point about its "
                    f"domain, not a bug.",
                    stacklevel=1,
                )


def _construction_tpm(n, k):
    """Return the TPM in which every mechanism of ``k`` of the ``n`` units specifies
    itself, all OFF, with probability 1 (Zaeemzadeh & Tononi 2024, S3 Appendix, Eqs. 18
    and 20). A unit turns OFF if it and at least k − 1 other units are OFF, and ON
    otherwise."""
    return [
        [0.0 if not state[unit] and state.count(0) >= k else 1.0 for unit in range(n)]
        for state in all_states(n)
    ]


def _candidate_partitions(n, k):
    """Return the partitions of ``k`` units over themselves that can be the minimum one
    in this construction (S3 Appendix, Sec. 3).

    For k < n these are the bipartitions that keep the connection of every unit with
    itself, and the partition that cuts unit 0 of the mechanism from the whole purview.
    For k = n every partition has the same normalized φ, and the one that cuts every
    connection has the largest φ.
    """
    units = tuple(range(k))
    if k == n:
        return [JointPartition(Part(units, ()), Part((), units))]
    return [
        *(
            JointPartition(Part(units[:j], units[:j]), Part(units[j:], units[j:]))
            for j in range(1, k // 2 + 1)
        ),
        JointPartition(Part(units[1:], units), Part(units[:1], ())),
    ]


class TestConstructionParity:
    """Battery (d): the closed-form Bound III machinery against the real
    pipeline on the construction TPM. This is the strongest check that
    2.0's measure semantics (binary GID, NUM_CONNECTIONS_CUT
    normalization) match the paper's intrinsic-difference setup."""

    @staticmethod
    def _construction_system(n, k):
        substrate = Substrate(_construction_tpm(n, k), cm=np.ones((n, n)))
        return System(substrate, state=(0,) * n, subset=tuple(range(n)))

    @pytest.mark.parametrize("n,k", [(n, k) for n in (2, 3, 4) for k in range(1, n + 1)])
    def test_phi_e_star_matches_pipeline_on_candidates(self, n, k):
        system = self._construction_system(n, k)
        mechanism = tuple(range(k))
        mip = system.find_mip(
            Direction.EFFECT,
            mechanism,
            mechanism,
            partitions=_candidate_partitions(n, k),
        )
        assert float(mip.phi) == pytest.approx(bounds._phi_e_star(n, k), abs=1e-10)

    @pytest.mark.parametrize("n,k", [(3, 2), (4, 2), (4, 3)])
    def test_candidates_contain_the_global_mip(self, n, k):
        # The S3 narrowing argument: the MIP over ALL mechanism partitions
        # equals the MIP over the k // 2 + 1 candidates.
        system = self._construction_system(n, k)
        mechanism = tuple(range(k))
        full_mip = system.find_mip(Direction.EFFECT, mechanism, mechanism)
        assert float(full_mip.phi) == pytest.approx(bounds._phi_e_star(n, k), abs=1e-10)

    @pytest.mark.parametrize("n,k_star", [(3, 2), (3, 3)])
    def test_achieved_sum_phi_e_below_bound_iii(self, n, k_star):
        # The full structure of the construction must respect Bound III
        # (Fig 2: the bound is tight at the best k_star).
        system = self._construction_system(n, k_star)
        bound_iii = float(bounds.sum_phi_distinctions_upper_bound(n, bound="III"))
        achieved = 0.0
        with config.override(validate_system_states=False):
            for distinction in system.all_distinctions():
                achieved += float(distinction.effect.phi)
        assert achieved <= bound_iii + 1e-9


def test_measured_bounds_round_up_only_after_weighting():
    """All subsets overlap in exactly one atom, so the certificate is tight."""
    from types import SimpleNamespace

    # The first two products can round down. At 1,024 the count overflows
    # float64 but the weighted sum still fits. At 1,100 only +inf works.
    for k, phi in ((1, 0.3), (4, 0.1), (1024, 1.0), (1100, 0.1)):
        distinctions = [
            SimpleNamespace(purview_union={0, i + 1}, purview_intersection={0}, phi=phi)
            for i in range(k)
        ]
        relations = ((1 << k) - 1) * Fraction(phi) / 2
        for fn, expected in (
            (bounds.sum_phi_relations_measured_bound, relations),
            (bounds.big_phi_measured_bound, relations + k * Fraction(phi)),
        ):
            bound = fn(iter(distinctions))
            assert bound.certified
            assert math.nextafter(bound.value, -math.inf) < expected <= bound.value


# The ceiling on intrinsic information (Mayner et al. 2026)
# -----------------------------------------------------------------------------


def _g_equation(g: float) -> float:
    return g * (2.0**g + 1.0)


class TestIntrinsicInformationCeiling:
    """ii(s) ≤ g(N), where N = log₂|Ω_S| and g solves N = g (2^g + 1)."""

    @pytest.mark.parametrize(
        ("n", "expected"),
        [
            (1, 0.4266083995397341),
            (2, 0.7468055943963226),
            (3, 1.0),
            (4, 1.2082502803045961),
            (6, 1.5373964294352464),
            (10, 2.0),
        ],
    )
    def test_values(self, n, expected):
        bound = bounds.intrinsic_information_upper_bound(n)
        assert bound.value == pytest.approx(expected, rel=0, abs=1e-13)
        assert bound.certified

    @pytest.mark.parametrize(("n", "root"), [(3, 1), (10, 2), (27, 3), (68, 4)])
    def test_integer_roots(self, n, root):
        # N = g (2^g + 1) has the integer solutions g = 1, 2, 3, 4 at
        # N = 3, 10, 27, 68.
        bound = bounds.intrinsic_information_upper_bound(n)
        assert bound.value == pytest.approx(root, rel=0, abs=1e-13)
        assert bound.value >= root

    @pytest.mark.parametrize(
        "n", [1, 2, 3, 5, 8, 13, 20, 64, 1000, 4096, 10000, 10**100]
    )
    def test_value_is_a_ceiling_and_within_rounding_of_the_root(self, n):
        g = bounds.intrinsic_information_upper_bound(n).value
        # Not below the exact root ...
        assert _g_equation(g) >= n
        # ... and within a few units in the last place of it.
        assert _g_equation(g * (1 - 1e-14)) < n

    @pytest.mark.parametrize("n", range(2, 65))
    def test_below_log2_n(self, n):
        assert bounds.intrinsic_information_upper_bound(n).value < math.log2(n)

    def test_single_unit_is_below_one_bit(self):
        # For one binary unit the ceiling is g(1) ≈ 0.4266, not log₂ 1 = 0.
        value = bounds.intrinsic_information_upper_bound(1).value
        assert 0.4266 < value < 0.4267

    def test_increasing_in_n(self):
        values = [
            bounds.intrinsic_information_upper_bound(n).value for n in range(1, 40)
        ]
        assert values == sorted(values)
        assert len(set(values)) == len(values)

    def test_alphabet_sizes_use_the_summed_log2(self):
        # (2, 4): N = 3, so g = 1. (4, 4, 4, 4, 4): N = 10, so g = 2.
        assert bounds.intrinsic_information_upper_bound(
            alphabet_sizes=(2, 4)
        ).value == pytest.approx(1.0, abs=1e-14)
        assert bounds.intrinsic_information_upper_bound(
            alphabet_sizes=(4,) * 5
        ).value == pytest.approx(2.0, abs=1e-14)
        ternary = bounds.intrinsic_information_upper_bound(alphabet_sizes=(3, 3)).value
        assert _g_equation(ternary) == pytest.approx(2 * math.log2(3), abs=1e-13)

    def test_binary_alphabet_sizes_match_n(self):
        for n in (1, 2, 5):
            assert bounds.intrinsic_information_upper_bound(
                alphabet_sizes=(2,) * n
            ).value == pytest.approx(
                bounds.intrinsic_information_upper_bound(n).value, abs=1e-15
            )

    def test_requires_exactly_one_argument(self):
        with pytest.raises(ValueError, match="exactly one"):
            bounds.intrinsic_information_upper_bound()
        with pytest.raises(ValueError, match="exactly one"):
            bounds.intrinsic_information_upper_bound(2, alphabet_sizes=(2, 2))
        with pytest.raises(ValueError):
            bounds.intrinsic_information_upper_bound(0)

    def test_much_smaller_than_the_size_based_bound(self):
        for n in (2, 4, 6, 10):
            assert bounds.intrinsic_information_upper_bound(n).value < float(
                bounds.system_phi_upper_bound(n)
            )

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_noisy_permutation_attains_the_2026_ceiling(self, preset):
        # Every output matches its target with probability a. This permutation
        # makes 000 the unique most likely predecessor and successor of 000.
        images = [0, 6, 5, 4, 3, 2, 1, 7]
        targets = np.array([[(x >> i) & 1 for i in range(3)] for x in images])
        a = 2 ** (-1 / 3)
        substrate = Substrate(np.where(targets, a, 1 - a))
        state = (0, 0, 0)
        with config.override(**preset, progress_bars=False):
            sia = substrate.sia(state)
            ceiling = bounds.intrinsic_information_upper_bound(3)
        assert sia.system_state.cause.state == sia.system_state.effect.state == state
        assert len(sia.partition.removed_edges()) == 6
        # Each disconnected output matches on one of four inputs before noise.
        raw = 1.5 * math.log2(a / (1 - a + (2 * a - 1) / 4))
        assert float(sia.partition_score) == pytest.approx(raw / 6, abs=1e-13)
        if preset is presets.iit4_2026:
            assert sia.intrinsic_information is not None
            assert float(sia.intrinsic_information) == pytest.approx(1, abs=1e-13)
            assert float(sia.phi) == pytest.approx(1, abs=1e-13)
            assert ceiling.certified and ceiling.value >= 1
            assert float(sia.phi) <= ceiling.value
        else:
            assert float(sia.phi) == pytest.approx(raw, abs=1e-13)
        assert float(sia.normalized_phi) == pytest.approx(float(sia.phi) / 6, abs=1e-13)

    def test_report_includes_the_ceiling(self):
        result = bounds.report(n=3)
        assert float(result["intrinsic_information"]) == pytest.approx(1.0, abs=1e-14)

    @pytest.mark.parametrize("seed", range(12))
    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_holds_on_random_binary_systems(self, n, seed):
        rng = np.random.default_rng(1000 * n + seed)
        substrate = Substrate(rng.random((2,) * n + (n,)))
        ceiling = bounds.intrinsic_information_upper_bound(n).value
        with config.override(**presets.iit4_2026, progress_bars=False):
            for state in itertools.product(range(2), repeat=n):
                try:
                    sia = System(substrate, state).sia()
                except StateUnreachableError:
                    continue
                information = sia.intrinsic_information
                if information is None:
                    continue
                assert float(information) <= ceiling + TOL
                assert float(sia.phi) <= ceiling + TOL

    @pytest.mark.parametrize("seed", range(6))
    def test_holds_on_proper_subsets(self, seed):
        rng = np.random.default_rng(7000 + seed)
        substrate = Substrate(rng.random((2, 2, 2, 3)))
        with config.override(**presets.iit4_2026, progress_bars=False):
            for subset in [(0,), (1, 2), (0, 2)]:
                ceiling = bounds.intrinsic_information_upper_bound(len(subset)).value
                for state in itertools.product(range(2), repeat=3):
                    try:
                        sia = System(substrate, state, subset=subset).sia()
                    except StateUnreachableError:
                        continue
                    if sia.intrinsic_information is None:
                        continue
                    assert float(sia.intrinsic_information) <= ceiling + TOL

    @pytest.mark.parametrize(
        ("alphabet", "seed"), [((2, 3), 0), ((3, 3), 1), ((2, 4), 2)]
    )
    def test_holds_on_multivalued_systems(self, alphabet, seed):
        rng = np.random.default_rng(8000 + seed)
        factors = []
        for k in alphabet:
            factor = rng.random((*alphabet, k))
            factors.append(factor / factor.sum(axis=-1, keepdims=True))
        substrate = Substrate(marginals=factors)
        ceiling = bounds.intrinsic_information_upper_bound(alphabet_sizes=alphabet).value
        with config.override(**presets.iit4_2026, progress_bars=False):
            for state in itertools.product(*(range(k) for k in alphabet)):
                try:
                    sia = System(substrate, state).sia()
                except StateUnreachableError:
                    continue
                if sia.intrinsic_information is None:
                    continue
                assert float(sia.intrinsic_information) <= ceiling + TOL


# Ceilings for one unit, for a given partition, and for multi-valued units
# -----------------------------------------------------------------------------


def _single_unit_system(state=(1,)):
    # P(ON | OFF) = 0.2, P(ON | ON) = 0.9: a unit with a noisy self-loop.
    factor = np.array([[0.8, 0.2], [0.1, 0.9]])
    return System(Substrate(marginals=[factor]), state)


# A two-unit substrate whose φₛ over the total cut is 2 log₂(8/3) ≈ 2.83,
# above n(n − 1) = 2 and below the four connections the total cut severs.
_TOTAL_CUT_TPM = np.array([[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [1.0, 1.0]])


class TestSystemCeilings:
    def test_single_unit_ceiling_is_one_bit(self):
        bound = bounds.system_phi_upper_bound(1)
        assert bound.value == 1
        assert bound.certified
        assert any("total cut" in a for a in bound.assumptions)

    def test_single_multivalued_unit_ceiling(self):
        bound = bounds.system_phi_upper_bound(1, alphabet_sizes=(5,))
        assert bound.value == pytest.approx(math.log2(5))

    def test_multivalued_system_ceiling(self):
        bound = bounds.system_phi_upper_bound(3, alphabet_sizes=(2, 3, 4))
        assert bound.value == pytest.approx(2 * (1 + math.log2(3) + 2))
        assert "binary units" not in bound.assumptions

    def test_alphabet_sizes_must_match_n(self):
        with pytest.raises(ValueError, match="one entry per unit"):
            bounds.system_phi_upper_bound(3, alphabet_sizes=(2, 3))

    def test_binary_values_are_unchanged(self):
        for n in range(2, 8):
            bound = bounds.system_phi_upper_bound(n)
            assert bound.value == n * (n - 1)
            assert isinstance(bound.value, int)

    def test_partition_ceiling_counts_severed_connections(self):
        from pyphi.models.partitions import TotalCut
        from pyphi.partition import system_partitions

        assert bounds.system_partition_phi_upper_bound(TotalCut((0, 1))).value == 4
        assert bounds.system_partition_phi_upper_bound(TotalCut((0,))).value == 1
        for partition in system_partitions((0, 1, 2)):
            bound = bounds.system_partition_phi_upper_bound(partition)
            assert bound.value == partition.num_connections_cut()
            assert bound.certified
            assert bound.value <= float(bounds.system_phi_upper_bound(3))

    def test_partition_ceiling_with_alphabet_sizes(self):
        from pyphi.models.partitions import TotalCut

        bound = bounds.system_partition_phi_upper_bound(TotalCut((0, 1)), (2, 3))
        assert bound.value == pytest.approx(2 * (1 + math.log2(3)))

    def test_partition_ceiling_does_not_depend_on_the_scheme(self):
        from pyphi.models.partitions import TotalCut

        # The size-based bound refuses a scheme that severs self-connections;
        # the bound for a given partition has no such assumption.
        with config.override(
            **presets.iit4_2023, system_partition_scheme="EDGE_CUT_ALL"
        ):
            assert bounds.system_partition_phi_upper_bound(TotalCut((0, 1))).value == 4
            with pytest.raises(ValueError, match="sever self-connections"):
                bounds.system_phi_upper_bound(2)

    @pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
    @pytest.mark.parametrize("state", [(0,), (1,)])
    def test_single_unit_passes_the_runtime_checks(self, preset, state):
        with config.override(
            **getattr(presets, preset), progress_bars=False, validate_phi_bounds=True
        ):
            sia = _single_unit_system(state).sia()
        assert 0 < float(sia.phi) <= 1
        assert float(sia.phi) <= float(
            bounds.system_partition_phi_upper_bound(sia.partition)
        )

    def test_total_cut_above_n_times_n_minus_1_is_not_a_violation(self):
        """A total cut severs self-connections, so its φₛ can exceed
        n(n − 1); it is bounded by the n² connections it severs."""
        from pyphi.models.partitions import TotalCut

        with config.override(
            **presets.iit4_2023, progress_bars=False, validate_phi_bounds=True
        ):
            system = System(Substrate(_TOTAL_CUT_TPM), (1, 1))
            # Control: the default candidates do not include the total cut.
            assert float(system.sia().phi) == pytest.approx(2.0)
            with config.override(system_partition_include_total=True):
                included = System(Substrate(_TOTAL_CUT_TPM), (1, 1)).sia()
            by_scheme = System(Substrate(_TOTAL_CUT_TPM), (1, 1)).sia(
                partition_scheme="EDGE_CUT_ALL"
            )
        for sia in (included, by_scheme):
            assert isinstance(sia.partition, TotalCut)
            assert float(sia.phi) == pytest.approx(2 * math.log2(8 / 3))
            assert float(sia.phi) > float(bounds.system_phi_upper_bound(2))
            assert float(sia.phi) <= 4


class TestRuntimeChecksAreLive:
    """Each ceiling checked after a system analysis raises when it is
    exceeded. A check whose bound function is missing or misnamed would be
    skipped silently, so each one is shown to fire."""

    @staticmethod
    def _tiny(*_args, **_kwargs):
        return bounds.UpperBound(
            value=1e-9, certified=True, assumptions=("test",), citation="test"
        )

    def test_partition_ceiling_is_checked(self, monkeypatch):
        monkeypatch.setattr(bounds, "system_partition_phi_upper_bound", self._tiny)
        with (
            config.override(
                **presets.iit4_2023, progress_bars=False, validate_phi_bounds=True
            ),
            pytest.raises(bounds.BoundViolationError),
        ):
            examples.basic_system().sia()

    def test_size_ceiling_is_checked(self, monkeypatch):
        monkeypatch.setattr(bounds, "system_phi_upper_bound", self._tiny)
        with (
            config.override(
                **presets.iit4_2023, progress_bars=False, validate_phi_bounds=True
            ),
            pytest.raises(bounds.BoundViolationError),
        ):
            examples.basic_system().sia()

    def test_intrinsic_information_ceiling_is_checked(self, monkeypatch):
        monkeypatch.setattr(bounds, "intrinsic_information_upper_bound", self._tiny)
        rng = np.random.default_rng(0)
        substrate = Substrate(rng.random((2, 2, 2, 3)))
        with config.override(
            **presets.iit4_2026, progress_bars=False, validate_phi_bounds=True
        ):
            system = System(substrate, (0, 0, 0))
            with pytest.raises(bounds.BoundViolationError):
                system.sia()

    def test_intrinsic_information_ceiling_not_checked_without_the_requirement(
        self, monkeypatch
    ):
        # The 2023 formalism does not apply the requirement, so φₛ may
        # exceed the ceiling on ii(s).
        monkeypatch.setattr(bounds, "intrinsic_information_upper_bound", self._tiny)
        with config.override(
            **presets.iit4_2023, progress_bars=False, validate_phi_bounds=True
        ):
            assert float(examples.basic_system().sia().phi) > 0

    def test_checks_are_silent_when_validation_is_off(self, monkeypatch):
        monkeypatch.setattr(bounds, "system_partition_phi_upper_bound", self._tiny)
        with config.override(
            **presets.iit4_2023, progress_bars=False, validate_phi_bounds=False
        ):
            assert float(examples.basic_system().sia().phi) > 0

    @pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
    def test_real_ceilings_hold_on_examples(self, preset):
        rng = np.random.default_rng(3)
        with config.override(
            **getattr(presets, preset), progress_bars=False, validate_phi_bounds=True
        ):
            for build in (
                examples.basic_system,
                examples.xor_system,
                examples.grid3_system,
            ):
                build().sia()
            for _ in range(5):
                System(Substrate(rng.random((2, 2, 2, 3))), (0, 0, 0)).sia()


# Bounds too large for float64
# -----------------------------------------------------------------------------


class TestOverflow:
    def test_general_relation_bound_is_infinite_from_ten_units(self):
        assert math.isfinite(bounds.sum_phi_relations_upper_bound(9, "GENERAL").value)
        for n in (10, 11, 14):
            bound = bounds.sum_phi_relations_upper_bound(n, "GENERAL")
            assert bound.value == math.inf
            assert bound.certified
            assert bounds.big_phi_upper_bound(n, "GENERAL").value == math.inf

    def test_float_of_a_huge_exact_bound_is_infinite(self):
        bound = bounds.sum_phi_relations_upper_bound(12, "I")
        assert isinstance(bound.value, int)
        assert float(bound) == math.inf

    def test_float_ratio_bounds_do_not_raise(self):
        for n in (10, 12, 14):
            value = bounds.sum_phi_relations_upper_bound(n, "III").value
            assert value > 0
            assert not math.isnan(value)

    def test_report_for_many_units_does_not_raise(self):
        result = bounds.report(n=12)
        assert float(result["sum_phi_relations:GENERAL"]) == math.inf
        assert float(result["big_phi:GENERAL"]) == math.inf
        assert math.isfinite(float(result["system_phi"]))

    def test_check_passes_against_a_bound_beyond_the_float_range(self):
        huge = bounds.UpperBound(
            value=10**400, certified=True, assumptions=("test",), citation="test"
        )
        with config.override(**presets.iit4_2023, validate_phi_bounds=True):
            bounds.check_phi_bound(
                1e300, lambda: huge, system=examples.basic_system(), label="x"
            )

    def test_check_skips_a_bound_that_overflows_while_computed(self):
        def overflowing():
            raise OverflowError("integer division result too large for a float")

        with config.override(**presets.iit4_2023, validate_phi_bounds=True):
            bounds.check_phi_bound(
                1.0, overflowing, system=examples.basic_system(), label="x"
            )

    def test_infinite_ceiling_is_never_violated(self):
        infinite = bounds.UpperBound(
            value=math.inf, certified=True, assumptions=("test",), citation="test"
        )
        with config.override(**presets.iit4_2023, validate_phi_bounds=True):
            bounds.check_phi_bound(
                1e308, lambda: infinite, system=examples.basic_system(), label="x"
            )


# Mechanism-level ceilings over multi-valued units
# -----------------------------------------------------------------------------


class TestMultivaluedMechanismCeilings:
    def test_distinction_bound_by_direction(self):
        sizes = (2, 3, 4)
        effect = bounds.distinction_phi_upper_bound(
            (0,), (1, 2), alphabet_sizes=sizes, direction=Direction.EFFECT
        )
        cause = bounds.distinction_phi_upper_bound(
            (0,), (1, 2), alphabet_sizes=sizes, direction=Direction.CAUSE
        )
        # Effect: two connections leaving a binary mechanism unit.
        assert effect.value == pytest.approx(2.0)
        # Cause: one connection from each purview unit (3 and 4 states).
        assert cause.value == pytest.approx(math.log2(3) + 2)
        either = bounds.distinction_phi_upper_bound((0,), (1, 2), alphabet_sizes=sizes)
        assert either.value == pytest.approx(max(effect.value, cause.value))
        assert "binary units" not in effect.assumptions

    def test_binary_alphabet_sizes_reduce_to_the_product(self):
        bound = bounds.distinction_phi_upper_bound(
            (0, 1), (1, 2, 3), alphabet_sizes=(2, 2, 2, 2), direction=Direction.CAUSE
        )
        assert bound.value == pytest.approx(6)

    def test_partition_bound_with_alphabet_sizes(self):
        partition = JointPartition(Part((0,), ()), Part((), (1,)))
        sizes = (3, 2)
        effect = bounds.partition_phi_upper_bound(partition, sizes, Direction.EFFECT)
        cause = bounds.partition_phi_upper_bound(partition, sizes, Direction.CAUSE)
        assert effect.value == pytest.approx(math.log2(3))
        assert cause.value == pytest.approx(1.0)
        assert bounds.partition_phi_upper_bound(partition).value == 1

    @pytest.mark.parametrize(
        ("alphabet", "seed"), [((2, 3), 0), ((3, 2), 1), ((2, 4), 2)]
    )
    def test_mechanism_phi_within_the_multivalued_bound(self, alphabet, seed):
        rng = np.random.default_rng(9000 + seed)
        factors = []
        for k in alphabet:
            factor = rng.uniform(0.05, 1.0, size=(*alphabet, k))
            factors.append(factor / factor.sum(axis=-1, keepdims=True))
        substrate = Substrate(marginals=factors)
        subsets = [(0,), (1,), (0, 1)]
        with config.override(**presets.iit4_2023, progress_bars=False):
            for state in itertools.product(*(range(k) for k in alphabet)):
                system = System(substrate, state)
                for direction in Direction.both():
                    for mechanism in subsets:
                        for purview in subsets:
                            mip = system.find_mip(direction, mechanism, purview)
                            ceiling = bounds.distinction_phi_upper_bound(
                                mechanism,
                                purview,
                                alphabet_sizes=alphabet,
                                direction=direction,
                            )
                            assert float(mip.phi) <= ceiling.value + TOL
                            if mip.partition is not None:
                                per_partition = bounds.partition_phi_upper_bound(
                                    mip.partition, alphabet, direction
                                )
                                assert float(mip.phi) <= per_partition.value + TOL


class TestSystemEffectPerturbationUpperBound:
    """Certified single-sender effect-perturbation chord bound on φₛ."""

    @staticmethod
    def _three_unit_exact_zero_tpm() -> np.ndarray:
        a, b, eps = 0.25, 0.875, 3 * 2.0**-44
        return np.array(
            [
                [a, a, a],
                [a + eps, a, a],
                [a, a, a + 4 * eps],
                [a + eps, a, b],
                [a + 4 * eps, a, a],
                [a + 5 * eps, b, a],
                [b, a, a + 4 * eps],
                [b + eps, b, b],
            ]
        )

    def test_certifies_exact_zero_across_permutations_and_breaks_on_1ulp(self):
        tpm = self._three_unit_exact_zero_tpm()
        with config.override(**presets.iit4_2023, parallel=False):
            for perm in itertools.permutations(range(3)):
                row_map = [
                    sum(((idx >> k) & 1) << old_u for k, old_u in enumerate(perm))
                    for idx in range(8)
                ]
                ptpm = tpm[row_map][:, list(perm)]
                system = System(Substrate(ptpm), (0, 0, 0))
                ub = bounds.system_effect_perturbation_upper_bound(system)
                assert ub.certified
                assert ub.value == 0
                assert isinstance(ub.value, int)

            # Perturbing row 1 column B by 1 ULP removes the zero witness.
            perturbed = tpm.copy()
            perturbed[1, 1] = math.nextafter(perturbed[1, 1], 1.0)
            ub_pert = bounds.system_effect_perturbation_upper_bound(
                System(Substrate(perturbed), (0, 0, 0))
            )
            assert ub_pert.certified
            assert float(ub_pert) > 0.0

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    @pytest.mark.parametrize("include_total", [False, True])
    def test_bounds_random_full_and_background_conditioned_systems(
        self, preset, include_total
    ):
        rng = np.random.default_rng(20261218)
        with config.override(
            **preset,
            parallel=False,
            system_partition_include_total=include_total,
            single_micro_units_with_selfloops_have_phi=True,
        ):
            for trial in range(16):
                n = int(rng.integers(1, 5))
                tpm = rng.uniform(0.02, 0.98, size=(1 << n, n))
                state = tuple(int(x) for x in rng.integers(0, 2, size=n))
                substrate = Substrate(tpm)
                # Test full system and, when n >= 3, a proper backgrounded subset.
                subsets = [tuple(range(n))]
                if n >= 3:
                    subsets.append(tuple(range(n - 1)))
                for subset in subsets:
                    system = System(substrate, state, subset=subset)
                    ub = bounds.system_effect_perturbation_upper_bound(system)
                    assert ub.certified
                    phi = float(system.sia().phi)
                    assert phi <= float(ub), f"trial={trial} subset={subset}"

    def test_raw_phi_strategy_uses_unit_prefactor(self):
        rng = np.random.default_rng(77)
        tpm = rng.uniform(0.05, 0.95, size=(8, 3))
        system = System(Substrate(tpm), (0, 1, 0))
        with config.override(
            **presets.iit4_2023, sia_tie_resolution="PHI", parallel=False
        ):
            ub = bounds.system_effect_perturbation_upper_bound(system)
            assert ub.certified
            assert float(system.sia().phi) <= float(ub)
            # Prefactor is 1 under raw-phi minimization, 3 under normalized-phi.
            with config.override(sia_tie_resolution="NORMALIZED_PHI"):
                ub_norm = bounds.system_effect_perturbation_upper_bound(system)
            assert float(ub_norm) == pytest.approx(3.0 * float(ub), rel=1e-15)

    def test_singleton_respects_selfloop_option(self):
        tpm = np.array([[0.2], [0.8]])
        substrate = Substrate(tpm, cm=np.ones((1, 1), dtype=int))
        system = System(substrate, (0,))
        with config.override(
            **presets.iit4_2023, single_micro_units_with_selfloops_have_phi=True
        ):
            ub = bounds.system_effect_perturbation_upper_bound(system)
            assert float(ub) == pytest.approx(0.6, abs=1e-15)
            assert float(system.sia().phi) <= float(ub)
        with config.override(
            **presets.iit4_2023, single_micro_units_with_selfloops_have_phi=False
        ):
            ub_off = bounds.system_effect_perturbation_upper_bound(system)
            assert ub_off.value == 0

    def test_outward_rounding_for_non_dyadic_fraction(self):
        # 4 units with include_total=True multiplies min_sum by 16/3 (non-dyadic).
        tpm = np.full((16, 4), 0.25)
        for idx in range(16):
            for i in range(4):
                if (idx >> ((i - 1) % 4)) & 1:
                    tpm[idx, i] = 0.5
        system = System(Substrate(tpm), (0, 0, 0, 0))
        with config.override(**presets.iit4_2023, system_partition_include_total=True):
            ub = bounds.system_effect_perturbation_upper_bound(system)
            exact = Fraction(16, 3) * Fraction(1, 4)  # 4/3
            assert math.nextafter(float(ub), -math.inf) < exact <= float(ub)

    def test_background_is_held_in_the_given_state(self):
        # A and B copy each other while C is on, and turn off otherwise.
        rows = [[b and c, a and c, 0.5] for a, b, c in all_states(3)]
        system = System(
            Substrate(np.array(rows)),
            (1, 1, 0),
            subset=(0, 1),
            background_state=(1, 1, 1),
            background_conditioning="CONDITION_CURRENT_STATE",
        )
        with config.override(**presets.iit4_2023, parallel=False):
            assert float(system.sia().phi) == 2
            bound = bounds.system_effect_perturbation_upper_bound(system)
            assert float(bound) == 2

    def test_one_macro_unit(self):
        rng = np.random.default_rng(4)
        unit = MacroUnit((0, 1), 1, (0, 0, 0, 1))
        with config.override(**presets.iit4_2023, parallel=False):
            for _ in range(10):
                substrate = Substrate(rng.uniform(0.02, 0.98, size=(8, 3)))
                system = MacroSystem.from_micro(substrate, (unit,), ((1, 1, 0),))
                bound = bounds.system_effect_perturbation_upper_bound(system)
                assert 0 < float(system.sia().phi) <= float(bound)

    def test_systems_with_other_probabilities_are_rejected(self):
        system = examples.basic_system()
        partition = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
        no_background = System(
            system.substrate, system.state, subset=(0, 1), external_indices=()
        )
        with config.override(**presets.iit4_2023):
            for other, message in (
                (system.apply_partition(partition), "unpartitioned"),
                (no_background, "background"),
            ):
                with pytest.raises(ValueError, match=message):
                    bounds.system_effect_perturbation_upper_bound(other)

    def test_invalid_configurations_and_systems_rejected(self):
        system = examples.basic_system()
        with (
            config.override(**presets.iit4_2023, sia_tie_resolution="NEGATIVE_PHI"),
            pytest.raises(ValueError, match="NORMALIZED_PHI or PHI"),
        ):
            bounds.system_effect_perturbation_upper_bound(system)
        with (
            config.override(
                **presets.iit4_2023, system_partition_scheme="DIRECTED_BIPARTITION"
            ),
            pytest.raises(ValueError, match="DIRECTED_SET_PARTITION"),
        ):
            bounds.system_effect_perturbation_upper_bound(system)
        # Non-binary substrate rejected.
        factor = np.full((3, 3, 3), 1 / 3)
        ternary = System(Substrate(marginals=[factor, factor]), (0, 0))
        with (
            config.override(**presets.iit4_2023),
            pytest.raises(ValueError, match="binary"),
        ):
            bounds.system_effect_perturbation_upper_bound(ternary)
