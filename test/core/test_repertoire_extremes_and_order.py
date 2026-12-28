"""Repertoires at the edge of the float range, and the order of candidate
purviews.

A product of positive probabilities is positive: the event is possible,
however improbable. In floating point such a product can underflow to zero or
to a subnormal number that kept only a few significant bits, which makes a
possible event look impossible or distorts a repertoire.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm import _unit_ops
from pyphi.direction import Direction
from pyphi.formalism import iit4
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import complete_joint_partition
from test.conftest import IIT_4_CONFIG

SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)


class TestProbabilityProduct:
    def test_ordinary_product_is_unchanged(self) -> None:
        probabilities = [0.5, 0.25, 0.1]
        assert ra._probability_product(probabilities) == float(np.prod(probabilities))

    def test_zero_factor_gives_zero(self) -> None:
        assert ra._probability_product([1e-200, 0.0, 1e-200]) == 0.0

    def test_underflow_of_positive_factors_raises(self) -> None:
        with pytest.raises(FloatingPointError, match="not zero"):
            ra._probability_product([1e-200, 1e-200])

    def test_true_zero_after_underflowing_prefix(self) -> None:
        with np.errstate(under="raise"):
            assert ra._probability_product([1e-200, 1e-200, 0.0]) == 0.0
            with pytest.raises(FloatingPointError, match="not zero"):
                ra._probability_product([1e-200, 1e-200, 1.0])

    def test_subnormal_product_raises(self) -> None:
        # 1e-310 is positive but subnormal: it has lost significant bits.
        with pytest.raises(FloatingPointError):
            ra._probability_product([1e-155, 1e-155])

    def test_smallest_normal_product_is_returned(self) -> None:
        assert ra._probability_product([SMALLEST_NORMAL, 1.0]) == SMALLEST_NORMAL


class TestRescaledProduct:
    def test_keeps_ratios_of_a_product_below_the_float_range(self) -> None:
        a = np.array([[1e-200, 2e-200], [3e-200, 0.0]])
        b = np.array([[1e-200], [4e-200]])
        # The plain product underflows to zero everywhere.
        assert not (a * b).any()
        product = ra._rescaled_product((2, 2), [a, b])
        np.testing.assert_allclose(
            product / product.max(), [[1 / 12, 2 / 12], [1.0, 0.0]], rtol=1e-15
        )
        assert 0.5 <= product.max() < 1.0

    def test_zero_where_a_factor_is_zero(self) -> None:
        product = ra._rescaled_product(
            (3,), [np.array([0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.0])]
        )
        assert product[0] > 0
        assert product[1] == 0.0
        assert product[2] == 0.0

    def test_all_zero_product_is_zeros(self) -> None:
        product = ra._rescaled_product(
            (2,), [np.array([0.0, 0.5]), np.array([0.5, 0.0])]
        )
        np.testing.assert_array_equal(product, [0.0, 0.0])

    def test_matches_the_plain_product_in_the_ordinary_range(self) -> None:
        rng = np.random.default_rng(8)
        factors = [rng.random((2, 3, 2)) for _ in range(4)]
        plain = np.prod(factors, axis=0)
        product = ra._rescaled_product((2, 3, 2), factors)
        np.testing.assert_allclose(
            product / product.sum(), plain / plain.sum(), rtol=1e-14
        )


def _improbable_state_substrate(scale: float) -> Substrate:
    """Two units whose probability of being ON is ``scale * (1 + s₀)`` and
    ``scale * (1 + 2 s₁)`` given the previous state ``(s₀, s₁)``."""
    f0 = np.zeros((2, 2, 2))
    f1 = np.zeros((2, 2, 2))
    for s0, s1 in itertools.product(range(2), repeat=2):
        p0 = scale * (1 + s0)
        p1 = scale * (1 + 2 * s1)
        f0[s0, s1] = [1 - p0, p0]
        f1[s0, s1] = [1 - p1, p1]
    return Substrate(marginals=[f0, f1])


# The cause repertoire of the state (ON, ON) over both units is proportional
# to (1 + s₀)(1 + 2 s₁), whatever the scale.
EXPECTED_CAUSE_REPERTOIRE = np.array([[1.0, 3.0], [2.0, 6.0]]) / 12


@pytest.mark.parametrize("scale", [1e-3, 1e-100, 1e-155, 1e-158, 1e-160, 1e-161])
def test_cause_repertoire_is_exact_when_the_likelihood_product_is_subnormal(
    scale: float,
) -> None:
    # From a scale of about 1e-155 the product of the two likelihoods is
    # subnormal; normalizing it directly gives errors from 2e-8 (scale
    # 1e-158) to 2e-2 (scale 1e-161).
    with IIT_4_CONFIG:
        system = System(_improbable_state_substrate(scale), (1, 1))
        repertoire = system.cause_repertoire((0, 1), (0, 1))
    np.testing.assert_allclose(
        repertoire.squeeze(), EXPECTED_CAUSE_REPERTOIRE, rtol=0, atol=1e-14
    )
    assert repertoire.sum() == pytest.approx(1.0, abs=1e-14)


def test_unrepresentable_partitioned_probability_raises_instead_of_zero() -> None:
    # The probability of (ON, ON) after the state (ON, ON) is 6e-320:
    # positive, but below the smallest normal float. Reported as an ordinary
    # number it would be compared by ratio with only a few significant bits.
    with IIT_4_CONFIG:
        system = System(_improbable_state_substrate(1e-160), (1, 1))
        with pytest.raises(FloatingPointError, match="smallest normal float"):
            system.find_mip(Direction.EFFECT, (0, 1), (0, 1))


def _rare_pair(k: int) -> System:
    """Each unit is twice as likely to turn on after (1, 1)."""
    tpm = np.full((4, 2), 2.0**-k)
    tpm[-1] *= 2
    return System(Substrate(tpm), (1, 1))


@pytest.mark.parametrize("k", [3, 537, 538, 700])
@pytest.mark.parametrize("states", [None, [(0, 0), (1, 1)]])
def test_rare_cause_specification_is_scale_invariant(k, states):
    # The forward likelihoods are proportional to (1, 1, 1, 4). At k=537
    # their mean rounds to twice the smallest subnormal. At k=700 all
    # four likelihoods round to zero.
    pair = (0, 1)
    with IIT_4_CONFIG:
        system = _rare_pair(k)
        spec = system.intrinsic_specification(
            Direction.CAUSE,
            pair,
            pair,
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            states=states,
        )
        raw = system.forward_repertoire(Direction.CAUSE, pair, pair)
    assert [s.state for s in spec.ties] == [(1, 1)]
    assert spec.intrinsic_specification == pytest.approx(4 / 7 * math.log2(16 / 7))
    assert spec.runner_up_state == (0, 0)
    assert spec.runner_up_intrinsic_specification == pytest.approx(math.log2(4 / 7) / 7)
    np.testing.assert_array_equal(spec.repertoire, raw)
    np.testing.assert_array_equal(spec.unconstrained_repertoire, raw.mean())


def test_normal_total_with_subnormal_mean_rescales_dense_and_compact_causes():
    factors = 1.01 + np.arange(4) / 9
    tpm = np.column_stack([factors, factors]) * 2.0**-512
    pair = (0, 1)
    expected = (factors * factors).reshape((2, 2), order="F")
    expected /= expected.sum()
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), (1, 1))
        dense = system.cause_repertoire(pair, pair)
        raw, compact, _ = ra.compact_cause_repertoire_bundle(system, pair, pair)
    assert raw.mean() < SMALLEST_NORMAL <= raw.sum()
    np.testing.assert_array_equal(dense, expected)
    np.testing.assert_array_equal(compact, expected)


@pytest.mark.parametrize(
    "weights",
    [(0, 0, 0, 1), (0, 0, 1, 3), (0, 1, 1, 1), (1, 0, 0, 0)],
)
def test_noising_an_input_preserves_support_at_the_least_subnormal(weights):
    # Averaging the two rows for the noised input can lose half the least
    # positive float before any product. Their sums give the same posterior.
    tpm = np.column_stack((np.array(weights) * 2.0**-1074, np.full(4, 0.5)))
    pair = (0,)
    sums = np.array(weights).reshape(2, 2).sum(axis=0)
    expected = sums / sums.sum()
    cause = Direction.CAUSE
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), (1, 0))
        dense = system.cause_repertoire(pair, pair)
        _, compact, _ = ra.compact_cause_repertoire_bundle(system, pair, pair)
        spec = system.intrinsic_specification(
            cause, pair, pair, specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE"
        )
        for state, count in enumerate(sums):
            if count:
                with pytest.raises(FloatingPointError, match="smallest normal"):
                    ra.checked_forward_probability(system, cause, pair, pair, (state,))
            else:
                assert (
                    ra.checked_forward_probability(system, cause, pair, pair, (state,))
                    == 0.0
                )
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.find_mip(cause, pair, pair)
    np.testing.assert_array_equal(dense.squeeze(), expected)
    np.testing.assert_array_equal(compact, expected)
    assert spec.state == (int(expected.argmax()),)
    assert spec.intrinsic_specification == pytest.approx(
        expected.max() * math.log2(2 * expected.max())
    )


def test_underflow_does_not_create_a_spurious_zero_mip():
    pair = (0, 1)
    with IIT_4_CONFIG:
        normal = _rare_pair(3).find_mip(Direction.CAUSE, pair, pair)
        assert normal.phi == pytest.approx(4 / 7 * math.log2(64 / 25))
        system = _rare_pair(700)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.find_mip(Direction.CAUSE, pair, pair)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.mic(pair, purviews=[(0,), (1,), pair])


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_underflow_inside_one_part_is_detected(direction):
    pair = (0, 1)
    with IIT_4_CONFIG:
        system = _rare_pair(700)
        cut = complete_joint_partition(pair, pair)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.partitioned_repertoire(
                direction,
                cut,
                mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
                state=(1, 1),
            )


def test_zero_in_another_part_still_makes_the_event_impossible():
    tpm = np.full((8, 3), 2.0**-700)
    tpm[:, 2] = np.arange(8) < 4
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), (1, 1, 1))
        cut = JointPartition(Part((0, 1), ()), Part((2,), (2,)))
        assert (
            system.partitioned_repertoire(
                Direction.CAUSE,
                cut,
                mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
                state=(1,),
            )
            == 0.0
        )


@pytest.mark.parametrize("k", [3, 512, 537, 538, 700])
def test_system_cut_keeps_the_ratio_below_the_smallest_normal(k):
    # Intact p = 4 * 2**(-2*k), while the cut retains only 3/4 of p.
    cause = Direction.CAUSE
    gid = generalized_intrinsic_difference
    with IIT_4_CONFIG:
        system = _rare_pair(k)
        state = iit4.system_intrinsic_specification(
            system, specification_measure=gid, directions=[cause]
        )
        cut = DirectedBipartition(cause, (0,), (1,))
        value = iit4.integration_value(cause, system, cut, state, system_measure=gid)
        diff = iit4.intrinsic_differentiation_value(cause, system, (1, 1))
    assert value.phi == pytest.approx(4 / 7 * math.log2(4 / 3), abs=1e-14, rel=0)
    assert diff == pytest.approx(math.log2(7 / 4), abs=1e-14, rel=0)


def test_cut_rounding_a_positive_factor_to_zero_does_not_hide_underflow():
    # Cutting 1 -> 0 averages the positive intact likelihood with zero.
    # The cut system alone has lost support. The intact system retains it.
    tpm = np.column_stack(((np.arange(4) >> 1) * 2.0**-1074, np.ones(4)))
    cause = Direction.CAUSE
    gid = generalized_intrinsic_difference
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), (1, 1))
        state = iit4.system_intrinsic_specification(
            system, specification_measure=gid, directions=[cause]
        )
        cut = DirectedBipartition(Direction.EFFECT, (1,), (0,))
        value = iit4.integration_value(cause, system, cut, state, system_measure=gid)
    assert value.phi == pytest.approx(0.5, abs=1e-14, rel=0)


@pytest.mark.parametrize("n", [2, 66])
@pytest.mark.parametrize("mode", ["EXACT", "UPPER_BOUND"])
def test_cause_ratios_survive_rounding_the_background_marginal(n, mode):
    # Unit 0 fires with probability t on XOR. Summing its likelihood over
    # its two past states gives t for either background. The background
    # posterior is therefore (3/4, 1/4), by the last unit's likelihood.
    t = 2.0**-1074
    p = np.array([[0.0, t], [t, 0.0]])
    factors = [np.stack((1 - p, p), axis=-1)]
    factors.extend(np.array([0.0, 1.0]) for _ in range(n - 2))
    factors.append(np.array([[0.25, 0.75], [0.75, 0.25]]))
    parents = [(0, n - 1), *[() for _ in range(n - 2)], (n - 1,)]
    substrate = Substrate.from_factors(factors, parents=parents)
    unit = (0,)
    cause = Direction.CAUSE
    with (
        IIT_4_CONFIG,
        config.override(
            background_conditioning="CAUSAL_MARGINALIZATION", mip_search=mode
        ),
    ):
        system = System(substrate, (1,) * n, subset=unit)
        raw = system.proper_cause_marginal.compact_factor(0)[..., 1]
        # t/4 and 3t/4 round to 0 and t. Both events are possible.
        np.testing.assert_array_equal(raw, [0.0, t])
        _, compact, _ = ra.compact_cause_repertoire_bundle(system, unit, unit)
        np.testing.assert_allclose(compact, [0.25, 0.75], atol=1e-15, rtol=0)
        if n == 2:
            dense = system.cause_repertoire(unit, unit)
            np.testing.assert_allclose(dense.squeeze(), compact, atol=1e-15, rtol=0)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            ra.checked_forward_probability(system, cause, unit, unit, (0,))
        with pytest.raises(FloatingPointError, match="smallest normal"):
            system.find_mip(cause, unit, unit)
        result = system.sia(directions=[cause])
    assert result.system_state.cause.state == (1,)
    assert result.phi == pytest.approx(0.75 * math.log2(1.5), abs=1e-14, rel=0)


@pytest.mark.parametrize("cut", [False, True])
def test_cause_likelihood_before_averaging_a_free_or_cut_input(cut):
    # The two means are t/2 and 3t/2. Rounding first gives 0 and 2t.
    tpm = np.column_stack((np.array([0, 0, 1, 3]) * 2.0**-1074, np.ones(4)))
    unit = (0,)
    with (
        IIT_4_CONFIG,
        config.override(background_conditioning="CONDITION_CURRENT_STATE"),
    ):
        system = System(
            Substrate(tpm), (1, 1), subset=(0, 1) if cut else unit, external_indices=()
        )
        if cut:
            system = system.apply_partition(
                DirectedBipartition(Direction.EFFECT, (1,), (0,))
            )
        dense = system.cause_repertoire(unit, unit)
        _, compact, _ = ra.compact_cause_repertoire_bundle(system, unit, unit)
        with pytest.raises(FloatingPointError, match="smallest normal"):
            ra.checked_forward_probability(system, Direction.CAUSE, unit, unit, (0,))
    np.testing.assert_array_equal(dense.squeeze(), [0.25, 0.75])
    np.testing.assert_array_equal(compact, [0.25, 0.75])


def test_partition_shares_unrounded_marginals_on_convention_switch():
    tpm = np.ones((8, 3))
    tpm[:, 0] = 2.0**-1074 * np.array([0, 1, 0, 1, 1, 0, 1, 0])
    tpm[:, 2] = [0.75] * 4 + [0.25] * 4
    with IIT_4_CONFIG:
        with config.override(background_conditioning="CONDITION_CURRENT_STATE"):
            system = System(Substrate(tpm), (1, 1, 1), subset=(0, 1))
            child = system.apply_partition(
                DirectedBipartition(Direction.EFFECT, (0,), (1,))
            )
        with config.override(background_conditioning="CAUSAL_MARGINALIZATION"):
            # Materialize the new convention on the child first.
            for s in (child, system):
                post = s.cause_repertoire((0,), (0,))
                np.testing.assert_array_equal(post.squeeze(), [0.25, 0.75])


def test_compact_averaging_cannot_give_a_reducible_effect_positive_phi():
    # All 14 inputs affect the output. The only two perturbations cancel
    # when averaged over the first axis. The complete cut thus has φ = 0.
    # Summing all 16,384 rows together risks a spurious positive value
    # at precision 13 on the larger substrate.
    n = 66
    inputs = (*range(13), n - 1)
    p = np.broadcast_to([0.1, 0.9], (2,) * 14 + (2,)).copy()
    p[(0,) * 14] += (1 / 16, -1 / 16)
    p[(1,) + (0,) * 13] += (-1 / 16, 1 / 16)
    factors = [p] + [np.array([0.0, 1.0])] * (n - 1)
    substrate = Substrate.from_factors(factors, parents=[inputs] + [()] * (n - 1))
    with IIT_4_CONFIG, config.override(precision=13, shortcircuit_sia=True):
        system = System(substrate, (1,) * n, subset=inputs)
        np.testing.assert_array_equal(
            ra.compact_effect_repertoire(system, (), (0,)), [0.1, 0.9]
        )
        result = system.find_mip(Direction.EFFECT, inputs, (0,))
        assert result.phi == 0
        assert result.signed_phi == 0


def test_wide_mean_preserves_each_output_across_blocks(monkeypatch):
    # Force nested blocks and a final partial block on a strided array.
    n = 129
    x = np.linspace(0.0, 1.0, 2 * 5 * n).reshape(2, 5, n)
    table = np.stack([x, 1 - x], axis=-1)[:, :, ::-1]
    table.setflags(write=False)
    monkeypatch.setattr(_unit_ops, "_SUM_BLOCK_BYTES", 3 * n * table.itemsize)
    actual = _unit_ops.marginalize_out(table, (2,))
    for i in range(2):
        by_letter = _unit_ops.marginalize_out(table[..., i], (2,))
        np.testing.assert_array_equal(actual[..., i], by_letter)
        for row, mean in zip(table[..., i].reshape(-1, n), by_letter.flat, strict=True):
            assert mean == pytest.approx(math.fsum(row) / n, rel=1e-15, abs=0)


def test_compact_means_match_the_input_order_for_causes_and_shared_effects():
    # Both targets take input 0. Marginalizing the other inputs before
    # summing over 0 must match the ordinary per-unit calculation.
    rng = np.random.default_rng(12345)
    n = 6
    units = tuple(range(n))
    outputs = (0, 1)
    p = rng.uniform(0.1, 0.9, (2,) * n)
    first = np.stack((1.0 - p, p), axis=-1)
    factors = [first, first] + [np.array([0.5, 0.5])] * (n - 2)
    substrate = Substrate.from_factors(factors, parents=[units, units] + [()] * (n - 2))
    with IIT_4_CONFIG:
        system = System(substrate, (1,) * n)
        means = first
        for axis in range(1, n):
            means = means.mean(axis=axis, keepdims=True)
        means = means.reshape(2, 2)
        forward, _, _ = ra.compact_cause_repertoire_bundle(system, outputs, (0,))
        np.testing.assert_array_equal(forward, means[:, 1] ** 2)
        expected = (np.outer(means[0], means[0]) + np.outer(means[1], means[1])) / 2
        joint = ra.compact_unconstrained_forward_effect_repertoire(system, (0,), outputs)
        np.testing.assert_array_equal(joint, expected)


class TestPotentialPurviewOrder:
    """The search for a maximally irreducible cause or effect reports the
    first of several purviews tied at the maximum, so the order of the
    candidates is part of the result."""

    @pytest.mark.parametrize("direction", list(Direction.both()))
    def test_order_is_by_size_then_lexicographic(self, direction) -> None:
        system = examples.basic_system()
        for mechanism in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]:
            purviews = ra.potential_purviews(system, direction, mechanism)
            assert purviews == tuple(sorted(purviews, key=lambda p: (len(p), p)))

    @pytest.mark.parametrize("direction", list(Direction.both()))
    def test_order_does_not_depend_on_the_order_of_explicit_purviews(
        self, direction
    ) -> None:
        system = examples.basic_system()
        explicit = [(0, 1, 2), (2,), (0, 1), (1,), (0, 2), (0,), (1, 2)]
        reference = ra.potential_purviews(system, direction, (0, 1), purviews=explicit)
        assert reference == tuple(sorted(reference, key=lambda p: (len(p), p)))
        for permutation in itertools.islice(itertools.permutations(explicit), 0, 60):
            assert (
                ra.potential_purviews(
                    system, direction, (0, 1), purviews=list(permutation)
                )
                == reference
            )

    def test_order_on_a_larger_system(self) -> None:
        system = examples.rule154_system()
        mechanism = system.unit_indices
        for direction in Direction.both():
            purviews = ra.potential_purviews(system, direction, mechanism)
            assert purviews == tuple(sorted(purviews, key=lambda p: (len(p), p)))
            assert len(set(purviews)) == len(purviews)
