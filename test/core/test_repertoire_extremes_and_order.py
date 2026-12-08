"""Repertoires at the edge of the float range, and the order of candidate
purviews.

A product of positive probabilities is positive: the event is possible,
however improbable. In floating point such a product can underflow to zero or
to a subnormal number that kept only a few significant bits, which makes a
possible event look impossible or distorts a repertoire.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import examples
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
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
        mechanism = system.node_indices
        for direction in Direction.both():
            purviews = ra.potential_purviews(system, direction, mechanism)
            assert purviews == tuple(sorted(purviews, key=lambda p: (len(p), p)))
            assert len(set(purviews)) == len(purviews)
