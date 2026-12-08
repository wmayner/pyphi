"""Probability ratios outside the float range.

``log2(p / q)`` fails when the quotient ``p / q`` overflows, underflows or is
subnormal, although the logarithm itself is a modest finite number: two
positive probabilities then look like an impossible event (a difference of
zero) or an infinite one. These tests pin the finite values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyphi.measures import distribution as d

TINY = 2.0**-1074  # the smallest positive float64 (subnormal)
SMALL = 2.0**-1000


class TestPointwiseMutualInformation:
    def test_quotient_overflow_is_finite(self) -> None:
        # 0.5 / 2**-1074 overflows to inf; the logarithm is exactly 1073.
        assert d.pointwise_mutual_information(0.5, TINY) == 1073.0

    def test_quotient_underflow_is_finite(self) -> None:
        # 2**-1074 / 0.5 is subnormal; 2**-1074 / 2**10 underflows to zero.
        assert d.pointwise_mutual_information(TINY, 0.5) == -1073.0
        assert d.pointwise_mutual_information(TINY, 1.0) == -1074.0

    def test_subnormal_quotient_keeps_full_precision(self) -> None:
        # 3 * 2**-1074 against 1.0: the quotient is subnormal with two
        # significant bits, and its logarithm is log2(3) - 1074.
        assert d.pointwise_mutual_information(3 * TINY, 1.0) == pytest.approx(
            math.log2(3) - 1074, rel=1e-15
        )

    def test_exact_zero_is_zero(self) -> None:
        assert d.pointwise_mutual_information(0.0, 0.5) == 0.0
        assert d.pointwise_mutual_information(0.5, 0.0) == 0.0

    def test_ordinary_values_are_unchanged(self) -> None:
        rng = np.random.default_rng(5)
        for p, q in rng.random((50, 2)):
            assert d.pointwise_mutual_information(p, q) == math.log2(p / q)


class TestPointwiseMutualInformationVector:
    def test_extreme_ratios_are_finite(self) -> None:
        p = np.array([0.5, TINY, SMALL, 0.25, 0.0, 0.5])
        q = np.array([TINY, 0.5, 2.0**-10, 0.5, 0.5, 0.0])
        result = d.pointwise_mutual_information_vector(p, q)
        np.testing.assert_array_equal(result, [1073.0, -1073.0, -990.0, -1.0, 0.0, 0.0])

    def test_no_warning_is_raised(self) -> None:
        # The suite turns warnings into errors, so this also guards the
        # numpy overflow and divide warnings.
        p = np.array([0.5, TINY, 0.0])
        q = np.array([TINY, 0.5, 0.0])
        result = d.pointwise_mutual_information_vector(p, q)
        assert np.all(np.isfinite(result))

    def test_ordinary_values_are_bit_identical_to_log2_of_the_quotient(self) -> None:
        rng = np.random.default_rng(6)
        p = rng.random((4, 4))
        q = rng.random((4, 4))
        np.testing.assert_array_equal(
            d.pointwise_mutual_information_vector(p, q), np.log2(p / q)
        )


class TestGeneralizedIntrinsicDifference:
    def test_positive_probability_against_a_tiny_partitioned_one(self) -> None:
        # The partitioned probability is positive, so the difference is
        # finite and large; treated as an impossible event it would be 0.
        value = d.generalized_intrinsic_difference(
            np.array([0.5, 0.5]), np.array([TINY, 1.0]), np.array([0.5, 0.5])
        )
        np.testing.assert_allclose(value, [0.5 * 1073.0, -0.5])

    def test_exact_zero_is_still_zero(self) -> None:
        value = d.generalized_intrinsic_difference(
            np.array([0.5, 0.5]), np.array([0.0, 1.0]), np.array([0.5, 0.5])
        )
        np.testing.assert_allclose(value, [0.0, -0.5])


class TestInformationDensity:
    def test_overflowing_quotient_is_finite(self) -> None:
        density = d.information_density(np.array([0.5, 0.5]), np.array([TINY, 0.5]))
        np.testing.assert_allclose(density, [0.5 * 1073.0, 0.0])

    def test_conventions_at_zero_are_kept(self) -> None:
        density = d.information_density(np.array([0.0, 0.5]), np.array([0.5, 0.0]))
        assert density[0] == 0.0
        assert density[1] == math.inf

    def test_ordinary_values_match_the_definition(self) -> None:
        rng = np.random.default_rng(7)
        p = rng.random(8)
        q = rng.random(8)
        np.testing.assert_allclose(
            d.information_density(p, q), p * np.log2(p / q), rtol=1e-14
        )


class TestAbsolutePointwiseMutualInformation:
    """The measure returns |log₂(p/q)| at a state and never a large finite
    stand-in for infinity (``nan_to_num`` maps ``inf`` to about 1.8e308)."""

    def test_one_sided_zero_is_infinite(self) -> None:
        apmi = d.absolute_pointwise_mutual_information
        assert apmi(np.array([0.0, 1.0]), np.array([0.5, 0.5]), 0) == math.inf
        assert apmi(np.array([0.5, 0.5]), np.array([0.0, 1.0]), 0) == math.inf

    def test_both_zero_is_zero(self) -> None:
        apmi = d.absolute_pointwise_mutual_information
        assert apmi(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0) == 0.0

    def test_never_returns_the_largest_float(self) -> None:
        apmi = d.absolute_pointwise_mutual_information
        largest = float(np.finfo(np.float64).max)
        for p, q in [([0.0, 1.0], [0.5, 0.5]), ([0.5, 0.5], [0.0, 1.0])]:
            assert apmi(np.array(p), np.array(q), 0) != largest

    def test_finite_values(self) -> None:
        apmi = d.absolute_pointwise_mutual_information
        assert apmi(np.array([0.25, 0.75]), np.array([0.5, 0.5]), 0) == 1.0
        assert apmi(np.array([0.5, 0.5]), np.array([0.25, 0.75]), 0) == 1.0
        assert apmi(np.array([0.5, 0.5]), np.array([TINY, 1.0]), 0) == 1073.0
        assert apmi(np.array([TINY, 1.0]), np.array([0.5, 0.5]), 0) == 1073.0

    def test_registered_measure_is_reachable(self) -> None:
        measure = d.stateful_distribution_measures["APMI"]
        assert measure(np.array([0.25, 0.75]), np.array([0.5, 0.5]), state=1) == (
            pytest.approx(math.log2(1.5))
        )

    def test_multidimensional_state_index(self) -> None:
        p = np.array([[0.1, 0.2], [0.3, 0.4]])
        q = np.array([[0.4, 0.3], [0.2, 0.1]])
        assert d.absolute_pointwise_mutual_information(p, q, (1, 0)) == (
            pytest.approx(abs(math.log2(0.3 / 0.2)))
        )
