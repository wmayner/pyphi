"""Probability ratios outside the float range.

``log2(p / q)`` fails when the quotient ``p / q`` overflows, underflows or is
subnormal, although the logarithm itself is a modest finite number: two
positive probabilities then look like an impossible event (a difference of
zero) or an infinite one. These tests pin the finite values.
"""

from __future__ import annotations

import math
from decimal import Decimal
from decimal import getcontext
from fractions import Fraction

import numpy as np
import pytest

import pyphi
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.measures import distribution as d

TINY = 2.0**-1074  # the smallest positive float64 (subnormal)
SMALL = 2.0**-1000


def _exact_log2_ratio(p: float, q: float) -> float:
    """Reference log₂(p / q) computed in 60-digit decimal arithmetic."""
    getcontext().prec = 60
    dp, dq = Decimal.from_float(p), Decimal.from_float(q)
    return float((dp / dq).ln() / Decimal(2).ln())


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

    def test_ordinary_values_are_accurate(self) -> None:
        rng = np.random.default_rng(5)
        for p, q in rng.random((50, 2)):
            got = d.pointwise_mutual_information(float(p), float(q))
            ratio = float(p) / float(q)
            if 0.5 < ratio < 2.0:
                exact = _exact_log2_ratio(float(p), float(q))
                assert abs(got - exact) <= 2 * math.ulp(exact)
            else:
                assert got == math.log2(ratio)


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

    def test_ordinary_values_match_exact_log2_ratio(self) -> None:
        rng = np.random.default_rng(6)
        p = rng.random((4, 4))
        q = rng.random((4, 4))
        got = d.pointwise_mutual_information_vector(p, q)
        ratio = p / q
        outside = ~((ratio > 0.5) & (ratio < 2.0))
        np.testing.assert_array_equal(got[outside], np.log2(ratio[outside]))
        for idx in zip(*np.where(~outside), strict=True):
            exact = _exact_log2_ratio(float(p[idx]), float(q[idx]))
            assert abs(float(got[idx]) - exact) <= 2 * math.ulp(exact)


class TestNearUnityLog2Ratio:
    """Near p == q, Sterbenz-exact log1p((p - q) / q) / ln(2) avoids the
    catastrophic relative precision loss of log2(p / q)."""

    @pytest.mark.parametrize("exp", [20, 35, 45, 50, 52])
    def test_near_unity_scalar_and_vector_stay_within_two_ulps(self, exp: int) -> None:
        q = 0.7596543210987654
        p = q * (1.0 + 2.0**-exp)
        exact = _exact_log2_ratio(p, q)
        ulp = math.ulp(exact)
        scalar = d.pointwise_mutual_information(p, q)
        vec = float(
            d.pointwise_mutual_information_vector(np.array([p]), np.array([q]))[0]
        )
        assert abs(scalar - exact) <= 2 * ulp
        assert abs(vec - exact) <= 2 * ulp
        # Both positive and negative near-unity sides preserve sign and precision.
        exact_inv = _exact_log2_ratio(q, p)
        assert abs(d.pointwise_mutual_information(q, p) - exact_inv) <= 2 * math.ulp(
            exact_inv
        )

    @pytest.mark.parametrize(
        ("p", "q"),
        [
            (2.0, math.nextafter(2.0, 0.0)),  # naive log2(p/q) is off by 100% (2x)
            (math.nextafter(1.5, 2.0), 1.5),  # naive log2(p/q) is off by 50%
        ],
    )
    def test_one_ulp_separated_floats_avoid_quotient_amplification(
        self, p: float, q: float
    ) -> None:
        exact = _exact_log2_ratio(p, q)
        assert abs(math.log2(p / q) - exact) / exact > 0.4
        scalar = d.pointwise_mutual_information(p, q)
        vec = float(
            d.pointwise_mutual_information_vector(np.array([p]), np.array([q]))[0]
        )
        assert abs(scalar - exact) <= 2 * math.ulp(exact)
        assert abs(vec - exact) <= 2 * math.ulp(exact)

    def test_iterated_singleton_matches_exact_ratio_on_stored_tpm(self) -> None:
        # 26-step iterated single-unit TPM: naive log2(p / q) loses ~12 bits
        # (~7.3247e-14 vs exact 7.3198e-14 on the stored float64 probabilities).
        q = Fraction(81, 256)
        a, b = Fraction(1), Fraction(0)
        for _ in range(26):
            a, b = q * (1 - a), q * (1 - b)
        tpm = np.array([[float(a)], [float(b)]])
        fa, fb = Fraction.from_float(float(a)), Fraction.from_float(float(b))
        p_eff = 1 - fb
        q_eff = (2 - fa - fb) / 2
        exact_stored = float(p_eff) * math.log1p(float(p_eff / q_eff - 1)) / math.log(2)
        with config.override(
            **presets.iit4_2023,
            precision=13,
            shortcircuit_sia=False,
            single_micro_nodes_with_selfloops_have_phi=True,
        ):
            system = pyphi.System(
                pyphi.Substrate(tpm, cm=np.ones((1, 1), dtype=int)), (1,)
            )
            sia = system.sia()
        assert float(sia.phi) == pytest.approx(exact_stored, rel=1e-13, abs=0.0)

    def test_paired_near_zero_positivity_boundary_regression(self) -> None:
        # Paired near-zero regression: exact-zero 3-unit system vs genuinely
        # positive noisy COPY (p = 1/2 + 2^-50) whose exact phi_s is ~1.28e-15.
        p = 0.5 + 2.0**-50
        copy_tpm = np.array([[1.0 - p], [p]])
        exact_copy_phi = p * _exact_log2_ratio(2.0 * p, 1.0)
        with config.override(
            **presets.iit4_2023,
            precision=13,
            shortcircuit_sia=False,
            single_micro_nodes_with_selfloops_have_phi=True,
        ):
            copy_sia = pyphi.System(
                pyphi.Substrate(copy_tpm, cm=np.ones((1, 1), dtype=int)), (0,)
            ).sia()
        assert float(copy_sia.phi) == pytest.approx(exact_copy_phi, rel=1e-14, abs=0.0)
        assert not pyphi.numerics.is_positive(float(copy_sia.phi), precision=13)
        assert pyphi.numerics.is_positive(float(copy_sia.phi), precision=16)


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
