"""Tests for the tolerant scalar predicates in ``pyphi.numerics``."""

import numpy as np
import pytest

import pyphi
from pyphi import numerics

TOL = 10 ** (-13)  # default config.numerics.precision == 13


def test_eq_within_tolerance():
    assert numerics.eq(0.5, 0.5 + 1e-14)
    assert numerics.eq(0.5, 0.5 - 1e-14)
    assert not numerics.eq(0.5, 0.5 + 1e-12)


def test_same_treats_a_missing_value_as_different_from_every_number():
    nan = float("nan")
    assert numerics.same(0.5, 0.5 + 1e-14)
    assert not numerics.same(0.5, 0.6)
    assert numerics.same(None, None)
    assert numerics.same(nan, float("nan"))
    for missing in (None, nan):
        assert not numerics.same(missing, 0.0)
        assert not numerics.same(0.0, missing)


def test_exact_positivity_and_the_decimal_tolerance_have_different_boundaries():
    tiny = np.nextafter(0.0, 1.0)
    above = np.nextafter(TOL, np.inf)
    with pyphi.config.override(precision=13):
        assert not numerics.strictly_positive(0.0)
        assert numerics.strictly_positive(tiny)
        assert not numerics.is_positive(tiny)
        assert numerics.eq(TOL, 0.0)
        assert not numerics.eq(above, 0.0)
        np.testing.assert_array_equal(
            numerics.eq_mask(np.array([TOL, above]), 0.0), [True, False]
        )


def test_probability_increase_uses_relative_precision_even_for_rare_events():
    p = 2.0**-900
    with pyphi.config.override(precision=6):
        assert numerics.probability_increase(p, 0.0)
        assert numerics.probability_increase(p, p / 2)
        assert not numerics.probability_increase(p / 2, p)
        assert not numerics.probability_increase(p, p)
        assert not numerics.probability_increase(p, p * (1 - 1e-7))


def test_relative_closeness_uses_the_reference_scale_and_includes_the_boundary():
    small = 2.0**-900
    ref = np.array([4.0, 3.0, -4.0, 0.0, 0.0, small, np.inf, np.nan])
    values = np.array([3.0, 4.0, -5.0, 0.0, small, 1.5 * small, 1.0, 1.0])
    np.testing.assert_array_equal(
        numerics.relatively_close(values, ref, rtol=0.25),
        [True, False, True, True, False, False, False, False],
    )


def test_eq_mask_uses_both_relative_scales_at_and_above_one():
    # The larger magnitude sets the relative tolerance. At precision 1,
    # the first pair differs by more than 0.1, the second by exactly 0.25.
    assert numerics.eq_mask(np.array([1.21]), 1.1, precision=1)[0]
    assert numerics.eq_mask(np.array([2.25]), 2.5, precision=1)[0]
    # Do not round the reference to the array's precision before comparing.
    one = np.array([1.0], dtype=np.float32)
    assert not numerics.eq_mask(one, 1.0 + 1e-9, precision=13)[0]
    # Rounding the reference's relative tolerance to float32 admits the
    # first value, which lies outside the radius of 0.3.
    values = np.array([2.69999999, 2.7])
    np.testing.assert_array_equal(
        numerics.eq_mask(values, np.float32(3.0), precision=1), [False, True]
    )


def test_unrepresentable_decimal_tolerance_reduces_to_exact_equality():
    # 10**-324 rounds to zero in binary64. Zero and its neighbor differ.
    values = np.array([0.0, np.nextafter(0.0, 1.0)])
    np.testing.assert_array_equal(
        numerics.eq_mask(values, 0.0, precision=324), [True, False]
    )
    with np.errstate(invalid="raise"):
        np.testing.assert_array_equal(
            numerics.eq_mask(np.array([2.0, np.inf]), 2.0, precision=324), [True, False]
        )


def test_extreme_values_compare_without_floating_point_exceptions():
    large = float(np.finfo(float).max)
    with np.errstate(over="raise", under="raise"):
        np.testing.assert_array_equal(
            numerics.eq_mask(np.array([large, -large]), large), [True, False]
        )
        assert not numerics.eq_mask(np.array([np.finfo(float).tiny]), 2.0)[0]


def test_positive_mask_preserves_the_decimal_threshold_for_float32():
    # The nearest float32 to 0.1 lies just above the decimal tolerance.
    values = np.array([0.1], dtype=np.float32)
    assert numerics.is_positive(values[0], precision=1)
    assert numerics.positive_mask(values, precision=1)[0]


def test_recorded_precision_takes_precedence_over_live_precision():
    with pyphi.config.override(precision=10):
        assert numerics.eq(0.5, 0.50001, precision=3)
        assert numerics.le(0.50001, 0.5, precision=3)
        assert numerics.is_zero(1e-5, precision=3)
        assert not numerics.is_positive(1e-5, precision=3)
        assert not numerics.le(0.50001, 0.5)
        assert numerics.is_positive(1e-5)


def test_eq_reads_config_at_call_time():
    with pyphi.config.override(precision=6):
        assert numerics.eq(0.5, 0.5 + 1e-9)
    assert not numerics.eq(0.5, 0.5 + 1e-9)


def test_is_zero():
    assert numerics.is_zero(0.0)
    assert numerics.is_zero(3.2e-16)  # summation-noise residue
    assert numerics.is_zero(-3.2e-16)
    assert not numerics.is_zero(1e-12)


def test_is_positive():
    assert numerics.is_positive(0.5)
    assert not numerics.is_positive(0.0)
    assert not numerics.is_positive(3.2e-16)  # noise is not positive
    assert not numerics.is_positive(-0.5)


def test_is_nonpositive():
    assert numerics.is_nonpositive(-0.5)
    assert numerics.is_nonpositive(0.0)
    assert not numerics.is_nonpositive(0.5)


def test_positive_mask_matches_elementwise_is_positive():
    rng = np.random.default_rng(20260710)
    values = np.concatenate(
        [
            rng.uniform(-1, 1, 100),
            np.array([0.0, 3.2e-16, -3.2e-16, 1e-13, 1e-12, -1e-12]),
        ]
    )
    mask = numerics.positive_mask(values)
    expected = np.array([numerics.is_positive(v) for v in values])
    np.testing.assert_array_equal(mask, expected)


def test_positive_mask_certain_node_surprisal():
    # -log2 of a float-noise near-1 probability is ~3e-16: mathematically
    # zero surprisal, must be masked out.
    surprisal = -np.log2(np.array([0.9999999999999998, 0.5, 0.25]))
    masked = surprisal[numerics.positive_mask(surprisal)]
    np.testing.assert_allclose(masked, [1.0, 2.0])


def test_round_to_precision():
    assert numerics.round_to_precision(0.5 + 4e-15) == round(0.5 + 4e-15, 13)
    with pyphi.config.override(precision=6):
        assert numerics.round_to_precision(0.1234567891) == pytest.approx(0.123457)


def test_eq_mask_matches_eq_elementwise():
    """eq_mask replicates eq (math.isclose semantics) exactly, including
    the non-finite special cases."""
    import numpy as np

    from pyphi import numerics

    values = np.array(
        [
            0.0,
            1e-14,
            1.0,
            1.0 - 1e-15,
            1e6,
            1e6 * (1 + 1e-14),
            -1.0,
            np.inf,
            -np.inf,
            np.nan,
        ]
    )
    for target in (1.0, 0.0, 1e6, -1.0, np.inf, np.nan):
        expected = [numerics.eq(v, target) for v in values]
        assert list(numerics.eq_mask(values, target)) == expected


def test_lt_requires_difference_beyond_tolerance():
    assert numerics.lt(0.5, 0.6)
    assert not numerics.lt(0.6, 0.5)
    # Within the tolerance of equal: neither strictly less nor greater.
    assert not numerics.lt(0.5, 0.5 + 1e-14)
    assert not numerics.lt(0.5 + 1e-14, 0.5)
    assert not numerics.lt(0.5, 0.5)


def test_le_accepts_tolerant_equality():
    assert numerics.le(0.5, 0.6)
    assert not numerics.le(0.6, 0.5)
    assert numerics.le(0.5, 0.5)
    # Within the tolerance of equal, in both directions.
    assert numerics.le(0.5, 0.5 + 1e-14)
    assert numerics.le(0.5 + 1e-14, 0.5)


def test_lt_le_trichotomy_with_eq():
    """For any pair, exactly one of lt(x, y), eq(x, y), lt(y, x) holds, and
    le is their union with eq."""
    pairs = [(0.5, 0.6), (0.6, 0.5), (0.5, 0.5), (0.5, 0.5 + 1e-14), (0.0, 1e-12)]
    for x, y in pairs:
        assert [numerics.lt(x, y), numerics.eq(x, y), numerics.lt(y, x)].count(True) == 1
        assert numerics.le(x, y) == (numerics.lt(x, y) or numerics.eq(x, y))


def test_lt_le_read_config_at_call_time():
    with pyphi.config.override(precision=6):
        assert not numerics.lt(0.5, 0.5 + 1e-9)
        assert numerics.le(0.5 + 1e-9, 0.5)
    assert numerics.lt(0.5, 0.5 + 1e-9)
    assert not numerics.le(0.5 + 1e-9, 0.5)


def test_lt_le_cast_numpy_scalars_to_bool():
    assert numerics.lt(np.float64(0.5), np.float64(0.6)) is True
    assert numerics.le(np.float64(0.6), np.float64(0.5)) is False


def test_explicit_precision_on_all_tolerant_helpers():
    with pyphi.config.override(precision=10):
        assert not numerics.lt(0.5, 0.50001, precision=3)
        assert numerics.lt(0.5, 0.50001)
        arr = np.array([0.0, 1e-5, 0.5, 0.50001])
        np.testing.assert_array_equal(
            numerics.eq_mask(arr, 0.5, precision=3), [False, False, True, True]
        )
        np.testing.assert_array_equal(
            numerics.positive_mask(arr, precision=3), [False, False, True, True]
        )
        assert numerics.round_to_precision(0.123456, precision=3) == pytest.approx(0.123)


def test_positive_mask_edge_cases_match_is_positive():
    values = np.array(
        [0.0, -0.0, 1e-13, 1e-13 * (1 + 1e-6), -1e-12, 1.0, 2.0, np.inf, -np.inf, np.nan]
    )
    for precision in (13, 6, 0):
        expected = np.array(
            [numerics.is_positive(float(v), precision=precision) for v in values]
        )
        np.testing.assert_array_equal(
            numerics.positive_mask(values, precision=precision), expected
        )
