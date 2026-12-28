"""Sums of floats as exact integers, and sums over the subsets of a set of values.

Each sum over subsets is compared with the same sum taken subset by subset.
"""

import itertools
import math
import random
from fractions import Fraction

import pytest

from pyphi import combinatorics

SEED = 20261207

FLOATS = [
    0.0,
    math.ulp(0.0),
    3 * math.ulp(0.0),
    2.0**-1022,
    1e-300,
    0.1,
    1 / 3,
    1.0,
    2.0**53 + 2,
    1e300,
    math.nextafter(math.inf, 0.0),
]


def exact(total):
    """Return the value of an integer from ``to_integer``."""
    return Fraction(total, 2**1074)


@pytest.mark.parametrize("value", FLOATS)
def test_a_float_becomes_an_integer_without_rounding(value):
    total = combinatorics.to_integer(value)
    assert exact(total) == Fraction(value)
    assert combinatorics.to_float(total) == value
    mantissa, exponent = combinatorics.to_scaled(total)
    assert (mantissa, exponent) == math.frexp(value)


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_a_float_that_is_not_finite_has_no_integer(value):
    with pytest.raises((OverflowError, ValueError)):
        combinatorics.to_integer(value)


def test_sums_are_rounded_once():
    # 2⁵³ + 1 lies halfway between two floats, and the even one is taken. Anything more
    # than that, however little, makes the other one the nearest.
    halfway = combinatorics.to_integer(2.0**53) + combinatorics.to_integer(1.0)
    above = halfway + combinatorics.to_integer(math.ulp(0.0))
    assert combinatorics.to_float(halfway) == 2.0**53
    assert combinatorics.to_float(above) == 2.0**53 + 2
    assert combinatorics.to_scaled(halfway) == math.frexp(2.0**53)
    assert combinatorics.to_scaled(above) == math.frexp(2.0**53 + 2)
    # The mantissa of 2⁵⁴ − 1 is rounded up to 1.
    total = combinatorics.to_integer(1.0) * (2**54 - 1)
    assert combinatorics.to_scaled(total) == (0.5, 55)


def test_sums_and_counts_too_large_for_a_float():
    total = combinatorics.to_integer(0.75) * 2**2000
    assert combinatorics.to_float(total) == math.inf
    assert combinatorics.to_scaled(total) == (0.75, 2000)
    assert combinatorics.to_float(total, 2**2001) == 0.375
    assert combinatorics.to_float(combinatorics.to_integer(0.7) * 9, 9) == 0.7


def minima_by_size(values):
    """Add the smallest value of every subset, one by one."""
    return {
        size: sum(map(min, itertools.combinations(values, size)))
        for size in range(2, len(values) + 1)
    }


def test_sums_over_subsets_match_enumeration():
    rng = random.Random(SEED)
    for _ in range(200):
        values = [rng.choice([0, 1, 5, 10**30, rng.randrange(100)]) for _ in range(8)]
        values = values[: rng.randint(0, 8)]
        expected = minima_by_size(values)
        assert combinatorics.sums_of_minima_by_size(values) == expected
        assert combinatorics.sum_of_minima(values) == sum(expected.values())


@pytest.mark.parametrize("n", [999, 1000, 1001, 2500])
def test_sum_over_the_subsets_of_many_values(n):
    rng = random.Random(SEED + n)
    values = [rng.randrange(2**60) for _ in range(n)]
    # The k-th largest value is the smallest one in 2ᵏ⁻¹ − 1 subsets of two or more.
    expected = sum(
        value * (2**above - 1)
        for above, value in enumerate(sorted(values, reverse=True))
    )
    assert combinatorics.sum_of_minima(values) == expected


def test_sum_at_the_size_of_a_17_unit_structure():
    """All 2¹⁷ − 1 mechanisms of 17 units can specify the same unit."""
    n = 2**17 - 1
    total = combinatorics.sum_of_minima([combinatorics.to_integer(0.5)] * n)
    assert exact(total) == Fraction(2**n - n - 1, 2)
    assert combinatorics.to_scaled(total) == (0.5, n)
