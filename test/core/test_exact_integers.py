"""Tests of tables of floats that are converted to exact integers."""

from fractions import Fraction

import numpy as np
import pytest

from pyphi.core.tpm import _dyadic


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 1.0, 0.5, 0.1, 1 / 3, 1 - 2**-53],
        [0.0, 5e-324, 2.0**-1022, 1e-300, 2**-53, 1.0],
        [0.0, 3.0, 8.0, -0.75, -1e-300, 1e300],
        [0.0] * 6,
    ],
)
def test_integers_over_their_divisor_are_the_floats(values):
    table = np.array(values).reshape(2, 3)
    numerators, divisor = _dyadic.integers(table)
    assert numerators.shape == table.shape
    exact = [Fraction(int(n), divisor) for n in numerators.flat]
    assert exact == [Fraction(value) for value in values]
    # NumPy's own integers would overflow in a product.
    assert {type(n) for n in numerators.flat} == {int}


def test_divisor_is_the_smallest_power_of_two():
    """Small numbers keep the exact products of many tables fast."""
    numerators, divisor = _dyadic.integers(np.array([0.25, 0.5, 0.0, 1.0]))
    assert numerators.tolist() == [1, 2, 0, 4]
    assert divisor == 4


def test_larger_probability_of_a_binary_unit_is_one_minus_the_smaller():
    """As floats, 1 − 5e−324 is 1."""
    small = np.array([0.0, 0.1, 5e-324, 0.5])
    table = np.stack([small, 1 - small], axis=-1)
    numerators, divisor = _dyadic.integers(_dyadic.binary(table))
    assert [Fraction(int(n), divisor) for n in numerators[:, 0]] == [
        Fraction(value) for value in small.tolist()
    ]
    assert (numerators.sum(axis=-1) == divisor).all()
