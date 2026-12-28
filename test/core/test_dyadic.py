"""Exact arithmetic on floating-point probabilities."""

from fractions import Fraction

import numpy as np
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi.core.tpm import _dyadic
from test.hypothesis_utils import example_budget


def _exact(values):
    return sum(map(Fraction, values), start=Fraction(0))


@settings(max_examples=example_budget(100), deadline=None)
@given(st.lists(st.floats(-1, 1), min_size=1, max_size=40), st.sampled_from([1, 200]))
def test_exact_sum(values, copies):
    """Few numbers are added one by one, and many in parts."""
    total, exponent = _dyadic.exact_sum(np.tile(values, copies))
    assert Fraction(total, 2**exponent) == copies * _exact(values)


def test_exact_sum_of_many_numbers():
    """The parts that are added as floats stay below the integers that floats hold."""
    rng = np.random.default_rng(0)
    values = rng.random((1 << 7, 1 << 8)) * 2.0 ** rng.integers(-60, 1, (1 << 7, 1 << 8))
    values[0, :4] = [0.0, 5e-324, 1.0, np.nextafter(1.0, 0.0)]
    total, exponent = _dyadic.exact_sum(values)
    assert Fraction(total, 2**exponent) == _exact(values.ravel().tolist())
    ones = np.full(1 << 16, np.nextafter(1.0, 0.0))
    total, exponent = _dyadic.exact_sum(ones)
    assert Fraction(total, 2**exponent) == (1 << 16) * Fraction(float(ones[0]))
