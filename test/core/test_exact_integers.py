"""Tests of tables of floats that are converted to exact integers."""

from fractions import Fraction

import numpy as np
import pytest

from pyphi import Substrate
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm import marginalization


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


def test_tables_are_not_converted_for_a_sum_that_is_too_large(monkeypatch):
    def unexpected(*args):
        raise AssertionError("converted a table for a sum that is refused")

    dense = np.random.default_rng(0).uniform(0.1, 0.9, size=(2**6, 6))
    tpm = Substrate(dense).tpm
    marginals = marginalization.cause_marginal(tpm, (0,) * 6, (0, 1))
    monkeypatch.setattr(marginalization, "_MAX_INTEGER_ELEMENTS", 2**5)
    monkeypatch.setattr(_dyadic, "integers", unexpected)
    table, divisor = marginals.exact_factor(0)
    assert table is marginals.compact_factor(0)
    assert divisor == 1


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_integers_rejects_nonfinite_values(bad):
    """Non-finite floats must not silently cast to int64 min (-1024)."""
    with pytest.raises(ValueError, match="finite"):
        _dyadic.integers(np.array([bad, 1.0]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ising_rejects_nonfinite_weights(bad):
    """Direct calls to ising.energy and ising.probability reject NaN and Inf weights."""
    from pyphi.substrate_generator import ising

    weights = np.array([[bad, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        ising.energy(0, weights, (-1, 1))
    with pytest.raises(ValueError, match="finite"):
        ising.probability(0, weights, (0, 1))
