"""Sums and maxima over many units, one unit at a time."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyphi.core import _elimination
from pyphi.core._elimination import elimination_order
from pyphi.core._elimination import log_probability
from pyphi.core._elimination import log_sum
from pyphi.core._elimination import most_probable


def test_order_of_a_chain_starts_at_an_end():
    """Each table has two units, and the last one has only one."""
    scopes = [(0, 1), (1, 2), (2, 3)]
    assert elimination_order(scopes, dict.fromkeys(range(4), 2)) == (
        (0, 1, 2, 3),
        4 + 4 + 4 + 2,
    )


def test_order_by_the_second_rule_if_the_first_makes_a_large_table(monkeypatch):
    """Four units in a ring, with 3, 2, 3 and 4 states.

    The smallest table is that of unit 1 with 3 * 2 * 3 entries. After that, one of
    3 * 3 * 4 is needed. Unit 0 connects fewer states: those of units 1 and 3.
    """
    scopes = [(0, 1), (1, 2), (2, 3), (3, 0)]
    sizes = {0: 3, 1: 2, 2: 3, 3: 4}
    assert elimination_order(scopes, sizes, 36) == ((1, 0, 2, 3), 18 + 36 + 12 + 4)
    assert elimination_order(scopes, sizes, 35) == ((0, 1, 2, 3), 24 + 24 + 12 + 4)
    assert elimination_order(scopes, sizes, 24) is not None
    assert elimination_order(scopes, sizes, 23) is None
    # If there are many entries, the order with fewer of them is used.
    monkeypatch.setattr(_elimination, "_FEW_ENTRIES", 69)
    assert elimination_order(scopes, sizes, 36) == ((0, 1, 2, 3), 24 + 24 + 12 + 4)


def test_units_that_are_kept():
    """A chain of five units, of which the ends are kept."""
    scopes = [(0, 1), (1, 2), (2, 3), (3, 4)]
    sizes = {0: 2, 1: 2, 2: 3, 3: 2, 4: 2}
    # The table of unit 1 joins units 0 and 2, so that of unit 2 has units 0, 2 and 3.
    order = elimination_order(scopes, sizes, keep=(0, 4))
    assert order == ((1, 2, 3), 2 * 2 * 3 + 2 * 3 * 2 + 2 * 2 * 2)
    assert elimination_order(scopes, sizes, keep=range(5)) == ((), 0)


def random_product(rng, values):
    """Return factors over a few units, and their product over all joint states."""
    sizes = [int(size) for size in rng.integers(2, 4, size=rng.integers(2, 7))]
    scopes = [(unit,) for unit in range(len(sizes))]
    for _ in range(rng.integers(1, 2 * len(sizes))):
        n_axes = rng.integers(0, min(4, len(sizes) + 1))
        scopes.append(tuple(map(int, rng.permutation(len(sizes))[:n_axes])))
    operands, factors = [], []
    for scope in scopes:
        shape = [sizes[unit] for unit in scope]
        table = np.array(
            rng.random(shape) if values is None else rng.choice(values, shape)
        )
        operands += [table, scope]
        if rng.random() < 0.5:
            mantissas, exponents = np.frexp(table)
            table = mantissas, exponents.astype(np.int64)
        else:
            table = table, np.array(0)
        factors.append((table, scope))
    joint = np.einsum(*operands, range(len(sizes)))
    order = elimination_order(scopes, dict(enumerate(sizes)))
    assert order is not None
    return factors, order.units, joint


@pytest.mark.parametrize(
    "values",
    [None, [1, 0.5, 0.25], [1, 0.5, 0]],
    ids=["different", "with ties", "with zeros"],
)
def test_sums_and_maxima_agree_with_all_joint_states(values):
    rng = np.random.default_rng(0)
    for _ in range(200):
        factors, units, joint = random_product(rng, values)
        if not joint.any():
            found = most_probable(factors, units)
            nothing = dict.fromkeys(range(joint.ndim), 0)
            assert log_sum(factors, units) == found.log_sum == -math.inf
            assert found.log_probability == -math.inf
            assert found.second_log_probability == -math.inf
            assert log_probability(factors, units, nothing) == -math.inf
            continue
        assert math.exp(log_sum(factors, units)) == pytest.approx(joint.sum(), rel=1e-12)

        posterior = joint / joint.sum()
        second, first = np.sort(posterior, axis=None)[-2:]
        found = most_probable(factors, units)
        assert math.exp(found.log_sum) == pytest.approx(joint.sum(), rel=1e-12)
        assert math.exp(found.log_probability) == pytest.approx(first, rel=1e-12)
        assert math.exp(found.second_log_probability) == pytest.approx(second, rel=1e-12)
        state = tuple(found.state[unit] for unit in range(joint.ndim))
        assert posterior[state] == pytest.approx(first, rel=1e-12)

        for _ in range(3):
            state = tuple(int(rng.integers(size)) for size in joint.shape)
            value = log_probability(factors, units, dict(enumerate(state)))
            assert math.exp(value) == pytest.approx(posterior[state], rel=1e-12)


def test_probabilities_too_small_for_a_float():
    """The product of 100 tables with entries around 1e-20 is about 1e-2000."""
    table = np.array([[1.0, 3.0], [2.0, 5.0]])
    mantissas, exponents = np.frexp(table)
    small = mantissas, exponents.astype(np.int64) - 66
    factors = [(small, (unit, unit + 1)) for unit in range(100)]
    order = elimination_order(
        [scope for _, scope in factors], dict.fromkeys(range(101), 2)
    )
    assert order is not None

    # The same numbers without the factor 2**-66, by multiplying matrices.
    total = np.ones(2)
    for _ in range(100):
        total = table @ total
    expected = math.log(total.sum()) - 6600 * math.log(2)
    assert log_sum(factors, order.units) == pytest.approx(expected, rel=1e-14)

    found = most_probable(factors, order.units)
    assert found.state == dict.fromkeys(range(101), 1)
    expected = 100 * math.log(5) - math.log(total.sum())
    assert found.log_probability == pytest.approx(expected, abs=1e-12)
    # In the second most probable state only the first unit differs.
    expected += math.log(3 / 5)
    assert found.second_log_probability == pytest.approx(expected, abs=1e-12)
