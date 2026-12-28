"""Check the choice of the minimum partition, its ties, margin and runner-up."""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi.formalism.iit4._phi_terms import PartitionPhi
from pyphi.formalism.iit4._phi_terms import PhiTerms
from pyphi.formalism.iit4._ranking import Ranking
from pyphi.formalism.iit4._ranking import prefers_largest_phi
from pyphi.formalism.iit4._ranking import ties
from pyphi.formalism.iit4._search import minimum_partitions
from test.formalism.test_search import CASES
from test.formalism.test_search import SYSTEMS
from test.formalism.test_search import _name
from test.formalism.test_search import _terms
from test.formalism.test_search import _weight
from test.hypothesis_utils import example_budget

RULES = [
    ("NORMALIZED_PHI", "NEGATIVE_PHI"),
    ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
    ("SIGNED_NORMALIZED_PHI",),
    ("PHI", "NORMALIZED_PHI"),
    ("PHI", "PARTITION_LEX"),
]


class TestTies:
    """The rule by which two values count as equal."""

    @pytest.mark.parametrize(
        ("value", "least", "selectivity", "tied"),
        [
            (0.0, 0.0, 1.0, True),
            (-0.0, 0.0, 1.0, True),
            # Zero ties only with zero.
            (1e-300, 0.0, 1.0, False),
            (0.0, -1e-300, 1.0, False),
            (1e-16, -1e-16, 1.0, False),
            # A relative difference of 1e-14.
            (1.0 + 9e-15, 1.0, 0.0, True),
            (1.0 + 2e-14, 1.0, 0.0, False),
            (-1.0 + 9e-15, -1.0, 0.0, True),
            (-1.0 + 2e-14, -1.0, 0.0, False),
            (1e14 + 1, 1e14, 0.0, True),  # exactly as far as is allowed
            # What the storage of the probabilities can explain.
            (1e-6 + 2e-16, 1e-6, 0.5, True),
            (1e-6 + 3e-16, 1e-6, 0.5, False),
            # For a very small least value, at most a millionth of it.
            (1e-13 + 9e-20, 1e-13, 0.5, True),
            (1e-13 + 1e-18, 1e-13, 0.5, False),
            (math.inf, math.inf, 1.0, True),
            (1.0, -math.inf, 1.0, False),
        ],
    )
    def test_rule(self, value, least, selectivity, tied):
        assert bool(ties(value, least, selectivity)) is tied
        assert ties(np.array([value]), least, selectivity).tolist() == [tied]


@pytest.mark.parametrize(
    ("rules", "decides"),
    [
        (("NORMALIZED_PHI", "NEGATIVE_PHI"), True),
        (("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PHI"), True),
        (("NORMALIZED_PHI",), False),
        (("NORMALIZED_PHI", "PHI", "NEGATIVE_PHI"), False),
        (("NORMALIZED_PHI", "PARTITION_LEX", "NEGATIVE_PHI"), False),
        (("NEGATIVE_NORMALIZED_PHI", "NEGATIVE_PHI"), False),
    ],
)
def test_when_the_largest_phi_decides(rules, decides):
    assert prefers_largest_phi(rules) is decides


def _reference(scores, winner_of, selectivity):
    """The minimum partitions, with every value exact."""
    rows = np.arange(len(scores["PHI"]))
    for rule in winner_of:
        if rule == "PARTITION_LEX":
            rows = rows[-1:]  # the key below orders partitions from last to first
            continue
        values = scores[rule][rows]
        rows = rows[ties(values, values.min(), selectivity)]
    return rows


def _scores(phi, maximum):
    normalized = phi / maximum
    return {
        "NORMALIZED_PHI": np.maximum(normalized, 0.0),
        "SIGNED_NORMALIZED_PHI": normalized,
        "PHI": np.maximum(phi, 0.0),
        "NEGATIVE_PHI": -np.maximum(phi, 0.0),
    }


def _from_last_to_first(rows):
    return [-int(row) for row in rows]


def _assert_ranks(phi, rows, exact, rules):
    """Ranking agrees with the reference, and with a search for what it needs."""
    maximum = phi.maximum(rows)
    scores = _scores(exact, maximum)
    expected = _reference(scores, rules, phi.selectivity)
    ranking = Ranking(phi, rows)
    found = ranking.minimum(rules, _from_last_to_first)
    np.testing.assert_array_equal(found, expected)

    first = np.flatnonzero(exact <= 0)
    reducible = Ranking(phi, rows).first_reducible()
    assert reducible == (first[0] if len(first) else None)

    winner = int(found[0])
    values = scores["NORMALIZED_PHI"]
    others = np.delete(values, winner)
    margin = ranking.margin(winner)
    if not len(others):
        assert margin is None
    elif others.min() <= values[winner] or ties(
        others.min(), values[winner], phi.selectivity
    ):
        assert margin == 0
    else:
        assert margin == pytest.approx(others.min() - values[winner], rel=1e-9)

    rule = rules[0]
    values = scores[rule]
    above = np.flatnonzero(
        (values > values.min()) & ~ties(values, values.min(), phi.selectivity)
    )
    runner_up = ranking.runner_up(winner, rule, lambda row: -row)
    if not len(above):
        assert runner_up is None
        return
    row, gap = runner_up
    tied = above[ties(values[above], values[above].min(), phi.selectivity)]
    assert row == tied[-1]
    assert gap == pytest.approx(values[row] - values[winner], rel=1e-9)


@settings(max_examples=example_budget(200), deadline=None)
@given(data=st.data(), rules=st.sampled_from(RULES))
def test_agrees_with_exact_values(data, rules):
    """Whole numbers as terms make many ties, also at zero and below."""
    case = data.draw(st.sampled_from(CASES))
    _, rows = case
    weight = _weight(int(rows.max()).bit_length() if rows.max() else 1)
    n_directions = data.draw(st.integers(1, 2)) if case in SYSTEMS else 1
    low = data.draw(st.sampled_from([-2, 0, 1]))
    shape = rows.shape[1], len(weight) - 1
    count = shape[0] * shape[1]
    directions, exact = [], np.full(len(rows), np.inf)
    for _ in range(n_directions):
        cells = data.draw(st.lists(st.integers(low, 5), min_size=count, max_size=count))
        table = np.pad(np.array(cells, dtype=float).reshape(shape), ((0, 0), (0, 1)))
        directions.append(_terms(2.0**-table))
        exact = np.minimum(exact, table[np.arange(len(table)), rows].sum(axis=1))
    _assert_ranks(PartitionPhi(directions, weight), rows, exact, rules)


@pytest.mark.parametrize("scale", [1.0, 1e-7, 1e-12, 1e-15])
def test_values_that_rounding_would_reorder(scale):
    """Values that differ by less than the rounding of their sums are recomputed."""
    partitions, rows = CASES[12]
    weight = _weight(partitions.full.bit_length())
    for seed in range(20):
        rng = np.random.default_rng(seed)
        shape = partitions.n_targets, len(weight)
        change = scale * rng.integers(0, 3, shape) / 4
        change[:, -1] = 0
        phi = PartitionPhi([_terms(0.7 * (1 - change), 0.4)], weight)
        _assert_ranks(phi, rows, phi.exact_phi(rows), RULES[seed % len(RULES)])


@pytest.mark.parametrize("rules", RULES[:3])
@pytest.mark.parametrize("case", CASES, ids=_name)
def test_search_lists_what_the_ranking_needs(case, rules):
    """The listed partitions give the same result as all partitions."""
    partitions, rows = case
    weight = _weight(partitions.full.bit_length())
    cells = np.random.default_rng(1).integers(0, 4, (partitions.n_targets, len(weight)))
    cells[:, -1] = 0
    phi = PartitionPhi([_terms(2.0 ** -cells.astype(float))], weight)
    listed, complete = minimum_partitions(partitions, phi)
    if not complete:
        assert phi.phi(listed).tolist() == [0]
        return

    def summary(rows):
        """The minimum partitions, the margin and the runner-up."""
        rows = rows[np.lexsort(rows.T)]
        ranking = Ranking(phi, rows)
        minimum = ranking.minimum(rules, _from_last_to_first)
        winner = int(minimum[0])
        runner_up = ranking.runner_up(winner, rules[0], lambda row: -row)
        if runner_up is not None:
            row, gap = runner_up
            runner_up = rows[row].tolist(), gap
        return rows[minimum].tolist(), ranking.margin(winner), runner_up

    assert summary(listed) == summary(rows)


ROW = np.array([[0]])
"""The partition that severs the only connection."""


def test_exact_value_decides_zero():
    """A change that a float can't show still makes φ positive or negative."""
    table = np.zeros((1, 2))
    for numerator, sign in [(2**80 + 1, 1), (2**80, 0), (2**80 - 1, -1)]:
        terms = PhiTerms(table, 1.0, 1e-15, lambda *_, n=numerator: (n, 2**80))
        ranking = Ranking(PartitionPhi([terms], np.array([1.0, 0.0])), ROW)
        assert ranking.first_reducible() == (None if sign > 0 else 0)
        assert math.copysign(bool(ranking.phi[0]), ranking.phi[0]) == sign


def test_exact_phi_of_large_ratios():
    """The logarithm of the exact ratio is right for any size of the integers."""
    for ratio in [Fraction(3), Fraction(1, 3), Fraction(2**2000), Fraction(7, 2**3000)]:
        terms = PhiTerms(
            np.zeros((1, 2)), 0.25, 0.0, lambda *_, r=ratio: r.as_integer_ratio()
        )
        expected = 0.25 * (math.log2(ratio.numerator) - math.log2(ratio.denominator))
        assert terms.exact_phi(ROW) == pytest.approx([expected], rel=1e-15)


def test_tiny_phi_is_not_zero():
    """φ keeps its sign when it is too small for a float."""
    for numerator, sign in [(2**1070 + 1, 1), (2**1070 - 1, -1)]:
        terms = PhiTerms(
            np.zeros((1, 2)), 1e-300, 0.0, lambda *_, n=numerator: (n, 2**1070)
        )
        (phi,) = terms.exact_phi(ROW)
        assert phi
        assert math.copysign(1, phi) == sign
