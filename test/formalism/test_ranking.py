"""Check the choice of the minimum partition, its ties, margin and runner-up."""

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import numerics
from pyphi.formalism._ranking import Criterion
from pyphi.formalism._ranking import storage_error
from pyphi.formalism._ranking import ties
from pyphi.formalism.iit4._minimum import MinimumPartition
from pyphi.formalism.iit4._minimum import deciding_rule
from pyphi.formalism.iit4._phi_terms import PartitionPhi
from pyphi.formalism.iit4._phi_terms import PhiTerms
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
        ("value", "least", "error", "tied"),
        [
            (0.0, 0.0, 1e-15, True),
            (-0.0, 0.0, 1e-15, True),
            # Zero ties only with zero.
            (1e-300, 0.0, 1e-15, False),
            (0.0, -1e-300, 1e-15, False),
            (1e-16, -1e-16, 1e-15, False),
            # A relative difference of 1e-14.
            (1.0 + 9e-15, 1.0, 0.0, True),
            (1.0 + 2e-14, 1.0, 0.0, False),
            (-1.0 + 9e-15, -1.0, 0.0, True),
            (-1.0 + 2e-14, -1.0, 0.0, False),
            (1e14 + 1, 1e14, 0.0, True),  # exactly as far as is allowed
            # What the storage of the probabilities can explain.
            (1e-6 + 2e-16, 1e-6, 2.5e-16, True),
            (1e-6 + 3e-16, 1e-6, 2.5e-16, False),
            # For a very small least value, at most a millionth of it.
            (1e-13 + 9e-20, 1e-13, 2.5e-16, True),
            (1e-13 + 1e-18, 1e-13, 2.5e-16, False),
            (math.inf, math.inf, 1e-15, True),
            (1.0, -math.inf, 1e-15, False),
        ],
    )
    def test_rule(self, value, least, error, tied):
        assert bool(ties(value, least, error)) is tied
        assert ties(np.array([value]), least, error).tolist() == [tied]

    @given(st.floats(1e-12, 0.5))
    def test_storage_as_the_opposite_state(self, probability):
        """Two partitions tie if each unit's probabilities are stored as those of the other state.

        φ over a partition has two of them for each unit, so that a difference has four.
        """
        stored = 1 - (1 - probability)
        change = abs(float(Fraction(stored) / Fraction(probability) - 1)) / math.log(2)
        assert 4 * change <= storage_error(1.0, probability)


@pytest.mark.parametrize(
    ("rules", "decides"),
    [
        (("NORMALIZED_PHI", "NEGATIVE_PHI"), "NEGATIVE_PHI"),
        (
            ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PHI"),
            "NEGATIVE_PHI",
        ),
        (("NORMALIZED_PHI",), None),
        (("NORMALIZED_PHI", "PHI", "NEGATIVE_PHI"), "PHI"),
        (("NORMALIZED_PHI", "PARTITION_LEX", "NEGATIVE_PHI"), "PARTITION_LEX"),
        (("NORMALIZED_PHI", "NEGATIVE_NORMALIZED_PHI", "PHI"), "PHI"),
    ],
)
def test_which_rule_decides_if_normalized_phi_ties(rules, decides):
    assert deciding_rule(rules) == decides


@dataclass(frozen=True)
class _Partition:
    """A partition with a number, and the order of the numbers from last to first."""

    number: int

    def lex_key(self):
        return -self.number


class _Partitioned:
    """Numbers the partitions by their place in a table."""

    def __init__(self, table):
        self._numbers = {tuple(row): i for i, row in enumerate(table.tolist())}

    def place(self, kept):
        return self._numbers[tuple(kept)]

    def partition(self, kept):
        return _Partition(self.place(kept))


def _minimum_partition(phi, rows, rules, table=None, *, stop=False):
    """Rank some of the partitions of a table, by default all of them."""
    return MinimumPartition.of_table(
        _Partitioned(rows if table is None else table),
        phi,
        rows,
        Criterion(rules, functools.partial(ties, error=phi.storage_error)),
        stop=stop,
    )


def _reference(scores, rules, error):
    """The minimum partitions, with every value exact."""
    rows = np.arange(len(scores["PHI"]))
    for rule in rules:
        if rule == "PARTITION_LEX":
            rows = rows[-1:]
            continue
        values = scores[rule][rows]
        rows = rows[ties(values, values.min(), error)]
    # Any one of them shows that φ is zero.
    return rows if scores["PHI"][rows[0]] else rows[:1]


def _scores(phi, maximum):
    normalized = phi / maximum
    return {
        "NORMALIZED_PHI": np.maximum(normalized, 0.0),
        "SIGNED_NORMALIZED_PHI": normalized,
        "PHI": np.maximum(phi, 0.0),
        "NEGATIVE_PHI": -np.maximum(phi, 0.0),
    }


def _assert_ranks(phi, rows, exact, rules):
    """The result agrees with the reference, and with a search for what it needs."""
    scores = _scores(exact, phi.maximum(rows))
    expected = _reference(scores, rules, phi.storage_error)
    found = _minimum_partition(phi, rows, rules)
    np.testing.assert_array_equal(found.minimum, expected)
    assert [partition.number for partition, _ in found.ties] == expected.tolist()

    stopped = _minimum_partition(phi, rows, rules, stop=True)
    reducible = np.flatnonzero(exact <= 0)
    if len(reducible):
        assert len(stopped) == 1
        assert stopped.partition.number == reducible[0]
    else:
        assert len(stopped) == len(rows)

    winner = int(expected[0])
    values = scores["NORMALIZED_PHI"]
    others = np.delete(values, winner)
    if not len(others):
        assert found.margin is None
    elif others.min() <= values[winner] or ties(
        others.min(), values[winner], phi.storage_error
    ):
        assert found.margin == 0
    else:
        assert found.margin == pytest.approx(others.min() - values[winner], rel=1e-9)

    values = scores[rules[0]]
    above = np.flatnonzero(
        (values > values.min()) & ~ties(values, values.min(), phi.storage_error)
    )
    if not len(above) or not scores["PHI"][winner]:
        assert found.runner_up is None
        return
    # The other rules decide between those that tie, and then the order of partitions.
    tied = above[ties(values[above], values[above].min(), phi.storage_error)]
    of_tied = {name: score[tied] for name, score in scores.items()}
    others = (*rules[1:], "PARTITION_LEX")
    row = tied[_reference(of_tied, others, phi.storage_error)[0]]
    assert found.runner_up.partition.number == row
    assert found.runner_up.phi == pytest.approx(scores["PHI"][row], rel=1e-9)
    assert found.runner_up.gap == pytest.approx(values[row] - values[winner], rel=1e-9)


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


@pytest.mark.parametrize("rules", RULES)
def test_ties_that_differ_by_more_than_rounding(rules):
    """The error of small probabilities is larger than that of a sum of terms."""
    partitions, rows = CASES[12]
    weight = _weight(partitions.full.bit_length())
    shape = partitions.n_targets, len(weight)
    n_wide = 0
    for seed in range(20):
        # Every severed connection costs the same, but for about the width of a tie.
        change = 1e-9 * np.random.default_rng(seed).uniform(-1, 1, shape)
        phi = PartitionPhi([_terms(1e-5 * 2.0 ** (-weight * (1 + change)))], weight)
        exact = phi.exact_phi(rows)
        _assert_ranks(phi, rows, exact, rules)
        values = exact / phi.maximum(rows)
        tied = values[ties(values, values.min(), phi.storage_error)]
        n_wide += np.ptp(tied) > 100 * phi.rounding
    assert n_wide > 10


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

    def summary(some):
        """The minimum partitions, the margin and the runner-up."""
        found = _minimum_partition(phi, some, rules, rows)
        return found.ties, found.margin, found.runner_up

    assert summary(listed) == summary(rows)


ROW = np.array([[0]])
"""The partition that severs the only connection."""


@pytest.mark.parametrize(
    ("smallest", "exponent", "counts"),
    [
        (1.0, 51, True),
        (1.0, 52, False),
        (1.0, 80, False),
        # The logarithm of a small probability is less exact,
        (0.01, 44, True),
        (0.01, 45, False),
        # but a change of more than 1e-13 always counts.
        (1e-9, 43, True),
        (1e-9, 44, False),
    ],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_exact_value_decides_zero(smallest, exponent, counts, sign):
    """A change counts if it is larger than storing the probabilities can explain.

    The logarithm changes by 1.4 times 2 to the power of minus the exponent. The rounded
    value is always 0.
    """
    ratio = 2**exponent + sign, 2**exponent
    terms = PhiTerms(np.zeros((1, 2)), 1.0, 1e-12, lambda *_: ratio, smallest)
    phi = PartitionPhi([terms], np.array([1.0, 0.0]))
    found = _minimum_partition(phi, ROW, RULES[0]).signed_phi
    assert np.sign(found) == (sign if counts else 0)


def test_exact_phi_of_large_ratios():
    """The logarithm of the exact ratio is right for any size of the integers."""
    for ratio in [Fraction(3), Fraction(1, 3), Fraction(2**2000), Fraction(7, 2**3000)]:
        terms = PhiTerms(
            np.zeros((1, 2)), 0.25, 0.0, lambda *_, r=ratio: r.as_integer_ratio()
        )
        expected = 0.25 * (math.log2(ratio.numerator) - math.log2(ratio.denominator))
        assert terms.exact_phi(ROW) == pytest.approx([expected], rel=1e-15)


def test_tiny_phi_is_not_zero():
    """φ of a very improbable state can be too small for a float, but keeps its sign."""
    for sign in (1, -1):
        ratio = 2**40 + sign, 2**40
        terms = PhiTerms(np.zeros((1, 2)), 1e-300, 0.0, lambda *_, r=ratio: r)
        assert terms.exact_phi(ROW) == [sign * numerics.SMALLEST_NORMAL]
