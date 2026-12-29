"""Check the search for a minimum partition against an evaluation of every partition."""

import tracemalloc
from fractions import Fraction
from itertools import islice

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi.combinatorics import set_partitions
from pyphi.formalism._ranking import ties
from pyphi.formalism.iit4 import _search as search
from pyphi.formalism.iit4._phi_terms import PartitionPhi
from pyphi.formalism.iit4._phi_terms import PhiTerms
from pyphi.formalism.iit4._phi_terms import negligible_change
from pyphi.formalism.iit4._phi_terms import severed_weight
from pyphi.partition import all_joint_partitions
from pyphi.partition import directed_set_partitions
from test.hypothesis_utils import example_budget


def _bits(units):
    return sum(1 << unit for unit in units)


def _mechanism_rows(n_targets, n_sources, cause):
    """The sources that each target keeps, from PyPhi's own list of partitions."""
    shape = (n_targets, n_sources) if cause else (n_sources, n_targets)
    rows = []
    for partition in all_joint_partitions(*(tuple(range(n)) for n in shape)):
        row = [0] * n_targets
        for part in partition:
            targets, sources = (
                (part.mechanism, part.purview)
                if cause
                else (part.purview, part.mechanism)
            )
            for target in targets:
                row[target] = _bits(sources)
        rows.append(row)
    return np.array(rows, dtype=np.intp)


def _system_rows(n_units, include_total):
    """The units from which each unit keeps its connection."""
    units = tuple(range(n_units))
    full = (1 << n_units) - 1
    rows = []
    for partition in directed_set_partitions(units):
        severed = [0] * n_units
        for source, target in partition.removed_edges():
            severed[target] |= 1 << source
        rows.append([full ^ mask for mask in severed])
    if include_total:
        rows.append([0] * n_units)
    return np.array(rows, dtype=np.intp)


MECHANISMS = [
    (search.MechanismPartitions(t, s, cause=cause), _mechanism_rows(t, s, cause))
    for t, s in [(1, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
    for cause in (False, True)
]
SYSTEMS = [
    (search.SystemPartitions(n, include_total=total), _system_rows(n, total))
    for n in (2, 3, 4)
    for total in (False, True)
]
CASES = MECHANISMS + SYSTEMS


def _name(case):
    partitions, rows = case
    kind = "cause" if getattr(partitions, "cause", False) else "effect"
    kind = "system" if case in SYSTEMS else kind
    return f"{kind}-{partitions.n_targets}x{partitions.full.bit_length()}-{len(rows)}"


def _weight(n_sources):
    return n_sources - np.bitwise_count(np.arange(1 << n_sources)).astype(float)


def _terms(factors, selectivity=1.0):
    """Terms of φ whose exact values follow from the factors as they are stored."""

    def ratio(target, kept):
        intact, cut = (Fraction(float(factors[target, k])) for k in (-1, kept))
        return (intact / cut).as_integer_ratio()

    n_sources = factors.shape[1].bit_length() - 1
    return PhiTerms.from_factors(factors, selectivity, n_sources, ratio)


def _sorted(rows):
    return np.unique(rows, axis=0)


@pytest.mark.parametrize("case", CASES, ids=_name)
def test_lists_every_partition_once(case):
    """A threshold above every value admits exactly the partitions there are."""
    partitions, expected = case
    n_sources = partitions.full.bit_length()
    rng = np.random.default_rng(0)
    factors = rng.uniform(0.3, 1.0, (partitions.n_targets, 1 << n_sources))
    threshold = search.Threshold(100.0, _weight(n_sources))
    rows = np.concatenate(list(partitions.below(_terms(factors), threshold)))
    assert len(rows) == len(expected)
    np.testing.assert_array_equal(_sorted(rows), _sorted(expected))
    simple = partitions.simple(_terms(factors), threshold)
    assert {tuple(row) for row in simple.tolist()} <= {
        tuple(row) for row in expected.tolist()
    }


def test_few_partitions_in_memory():
    """Partitions are listed in batches, before all of them have been found."""
    n_units = 14
    partitions = search.SystemPartitions(n_units)
    factors = np.random.default_rng(0).uniform(0.3, 1.0, (n_units, 1 << n_units))
    terms = PhiTerms.from_factors(factors, 1.0, n_units, lambda *_: (1, 1))
    # None of the 420 billion partitions is above the threshold.
    threshold = search.Threshold(100.0, _weight(n_units))
    tracemalloc.start()
    try:
        n_rows = sum(map(len, islice(partitions.below(terms, threshold), 20)))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert n_rows > 50_000
    assert peak < 200 * 2**20


def test_cheapest_divisions():
    """The least total price of the parts, for each set of units and each column."""
    price = np.random.default_rng(0).uniform(-1, 1, (1 << 4, 3))
    price[0] = 0
    expected = np.zeros_like(price)
    for units in range(1, 1 << 4):
        members = [unit for unit in range(4) if units >> unit & 1]
        totals = [
            sum(price[_bits(part)] for part in division)
            for division in set_partitions(members)
        ]
        expected[units] = np.min(totals, axis=0)
    # At most two entries, or all of them, are added up together.
    for entries in (2, 1 << 18):
        found = search._cheapest_divisions(price, entries)
        np.testing.assert_allclose(found, expected, rtol=1e-14)


def _assert_agrees(
    partitions,
    expected,
    phi,
    values,
    floor,
    *,
    finest=False,
    smallest=False,
    limit=search.MAX_LISTED,
):
    """The search returns the minimum, all ties and the runner-up of these values."""
    rows, complete = search.minimum_partitions(
        partitions, phi, floor=floor, finest=finest, smallest=smallest, limit=limit
    )
    value_of = dict(zip(map(tuple, expected.tolist()), values.tolist(), strict=True))
    listed = [value_of[tuple(row)] for row in rows.tolist()]
    assert len(set(map(tuple, rows.tolist()))) == len(rows)
    least = values.min()
    if floor is not None and least <= floor:
        assert not complete
        assert len(listed) == 1
        assert listed[0] <= floor
        return
    if (values <= 0).sum() > 1:
        assert not complete
        assert len(listed) == 2
        assert max(listed) <= 0
        return
    # Negative values count as zero when the next one is chosen.
    minimum = max(least, 0.0)
    above = (values > minimum) & ~ties(values, minimum, phi.storage_error)
    tied = set(map(tuple, expected[~above].tolist()))
    if not complete:
        # Several that tie, and those of them over which φ is the largest or smallest.
        assert finest or len(tied) > limit
        assert len(listed) > 1
        found = set(map(tuple, rows.tolist()))
        assert found <= tied
        size = {row: phi.maximum(np.array([row]))[0] for row in tied}
        end = (min if smallest else max)(size.values())
        best = {row for row in tied if size[row] == end}
        assert best <= found or len(best & found) > limit
        return
    assert complete
    assert tied <= set(map(tuple, rows.tolist()))
    if above.any():
        others = [
            value_of[tuple(row)] for row in rows.tolist() if tuple(row) not in tied
        ]
        assert others
        assert min(others) == pytest.approx(values[above].min(), rel=1e-14)


@settings(max_examples=example_budget(300), deadline=None)
@given(
    data=st.data(),
    floor=st.sampled_from([0.0, None, 0.75]),
    options=st.sampled_from([{}, {"finest": True}, {"smallest": True}]),
    limit=st.sampled_from([1, 4, 20, search.MAX_LISTED]),
)
def test_minimum_ties_and_runner_up(data, floor, options, limit):
    """Whole numbers as terms make many ties, and every comparison exact."""
    partitions, expected = data.draw(st.sampled_from(CASES))
    n_directions = (
        data.draw(st.integers(1, 2)) if (partitions, expected) in SYSTEMS else 1
    )
    low = data.draw(st.sampled_from([-2, 0, 1]))
    n_sources = partitions.full.bit_length()
    shape = partitions.n_targets, (1 << n_sources) - 1
    count = shape[0] * shape[1]
    weight = _weight(n_sources)
    size = weight[expected].sum(axis=1)
    directions = []
    values = np.full(len(expected), np.inf)
    for _ in range(n_directions):
        cells = data.draw(st.lists(st.integers(low, 5), min_size=count, max_size=count))
        # A target that keeps every source loses nothing.
        table = np.pad(np.array(cells, dtype=float).reshape(shape), ((0, 0), (0, 1)))
        directions.append(_terms(2.0**-table))
        phi = table[np.arange(len(table)), expected].sum(axis=1)
        values = np.minimum(values, phi / size)
    phi = PartitionPhi(directions, weight)
    _assert_agrees(partitions, expected, phi, values, floor, limit=limit, **options)


@pytest.mark.parametrize("scale", [1e-1, 1e-6, 1e-12, 1e-15])
@pytest.mark.parametrize("case", CASES[4:], ids=_name)
def test_small_values_keep_their_sign_and_order(case, scale):
    """Factors that nearly agree give a φ close to zero, which rounding must not hide."""
    partitions, expected = case
    n_sources = partitions.full.bit_length()
    weight = _weight(n_sources)
    size = weight[expected].sum(axis=1)
    irreducible = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        shape = partitions.n_targets, 1 << n_sources
        # Severing connections lowers most factors a little.
        change = scale * rng.integers(-1 if seed % 2 else 1, 9, shape)
        change[:, -1] = 0
        factors = 0.75 * (1 - change)
        phi = PartitionPhi([_terms(factors, 0.6)], weight)
        values = phi.exact_phi(expected) / size
        irreducible += values.min() > 0
        _assert_agrees(partitions, expected, phi, values, 0.0)
    assert irreducible


@pytest.mark.parametrize("reducible", [False, True])
def test_a_sum_that_rounding_makes_too_small(reducible):
    """A partition ends the search only if φ isn't positive over it without rounding."""
    # Without its input from the third unit, the state of the first unit gets more
    # probable by 4 units in the last place, and that of the second less by 35.
    factors = np.full((3, 8), 0.1)
    factors[:, 0b111] = 0.3 - 4 * 2.0**-54, 0.45 + 35 * 2.0**-54, 0.3
    factors[:, 0b011] = 0.3, 0.45, 0.1
    if reducible:
        factors[2, 0b100] = 0.3  # the third unit doesn't depend on the others
    phi = PartitionPhi([_terms(factors)], _weight(3))
    cut = np.array([[0b011, 0b011, 0b111]])
    assert phi.phi(cut) < negligible_change(0.1) < phi.exact_phi(cut)
    rows, complete = search.minimum_partitions(search.SystemPartitions(3), phi)
    if reducible:
        assert not complete
        assert rows.tolist() == [[0b111, 0b111, 0b100]]
    else:
        assert complete
        assert cut.tolist()[0] in rows.tolist()


@pytest.mark.parametrize("case", CASES[4:], ids=_name)
def test_ties_that_rounding_would_break(case):
    """Values that differ by about the width of a tie are compared exactly."""
    partitions, expected = case
    n_sources = partitions.full.bit_length()
    weight = _weight(n_sources)
    size = weight[expected].sum(axis=1)
    shape = partitions.n_targets, 1 << n_sources
    for seed in range(40):
        rng = np.random.default_rng(seed)
        # φ is nearly proportional to the number of severed connections. The factors
        # differ from that in their last digits only.
        factors = 0.75 * (1 - 2.0**-12 * weight)
        factors = factors + 2.0**-53 * rng.integers(-4, 5, shape)
        factors[:, -1] = 0.75
        phi = PartitionPhi([_terms(factors, 0.6)], weight)
        _assert_agrees(partitions, expected, phi, phi.exact_phi(expected) / size, 0.0)


def _equal_rates(n_units, change=0.0):
    """Terms with which each target loses as much as the most it can lose.

    The factors can differ from that by a relative ``change``.
    """
    weight = _weight(n_units)
    factors = np.repeat(2.0 ** -weight[None], n_units, axis=0)
    factors *= 1 + change * np.random.default_rng(0).uniform(-1, 1, factors.shape)
    return PartitionPhi([_terms(factors)], weight)


@pytest.mark.parametrize("change", [0.0, 3e-15])
@pytest.mark.parametrize("case", [CASES[-3], CASES[13]], ids=_name)
def test_too_many_ties(case, change):
    """If all partitions tie, the one that severs the most connections can be enough."""
    partitions, expected = case
    phi = _equal_rates(partitions.n_targets, change)
    limit = len(expected)
    rows, complete = search.minimum_partitions(partitions, phi, limit=limit)
    assert complete
    assert len(rows) == limit
    severed = phi.maximum(expected)
    for options in ({"finest": True}, {"limit": limit - 1}):
        rows, complete = search.minimum_partitions(partitions, phi, **options)
        assert not complete
        assert len(rows) == 2
        assert (rows[0] != rows[1]).any()
        assert expected[severed.argmax()].tolist() in rows.tolist()


@pytest.mark.parametrize("difference", [0.5, 2.0**-42])
def test_complete_cut_can_tie_with_others_above_the_minimum(difference):
    """Among many ties with the complete cut, one lower partition isn't missed."""
    n = 5
    weight = _weight(n)
    # Normalized φ is 1 over every partition except those with a changed entry.
    cells = np.repeat(weight[None], n, axis=0)
    cells[[2, 3], 0b01111] -= difference
    cells[[0, 1], 0b01111] += 3
    cells[4, [0b11011, 0b10111]] += 3
    partitions, expected = search.SystemPartitions(n), _system_rows(n, False)
    phi = PartitionPhi([_terms(2.0**-cells)], weight)
    values = phi.phi(expected) / phi.maximum(expected)
    assert (values == 1).sum() > len(expected) / 2
    simple = partitions.simple(phi.directions[0], search.Threshold(1.0, weight))
    assert (phi.phi(simple) / phi.maximum(simple)).min() == 1
    assert values.min() < 1
    for finest in (False, True):
        rows, complete = search.minimum_partitions(partitions, phi, finest=finest)
        assert complete
        assert (phi.phi(rows) / phi.maximum(rows)).min() == values.min()
        # Nor if there are too many ties to list.
        rows, _ = search.minimum_partitions(partitions, phi, finest=finest, limit=30)
        assert (phi.phi(rows) / phi.maximum(rows)).min() == values.min()


@pytest.mark.parametrize("smallest", [False, True])
@pytest.mark.parametrize("case", CASES[6:], ids=_name)
def test_largest_or_smallest_of_too_many_ties(case, smallest):
    """Those with the largest φ are found if there are too many ties to list."""
    partitions, expected = case
    n_sources = partitions.full.bit_length()
    weight = _weight(n_sources)
    size = weight[expected].sum(axis=1)
    severed = ~np.arange(1 << n_sources)[:, None] >> np.arange(n_sources) & 1
    for seed in range(30):
        rng = np.random.default_rng(seed)
        directions = []
        values = np.full(len(expected), np.inf)
        for _ in range(1 + (case in SYSTEMS)):
            # Every severed connection adds 1 to φ, but a few add 2. In two of three
            # tables, one adds slightly more than the others, so that some partitions
            # nearly tie, or tie without being equal.
            cost = np.ones((partitions.n_targets, n_sources))
            cost.flat[rng.choice(cost.size, rng.integers(1, 4), replace=False)] = 2
            cost.flat[rng.integers(cost.size)] += (0, 2.0**-32, 2.0**-48)[seed % 3]
            table = cost @ severed.T
            directions.append(_terms(2.0**-table))
            phi = table[np.arange(len(table)), expected].sum(axis=1)
            values = np.minimum(values, phi / size)
        phi = PartitionPhi(directions, weight)
        tied = ties(values, values.min(), phi.storage_error)
        # As many as have the same φ, and not even these.
        counts = np.unique(size[tied], return_counts=True)[1]
        for limit in {int(counts.max()), 1}:
            _assert_agrees(
                partitions, expected, phi, values, 0.0, smallest=smallest, limit=limit
            )


class _Recorded:
    """Partitions that keep what they listed last."""

    def __init__(self, partitions):
        self._partitions = partitions
        self.listed = []

    def __getattr__(self, name):
        return getattr(self._partitions, name)

    def below(self, terms, threshold):
        self.listed = []
        for rows in self._partitions.below(terms, threshold):
            self.listed.extend(rows.tolist())
            yield rows


@pytest.mark.parametrize("loss", [2.0**-12, 4.0])
@pytest.mark.parametrize(("smallest", "maximum"), [(False, 11), (True, 3)])
def test_only_the_best_of_too_many_ties_are_listed_again(loss, smallest, maximum):
    """The last list has only partitions with the largest φ, or with the smallest.

    If φ is small, rounding makes it hard to tell the others apart. If a probability is
    small, the width of a tie does.
    """
    partitions, weight = _Recorded(search.SystemPartitions(4)), _weight(4)
    # Every severed connection costs the same, but all inputs of the first unit
    # together cost more. So the partition that severs everything doesn't tie.
    factors = np.tile(2.0 ** (-loss * weight), (4, 1))
    factors[0, 0b0001] *= 2.0**-loss
    phi = PartitionPhi([_terms(factors)], weight)
    _, complete = search.minimum_partitions(partitions, phi, smallest=smallest, limit=1)
    assert not complete
    assert set(phi.maximum(np.array(partitions.listed))) == {maximum}


def test_equal_phi_of_units_with_different_numbers_of_states():
    """φ can tie although the largest possible values differ in the last digit."""
    sizes = (2, 2, 5, 5, 2)
    partitions, weight = (
        search.MechanismPartitions(1, 5, cause=False),
        severed_weight(sizes),
    )
    # Keeping one of the units with two states leaves the same to lose on paper.
    kept = np.array([[1 << i] for i, size in enumerate(sizes) if size == 2])
    assert len(set(weight[kept.ravel()])) == 2
    factors = 2.0 ** -weight[None]
    factors[0, 0] /= 2  # so that the partition that severs everything doesn't tie
    phi = PartitionPhi([_terms(factors)], weight)
    rows, complete = search.minimum_partitions(partitions, phi, limit=3)
    assert not complete
    assert set(kept.ravel()) <= set(rows.ravel())


def test_unique_minimum_below_too_many_ties():
    """If a lower value turns up after too many ties, the list starts again."""
    partitions = search.MechanismPartitions(2, 4, cause=False)
    expected = _mechanism_rows(2, 4, cause=False)
    # What each of two purview units loses, by the mechanism units that it keeps.
    loss = np.array(
        [
            [2, 3, 1, 2, 3, 3, 1, 1, 1, 1, 2, 3, 2, 3, 2, 0],
            [3, 2, 2, 3, 3, 2, 2, 1, 2, 1, 3, 2, 2, 1, 1, 0],
        ],
        dtype=float,
    )
    weight = _weight(4)
    phi = PartitionPhi([_terms(2.0**-loss)], weight)
    values = loss[[0, 1], expected].sum(axis=1) / weight[expected].sum(axis=1)
    assert np.sort(values)[:6].tolist() == [2 / 5] + [1 / 2] * 5
    for limit in range(1, 5):
        _assert_agrees(partitions, expected, phi, values, 0.0, limit=limit)


def test_reports_too_many_ties():
    """A search that doesn't list all ties says so."""
    partitions = search.MechanismPartitions(4, 4, cause=False)
    # Losing one source of the last target costs more, so the complete cut doesn't tie.
    factors = np.repeat(2.0 ** -_weight(4)[None], 4, axis=0)
    factors[3, 0] /= 2
    phi = PartitionPhi([_terms(factors)], _weight(4))
    rows, complete = search.minimum_partitions(partitions, phi)
    normalized = phi.phi(rows) / phi.maximum(rows)
    n_ties = int((normalized <= 1).sum())
    assert complete
    assert n_ties > 100
    rows, complete = search.minimum_partitions(partitions, phi, limit=n_ties - 1)
    assert not complete
    # The maximum is the largest over those that sever all but one connection of the
    # last target.
    assert (phi.maximum(rows) == 15).sum() == 4
    assert len(rows) == 5


def test_too_many_runners_up():
    """One of many partitions that tie as the runner-up is enough."""
    partitions = search.MechanismPartitions(4, 4, cause=False)
    expected = _mechanism_rows(4, 4, cause=False)
    cells = np.repeat(2 * _weight(4)[None], 4, axis=0)
    cells[0, 0] = 1  # the first target alone can be cut off for less
    cells[1:, 0] = 9
    phi = PartitionPhi([_terms(2.0**-cells)], _weight(4))
    values = phi.phi(expected) / phi.maximum(expected)
    lowest, following = np.unique(values)[:2]
    n_minima, n_next = (values == lowest).sum(), (values == following).sum()
    rows, complete = search.minimum_partitions(partitions, phi)
    assert complete
    assert len(rows) >= n_minima + n_next
    assert n_next > n_minima + 1
    rows, complete = search.minimum_partitions(partitions, phi, limit=int(n_next) - 1)
    assert complete
    assert len(rows) == n_minima + 1
    found = np.sort(phi.phi(rows) / phi.maximum(rows))
    np.testing.assert_array_equal(found, [lowest] * n_minima + [following])


def test_nearly_tied_partition_below_many_others():
    """The minimum is found if many others tie, and then one turns up that nearly does."""
    partitions = search.MechanismPartitions(2, 3, cause=True)
    expected = _mechanism_rows(2, 3, cause=True)
    cells = 2 * np.repeat(_weight(3)[None], 2, axis=0)
    cells[[0, 1], [2, 5]] *= 0.5
    cells[[0, 1], [1, 2]] *= 0.5 + 2.0**-45
    phi = PartitionPhi([_terms(2.0**-cells)], _weight(3))
    lowest = np.sort(phi.exact_phi(expected) / phi.maximum(expected))[:2]
    assert 1e-14 < lowest[1] / lowest[0] - 1 < 1e-13
    for limit in range(1, len(expected)):
        rows, complete = search.minimum_partitions(partitions, phi, limit=limit)
        # With a limit of 1, the two are too close to tell them apart without a list.
        assert complete is (limit > 1)
        found = np.sort(phi.exact_phi(rows) / phi.maximum(rows))
        np.testing.assert_array_equal(found[:2], lowest)


def test_lowest_reducible_partition():
    """If φ is negative over several partitions, the lowest is found on request.

    Over others, φ is positive but so small that a sum of floats is zero.
    """
    for partitions, expected in CASES:
        n = partitions.full.bit_length()
        weight = _weight(n)
        shape = partitions.n_targets, 1 << n
        for seed in range(10):
            rng = np.random.default_rng(seed)
            factors = 2.0 ** rng.integers(-6, 7, shape)
            factors *= 1 + 2.0**-52 * rng.integers(-1, 2, shape)
            factors[:, -1] = 1
            phi = PartitionPhi([_terms(factors)], weight)
            values = phi.exact_phi(expected) / phi.maximum(expected)
            if (values <= 0).sum() < 2:
                continue
            rows, complete = search.minimum_partitions(
                partitions, phi, floor=None, lowest=True
            )
            assert not complete
            assert len(rows) == 2
            found = phi.exact_phi(rows) / phi.maximum(rows)
            assert found[0] == pytest.approx(values.min())
            assert found[1] <= 0


def test_lowest_partition_if_none_is_negative():
    """Two partitions with φ = 0 are found if no simple partition is one of them."""
    partitions = search.MechanismPartitions(2, 3, cause=True)
    cells = np.array([[1, 0, 0, 1, 0, 1, 2, 0], [3, 0, 3, 3, 1, 1, 1, 0]], dtype=float)
    phi = PartitionPhi([_terms(2.0**-cells)], _weight(3))
    rows, complete = search.minimum_partitions(partitions, phi, floor=None, lowest=True)
    assert not complete
    assert (rows[0] != rows[1]).any()
    np.testing.assert_array_equal(phi.phi(rows), [0, 0])


def test_only_partition_has_no_runner_up():
    """One unit over one unit has a single partition."""
    partitions = search.MechanismPartitions(1, 1, cause=False)
    phi = PartitionPhi([_terms(np.array([[0.25, 0.5]]))], _weight(1))
    rows, complete = search.minimum_partitions(partitions, phi)
    assert complete
    np.testing.assert_array_equal(rows, [[0]])
