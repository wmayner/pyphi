import itertools
import random
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyphi import combinatorics

pair_indices_answers = [
    (
        (4,),
        {},
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 2),
            (2, 3),
            (3, 3),
        ],
    ),
    (
        (4,),
        {"k": 1},
        [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ],
    ),
    (
        (4, 2),
        {},
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
        ],
    ),
]


@pytest.mark.parametrize("args, kwargs, answer", pair_indices_answers)
def test_pair_indices(args, kwargs, answer):
    assert list(combinatorics.pair_indices(*args, **kwargs)) == answer


@pytest.mark.parametrize("args, kwargs, answer", pair_indices_answers)
def test_pairs(args, kwargs, answer):
    if len(args) == 1:
        args = [list(range(n)) for n in args]
        assert list(combinatorics.pairs(*args, **kwargs)) == answer


@pytest.mark.parametrize(
    "min_size, max_size",
    [(0, None), (2, None), (4, None), (999, None), (0, 4), (3, 4), (0, 999)],
)
def test_combinations_with_nonempty_intersection(min_size, max_size):
    # Equal sets in different positions are different inputs.
    sets = [
        frozenset(x)
        for x in (
            {5},
            {5, 6},
            {8, 9},
            {7, 8, 9},
            {6, 7},
            {5, 9},
            {7, 9},
            {5, 6, 7, 9},
            {5, 6},
        )
    ]
    _check_nonempty_intersection(sets, min_size, max_size)


def _check_nonempty_intersection(sets, min_size, max_size):
    n = len(sets)
    upper = n if max_size is None else min(max_size, n)
    expected = set()
    for size in range(max(2, min_size), upper + 1):
        for combo in itertools.combinations(range(n), size):
            inter = sets[combo[0]]
            for i in combo[1:]:
                inter = inter & sets[i]
            if inter:
                expected.add(frozenset(combo))
    result = list(
        combinatorics.combinations_with_nonempty_intersection(
            sets, min_size=min_size, max_size=max_size
        )
    )
    # Compare positions and multiplicity. Traversal order is unspecified.
    assert set(result) == expected
    assert len(result) == len(expected)


@given(
    sets=st.lists(
        st.frozensets(st.integers(min_value=0, max_value=5), max_size=4),
        min_size=0,
        max_size=8,
    ),
    min_size=st.integers(min_value=0, max_value=5),
    max_size=st.integers(min_value=0, max_value=6),
)
def test_combinations_with_nonempty_intersection_matches_bruteforce(
    sets, min_size, max_size
):
    _check_nonempty_intersection(sets, min_size, max_size)


def _random_set_family(rng, num_sets, universe):
    return [
        frozenset(i for i in range(universe) if rng.random() < 0.5)
        for _ in range(num_sets)
    ]


@pytest.mark.parametrize("num_sets,universe", [(4, 7), (9, 3), (10, 6)])
@pytest.mark.parametrize("seed", range(5))
def test_intersection_counts_match_enumeration(seed, num_sets, universe):
    """The counts are right with fewer sets than elements and with more."""
    rng = random.Random(seed)
    sets = _random_set_family(rng, num_sets, universe)
    for prefix in (None, 0, 1, num_sets - 1):
        sizes = [[0] * (len(s) + 1) for s in sets[:prefix]]
        by_number = Counter()
        for r in range(2, num_sets + 1):
            for indices in itertools.combinations(range(num_sets), r):
                if prefix is None or indices[0] < prefix:
                    common = frozenset.intersection(*(sets[i] for i in indices))
                    sizes[indices[0]][len(common)] += 1
                    by_number[r] += bool(common)
        count = combinatorics.num_intersecting_combinations
        by_size = combinatorics.num_intersecting_combinations_by_size
        assert (
            list(combinatorics.intersection_sizes(sets, required_prefix=prefix)) == sizes
        )
        assert count(sets, required_prefix=prefix) == by_number.total()
        assert by_size(sets, required_prefix=prefix) == +by_number


@pytest.mark.parametrize("with_marked", [False, True])
def test_accumulate_minimum_by_size_matches_per_size(with_marked):
    rng = random.Random(101 + int(with_marked))
    values = [rng.uniform(0.0, 3.0) for _ in range(12)]
    values[3] = 0.0
    marked = [rng.random() < 0.4 for _ in range(12)] if with_marked else None
    totals = [combinatorics.ScaledSum() for _ in range(len(values) + 1)]
    combinatorics.accumulate_minimum_by_size_among_subsets(totals, values, marked)
    for size in range(2, len(values) + 1):
        ref = combinatorics.ScaledSum()
        combinatorics.accumulate_minimum_of_size_among_subsets(ref, values, size, marked)
        assert combinatorics.scaled_to_float(*totals[size].result()) == pytest.approx(
            combinatorics.scaled_to_float(*ref.result()), rel=1e-13, abs=1e-13
        )


@pytest.mark.parametrize("multiplicity", [1, 2, 3, 6, 12, 24])
@pytest.mark.parametrize("with_marked", [False, True])
def test_accumulate_minimum_among_subsets_multiplicity(multiplicity, with_marked):
    values = [0.2, 0.5, 0.5, 1.1, 2.3]
    marked = [False, True, False, True, False] if with_marked else None
    scaled = combinatorics.ScaledSum()
    combinatorics.accumulate_minimum_among_subsets(
        scaled, values, marked, multiplicity=multiplicity
    )
    repeated = combinatorics.ScaledSum()
    for _ in range(multiplicity):
        combinatorics.accumulate_minimum_among_subsets(repeated, values, marked)
    assert combinatorics.scaled_to_float(*scaled.result()) == pytest.approx(
        combinatorics.scaled_to_float(*repeated.result()), rel=1e-13, abs=1e-13
    )


def test_combinatorial_count_guards_and_cache_registration():
    import pyphi

    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.num_subsets_larger_than_one_element(-1)
    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.stirling_second_row(-1)
    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.joint_partition_count(-1, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.joint_bipartition_count(2, -1)
    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.wedge_tripartition_count(-1, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        combinatorics.directed_set_partition_count(-1)
    with pytest.raises(ValueError, match="multiplicity"):
        combinatorics.accumulate_minimum_among_subsets(
            combinatorics.ScaledSum(), [1.0, 2.0], multiplicity=0
        )

    assert combinatorics.stirling_second(4, 2) == 7
    assert combinatorics.joint_partition_count(2, 2) == 9
    info = pyphi.cache.info()
    assert "combinatorics.stirling_second_row" in info
    assert "combinatorics.joint_partition_count" in info
    pyphi.cache.clear_all()
    assert pyphi.cache.info()["combinatorics.stirling_second_row"].currsize == 0
    assert pyphi.cache.info()["combinatorics.joint_partition_count"].currsize == 0
