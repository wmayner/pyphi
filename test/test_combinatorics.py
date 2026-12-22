import itertools
import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyphi import combinatorics


def test_dividing_a_density_does_not_erase_its_subset_contribution():
    n = 1024
    values = [math.ulp(0.0)] * n
    total = combinatorics.ScaledSum()
    combinatorics.accumulate_marked_share_of_minimum_among_subsets(
        total, values, [True] + [False] * (n - 1)
    )
    # Symmetry gives each element one nth of all non-singleton minima.
    expected = ((1 << n) - 1 - n) / (n << 1074)
    assert combinatorics.scaled_to_float(*total.result()) == expected
    assert combinatorics.sum_of_minimum_over_size_among_subsets(values) > 0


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


def _brute_force_min_over_size(values):
    total = 0.0
    for size in range(2, len(values) + 1):
        for subset in itertools.combinations(values, size):
            total += min(subset) / size
    return total


@pytest.mark.parametrize(
    "values",
    [
        [],
        [3.0],
        [1.0, 2.0],
        [1.0, 2.0, 3.0],
        [3.0, 1.0, 2.0],
        [2.0, 2.0, 2.0],
        [0.5, 1.5, 0.25, 4.0, 4.0, 0.1],
    ],
)
def test_sum_of_minimum_over_size_matches_brute_force(values):
    assert combinatorics.sum_of_minimum_over_size_among_subsets(values) == pytest.approx(
        _brute_force_min_over_size(values)
    )


def test_sum_of_minimum_over_size_small_inputs_are_zero():
    assert combinatorics.sum_of_minimum_over_size_among_subsets([]) == 0.0
    assert combinatorics.sum_of_minimum_over_size_among_subsets([7.0]) == 0.0


def test_sum_of_minimum_over_size_known_value():
    assert combinatorics.sum_of_minimum_over_size_among_subsets(
        [1.0, 2.0, 3.0]
    ) == pytest.approx(0.5 + 0.5 + 1.0 + 1.0 / 3.0)


def _brute_force_min_of_size(values, size):
    return math.fsum(min(subset) for subset in itertools.combinations(values, size))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_sum_of_minimum_of_size_among_subsets(seed, size):
    rng = random.Random(seed)
    values = [rng.uniform(0.0, 2.0) for _ in range(7)]
    assert combinatorics.sum_of_minimum_of_size_among_subsets(
        values, size
    ) == pytest.approx(_brute_force_min_of_size(values, size))


def test_sum_of_minimum_of_size_out_of_range():
    values = [1.0, 2.0]
    assert combinatorics.sum_of_minimum_of_size_among_subsets(values, 0) == 0.0
    assert combinatorics.sum_of_minimum_of_size_among_subsets(values, 3) == 0.0


def _random_set_family(rng, num_sets=5, universe=6):
    return [
        frozenset(i for i in range(universe) if rng.random() < 0.5)
        for _ in range(num_sets)
    ]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_intersection_closure_matches_brute_force(seed):
    rng = random.Random(seed)
    sets = _random_set_family(rng)
    base = [s for s in sets if s]
    expected = set()
    for r in range(1, len(base) + 1):
        for family in itertools.combinations(base, r):
            intersection = frozenset.intersection(*family)
            if intersection:
                expected.add(intersection)
    assert combinatorics.intersection_closure(sets) == expected


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_exact_intersection_counts_match_brute_force(seed):
    rng = random.Random(seed)
    sets = _random_set_family(rng)
    expected = {}
    for r in range(2, len(sets) + 1):
        for indices in itertools.combinations(range(len(sets)), r):
            intersection = frozenset.intersection(*(sets[i] for i in indices))
            if intersection:
                expected[intersection] = expected.get(intersection, 0) + 1
    assert combinatorics.exact_intersection_counts(sets) == expected


def test_sum_of_minimum_among_subsets_no_int64_overflow():
    """The 2**k subset weight overflowed int64 for k>62, silently corrupting
    Σφ_r once an atom was shared by >63 distinctions. The fix stays exact for
    small groups and saturates to +inf (a valid ceiling) at extreme scale."""
    import math

    from pyphi.combinatorics import sum_of_minimum_among_subsets as f

    def ref(values):  # exact via Python big ints
        vs = sorted(values)
        n = len(vs)
        return float(sum(vs[i] * (2 ** (n - 1 - i) - 1) for i in range(n)))

    for n in (2, 10, 40, 63):
        v = [0.1 * (i + 1) for i in range(n)]
        assert math.isclose(f(v), ref(v), rel_tol=1e-9)
    v70 = [0.1] * 70  # old int64 path wrapped here
    assert math.isclose(f(v70), ref(v70), rel_tol=1e-9) and f(v70) > 1e18
    assert f([0.1] * 1100) == math.inf  # saturates, no raise
    assert f([0.0] * 1100 + [0.2]) == 0.0  # zeros give 0, not 0*inf=nan


def test_sum_of_minimum_among_subsets_boundary_sum_saturates():
    """At n=1024 every count fits float64 but their sum does not; the total
    saturates to inf instead of escalating an overflow warning."""
    import numpy as np

    assert combinatorics.sum_of_minimum_among_subsets(np.ones(1024)) == math.inf


def test_sum_of_minimum_over_size_among_subsets_saturates_to_inf():
    """Raised OverflowError once a group exceeded 1023 values."""
    import numpy as np

    values = np.ones(1100)
    assert combinatorics.sum_of_minimum_over_size_among_subsets(values) == math.inf


def test_sum_of_minimum_over_size_among_subsets_zero_values_contribute_nothing():
    """Zero values carry the overflowing coefficients but contribute 0, so
    the total reduces to the nonzero tail's."""
    import numpy as np

    values = np.concatenate([np.zeros(300), np.ones(1000)])
    result = combinatorics.sum_of_minimum_over_size_among_subsets(values)
    assert math.isfinite(result)
    assert result == pytest.approx(
        combinatorics.sum_of_minimum_over_size_among_subsets(np.ones(1000)),
        rel=1e-12,
    )


def test_sum_of_minimum_of_size_among_subsets_saturates_to_inf():
    """Binomial counts past float64 range saturate instead of raising on
    the int-to-float conversion."""
    import numpy as np

    values = list(np.ones(1100))
    result = combinatorics.sum_of_minimum_of_size_among_subsets(values, size=550)
    assert result == math.inf


def test_sum_of_minimum_of_size_zero_values_contribute_nothing():
    values = [0.0] * 1100 + [1.0]
    # Every huge-count position holds a zero; the single 1.0 is the largest
    # value, minimum only of the C(0, size-1)=0 subsets -> total 0.
    assert combinatorics.sum_of_minimum_of_size_among_subsets(values, size=550) == 0.0


@given(
    st.lists(
        st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
        min_size=2,
        max_size=200,
    )
)
def test_sum_of_minimum_among_subsets_matches_bigint_oracle(values):
    n = len(values)
    expected = math.fsum(
        v * float((1 << (n - 1 - i)) - 1) for i, v in enumerate(sorted(values))
    )
    assert combinatorics.sum_of_minimum_among_subsets(values) == pytest.approx(
        expected, rel=1e-9, abs=1e-9
    )


@given(
    st.lists(
        st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
        min_size=2,
        max_size=200,
    )
)
def test_sum_of_minimum_over_size_among_subsets_matches_bigint_oracle(values):
    n = len(values)
    expected = math.fsum(
        v * ((2 ** (a + 1) - 1 - (a + 1)) / (a + 1))
        for i, v in enumerate(sorted(values))
        if (a := n - 1 - i) > 0
    )
    assert combinatorics.sum_of_minimum_over_size_among_subsets(values) == pytest.approx(
        expected, rel=1e-9, abs=1e-9
    )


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


def test_combinations_with_nonempty_intersection_required_prefix():
    rng = random.Random(77)
    sets = [frozenset(i for i in range(6) if rng.random() < 0.5) for _ in range(10)]
    all_combos = list(combinatorics.combinations_with_nonempty_intersection(sets))
    for prefix in (0, 1, 3, len(sets)):
        got = list(
            combinatorics.combinations_with_nonempty_intersection(
                sets, required_prefix=prefix
            )
        )
        expected = [c for c in all_combos if any(i < prefix for i in c)]
        assert got == expected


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


def test_incremental_bitmask_closure_and_mobius_match_brute_force():
    from collections import Counter

    for seed in range(5):
        rng = random.Random(seed + 100)
        batches = [[rng.getrandbits(7) for _ in range(3)] for _ in range(5)]
        closure: set[int] = set()
        counts: Counter[int] = Counter()
        seen_masks: list[int] = []
        for batch in batches:
            for mask in batch:
                if mask:
                    counts[mask] += 1
                    seen_masks.append(mask)
            combinatorics._update_bitmask_closure(closure, batch)
            got = combinatorics._bitmask_mobius_counts(closure, counts)
            expected: dict[int, int] = {}
            for r in range(2, len(seen_masks) + 1):
                for combo in itertools.combinations(seen_masks, r):
                    inter = combo[0]
                    for m in combo[1:]:
                        inter &= m
                    if inter:
                        expected[inter] = expected.get(inter, 0) + 1
            assert got == expected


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
