import itertools
import random
from collections import Counter

import pytest

from pyphi import combinatorics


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


def test_combinatorial_count_guards():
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

    assert combinatorics.stirling_second(4, 2) == 7
    assert combinatorics.joint_partition_count(2, 2) == 9
