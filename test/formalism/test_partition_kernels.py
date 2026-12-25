"""Independent checks of the small numerical kernels used by partition searches."""

from unittest.mock import patch

import numpy as np
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi.formalism.iit4 import _kernels
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget


@settings(max_examples=example_budget(24), deadline=None)
@given(data=st.data(), bits=st.integers(1, 4))
def test_subset_minima_over_the_last_axis(data, bits):
    """Every entry admits exactly its submasks, independently in each batch."""
    width = 1 << bits
    cells = data.draw(
        st.lists(st.integers(-8, 8), min_size=4 * width, max_size=4 * width)
    )
    costs = np.array(cells, dtype=float).reshape(2, 2, width)
    expected = np.empty_like(costs)
    for mask in range(width):
        subsets = [i for i in range(width) if i & mask == i]
        expected[..., mask] = costs[..., subsets].min(axis=-1)

    # Bound the work independently of CPU speed. A stalled bit loop must
    # fail here even when further passes leave every minimum unchanged.
    minimum = np.minimum
    passes = 0

    def combine(*args, **kwargs):
        nonlocal passes
        passes += 1
        assert passes <= bits
        return minimum(*args, **kwargs)

    with patch.object(np, "minimum", combine):
        actual = _kernels.subset_minima(costs)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(costs.ravel(), cells)


def test_each_missing_binary_source_costs_one_bit():
    weights = _kernels.binary_source_weights(3)
    np.testing.assert_array_equal(
        weights, np.array([3, 2, 2, 1, 2, 1, 1, 0], dtype=float), strict=True
    )


def test_subset_weights_start_with_the_empty_set():
    np.testing.assert_array_equal(_kernels.subset_weights(()), [0.0])
    np.testing.assert_array_equal(_kernels.subset_weights((4, 2)), [0.0, 2.0, 1.0, 3.0])


def test_reducibility_starts_at_the_first_nonpositive_loss():
    tiny = np.nextafter(0.0, 1.0)
    with IIT_4_CONFIG:
        assert _kernels.first_reducible(np.array([tiny, 0.0, -1.0])) == 1
        assert _kernels.first_reducible(np.array([1.0, -tiny, 0.0])) == 1
        assert _kernels.first_reducible(np.array([tiny])) is None


def test_nearest_rows_exclude_the_winner_and_keep_possible_ties():
    with IIT_4_CONFIG:
        alone = np.array([0.25])
        assert alone[_kernels.nearest_rows(alone, 0)].size == 0
        # Both near neighbors can set the margin after replay. The third
        # is too far away even allowing for relative and absolute error.
        losses = np.array([0.5, 0.25, 0.5 + 4e-13, 0.5 + 1e-12])
        np.testing.assert_array_equal(_kernels.nearest_rows(losses, 1), [0, 2])


def test_nearest_rows_need_one_certain_zero_or_all_ambiguous_rows():
    guard = 1e-6
    with IIT_4_CONFIG:
        # Both ends of the inclusive guard need replay and the winner
        # itself never counts as evidence for a zero margin.
        losses = np.array([-1.0, -guard, 0.0, guard, 2 * guard])
        np.testing.assert_array_equal(
            _kernels.nearest_rows(losses, 0, roundoff=guard), [1, 2, 3]
        )
        losses[1:3] = -2 * guard
        np.testing.assert_array_equal(
            _kernels.nearest_rows(losses, 0, roundoff=guard), [1]
        )
