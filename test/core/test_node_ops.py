"""Tests for the free per-node-marginal array operations."""

import math

import numpy as np
import pytest

from pyphi.core.tpm._node_ops import condition
from pyphi.core.tpm._node_ops import marginalize_out


def test_marginalize_out_uniform_average_keepdims():
    # 2 binary inputs, trailing size-2 node axis.
    arr = np.arange(8, dtype=float).reshape(2, 2, 2)
    out = marginalize_out(arr, [0])
    # Axis 0 collapsed to a size-1 mean.
    assert out.shape == (1, 2, 2)
    np.testing.assert_allclose(out, arr.sum(axis=0, keepdims=True) / 2)


def test_marginalize_out_multiple_axes():
    arr = np.random.default_rng(0).random((2, 2, 2, 2))
    out = marginalize_out(arr, [0, 1])
    assert out.shape == (1, 1, 2, 2)
    np.testing.assert_allclose(out, arr.sum((0, 1), keepdims=True) / 4)


def test_marginalize_out_empty_is_identity():
    arr = np.arange(4, dtype=float).reshape(2, 2)
    out = marginalize_out(arr, [])
    np.testing.assert_array_equal(out, arr)


def test_condition_fixes_axis_and_keeps_ndim():
    arr = np.arange(8, dtype=float).reshape(2, 2, 2)
    out = condition(arr, {0: 1})
    assert out.shape == (1, 2, 2)
    np.testing.assert_array_equal(out, arr[1][np.newaxis, ...])


def test_condition_skips_singleton_axis():
    arr = np.arange(4, dtype=float).reshape(1, 2, 2)
    out = condition(arr, {0: 0})
    np.testing.assert_array_equal(out, arr)


# Precision of the uniform average over many units
# -----------------------------------------------------------------------------
#
# Averaging 2ⁿ states in one reduction accumulates rounding error in proportion
# to the number of states: about 4e-13 for a constant over 16 units and 6e-12
# over 20, above the default comparison tolerance of 1e-13. Averaging one axis
# at a time keeps the error at a few units in the last place.


@pytest.mark.parametrize("n", [16, 18, 20])
def test_marginalize_out_constant_is_exact_over_many_binary_units(n):
    array = np.full((2,) * n + (2,), 0.3)
    out = marginalize_out(array, range(n))
    assert out.shape == (1,) * n + (2,)
    np.testing.assert_array_equal(out.ravel(), [0.3, 0.3])


@pytest.mark.parametrize("n", [16, 18, 20])
def test_marginalize_out_many_units_matches_exact_sum(n):
    rng = np.random.default_rng(n)
    array = rng.random((2,) * n + (2,))
    array /= array.sum(axis=-1, keepdims=True)
    out = marginalize_out(array, range(n)).ravel()
    exact = [math.fsum(array[..., j].ravel()) / 2**n for j in range(2)]
    np.testing.assert_allclose(out, exact, rtol=0, atol=1e-15)
    # The average of normalized rows is itself normalized.
    assert abs(out.sum() - 1.0) <= 1e-15


def test_marginalize_out_does_not_depend_on_index_order_or_repeats():
    array = np.random.default_rng(3).random((2, 3, 2, 4, 2))
    expected = marginalize_out(array, [0, 1, 3])
    np.testing.assert_array_equal(marginalize_out(array, [3, 0, 1]), expected)
    np.testing.assert_array_equal(marginalize_out(array, [1, 3, 0, 3]), expected)
    np.testing.assert_array_equal(marginalize_out(array, frozenset({0, 1, 3})), expected)


def test_marginalize_out_multivalued_matches_uniform_average():
    array = np.random.default_rng(4).random((3, 4, 5, 2))
    out = marginalize_out(array, [0, 2])
    assert out.shape == (1, 4, 1, 2)
    np.testing.assert_allclose(
        out, array.sum((0, 2), keepdims=True) / 15, rtol=0, atol=1e-15
    )
