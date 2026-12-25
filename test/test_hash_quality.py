"""Equal objects hash equal when their arrays differ only in representation.

``0.0`` and ``-0.0`` compare equal and have different bytes, and so do an
integer and a floating-point array with the same values. A hash taken from
an array's raw bytes therefore separates objects that ``==`` identifies,
which sends equal keys to different buckets of a set, a dictionary or a
cache. A ``-0.0`` arises from ordinary arithmetic such as ``0.0 * -1`` or
``-(p - p)``.

The collision behaviour of cache-key types is covered separately in
``test/data_structures/test_hash_quality.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import utils
from pyphi.core.tpm.factored import FactoredTPM


def _with_negative_zero(array: np.ndarray) -> np.ndarray:
    """A copy of ``array`` with the sign of its first zero entry flipped."""
    flipped = np.array(array, dtype=float)
    zeros = np.argwhere(flipped == 0.0)
    assert len(zeros), "the array needs a zero entry for this check"
    flipped[tuple(zeros[0])] = -0.0
    assert np.signbit(flipped).any()
    return flipped


@pytest.fixture
def joint_arrays():
    array = np.array(examples.basic_substrate().joint_tpm().to_array(), dtype=float)
    return array, _with_negative_zero(array)


def test_joint_tpm_hash_ignores_sign_of_zero(joint_arrays):
    array, flipped = joint_arrays
    a, b = pyphi.JointTPM(array), pyphi.JointTPM(flipped)
    # The stored array keeps the sign; equality does not see it.
    assert np.signbit(b.to_array()).any()
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    assert {a: "value"}[b] == "value"


def test_joint_tpm_hash_does_not_mutate_the_array(joint_arrays):
    _, flipped = joint_arrays
    tpm = pyphi.JointTPM(flipped)
    before = tpm.to_array().tobytes()
    hash(tpm)
    assert tpm.to_array().tobytes() == before


def test_joint_tpm_hash_separates_different_tables():
    a = examples.basic_substrate().joint_tpm()
    b = examples.xor_substrate().joint_tpm()
    assert a != b
    assert hash(a) != hash(b)


def test_substrate_joint_tpm_hash_ignores_sign_of_zero(joint_arrays):
    array, flipped = joint_arrays
    a = pyphi.Substrate(array).joint_tpm()
    b = pyphi.Substrate(flipped).joint_tpm()
    assert a == b
    assert hash(a) == hash(b)


def test_substrate_and_factored_tpm_hash_ignore_sign_of_zero(joint_arrays):
    array, flipped = joint_arrays
    a, b = pyphi.Substrate(array), pyphi.Substrate(flipped)
    assert a == b
    assert hash(a) == hash(b)
    assert a.factored_tpm == b.factored_tpm
    assert hash(a.factored_tpm) == hash(b.factored_tpm)


def test_factored_tpm_hash_ignores_sign_of_zero_in_a_factor():
    factors = [np.array([[1.0, 0.0], [0.0, 1.0]])]
    flipped = [_with_negative_zero(factors[0])]
    a = FactoredTPM(factors=factors)
    b = FactoredTPM(factors=flipped)
    assert a == b
    assert hash(a) == hash(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
        (np.zeros((2, 2)), -np.zeros((2, 2))),
        (np.array([0.0, 0.5]), np.array([0.0, 1.0]) * np.array([-1.0, 0.5])),
        (np.array([0, 1]), np.array([0.0, 1.0])),
        (np.array([0, 1]), np.array([-0.0, 1.0])),
        (np.array([False, True]), np.array([0, 1])),
        (np.array([False, True]), np.array([0.0, 1.0])),
        (np.array([0, 1], dtype=np.int8), np.array([0, 1], dtype=np.uint64)),
        (np.array([0.5, -0.0], dtype=np.float32), np.array([0.5, 0.0])),
        (np.array([[1, 0], [0, 1]]), np.array([[1, 0], [0, 1]], order="F")),
    ],
    ids=[
        "negative-zero",
        "all-negative-zero",
        "negative-zero-from-arithmetic",
        "int-vs-float",
        "int-vs-negative-zero",
        "bool-vs-int",
        "bool-vs-float",
        "int8-vs-uint64",
        "float32-vs-float64",
        "c-vs-fortran-order",
    ],
)
def test_np_hashable_equal_arrays_hash_equal(a, b):
    ha, hb = utils.np_hashable(a), utils.np_hashable(b)
    assert ha == hb
    assert hash(ha) == hash(hb)
    assert len({ha, hb}) == 1


def test_np_hashable_hash_does_not_mutate_the_array():
    array = np.array([-0.0, 1.0])
    wrapped = utils.np_hashable(array)
    hash(wrapped)
    # Neither the caller's array nor the wrapped copy loses the sign.
    assert np.signbit(array[0])
    assert np.signbit(wrapped._array[0])


def test_np_hashable_separates_different_arrays():
    arrays = [
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
        np.array([1, 1]),
        np.array([0.0, 0.5]),
        np.array([0.0, -0.5]),
    ]
    wrapped = [utils.np_hashable(a) for a in arrays]
    assert len(set(wrapped)) == len(arrays)
    assert len({hash(w) for w in wrapped}) == len(arrays)


def test_np_hashable_cut_matrices_of_any_dtype_are_one_key():
    """The actual-causation cut cache keys on wrapped cut matrices."""
    cut = np.array([[0, 1], [0, 0]])
    keys = {
        utils.np_hashable(cut),
        utils.np_hashable(cut.astype(bool)),
        utils.np_hashable(cut.astype(float)),
    }
    assert len(keys) == 1


def test_np_hash_separates_arrays_with_same_bytes_but_different_shape():
    a = np.zeros((2, 2), dtype=np.int32)
    b = np.zeros((4,), dtype=np.int32)
    assert a.tobytes() == b.tobytes()
    assert utils.np_hash(a) != utils.np_hash(b)


def test_np_hash_separates_arrays_with_same_bytes_but_different_dtype():
    a = np.zeros((1,), dtype=np.float64)
    b = np.zeros((2,), dtype=np.int32)
    assert a.tobytes() == b.tobytes()
    assert utils.np_hash(a) != utils.np_hash(b)
    c = np.array([0, 1], dtype=np.int32)
    d = c.view(np.float32)
    assert utils.np_hash(c) != utils.np_hash(d)


def test_np_hash_equal_for_equal_arrays_regardless_of_memory_order():
    x = np.arange(6.0).reshape(2, 3)
    assert utils.np_hash(x) == utils.np_hash(x.copy())
    assert utils.np_hash(x) == utils.np_hash(np.asfortranarray(x))
    view = x[:, ::2]
    assert not view.flags.c_contiguous
    assert utils.np_hash(view) == utils.np_hash(np.ascontiguousarray(view))
    assert utils.np_hash(None) == hash(None)


def test_np_hash_preserves_scalar_shape_and_structured_fields():
    assert utils.np_hash(np.zeros(())) != utils.np_hash(np.zeros(1))
    assert utils.np_hash(np.zeros(1, dtype=[("i", "i8")])) != utils.np_hash(
        np.zeros(1, dtype=[("j", "i8")])
    )
