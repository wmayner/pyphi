import numpy as np
from hypothesis import HealthCheck
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pyphi.serialize.arrays import array_to_bytes
from pyphi.serialize.arrays import bytes_to_array
from test.hypothesis_utils import example_budget


@settings(max_examples=example_budget(100), suppress_health_check=[HealthCheck.too_slow])
@given(
    hnp.arrays(
        dtype=st.sampled_from([np.float64, np.float32, np.int64, np.bool_]),
        shape=hnp.array_shapes(min_dims=0, max_dims=4, max_side=6),
    )
)
def test_array_round_trip_is_bit_identical(arr):
    restored = bytes_to_array(array_to_bytes(arr))
    assert restored.dtype == arr.dtype
    assert restored.shape == arr.shape
    # Compare raw bytes for true bit-identity (captures NaN bit patterns,
    # which value equality treats as unequal).
    assert restored.tobytes() == arr.tobytes()


def test_non_contiguous_array_round_trips():
    arr = np.arange(24, dtype=np.float64).reshape(4, 6)[:, ::2]
    assert not arr.flags["C_CONTIGUOUS"]
    restored = bytes_to_array(array_to_bytes(arr))
    assert np.array_equal(restored, arr)


def test_array_to_bytes_matches_numpy_save_and_preserves_fortran_order():
    import io

    cases = [
        np.array(3.14),
        np.zeros((0, 3), dtype=np.float64),
        np.arange(12, dtype=np.int32).reshape(3, 4),
        np.asfortranarray(np.arange(12, dtype=np.float64).reshape(3, 4)),
        np.arange(24, dtype=np.float32).reshape(2, 3, 4)[::2, :, ::2],
        np.array([True, False, True]),
        np.array([1 + 2j, 3 - 4j]),
    ]
    for arr in cases:
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        got = array_to_bytes(arr)
        assert got == buf.getvalue()
        restored = bytes_to_array(got)
        assert np.array_equal(restored, arr)
        assert restored.dtype == arr.dtype
        assert restored.shape == arr.shape
        if arr.ndim > 1 and arr.size > 0:
            assert restored.flags.f_contiguous == arr.flags.f_contiguous
