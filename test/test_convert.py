from math import log2

import numpy as np

from pyphi import convert


def test_le_index2state():
    assert convert.le_index2state(7, 8) == (1, 1, 1, 0, 0, 0, 0, 0)
    assert convert.le_index2state(1, 3) == (1, 0, 0)
    assert convert.le_index2state(8, 4) == (0, 0, 0, 1)


def test_be_index2state():
    assert convert.be_index2state(7, 8) == (0, 0, 0, 0, 0, 1, 1, 1)
    assert convert.be_index2state(1, 3) == (0, 0, 1)
    assert convert.be_index2state(8, 4) == (1, 0, 0, 0)


# fmt: off
state_by_unit = np.array([
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 0],
], dtype=float)
state_by_state = np.array([
    [1, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0, 0, 0, 0],
], dtype=float)
state_by_node_nondet = np.array([
    [0.0, 0.0],
    [0.5, 0.5],
    [0.5, 0.5],
    [1.0, 1.0],
])
state_by_state_nondet = np.array([
    [1.00, 0.00, 0.00, 0.00],
    [0.25, 0.25, 0.25, 0.25],
    [0.25, 0.25, 0.25, 0.25],
    [0.00, 0.00, 0.00, 1.00],
])
nd_state_by_node = np.array([
    [[[[1, 0, 0, 1],
       [1, 0, 1, 1]],

      [[0, 0, 0, 0],
       [0, 1, 1, 0]]],


     [[[0, 0, 1, 0],
       [0, 0, 0, 0]],

      [[0, 0, 1, 1],
       [0, 1, 0, 1]]]],



    [[[[1, 0, 1, 1],
       [1, 1, 0, 1]],

      [[0, 1, 1, 0],
       [0, 1, 0, 0]]],


     [[[0, 0, 0, 0],
       [0, 1, 1, 0]],

      [[0, 1, 0, 1],
       [0, 1, 1, 1]]]],
], dtype=float)
twod_state_by_node = np.array([
    [1, 0, 0, 1],
    [1, 0, 1, 1],
    [0, 0, 1, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 1],
    [0, 1, 0, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 1, 1, 0],
    [0, 1, 0, 0],
    [0, 1, 0, 1],
    [0, 1, 1, 1],
])
nonsquare_deterministic_1 = np.array([
    [1, 0, 0],
    [0, 1, 1],
    [1, 1, 0],
    [0, 0, 1],
])
nonsquare_deterministic_2 = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [0, 0],
    [0, 1],
    [1, 1],
    [1, 0],
])
nonsquare_nondeterministic_1 = np.array([
    [0.8, 0.1, 0.3],
    [0.9, 0.5, 0.3],
    [0.2, 0.8, 0.9],
    [0.3, 0.4, 0.1],
])
nonsquare_nondeterministic_2 = np.array([
    [0.0, 0.0],
    [0.9, 0.1],
    [0.3, 0.8],
    [0.3, 0.1],
    [0.6, 0.3],
    [0.5, 0.6],
    [0.9, 0.2],
    [0.8, 0.1],
])
# fmt: on


def test_to_multidimensional():
    # Identity
    assert np.array_equal(
        convert.to_multidimensional(nd_state_by_node), nd_state_by_node
    )

    for tpm in [
        state_by_unit,
        twod_state_by_node,
        nonsquare_deterministic_1,
        nonsquare_deterministic_2,
        nonsquare_nondeterministic_1,
        nonsquare_nondeterministic_2,
    ]:
        S = tpm.shape[0]
        N = int(log2(S))
        result = convert.to_multidimensional(tpm)
        for i in range(S):
            state = convert.le_index2state(i, N)
            assert np.array_equal(result[state], tpm[i])


def test_to_2dimensional():
    # Identity
    assert np.array_equal(convert.to_2dimensional(state_by_unit), state_by_unit)
    # Idempotency
    for tpm in [
        state_by_unit,
        state_by_node_nondet,
        twod_state_by_node,
        nonsquare_deterministic_1,
        nonsquare_deterministic_2,
        nonsquare_nondeterministic_1,
        nonsquare_nondeterministic_2,
    ]:
        nd = convert.to_multidimensional(tpm)
        assert np.array_equal(convert.to_2dimensional(nd), tpm)


def test_binary_marginals_preserve_both_ordered_sums():
    """Compare both letters bit for bit across layouts and row batches."""
    rng = np.random.default_rng(42)
    for n in (1, 4, 6, 7, 8, 10):
        size = 1 << n
        columns = np.arange(size)
        tpm = rng.random((size, size))
        tpm[:, ::2] *= 2.0**-900
        tpm /= tpm.sum(axis=1, keepdims=True)
        for table in (tpm, tpm.T, tpm[::-1, ::-1]):
            factors = convert._binary_marginals(table).reshape(size, n, 2, order="F")
            for unit in range(n):
                on = (columns & (1 << unit)) != 0
                for letter, mask in enumerate((~on, on)):
                    expected = np.ascontiguousarray(table[:, mask]).sum(axis=1)
                    np.testing.assert_array_equal(factors[:, unit, letter], expected)


def test_state_by_state2state_by_node():
    result = convert.state_by_state2state_by_unit(state_by_state)
    expected = convert.to_multidimensional(state_by_unit)
    print("Result:")
    print(result)
    print("Expected:")
    print(expected)
    assert np.array_equal(result, expected)


def test_state_by_node2state_by_state_single_element():
    # fmt: off
    tpm = np.array([
        [0],
        [1],
    ])
    expected = np.array([
        [1, 0],
        [0, 1],
    ]).astype(float)
    # fmt: on
    result = convert.state_by_unit2state_by_state(tpm)
    assert np.array_equal(result, expected)


def test_state_by_node2state_by_state_asymmetric():
    # fmt: off
    tpm = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
    ])
    expected = np.array([
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    ]).astype(float)
    # fmt: on
    result = convert.state_by_unit2state_by_state(tpm)
    assert np.array_equal(result, expected)


def test_state_by_node2state_by_state():
    # fmt: off
    sbn_tpm = np.array([
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
    ])
    expected = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]).astype(float)
    # fmt: on
    result = convert.state_by_unit2state_by_state(sbn_tpm)
    assert np.array_equal(result, expected)


def test_nondet_state_by_node2state_by_state():
    # Test for nondeterministic TPM.
    result = convert.state_by_unit2state_by_state(state_by_node_nondet)
    expected = state_by_state_nondet
    assert np.array_equal(result, expected)


def test_nondet_state_by_state2state_by_node():
    # Test for nondeterministic TPM.
    result = convert.state_by_state2state_by_unit(state_by_state_nondet)
    expected = convert.to_multidimensional(state_by_node_nondet)
    assert np.array_equal(result, expected)


def test_2_d_state_by_node2state_by_state():
    # Check with 2-D form.
    result = convert.state_by_unit2state_by_state(state_by_unit)
    expected = state_by_state
    assert np.array_equal(result, expected)


def test_n_d_state_by_node2state_by_state():
    # Check with N-D form.
    sbn = convert.to_multidimensional(state_by_unit)
    result = convert.state_by_unit2state_by_state(sbn)
    expected = state_by_state
    assert np.array_equal(result, expected)


def test_nonsquare_deterministic_1_state_by_node2state_by_state():
    result = convert.state_by_unit2state_by_state(nonsquare_deterministic_1)
    # fmt: off
    answer = np.array([
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(result, answer)


def test_nonsquare_deterministic_2_state_by_node2state_by_state():
    result = convert.state_by_unit2state_by_state(nonsquare_deterministic_2)
    # fmt: off
    answer = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, 1, 0, 0],
    ])
    # fmt: on
    assert np.array_equal(result, answer)


def test_nonsquare_nondeterministic_1_state_by_node2state_by_state():
    result = convert.state_by_unit2state_by_state(nonsquare_nondeterministic_1)
    # fmt: off
    answer = np.array([
        [0.126, 0.504, 0.014, 0.056, 0.054, 0.216, 0.006, 0.024],
        [0.035, 0.315, 0.035, 0.315, 0.015, 0.135, 0.015, 0.135],
        [0.016, 0.004, 0.064, 0.016, 0.144, 0.036, 0.576, 0.144],
        [0.378, 0.162, 0.252, 0.108, 0.042, 0.018, 0.028, 0.012],
    ])
    # fmt: on
    assert np.allclose(result, answer)


def test_nonsquare_nondeterministic_2_state_by_node2state_by_state():
    result = convert.state_by_unit2state_by_state(nonsquare_nondeterministic_2)
    # fmt: off
    answer = np.array([
        [1.  , 0.  , 0.  , 0.  ],
        [0.09, 0.81, 0.01, 0.09],
        [0.14, 0.06, 0.56, 0.24],
        [0.63, 0.27, 0.07, 0.03],
        [0.28, 0.42, 0.12, 0.18],
        [0.2 , 0.2 , 0.3 , 0.3 ],
        [0.08, 0.72, 0.02, 0.18],
        [0.18, 0.72, 0.02, 0.08],
    ])
    # fmt: on
    assert np.allclose(result, answer)


def test_state_by_state2state_by_node_rejects_non_power_of_two():
    import pytest

    tpm = np.ones((9, 9)) / 9
    with pytest.raises(ValueError, match="integer"):
        convert.state_by_state2state_by_unit(tpm)


def test_reverse_bits_edge_cases_and_involution():
    import pytest

    assert convert.reverse_bits(0, 0) == 0
    for n in range(1, 7):
        for i in range(1 << n):
            rev = convert.reverse_bits(i, n)
            assert convert.reverse_bits(rev, n) == i
            assert rev == int(bin(i)[2:].zfill(n)[::-1], 2)
    with pytest.raises(ValueError, match="non-negative"):
        convert.reverse_bits(0, -1)


def test_state_index_roundtrip_and_validation():
    import pytest

    assert convert.state2be_index(()) == 0
    assert convert.state2le_index(()) == 0
    # Accepts arbitrary iterables, not only sliceable sequences.
    assert convert.state2le_index(x for x in (1, 0, 1)) == 5
    assert convert.state2be_index(x for x in (1, 0, 1)) == 5

    for n in range(1, 6):
        for i in range(1 << n):
            assert convert.state2le_index(convert.le_index2state(i, n)) == i
            assert convert.state2be_index(convert.be_index2state(i, n)) == i

    for bad in ((2,), (0, -1)):
        with pytest.raises(ValueError, match="binary"):
            convert.state2be_index(bad)
        with pytest.raises(ValueError, match="binary"):
            convert.state2le_index(bad)


def test_be2le_state_by_state_involution_dtype_and_validation():
    import pytest

    rng = np.random.default_rng(123)
    for n in (0, 1, 2, 3, 4):
        size = 1 << n
        mat = rng.integers(0, 1000, size=(size, size), dtype=np.int32)
        converted = convert.be2le_state_by_state(mat)
        assert converted.dtype == mat.dtype
        assert converted is not mat
        # Check against naive elementwise bit-reversal.
        for i in range(size):
            for j in range(size):
                assert converted[i, j] == mat[convert.be2le(i, n), convert.be2le(j, n)]
        # Involution: applying twice recovers the original matrix.
        assert np.array_equal(convert.be2le_state_by_state(converted), mat)

    with pytest.raises(ValueError, match="square"):
        convert.be2le_state_by_state(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="integer"):
        convert.be2le_state_by_state(np.zeros((3, 3)))


def test_sbn_sbs_roundtrip_and_edge_cases():
    import pytest

    rng = np.random.default_rng(456)
    sbn = rng.random((1 << 5, 5))
    sbs = convert.state_by_unit2state_by_state(sbn)
    assert sbs.shape == (32, 32)
    assert np.allclose(sbs.sum(axis=1), 1.0)
    recovered = convert.to_2dimensional(convert.state_by_state2state_by_unit(sbs))
    assert np.allclose(recovered, sbn, atol=1e-14)

    # Zero-node next state produces a single-column array of ones.
    empty_next = np.empty((4, 0), dtype=float)
    assert np.array_equal(
        convert.state_by_unit2state_by_state(empty_next), np.ones((4, 1))
    )
    # Zero-node state-by-state TPM produces empty shape (0,).
    assert convert.state_by_state2state_by_unit(np.array([[1.0]])).shape == (0,)
    with pytest.raises(ValueError, match="square"):
        convert.state_by_state2state_by_unit(np.ones((2, 4)))
