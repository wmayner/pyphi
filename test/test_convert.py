from fractions import Fraction
from math import ldexp
from math import log2

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Substrate
from pyphi import convert
from pyphi.exceptions import InvalidTPM
from test.hypothesis_utils import example_budget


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


def letters_of(table):
    """Both letters of every unit, as an array of shape (states, units, 2)."""
    size = len(table)
    return convert._binary_marginals(table).reshape(
        size, size.bit_length() - 1, 2, order="F"
    )


def exact_letters(row):
    """Sum the stored entries of one row as rationals, by unit and letter."""
    terms = [Fraction(p) for p in row.tolist()]
    return [
        [
            sum(p for s, p in enumerate(terms) if s >> unit & 1 == letter)
            for letter in (0, 1)
        ]
        for unit in range(len(terms).bit_length() - 1)
    ]


def absorbing_rows(size):
    """One dominant entry per row beside entries that each round it upward.

    An addition moves a sum in [1/2, 1) by a whole unit in the last place
    when the other term is just over half of one, so the error counts the
    additions that the dominant entry takes part in.
    """
    table = np.full((size, size), 2.0**-54 * (1 + 2.0**-20))
    np.fill_diagonal(table, 0.75)
    return table


@pytest.mark.parametrize("n", range(1, 9))
def test_binary_marginals_error_grows_with_units_not_states(n):
    """Each letter is a balanced sum, so n - 1 roundings bound its error."""
    rng = np.random.default_rng(n)
    size = 1 << n
    wide = rng.random((size, size)) ** 20
    wide[:, ::3] *= 2.0**-900
    wide[:, ::5] = 0
    for table in (absorbing_rows(size), wide):
        actual = letters_of(table)
        for state in range(0, size, max(1, size // 8)):
            exact = exact_letters(table[state])
            for unit, letter in np.ndindex(n, 2):
                value, reference = (
                    Fraction(actual[state, unit, letter]),
                    exact[unit][letter],
                )
                assert abs(value - reference) <= (n - 1) * reference / 2**53
                assert (value > 0) == (reference > 0)


@pytest.mark.parametrize("n", [1, 3, 8, 10])
def test_binary_marginals_depend_only_on_the_row(n):
    """Memory layout, position and batch leave every bit unchanged.

    Inferred connectivity compares the factor's rows exactly, so equal input
    rows must have equal marginals.
    """
    rng = np.random.default_rng(n)
    size = 1 << n
    table = rng.random((size, size)) ** 8
    expected = letters_of(table)
    for same in (np.asfortranarray(table), np.repeat(table, 2, axis=1)[:, ::2]):
        np.testing.assert_array_equal(letters_of(same), expected)
    order = rng.integers(size, size=size)
    np.testing.assert_array_equal(letters_of(table[order]), expected[order])
    np.testing.assert_array_equal(letters_of(table[::-1]), expected[::-1])


@pytest.mark.parametrize(("n", "noise"), [(7, 1e-3), (8, 2e-3), (9, 3e-3)])
def test_on_only_export_accepts_ordinary_noise(n, noise):
    """Rounding in the sums must not exhaust the tolerance on the OFF tail."""
    rng = np.random.default_rng(n)
    on = np.where(rng.random((1 << n, n)) < 0.5, noise, 1 - noise)
    joint = convert.state_by_unit2state_by_state(on)
    result = convert.to_2dimensional(convert.state_by_state2state_by_unit(joint))
    np.testing.assert_allclose(result, on, rtol=1e-13, atol=0)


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


def test_binary_marginals_empty_and_tiny_off_tail():
    assert convert._binary_marginals(np.ones((1, 1))).shape == (0, 2)
    # Only one OFF entry is nonzero, even though its ON complement rounds to 1.
    tiny = np.nextafter(0.0, 1.0)
    table = np.zeros((4, 4))
    table[:, 0] = tiny
    table[:, -1] = 1
    for view in (table, np.asfortranarray(table), table[::-1]):
        factors = letters_of(view)
        assert np.all(factors[..., 0] == tiny)
        assert np.all(factors[..., 1] == 1)
        with pytest.raises(ValueError, match="probability of state 0"):
            convert.state_by_state2state_by_unit(view)


@pytest.mark.parametrize("n", range(4, 10))
def test_fixed_point_projection_keeps_both_letters(n):
    """All subset sums of a normalized 52-bit grid row are exactly representable."""
    rng = np.random.default_rng(n)
    size = 1 << n
    # Random spacings give dependent as well as independent joint laws.
    points = rng.integers(0, 1 << 52, (size, size - 1))
    joint = np.diff(np.sort(points), prepend=0, append=1 << 52) / (1 << 52)
    epsilon = 2.0**-52
    joint[0] = 0
    joint[0, 0], joint[0, -1] = epsilon, 1 - epsilon
    for table in (joint, np.asfortranarray(joint), joint[::-1, ::-1]):
        actual = convert.to_2dimensional(convert.state_by_state2state_by_unit(table))
        reference = letters_of(table)
        np.testing.assert_array_equal(actual, reference[..., 1])
        np.testing.assert_array_equal(1 - actual, reference[..., 0])


@st.composite
def _projection_case(draw):
    """Vary the size, memory layout and location of one nontrivial joint law."""
    size = 1 << draw(st.integers(2, 8))
    table = np.eye(size)
    layout = draw(st.sampled_from(["C", "F", "swapped", "strided"]))
    if layout == "F":
        table = np.asfortranarray(table)
    elif layout == "swapped":
        table = table.astype(table.dtype.newbyteorder())
    elif layout == "strided":
        table = table[::-1, ::-1]
    return table, draw(st.integers(0, size - 1))


@settings(max_examples=example_budget(30), deadline=None)
@given(case=_projection_case(), data=st.data())
def test_sparse_joint_projection_agrees_with_integer_sums(case, data):
    table, row = case
    grid = 1 << 52
    cuts = sorted(data.draw(st.lists(st.integers(0, grid), max_size=15)))
    weights = [0] * len(table)
    for left, right in zip([0, *cuts], [*cuts, grid], strict=True):
        weights[data.draw(st.integers(0, len(table) - 1))] += right - left
    table[row] = np.array(weights) / grid
    observed = convert.to_2dimensional(convert.state_by_state2state_by_unit(table))
    for bit, on in enumerate(observed[row]):
        count = sum(w for i, w in enumerate(weights) if i & (1 << bit))
        assert on == count / grid
        assert 1 - on == (grid - count) / grid


@settings(max_examples=example_budget(25), deadline=None)
@given(case=_projection_case(), exponent=st.integers(54, 1074))
def test_projection_refuses_to_drop_a_positive_off_probability(case, exponent):
    table, row = case
    table[row] = 0.0
    table[row, -1] = 1.0
    table[row, 0] = ldexp(1.0, -exponent)
    with pytest.raises(ValueError, match="probability of state 0"):
        convert.state_by_state2state_by_unit(table)


@pytest.mark.parametrize("off", [0.0005, 1e-5, 3e-9, 1e-12, 3e-16])
def test_projection_keeps_ordinary_off_probabilities(off):
    """The complement is off by up to 1e-16, which is much only for tiny values."""
    table = np.array([[off, 1 - off], [0.5, 0.5]])
    if off < 1e-9:
        with pytest.raises(ValueError, match=f"state 0 .{off}. is too small"):
            convert.state_by_state2state_by_unit(table)
    else:
        result = convert.to_2dimensional(convert.state_by_state2state_by_unit(table))
        np.testing.assert_array_equal(result, table[:, 1:])
        np.testing.assert_array_equal(Substrate(table).factored_tpm, table[:, None, 1])


@pytest.mark.parametrize("n", [3, 6, 9])
def test_random_tables_can_be_projected(n):
    """Of thousands of probabilities, some are small, and after rounding, some are 0."""
    for seed in range(4):
        on = np.random.default_rng([n, seed]).random((1 << n, n))
        for table in (on, on.round(2)):
            joint = convert.state_by_unit2state_by_state(table)
            result = convert.to_2dimensional(convert.state_by_state2state_by_unit(joint))
            np.testing.assert_allclose(result, table, rtol=0, atol=1e-13)
            # What is impossible or certain stays so, although the sums are rounded.
            np.testing.assert_array_equal(result == 0, table == 0)
            np.testing.assert_array_equal(result == 1, table == 1)


def test_projection_checks_every_row_before_taking_complements():
    """A last-row tail below the grid or a wrong row sum invalidates the shortcut."""
    joint = np.eye(256)
    for extra in (np.nextafter(0.0, 1.0), 2.0**-52):
        joint[-1, 0] = extra
        with pytest.raises(ValueError, match="probability of state 0"):
            convert.state_by_state2state_by_unit(joint)

    # Complementary matrix products can agree while losing all the small
    # terms. Independent balanced sums still see them.
    joint[-1] = 0
    joint[-1, 127:129] = 0.5
    joint[-1, 129:] = 2.0**-55
    assert convert._exact_binary_projection(joint, 8) is None
    expected = letters_of(joint)[..., 1]
    result = convert.to_2dimensional(convert.state_by_state2state_by_unit(joint))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("n", [2, 6])
@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({0: 0.9}, r"row 1 \(input state \(1, 0.*\) sums to 0\.9, not 1"),
        ({0: 1.5, 1: -0.5}, r"row 1 .* next state \(0, 0.* is 1\.5"),
    ],
)
def test_a_wrong_state_by_state_row_is_named(n, entries, message):
    tpm = np.eye(2**n)
    tpm[1] = 0
    for column, value in entries.items():
        tpm[1, column] = value
    with pytest.raises(InvalidTPM, match=message):
        convert.state_by_state2state_by_unit(tpm)


@pytest.mark.parametrize("value", [1.5, -0.1, np.nan])
def test_a_state_by_unit_entry_that_is_not_a_probability_is_named(value):
    tpm = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    tpm[2, 1] = value
    message = rf"input state \(0, 1\): P\(unit 1 = 1\) = {value}, which is not a prob"
    with pytest.raises(InvalidTPM, match=message):
        convert.state_by_unit2state_by_state(tpm)
