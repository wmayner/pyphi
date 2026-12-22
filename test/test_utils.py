import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from pyphi import config
from pyphi import numerics
from pyphi import utils

from .hypothesis_utils import anything
from .hypothesis_utils import finite_floats
from .hypothesis_utils import iterable_or_list


def test_all_states():
    assert list(utils.all_states(0)) == [()]
    assert list(utils.all_states(1)) == [(0,), (1,)]
    states = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]
    assert list(utils.all_states(3)) == states
    assert list(utils.all_states(3, big_endian=True)) == [
        tuple(reversed(state)) for state in states
    ]
    # Sequence spec (k-ary): ternary first node, binary second — little-endian
    assert list(utils.all_states((3, 2))) == [
        (0, 0),
        (1, 0),
        (2, 0),
        (0, 1),
        (1, 1),
        (2, 1),
    ]
    # Empty sequence: exactly one state, the empty tuple
    assert list(utils.all_states(())) == [()]
    # Sequence spec with big_endian=True
    assert list(utils.all_states((3, 2), big_endian=True)) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
    ]


def test_eq():
    phi = 0.5
    epsilon = 10 ** (-config.numerics.precision)
    close_enough = phi - epsilon / 2
    not_quite = phi - epsilon * 2
    assert numerics.eq(phi, close_enough)
    assert not numerics.eq(phi, not_quite)
    assert not numerics.eq(phi, (phi - phi))


@given(finite_floats())
def test_eq_reflexive(x):
    assert numerics.eq(x, x)


@given(finite_floats(), finite_floats())
def test_eq_symmetric(x, y):
    assert numerics.eq(x, y) == numerics.eq(y, x)


@given(finite_floats())
def test_is_positive_matches_sign(x):
    if numerics.eq(x, 0):
        assert not numerics.is_positive(x)
    else:
        assert numerics.is_positive(x) == (x > 0)


@given(finite_floats())
def test_is_nonpositive_matches_sign(x):
    assert numerics.is_nonpositive(x) == (x <= 0)


def test_powerset():
    a = np.arange(2)
    assert list(utils.powerset(a)) == [(), (0,), (1,), (0, 1)]


def test_powerset_takes_iterable():
    a = iter([0, 1])
    assert list(utils.powerset(a)) == [(), (0,), (1,), (0, 1)]


def test_np_hashable():
    a = np.ones((2, 2))
    a_hashable = utils.np_hashable(a)
    s = {a_hashable}
    assert a_hashable in s
    s.add(a_hashable)
    assert len(s) == 1

    b = np.zeros((2, 2))
    b_hashable = utils.np_hashable(b)
    assert b_hashable not in s
    s.add(b_hashable)
    assert len(s) == 2

    c = np.zeros((2, 2))
    c_hashable = utils.np_hashable(c)
    assert c_hashable == b_hashable
    assert c_hashable in s


@given(iterable_or_list(anything()))
def test_try_len(iterable):
    expected = len(iterable) if hasattr(iterable, "__len__") else None
    assert utils.try_len(iterable) == expected


@given(st.lists(iterable_or_list(anything())))
def test_try_len_multiple_iterables(iterables):
    """Test try_len returns minimum length when given multiple iterables."""
    expected = min(
        (len(it) for it in iterables if hasattr(it, "__len__")),
        default=None,
    )
    assert utils.try_len(*iterables) == expected


def test_np_hashable_caches_hash(monkeypatch):
    calls = 0
    real_np_hash = utils.np_hash

    def counting_hash(a):
        nonlocal calls
        calls += 1
        return real_np_hash(a)

    monkeypatch.setattr(utils, "np_hash", counting_hash)
    wrapped = utils.np_hashable(np.array([[1.0, -0.0], [0.5, 2.0]]))
    first = hash(wrapped)
    second = hash(wrapped)
    third = hash(wrapped)
    assert first == second == third
    assert calls == 1


def test_substate_small_and_large():
    nodes = tuple(range(10))
    state = tuple(i % 2 for i in range(10))
    for subset in ((0, 3), (9, 7, 5, 3, 1, 0)):
        assert utils.substate(nodes, state, subset) == tuple(
            state[nodes.index(n)] for n in subset
        )


def test_all_states_rejects_negative_sizes():
    import pytest

    with pytest.raises(ValueError, match="non-negative"):
        list(utils.all_states(-1))
    with pytest.raises(ValueError, match="non-negative"):
        list(utils.all_states((2, -1)))
