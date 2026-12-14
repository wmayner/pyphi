"""Tests for the sequence-class distributions of the macro TPM construction
(Marshall et al. 2026, Eqs. 31, 35-36)."""

import itertools
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from pyphi.macro.tpm import _unit_sequence_distributions


def _unit(micro_constituents, micro_grain):
    """The two attributes of a unit that the chain reads."""
    return SimpleNamespace(
        micro_constituents=tuple(micro_constituents), micro_grain=micro_grain
    )


def _random_transition(rng, num_states, zero_fraction=0.0):
    """A row-stochastic matrix, optionally with exact zeros."""
    transition = rng.random((num_states, num_states))
    if zero_fraction:
        transition[rng.random((num_states, num_states)) < zero_fraction] = 0.0
        transition[transition.sum(axis=1) == 0.0, 0] = 1.0
    return transition / transition.sum(axis=1, keepdims=True)


def _state_classes(num_states, micro_constituents):
    """The ``U^J`` state class of every universe state: constituent ``k``
    supplies bit ``k``."""
    return [
        sum(((state >> u) & 1) << k for k, u in enumerate(micro_constituents))
        for state in range(num_states)
    ]


def _by_path_enumeration(transition, micro_constituents, tau):
    """The distribution straight from its definition.

    Sums the probability of every micro path of ``tau`` updates into the
    sequence of classes it visits; the class after update ``k + 1`` is
    digit ``k`` of the index, least significant first.
    """
    num_states = transition.shape[0]
    classes = _state_classes(num_states, micro_constituents)
    num_classes = 2 ** len(micro_constituents)
    out = np.zeros((num_states, num_classes**tau))
    for start in range(num_states):
        for path in itertools.product(range(num_states), repeat=tau):
            probability = 1.0
            previous = start
            for state in path:
                probability *= transition[previous, state]
                previous = state
            index = sum(classes[u] * num_classes**k for k, u in enumerate(path))
            out[start, index] += probability
    return out


def _dense_chain(transition, micro_constituents, tau):
    """A reference that carries the universe state through every update.

    Holds the joint distribution of the class sequence so far and the
    current universe state, appends the class of each new state as the
    next digit, and sums the universe state out at the end.
    """
    num_states = transition.shape[0]
    num_classes = 2 ** len(micro_constituents)
    indicator = np.eye(num_classes)[_state_classes(num_states, micro_constituents)]
    joint = np.eye(num_states)[:, np.newaxis, :]
    for _ in range(tau):
        advanced = np.einsum("xsu,uv->xsv", joint, transition)
        joint = np.einsum("xsv,va->xasv", advanced, indicator).reshape(
            num_states, -1, num_states
        )
    return joint.sum(axis=2)


# (number of micro units, constituents, micro grain)
SMALL_CASES = [
    (2, (0,), 1),
    (2, (1,), 2),
    (2, (0, 1), 3),
    (3, (1,), 3),
    (3, (0, 2), 1),
    (3, (0, 2), 2),
    (3, (0, 2), 3),
    (3, (2, 0), 2),
    (3, (0, 1, 2), 2),
    (4, (1, 3), 2),
    (4, (3,), 3),
    (4, (0, 1, 2, 3), 2),
]


@pytest.mark.parametrize(("n", "micro", "tau"), SMALL_CASES)
def test_matches_path_enumeration(n, micro, tau):
    rng = np.random.default_rng([n, tau, *micro])
    transition = _random_transition(rng, 2**n)
    result = _unit_sequence_distributions(transition, _unit(micro, tau))
    expected = _by_path_enumeration(transition, micro, tau)
    assert result.shape == (2**n, 2 ** (len(micro) * tau))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)


# Larger universes, constituents that are neither the lowest bits nor
# contiguous, and transition matrices with exact zeros.
CHAIN_CASES = [
    (5, (0, 1), 1, 0.0),
    (5, (1, 4), 2, 0.0),
    (5, (4, 2), 3, 0.0),
    (5, (0, 2, 3), 2, 0.5),
    (6, (0, 3, 5), 1, 0.0),
    (6, (0, 3, 5), 2, 0.0),
    (6, (1, 4), 3, 0.5),
    (6, (5,), 4, 0.0),
    (7, (0, 2, 4, 6), 2, 0.3),
    (7, (6, 1), 3, 0.0),
]


@pytest.mark.parametrize(("n", "micro", "tau", "zero_fraction"), CHAIN_CASES)
def test_matches_dense_chain(n, micro, tau, zero_fraction):
    rng = np.random.default_rng([n, tau, *micro])
    transition = _random_transition(rng, 2**n, zero_fraction)
    result = _unit_sequence_distributions(transition, _unit(micro, tau))
    expected = _dense_chain(transition, micro, tau)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.sum(axis=1), 1.0, rtol=0, atol=1e-13)


def test_dense_chain_reference_matches_path_enumeration():
    """The two references agree, so the larger cases rest on the definition."""
    rng = np.random.default_rng(7)
    transition = _random_transition(rng, 8)
    for micro, tau in [((0, 2), 3), ((2, 1), 2), ((1,), 1)]:
        np.testing.assert_allclose(
            _dense_chain(transition, micro, tau),
            _by_path_enumeration(transition, micro, tau),
            rtol=0,
            atol=1e-14,
        )


@pytest.mark.parametrize("tau", [1, 2, 3, 4])
def test_sequence_index_digits_on_a_deterministic_chain(tau):
    """On a deterministic chain each start state has one sequence, whose
    index has the class after update ``k + 1`` as digit ``k``."""
    n, micro = 4, (2, 0)
    num_states = 2**n
    successor = (np.arange(num_states) * 5 + 3) % num_states  # a permutation
    transition = np.zeros((num_states, num_states))
    transition[np.arange(num_states), successor] = 1.0
    classes = _state_classes(num_states, micro)
    num_classes = 2 ** len(micro)
    result = _unit_sequence_distributions(transition, _unit(micro, tau))
    expected = np.zeros_like(result)
    for start in range(num_states):
        state = start
        index = 0
        for k in range(tau):
            state = int(successor[state])
            index += classes[state] * num_classes**k
        expected[start, index] = 1.0
    np.testing.assert_array_equal(result, expected)


def test_does_not_write_to_the_transition_matrix():
    rng = np.random.default_rng(11)
    transition = _random_transition(rng, 16)
    transition.flags.writeable = False
    for tau in (1, 2, 3):
        _unit_sequence_distributions(transition, _unit((1, 2), tau))


def _peak_bytes(function):
    """The largest traced allocation total while ``function`` runs."""
    already_tracing = tracemalloc.is_tracing()
    if already_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        function()
        return tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()


@pytest.mark.parametrize(("n", "micro", "tau"), [(8, (0, 1, 2, 3), 2), (7, (0, 1), 3)])
def test_no_array_spans_the_full_sequence_and_the_universe_state(n, micro, tau):
    """Peak memory stays below one array over (start state, all class
    sequences but the last digit, universe state), which a chain that
    carries the universe state through the last update must hold."""
    rng = np.random.default_rng(3)
    num_states = 2**n
    transition = _random_transition(rng, num_states)
    unit = _unit(micro, tau)
    num_classes = 2 ** len(micro)
    dense_joint_bytes = num_states * num_classes ** (tau - 1) * num_states * 8
    peak = _peak_bytes(lambda: _unit_sequence_distributions(transition, unit))
    assert peak < dense_joint_bytes


def test_large_class_transition_avoids_strided_summation_drift():
    """Fancy-indexing axis 1 yields an F-contiguous copy whose axis-1 sum
    falls back to sequential accumulation; np.take preserves pairwise accuracy."""
    n = 12
    num_states = 2**n
    p0 = 0.026596993576865856
    cols = np.arange(num_states)
    row = np.where((cols & 1) == 1, p0, 1.0 - p0) * (0.5 ** (n - 1))
    transition = np.broadcast_to(row, (num_states, num_states)).copy()
    result = _unit_sequence_distributions(transition, _unit((0,), 1))
    assert np.abs(result.sum(axis=1) - 1.0).max() < 1e-14
