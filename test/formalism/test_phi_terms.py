"""φ over a partition as a sum of terms, against an exact calculation in fractions."""

import itertools

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.core.tpm._unit_ops import marginalize_out
from pyphi.core.tpm._unit_ops import subset_table
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _mechanism_mip
from pyphi.formalism.iit4 import _system_mip
from pyphi.formalism.iit4._phi_terms import _distinct_rows
from pyphi.formalism.iit4._phi_terms import exact_phi as one_partition_phi
from pyphi.formalism.iit4._phi_terms import phi_terms
from test.formalism.search_systems import SEED
from test.formalism.search_systems import SYSTEMS
from test.formalism.search_systems import WITH_BACKGROUND
from test.formalism.search_systems import build
from test.formalism.search_systems import exact_factors
from test.formalism.search_systems import exact_phi
from test.formalism.search_systems import first_state
from test.formalism.search_systems import pairs
from test.formalism.search_systems import random_substrate
from test.formalism.search_systems import sample
from test.formalism.search_systems import settings


def _assert_exact(system, direction, mechanism, purview, state, rows, selectivity=0.3):
    """Compare φ over partitions, and its exact value, with fractions."""
    factors = exact_factors(system, direction, mechanism, purview, state)
    if not all(row[-1] for row in factors):
        # The state is impossible.
        selectivity = 0.0
    terms = phi_terms(system, direction, mechanism, purview, state, selectivity)
    if not selectivity:
        assert not terms.exact_phi(rows).any()
        return
    expected = np.array([exact_phi(factors, kept, selectivity) for kept in rows])
    exact = terms.exact_phi(rows)
    np.testing.assert_allclose(exact, expected, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(np.sign(exact), np.sign(expected))
    assert np.abs(terms.phi(rows) - expected).max() <= terms.rounding
    # The values don't depend on how many partitions are evaluated together.
    terms = phi_terms(system, direction, mechanism, purview, state, selectivity)
    batches = [terms.exact_phi(rows[i : i + 40]) for i in range(0, len(rows), 40)]
    np.testing.assert_array_equal(np.concatenate(batches), exact)


def _partitions(mechanism, purview, direction):
    table = _mechanism_mip.joint_partition_table(len(mechanism), len(purview))
    return table.kept(direction)


def _states(system, units):
    sizes = system.substrate.tpm.alphabet_sizes
    return itertools.product(*(range(sizes[unit]) for unit in units))


@pytest.mark.parametrize("name", SYSTEMS)
def test_mechanisms(name):
    with config.override(**settings("iit4_2026", True)):
        system = build(name)
        for direction, mechanism, purview in sample(list(pairs(system)), 12):
            rows = _partitions(mechanism, purview, direction)
            for state in sample(list(_states(system, purview)), 3):
                _assert_exact(system, direction, mechanism, purview, state, rows)


@pytest.mark.parametrize("name", WITH_BACKGROUND)
@pytest.mark.parametrize(
    "conditioning", ["CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"]
)
def test_systems_with_a_background(name, conditioning):
    options = settings("iit4_2026", True, background_conditioning=conditioning)
    with config.override(**options):
        system = build(name)
        units = system.unit_indices
        rows = _system_mip.partition_table(len(units))
        for direction in Direction.both():
            for state in _states(system, units):
                _assert_exact(system, direction, units, units, state, rows)


def test_average_over_a_background_with_small_denominators():
    """The averages are fractions of integers that fit into 64 bits."""
    units = (0, 1)
    rows = _system_mip.partition_table(2)
    tpm = np.random.default_rng(SEED).integers(1, 8, (8, 3)) / 8
    with config.override(**settings("iit4_2026", True)):
        system = System(Substrate(tpm), (1, 0, 1), subset=units)
        for state in _states(system, units):
            _assert_exact(system, Direction.CAUSE, units, units, state, rows)


def test_a_dependence_that_the_connectivity_omits():
    """It is averaged out, as if the probabilities didn't depend on that unit."""
    tpm = np.random.default_rng(SEED).integers(1, 8, (8, 3)) / 8
    connected = np.ones((3, 3), dtype=int)
    connected[0, 1] = 0
    averaged = tpm.copy()
    averaged[:, 1] = np.repeat(tpm[:, 1].reshape(4, 2).mean(axis=1), 2)
    units = (0, 1, 2)
    rows = _system_mip.partition_table(3)
    options = settings("iit4_2026", True)
    with config.override(**options, validate_connectivity=False):
        system = System(Substrate(tpm, cm=connected), (1, 0, 1))
        expected = System(Substrate(averaged, cm=connected), (1, 0, 1))
        for direction in Direction.both():
            for state in _states(system, units):
                arguments = direction, units, units, state, 0.5
                found = phi_terms(system, *arguments).exact_phi(rows)
                known = phi_terms(expected, *arguments).exact_phi(rows)
                np.testing.assert_array_equal(found, known)


@pytest.mark.parametrize("n_background", [4, 6])
def test_rounding_of_a_large_background(n_background):
    """φ is exact, and its rounding error within the bound, for a large background."""
    units = (0, 2)
    rows = _system_mip.partition_table(2)
    with config.override(**settings("iit4_2026", True)):
        for seed in range(4):
            sizes = (2,) * (2 + n_background)
            substrate = random_substrate(SEED + seed, sizes)
            system = System(substrate, first_state(substrate), subset=units)
            state = (seed & 1, seed >> 1)
            _assert_exact(system, Direction.CAUSE, units, units, state, rows)


@pytest.mark.parametrize("exponent", [300, 700, 1040, 1074])
def test_probabilities_near_the_smallest_float(exponent):
    """Factors that are too small for a float are computed from exact fractions."""
    tpm = np.random.default_rng(SEED).integers(1, 9, (8, 3)) * 2.0**-1074
    tpm = np.ldexp(tpm, 1074 - exponent)
    units = (0, 1, 2)
    rows = _system_mip.partition_table(3)
    with config.override(**settings("iit4_2026", True)):
        system = System(Substrate(tpm), (1, 1, 1))
        for state in [(0, 0, 0), (1, 0, 1)]:
            _assert_exact(system, Direction.CAUSE, units, units, state, rows)
        _assert_exact(system, Direction.EFFECT, units, units, (1, 1, 1), rows)


def test_rounding_error_of_large_terms():
    """The rounding error of φ grows with its terms, here about -1000 bits each."""
    rng = np.random.default_rng(SEED)
    on = rng.uniform(0.1, 0.9, (6, 2, 2))
    on[:, 1, 1] *= 1e-300
    factors = [np.full((2, 2), 0.5)] * 2 + list(np.stack([1 - on, on], axis=-1))
    substrate = Substrate.from_factors(factors, parents=[(0,), (1,)] + [(0, 1)] * 6)
    rows = rng.integers(4, size=(20, 6))
    with config.override(**settings("iit4_2026", True)):
        system = System(substrate, (1, 1) + (0,) * 6)
        purview = tuple(range(2, 8))
        _assert_exact(system, Direction.EFFECT, (0, 1), purview, (1,) * 6, rows)


@pytest.mark.parametrize("b", [0, 1])
def test_a_difference_too_small_for_a_float(b):
    """φ is zero, as for any difference that storing the probabilities can explain.

    A and C are ON if C was OFF. If it was ON, their probability of being ON is zero or
    the smallest float, and B decides which.
    """
    tpm = np.full((8, 3), 0.5)
    tpm[:, [0, 2]] = [[1.0]] * 4 + [[0.0], [0.0], [2.0**-1074], [2.0**-1074]]
    with config.override(**settings("iit4_2026", True)):
        system = System(Substrate(tpm), (0, b, 0))
        found = system.find_mip(Direction.EFFECT, (1,), (0, 2))
        phi = one_partition_phi(
            system, Direction.EFFECT, (1,), (0, 2), (1, 1), 0.5, {(1, 0), (1, 2)}
        )
    assert found.signed_phi == phi == 0


def test_impossible_state():
    """φ is zero over every partition of a state that can't occur."""
    substrate = Substrate(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float))
    units, rows = (0, 1), _system_mip.partition_table(2)
    with config.override(**settings("iit4_2026", True)):
        system = System(substrate, (1, 0))
        terms = phi_terms(system, Direction.EFFECT, units, units, (0, 1), 0.0)
    assert not terms.phi(rows).any()
    assert not terms.exact_phi(rows).any()
    assert terms.rounding == 0


@pytest.mark.parametrize("bound", [3, 1 << 20, 1 << 40])
def test_distinct_rows(bound):
    """Rows are told apart even if they don't fit into one integer."""
    rng = np.random.default_rng(SEED)
    values = rng.integers(0, bound, (12, 5))
    rows = values[rng.integers(0, len(values), 100)]
    rows[::7, 2] = 0
    first, which = _distinct_rows(rows, bound)
    assert len(first) == len(np.unique(rows, axis=0))
    np.testing.assert_array_equal(rows[first][which], rows)


@pytest.mark.parametrize(
    ("bound", "rows"),
    [
        # Read as one integer, these are equal modulo 2**64,
        (1 << 40, [[0, 0], [1 << 24, 0]]),
        # and these are equal when rounded to a float.
        (1 << 20, [[(1 << 20) - 1, 5, 1], [(1 << 20) - 1, 5, 2]]),
    ],
)
def test_distinct_rows_with_large_entries(bound, rows):
    first, which = _distinct_rows(np.array(rows), bound)
    assert sorted(first.tolist()) == [0, 1]
    np.testing.assert_array_equal(np.array(rows)[first][which], rows)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("n_outputs", [1, 4])
@pytest.mark.parametrize("size", [3, 8, 9])
def test_subset_table(size, n_outputs, deterministic):
    """Each entry averages the inputs whose bits aren't set, one after the other."""
    cells = np.random.default_rng(SEED).random((2, size, 3, n_outputs))
    if deterministic:
        cells = (cells < 0.5).astype(int)
    state = (1, 2, 0)
    table = subset_table(cells, state)
    assert len(table) == 8
    for kept, found in enumerate(table):
        axes = [axis for axis in range(3) if not kept >> axis & 1]
        expected = marginalize_out(cells.astype(float), axes)
        index = tuple(0 if axis in axes else state[axis] for axis in range(3))
        np.testing.assert_array_equal(found, expected[index])
