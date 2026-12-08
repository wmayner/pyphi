"""Forward repertoires and candidate purviews computed in closed form.

``forward_cause_repertoire`` is a product of one array per mechanism unit,
``unconstrained_forward_effect_repertoire`` sums the mechanism units out one
at a time, and ``potential_purviews`` enumerates the subsets of the system.
Each is compared here with the definition it replaces a slower evaluation of.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.utils import powerset


def random_substrate(seed, alphabets, density=1.0):
    """A substrate with strictly positive random conditional probabilities."""
    rng = np.random.default_rng(seed)
    n = len(alphabets)
    cm = (rng.random((n, n)) < density).astype(int)
    for i in range(n):
        cm[i, (i + 1) % n] = 1
    factors = []
    for i, k in enumerate(alphabets):
        shape = [alphabets[j] if cm[j, i] else 1 for j in range(n)] + [k]
        table = rng.uniform(0.05, 1.0, size=shape)
        table = table / table.sum(axis=-1, keepdims=True)
        factors.append(np.broadcast_to(table, (*alphabets, k)).copy())
    space = tuple(tuple(range(k)) for k in alphabets)
    return Substrate(marginals=factors, state_space=space, cm=cm)


def _systems():
    binary = random_substrate(11, (2, 2, 2, 2), 0.6)
    mixed = random_substrate(12, (2, 3, 3), 1.0)
    return {
        "basic": System(examples.basic_substrate(), (1, 0, 0)),
        "binary": System(binary, (0, 0, 0, 0)),
        "mixed": System(mixed, (0, 0, 0)),
        "with_background": System(binary, (0, 0, 0, 0), subset=(0, 1, 3)),
    }


@pytest.fixture(params=["basic", "binary", "mixed", "with_background"])
def system(request):
    with config.override(**presets.iit4_2023, progress_bars=False):
        yield _systems()[request.param]


def _pairs(system):
    units = system.node_indices
    return itertools.product(
        powerset(units, nonempty=True), powerset(units, nonempty=True)
    )


def test_forward_cause_repertoire_is_the_probability_of_each_purview_state(system):
    """Entry by entry it equals the forward cause probability of that state."""
    sizes = system.substrate.factored_tpm.alphabet_sizes
    for mechanism, purview in _pairs(system):
        repertoire = ra.forward_cause_repertoire(system, mechanism, purview).squeeze()
        for state in itertools.product(*(range(sizes[unit]) for unit in purview)):
            expected = ra.forward_cause_probability(system, mechanism, purview, state)
            assert abs(float(repertoire[state]) - float(expected)) <= 1e-15


def test_forward_cause_repertoire_at_one_state_fills_only_that_state(system):
    units = system.node_indices
    purview = units[:2]
    state = (0,) * len(purview)
    full = ra.forward_cause_repertoire(system, units, purview).squeeze()
    single = ra.forward_cause_repertoire(system, units, purview, state).squeeze()
    assert single[state] == full[state]
    assert np.isnan(single).sum() == single.size - 1


def test_unconstrained_forward_effect_repertoire_matches_the_average_over_states(system):
    """Summing the mechanism units out one at a time gives the average of the
    forward effect repertoire over the mechanism's states."""
    for mechanism, purview in _pairs(system):
        eliminated = ra.unconstrained_forward_effect_repertoire(
            system, mechanism, purview
        )
        averaged = ra._unconstrained_forward_effect_repertoire_by_states(
            system, mechanism, purview
        )
        assert eliminated.shape == averaged.shape
        assert np.max(np.abs(eliminated - averaged)) <= 1e-14


def test_forward_repertoires_refuse_an_array_too_large_to_build(monkeypatch):
    """The bound is on the size of the arrays built, not on the number of
    mechanism states, so a sparse substrate of any size stays in reach."""
    with config.override(**presets.iit4_2023, progress_bars=False):
        system = _systems()["binary"]
        units = system.node_indices
        monkeypatch.setattr(ra, "_MAX_FORWARD_ARRAY_ENTRIES", 2)
        with pytest.raises(ValueError, match="infeasible"):
            ra.forward_cause_repertoire(system, units, units)
        # Too large to eliminate, and too many states to average one by one.
        monkeypatch.setattr(ra, "_MAX_FORWARD_SWEEP_STATES", 2)
        with pytest.raises(ValueError, match="infeasible"):
            ra.unconstrained_forward_effect_repertoire(system, units, units)


def test_unconstrained_forward_effect_repertoire_reaches_seventeen_units():
    """A ring of 17 binary units has 2¹⁷ mechanism states, above the bound on
    averaging state by state, but each unit has two inputs."""
    n = 17
    rng = np.random.default_rng(17)
    factors, cm = [], np.zeros((n, n), dtype=int)
    for i in range(n):
        cm[i, i] = cm[(i - 1) % n, i] = 1
        shape = [2 if cm[j, i] else 1 for j in range(n)] + [2]
        table = rng.uniform(0.05, 1.0, size=shape)
        table = table / table.sum(axis=-1, keepdims=True)
        factors.append(table)
    substrate = Substrate(
        marginals=[np.broadcast_to(f, (*([2] * n), 2)) for f in factors],
        state_space=tuple((0, 1) for _ in range(n)),
        cm=cm,
    )
    with config.override(**presets.iit4_2023, progress_bars=False):
        system = System(substrate, (0,) * n)
        units = system.node_indices
        purview = (0, 1, 2)
        repertoire = ra.unconstrained_forward_effect_repertoire(system, units, purview)
        # Purview unit i depends on units i − 1 and i alone, so averaging over
        # the whole ring equals averaging over units 0, 1, 2 and 16.
        local = ra.unconstrained_forward_effect_repertoire(
            system, (0, 1, 2, 16), purview
        )
    assert np.max(np.abs(repertoire - local)) <= 1e-14
    assert abs(float(repertoire.sum()) - 1.0) <= 1e-12


def test_potential_purviews_are_the_connected_subsets_of_the_system(system):
    units = system.node_indices
    for direction in (Direction.CAUSE, Direction.EFFECT):
        for mechanism in powerset(units, nonempty=True):
            purviews = ra.potential_purviews(system, direction, mechanism)
            assert isinstance(purviews, tuple)
            assert list(purviews) == sorted(purviews, key=lambda p: (len(p), p))
            assert all(set(purview) <= set(units) for purview in purviews)
            reference = system.substrate.potential_purviews(direction, mechanism)
            assert set(purviews) == {tuple(p) for p in reference if set(p) <= set(units)}
            capped = ra.potential_purviews(system, direction, mechanism, max_order=1)
            assert capped == tuple(p for p in purviews if len(p) <= 1)
