"""Forward repertoires and candidate purviews computed in closed form.

``forward_cause_repertoire`` is a product of one array per mechanism unit,
``unconstrained_forward_effect_repertoire`` averages over one mechanism unit at a time,
and ``potential_purviews`` enumerates the subsets of the system. Each is compared here
with its definition.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _cause_purviews
from pyphi.formalism.iit4 import _effect_purviews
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
    units = system.unit_indices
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
    units = system.unit_indices
    purview = units[:2]
    state = (0,) * len(purview)
    full = ra.forward_cause_repertoire(system, units, purview).squeeze()
    single = ra.forward_cause_repertoire(system, units, purview, state).squeeze()
    assert single[state] == full[state]
    assert np.isnan(single).sum() == single.size - 1


@pytest.mark.parametrize("letter", [int, bool, np.bool_])
def test_forward_arrays_respect_state_overrides_and_unit_order(letter):
    """Each entry is a product of two independent transition probabilities."""
    a = np.array([[0.75, 0.25], [0.125, 0.875]])
    c = np.array([[0.5, 0.5], [0.625, 0.375]])
    substrate = Substrate.from_factors([a, a, c], parents=[(0,), (1,), (2,)])
    with config.override(**presets.iit4_2026, cache_repertoires=True):
        system = System(substrate, (0, 0, 0))
        units = (2, 0)
        state = (letter(0), letter(1))
        past = (letter(1), letter(0))
        cause = (a[:, 1, None] * c[:, 0])[:, None, :]
        effect = (a[1, :, None] * c[0, :])[:, None, :]
        selected = np.full_like(cause, np.nan)
        selected[0, 0, 1] = cause[0, 0, 1]

        ra.clear_caches(system)
        full = system.forward_repertoire(
            Direction.CAUSE, units, units, mechanism_state=state
        )
        np.testing.assert_array_equal(full, cause)
        single = system.forward_repertoire(
            Direction.CAUSE, units, units, past, mechanism_state=state
        )
        np.testing.assert_array_equal(single, selected)
        # The same states in canonical order must also work on a warm cache.
        canonical = (0, 2)
        again = system.forward_repertoire(
            Direction.CAUSE, canonical, canonical, (0, 1), mechanism_state=(1, 0)
        )
        np.testing.assert_array_equal(again, selected)
        np.testing.assert_array_equal(
            system.forward_repertoire(
                Direction.EFFECT, units, units, mechanism_state=state
            ),
            effect,
        )

        ra.clear_caches(system)
        core = ra.forward_repertoire(
            system,
            Direction.CAUSE,
            canonical,
            canonical,
            np.array(past[::-1]),
            mechanism_state=list(state[::-1]),
        )
        np.testing.assert_array_equal(core, selected)


def test_forward_cause_dispatch_rejects_unknown_keywords(system):
    with pytest.raises(TypeError, match="unexpected keyword"):
        system.forward_repertoire(Direction.CAUSE, (0,), (0,), state=(1,))


def test_selected_forward_cause_repertoire_obeys_array_limit(system, monkeypatch):
    # A selected entry still needs a full array for the NaNs elsewhere.
    units = system.unit_indices
    monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", 1)
    with pytest.raises(ValueError, match="forward cause repertoire"):
        ra.forward_cause_repertoire(system, units, units, (0,) * len(units))


@pytest.mark.parametrize("direction", Direction.both())
def test_dense_repertoire_limit_counts_output_entries(system, direction, monkeypatch):
    units = system.unit_indices
    sizes = system.substrate.factored_tpm.alphabet_sizes
    entries = math.prod(sizes[u] for u in units)
    state = (0,) * len(units)
    ra.clear_caches(system)
    monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", entries - 1)
    with pytest.raises(ValueError, match="infeasible"):
        system.repertoire(direction, units, units)
    with pytest.raises(ValueError, match="infeasible"):
        system.unconstrained_repertoire(direction, units)
    with pytest.raises(ValueError, match="infeasible"):
        system.forward_repertoire(direction, units, units, purview_state=state)
    # Scalar queries need no joint array. An array at the limit is allowed.
    probability = system.forward_probability(
        direction, units, units, purview_state=state
    )
    monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", entries)
    assert system.repertoire(direction, units, units).size == entries
    assert system.unconstrained_repertoire(direction, units).size == entries
    full = system.forward_repertoire(direction, units, units)
    assert full.size == entries
    assert full.flat[0] == pytest.approx(probability)


@pytest.mark.parametrize("direction", Direction.both())
def test_dense_repertoire_limit_covers_broadcast_products(
    system, direction, monkeypatch
):
    from pyphi.models.partitions import JointPartition
    from pyphi.models.partitions import Part

    units = system.unit_indices
    left, right = units[:1], units[1:]
    cut = JointPartition(Part(left, left), Part(right, right))
    sizes = system.substrate.factored_tpm.alphabet_sizes
    entries = math.prod(sizes[u] for u in units)
    monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", entries - 1)
    # Both factors fit on their own.
    small = system.repertoire(direction, left, left)
    system.repertoire(direction, right, right)
    with pytest.raises(ValueError, match="infeasible"):
        system.expand_repertoire(direction, small)
    with pytest.raises(ValueError, match="infeasible"):
        system.partitioned_repertoire(direction, cut, mechanism_measure="L1")
    probability = system.partitioned_repertoire(
        direction,
        cut,
        mechanism_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
        state=(0,) * len(units),
    )
    assert 0 <= probability <= 1
    monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", entries)
    assert system.expand_repertoire(direction, small).size == entries
    result = system.partitioned_repertoire(direction, cut, mechanism_measure="L1")
    assert result.size == entries


def test_unconstrained_forward_effect_repertoire_matches_the_average_over_states(system):
    """It averages the forward effect repertoire over the mechanism's states."""
    sizes = system.substrate.factored_tpm.alphabet_sizes
    for mechanism, purview in _pairs(system):
        average = np.mean(
            [
                ra.forward_effect_repertoire(
                    system, mechanism, purview, mechanism_state=state
                )
                for state in itertools.product(*(range(sizes[u]) for u in mechanism))
            ],
            axis=0,
        )
        for order in (purview, purview[::-1]):
            result = ra.unconstrained_forward_effect_repertoire(system, mechanism, order)
            assert result.shape == average.shape
            np.testing.assert_allclose(result, average, rtol=1e-14)


def test_forward_repertoires_refuse_an_array_too_large_to_build(monkeypatch):
    """The bound is on the size of the arrays built, not on the number of
    mechanism states, so a sparse substrate of any size stays in reach."""
    with config.override(**presets.iit4_2023, progress_bars=False):
        system = _systems()["binary"]
        units = system.unit_indices
        monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", 2)
        with pytest.raises(ValueError, match="infeasible"):
            ra.forward_cause_repertoire(system, units, units)
        with pytest.raises(ValueError, match="infeasible"):
            ra.unconstrained_forward_effect_repertoire(system, units, units)


def test_unconstrained_forward_effect_repertoire_reaches_seventeen_units():
    """A ring of 17 binary units has 2¹⁷ mechanism states, but each unit has two inputs."""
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
        units = system.unit_indices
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
    units = system.unit_indices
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


def test_potential_purviews_bitmask_prefilter_matches_bruteforce():
    """The candidates are the sets of connected units that pass the irreducibility
    test, in sparse, disconnected and subset systems."""
    from pyphi.connectivity import irreducibility_test

    rng = np.random.default_rng(2026)
    for trial in range(20):
        n = 4 if trial < 10 else 5
        p_edge = 0.25 if trial % 2 == 0 else 0.55
        cm = (rng.random((n, n)) < p_edge).astype(int)
        # Build a TPM whose effective connectivity equals ``cm``: each unit's
        # probability shifts slightly with every declared parent.
        bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
        weights = np.array([1.0 / (4 << k) for k in range(n)])
        tpm = 0.25 + (bits @ (cm * weights[:, None]))
        sub = Substrate(tpm, cm=cm)
        assert np.array_equal(sub.factored_tpm.infer_cm(), cm)
        subset = tuple(range(n)) if trial % 3 else (0, 2, n - 1)
        sys = System(sub, (0,) * n, subset=subset)
        dense_sys = System(Substrate(tpm, cm=None), (0,) * n, subset=subset)
        units = tuple(sorted(sys.unit_indices))
        all_subsets = list(powerset(units, nonempty=True))
        for direction in (Direction.CAUSE, Direction.EFFECT):
            assert ra.potential_purviews(sys, direction, ()) == ()
            for mechanism in powerset(units, nonempty=True):
                irreducible = irreducibility_test(sys.cm, direction, mechanism)
                links = sys.cm if direction == Direction.EFFECT else sys.cm.T
                connected = links[list(mechanism)].any(axis=0)
                expected = tuple(
                    purview
                    for purview in all_subsets
                    if irreducible(purview) and connected[list(purview)].all()
                )
                got = ra.potential_purviews(sys, direction, mechanism)
                assert got == expected
                # Unused connections in cm=None do not add spurious purviews.
                assert ra.potential_purviews(dense_sys, direction, mechanism) == got
                capped = ra.potential_purviews(sys, direction, mechanism, max_order=2)
                assert capped == tuple(p for p in expected if len(p) <= 2)


@pytest.mark.parametrize("n", [25, 66])
def test_scalar_probabilities_do_not_build_joint_repertoires(monkeypatch, n):
    """A single likelihood only needs one entry per target, in either direction."""
    units = tuple(range(n))
    order = units[::-1]
    before = tuple(int(i % 3 == 0) for i in units)
    after = tuple(int(i % 5 == 1) for i in units)
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    parents = [((i - 1) % n,) for i in units]
    sub = Substrate.from_factors([table] * n, parents=parents)
    expected = math.prod(float(table[before[i - 1], after[i]]) for i in units)

    def reject(*args, **kwargs):
        pytest.fail("A scalar probability requested a joint repertoire.")

    with config.override(**presets.iit4_2026, progress_bars=False):
        current = (0,) * n
        pyphi.estimate_analysis(sub, current, compute="sia")
        system = System(sub, current)
        for name in ("_effect_repertoire", "_forward_cause_repertoire", "_likelihood"):
            monkeypatch.setattr(ra, name, reject)
        cause = system.forward_probability(
            Direction.CAUSE, order, units, before, mechanism_state=after[::-1]
        )
        effect = system.forward_probability(
            Direction.EFFECT, order, units, after, mechanism_state=before[::-1]
        )
        generic = system.forward_probability(
            Direction.EFFECT, units, order, after[::-1], mechanism_state=before
        )
        assert cause == effect == generic == expected


def test_effect_probability_respects_the_given_mechanism_state(system):
    mechanism = system.unit_indices[::-1]
    purview = system.unit_indices
    sizes = system.substrate.factored_tpm.alphabet_sizes
    state = tuple(sizes[i] - 1 - system.state[i] for i in mechanism)
    expected = system.effect_repertoire(
        mechanism, purview, mechanism_state=state
    ).squeeze()
    for outcome in itertools.product(*(range(sizes[u]) for u in purview)):
        actual = system.forward_probability(
            Direction.EFFECT, mechanism, purview, outcome, mechanism_state=state
        )
        assert actual == expected[outcome]


def _parity_case(state):
    """Nine units that read the parity of all nine, and all of their purviews.

    Unit i is on with probability (2i + 1)/32 after an even number of active units, and
    with 1 minus that after an odd number.
    """
    even_on = np.arange(1, 18, 2) / 32
    odd = np.array([i.bit_count() % 2 for i in range(1 << 9)])[:, None]
    substrate = Substrate(np.where(odd, 1 - even_on, even_on))
    units = tuple(range(9))
    system = System(substrate, (state,) * 9)
    return even_on, system, units, tuple(powerset(units, nonempty=True))


def test_effect_repertoires_of_parity_units():
    """With all units off, the parity is even. On average, half of the states are odd."""
    with config.override(**presets.iit4_2026):
        even_on, system, units, purviews = _parity_case(state=0)
        repertoires = _effect_purviews.by_purview(system, units, purviews)
        for purview in purviews:
            constrained, unconstrained = repertoires(purview)
            on = even_on[list(purview)]
            states = np.indices((2,) * len(purview)).reshape(len(purview), -1).T
            # These products have few digits, so they are exact.
            expected = np.where(states, on, 1 - on).prod(axis=1)
            np.testing.assert_array_equal(constrained.ravel(), expected)
            np.testing.assert_array_equal(
                unconstrained.ravel(), (expected + expected[::-1]) / 2
            )


def test_cause_repertoires_of_parity_units():
    """If one input is unknown, every unit is on with probability 1/2."""
    with config.override(**presets.iit4_2026):
        even_on, system, units, purviews = _parity_case(state=1)
        forward = _cause_purviews.by_purview(system, units, purviews)
        assert forward is not None
        parity = np.indices((2,) * len(units)).sum(axis=0) % 2
        whole = np.where(parity, (1 - even_on).prod(), even_on.prod()).ravel()
        for purview in purviews:
            expected = whole if purview == units else np.full(1 << len(purview), 0.5**9)
            np.testing.assert_array_equal(forward(purview).ravel(), expected)


@pytest.mark.parametrize("n", [2, 64])
def test_scalar_boolean_letters_are_indices(n):
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    sub = Substrate.from_factors([table] * n, parents=[(i,) for i in range(n)])
    state = (0,) * n
    unit = (0,)
    with config.override(**presets.iit4_2026, progress_bars=False):
        if n > 4:
            pyphi.estimate_analysis(sub, state, compute="sia")
        system = System(sub, state)
        for letter in (bool, np.bool_):
            off, on = (letter(0),), (letter(1),)
            for direction, current, given in (
                (Direction.CAUSE, 0.125, 0.25),
                (Direction.EFFECT, 0.25, 0.125),
            ):
                args = (direction, unit, unit)
                assert system.forward_probability(*args, on) == current
                assert (
                    system.forward_probability(*args, off, mechanism_state=on) == given
                )
