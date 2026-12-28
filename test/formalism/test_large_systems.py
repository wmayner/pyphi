"""The specified states of systems with too many states to list.

They come from the probabilities of the single units instead of repertoires. In small
systems, both ways are possible and are compared here.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import pyphi
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import numerics
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _large_systems
from pyphi.formalism.iit4 import _tables
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.formalism.iit4 import system_intrinsic_specification
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models.partitions import DirectedSetPartition
from test.example_substrates import dense_substrate
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_grid
from test.example_substrates import noisy_copy_ring
from test.formalism.search_systems import settings

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT


@pytest.fixture
def without_repertoires(monkeypatch):
    """Treat small systems like those with many states."""
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)

    def forbidden(*args, **kwargs):
        pytest.fail("a repertoire of a large system was computed")

    monkeypatch.setattr(ra, "repertoire", forbidden)
    monkeypatch.setattr(ra, "forward_repertoire", forbidden)


def _specified(system, directions=(CAUSE, EFFECT)):
    """Return the specified states of a system that is treated as a large one."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
        found = _large_systems.specified_states(
            system,
            specification_measure=generalized_intrinsic_difference,
            directions=directions,
        )
    assert found is not None
    return found


def _from_repertoires(system):
    """Return the specified states of a system, compared one by one."""
    return system_intrinsic_specification(
        system, specification_measure=generalized_intrinsic_difference
    )


def _random_system(seed):
    """Return a system of three to five units with zero or small probabilities."""
    rng = np.random.default_rng(seed)
    n_units = int(rng.integers(3, 6))
    sizes = rng.choice([2, 2, 3], n_units).tolist()
    concentration = rng.choice([0.3, 0.8, 5.0])
    parents, factors = [], []
    for unit, size in enumerate(sizes):
        inputs = [u for u in range(n_units) if u != unit and rng.random() < 0.5]
        inputs = inputs or [(unit + 1) % n_units]
        shape = [sizes[u] for u in inputs]
        table = rng.dirichlet(np.full(size, concentration), size=shape)
        table[table < 0.03] = 0
        parents.append(inputs)
        factors.append(table / table.sum(axis=-1, keepdims=True))
    substrate = Substrate.from_factors(factors, parents)
    # A state that can follow some other one.
    before = tuple(int(rng.integers(size)) for size in sizes)
    state = tuple(
        int(rng.choice(size, p=factors[u][tuple(before[p] for p in parents[u])]))
        for u, size in enumerate(sizes)
    )
    subset = tuple(range(n_units - 1)) if n_units > 3 and rng.random() < 0.5 else None
    return System(substrate, state, subset=subset)


# ---- compared with repertoires ----


def test_the_states_are_those_from_repertoires():
    n_certain = n_tied = 0
    for seed in range(80):
        with config.override(**settings("iit4_2026", True)):
            system = _random_system(seed)
            found, certain = _specified(system)
            expected = _from_repertoires(system)
        ties = False
        for direction in (CAUSE, EFFECT):
            one, other = found[direction], expected[direction]
            value = pytest.approx(other.intrinsic_specification, rel=1e-12, abs=1e-15)
            assert one.intrinsic_specification == value
            position = one.state
            for name in ("repertoire", "unconstrained_repertoire"):
                probability = getattr(other, name).squeeze()[position]
                assert getattr(one, name).item() == pytest.approx(probability, rel=1e-12)
            # Each value is known, so the state has the greatest one.
            tied = [tie.state for tie in other.ties]
            assert one.state in tied
            ties |= len(tied) > 1
            second = one.runner_up_intrinsic_specification
            if second is not None and len(tied) == 1:
                runner_up = other.runner_up_intrinsic_specification
                assert second == pytest.approx(runner_up, rel=1e-12, abs=1e-15)
            if one.runner_up_state is not None:
                assert one.runner_up_state == other.runner_up_state
        # All states with a positive value were evaluated.
        assert certain != ties
        n_certain, n_tied = n_certain + certain, n_tied + ties
        if certain:
            assert all(len(found[direction].ties) == 1 for direction in (CAUSE, EFFECT))
    assert min(n_certain, n_tied) > 5


def test_the_probability_of_a_state_is_that_from_the_repertoire(monkeypatch):
    for seed in range(20):
        with config.override(**settings("iit4_2026", True)):
            system = _random_system(seed)
            for direction in (CAUSE, EFFECT):
                units = system.unit_indices
                expected = system.repertoire(direction, units, units).squeeze()
                monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
                for state in np.ndindex(expected.shape):
                    found = _large_systems.selectivity(system, direction, state)
                    assert found == pytest.approx(expected[state], rel=1e-12, abs=1e-300)


@pytest.mark.parametrize(
    "background", ["CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"]
)
@pytest.mark.parametrize("subset", [(0, 1, 2, 3), (0, 2, 4)])
@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_the_analysis_is_the_same(background, subset, preset, monkeypatch):
    substrate, state = examples.iit4_2023_fig7_substrate(), (0,) * 5
    options = settings(preset, True, background_conditioning=background)
    with config.override(**options):
        expected = System(substrate, state, subset=subset).sia()
        monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
        found = System(substrate, state, subset=subset).sia()
    assert expected.specified_state_certified is None
    assert found.specified_state_certified is True
    assert found.partition == expected.partition
    for direction in (CAUSE, EFFECT):
        assert (
            found.system_state[direction].state == expected.system_state[direction].state
        )
        assert found.intrinsic_differentiation[direction] == pytest.approx(
            expected.intrinsic_differentiation[direction], rel=1e-12
        )
    for name in ("phi", "normalized_phi", "partition_margin", "intrinsic_information"):
        assert getattr(found, name) == pytest.approx(getattr(expected, name), rel=1e-11)


def test_other_measures_and_the_general_search_use_repertoires(monkeypatch):
    system = examples.iit4_2023_fig1a_system()
    options = {"directions": (CAUSE, EFFECT)}
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
    gid = generalized_intrinsic_difference
    find = _large_systems.specified_states
    assert find(system, specification_measure=gid, **options) is not None
    other = resolve_mechanism_measure("ID")
    assert find(system, specification_measure=other, **options) is None
    with _tables.disabled():
        assert find(system, specification_measure=gid, **options) is None
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 8)
    assert find(system, specification_measure=gid, **options) is None


# ---- states that tie, or can't be told apart ----


@pytest.mark.parametrize(("steps", "certain"), [(2, False), (3, True)])
def test_effect_states_that_nearly_tie(steps, certain):
    """States 1 and 0 are equal at the precision, and so are 2 and 1 after two steps.

    The first unit has four possible next states. Three have the same probability, and
    their values increase slightly from state 0 to 2.
    """
    n_units, p, step = 3, 5 / 16, 2.0**-20
    a = 3 / 16
    other = [a, a - step, a - steps * step, 1 - 3 * a + (steps + 1) * step]
    factors = [
        np.array([[p, p, p, 1 - 3 * p], other]),
        np.eye(2)[[0, 1, 1, 1]],
        np.eye(2),
    ]
    parents = [((unit - 1) % n_units,) for unit in range(n_units)]
    substrate = Substrate.from_factors(factors, parents)
    with config.override(**settings("iit4_2026", True, precision=6)):
        states, found = _specified(System(substrate, (0,) * n_units), (EFFECT,))
    effect = states.effect
    values = [p * (n_units + math.log2(2 * p / (p + x))) for x in other[:3]]
    assert numerics.eq(values[0], values[1], precision=6)
    assert numerics.eq(values[1], values[2], precision=6) is not certain
    assert effect.state == (2, 0, 0)
    assert effect.intrinsic_specification == pytest.approx(values[2], rel=1e-13)
    assert found is certain
    if certain:
        assert effect.runner_up_state == (1, 0, 0)
        margin = pytest.approx(values[2] - values[1], abs=1e-13)
        assert effect.state_margin == margin
    else:
        assert effect.runner_up_state is None
        assert effect.state_margin is None


@pytest.mark.usefixtures("without_repertoires")
def test_a_noisy_system_has_too_many_states_to_evaluate():
    """No state is much more probable than the others, so the best isn't certain."""
    with config.override(**settings("iit4_2026", True)):
        system = System(majority_ring_substrate(8, beta=0.02), (1,) * 8)
        found, certain = _specified(system)
    assert not certain
    assert found.effect.state == (1,) * 8
    assert not found.effect.ties
    assert found.effect.state_margin is None


@pytest.mark.parametrize("first", [0, 7, 33])
def test_every_unit_of_an_uncertain_effect_state_is_changed(first):
    """The state in which all units are ON isn't among the most probable ones.

    Each unit of this ring copies the one before it. Seven are ON with probability 0.45
    after this, and the others are nearly always ON. The ring is numbered from different
    units.
    """
    n_units = 40
    p_on = [(0.01, 0.45)] * 7 + [(0.97, 0.99)] * 33
    p_on = np.array(p_on[first:] + p_on[:first])
    substrate = Substrate.from_factors(
        np.stack([1 - p_on, p_on], axis=-1),
        [((unit - 1) % n_units,) for unit in range(n_units)],
    )
    system = System(substrate, (1,) * n_units)
    states, certain = _specified(system, (EFFECT,))
    assert not certain
    assert states.effect.state == (1,) * n_units
    bits = 7 * math.log2(0.45 / 0.23) + 33 * math.log2(0.99 / 0.98)
    assert states.effect.intrinsic_specification == pytest.approx(
        0.45**7 * 0.99**33 * bits, rel=1e-12
    )


def test_uncertain_states_are_accepted_only_by_the_faster_search(monkeypatch):
    substrate, state = majority_ring_substrate(8, beta=0.02), (1,) * 8
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
    with config.override(**settings("iit4_2026", True)):
        # As long as the states can be compared one by one, both searches do that.
        exact = System(substrate, state).sia()
        assert exact.specified_state_certified is None
        with config.override(mip_search="UPPER_BOUND"):
            assert System(substrate, state).sia().specified_state_certified is None

        monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", 1)
        with pytest.raises(ValueError, match="states specified by these 8 units"):
            System(substrate, state).sia()
        with config.override(mip_search="UPPER_BOUND"):
            found = System(substrate, state).sia()
    assert found.specified_state_certified is False
    assert "neither the specified state nor the partition is certain" in str(found)
    assert found.phi == pytest.approx(exact.phi, rel=1e-9)


def test_an_analysis_with_many_tied_states_says_that_they_cant_be_compared(monkeypatch):
    """The choice between two tied states needs their structures."""
    with config.override(**settings("iit4_2026", True)):
        system = System(examples.xor_substrate(), (0, 0, 0))
        states = system.sia().system_state
        assert len(states.cause.ties) == 2
        monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
        monkeypatch.setattr(ra, "MAX_FORWARD_ARRAY_ENTRIES", 1)
        with pytest.raises(ValueError, match="tied specified states"):
            system.sia(system_state=states)


# ---- very small probabilities ----


@pytest.mark.parametrize("delta", [0.0, 2.0**-45, 2.0**-39, -(2.0**-39)])
def test_causes_with_likelihoods_that_are_far_apart(delta):
    """Two previous states have the likelihoods 2**-739 and (1 + delta) * 2**-739.

    The first three units depend on the same unit x. An AND and copies fix the state of
    all other inputs.
    """
    n_units = 25
    fixed = np.zeros((2, 2, 2))
    fixed[1, 1, 1] = 1.0
    on = [
        np.array([2.0**-23, 1.0]),
        np.array([2.0**-716, 1.0]),
        np.array([1.0, (1 + delta) * 2.0**-739]),
        fixed,
    ]
    factors = [np.stack([1 - p, p], axis=-1) for p in on]
    factors += [np.eye(2)] * (n_units - 4)
    parents = [(0,)] * 3 + [(1, 2, 3)] + [(unit,) for unit in range(4, n_units)]
    substrate = Substrate.from_factors(factors, parents)
    state = (1,) * n_units
    with config.override(**settings("iit4_2026", True)):
        system = System(substrate, state)
        states, certain = _specified(system, (CAUSE,))
        cause = states.cause
        probability = max(1.0, 1 + delta) / (2 + delta)
        assert cause.intrinsic_specification == pytest.approx(
            probability * (n_units + math.log2(probability)), rel=1e-15
        )
        found = _large_systems.selectivity(system, CAUSE, state)
        assert found == pytest.approx((1 + delta) / (2 + delta), rel=1e-15)
        # At this precision, the smaller difference is a tie.
        assert certain == (abs(delta) > 2.0**-45)
        if certain:
            assert cause.state == (int(delta > 0), *state[1:])
        else:
            assert cause.runner_up_intrinsic_specification == pytest.approx(
                cause.intrinsic_specification, rel=1e-13
            )
            # With this many states, the ones that tie can't be listed.
            with pytest.raises(ValueError, match="states specified by these 25 units"):
                _from_repertoires(system)


def _rare_cycle(on_after_off, on_after_on, exponent):
    """Return a cycle in which each unit is ON with a tiny probability."""
    p = np.array([on_after_off, on_after_on]) * 2.0**-exponent
    table = np.stack([1 - p, p], axis=1)
    substrate = Substrate.from_factors([table] * 3, parents=[(2,), (0,), (1,)])
    return System(substrate, (1, 1, 1))


@pytest.mark.usefixtures("without_repertoires")
@pytest.mark.parametrize("weight", [0, 2])
def test_the_posterior_of_a_very_improbable_state(weight):
    """The likelihood of three units that are ON is about 2**-1200."""
    with config.override(**settings("iit4_2026", True)):
        system = _rare_cycle(1, weight, 400)
        expected = (weight / (1 + weight)) ** 3
        found = _large_systems.selectivity(system, CAUSE, (1, 1, 1))
        assert found == pytest.approx(expected, rel=1e-13)
        states, certain = _specified(system, (CAUSE,))
    assert certain
    assert states.cause.state == ((1, 1, 1) if weight else (0, 0, 0))


@pytest.mark.parametrize("p", [1.0, math.nextafter(1.0, 0.0)])
def test_the_likelihood_of_the_cause_is_a_product(p):
    """It isn't computed as the posterior times its normalizer, which could exceed 1."""
    n_units = 25
    on = np.array([19 / 256, 1.0])
    table = np.stack([1 - on, on], axis=-1)
    first = table.copy()
    first[1] = [1 - p, p]
    substrate = Substrate.from_factors(
        [first] + [table] * (n_units - 1),
        parents=[((unit - 1) % n_units,) for unit in range(n_units)],
    )
    state = (1,) * n_units
    with config.override(**settings("iit4_2026", True, mip_search="UPPER_BOUND")):
        system = System(substrate, state)
        found = system.sia(directions=(CAUSE,))
        again = system.sia(system_state=found.system_state, directions=(CAUSE,))
    assert found.system_state.cause.state == state
    assert found.system_state.cause.repertoire.item() == p
    assert found.cause.repertoire == again.cause.repertoire == p


def test_a_state_that_nothing_leads_to_has_no_cause():
    # Only this treatment of the background accepts such a state.
    with config.override(
        **settings(
            "iit4_2026",
            True,
            validate_system_states=False,
            background_conditioning="CONDITION_CURRENT_STATE",
        )
    ):
        states, certain = _specified(_rare_cycle(0, 0, 1), (CAUSE,))
    cause = states.cause
    assert not certain
    assert not cause.ties
    assert cause.intrinsic_specification == 0
    assert cause.repertoire.item() == 0


# ---- systems that need it ----


def test_a_ring_of_70_units(tmp_path):
    """NumPy's arrays have at most 64 axes."""
    substrate, state = noisy_copy_ring(70)
    with config.override(**settings("iit4_2026", True, mip_search="UPPER_BOUND")):
        found = pyphi.analyze(substrate, state, compute="sia")
    assert isinstance(found.partition, DirectedSetPartition)
    assert found.specified_state_certified is True
    assert "the specified state is certain, the partition isn't" in str(found)
    assert found.partition_margin is None
    assert found.phi > 0
    for spec in (found.system_state.cause, found.system_state.effect):
        assert spec.state == state
        assert len(spec.ties) == 1
        assert spec.ties[0] is spec
        spec.to_pandas()
    path = tmp_path / "sia.msgpack"
    pyphi.save(found, path)
    loaded = pyphi.load(path)
    assert loaded == found
    assert loaded.specified_state_certified is True
    assert str(loaded.explain()) == str(found.explain())


@pytest.mark.parametrize("n_units", [25, 66])
def test_given_states_are_not_searched(n_units, monkeypatch):
    substrate, state = noisy_copy_ring(n_units)
    with config.override(**settings("iit4_2026", True, mip_search="UPPER_BOUND")):
        found = System(substrate, state).sia()

        def forbidden(*args, **kwargs):
            pytest.fail("the specified states were searched")

        monkeypatch.setattr(_large_systems, "specified_states", forbidden)
        again = System(substrate, state).sia(system_state=found.system_state)
        other = replace(found.system_state.cause, state=(0, *state[1:]), _ties=())
        changed = replace(found.system_state, cause=other)
        less_probable = System(substrate, state).sia(system_state=changed)
    assert found.specified_state_certified is True
    assert again.specified_state_certified is None
    assert again.system_state is found.system_state
    assert again.partition == found.partition
    assert again.phi == pytest.approx(found.phi, rel=1e-13)
    assert less_probable.system_state.cause is other
    assert less_probable.cause.selectivity < found.cause.selectivity
    assert less_probable.intrinsic_differentiation[CAUSE] == pytest.approx(
        -math.log2(less_probable.cause.selectivity), rel=1e-12
    )


def test_the_exact_search_with_many_states():
    """Nine units with eight states each have 134 million states together."""
    n_units, noise = 9, 0.001
    table = np.full((8, 8), noise) + (1 - 8 * noise) * np.eye(8)
    substrate = Substrate.from_factors(
        [table] * n_units, [((unit - 1) % n_units,) for unit in range(n_units)]
    )
    with config.override(**settings("iit4_2023", True)):
        found = System(substrate, (1,) * n_units).sia()
    assert found.mip_search == "EXACT"
    assert found.specified_state_certified is True
    # The minimum partition cuts two of the nine connections.
    kept = 1 - 7 * noise
    probability = kept**n_units
    assert found.cause.selectivity == pytest.approx(probability, rel=1e-12)
    assert found.phi == pytest.approx(probability * 2 * math.log2(8 * kept), rel=1e-12)


def test_a_large_noisy_system_with_a_very_small_phi():
    """Intrinsic information of 2e-15 is a cause and an effect, and φₛ is positive."""
    n_units, p = 60, 0.55
    copy = np.array([[p, 1 - p], [1 - p, p]])
    ring = Substrate.from_factors(
        [copy] * n_units, parents=[((unit - 1) % n_units,) for unit in range(n_units)]
    )
    with config.override(**settings("iit4_2023", True, mip_search="UPPER_BOUND")):
        found = System(ring, (0,) * n_units).sia()
    assert not found.reasons
    of_one_connection = p**n_units * math.log2(p / 0.5)
    assert found.phi == pytest.approx(2 * of_one_connection, rel=1e-9)


@pytest.mark.parametrize("search", ["EXACT", "UPPER_BOUND"])
def test_a_grid_that_is_too_densely_connected(search):
    """The error says what can't be computed."""
    grid, state = noisy_copy_grid(12)
    with (
        config.override(**settings("iit4_2026", True, mip_search=search)),
        pytest.raises(ValueError, match="states specified by these 144 units"),
    ):
        System(grid, state).sia()


def test_a_large_system_cant_be_searched_exactly():
    """There would be too many partitions to compare."""
    ring, state = noisy_copy_ring(64)
    with (
        config.override(**settings("iit4_2026", True)),
        pytest.raises(ValueError, match="partitions of these 64 units is infeasible"),
    ):
        System(ring, state).sia()


def test_estimated_entries(monkeypatch):
    """An estimate says if the specified states are found in this way."""
    ring = majority_ring_substrate(25)
    entries = _large_systems.elimination_entries(ring, tuple(range(25)))
    assert entries is not None
    # A unit is eliminated together with at most four others.
    assert entries <= 25 * 2**5
    assert _large_systems.elimination_entries(ring, tuple(range(20))) is None
    assert _large_systems.elimination_entries(noisy_copy_grid(12)[0], range(144)) is None
    monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
    dense = dense_substrate(6)
    assert _large_systems.elimination_entries(dense, tuple(range(6))) == 2**6 + 2**5 + (
        2**4 + 2**3 + 2**2 + 2
    )
