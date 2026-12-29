"""Symmetries of a system, and analyses that compute only one thing of each kind.

The symmetries are compared with a list of all orders of the units, and the analyses
with ones that compute everything.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import assume
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import AxisScope
from pyphi import CESScope
from pyphi import Substrate
from pyphi import System
from pyphi import _symmetry
from pyphi import config
from pyphi import estimate_analysis
from pyphi import resolve_ties
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.direction import Direction
from pyphi.exceptions import StateUnreachableError
from pyphi.formalism import _distinctions
from pyphi.formalism import iit4
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import blackbox
from pyphi.macro import coarse_grain
from pyphi.models.partitions import DirectedBipartition
from pyphi.partition import partition_types
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.relabel import relabel_ria
from pyphi.scope import enumerate_scoped_mechanisms
from pyphi.utils import all_states
from test.conftest import skip_if_no_emd_backend
from test.example_substrates import dense_substrate
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_grid
from test.formalism.search_results import assert_same_margin
from test.formalism.search_results import assert_same_mice
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import random_substrate

QUIET = {"parallel": False, "progress_bars": False}
IIT4 = ("iit4_2026", "iit4_2023")
RULES = resolve_ties.phi_object_tie_resolution_strategies


# ---- networks ----


def follow(rule, n, n_states=2):
    """Return ``n`` units, each of which has its next state from ``rule``.

    ``rule`` takes the current states of all units, beginning with that of the unit
    itself, and returns the probability of each of its next states.
    """
    factors = [np.empty((n_states,) * n + (n_states,)) for _ in range(n)]
    for state in itertools.product(range(n_states), repeat=n):
        for unit, factor in enumerate(factors):
            factor[state] = rule(state[unit:] + state[:unit])
    return Substrate(marginals=factors)


def one_way_ring(n):
    """Each unit usually copies the one before it."""
    return follow(lambda states: (0.9, 0.1) if states[-1] == 0 else (0.2, 0.8), n)


def ternary_ring(n):
    """Each unit usually takes the next of its three states if its two neighbors agree."""

    def rule(states):
        weights = [1, 1, 1]
        weights[(states[0] + (states[1] == states[-1])) % 3] = 4
        return np.array(weights) / 6

    return follow(rule, n, 3)


def counting(n, table):
    """Each unit is ON with a probability that depends on how many others are ON.

    ``table`` has a row for each current state of the unit itself.
    """

    def rule(states):
        on = table[states[0]][sum(states[1:])]
        return 1 - on, on

    return follow(rule, n)


def two_pairs():
    """Each unit copies its partner, unless both units of the other pair are ON."""
    return follow(
        lambda states: (0.1, 0.9)
        if states[2] and not states[1] & states[3]
        else (0.7, 0.3),
        4,
    )


def parity_or_next(states):
    """An OFF unit takes the parity of its neighbors, and an ON unit does the opposite of
    the next one."""
    on = states[1] != states[-1] if states[0] == 0 else states[1] == 0
    return (0.1, 0.9) if on else (0.9, 0.1)


def mostly_off(states):
    """At most one unit ON turns a unit ON. Otherwise it depends on which one is OFF."""
    on = 0.8 if sum(states) < 2 else 0.25 if states[-1] else 0.1
    return 1 - on, on


def hub(n):
    """The first unit takes the majority of the others, which copy it."""
    tpm = [
        [np.mean(state[1:]) * 0.8 + 0.1, *([0.9 if state[0] else 0.2] * (n - 1))]
        for state in all_states((2,) * n)
    ]
    return Substrate(tpm)


NETWORKS = {
    "ring": (majority_ring_substrate(4, beta=0.7), (1, 1, 1, 1)),
    "ring with one unit ON": (majority_ring_substrate(4, beta=0.7), (1, 0, 0, 0)),
    "one-way ring": (one_way_ring(4), (0, 0, 0, 0)),
    "ring of three states": (ternary_ring(3), (0, 0, 0)),
    "equal units": (dense_substrate(4), (1, 1, 1, 1)),
    "equal units in two states": (dense_substrate(4), (1, 0, 1, 0)),
    "tied purviews": (counting(4, [[0, 1, 0, 1]] * 2), (0, 0, 0, 0)),
    "tied states": (counting(3, [[0, 0, 0.1], [0.1, 0.9, 0.1]]), (1, 1, 1)),
    "tied states of two kinds": (
        counting(3, [[0, 0.5, 0], [0.5, 0.1, 0.5]]),
        (1, 1, 1),
    ),
    "tied states that rotations exchange": (follow(parity_or_next, 3), (1, 1, 1)),
    "tied causes": (follow(mostly_off, 3), (1, 1, 1)),
    "two pairs": (two_pairs(), (0, 0, 0, 0)),
    "two units that turn each other OFF": (
        counting(2, [[0.5, 0], [0, 0]]),
        (0, 0),
    ),
    "hub": (hub(4), (1, 1, 1, 1)),
    "no symmetry": (random_substrate(12, 3), (1, 1, 1)),
}
COUNTS = dict(
    zip(NETWORKS, (8, 2, 4, 6, 24, 4, 24, 6, 6, 3, 3, 8, 2, 6, 1), strict=True)
)  # of symmetries, with the identity


# ---- finding the symmetries ----


def all_symmetries(system):
    """Return every order of the units that leaves a system unchanged."""
    n = len(system)
    tpms = [system.proper_effect_marginal, system.proper_cause_marginal]
    state, cm = system.proper_state, system.proper_cm

    def is_symmetry(order):
        return (
            all(state[i] == state[order[i]] for i in range(n))
            and (cm[np.ix_(order, order)] == cm).all()
            and all(
                np.allclose(moved.factor(i), tpm.factor(i), rtol=1e-13)
                for tpm in tpms
                for moved in [tpm.permute_units(order)]
                for i in range(n)
            )
        )

    return {
        tuple(system.unit_indices[i] for i in order)
        for order in itertools.permutations(range(n))
        if is_symmetry(order)
    }


def generated(system):
    """Return every order of the units that follows from the generators."""
    return set(
        _symmetry.orbit(
            system.unit_indices,
            _symmetry.of_system(system),
            lambda order, assignment: tuple([assignment[unit] for unit in order]),
        )
    )


@pytest.mark.parametrize("name", NETWORKS)
def test_every_symmetry_follows_from_the_generators(name):
    system = System(*NETWORKS[name])
    expected = all_symmetries(system)
    assert len(expected) == COUNTS[name]
    assert generated(system) == expected


@pytest.mark.parametrize(
    ("subset", "partition", "count"),
    [
        ((0, 1, 2), None, 2),
        ((0, 2, 3), None, 2),
        ((0, 2), None, 2),
        (None, DirectedBipartition(Direction.EFFECT, (0,), (1, 2, 3, 4)), 2),
        (None, DirectedBipartition(Direction.EFFECT, (0, 1), (2, 3, 4)), 2),
        (None, DirectedBipartition(Direction.EFFECT, (0, 2), (1, 3, 4)), 2),
    ],
)
def test_a_background_or_a_partition_can_leave_fewer_symmetries(
    subset, partition, count
):
    ring = majority_ring_substrate(5, beta=0.7)
    with config.override(**presets.iit3):
        system = System(ring, (1,) * 5, subset=subset, partition=partition)
        expected = all_symmetries(system)
        assert len(expected) == count
        assert generated(system) == expected


def test_units_that_differ_only_in_their_effects_are_not_exchanged():
    """While C is 1, A and B trade the roles that they have while C is 0. So they are
    interchangeable for the causes, where C could have been either, but not for the
    effects, where C is 0."""
    on = np.random.default_rng(0).random((2, 2, 2, 3))
    on[..., 2] = 0.5
    on[:, :, 1] = on[:, :, 0].transpose(1, 0, 2)[..., [1, 0, 2]]
    system = System(Substrate(on), (0, 0, 0), subset=(0, 1))
    causes = Substrate(system.proper_cause_marginal)
    assert len(_symmetry.of_substrate(causes, (0, 0))) == 1
    assert not _symmetry.of_system(system)


def test_a_symmetry_moves_the_state_of_each_unit():
    turn = {2: 5, 5: 7, 7: 2}
    assert _symmetry.assigned_units((2, 5), turn) == (5, 7)
    # The state of unit 7 is now that of unit 2, and so on.
    assert _symmetry.assigned_state((0, 1, 2), turn) == (2, 0, 1)


def test_large_groups_of_symmetries_are_not_listed():
    """Twelve equal units have 479 million symmetries."""
    substrate = dense_substrate(12)
    generators = _symmetry.of_substrate(substrate, (1,) * 12)
    assert len(generators) <= 11
    units = _symmetry.orbit((0, 1, 2), generators, _symmetry.assigned_units)
    assert len(units) == 220


def test_equal_units_only_need_exchanges_of_two(monkeypatch):
    """So the symmetries of a hundred equal units are found quickly.

    The search for an automorphism that moves more units would take many steps.
    """
    monkeypatch.setattr(_symmetry._Search, "_find", None)
    n = 100
    copies = FactoredTPM.from_factors([np.eye(2)] * n, [(unit,) for unit in range(n)])
    for substrate in (dense_substrate(8), Substrate(copies)):
        state = (0,) * len(substrate)
        exchanges = _symmetry.of_substrate(substrate, state)
        assert len(exchanges) == len(state) - 1
        assert {sum(a != b for a, b in each.items()) for each in exchanges} == {2}


def one_pair_or_the_other():
    """The last unit is ON if the first two are, or the two after them. These copy
    themselves.

    If the first unit trades places with the third, the second has to do so with the
    fourth. No two units show this by themselves.
    """
    tpm = [
        [*state[:4], (state[0] & state[1]) | (state[2] & state[3])]
        for state in all_states((2,) * 5)
    ]
    return Substrate(np.array(tpm) * 0.8 + 0.1)


def test_the_search_for_symmetries_can_end_early():
    """What it has found by then is right."""
    substrate = one_pair_or_the_other()
    system = System(substrate, (1,) * 5)
    everything = all_symmetries(system)
    assert len(everything) == 8
    assert generated(system) == everything
    graph = _symmetry.UnitGraph([_symmetry.RankedTPM.of(substrate.tpm)], substrate.cm)
    found = set(_symmetry.generators(graph, [0] * 5, limit=0))
    assert found < set(_symmetry.generators(graph, [0] * 5)) <= everything


def test_probabilities_that_differ_by_rounding_are_equal():
    tpm = np.array([[0.3, 0.3], [0.7, 0.1], [0.1, 0.7], [0.6, 0.6]])
    rounded = tpm.copy()
    rounded[1, 0] = 0.7 + 1e-16
    different = tpm.copy()
    different[1, 0] = 0.7 + 3e-15
    for given_tpm, count in [(tpm, 2), (rounded, 2), (different, 1)]:
        system = System(Substrate(given_tpm), (1, 1))
        assert len(generated(system)) == count


# ---- results with and without them ----


def assert_same_distinctions(found, expected):
    assert [d.mechanism for d in found] == [d.mechanism for d in expected]
    for one, other in zip(found, expected, strict=True):
        assert one.phi == pytest.approx(other.phi, rel=1e-12)
        assert_same_mice(one.cause, other.cause)
        assert_same_mice(one.effect, other.effect)


def specified(sia):
    state = sia.system_state
    return tuple(
        None if spec is None else spec.state for spec in (state.cause, state.effect)
    )


def assert_same_analysis(system, found, expected):
    """Compare two analyses of a system in IIT 4.0.

    For the states that tie with the one that was chosen, each can show another of the
    partitions that are equivalent.
    """
    assert found.phi == pytest.approx(expected.phi, rel=1e-12)
    assert found.partition == expected.partition
    assert found.state_tie == expected.state_tie
    assert found.reasons == expected.reasons
    assert_same_margin(found.partition_margin, expected.partition_margin)
    if expected.system_state is None:
        return
    assert specified(found) == specified(expected)
    assert [specified(tie) for tie in found.ties] == [
        specified(tie) for tie in expected.ties
    ]
    for one, other in zip(found.ties, expected.ties, strict=True):
        assert one.phi == pytest.approx(other.phi, rel=1e-12)
        if len(found.ties) > 1:
            state = one.system_state
            alone = iit4._build_untied_system_state(state.cause, state.effect)
            again = system.sia(partitions=[one.partition], system_state=alone)
            assert again.phi == pytest.approx(one.phi, rel=1e-12)
            assert again.normalized_phi == pytest.approx(one.normalized_phi, rel=1e-12)


def assert_same_complexes(found, expected):
    """Compare complexes, with the analysis of each and with what they exclude."""
    assert [c.unit_indices for c in found] == [c.unit_indices for c in expected]
    assert [c.is_maximal for c in found] == [c.is_maximal for c in expected]
    for one, other in zip(found, expected, strict=True):
        assert one.phi == pytest.approx(other.phi, rel=1e-12)
        assert one.sia.unit_indices == other.sia.unit_indices
        assert one.sia.partition == other.sia.partition
    pairs = [
        *(
            (one.excluded, other.excluded)
            for one, other in zip(found, expected, strict=True)
        ),
        *zip(found.ties, expected.ties, strict=True),
    ]
    for one, other in pairs:
        assert [c.unit_indices for c in one] == [c.unit_indices for c in other]
        assert [c.phi for c in one] == pytest.approx([c.phi for c in other], rel=1e-12)


def assert_same_structure(make):
    """Compare the structure of a system with one that is computed in full.

    ``make`` returns a new system.
    """
    found = make().ces()
    with _symmetry.disabled():
        system = make()
        expected = system.ces()
        assert_same_analysis(system, found.sia, expected.sia)
    assert_same_distinctions(found.distinctions, expected.distinctions)
    assert found.distinctions.composition == expected.distinctions.composition
    assert found.big_phi == pytest.approx(expected.big_phi, rel=1e-12)


def assert_symmetries_change_nothing(substrate, state):
    """Compare the structure and the complexes with those of a full computation."""
    assert_same_structure(lambda: System(substrate, state))
    found = substrate.complexes(state)
    with _symmetry.disabled():
        assert_same_complexes(found, substrate.complexes(state))


@pytest.mark.parametrize("preset", IIT4)
@pytest.mark.parametrize("name", NETWORKS)
def test_results_are_the_same_as_without_symmetries(name, preset):
    with config.override(**getattr(presets, preset), **QUIET):
        assert_symmetries_change_nothing(*NETWORKS[name])


@pytest.mark.parametrize(
    ("background", "count"), [((1, 1), 2), ((0, 0), 2), ((1, 0), 1)]
)
def test_the_structure_of_a_system_with_a_background_is_the_same(background, count):
    """Four neighbors in a ring of six are a system with a mirror image.

    The two other units have to be in the same state for this.
    """
    ring = majority_ring_substrate(6, beta=0.7)

    def make():
        return System(ring, (0, 1, 1, 0, *background), subset=(0, 1, 2, 3))

    with config.override(**presets.iit4_2026, **QUIET):
        assert len(all_symmetries(make())) == count
        assert_same_structure(make)


def test_the_structure_of_equal_macro_units_is_the_same():
    ring = majority_ring_substrate(6, beta=0.7)
    pairs = [(0, 1), (2, 3), (4, 5)]
    averaged = [MacroUnit(units, 1, coarse_grain(2, {1, 2})) for units in pairs]
    boxed = [MacroUnit(units, 2, blackbox(2, 2, (0,))) for units in pairs]
    with config.override(**presets.iit4_2026, **QUIET):
        for units, history, count in [
            (averaged, ((1,) * 6,), 6),
            (boxed, ((1,) * 6, (1,) * 6), 3),
        ]:

            def make(units=units, history=history):
                return MacroSystem.from_micro(ring, units, history)

            assert len(all_symmetries(make())) == count
            assert_same_structure(make)


@st.composite
def symmetric_network(draw):
    """Draw a network and a state that don't change if its units trade places in some way.

    ``place`` has the new place of each unit. The next state of a unit depends on the
    current states as that of the unit does that takes its place.
    """
    n = draw(st.integers(2, 4))
    place = draw(st.permutations(range(n)))
    levels = draw(
        st.lists(
            st.sampled_from([0.0, 0.1, 0.25, 0.5, 0.8, 1.0]), min_size=2, max_size=3
        )
    )

    def moved(state):
        return tuple(state[place.index(unit)] for unit in range(n))

    on = {}
    states = list(all_states((2,) * n))
    for unit, state in itertools.product(range(n), states):
        if (unit, state) in on:
            continue
        value = draw(st.sampled_from(levels))
        case = unit, state
        while case not in on:
            on[case] = value
            case = place[case[0]], moved(case[1])
    current = draw(st.sampled_from([state for state in states if moved(state) == state]))
    tpm = [[on[unit, state] for unit in range(n)] for state in states]
    return Substrate(tpm), current


@pytest.mark.hypothesis
@settings(max_examples=example_budget(12), deadline=None)
@given(symmetric_network())
def test_results_of_random_symmetric_networks_are_the_same(network):
    substrate, state = network
    with config.override(**presets.iit4_2026, **QUIET):
        try:
            System(substrate, state)
        except StateUnreachableError:
            assume(False)
        assert_symmetries_change_nothing(substrate, state)


def test_units_that_are_almost_equal_are_computed_separately():
    """An error of 1e-15 in a probability can decide whether a φ is above 0.

    Φ would be 0 instead of 0.11 here if the two units counted as equal.
    """
    on = np.array([[[0.25, 0.1], [0.1, 0.25]]] * 2)
    on += np.array([[[-20, -7], [3, -18]], [[8, 9], [0, -1]]]) * 1e-16
    substrate = Substrate(marginals=[np.stack([1 - p, p], axis=-1) for p in on])
    with config.override(**presets.iit4_2026, **QUIET):
        assert_same_structure(lambda: System(substrate, (0, 0)))


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("name", ["one-way ring", "tied states", "two pairs", "hub"])
def test_concepts_are_the_same_as_without_symmetries(name):
    """The partitions can differ if several are equivalent."""
    substrate, state = NETWORKS[name]
    with config.override(**presets.iit3, **QUIET):
        found = System(substrate, state).distinctions()
        with _symmetry.disabled():
            expected = System(substrate, state).distinctions()
    assert [d.mechanism for d in found] == [d.mechanism for d in expected]
    for one, other in zip(found, expected, strict=True):
        for direction in Direction.both():
            assert one[direction].purview == other[direction].purview
            assert one[direction].phi == pytest.approx(other[direction].phi, abs=1e-9)
            np.testing.assert_allclose(
                one[direction].repertoire, other[direction].repertoire, atol=1e-12
            )


@pytest.mark.emd
@skip_if_no_emd_backend
def test_every_candidate_is_analyzed_under_iit3():
    """Units 0 and 2 can be exchanged, but Φ of (0, 1) and of (1, 2) are different.

    If purviews tie, IIT 3.0 uses the first in the order of the units.
    """
    on = np.array(
        [
            [1, 0.8, 0.8, 0.8, 1, 1, 1, 0.3],
            [1, 0.8, 1, 0.8, 0.8, 0.8, 0.8, 0.3],
            [1, 1, 0.8, 1, 0.8, 1, 0.8, 0.3],
        ]
    ).reshape(3, 2, 2, 2, order="F")
    substrate = Substrate(marginals=[np.stack([1 - p, p], axis=-1) for p in on])
    state = (1, 1, 1)
    with config.override(**presets.iit3, **QUIET):
        assert _symmetry.of_substrate(substrate, state) == ({0: 2, 1: 1, 2: 0},)
        phis = {
            units: System(substrate, state, subset=units).sia().phi
            for units in [(0, 1), (0, 2), (1, 2), (0, 1, 2)]
        }
        (complex_,) = substrate.complexes(state)
    assert phis[0, 1] - phis[1, 2] > 0.03
    found = {c.unit_indices: c.phi for c in (complex_, *complex_.excluded)}
    assert found == pytest.approx(phis, abs=1e-12)


# ---- with other settings ----


def found(substrate, state):
    """Return what an analysis finds, and the values of φ and Φ."""
    ces = System(substrate, state).ces()
    complexes = substrate.complexes(state)
    chosen = [
        (d.mechanism, d[side].purview, d[side].specified_state.state)
        for d in ces.distinctions
        for side in Direction.both()
    ]
    values = [ces.sia.phi, ces.big_phi]
    values += [part.phi for part in (*ces.distinctions, *complexes)]
    return (specified(ces.sia), chosen, [c.unit_indices for c in complexes]), values


@pytest.mark.parametrize(
    "name",
    ["tied states that rotations exchange", "two units that turn each other OFF"],
)
@pytest.mark.parametrize(
    ("option", "value"),
    [
        *(("iit.system_partition_scheme", scheme) for scheme in system_partition_types),
        *(("iit.mechanism_partition_scheme", scheme) for scheme in partition_types),
        ("iit.state_tie_resolution", ("PHI", "PARTITION_LEX")),
        ("iit.purview_tie_resolution", ("PHI", "PARTITION_LEX")),
        ("iit.mip_tie_resolution", ("NORMALIZED_PHI", "PARTITION_LEX")),
        ("iit.sia_tie_resolution", ("NORMALIZED_PHI", "PARTITION_LEX")),
    ],
)
def test_values_with_other_settings_are_the_same_as_without_symmetries(
    option, value, name
):
    """The partitions can differ if several are equivalent."""
    with (
        config.override(**presets.iit4_2026, **QUIET),
        config.override({option: value}),
    ):
        results, values = found(*NETWORKS[name])
        with _symmetry.disabled():
            expected, expected_values = found(*NETWORKS[name])
    assert results == expected
    assert values == pytest.approx(expected_values, rel=1e-12)


def test_every_candidate_is_analyzed_with_partitions_in_the_order_of_the_units():
    """Sets of units that a rotation exchanges then have different values of φₛ."""
    on = [[[0.1, 0.5], [0.1, 0.9]], [[0.5, 0.1], [0.1, 0.5]]]

    def rule(states):
        p = on[states[-1]][states[0]][states[1]]
        return 1 - p, p

    ring, state = follow(rule, 4), (1, 1, 1, 1)
    scheme = {"iit.system_partition_scheme": "DIRECTED_BIPARTITION_SEQUENTIAL"}
    with config.override(**presets.iit4_2026, **QUIET), config.override(scheme):
        phis = {
            units: System(ring, state, subset=units).sia().phi
            for units in itertools.combinations(range(4), 3)
        }
        (complex_,) = ring.complexes(state)
    assert complex_.unit_indices == max(phis, key=phis.__getitem__) == (0, 2, 3)
    assert complex_.phi == phis[0, 2, 3] > 0
    assert phis[0, 1, 2] == phis[0, 1, 3] == phis[1, 2, 3] == 0


def depends_on_numbering(option, name):
    """Whether one of PyPhi's functions changes when three units are renumbered."""
    units = 0, 1, 2
    if option == "iit.system_partition_scheme":
        given = set(system_partition_types[name](units))
    elif option == "iit.mechanism_partition_scheme":
        given = set(partition_types[name](units, units))
    else:
        cause = System(*NETWORKS["no symmetry"]).mic(units)
        return any(
            RULES[name](relabel_ria(cause, dict(enumerate(order)))) != RULES[name](cause)
            for order in itertools.permutations(units)
        )
    return any(
        {partition.relabel(order) for partition in given} != given
        for order in itertools.permutations(units)
    )


@pytest.mark.parametrize(
    ("option", "registry"),
    [
        ("iit.system_partition_scheme", system_partition_types),
        ("iit.mechanism_partition_scheme", partition_types),
        ("iit.state_tie_resolution", RULES),
        ("iit.purview_tie_resolution", RULES),
    ],
)
def test_symmetries_are_only_used_with_functions_that_treat_all_units_alike(
    option, registry
):
    with config.override(**presets.iit4_2026, **QUIET):
        for name in registry:
            value = ("PHI", name) if registry is RULES else name
            with config.override({option: value}):
                assert _symmetry.applies() != depends_on_numbering(option, name), name


# ---- how much is computed ----


@pytest.fixture
def searched(monkeypatch):
    """Collect the mechanisms that are searched, and the states of analyses."""
    calls = {"mechanisms": [], "states": []}
    find_distinction, find_mip = _distinctions._find_distinction, iit4._find_mip

    def record_mechanism(mechanism, **kwargs):
        calls["mechanisms"].append(mechanism)
        return find_distinction(mechanism, **kwargs)

    def record_state(system, system_state, **kwargs):
        calls["states"].append((system.unit_indices, system_state))
        return find_mip(system, system_state, **kwargs)

    monkeypatch.setattr(_distinctions, "_find_distinction", record_mechanism)
    monkeypatch.setattr(iit4, "_find_mip", record_state)
    with config.override(**presets.iit4_2026, **QUIET):
        yield calls


def test_one_mechanism_of_each_kind_is_searched(searched):
    substrate, state = NETWORKS["equal units"]
    assert len(System(substrate, state).all_distinctions()) == 15
    assert searched["mechanisms"] == [(0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)]


def test_one_candidate_of_each_kind_is_analyzed(searched):
    substrate, state = NETWORKS["ring"]
    candidates = [(3,), (1, 2, 3), (0, 1), (0, 1, 2), (1, 2), (0,)]
    found = substrate.complexes(state, candidates=candidates)
    analyzed = [units for units, _ in searched["states"]]
    assert analyzed[:3] == [(3,), (1, 2, 3), (0, 1)]
    # The complexes themselves are always analyzed.
    assert analyzed[3:] == [c.unit_indices for c in found if c.unit_indices != (3,)]


@pytest.mark.parametrize(
    ("name", "count", "ties"),
    [
        ("tied states", 1, 3),
        ("tied states of two kinds", 2, 4),
        ("tied states that rotations exchange", 1, 3),
    ],
)
def test_one_tied_state_of_each_kind_is_analyzed(searched, name, count, ties):
    substrate, state = NETWORKS[name]
    sia = System(substrate, state).sia()
    assert sia.phi > 0
    assert len(sia.ties) == len(sia.state_tie.alternatives) == ties
    assert len(searched["states"]) == count
    with _symmetry.disabled():
        System(substrate, state).sia()
    assert len(searched["states"]) == count + ties


def test_every_tied_state_is_analyzed_with_given_partitions(searched):
    """The partitions need not have the symmetries of the system."""
    substrate, state = NETWORKS["tied states"]
    system = System(substrate, state)
    partition = next(p for p in system_partitions((0, 1, 2)) if not p.is_null)
    found = system.sia(partitions=iter([partition]))
    assert len(searched["states"]) == 3
    with _symmetry.disabled():
        expected = system.sia(partitions=[partition])
    assert found.partition == expected.partition == partition
    assert [(specified(tie), tie.phi) for tie in found.ties] == [
        (specified(tie), tie.phi) for tie in expected.ties
    ]


@pytest.mark.parametrize("axis", ["cause_purviews", "effect_purviews"])
@pytest.mark.parametrize(
    ("limit", "count"),
    [({"max_order": 2}, 3), ({"within": (0, 1)}, 7), ({"containing": (0,)}, 7)],
)
def test_a_limit_on_the_number_of_units_leaves_the_symmetries(
    searched, axis, limit, count
):
    """A limit on which units a purview has does not."""
    system = System(dense_substrate(3), (1, 1, 1))
    scope = CESScope(**{axis: AxisScope(**limit)})
    found = system.all_distinctions(scope=scope)
    assert len(searched["mechanisms"]) == count
    with _symmetry.disabled():
        assert_same_distinctions(found, system.all_distinctions(scope=scope))


def test_only_the_mechanisms_in_a_scope_are_searched(searched):
    substrate, state = NETWORKS["equal units"]
    scope = CESScope(mechanisms=AxisScope(containing=(3,), max_order=2))
    found = System(substrate, state).all_distinctions(scope=scope)
    assert searched["mechanisms"] == [(3,), (0, 3)]
    assert [d.mechanism for d in found] == [(3,), (0, 3), (1, 3), (2, 3)]


@pytest.mark.parametrize("name", [*NETWORKS, "background"])
def test_an_estimate_counts_the_mechanisms_that_are_searched(searched, name):
    if name == "background":
        network = majority_ring_substrate(6, beta=0.7), (1,) * 6
        subset = (0, 1, 2, 3)
    else:
        network, subset = NETWORKS[name], None
    system = System(*network, subset=subset)
    possible = len(enumerate_scoped_mechanisms(system, CESScope()))
    system.all_distinctions()
    options = {"subset": subset, "compute": "all_distinctions"}
    estimate = estimate_analysis(*network, **options)
    assert estimate.equivalent_mechanisms == possible - len(searched["mechanisms"])
    every = estimate_analysis(network[0], **options)
    assert every.equivalent_mechanisms == 0
    assert every.purview_evaluations == estimate.purview_evaluations
    if estimate.equivalent_mechanisms:
        assert "not searched" in str(estimate)
        assert estimate.estimated_seconds < every.estimated_seconds
    else:
        assert "not searched" not in str(estimate)
        assert estimate == every


def test_an_estimate_is_for_the_time_of_the_mechanisms_that_are_searched():
    substrate, state = NETWORKS["equal units"]
    with config.override(**presets.iit4_2026):
        estimate = estimate_analysis(substrate, state)
        sizes = [tuple(range(size)) for size in (1, 2, 3, 4)]
        one_of_each = CESScope(mechanisms=AxisScope(explicit=sizes))
        expected = estimate_analysis(substrate, scope=one_of_each)
        assert estimate.distinction_seconds == pytest.approx(
            expected.distinction_seconds
        )
        # These name units, so every mechanism is searched.
        named = CESScope(cause_purviews=AxisScope(containing=(0,)))
        assert estimate_analysis(substrate, state, scope=named) == estimate_analysis(
            substrate, scope=named
        )
        # Counting stops before all mechanisms have been compared.
        few_steps = estimate_analysis(substrate, state, limit=30)
        assert not few_steps.walk_capped
        assert few_steps == estimate_analysis(substrate)
    with config.override(**presets.iit3):
        # Most partitions leave no symmetries.
        assert (
            estimate_analysis(substrate, state).system_partition_seconds
            == estimate_analysis(substrate).system_partition_seconds
        )


def test_everything_is_computed_with_a_function_of_the_user(searched):
    """It may treat units differently."""
    substrate, state = NETWORKS["equal units"]
    RULES.register("OWN")(lambda analysis: analysis.purview)
    try:
        with config.override({"iit.purview_tie_resolution": ("PHI", "OWN")}):
            System(substrate, state).all_distinctions()
    finally:
        del RULES.store["OWN"]
    assert len(searched["mechanisms"]) == 15


def test_systems_that_the_caller_made_are_all_analyzed(searched):
    """They can have a partition of their own."""
    substrate, state = NETWORKS["ring"]
    systems = [System(substrate, state, subset=units) for units in [(0, 1), (1, 2)]]
    substrate.complexes(state, candidates=systems)
    assert [units for units, _ in searched["states"]] == [(0, 1), (1, 2)]


@pytest.mark.parametrize(("search", "count"), [("EXACT", 2), ("UPPER_BOUND", 5)])
def test_the_heuristic_search_is_repeated_for_every_candidate(
    searched, monkeypatch, search, count
):
    """What it finds can depend on how the units are numbered."""
    substrate, state = NETWORKS["ring"]
    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 2)
    with config.override(mip_search=search):
        substrate.complexes(state)
    larger = [units for units, _ in searched["states"] if len(units) > 2]
    assert len(larger) == len(set(larger)) == count


def test_processes_get_one_mechanism_of_each_kind():
    substrate, state = NETWORKS["ring"]
    options = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    with config.override(
        **presets.iit4_2026,
        progress_bars=False,
        parallel=True,
        parallel_workers=2,
        parallel_distinction_evaluation=options,
    ):
        found = System(substrate, state).all_distinctions()
    with config.override(**presets.iit4_2026, **QUIET), _symmetry.disabled():
        assert_same_distinctions(found, System(substrate, state).all_distinctions())


@pytest.mark.parametrize("network", [majority_ring_substrate(13), dense_substrate(9)])
def test_complexes_of_large_symmetric_networks(network):
    """Without the symmetries, these would take minutes."""
    n = len(network)
    with config.override(**presets.iit4_2026, **QUIET):
        found = network.complexes((1,) * n)
        assert found
        # Another order of the units gives the same complexes, up to a symmetry.
        order = np.random.default_rng(0).permutation(n).tolist()
        moved = Substrate(network.tpm.permute_units(order)).complexes((1,) * n)
    assert [len(c.unit_indices) for c in found] == [len(c.unit_indices) for c in moved]
    assert [c.phi for c in found] == pytest.approx([c.phi for c in moved], rel=1e-12)


def test_a_grid_has_the_symmetries_of_a_square():
    substrate, state = noisy_copy_grid(3)
    generators = _symmetry.of_substrate(substrate, state)
    assert set(_symmetry.orbit((0,), generators, _symmetry.assigned_units)) == {
        (0,),
        (2,),
        (6,),
        (8,),
    }
