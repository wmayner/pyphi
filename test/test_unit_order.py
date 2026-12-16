"""Mechanisms and purviews may be given in any order, as labels or as numpy
arrays: every query returns what it returns for the sorted indices."""

import itertools

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import formalism as F
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction

FIG1A_STATE = (0, 1, 1)
FORMALISMS_4 = ["IIT_4_0_2026", "IIT_4_0_2023"]
GID = "GENERALIZED_INTRINSIC_DIFFERENCE"


def _fig1a_system():
    return pyphi.System(examples.iit4_2023_fig1a_substrate(), FIG1A_STATE)


@pytest.mark.parametrize("formalism", FORMALISMS_4)
def test_free_functions_do_not_depend_on_mechanism_order(formalism):
    with config.override(**presets.by_name[formalism]):
        system = _fig1a_system()
        assert F.distinction(system, (0, 1)).phi > 0
        for mechanism in [(0, 1), (0, 2), (1, 2), (0, 1, 2)]:
            for shuffled in itertools.permutations(mechanism):
                assert F.distinction(system, shuffled).phi == pytest.approx(
                    F.distinction(system, mechanism).phi
                )
                mic, ref = F.mic(system, shuffled), F.mic(system, mechanism)
                assert (mic.purview, mic.phi) == (ref.purview, pytest.approx(ref.phi))
                for purview in [(0, 1, 2), (2, 1, 0)]:
                    assert F.find_mip(
                        system, Direction.CAUSE, shuffled, purview
                    ).phi == pytest.approx(
                        F.find_mip(system, Direction.CAUSE, mechanism, (0, 1, 2)).phi
                    )


def test_unsorted_mechanism_on_a_kary_substrate():
    with config.override(**presets.iit4_2026):
        system = pyphi.System(examples.gomez_p53_mdm2_substrate(), (2, 0, 1))
        for direction in Direction.both():
            assert F.find_mip(system, direction, (1, 0), (0,)).phi == pytest.approx(
                F.find_mip(system, direction, (0, 1), (0,)).phi
            )


def test_forward_cause_probability_follows_the_given_order():
    """States given with a shuffled mechanism or purview follow that order."""
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        mechanism, purview, purview_state = (0, 2), (0, 1, 2), (1, 0, 1)
        mechanism_state = (FIG1A_STATE[0], FIG1A_STATE[2])
        ref = system.forward_cause_probability(mechanism, purview, purview_state)
        assert ref > 0
        assert system.forward_cause_probability(
            (2, 0), purview, purview_state
        ) == pytest.approx(ref)
        assert system.forward_cause_probability(
            (2, 0), (2, 1, 0), purview_state[::-1], mechanism_state[::-1]
        ) == pytest.approx(ref)
        assert np.allclose(
            system.forward_cause_repertoire((2, 0), purview),
            system.forward_cause_repertoire(mechanism, purview),
        )


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_intrinsic_specification_pairs_the_state_with_its_units(direction):
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        ref = system.intrinsic_specification(
            direction, (0, 1), (0, 1, 2), specification_measure=GID
        )
        got = system.intrinsic_specification(
            direction, (1, 0), (2, 0, 1), specification_measure=GID
        )
    assert got.intrinsic_specification == pytest.approx(ref.intrinsic_specification)
    assert dict(zip(got.purview, got.state, strict=True)) == dict(
        zip(ref.purview, ref.state, strict=True)
    )


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_shared_iterator_preserves_both_unit_orders(direction):
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        units = (0, 2)
        labels = ("C", "A")
        present = (0, 1)
        outcome = (1, 0)
        for query in (
            system.repertoire,
            system.unconstrained_forward_repertoire,
        ):
            shared = iter(labels)
            np.testing.assert_array_equal(
                query(direction, shared, shared), query(direction, units, units)
            )
        for query in (system.forward_repertoire, system.forward_probability):
            shared = iter(labels)
            expected = query(direction, units, units, outcome, mechanism_state=present)
            actual = query(
                direction,
                shared,
                shared,
                outcome[::-1],
                mechanism_state=present[::-1],
            )
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_restricted_specification_pairs_states_with_a_shared_iterator(direction):
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        units = (0, 2)
        expected = system.intrinsic_specification(
            direction, units, units, states=[(1, 0), (0, 1)], specification_measure=GID
        )
        assert expected.intrinsic_specification > 0
        for shared, states in (
            (iter(("C", "A")), [(0, 1), (1, 0)]),
            (units, [np.array([True, False]), [False, True]]),
        ):
            actual = system.intrinsic_specification(
                direction, shared, shared, states=iter(states), specification_measure=GID
            )
            assert actual.purview == expected.purview
            assert actual.state == expected.state
            assert actual.intrinsic_specification == expected.intrinsic_specification
            assert actual.runner_up_state == expected.runner_up_state
            assert actual.state_margin == expected.state_margin


@pytest.mark.parametrize("formalism", FORMALISMS_4)
@pytest.mark.parametrize("direction", list(Direction.both()))
def test_mechanism_can_also_supply_one_of_its_purviews(formalism, direction):
    with config.override(**presets.by_name[formalism], parallel=False):
        system = _fig1a_system()
        units = (0, 2)
        for query in (
            system.mic if direction == Direction.CAUSE else system.mie,
            lambda m, **kw: system.find_mice(direction, m, **kw),
            lambda m, **kw: F.find_mice(system, direction, m, **kw),
            lambda m, **kw: system.potential_purviews(direction, m, **kw),
        ):
            expected = query(units, purviews=[units])
            shared = iter(("C", "A"))
            assert query(shared, purviews=[shared]) == expected


def test_distinction_accepts_one_iterator_in_separate_purview_lists():
    with config.override(**presets.iit4_2026, parallel=False):
        system = _fig1a_system()
        units = (0, 2)
        expected = F.distinction(system, units, purviews=[units])
        for mechanism in (units, np.array([2, 0]), iter(("C", "A"))):
            shared = iter(("C", "A")) if mechanism is units else mechanism
            got = F.distinction(
                system,
                mechanism,
                cause_purviews=[shared],
                effect_purviews=iter([shared]),
            )
            assert got == expected
            assert got.cause.purview == expected.cause.purview
            assert got.effect.purview == expected.effect.purview


def test_distinct_short_lived_iterators_keep_their_own_units():
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        views = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
        for direction in Direction.both():
            reference = system.potential_purviews(direction, (0,), purviews=views)
            assert len(reference) > 2
            assert (
                system.potential_purviews(
                    direction, (0,), purviews=(iter(v) for v in views)
                )
                == reference
            )


def test_shared_iterator_preserves_the_evaluated_partition():
    from pyphi.measures.distribution import resolve_mechanism_measure

    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        units = (0, 2)
        mip = system.find_mip(Direction.EFFECT, units, units)

        def evaluate(pair):
            return system.evaluate_partition(
                Direction.EFFECT,
                pair,
                pair,
                mip.partition,
                mechanism_measure=resolve_mechanism_measure(GID),
                state=mip.specified_state,
            )

        assert evaluate(iter(("C", "A"))) == evaluate(units)


def test_shared_iterator_preserves_the_information_query():
    with config.override(**presets.iit3):
        system = _fig1a_system()
        units = (0, 2)
        for query in (system.cause_info, system.effect_info, system.cause_effect_info):
            shared = iter(units)
            assert query(shared, shared) == query(units, units)


SPELLINGS = [
    lambda units: units,
    lambda units: tuple(reversed(units)),
    lambda units: list(units),
    lambda units: np.array(units),
    lambda units: tuple("ABC"[u] for u in units),
    lambda units: tuple("ABC"[u] for u in reversed(units)),
]


@pytest.mark.parametrize("spell", SPELLINGS)
def test_repertoire_methods_accept_any_spelling(spell):
    with config.override(**presets.iit3):
        system = _fig1a_system()
        mechanism, purview = (0, 1), (0, 2)
        assert system.cause_repertoire(mechanism, purview).size == 4
        for method in ("cause_repertoire", "effect_repertoire", "cause_info"):
            query = getattr(system, method)
            np.testing.assert_allclose(
                query(spell(mechanism), spell(purview)), query(mechanism, purview)
            )
        for method in (
            "unconstrained_cause_repertoire",
            "unconstrained_effect_repertoire",
        ):
            query = getattr(system, method)
            np.testing.assert_allclose(query(spell(purview)), query(purview))
        np.testing.assert_allclose(
            system.repertoire(Direction.CAUSE, spell(mechanism), spell(purview)),
            system.repertoire(Direction.CAUSE, mechanism, purview),
        )


def test_a_state_of_the_wrong_length_is_rejected_in_any_spelling():
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        for mechanism in [(0, 2), [0, 2], (2, 0), ("A", "C")]:
            with pytest.raises(ValueError, match="one entry per unit"):
                system.effect_repertoire(mechanism, (1,), mechanism_state=(1, 0, 1))
        for purview in [(1, 2), (2, 1)]:
            with pytest.raises(ValueError, match="one entry per unit"):
                system.forward_cause_probability((0,), purview, (1, 0, 1))
        assert np.allclose(
            system.effect_repertoire(iter((2, 0)), (1,), mechanism_state=(1, 0)),
            system.effect_repertoire((0, 2), (1,), mechanism_state=(0, 1)),
        )
