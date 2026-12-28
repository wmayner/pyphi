"""Mechanisms and purviews may be given in any order, as labels or as numpy
arrays: every query returns what it returns for the sorted indices."""

import itertools
import warnings

import numpy as np
import pytest

import pyphi
from pyphi import actual
from pyphi import automorphism
from pyphi import examples
from pyphi import formalism as F
from pyphi.campaign.collector import _assemble_without_sia
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _build_untied_system_state
from pyphi.formalism.iit4 import _spec_candidates
from pyphi.formalism.iit4 import system_intrinsic_specification
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models.distinctions import _resolution_state
from pyphi.models.explanation import NullResultReason
from pyphi.warnings import StateTieFallbackWarning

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
        ref = system.forward_probability(
            Direction.CAUSE, mechanism, purview, purview_state
        )
        assert ref > 0
        assert system.forward_probability(
            Direction.CAUSE, (2, 0), purview, purview_state
        ) == pytest.approx(ref)
        assert system.forward_probability(
            Direction.CAUSE,
            (2, 0),
            (2, 1, 0),
            purview_state[::-1],
            mechanism_state=mechanism_state[::-1],
        ) == pytest.approx(ref)
        assert np.allclose(
            system.forward_repertoire(Direction.CAUSE, (2, 0), purview),
            system.forward_repertoire(Direction.CAUSE, mechanism, purview),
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
def test_the_same_units_can_be_mechanism_and_purview(direction):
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
            np.testing.assert_array_equal(
                query(direction, labels, labels), query(direction, units, units)
            )
        for query in (system.forward_repertoire, system.forward_probability):
            expected = query(direction, units, units, outcome, mechanism_state=present)
            actual = query(
                direction,
                labels,
                labels,
                outcome[::-1],
                mechanism_state=present[::-1],
            )
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("direction", list(Direction.both()))
def test_restricted_specification_pairs_the_states_with_their_units(direction):
    with config.override(**presets.iit4_2026):
        system = _fig1a_system()
        units = (0, 2)
        expected = system.intrinsic_specification(
            direction, units, units, states=[(1, 0), (0, 1)], specification_measure=GID
        )
        assert expected.intrinsic_specification > 0
        for given, states in (
            (("C", "A"), [(0, 1), (1, 0)]),
            (units, [np.array([True, False]), [False, True]]),
        ):
            actual = system.intrinsic_specification(
                direction, given, given, states=iter(states), specification_measure=GID
            )
            assert actual.purview == expected.purview
            assert actual.state == expected.state
            assert actual.intrinsic_specification == expected.intrinsic_specification
            assert actual.runner_up_state == expected.runner_up_state
            assert actual.state_margin == expected.state_margin


@pytest.mark.parametrize("formalism", FORMALISMS_4)
@pytest.mark.parametrize("direction", list(Direction.both()))
def test_a_named_purview_is_given_in_any_order_by_label(formalism, direction):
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
            assert query(("C", "A"), purviews=[("C", "A")]) == expected


def test_distinction_accepts_separate_purviews_in_any_order():
    with config.override(**presets.iit4_2026, parallel=False):
        system = _fig1a_system()
        units = (0, 2)
        expected = F.distinction(system, units, purviews=[units])
        for given in (np.array([2, 0]), ("C", "A")):
            got = F.distinction(
                system, given, cause_purviews=[given], effect_purviews=(given,)
            )
            assert got == expected
            assert got.cause.purview == expected.cause.purview
            assert got.effect.purview == expected.effect.purview


def test_an_evaluated_partition_accepts_labels_in_any_order():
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

        assert evaluate(("C", "A")) == evaluate(units)


def _units_arguments():
    """Every kind of argument that takes units, with an iterator in its place."""
    system = _fig1a_system()
    substrate = system.substrate
    state = system.state
    transition = actual.Transition(substrate, state, state, (0, 1), (0, 1))
    units = (0, 1)
    cause = Direction.CAUSE
    return {
        "labels": lambda it: substrate.unit_labels.coerce_to_indices(it),
        "subset": lambda it: pyphi.System(substrate, state, subset=it),
        "mechanism": lambda it: system.cause_repertoire(it, units),
        "purview": lambda it: system.effect_repertoire(units, it),
        "mechanism with a state": lambda it: system.effect_repertoire(
            it, units, mechanism_state=(1, 0)
        ),
        "distinction": lambda it: system.distinction(it),
        "purviews": lambda it: system.mic(units, purviews=it),
        "one of the purviews": lambda it: system.mic(units, purviews=[units, it]),
        "cause purviews": lambda it: system.distinction(units, cause_purviews=it),
        "candidates": lambda it: substrate.complexes(state, candidates=[units, it]),
        "transition": lambda it: actual.Transition(substrate, state, state, it, units),
        "probability": lambda it: transition.probability(cause, units, it),
        "links": lambda it: actual.account(transition, mechanisms=it),
        "one of the links": lambda it: actual.account(transition, purviews=[it]),
        "events": lambda it: actual.events(substrate, state, state, state, subset=it),
    }


@pytest.mark.parametrize("argument", sorted(_units_arguments()))
def test_an_iterator_is_refused_where_units_are_expected(argument):
    """An iterator can be read only once, and units are often read more than once."""
    call = _units_arguments()[argument]
    with (
        config.override(**presets.iit4_2023, parallel=False),
        pytest.raises(TypeError, match="expected a list or tuple of"),
    ):
        call(iter((0, 1)))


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
        for method in (
            "cause_repertoire",
            "effect_repertoire",
            "cause_info",
            "effect_info",
            "cause_effect_info",
        ):
            query = getattr(system, method)
            np.testing.assert_allclose(
                query(spell(mechanism), spell(purview)), query(mechanism, purview)
            )
        for direction in Direction.both():
            np.testing.assert_allclose(
                system.unconstrained_repertoire(direction, spell(purview)),
                system.unconstrained_repertoire(direction, purview),
            )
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
                system.forward_probability(Direction.CAUSE, (0,), purview, (1, 0, 1))
        assert np.allclose(
            system.effect_repertoire([2, 0], (1,), mechanism_state=(1, 0)),
            system.effect_repertoire((0, 2), (1,), mechanism_state=(0, 1)),
        )


def _reordered(tpm, cm, state, order):
    """The same system with unit ``order[i]`` listed in position ``i``."""
    n = len(order)
    rows = [sum(((i >> k) & 1) << u for k, u in enumerate(order)) for i in range(2**n)]
    substrate = pyphi.Substrate(tpm[rows][:, order], cm=cm[np.ix_(order, order)])
    return substrate, tuple(state[u] for u in order)


def test_big_phi_of_a_subset_does_not_depend_on_unit_order():
    """An XOR triad beside an unconnected unit gives the Φ of the triad alone
    in all three orders of its state."""
    states = itertools.product((0, 1), repeat=4)
    tpm = np.array([[b ^ c, a ^ c, a ^ b, 0] for _, c, b, a in states])
    cm = np.zeros((4, 4), dtype=int)
    cm[:3, :3] = 1 - np.eye(3, dtype=int)
    alone = pyphi.Substrate(tpm[:8, :3], cm=cm[:3, :3])
    with config.override(**presets.iit4_2026):
        for state in [(1, 1, 0), (1, 0, 1), (0, 1, 1)]:
            expected = pyphi.analyze(alone, state)
            assert expected.phi == 0
            assert float(expected.big_phi) == pytest.approx(7.0)
            for declared in (cm, None):
                beside = pyphi.Substrate(tpm, cm=declared)
                actual = pyphi.analyze(beside, (*state, 0), subset=(0, 1, 2))
                assert actual.phi == 0
                assert float(actual.big_phi) == pytest.approx(7.0)


@pytest.mark.parametrize("formalism", FORMALISMS_4)
def test_big_phi_does_not_depend_on_order_when_the_state_breaks_a_symmetry(formalism):
    """Exchanging the first two units preserves these dynamics but not the
    current state, so states related by the exchange are not interchangeable."""
    on = np.array([[1, 1, 0], [1, 1, 1], [1, 1, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0]])
    tpm = np.where(np.vstack([on, [[1, 0, 0], [1, 1, 1]]]), 0.75, 0.25)
    cm = np.ones((3, 3), dtype=int)
    big_phis = set()
    with config.override(**presets.by_name[formalism]):
        for order in itertools.permutations(range(3)):
            analysis = pyphi.analyze(*_reordered(tpm, cm, (0, 1, 1), order))
            assert analysis.phi == 0
            assert not analysis.sia.reasons
            big_phis.add(round(float(analysis.big_phi), 9))
    assert len(big_phis) == 1


def test_interchangeable_units_do_not_enumerate_every_order():
    """Nine identical isolated units tie in 9! orders. The choice then compares
    sorted per-unit states. Distinct sorted keys still pick the same pair in
    either unit order."""
    n = 9
    substrate = pyphi.Substrate(np.zeros((2**n, n)), cm=np.zeros((n, n), dtype=int))
    with pytest.raises(automorphism._TooManyRelabelingsError):
        automorphism._canonical(substrate, 13, automorphism._MAX_TIE_RELABELINGS)
    with config.override(**presets.iit4_2026):
        system = pyphi.System(substrate, (0,) * n)
        low, high = (0,) * 7 + (1, 1), (0,) * 6 + (1, 1, 1)
        for order in (range(n), range(n)[::-1]):
            pairs = [(tuple(s[u] for u in order), (0,) * n) for s in (high, low)]
            assert not automorphism.canonical_state_pair_unresolved(system, pairs)
            assert automorphism.canonical_state_pair(system, pairs) == pairs[1]


def test_relabeling_fallback_signals_when_candidates_remain_indistinguishable():
    """Nine identical isolated units with two symmetric cause pairs share the
    same sorted per-unit states, so the fallback cannot distinguish them."""
    n = 9
    substrate = pyphi.Substrate(np.zeros((2**n, n)), cm=np.zeros((n, n), dtype=int))
    zeros = (0,) * n
    left = (1, 1) + (0,) * 7
    right = (0,) * 7 + (1, 1)
    with config.override(**presets.iit4_2026):
        system = pyphi.System(substrate, zeros)
        pairs = [(left, zeros), (right, zeros)]
        assert automorphism.canonical_state_pair_unresolved(system, pairs)
        with pytest.warns(StateTieFallbackWarning, match="5,040"):
            assert automorphism.canonical_state_pair(system, pairs) == pairs[0]
        with pytest.warns(StateTieFallbackWarning, match="5,040"):
            reversed_pairs = pairs[::-1]
            assert (
                automorphism.canonical_state_pair(system, reversed_pairs)
                == reversed_pairs[0]
            )

        distinguishable = [((0,) * 7 + (1, 1), zeros), ((0,) * 6 + (1, 1, 1), zeros)]
        assert not automorphism.canonical_state_pair_unresolved(system, distinguishable)
        with warnings.catch_warnings():
            warnings.simplefilter("error", StateTieFallbackWarning)
            assert (
                automorphism.canonical_state_pair(system, distinguishable)
                == distinguishable[0]
            )

        tpm = np.array(
            [[s, w ^ c, 0] for c, s, w in itertools.product((0, 1), repeat=3)]
        )
        cm = np.array([[0, 1, 0], [1, 0, 0], [0, 1, 0]])
        wsc = pyphi.System(pyphi.Substrate(tpm, cm=cm), (0, 1, 0))
        spec = system_intrinsic_specification(
            wsc,
            specification_measure=resolve_mechanism_measure(
                config.formalism.iit.specification_measure
            ),
        )
        cause_pairs = [(c.state, None) for c in _spec_candidates(spec.cause)]
        assert len(cause_pairs) > 1
        assert not automorphism.canonical_state_pair_unresolved(wsc, cause_pairs)
        with warnings.catch_warnings():
            warnings.simplefilter("error", StateTieFallbackWarning)
            automorphism.canonical_state_pair(wsc, cause_pairs)


@pytest.mark.parametrize("formalism", FORMALISMS_4)
def test_null_sia_and_assemble_without_sia_share_the_diagnostic_state(formalism):
    """Direct analysis and campaign assembly without a SIA choose the same
    diagnostic state. An explicitly supplied resolution state is kept."""
    tpm = np.array([[s, w ^ c, 0] for c, s, w in itertools.product((0, 1), repeat=3)])
    cm = np.array([[0, 1, 0], [1, 0, 0], [0, 1, 0]])
    with config.override(**presets.by_name[formalism], parallel=False):
        for order in itertools.permutations(range(3)):
            substrate, state = _reordered(tpm, cm, (0, 1, 0), order)
            analysis = pyphi.analyze(substrate, state)
            system = pyphi.System(substrate, state)
            assembled = _assemble_without_sia(system, system.all_distinctions(), None)
            assert NullResultReason.NO_STRONG_CONNECTIVITY in analysis.sia.reasons
            assert analysis.phi == 0
            assert float(analysis.big_phi) == pytest.approx(0.75)
            assert float(assembled.big_phi) == pytest.approx(float(analysis.big_phi))
            assert assembled.distinctions.resolution_state == (
                analysis.distinctions.resolution_state
            )

            spec = system_intrinsic_specification(
                system,
                specification_measure=resolve_mechanism_measure(
                    config.formalism.iit.specification_measure
                ),
            )
            explicit = _build_untied_system_state(
                _spec_candidates(spec.cause)[0],
                _spec_candidates(spec.effect)[0],
            )
            preserved = _assemble_without_sia(
                system, system.all_distinctions(), explicit
            )
            assert preserved.sia.system_state == explicit
            assert preserved.distinctions.resolution_state == _resolution_state(explicit)
