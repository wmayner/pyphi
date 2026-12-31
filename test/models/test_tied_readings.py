"""Which of the tied causes and effects of its mechanisms a structure contains."""

import dataclasses
import itertools

import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.automorphism import are_structures_isomorphic
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.exceptions import UnresolvedCompositionError
from pyphi.models import _composition
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.models.distinctions import _congruent_readings
from pyphi.models.mice import MaximallyIrreducibleCause
from pyphi.models.mice import MaximallyIrreducibleEffect
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.relations import AnalyticalRelations
from pyphi.warnings import PyPhiWarning
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate
from test.relations.oracle import make_distinction


def _specification(direction):
    return StateSpecification(
        direction=direction,
        purview=tuple(range(8)),
        state=(0,) * 8,
        intrinsic_specification=1.0,
        repertoire=None,
        unconstrained_repertoire=None,
    )


ALL_OFF = SystemStateSpecification(
    cause=_specification(Direction.CAUSE), effect=_specification(Direction.EFFECT)
)


def _distinction(mechanism, cause, effects):
    """Return a distinction with one cause and several tied effects.

    ``cause`` has the units of the cause. ``effects`` maps the units of each effect to
    its φ, which the cause does not limit. All units are OFF.
    """
    readings = [
        make_distinction(
            mechanism, phi, dict.fromkeys(cause, 0), dict.fromkeys(effect, 0)
        )
        for effect, phi in effects.items()
    ]
    ties = [reading.effect for reading in readings]
    effect = MaximallyIrreducibleEffect.from_analysis(ties[0], ties)
    strongest = max(readings, key=lambda reading: reading.phi)
    return Distinction(mechanism, strongest.cause, effect)


def _resolve(*distinctions):
    return UnresolvedDistinctions(distinctions).resolve_congruence(ALL_OFF)


def _effects(distinctions):
    return [d.effect.purview for d in distinctions]


def test_every_congruent_state_of_every_tied_purview_can_be_chosen():
    """Whichever of the tied causes the distinction has at first."""
    causes = [
        make_distinction((0,), 1.0, states, {3: 0}).cause
        for states in ({0: 1, 1: 1}, {0: 0, 1: 0}, {2: 1}, {2: 0})
    ]
    for states in (causes[:2], causes[2:]):
        states[0].set_state_ties(states)
    cause = MaximallyIrreducibleCause.from_analysis(causes[0], causes[::2])
    ties = [state for purview in cause.purview_ties for state in purview.state_ties]
    assert len(ties) == 4
    effect = make_distinction((0,), 1.0, {0: 0}, {3: 0}).effect
    for tie in ties:
        ((_, causes, _),) = _congruent_readings(
            [Distinction((0,), tie, effect)], ALL_OFF
        )
        assert [(c.purview, c.specified_state.state) for c in causes] == [
            ((0, 1), (0, 0)),
            ((2,), (0,)),
        ]


def test_tied_states_that_disagree_with_the_system_leave_no_choice():
    """The two-unit parity system has one congruent reading of its whole."""
    with IIT_4_CONFIG:
        ces = System(Substrate([[0, 0], [1, 1], [1, 1], [0, 0]]), (0, 0)).ces()
    (distinction,) = ces.distinctions
    assert distinction.mechanism == (0, 1)
    assert len(distinction.cause.state_ties) > 1
    assert ces.distinctions.resolution_method == "unique"
    assert ces.big_phi == 2.0


@pytest.mark.parametrize(
    ("method", "bound", "work", "effects", "sum_phi_r"),
    [
        ("exhaustive", 4, 0, [(1, 2), (1, 2)], 4),
        ("exact", 3, 1000, [(1, 2), (1, 2)], 4),
        ("greedy", 3, 0, [(0,), (0,)], 3),
    ],
)
def test_ways_to_choose_among_combinations(
    monkeypatch, method, bound, work, effects, sum_phi_r
):
    # If both effects are (0,), each density is 6 / 2 and one unit is shared. If both
    # are (1, 2), each is 6 / 3 and two units are shared. Otherwise there is no
    # relation. While the second distinction still has its first effect, the first
    # distinction is better off with its own first effect.
    monkeypatch.setattr(_composition, "_MAX_COMBINATIONS", bound)
    monkeypatch.setattr(_composition, "_MAX_WORK", work)
    pair = [
        _distinction((0,), {4}, {(0,): 6.0, (1, 2): 6.0}),
        _distinction((1,), {5}, {(0,): 6.0, (1, 2): 6.0}),
    ]
    with IIT_4_CONFIG, config.override(allow_greedy_composition=method == "greedy"):
        if method == "greedy":
            with pytest.warns(PyPhiWarning, match="reached its limit"):
                resolved = _resolve(*pair)
        else:
            resolved = _resolve(*pair)
        assert resolved.resolution_method == method
        assert _effects(resolved) == effects
        assert AnalyticalRelations(resolved).sum_phi() == sum_phi_r
        record = resolved.composition
        if method == "greedy":
            assert record.maximizers == ()
            assert record.gap_upper_bound >= 1
            with (
                config.override(allow_greedy_composition=False),
                pytest.raises(UnresolvedCompositionError) as error,
            ):
                _resolve(*pair)
            assert error.value.distinctions == resolved
        else:
            assert record.selected == (1, 1)
            assert record.maximizers == ((1, 1),)


@pytest.mark.parametrize(
    ("mechanisms", "status"),
    [
        # Swapping units 1 and 2 turns one structure into the other.
        (((6,), (7,)), "tied"),
        # Unit 1 is also a mechanism here, so the structures really differ.
        (((0,), (1,)), "indeterminate"),
    ],
)
def test_every_best_combination_is_recorded(mechanisms, status):
    # The two are related only if their effects are the same unit.
    first, second = mechanisms
    with IIT_4_CONFIG:
        resolved = _resolve(
            _distinction(first, {4}, {(0,): 1.0, (1,): 1.0, (2,): 1.0}),
            _distinction(second, {5}, {(1,): 1.0, (2,): 1.0, (3,): 1.0}),
        )
        assert _effects(resolved) == [(1,), (1,)]
        record = resolved.composition
        assert record.selected == (1, 0)
        assert record.maximizers == ((1, 0), (2, 1))
        assert record.complete
        assert record.status == status
        assert (record.distinct_witness is not None) == (status == "indeterminate")


def test_the_current_states_of_all_units_tell_readings_apart():
    """The cause of C is C with either A, which is ON now, or B, which is OFF now.

    A and B are in no mechanism, so the distinctions alone don't show their states.
    """
    thirds = [(2, 0, 4), (3, 2, 3), (0, 6, 3), (6, 4, 2)]
    thirds += [(2, 3, 4), (2, 4, 2), (4, 0, 4), (4, 6, 6)]
    system = System(Substrate([[p / 6 for p in row] for row in thirds]), (1, 0, 0))
    with config.override(**presets.iit4_2023):
        ces = system.ces()
        (distinction,) = ces.distinctions
        assert distinction.mechanism == (2,)
        structures = []
        for cause in distinction.cause.purview_ties:
            if cause.is_congruent(ces.sia.system_state.cause):
                other = ResolvedDistinctions(
                    [dataclasses.replace(distinction, cause=cause)]
                )
                structures.append(
                    dataclasses.replace(
                        ces, distinctions=other, relations=AnalyticalRelations(other)
                    )
                )
    with_a, with_b = structures
    assert with_a.distinctions[0].cause.purview == (0, 2)
    assert with_b.distinctions[0].cause.purview == (1, 2)
    assert with_a.big_phi == with_b.big_phi == ces.big_phi
    assert not are_structures_isomorphic(with_a, with_b)
    assert ces.reading_status == "indeterminate"


@pytest.mark.parametrize("bound", [4096, 1])
def test_combinations_tie_with_the_largest_sum(monkeypatch, bound):
    """Equality up to a tolerance is not transitive.

    Only combinations that tie with the largest sum count, whichever are compared
    first.
    """
    monkeypatch.setattr(_composition, "_MAX_COMBINATIONS", bound)
    # The tolerance is 0.1. The φ_r of the relation of a distinction with itself is a
    # third of the φ of the effect for the pair, and a quarter for the triple.
    with IIT_4_CONFIG, config.override(precision=1):
        pair = [
            _distinction((0,), {0, 1}, {(0, 4): 0.99, (1, 5): 0.75}),
            _distinction((1,), {2, 3}, {(2, 6): 0.75, (3, 7): 0.99}),
        ]
        # The sums are 0.58, 0.66, 0.50 and 0.58.
        for listing in (pair, pair[::-1]):
            assert _effects(_resolve(*listing)) == [(0, 4), (2, 6)]
        # The sums are 0.50, 0.58 and 0.66.
        effects = {(0, 3): 2.00, (1, 4): 2.32, (2, 5): 2.64}
        triple = _distinction((0,), {0, 1, 2}, effects)
        assert _effects(_resolve(triple)) == [(1, 4)]


def test_the_choice_maximizes_the_sum_over_the_relations():
    system = System(majority_ring_substrate(3, beta=0.3), (0, 0, 0))
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        state = system.sia().system_state
        some = UnresolvedDistinctions(list(system.all_distinctions())[-3:])
        sums = [
            AnalyticalRelations(
                ResolvedDistinctions(
                    Distinction(d.mechanism, *pair)
                    for d, pair in zip(some, combination, strict=True)
                )
            ).sum_phi()
            for combination in itertools.product(
                *(
                    itertools.product(causes, effects)
                    for _, causes, effects in _congruent_readings(some, state)
                )
            )
        ]
        resolved = some.resolve_congruence(state)
        assert min(sums) < max(sums)
        assert float(AnalyticalRelations(resolved).sum_phi()) == pytest.approx(
            float(max(sums)), rel=1e-12
        )
