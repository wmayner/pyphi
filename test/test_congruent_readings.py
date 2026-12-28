"""Which of a mechanism's tied causes or effects agree with the system's state."""

from __future__ import annotations

from dataclasses import dataclass

from pyphi import Substrate
from pyphi import System
from pyphi.resolve_ties import congruent_distinction_readings
from test.conftest import IIT_4_CONFIG


@dataclass(frozen=True)
class FakeMice:
    """A cause or effect with a chosen state and chosen congruent states."""

    label: str
    state: tuple[int, ...]
    purview: tuple[int, ...]
    congruent_states: frozenset[tuple[int, ...]]
    state_ties: tuple[FakeMice, ...] = ()

    def is_congruent(self, other: FakeMice) -> bool:
        return other.state in self.congruent_states


def test_duplicate_states_do_not_count_as_alternative_readings():
    """The two-unit parity system has one congruent reading of its whole."""
    with IIT_4_CONFIG:
        system = System(Substrate([[0, 0], [1, 1], [1, 1], [0, 0]]), (0, 0))
        ces = system.ces()

    (distinction,) = ces.distinctions
    assert distinction.mechanism == (0, 1)
    assert ces.distinctions.resolution_method == "unique"
    assert ces.big_phi == 2.0


def test_congruent_readings_visit_each_tied_state_once(monkeypatch):
    """Even parity has eight tied causes, one congruent with the given state."""
    table = [[x.bit_count() % 2] * 4 for x in range(16)]
    with IIT_4_CONFIG:
        cause = System(Substrate(table), (0,) * 4).mic((0,))

    # A tied state can itself become the representative after Composition.
    # Its peers and the original purview can wrap the same RIA separately.
    states = cause.state_ties[-1].state_ties
    assert len(states) == 8
    expected = states[-1]
    expanded = []
    original = type(cause).state_ties

    def track(reading):
        expanded.append(reading)
        return original.__get__(reading)

    monkeypatch.setattr(type(cause), "state_ties", property(track))
    readings = congruent_distinction_readings(
        states, cause.purview_ties, expected.specified_state
    )
    assert len(readings) == 1 and readings[0] is expected
    assert len(expanded) <= len(cause.purview_ties)


def test_congruent_readings_filters_state_ties():
    """State ties within a purview: only the congruent reading survives."""
    system_state = FakeMice(
        label="s'", state=(0, 1), purview=(0, 1), congruent_states=frozenset()
    )
    state_ties = [
        FakeMice(
            label="a",
            state=(1, 0),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
        FakeMice(
            label="b",
            state=(0, 1),
            purview=(0, 1),
            congruent_states=frozenset({(0, 1)}),
        ),
    ]
    readings = congruent_distinction_readings(
        state_ties=state_ties,
        purview_ties=None,
        system_state_spec=system_state,
    )
    assert readings == [state_ties[1]]


def test_congruent_readings_unions_purview_ties_and_their_state_ties():
    """Cross-purview ties contribute every congruent reading — including
    each tied purview's own state ties — exactly once. Selection among
    them is the joint Φ-maximization in Distinctions.resolve_congruence,
    not a per-reading heuristic."""
    system_state = FakeMice(
        label="s'", state=(1, 1), purview=(0, 1, 2), congruent_states=frozenset()
    )
    small = FakeMice(
        label="small", state=(1,), purview=(0,), congruent_states=frozenset({(1, 1)})
    )
    incongruent = FakeMice(
        label="incongruent", state=(0, 1), purview=(0, 1), congruent_states=frozenset()
    )
    large = FakeMice(
        label="large",
        state=(1, 1, 0),
        purview=(0, 1, 2),
        congruent_states=frozenset({(1, 1)}),
    )
    peer = FakeMice(
        label="peer",
        state=(0, 0, 0),
        purview=large.purview,
        congruent_states=frozenset(),
        state_ties=(large,),
    )
    readings = congruent_distinction_readings(
        state_ties=[small],
        purview_ties=[small, incongruent, peer],
        system_state_spec=system_state,
    )
    assert readings == [small, large]


def test_congruent_readings_empty_when_none_congruent():
    """No congruent reading in either tie set: the distinction is excluded."""
    system_state = FakeMice(
        label="s'", state=(1, 0), purview=(0, 1), congruent_states=frozenset()
    )
    state_ties = [
        FakeMice(
            label="incongruent",
            state=(0, 1),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
    ]
    purview_ties = [
        FakeMice(
            label="also_incongruent",
            state=(1, 1),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
    ]
    assert (
        congruent_distinction_readings(
            state_ties=state_ties,
            purview_ties=purview_ties,
            system_state_spec=system_state,
        )
        == []
    )
