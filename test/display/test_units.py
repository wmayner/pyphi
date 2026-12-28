"""How the cards of results write units and states."""

import re

import pytest

import pyphi
from pyphi import actual
from pyphi import examples

# Units with names of several letters, as in the visual system.
LABELS = ("Ret", "V1", "MT")


@pytest.fixture(scope="module")
def substrate():
    example = examples.iit4_2023_fig1a_substrate()
    return pyphi.Substrate(example.joint_tpm(), cm=example.cm, unit_labels=LABELS)


@pytest.fixture(scope="module")
def cards(substrate):
    """The cards of the results for one state, by name."""
    with pyphi.config.override(**pyphi.iit4_2023):
        analysis = pyphi.analyze(substrate, (0, 1, 1))
        distinction = analysis.ces.distinctions[(0, 1)]
        (relation,) = analysis.ces.relations.strongest(1)
        results = {
            "substrate": substrate,
            "system": pyphi.System(substrate, (0, 1, 1), subset=(1, 2)),
            "analysis": analysis,
            "sia": analysis.sia,
            "ces": analysis.ces,
            "distinction": distinction,
            "mice": distinction.effect,
            "specification": distinction.effect.specified_state,
            "partition": distinction.effect.partition,
            "explanation": distinction.effect.explain(),
            "relation": relation,
            "face": next(iter(relation.faces)),
            "relations": analysis.ces.relations.materialize(),
            "complex": substrate.maximal_complex((0, 1, 1)),
        }
        return {name: repr(result) for name, result in results.items()}


def _value(card, label):
    """The value in the first row of a card that has this label."""
    (line, *_) = [line for line in card.splitlines() if line.startswith(f"│ {label} ")]
    return line.removeprefix(f"│ {label} ").removesuffix("│").strip()


def test_every_card_writes_units_in_the_same_way(cards):
    assert _value(cards["substrate"], "Units") == "Ret,V1,MT"
    assert _value(cards["system"], "Units") == "V1,MT"
    assert _value(cards["system"], "Background units") == "Ret"
    assert _value(cards["analysis"], "Units") == "Ret,V1,MT"
    assert _value(cards["sia"], "System") == "Ret,V1,MT"
    assert _value(cards["complex"], "Units") == "MT"
    # With the state of each unit: Ret is OFF, V1 is ON.
    for name in ("distinction", "mice"):
        assert _value(cards[name], "Mechanism") == "ret,V1"
    for name in ("mice", "specification", "explanation"):
        assert _value(cards[name], "Purview") == "RET,v1"
    for name in ("relation", "face"):
        assert _value(cards[name], "Purview") == "v1"
    assert "ret,V1   " in cards["analysis"]
    assert "ret,V1   " in cards["ces"]
    # Several sets of units, as in a partition or a relation.
    assert "│ ret,V1 | V1,MT " in cards["relations"]
    assert "2 parts: Ret,V1 | MT; cut MT→Ret, MT→V1" in cards["analysis"]
    assert "2 parts: Ret,V1 | MT; cut MT→Ret, MT→V1" in cards["sia"]
    assert "Ret/V1 × V1/Ret × ∅/∅" in cards["partition"]
    for card in cards.values():
        assert "[" not in card
        assert not re.search(r"(?i)retv1|v1mt|retmt", card)


def test_every_card_writes_states_as_tuples(cards):
    assert _value(cards["system"], "State") == "(1, 1)"
    assert _value(cards["system"], "Background state") == "(0,)"
    assert _value(cards["analysis"], "Current state") == "(0, 1, 1)"
    assert _value(cards["specification"], "Specified state") == "(1, 0)"
    # The rows of a transition probability matrix.
    assert "│ (0, 0, 0) " in cards["substrate"]


def test_cards_of_actual_causation_write_units_in_the_same_way():
    transition = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), ("OR", "AND"), ("OR",)
    )
    assert repr(transition) == "Transition(OR,AND ━━▶ OR)"
    with pyphi.config.override(**pyphi.iit4_2023):
        link = transition.find_actual_cause(("OR",))
    assert _value(repr(link), "Mechanism") == "OR"
    assert _value(repr(link.ria), "Purview") == link.purview_label
