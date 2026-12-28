import pickle

import numpy as np
import pytest

import pyphi
from pyphi import AxisScope
from pyphi import CESScope
from pyphi import Direction
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.labels import UnitLabels
from pyphi.labels import label_with_state


@pytest.fixture
def nl():
    return UnitLabels(("A", "B", "C"), (0, 1, 2))


def test_defaults():
    nd = UnitLabels(None, (0, 1, 2))
    assert nd.labels == ("u0", "u1", "u2")


def test_labels_from_a_numpy_array_are_ordinary_strings():
    labels = UnitLabels(np.array(["A", "B"]), (0, 1))
    assert [type(label) for label in labels] == [str, str]
    assert repr(labels) == "UnitLabels(('A', 'B'))"
    assert serialize.loads(serialize.dumps(labels)) == labels


@pytest.mark.parametrize("name", ["labels", "unit_indices"])
def test_labels_cannot_be_reassigned(nl, name):
    """Units are looked up by the labels that the object was created with."""
    with pytest.raises(AttributeError):
        setattr(nl, name, ("X", "Y", "Z"))


def test_coerce_to_indices(nl):
    assert nl.coerce_to_indices(("B", "A")) == (0, 1)
    assert nl.coerce_to_indices((0, 2, 1)) == (0, 1, 2)
    assert nl.coerce_to_indices(()) == ()

    with pytest.raises(ValueError):
        nl.coerce_to_indices((0, "A"))


def test_coerce_to_labels(nl):
    assert nl.coerce_to_labels((0, 1)) == ("A", "B")
    assert nl.coerce_to_labels(("A", "B", "C")) == ("A", "B", "C")
    assert nl.coerce_to_labels(()) == ()
    assert nl.index2label(2) == "C"

    with pytest.raises(ValueError, match="more than once"):
        nl.coerce_to_labels((0, "A"))
    with pytest.raises(ValueError, match="unknown unit labels"):
        nl.coerce_to_labels(("D",))
    for query in (nl.index2label, lambda index: nl.coerce_to_labels((index,))):
        with pytest.raises(ValueError, match="unit index 3 out of range for units"):
            query(3)


def test_iterable(nl):
    assert list(nl) == ["A", "B", "C"]


def test_len(nl):
    assert len(nl) == 3


def test_contains(nl):
    assert "B" in nl
    assert "D" not in nl
    # Non-strings (including unhashable objects) return False without TypeError.
    assert 0 not in nl
    assert ["A"] not in nl


def test_duplicate_node_indices_rejected():
    with pytest.raises(ValueError, match="unique"):
        UnitLabels(("A", "B"), (0, 0))


def test_labels_that_differ_only_in_case_are_refused():
    """``"a"`` would be the unit A in state 0, or the unit a."""
    with pytest.raises(ValueError, match="differ in more than their case"):
        UnitLabels(("a", "B", "A"), (0, 1, 2))


def test_the_hash_is_kept_but_not_sent_to_other_processes(nl):
    """Python's hash of a string differs between processes."""
    assert hash(nl) == vars(nl)["_hash"] == hash(UnitLabels("ABC", (0, 1, 2)))
    copy = pickle.loads(pickle.dumps(nl))
    assert copy == nl
    assert "_hash" not in vars(copy)


def test_instantiation_from_other_node_labels_object(nl):
    copied = UnitLabels(nl, (0, 1, 2))
    assert copied == nl


def test_coerce_to_indices_rejects_out_of_range(nl):
    with pytest.raises(ValueError, match="out of range"):
        nl.coerce_to_indices((0, 7))
    with pytest.raises(ValueError, match="out of range"):
        nl.coerce_to_indices((-1,))


@pytest.mark.parametrize(
    ("nodes", "match"),
    [
        ((True, False), "boolean"),
        ((0.0, 1.0), "non-integer"),
        ([[0, 1]], "nested sequence"),
        (("A", 0), "more than once"),
    ],
)
def test_coerce_to_indices_names_what_is_wrong(nl, nodes, match):
    with pytest.raises(ValueError, match=match):
        nl.coerce_to_indices(nodes)


def test_mixed_units_resolve_in_sparse_label_frame():
    labels = UnitLabels(("X", "Y"), (3, 7))
    assert labels.coerce_to_indices((7, "X")) == (3, 7)
    assert labels.coerce_to_labels((7, "X")) == ("Y", "X")
    assert labels.coerce_to_labels(None) == ("X", "Y")
    with pytest.raises(ValueError, match="out of range"):
        labels.coerce_to_indices((0,))


@pytest.mark.parametrize("label", ["7", "神", "+"])
def test_labels_without_letter_case_still_show_the_state(label):
    shown = [label_with_state(label, state) for state in (0, 1, 2)]
    assert shown == [f"{label}₀", f"{label}₁", f"{label}₂"]


def test_labels_with_letters_show_states_0_and_1_by_case():
    assert [label_with_state("V1", state) for state in (0, 1, 2)] == ["v1", "V1", "V1₂"]


def test_a_set_of_units_is_written_without_ambiguity():
    """Single letters are joined; a comma separates longer labels and numbers."""
    letters = UnitLabels("ABC", (0, 1, 2))
    assert letters.label_string((0, 2)) == "AC"
    assert letters.label_string((0, 2), (0, 1)) == "aC"
    # {1, 12} and {11, 2} would both be 112.
    numbers = UnitLabels(("1", "2", "11", "12"), (0, 1, 2, 3))
    assert numbers.label_string((0, 3)) == "1,12"
    assert numbers.label_string((1, 2)) == "2,11"
    names = UnitLabels(("A", "V1", "MT"), (0, 1, 2))
    assert names.label_string(None) == "A,V1,MT"
    assert names.label_string(("MT", "A"), (0, 1)) == "mt,A"
    assert names.label_string(()) == "∅"


def test_the_label_separator_can_be_chosen():
    labels = UnitLabels(("A", "V1"), (0, 1))
    with config.override(label_separator="·"):
        assert labels.label_string((0, 1)) == "A·V1"
    with config.override(label_separator=""):
        assert labels.label_string((0, 1)) == "AV1"
    assert labels.label_string((0, 1), sep=" ") == "A V1"


def test_indices_are_shown_if_they_are_not_the_positions():
    labels = UnitLabels(("A", "C"), (0, 2))
    assert repr(labels) == "UnitLabels(('A', 'C'), (0, 2))"
    assert eval(repr(labels)) == labels


# ---- The labels of systems and results ----

FIG1A_STATE = (0, 1, 1)


def of_units(*indices):
    """The labels that some units of the example network have."""
    return UnitLabels(["ABC"[i] for i in indices], indices)


@pytest.fixture(params=["iit3", "iit4_2023", "iit4_2026"])
def version(request):
    with config.override(**getattr(pyphi, request.param)):
        yield request.param


@pytest.mark.parametrize("units", [(0, 1), (0, 2), (1, 2)])
def test_a_result_has_the_labels_of_its_own_units(version, units):
    """``unit_labels`` has one label for each of the ``unit_indices`` next to it."""
    substrate = examples.iit4_2023_fig1a_substrate()
    analysis = pyphi.analyze(substrate, FIG1A_STATE, subset=units)
    distinctions = list(analysis.distinctions)
    assert distinctions
    sides = [d.mice(direction) for d in distinctions for direction in Direction.both()]
    results = [
        analysis.system,
        analysis.system.partition,
        analysis.system.apply_partition(None).partition,
        analysis.sia,
        analysis.sia.partition,
        analysis.ces,
        analysis.distinctions,
        *distinctions,
        *sides,
    ]
    if version != "iit3":
        results.append(analysis.ces.fold(distinctions[:1]))
        results += [side.specified_state for side in sides]
        if (state := analysis.sia.system_state) is not None:
            results += [state.cause, state.effect]
    assert [result.unit_labels for result in results] == [of_units(*units)] * len(
        results
    )


def test_a_complex_has_the_labels_of_its_own_units(version):
    complexes = examples.iit4_2023_fig1a_substrate().complexes(FIG1A_STATE)
    assert (0, 1) in {found.unit_indices for found in complexes}
    for found in complexes:
        assert (
            found.unit_labels == found.sia.unit_labels == of_units(*found.unit_indices)
        )


def test_a_transition_has_the_labels_of_its_own_units():
    substrate = examples.iit4_2023_fig1a_substrate()
    transition = pyphi.actual.Transition(
        substrate, FIG1A_STATE, (0, 0, 0), ("A",), ("C",)
    )
    account = pyphi.actual.account(transition)
    assert len(account) == 2
    results = [transition, transition.partition, pyphi.actual.sia(transition), *account]
    assert [result.unit_labels for result in results] == [of_units(0, 2)] * 5
    for mechanism, purview in ((("B",), ("C",)), (("A",), ("B",))):
        with pytest.raises(ValueError, match="B is not one of the EFFECT"):
            transition.repertoire(Direction.EFFECT, mechanism, purview)


def test_the_analysis_of_an_unconnected_transition_has_the_labels_of_its_units():
    copies_of_a_and_c = [(a, a, c) for a, _, c in pyphi.utils.all_states(3)]
    substrate = pyphi.Substrate(copies_of_a_and_c, unit_labels="ABC")
    transition = pyphi.actual.Transition(substrate, (1, 1, 1), (1, 1, 1), ("A",), ("C",))
    sia = pyphi.actual.sia(transition)
    assert sia.alpha == 0
    assert sia.unit_labels == of_units(0, 2)


def test_limits_can_name_a_unit_outside_the_system(version):
    """The same limits can then be used for several systems of a network."""
    substrate = examples.iit4_2023_fig1a_substrate()
    system = pyphi.System(substrate, FIG1A_STATE, subset=("A", "B"))
    scope = CESScope(mechanisms=AxisScope(within=("A", "C")))
    found = [
        system.distinctions(scope=scope),
        system.all_distinctions(scope=scope),
        system.ces(scope=scope).distinctions,
        pyphi.analyze(substrate, FIG1A_STATE, subset=("A", "B"), scope=scope).ces,
    ]
    assert [[d.mechanism for d in distinctions] for distinctions in found] == [
        [(0,)]
    ] * 4


def test_differences_name_the_units_of_both_systems():
    substrate = examples.iit4_2023_fig1a_substrate()
    with config.override(**pyphi.iit4_2023):
        first, second = (
            pyphi.analyze(substrate, FIG1A_STATE, subset=subset)
            for subset in ((0, 1), (1, 2))
        )
    assert first.diff(second).unit_labels == of_units(0, 1, 2)
    renamed = second.ces.relabel({1: 1, 2: 2}, UnitLabels("XY", (1, 2)))
    assert first.ces.diff(renamed).unit_labels is None  # unit 1 is B and X
    renamed = second.ces.relabel({1: 1, 2: 2}, UnitLabels("BA", (1, 2)))
    assert first.ces.diff(renamed).unit_labels is None  # units 0 and 2 are both A
