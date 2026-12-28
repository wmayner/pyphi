import numpy as np
import pytest

from pyphi import config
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


def test_node_labels_hash_is_cached(nl):
    assert nl._hash is None
    h = hash(nl)
    assert nl._hash == h
    assert hash(nl) == h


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
