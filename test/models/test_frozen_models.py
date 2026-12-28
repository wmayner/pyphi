"""Result models are immutable.

Assigning to or deleting an attribute of a partition, a distinction, a relation, a
collection of these, a state specification or a cause-effect structure raises
``dataclasses.FrozenInstanceError`` (an ``AttributeError``), while copying,
pickling and ``dataclasses.replace`` keep working.
"""

import copy
import dataclasses
import pickle

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.direction import Direction
from pyphi.labels import UnitLabels
from pyphi.models import partitions as P
from pyphi.models.frozen import Frozen
from pyphi.models.frozen import set_fields
from test.conftest import IIT_4_CONFIG

_CUT = np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])


def _joint_bipartition():
    return P.JointBipartition(P.Part((0,), (1,)), P.Part((1,), (0,)))


# Each entry: a constructor, and the names of the attributes it stores.
PARTITIONS = {
    "NullCut": (lambda: P.NullCut((0, 1, 2)), ("_indices", "unit_labels")),
    "DirectedBipartition": (
        lambda: P.DirectedBipartition(Direction.CAUSE, (0,), (1, 2)),
        ("direction", "from_units", "to_units", "unit_labels"),
    ),
    "DirectedJointPartition": (
        lambda: P.DirectedJointPartition(Direction.EFFECT, _joint_bipartition()),
        ("direction", "partition", "unit_labels"),
    ),
    "EdgeCut": (
        lambda: P.EdgeCut((0, 1, 2), _CUT),
        ("unit_indices", "_cut_matrix", "unit_labels"),
    ),
    "TotalCut": (
        lambda: P.TotalCut((0, 1)),
        ("unit_indices", "_cut_matrix", "unit_labels"),
    ),
    "DirectedSetPartition": (
        lambda: P.DirectedSetPartition((0, 1, 2), _CUT, [[0], [1, 2]]),
        ("unit_indices", "_cut_matrix", "set_partition", "parts", "unit_labels"),
    ),
    "Part": (lambda: P.Part((0,), (1,)), ("mechanism", "purview", "unit_labels")),
    "JointPartition": (
        lambda: P.JointPartition(P.Part((0, 1), (2,)), P.Part((2,), (0, 1))),
        ("parts", "unit_labels"),
    ),
    "JointBipartition": (_joint_bipartition, ("parts", "unit_labels")),
    "JointTripartition": (
        lambda: P.JointTripartition(
            P.Part((0,), (1,)), P.Part((1,), (2,)), P.Part((2,), (0,))
        ),
        ("parts", "unit_labels"),
    ),
}


@pytest.fixture(scope="module")
def analysis():
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        return pyphi.analyze(examples.basic_substrate(), (0, 0, 0))


@pytest.mark.parametrize("name", sorted(PARTITIONS))
def test_partition_attributes_cannot_be_assigned_or_deleted(name):
    build, attributes = PARTITIONS[name]
    partition = build()
    before = hash(partition)
    for attribute in attributes:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(partition, attribute, getattr(partition, attribute))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(partition, attribute)
    with pytest.raises(dataclasses.FrozenInstanceError):
        partition.not_an_attribute = 1
    assert hash(partition) == before
    assert partition == build()


def test_frozen_error_is_an_attribute_error():
    # ``FrozenInstanceError`` subclasses ``AttributeError``, so code that
    # catches either sees the refusal.
    with pytest.raises(AttributeError):
        P.NullCut((0, 1)).unit_labels = None


@pytest.mark.parametrize("name", sorted(PARTITIONS))
def test_partition_survives_copy_and_pickle(name):
    build, _ = PARTITIONS[name]
    partition = build()
    for duplicate in (
        copy.copy(partition),
        copy.deepcopy(partition),
        pickle.loads(pickle.dumps(partition)),
    ):
        assert duplicate == partition
        assert hash(duplicate) == hash(partition)
        with pytest.raises(dataclasses.FrozenInstanceError):
            duplicate.unit_labels = None


@pytest.mark.parametrize("name", ["EdgeCut", "TotalCut", "DirectedSetPartition"])
def test_cut_matrix_is_read_only(name):
    build, _ = PARTITIONS[name]
    partition = build()
    for cut in (
        partition,
        pickle.loads(pickle.dumps(partition)),
        copy.deepcopy(partition),
    ):
        assert cut._cut_matrix.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            cut._cut_matrix[0, 0] = 1


def test_edge_cut_does_not_alias_the_matrix_it_was_given():
    matrix = _CUT.copy()
    cut = P.EdgeCut((0, 1, 2), matrix)
    before = hash(cut)
    matrix[1, 0] = 1
    assert hash(cut) == before
    assert cut == P.EdgeCut((0, 1, 2), _CUT)
    # The caller's array stays writeable.
    assert matrix.flags.writeable


def test_embedded_cut_matrix_is_a_fresh_array():
    cut = P.EdgeCut((0, 1, 2), _CUT)
    embedded = cut.cut_matrix(3)
    embedded[:] = 0
    assert np.array_equal(cut.cut_matrix(3), _CUT)


def test_directed_set_partition_blocks_are_tuples():
    partition = P.DirectedSetPartition((0, 1, 2), _CUT, [[0], [1, 2]])
    assert partition.set_partition == ((0,), (1, 2))
    assert partition.parts == ((0,), (1, 2))


def test_joint_partition_lazy_views_still_compute():
    partition = P.JointPartition(P.Part((0, 1), (2,)), P.Part((2,), (0, 1)))
    assert partition.mechanism == (0, 1, 2)
    assert partition.purview == (0, 1, 2)
    # A second read returns the same stored value.
    assert partition.mechanism is partition.mechanism


def test_joint_partition_subclasses_do_not_duplicate_slots():
    assert P.JointBipartition.__slots__ == ()
    assert P.JointTripartition.__slots__ == ()
    for slot in P.JointPartition.__slots__:
        assert getattr(P.JointBipartition, slot) is getattr(P.JointPartition, slot)
        assert getattr(P.JointTripartition, slot) is getattr(P.JointPartition, slot)
    jb = P.JointBipartition(P.Part((0,), (1,)), P.Part((1,), (0,)))
    jt = P.JointTripartition(P.Part((0,), (1,)), P.Part((1,), ()), P.Part((), (0,)))
    assert jb.mechanism == (0, 1)
    assert jt.purview == (0, 1)


def test_fast_methods_agree_with_the_general_ones():
    zero = P.EdgeCut((0, 1, 2), np.zeros((3, 3), dtype=int))
    assert zero.num_connections_cut() == 0

    # Contiguous and non-contiguous EdgeCut fast paths agree with _PartitionBase
    cm = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=int)
    for indices in ((0, 1, 2), (1, 3, 5)):
        ec = P.EdgeCut(indices, cm)
        assert ec.num_connections_cut() == len(ec.removed_edges()) == 3
        assert ec.lex_key() == P._PartitionBase.lex_key(ec)
        assert hash(ec) == hash(pickle.loads(pickle.dumps(ec)))
        for a in ((), (indices[0],), (indices[0], indices[2]), (9,)):
            for b in ((), (indices[1],), (indices[1], indices[2]), (9,)):
                assert ec.cuts_connections(a, b) == (
                    bool(a and b) and P._PartitionBase.cuts_connections(ec, a, b)
                )

    # NullCut, TotalCut, DirectedBipartition, JointPartition fast paths
    null_empty = P.NullCut(())
    assert null_empty.cuts_connections((), ()) is False
    assert P._PartitionBase.cuts_connections(null_empty, (), ()) is False
    assert null_empty.num_connections_cut() == 0

    tc = P.TotalCut((0, 2))
    assert tc.num_connections_cut() == len(tc.removed_edges()) == 4
    assert tc.cuts_connections((0,), (2,)) is True
    assert tc.cuts_connections((0,), (0,)) is True
    assert tc.cuts_connections((0,), (1,)) is False
    assert hash(tc) == hash(pickle.loads(pickle.dumps(tc)))

    db = P.DirectedBipartition(pyphi.Direction.EFFECT, (0, 1), (1, 2))
    assert db.num_connections_cut() == len(db.removed_edges()) == 4
    assert db.cuts_connections((0,), (2,)) is True
    assert db.cuts_connections((2,), (0,)) is False
    assert db.cuts_connections((), (2,)) is False

    jb = P.JointBipartition(P.Part((0, 1), (0,)), P.Part((2,), (1, 2)))
    assert jb.num_connections_cut() == len(jb.removed_edges())
    # Degenerate overlapping-mechanism JointPartition falls back safely
    overlap = P.JointPartition(P.Part((0, 1), (0,)), P.Part((1, 2), (1, 2)))
    assert overlap.num_connections_cut() == len(overlap.removed_edges())


def test_distinction_is_frozen(analysis):
    distinction = analysis.ces.distinctions[0]
    before = hash(distinction)
    for attribute in ("mechanism", "cause", "effect"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(distinction, attribute, getattr(distinction, attribute))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(distinction, attribute)
    with pytest.raises(dataclasses.FrozenInstanceError):
        distinction.not_an_attribute = 1
    assert hash(distinction) == before


def test_distinction_survives_copy_and_pickle(analysis):
    distinction = analysis.ces.distinctions[0]
    for duplicate in (
        copy.deepcopy(distinction),
        pickle.loads(pickle.dumps(distinction)),
    ):
        assert duplicate == distinction
        assert hash(duplicate) == hash(distinction)
        with pytest.raises(dataclasses.FrozenInstanceError):
            duplicate.mechanism = (0,)


def test_distinction_derived_values_still_compute(analysis):
    distinction = analysis.ces.distinctions[0]
    assert distinction.phi == min(distinction.cause.phi, distinction.effect.phi)
    assert distinction.to_dict()["mechanism"] == distinction.mechanism


def test_analysis_of_a_mechanism_is_frozen(analysis):
    ria = analysis.ces.distinctions[0].cause
    before = hash(ria)
    for field in dataclasses.fields(ria):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(ria, field.name, getattr(ria, field.name))
    with pytest.raises(dataclasses.FrozenInstanceError):
        ria.not_an_attribute = 1
    for array in (ria.repertoire, ria.partitioned_repertoire):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    assert hash(ria) == before
    for duplicate in (copy.deepcopy(ria), pickle.loads(pickle.dumps(ria))):
        assert duplicate == ria
        assert hash(duplicate) == before


@pytest.mark.parametrize(
    "duplicate",
    [
        copy.deepcopy,
        *(
            lambda result, protocol=protocol: pickle.loads(
                pickle.dumps(result, protocol)
            )
            for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1)
        ),
    ],
)
def test_arrays_of_a_copy_are_read_only(analysis, duplicate):
    ria = duplicate(analysis.ces).distinctions[0].cause
    spec = duplicate(_specification(analysis))
    for array in (
        ria.repertoire,
        ria.partitioned_repertoire,
        ria.specified_state.repertoire,
        spec.repertoire,
        spec.unconstrained_repertoire,
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0


def test_analysis_of_a_mechanism_does_not_share_the_array_it_is_given(analysis):
    given = np.array([0.4, 0.6])
    ria = dataclasses.replace(analysis.ces.distinctions[0].cause, repertoire=given)
    given[0] = 1.0
    assert ria.repertoire.tolist() == [0.4, 0.6]


def test_dictionary_of_an_analysis_has_its_fields_and_labels(analysis):
    ria = analysis.ces.distinctions[0].cause
    names = {f.name for f in dataclasses.fields(ria) if not f.name.startswith("_")}
    dictionary = ria.to_dict()
    assert set(dictionary) == names | {"mechanism_label", "purview_label"}
    assert dictionary["phi"] == ria.phi
    assert dictionary["purview_label"] == ria.purview_label
    assert dictionary["specified_state"] == ria.specified_state.to_dict()


def _specification(analysis):
    return analysis.sia.system_state.cause


def test_state_specification_is_frozen(analysis):
    spec = _specification(analysis)
    before = hash(spec)
    for attribute in (
        "direction",
        "purview",
        "state",
        "intrinsic_specification",
        "repertoire",
        "unconstrained_repertoire",
        "unit_labels",
        "_ties",
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(spec, attribute, getattr(spec, attribute))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(spec, attribute)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.not_an_attribute = 1
    assert hash(spec) == before


def test_tied_states_get_labels_together_and_keep_those_they_have(analysis):
    spec, tied = (
        dataclasses.replace(_specification(analysis), unit_labels=None) for _ in range(2)
    )
    spec.set_ties((spec, tied))
    labels = UnitLabels(("A", "B", "C"), (0, 1, 2))
    spec.set_unit_labels(labels)
    assert spec.unit_labels is tied.unit_labels is labels
    spec.set_unit_labels(UnitLabels(("X", "Y", "Z"), (0, 1, 2)))
    assert spec.unit_labels is tied.unit_labels is labels


def test_state_specification_labels_do_not_affect_value(analysis):
    spec = _specification(analysis)
    bare = dataclasses.replace(spec, unit_labels=None)
    assert bare == spec
    assert hash(bare) == hash(spec)


def test_state_specification_replace_and_copy(analysis):
    spec = _specification(analysis)
    flipped = tuple(1 - s for s in spec.state)
    changed = dataclasses.replace(spec, state=flipped)
    assert changed.state == flipped
    assert spec.state != flipped
    assert changed != spec
    for duplicate in (copy.deepcopy(spec), pickle.loads(pickle.dumps(spec))):
        assert duplicate == spec
        assert hash(duplicate) == hash(spec)
        with pytest.raises(dataclasses.FrozenInstanceError):
            duplicate.state = flipped


def test_state_specification_coerces_intrinsic_specification_to_float(analysis):
    spec = dataclasses.replace(_specification(analysis), intrinsic_specification=1)
    assert isinstance(spec.intrinsic_specification, float)


def test_system_state_specification_is_frozen(analysis):
    system_state = analysis.sia.system_state
    with pytest.raises(dataclasses.FrozenInstanceError):
        system_state.cause = system_state.effect
    with pytest.raises(dataclasses.FrozenInstanceError):
        del system_state.effect


def test_cause_effect_structure_is_frozen(analysis):
    ces = analysis.ces
    for attribute in ("sia", "distinctions", "relations"):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(ces, attribute, getattr(ces, attribute))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(ces, attribute)


# Module-level so that they can be pickled.
class _Point(Frozen):
    def __init__(self, x, y):
        set_fields(self, x=x, y=y)


class _SlottedPoint(Frozen):
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        set_fields(self, x=x, y=y)


# How to get each object from a structure, and one of its attributes.
MEMBERS = {
    "ResolvedDistinctions": (lambda ces: ces.distinctions, "composition"),
    "AnalyticalRelations": (lambda ces: ces.relations, "distinctions"),
    "AnalyticalFoldRelations": (
        lambda ces: ces.fold(ces.distinctions[:1]).relations,
        "distinctions",
    ),
    "ConcreteRelations": (lambda ces: ces.relations.materialize(), "self_relations"),
    "Relation": (lambda ces: next(ces.relations.strongest(1)), "phi"),
    "RelationFace": (
        lambda ces: next(iter(next(ces.relations.strongest(1)).faces)),
        "distinctions",
    ),
    "RelationSample": (lambda ces: ces.relations.sample(5, seed=0), "relations"),
}


@pytest.mark.parametrize("name", MEMBERS)
def test_members_of_a_structure_are_frozen(analysis, name):
    get, attribute = MEMBERS[name]
    member = get(analysis.ces)
    assert type(member).__name__ == name
    value = getattr(member, attribute)
    for x in (
        member,
        copy.copy(member),
        copy.deepcopy(member),
        pickle.loads(pickle.dumps(member)),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(x, attribute, None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(x, attribute)
        with pytest.raises(dataclasses.FrozenInstanceError):
            x.not_an_attribute = 1
        assert getattr(x, attribute) == value


@pytest.mark.parametrize("cls", [_Point, _SlottedPoint])
def test_frozen_mixin_and_set_fields(cls):
    for point in (cls(1, 2),):
        with pytest.raises(dataclasses.FrozenInstanceError, match="'x'"):
            point.x = 3
        with pytest.raises(dataclasses.FrozenInstanceError, match="'y'"):
            del point.y
        restored = pickle.loads(pickle.dumps(point))
        assert (restored.x, restored.y) == (1, 2)
        duplicate = copy.deepcopy(point)
        assert (duplicate.x, duplicate.y) == (1, 2)
