"""The faces of a relation, which the hypergraph view draws.

``Relation._faces`` searches the choices of cause, effect or both per relatum
depth-first and abandons a partial choice whose overlap is already empty.
These tests hold it to the exhaustive definition it replaces: every one of
the ``3**degree`` choices, kept when its causes and effects share a unit in a
common state.
"""

from itertools import product

import pytest

import pyphi
from pyphi import examples
from pyphi import relations as relations_module
from pyphi.direction import Direction
from pyphi.relations import RelationFace
from test.conftest import IIT_4_CONFIG

# Structures whose relation sets are small enough to enumerate in full, with
# relation degrees from 1 to 7.
ENUMERABLE = ("xor", "basic", "iit4_2023_fig1a", "grid3", "iit4_2023_fig7_inactivated")


def exhaustive_faces(relation):
    """The faces of ``relation`` by the exhaustive formula, in its order."""
    if relation.is_self_relation:
        direction_set = [Direction.BIDIRECTIONAL]
    else:
        direction_set = Direction.all()
    distinctions = list(relation)
    faces = []
    for directions in product(direction_set, repeat=len(relation)):
        mice = []
        for direction, distinction in zip(directions, distinctions, strict=True):
            if direction is Direction.BIDIRECTIONAL:
                mice.extend([distinction.cause, distinction.effect])
            else:
                mice.append(distinction.mice(direction))
        face = RelationFace(mice, phi=relation.phi, distinctions=relation)
        if face:
            faces.append(face)
    return faces


@pytest.fixture(scope="module", params=ENUMERABLE)
def all_relations(request):
    """Every relation of one example structure, as relation objects."""
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        ces = examples.EXAMPLES["system"][request.param]().ces()
        return list(ces.relations.materialize())


def test_faces_equal_the_exhaustive_formula(all_relations):
    assert all_relations
    for relation in all_relations:
        expected = exhaustive_faces(relation)
        found = list(relation._faces())
        # The same faces, in the same order, each carrying the relation's φ.
        assert [frozenset(face) for face in found] == [
            frozenset(face) for face in expected
        ]
        assert frozenset(found) == frozenset(expected)
        assert all(face.phi == relation.phi for face in found)
        assert relation.faces == frozenset(expected)
        assert relation.num_faces == len(expected)


def test_every_degree_from_one_to_seven_is_covered():
    """The fixtures reach self-relations and relations of high degree, so
    the equality above is not checked on low degrees alone."""
    degrees = set()
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        for name in ENUMERABLE:
            ces = examples.EXAMPLES["system"][name]().ces()
            degrees |= set(ces.relations.degree_spectrum())
    assert degrees >= set(range(1, 8))


def test_no_face_is_built_and_then_discarded(monkeypatch):
    """The search builds a face only for a choice that has one.

    The exhaustive enumeration builds ``3**degree`` candidates per relation
    and keeps the few with a nonempty overlap, which is what made every view
    of a large structure slow.
    """
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        ces = examples.iit4_2023_fig7_inactivated_system().ces()
        relations = list(ces.relations.materialize())
    built = 0

    class CountingFace(RelationFace):
        def __new__(cls, *args, **kwargs):
            nonlocal built
            built += 1
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(relations_module, "RelationFace", CountingFace)
    num_faces = sum(len(list(relation._faces())) for relation in relations)
    exhaustive = sum(
        1 if relation.is_self_relation else 3 ** len(relation) for relation in relations
    )
    assert built == num_faces
    # The exhaustive count is two orders of magnitude larger on this
    # structure, so the equality above cannot hold for an exhaustive search.
    assert exhaustive > 100 * num_faces


def test_a_relation_of_high_degree_has_its_faces_found():
    """A degree-13 relation, for which the exhaustive formula would build
    1,594,323 candidates, is searched directly."""
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        ces = examples.iit4_2023_fig7_system().ces()
        largest = max(ces.relations.maximal_relations(), key=len)
    assert len(largest) >= 13
    faces = list(largest._faces())
    assert len(faces) >= 1
    overlap = frozenset.intersection(*(frozenset(d.purview_union) for d in largest))
    for face in faces:
        # A face takes at least one of the cause and effect of every relatum,
        # and they all specify a unit of the relation's overlap in common.
        assert {relatum.mechanism for relatum in face} == set(largest.mechanisms)
        assert face.congruent_overlap
        assert face.congruent_overlap <= overlap
