import copy
import pickle
import random

import pytest

import pyphi
from pyphi import config
from pyphi import examples
from pyphi import relations
from pyphi import serialize
from pyphi.formalism import iit3
from pyphi.models.distinction import Distinction
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


def test_null_relations_is_empty():
    """NullRelations has zero phi, zero relations, empty iteration."""
    from pyphi.relations import NullRelations

    nr = NullRelations()
    assert nr.sum_phi() == 0
    assert nr.num_relations() == 0
    assert list(nr) == []


def test_null_relations_serialize_round_trips():
    from pyphi.relations import NullRelations

    nr = NullRelations()
    encoded = serialize.loads(serialize.dumps(nr))
    assert isinstance(encoded, NullRelations)
    assert encoded.sum_phi() == 0


def test_null_relations_len_is_zero():
    """len(NullRelations()) returns 0, matching the sister classes' contract."""
    from pyphi.relations import NullRelations

    assert len(NullRelations()) == 0


@pytest.fixture(autouse=True)
def _pin_formalism():
    """Pin IIT 4.0 (2023) with concrete relations: the golden CES/relation
    files in this module are 2023-sourced and compared relation-by-relation,
    so the comparisons must not depend on the ambient default. (Under the
    2026 default, deterministic fixtures cap to φ_s = 0 and their
    congruence-resolved structures are empty.)"""
    with IIT_4_CONFIG, config.override(relation_computation="CONCRETE"):
        yield


NETWORKS = ["grid3", "basic", "xor", "rule110", "iit3_2014_fig4"]


@pytest.mark.parametrize("case_name", NETWORKS)
@config.override(
    parallel=False,
)
def test_all_relations(case_name):
    with open(f"test/data/relations/ces_{case_name}.json") as f:
        answer_ces = serialize.load(f)
    system = getattr(examples, f"{case_name}_system")()
    assert system.all_distinctions() == answer_ces

    with open(f"test/data/relations/relations_{case_name}.json") as f:
        answers = serialize.load(f)
    assert set(system.ces().relations) == set(answers)


@pytest.mark.parametrize("case_name", ["basic", "xor"])
@config.override(parallel=False)
def test_analytical_relations_sum_matches_concrete(case_name):
    """``AnalyticalRelations.sum_phi()`` equals the concrete relation-phi sum.

    The analytical sum (Albantakis et al. 2023, S3) yields the total relation
    small-phi without enumerating concrete relations, which the
    paper-reproduction suite relies on to obtain Phi for larger systems (e.g.
    IIT 4.0 Fig 6C, and feasibly 6D's ~1.5M relations). This guards that the two
    routes agree.
    """
    system = getattr(examples, f"{case_name}_system")()
    ces = system.ces()
    concrete_sum = sum(float(r.phi) for r in ces.relations)
    analytical_sum = float(relations.AnalyticalRelations(ces.distinctions).sum_phi())
    assert analytical_sum == pytest.approx(concrete_sum)


@config.override(parallel=False)
def test_analytical_relations_iteration_raises_guided_error():
    """Iterating or indexing ``AnalyticalRelations`` raises a ``TypeError`` that
    points to the enumerable alternatives, instead of a bare "not iterable"."""
    distinctions = examples.basic_system().ces().distinctions
    rels = relations.AnalyticalRelations(distinctions)

    for op in (lambda: list(rels), lambda: iter(rels), lambda: rels[0]):
        with pytest.raises(TypeError) as excinfo:
            op()
        message = str(excinfo.value)
        assert "strongest" in message
        assert "materialize" in message
        assert "CONCRETE" in message

    # The closed-form count still works — only enumeration is unavailable.
    assert isinstance(rels.num_relations(), int)


def test_analytical_relations_rejects_unsupported_kwargs():
    import pytest

    from pyphi.relations import analytical_relations

    with pytest.raises(TypeError, match="analytical relation computation"):
        analytical_relations((), max_degree=2)


def test_analytical_relations_have_no_len():
    """Analytical relations hold no relation objects (iteration raises), so
    they define no length at any scale; the count is ``num_relations()``.
    ``len()`` on a closed form would otherwise work at small sizes and raise
    at production sizes — a size-dependent API."""
    import pyphi
    from pyphi.conf import presets
    from pyphi.relations import AnalyticalRelations
    from pyphi.system import System

    with pyphi.config.override(
        **presets.by_name["IIT_4_0_2026"], progress_bars=False, parallel=False
    ):
        s = System(examples.basic_substrate(), (1, 0, 0), subset=None)
        ar = AnalyticalRelations(s.distinctions())
    assert isinstance(ar.num_relations(), int)
    with pytest.raises(TypeError, match="len"):
        len(ar)
    # Truthiness must not fall back to the missing __len__.
    assert bool(ar)


def test_relation_face_orders_by_phi():
    """max()/sorted() on faces follow φ, not frozenset subset comparison."""
    lo = relations.RelationFace(["a"], phi=0.1, distinctions=["A"])
    hi = relations.RelationFace(["b"], phi=0.9, distinctions=["B"])
    assert lo < hi
    assert hi > lo
    assert (hi < lo) is False
    assert max([lo, hi]) is hi
    assert max([hi, lo]) is hi
    # Equality and hashing remain set semantics.
    same = relations.RelationFace(["a"], phi=0.1, distinctions=["A"])
    assert lo == same
    assert hash(lo) == hash(same)
    assert lo != hi


@config.override(parallel=False)
def test_relation_face_pickle_and_copy_round_trip():
    """A copied face still knows its φ_r and the distinctions of its relation."""
    distinctions = examples.xor_system().ces().distinctions
    relation = relations.Relation(list(distinctions)[:2])
    for face in relation.faces:
        assert face.distinctions == relation
        for restore in (
            lambda x: pickle.loads(pickle.dumps(x)),
            copy.copy,
            copy.deepcopy,
        ):
            restored = restore(face)
            assert type(restored) is relations.RelationFace
            assert restored == face
            assert restored.phi == relation.phi
            assert restored.distinctions == relation
            assert restored.num_distinctions == 2
            # Its causes and effects are those of its distinctions.
            sides = {
                id(side) for d in restored.distinctions for side in (d.cause, d.effect)
            }
            assert {id(side) for side in restored} <= sides


@config.override(parallel=False)
def test_ces_pickles_after_materializing_faces():
    """Materializing relation faces (repr() or num_faces() does this) must not
    make a Relation or its containing CES unpicklable."""
    ces = pyphi.analyze(examples.basic_substrate(), (1, 0, 0), compute="ces")

    rel = next(iter(ces.relations))
    repr(rel)  # materializes the faces, phi, and purview cached properties
    assert "faces" in rel.__dict__
    restored_rel = pickle.loads(pickle.dumps(rel))
    assert restored_rel == rel
    assert restored_rel.phi == rel.phi
    assert {f.phi for f in restored_rel.faces} == {f.phi for f in rel.faces}
    assert copy.deepcopy(rel) == rel

    ces.relations.num_faces()  # materializes faces on every relation
    assert pickle.loads(pickle.dumps(ces)) == ces
    assert copy.deepcopy(ces) == ces


def test_null_relations_value_equality():
    """All NullRelations instances compare equal with a consistent hash."""
    a, b = relations.NullRelations(), relations.NullRelations()
    assert a == b
    assert (a != b) is False
    assert hash(a) == hash(b)
    # Other types are not equal to NullRelations.
    assert a != relations.ConcreteRelations()


@config.override(parallel=False)
def test_iit3_ces_equality_and_save_load_round_trip(tmp_path):
    """Two identical IIT 3.0 structures compare equal, and a save/load
    round-trip compares equal to the original (both contain NullRelations,
    which previously compared by identity)."""
    from pyphi.system import System

    substrate = examples.basic_substrate()
    with IIT_3_CONFIG:
        ces1 = iit3.ces(System(substrate, (1, 0, 0), subset=substrate.unit_indices))
        ces2 = iit3.ces(System(substrate, (1, 0, 0), subset=substrate.unit_indices))
        assert ces1 == ces2
        assert hash(ces1) == hash(ces2)

        path = tmp_path / "ces.json"
        ces1.save(str(path))
        loaded = type(ces1).load(str(path))
        assert ces1 == loaded
        assert hash(ces1) == hash(loaded)


def test_relation_orders_by_phi():
    """max()/sorted() on relations follow φ, not frozenset subset comparison."""
    lo = relations.Relation(["a"])
    hi = relations.Relation(["b"])
    # Seed the cached phi property; ordering must read it.
    lo.__dict__["phi"] = 0.1
    hi.__dict__["phi"] = 0.9
    assert lo < hi
    assert hi > lo
    assert max([lo, hi]) is hi
    assert max([hi, lo]) is hi
    # Equality and hashing remain set semantics.
    assert lo == relations.Relation(["a"])
    assert lo != hi


def test_empty_relation_and_face_and_null_share_totals():
    empty_face = relations.RelationFace((), phi=0.0, distinctions=())
    assert empty_face.overlap == set()
    assert empty_face.congruent_overlap == set()
    assert not bool(empty_face)

    empty_rel = relations.Relation(())
    assert empty_rel.purview == frozenset()
    assert empty_rel.phi == 0.0
    assert not bool(empty_rel)

    nr = relations.NullRelations()
    assert nr._share_totals([(0,), (1,)]) == ({(0,): 0, (1,): 0}, 1)
    assert nr._sum_shares([(0,), (1,)]) == 0.0


def test_comparing_relations_compares_each_distinction_once(monkeypatch):
    """Comparing two distinctions compares their repertoires, which takes long
    if it is repeated for each relation that they are part of."""
    first, second = (examples.grid3_system().ces() for _ in range(2))
    compared = []
    distinctions_equal = Distinction.__eq__

    def count(a, b):
        compared.append((a, b))
        return distinctions_equal(a, b)

    monkeypatch.setattr(Distinction, "__eq__", count)
    assert first.relations == second.relations
    assert len(compared) <= len(first.distinctions) < len(first.relations)


def test_relations_are_equal_as_sets():
    first, second = (
        sorted(
            examples.grid3_system().ces().relations, key=lambda r: sorted(r.mechanisms)
        )
        for _ in range(2)
    )
    rng = random.Random(0)
    answers = set()
    for size in range(1, 8):
        positions = rng.sample(range(len(first)), size)
        others = [positions[::-1], positions[1:], [*positions[1:], 0]]
        for chosen in others:
            a = relations.ConcreteRelations(first[i] for i in positions)
            b = relations.ConcreteRelations(second[i] for i in chosen)
            equal = set(positions) == set(chosen)
            assert (a == b) is equal
            assert (a != b) is not equal
            assert not equal or hash(a) == hash(b)
            answers.add(equal)
    assert answers == {True, False}


def test_self_relations_are_the_same_for_every_representation():
    sub = examples.basic_substrate()
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        ces = pyphi.analyze(sub, (0, 0, 0)).ces
        ar = ces.relations
        cr = ar.materialize()
        nr = relations.NullRelations()
        assert len(cr.self_relations) == 3
        assert cr.self_relations == tuple(
            sorted(ar.self_relations, key=lambda r: tuple(next(iter(r)).mechanism))
        )
        assert nr.self_relations == ()


def test_filter_keeps_the_relations_that_meet_a_condition():
    with IIT_4_CONFIG, config.override(relation_computation="CONCRETE"):
        found = pyphi.analyze(examples.basic_substrate(), (0, 0, 0)).relations
    pairs = found.filter(lambda r: len(r) == 2)
    assert set(pairs) == {r for r in found if len(r) == 2}
    assert 0 < len(pairs) < len(found)
