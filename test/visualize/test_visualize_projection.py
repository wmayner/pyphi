"""The numbers and labels from which the views of a structure are drawn.

Relations are compared with an independent calculation that lists them from their
definition (``test/relations/oracle.py``).
"""

import random
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.formalism.iit4 import NullCauseEffectStructure
from pyphi.labels import UnitLabels
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relation
from pyphi.visualize import plot_ces
from pyphi.visualize import project_ces
from pyphi.visualize import projection as module
from pyphi.visualize.projection import InclusionOrder
from pyphi.visualize.projection import _inclusion_order
from test.conftest import IIT_3_CONFIG
from test.conftest import skip_if_no_emd_backend
from test.relations.oracle import Oracle
from test.relations.oracle import random_specs
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import faces_by_definition

# --- Which distinctions include which others --------------------------------


def test_inclusion_order_of_a_few_sets():
    order = _inclusion_order([frozenset(s) for s in ({0}, {1}, {0, 1}, {0, 1, 2})])
    # The whole directly includes only the pair, and the pair both points.
    assert order.covers == ((), (), (0, 1), (2,))
    assert order.rank == (0, 0, 1, 2)
    assert order.size == (1, 1, 2, 3)


def test_equal_sets_do_not_include_each_other():
    order = _inclusion_order([frozenset(s) for s in ({0, 1}, {0, 1}, {0})])
    assert order.covers == ((2,), (2,), ())
    assert order.rank == (1, 1, 0)


def test_inclusion_order_of_random_sets_is_that_of_the_definition():
    def by_definition(sets):
        n = range(len(sets))
        below = [{b for b in n if sets[b] < sets[a]} for a in n]
        covers = [below[a] - {c for b in below[a] for c in below[b]} for a in n]

        def rank(a):
            return max((1 + rank(b) for b in covers[a]), default=0)

        return InclusionOrder(
            covers=tuple(tuple(sorted(covered)) for covered in covers),
            rank=tuple(map(rank, n)),
            size=tuple(map(len, sets)),
        )

    assert _inclusion_order([]) == InclusionOrder((), (), ())
    rng = random.Random(123)
    for _ in range(20):
        units = range(rng.randint(3, 9))
        sets = [
            frozenset(unit for unit in units if rng.random() < 0.45)
            for _ in range(rng.randint(1, 34))
        ]
        assert _inclusion_order(sets) == by_definition(sets)


# --- Distinctions, causes and effects ----------------------------------------


def test_distinctions_causes_and_effects_of_xor():
    projection = project_ces(example_structure("xor"))
    nodes = projection.nodes
    assert [n.mechanism for n in nodes] == [(0, 1), (0, 2), (1, 2), (0, 1, 2)]
    assert [n.label for n in nodes] == ["ab", "ac", "bc", "abc"]
    assert [n.phi for n in nodes] == pytest.approx([0.5, 0.5, 0.5, 1.0])
    assert all(n.mechanism_state == (0,) * len(n.mechanism) for n in nodes)
    # The pairs do not include each other, and all three units include each pair.
    assert projection.inclusion("mechanism").covers == ((), (), (), (0, 1, 2))
    # The purviews of each distinction have all three units together.
    assert projection.inclusion("purview_union").covers == ((), (), (), ())
    assert not any(n.includes or n.included for n in nodes)
    with pytest.raises(ValueError, match="unknown order 'bogus'"):
        projection.inclusion("bogus")

    ends = projection.endpoints
    assert [e.id for e in ends] == list(range(8))
    assert [e.distinction_id for e in ends] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [e.direction for e in ends] == ["cause", "effect"] * 4
    assert [e.label for e in ends[::2]] == ["abc"] * 4
    assert [e.label for e in ends[1::2]] == ["c", "b", "a", "abc"]
    assert [e.purview for e in ends[1::2]] == [(2,), (1,), (0,), (0, 1, 2)]
    assert all(e.specified_state == (0,) * len(e.purview) for e in ends)
    # φ_d is the smaller of the two.
    assert [e.phi for e in (*ends[:2], *ends[6:])] == pytest.approx([0.5, 1, 1, 2])
    assert (nodes[0].cause_purview, nodes[0].effect_purview) == ((0, 1, 2), (2,))


def test_labels_can_be_replaced():
    labels = UnitLabels(("X", "Y", "Z"), (0, 1, 2))
    projection = project_ces(example_structure("xor"), unit_labels=labels)
    assert [n.label for n in projection.nodes] == ["xy", "xz", "yz", "xyz"]
    assert [e.label for e in projection.endpoints[1::2]] == ["z", "y", "x", "xyz"]


# --- Relations ---------------------------------------------------------------

SMALL_EXAMPLES = ("xor", "basic", "iit4_2023_fig1a", "grid3")


def _random_structure(seed):
    """A few random distinctions, with φ_d from 10⁻⁹ to 1 and some of them equal."""
    rng = random.Random(seed)
    phis = [10 ** rng.uniform(-9, 0) for _ in range(4)]
    specs = random_specs(
        rng,
        n=rng.randint(1, 6),
        n_units=rng.randint(2, 5),
        phis=lambda r: r.choice(phis),
    )
    return chosen_structure(specs)


@pytest.fixture(scope="module", params=[*SMALL_EXAMPLES, *range(12)])
def structure(request):
    if isinstance(request.param, int):
        return _random_structure(request.param)
    return example_structure(request.param)


def test_relations_and_their_faces_are_those_of_the_definition(structure):
    projection = project_ces(structure)
    expected = Oracle(structure.distinctions).relations
    assert len(projection.edges) == len(expected) == projection.num_relations
    for edge in projection.edges:
        relation = expected[frozenset(edge.relata)]
        assert edge.degree == len(edge.relata)
        assert edge.phi == pytest.approx(float(relation["phi"]), rel=1e-12)
        assert set(edge.overlap) == {unit for unit, _ in relation["purview"]}

    faces = {face.endpoints: face for face in projection.faces}
    expected = faces_by_definition(structure)
    assert len(projection.faces) == len(faces)
    assert faces.keys() == expected.keys()
    for members, face in faces.items():
        assert face.degree == len(members)
        assert face.phi == pytest.approx(expected[members], rel=1e-12)
        purviews = [set(projection.endpoints[i].purview) for i in members]
        assert set(face.overlap) == set.intersection(*purviews)


def test_sums_over_relations_are_those_of_the_definition(structure):
    projection = project_ces(structure)
    oracle = Oracle(structure.distinctions)
    n = len(projection.nodes)
    pairs = np.array([[Fraction(0)] * n for _ in range(n)])
    for members, relation in oracle.relations.items():
        for i, j in combinations(sorted(members), 2):
            pairs[i, j] += relation["phi"]
            pairs[j, i] += relation["phi"]
        if len(members) == 1:
            (i,) = members
            pairs[i, i] += relation["phi"]
    found = projection.pair_sum_phi
    assert found == pytest.approx(pairs.astype(float), rel=1e-12, abs=0)
    assert projection.related == {
        i for i in range(n) if any(pairs[i, j] for j in range(n) if j != i)
    }
    assert [node.sum_phi_relations for node in projection.nodes] == pytest.approx(
        [float(total) for total in oracle.sum_phi_by_distinction()], rel=1e-12
    )
    degrees = {len(members) for members in oracle.relations}
    assert projection.degree_spectrum.keys() == degrees
    for degree, (number, sum_phi) in projection.degree_spectrum.items():
        assert number == oracle.num_relations_of_degree(degree)
        expected = float(oracle.sum_phi_of_degree(degree))
        assert sum_phi == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("name", ["xor", "iit4_2023_fig1a"])
def test_a_list_of_relations_gives_the_same_as_the_closed_form(name):
    listed = example_structure(name, relations="CONCRETE")
    closed = example_structure(name)
    assert isinstance(listed.relations, ConcreteRelations)
    assert isinstance(closed.relations, AnalyticalRelations)
    listed, closed = project_ces(listed), project_ces(closed)
    assert listed.pair_sum_phi == pytest.approx(closed.pair_sum_phi, abs=1e-12)
    assert listed.related == closed.related
    assert listed.degree_spectrum.keys() == closed.degree_spectrum.keys()
    assert {e.relata for e in listed.edges} == {e.relata for e in closed.edges}
    assert {f.endpoints for f in listed.faces} == {f.endpoints for f in closed.faces}


@pytest.mark.parametrize("relations", ["ANALYTICAL", "CONCRETE"])
@pytest.mark.parametrize("limit", [0, 1, 5])
def test_a_limit_selects_the_strongest_relations_and_changes_no_sum(relations, limit):
    ces = example_structure("iit4_2023_fig1a", relations)
    everything = project_ces(ces)
    limited = project_ces(ces, max_relations=limit)
    phis = sorted((edge.phi for edge in everything.edges), reverse=True)
    assert [edge.phi for edge in limited.edges] == pytest.approx(phis[:limit])
    assert {face.endpoints for face in limited.faces} == {
        face.endpoints
        for face in everything.faces
        if {i // 2 for i in face.endpoints} in [set(e.relata) for e in limited.edges]
    }
    assert limited.num_relations == everything.num_relations == 45
    assert limited.nodes == everything.nodes
    assert limited.degree_spectrum == everything.degree_spectrum
    assert np.array_equal(limited.pair_sum_phi, everything.pair_sum_phi)


def test_only_relations_in_closed_form_are_limited_by_default(monkeypatch):
    monkeypatch.setattr(module, "DEFAULT_MAX_ANALYTICAL_RELATIONS", 3)
    assert len(project_ces(example_structure("xor")).edges) == 3
    assert len(project_ces(example_structure("xor", "CONCRETE")).edges) == 15


@pytest.mark.parametrize("view", ["lattice", "scatter", "matrix", "spectrum"])
def test_views_of_sums_never_list_the_relations(view, monkeypatch):
    """There can be more relations than anyone could list, such as 10⁶⁰."""

    def refuse(*args, **kwargs):
        raise AssertionError("this view needs no single relation")

    ces = example_structure("iit4_2023_fig1a")
    monkeypatch.setattr(AnalyticalRelations, "strongest", refuse)
    monkeypatch.setattr(AnalyticalRelations, "materialize", refuse)
    monkeypatch.setattr(Relation, "_faces", refuse)
    assert plot_ces(ces, view=view).data


# --- What cannot be converted, and IIT 3.0 -----------------------------------


@pytest.mark.parametrize(
    ("value", "error"),
    [(-1, ValueError), (1.5, TypeError), ("3", TypeError), (True, TypeError)],
)
def test_a_limit_is_a_natural_number(value, error):
    with pytest.raises(error, match="max_relations"):
        project_ces(example_structure("xor"), max_relations=value)


def test_a_fold_is_refused_and_a_substructure_is_not():
    ces = example_structure("xor")
    with pytest.raises(TypeError, match="relation-closed"):
        project_ces(ces.fold([(0, 1)]))
    part = project_ces(ces.induce([(0, 1), (0, 2), (1, 2)]))
    assert [n.mechanism for n in part.nodes] == [(0, 1), (0, 2), (1, 2)]
    # Only the relations among these three are left.
    assert part.num_relations == len(part.edges) < ces.relations.num_relations()


def test_a_structure_without_distinctions_is_refused():
    with pytest.raises(ValueError, match="no distinctions"):
        project_ces(NullCauseEffectStructure())


@skip_if_no_emd_backend
def test_a_structure_of_iit_3_has_no_specified_states_and_no_relations():
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        ces = pyphi.formalism.iit3.ces(examples.xor_system())
    projection = project_ces(ces)
    assert [n.mechanism for n in projection.nodes] == [(0, 1), (0, 2), (1, 2)]
    assert all(e.specified_state is None for e in projection.endpoints)
    # Mechanisms are written with their state. Purviews have none.
    assert [n.label for n in projection.nodes] == ["ab", "ac", "bc"]
    names = dict(enumerate("ABC"))
    assert [e.label for e in projection.endpoints] == [
        "".join(names[unit] for unit in e.purview) for e in projection.endpoints
    ]
    assert projection.num_relations == 0
    assert projection.edges == projection.faces == ()
    assert projection.degree_spectrum == {}
    assert not projection.pair_sum_phi.any()
    assert not projection.related
