"""Tests for the pure visualization projection layer."""

import pytest

from pyphi.visualize.projection import InclusionOrder
from pyphi.visualize.projection import _inclusion_order
from test.conftest import skip_if_no_emd_backend


def test_inclusion_order_exact():
    # purview-unit sets: two points, a pair, the whole.
    unions = (
        frozenset({0}),
        frozenset({1}),
        frozenset({0, 1}),
        frozenset({0, 1, 2}),
    )
    order = _inclusion_order(unions)
    assert isinstance(order, InclusionOrder)
    # covers = transitive reduction: the whole covers only the pair;
    # the pair covers both points; points cover nothing.
    assert order.covers == ((), (), (0, 1), (2,))
    # rank = longest down-chain: points 0, pair 1, whole 2.
    assert order.rank == (0, 0, 1, 2)
    # size = cardinality of each set.
    assert order.size == (1, 1, 2, 3)


def test_inclusion_order_equal_unions_no_edge():
    # Mutually-equal purview unions: same rank, no cover edge between them.
    unions = (frozenset({0, 1}), frozenset({0, 1}), frozenset({0}))
    order = _inclusion_order(unions)
    assert order.covers == ((2,), (2,), ())
    assert order.rank == (1, 1, 0)


@pytest.fixture(scope="module")
def xor_projection():
    from pyphi import examples
    from pyphi.visualize.projection import project_ces

    ces = examples.xor_system().ces()
    return project_ces(ces)


def test_project_xor_nodes(xor_projection):
    proj = xor_projection
    assert len(proj.nodes) == 4
    assert [n.mechanism for n in proj.nodes] == [
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 1, 2),
    ]
    assert [n.label for n in proj.nodes] == ["ab", "ac", "bc", "abc"]
    # First distinction's observed values (xor in (0,0,0)):
    assert proj.nodes[0].cause_purview == (0, 1, 2)
    assert proj.nodes[0].effect_purview == (2,)
    assert proj.nodes[0].phi == pytest.approx(0.5)


def test_project_xor_edges(xor_projection):
    proj = xor_projection
    assert len(proj.edges) == 15
    for e in proj.edges:
        assert all(0 <= i < 4 for i in e.relata)
        # Relation is a frozenset of relata, so a self-relation whose cause
        # and effect relata coincide has degree 1.
        assert e.degree >= 1
        assert e.phi >= 0


def test_project_xor_sum_phi_relations_consistent(xor_projection):
    proj = xor_projection
    # Recompute independently from the projected edges.
    expected = [0.0] * 4
    for e in proj.edges:
        for i in e.relata:
            expected[i] += e.phi
    for node, exp in zip(proj.nodes, expected, strict=True):
        assert node.sum_phi_relations == pytest.approx(exp)


def test_project_xor_inclusion_monotone(xor_projection):
    proj = xor_projection
    for order in (proj.mechanism_inclusion, proj.purview_union_inclusion):
        # rank strictly decreases along covers edges.
        for a, cov in enumerate(order.covers):
            for b in cov:
                assert order.rank[a] > order.rank[b]


def test_project_xor_mechanism_inclusion_exact(xor_projection):
    # Mechanisms ab, ac, bc, abc: the pairs are incomparable; abc covers all.
    order = xor_projection.mechanism_inclusion
    assert order.covers == ((), (), (), (0, 1, 2))
    assert order.rank == (0, 0, 0, 1)
    assert order.size == (2, 2, 2, 3)


def test_projection_inclusion_accessor(xor_projection):
    proj = xor_projection
    assert proj.inclusion("mechanism") is proj.mechanism_inclusion
    assert proj.inclusion("purview_union") is proj.purview_union_inclusion
    with pytest.raises(ValueError, match="order"):
        proj.inclusion("bogus")


def test_project_xor_endpoints_exact(xor_projection):
    eps = xor_projection.endpoints
    assert len(eps) == 8
    assert tuple(e.id for e in eps) == tuple(range(8))
    # Interleaved cause/effect per distinction.
    assert [e.direction for e in eps] == ["cause", "effect"] * 4
    assert [e.distinction_id for e in eps] == [0, 0, 1, 1, 2, 2, 3, 3]
    # d0 = ab: cause over the whole substrate, effect on c.
    assert eps[0].purview == (0, 1, 2)
    assert eps[0].specified_state == (0, 0, 0)
    assert eps[0].phi == pytest.approx(0.5)
    assert eps[0].label == "abc"
    assert eps[1].purview == (2,)
    assert eps[1].phi == pytest.approx(1.0)
    assert eps[1].label == "c"
    # d3 = abc: effect phi 2.
    assert eps[7].purview == (0, 1, 2)
    assert eps[7].phi == pytest.approx(2.0)


def test_project_xor_faces(xor_projection):
    faces = xor_projection.faces
    by_degree = {}
    for f in faces:
        by_degree.setdefault(f.degree, []).append(f)
        assert f.degree == len(f.endpoints)
        assert all(0 <= i < 8 for i in f.endpoints)
        assert f.phi >= 0
    # All face degrees are carried now (degree >= 4 used to be dropped).
    assert {d: len(v) for d, v in sorted(by_degree.items())} == {
        2: 25,
        3: 40,
        4: 35,
        5: 16,
        6: 3,
    }
    # Known face: cause and effect of d2 (bc) related over unit a.
    assert any(
        f.endpoints == (4, 5) and f.phi == pytest.approx(1 / 6) and f.overlap == (0,)
        for f in by_degree[2]
    )


def test_projection_faces_deterministic(xor_projection):
    from pyphi import examples
    from pyphi.visualize.projection import project_ces

    again = project_ces(examples.xor_system().ces())
    assert again.faces == xor_projection.faces
    assert again.endpoints == xor_projection.endpoints


def test_theme_role_colors_cover_none():
    from pyphi.visualize.theme import DEFAULT_THEME

    roles = dict(DEFAULT_THEME.role_colors)
    assert set(roles) == {"extended", "includes", "included", "none"}


def test_theme_hypergraph_fields():
    from pyphi.visualize.theme import DEFAULT_THEME

    assert DEFAULT_THEME.cause_color == "#8D3D00"
    assert DEFAULT_THEME.effect_color == "#006146"
    assert DEFAULT_THEME.face_colorscale == "Blues"
    assert 0 < DEFAULT_THEME.face_opacity <= 1
    assert DEFAULT_THEME.text_size > 0
    # Spokes are straight by default (curvature is an opt-in) and a flat
    # neutral grey.
    assert DEFAULT_THEME.spoke_curvature == 0.0
    assert DEFAULT_THEME.spoke_width > 0
    assert DEFAULT_THEME.spoke_color.startswith("rgba")
    # Relation faces fade by opacity on a fixed hue; hubs have their own size
    # range, smaller than the purview markers'.
    assert len(DEFAULT_THEME.relation_rgb) == 3
    assert DEFAULT_THEME.relation_alpha_range[0] < DEFAULT_THEME.relation_alpha_range[1]
    assert DEFAULT_THEME.hub_size_range[0] < DEFAULT_THEME.hub_size_range[1]


def test_hypergraph_geometry_defaults():
    from pyphi.visualize.render.hypergraph import HypergraphGeometry

    geo = HypergraphGeometry()
    # Coincident purviews are separated by leaning toward their mechanism by
    # default; the prior even-polygon spread stays reachable.
    assert geo.endpoint_placement == "mechanism_anchored"
    # The global-embedding layout defaults to the MDS method.
    assert geo.embedding_method == "mds"
    # Embedding block weights default so purview dominates mechanism and
    # direction; they are exposed as knobs.
    assert geo.embed_purview_weight == 1.0
    assert geo.embed_mechanism_weight == 0.5
    assert geo.embed_direction_weight == 0.5
    # The embedding is volumetric (3-D) by default; planar flattening is opt-in.
    assert geo.embed_planar is False


def test_theme_frozen_with_defaults():
    import dataclasses

    from pyphi.visualize.theme import DEFAULT_THEME
    from pyphi.visualize.theme import Theme

    assert isinstance(DEFAULT_THEME, Theme)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_THEME.colorscale = "Plasma"  # type: ignore[misc]
    dark = dataclasses.replace(DEFAULT_THEME, background="black")
    assert dark.background == "black" and DEFAULT_THEME.background == "white"


def test_project_rejects_fold_accepts_induced():
    from pyphi import examples
    from pyphi.visualize.projection import project_ces

    ces = examples.xor_system().ces()
    fold = ces.fold([ces.distinctions[0]])
    with pytest.raises(TypeError, match="relation-closed"):
        project_ces(fold)
    induced = ces.induce(list(ces.distinctions)[:3])
    projection = project_ces(induced)
    assert len(projection.nodes) == 3


def _xor_ces(analytical):
    import pyphi
    from pyphi import examples

    backend = "ANALYTICAL" if analytical else "CONCRETE"
    with pyphi.config.override(relation_computation=backend):
        return examples.xor_system().ces()


def test_project_ces_carries_degree_spectrum():
    from pyphi.visualize.projection import project_ces

    ces = _xor_ces(analytical=False)
    proj = project_ces(ces)
    assert proj.degree_spectrum == ces.relations.degree_spectrum()


def test_project_ces_analytical_defaults_to_strongest_1000():
    from pyphi.relations import AnalyticalRelations
    from pyphi.visualize.projection import DEFAULT_MAX_ANALYTICAL_RELATIONS
    from pyphi.visualize.projection import project_ces

    ces = _xor_ces(analytical=True)
    assert isinstance(ces.relations, AnalyticalRelations)  # precondition
    projection = project_ces(ces)
    assert 0 < len(projection.edges) <= DEFAULT_MAX_ANALYTICAL_RELATIONS
    # The default draws the same relations the concrete backend would
    # (xor's relation set is far below the cap).
    concrete = project_ces(_xor_ces(analytical=False))
    assert {e.relata for e in projection.edges} == {e.relata for e in concrete.edges}


def test_project_ces_analytical_truncates_at_cap(monkeypatch):
    import pyphi.visualize.projection as projection_module
    from pyphi.relations import AnalyticalRelations

    ces = _xor_ces(analytical=True)
    assert isinstance(ces.relations, AnalyticalRelations)  # precondition
    full = projection_module.project_ces(ces)
    assert len(full.edges) > 3  # the cap must bind below the full set
    monkeypatch.setattr(projection_module, "DEFAULT_MAX_ANALYTICAL_RELATIONS", 3)
    truncated = projection_module.project_ces(ces)
    assert len(truncated.edges) == 3
    # The cap keeps the strongest relations: the kept phi values are the
    # top three of the full set (as a multiset, so ties at the cut are fine).
    kept = sorted((e.phi for e in truncated.edges), reverse=True)
    all_phis = sorted((e.phi for e in full.edges), reverse=True)
    assert kept == pytest.approx(all_phis[:3])
    # Node data and the degree spectrum stay computed over the full
    # structure, independent of the cap.
    assert truncated.degree_spectrum == full.degree_spectrum
    assert len(truncated.nodes) == len(full.nodes)


def test_project_ces_analytical_matches_concrete_and_sizes_faithfully():
    from pyphi.visualize.projection import project_ces

    concrete = project_ces(_xor_ces(analytical=False))
    n = len(concrete.edges)
    analytical = project_ces(_xor_ces(analytical=True), max_relations=n)
    # Same rendered relations (as relata sets) when the cap covers all.
    assert {e.relata for e in analytical.edges} == {e.relata for e in concrete.edges}
    # Node sizing is faithful: identical to the concrete incident Σφ_r.
    assert [node.sum_phi_relations for node in analytical.nodes] == pytest.approx(
        [node.sum_phi_relations for node in concrete.nodes]
    )
    # And independent of the cap: a tight cap does not change node sizes.
    capped = project_ces(_xor_ces(analytical=True), max_relations=1)
    assert [node.sum_phi_relations for node in capped.nodes] == pytest.approx(
        [node.sum_phi_relations for node in analytical.nodes]
    )
    assert len(capped.edges) <= 1


def test_plot_ces_forwards_max_relations():
    pytest.importorskip("plotly")
    import pyphi
    from pyphi import examples
    from pyphi.visualize import plot_ces

    with pyphi.config.override(relation_computation="ANALYTICAL"):
        ces = examples.xor_system().ces()
        fig_default = plot_ces(ces)
        assert fig_default is not None
        fig = plot_ces(ces, max_relations=2)
    assert fig is not None


def test_project_ces_empty_raises_clear_error():
    from pyphi.formalism.iit4 import NullCauseEffectStructure
    from pyphi.visualize.projection import project_ces

    # The message gives the actual reason. A reducible system can still have
    # distinctions, so it is not blamed on reducibility.
    with pytest.raises(ValueError, match="no distinctions") as excinfo:
        project_ces(NullCauseEffectStructure())
    assert "system is reducible" not in str(excinfo.value)


@pytest.fixture(scope="module")
def iit3_xor_ces():
    import pyphi
    from pyphi import examples
    from test.conftest import IIT_3_CONFIG

    with IIT_3_CONFIG:
        return pyphi.formalism.iit3.ces(examples.xor_system())


@skip_if_no_emd_backend
def test_project_ces_iit3(iit3_xor_ces):
    from pyphi.visualize.projection import project_ces

    projection = project_ces(iit3_xor_ces)
    assert len(projection.nodes) == 3
    # The purview-union inclusion order is built from purview indices, which
    # IIT 3.0 distinctions carry (they have no specified states).
    assert len(projection.purview_union_inclusion.rank) == 3


@skip_if_no_emd_backend
@pytest.mark.parametrize("view", ["lattice", "hypergraph", "scatter"])
def test_plot_ces_iit3_views_render(iit3_xor_ces, view):
    pytest.importorskip("plotly")
    from pyphi.visualize import plot_ces

    fig = plot_ces(iit3_xor_ces, view=view)
    assert fig is not None


def test_project_node_labels_override_mechanism_labels():
    from pyphi import examples
    from pyphi.labels import NodeLabels
    from pyphi.visualize.projection import project_ces

    ces = examples.xor_system().ces()
    proj = project_ces(ces, node_labels=NodeLabels(("X", "Y", "Z"), (0, 1, 2)))
    assert [n.label for n in proj.nodes] == ["xy", "xz", "yz", "xyz"]
    assert {e.label for e in proj.endpoints} <= {"x", "y", "z", "xy", "xz", "yz", "xyz"}


# --- Relation data is computed on first use, and totals are exact ---------


ENUMERABLE = ("xor", "basic", "iit4_2023_fig1a", "grid3", "iit4_2023_fig7_inactivated")


def _example_ces(name, analytical=True):
    import pyphi
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    computation = "ANALYTICAL" if analytical else "CONCRETE"
    with (
        IIT_4_CONFIG,
        pyphi.config.override(progress_bars=False, relation_computation=computation),
    ):
        return examples.EXAMPLES["system"][name]().ces()


def _enumerated_pair_sums(ces):
    """Pairwise relation sums and related distinctions by listing every
    relation of the structure."""
    from itertools import combinations

    import numpy as np

    distinctions = list(ces.distinctions)
    index = {tuple(d.mechanism): i for i, d in enumerate(distinctions)}
    sums = np.zeros((len(distinctions), len(distinctions)))
    related = set()
    for relation in ces.relations.materialize():
        ids = sorted(index[tuple(m)] for m in relation.mechanisms)
        if len(relation) == 1:
            sums[ids[0], ids[0]] += relation.phi
            continue
        related.update(ids)
        for i, j in combinations(ids, 2):
            sums[i, j] += relation.phi
            sums[j, i] += relation.phi
    return sums, tuple(sorted(related))


@pytest.mark.parametrize("name", ENUMERABLE)
def test_pair_sums_in_closed_form_match_enumeration(name):
    import numpy as np

    from pyphi.relations import AnalyticalRelations
    from pyphi.visualize.projection import project_ces

    ces = _example_ces(name)
    assert isinstance(ces.relations, AnalyticalRelations)  # the closed-form path
    projection = project_ces(ces)
    expected, expected_related = _enumerated_pair_sums(ces)
    found = np.array(projection.pair_sum_phi)
    assert found.shape == expected.shape
    assert found == pytest.approx(expected, abs=1e-12)
    assert np.array_equal(found, found.T)
    assert tuple(projection.related) == expected_related


@pytest.mark.parametrize("name", ["xor", "iit4_2023_fig1a"])
def test_pair_sums_of_concrete_relations_match_the_closed_form(name):
    import numpy as np

    from pyphi.relations import ConcreteRelations
    from pyphi.visualize.projection import project_ces

    concrete = _example_ces(name, analytical=False)
    assert isinstance(concrete.relations, ConcreteRelations)
    analytical = project_ces(_example_ces(name))
    projection = project_ces(concrete)
    assert np.array(projection.pair_sum_phi) == pytest.approx(
        np.array(analytical.pair_sum_phi), abs=1e-12
    )
    assert tuple(projection.related) == tuple(analytical.related)


@pytest.mark.parametrize("analytical", [True, False])
def test_totals_do_not_depend_on_the_relation_limit(analytical):
    """The limit selects which relations are carried individually. Every
    total is over the whole structure, whatever the limit."""
    from pyphi.visualize.projection import project_ces

    ces = _example_ces("iit4_2023_fig1a", analytical=analytical)
    full = project_ces(ces)
    for limit in (0, 1, 5):
        capped = project_ces(ces, max_relations=limit)
        assert len(capped.edges) == limit
        assert capped.pair_sum_phi == full.pair_sum_phi
        assert capped.related == full.related
        assert capped.degree_spectrum == full.degree_spectrum
        assert capped.num_relations == full.num_relations == 45
        assert [n.sum_phi_relations for n in capped.nodes] == [
            n.sum_phi_relations for n in full.nodes
        ]


def test_pair_sums_row_totals_agree_with_the_node_sums():
    """Counting a relation once per pair it contains: a relation of degree k
    containing a distinction contributes k − 1 times to that distinction's
    row, so the rows bound the incident sums from above and the diagonal is
    the self-relation alone."""
    from pyphi.relations import Relation
    from pyphi.visualize.projection import project_ces

    ces = _example_ces("grid3")
    projection = project_ces(ces)
    for i, distinction in enumerate(ces.distinctions):
        row = projection.pair_sum_phi[i]
        assert row[i] == pytest.approx(float(Relation([distinction]).phi))
        off_diagonal = sum(value for j, value in enumerate(row) if j != i)
        incident = projection.nodes[i].sum_phi_relations - row[i]
        assert off_diagonal >= incident - 1e-12


def test_relation_data_is_computed_only_when_read():
    from pyphi.visualize.projection import LazyTuple
    from pyphi.visualize.projection import project_ces

    projection = project_ces(_example_ces("xor"))
    lazy = (
        projection.edges,
        projection.faces,
        projection.pair_sum_phi,
        projection.related,
    )
    assert all(isinstance(field, LazyTuple) for field in lazy)
    assert not any(field.computed for field in lazy)
    # Reading the faces selects the strongest relations and builds their
    # faces; the other fields stay untouched.
    assert len(projection.faces) == 119
    assert projection.faces.computed
    assert not projection.edges.computed
    assert not projection.pair_sum_phi.computed
    assert not projection.related.computed


@pytest.mark.parametrize(
    ("view", "reads"),
    [
        ("lattice", set()),
        ("spectrum", set()),
        ("scatter", {"related"}),
        ("matrix", {"pair_sum_phi"}),
        ("hypergraph", {"edges", "faces"}),
    ],
)
def test_each_view_computes_only_the_relation_data_it_draws(view, reads, monkeypatch):
    """The lattice and spectrum views draw no relation, and the scatter and
    matrix views draw totals: none of them selects the strongest relations
    or builds a relation face."""
    from pyphi import visualize
    from pyphi.visualize.projection import project_ces as real_project_ces

    seen = []

    def recording_project_ces(*args, **kwargs):
        projection = real_project_ces(*args, **kwargs)
        seen.append(projection)
        return projection

    monkeypatch.setattr(visualize, "project_ces", recording_project_ces)
    ces = _example_ces("xor")
    visualize.plot_ces(ces, view=view, max_relations=5)
    (projection,) = seen
    computed = {
        name
        for name in ("edges", "faces", "pair_sum_phi", "related")
        if getattr(projection, name).computed
    }
    assert computed == reads


@pytest.mark.parametrize("view", ["lattice", "spectrum", "scatter", "matrix"])
def test_views_without_individual_relations_never_enumerate_them(view, monkeypatch):
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import Relation
    from pyphi.visualize import plot_ces

    def refuse(*args, **kwargs):
        raise AssertionError("an edge-free view asked for individual relations")

    monkeypatch.setattr(AnalyticalRelations, "strongest", refuse)
    monkeypatch.setattr(AnalyticalRelations, "materialize", refuse)
    monkeypatch.setattr(Relation, "_faces", refuse)
    assert plot_ces(_example_ces("iit4_2023_fig1a"), view=view) is not None


def test_lazy_tuple_computes_once_and_behaves_as_its_items():
    import copy
    import pickle

    from pyphi.visualize.projection import LazyTuple

    calls = []

    def factory():
        calls.append(1)
        return [1, 2, 3]

    items = LazyTuple(factory)
    assert not items.computed
    assert repr(items) == "LazyTuple(<not computed>)"
    assert not calls
    assert len(items) == 3
    assert list(items) == [1, 2, 3]
    assert items[0] == 1 and items[1:] == (2, 3)
    assert 2 in items
    assert items == (1, 2, 3)
    assert items == LazyTuple(lambda: (1, 2, 3))
    assert items != (1, 2)
    assert calls == [1]
    assert repr(items) == "LazyTuple((1, 2, 3))"
    # A copy or a pickle carries the items, not the factory.
    for clone in (copy.deepcopy(items), pickle.loads(pickle.dumps(items))):
        assert clone.computed
        assert clone == (1, 2, 3)
    with pytest.raises(TypeError):
        hash(items)


@pytest.mark.parametrize(
    ("value", "error"),
    [(-1, ValueError), (1.5, TypeError), ("3", TypeError), (True, TypeError)],
)
def test_project_ces_rejects_a_bad_relation_limit(value, error):
    from pyphi.visualize.projection import project_ces

    with pytest.raises(error, match="max_relations"):
        project_ces(_example_ces("xor"), max_relations=value)


def test_pair_sums_refuse_the_relations_of_a_fold():
    """A fold's relations are neither enumerable nor the complete relation
    set of its distinctions, so no pairwise total is defined for them."""
    from pyphi.relations import AnalyticalFoldRelations
    from pyphi.visualize.projection import _pair_sum_phi
    from pyphi.visualize.projection import _related

    ces = _example_ces("xor")
    fold = ces.fold([ces.distinctions[0]])
    assert isinstance(fold.relations, AnalyticalFoldRelations)
    mechanism_to_id = {tuple(d.mechanism): i for i, d in enumerate(ces.distinctions)}
    with pytest.raises(TypeError, match="parent structure"):
        _pair_sum_phi(fold.relations, mechanism_to_id)
    with pytest.raises(TypeError, match="parent structure"):
        _related(fold.relations, mechanism_to_id)


def test_iit3_structure_has_no_relation_totals(iit3_xor_ces):
    from pyphi.visualize.projection import project_ces

    projection = project_ces(iit3_xor_ces)
    n = len(projection.nodes)
    assert projection.pair_sum_phi == tuple((0.0,) * n for _ in range(n))
    assert tuple(projection.related) == ()
    assert projection.num_relations is None
    assert tuple(projection.edges) == () and tuple(projection.faces) == ()


def test_iit3_purview_labels_are_joined_as_mechanism_labels_are(iit3_xor_ces):
    """A purview with no specified state is labeled by its units, with the
    separator the mechanism labels use, so one figure does not mix
    ``B,C`` with ``Bc``."""
    from pyphi.visualize.projection import project_ces

    projection = project_ces(iit3_xor_ces)
    assert all("," not in endpoint.label for endpoint in projection.endpoints)
    labels = projection.node_labels
    for endpoint in projection.endpoints:
        assert endpoint.specified_state is None
        assert endpoint.label == "".join(labels.indices2labels(endpoint.purview))
