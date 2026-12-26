"""Tests for the relational-role scatter renderer."""

import pytest


@pytest.fixture(scope="module")
def xor_projection():
    from pyphi import examples
    from pyphi.visualize.projection import project_ces

    return project_ces(examples.xor_system().ces())


def _make_projection(nodes, edges=()):
    from pyphi.labels import UnitLabels
    from pyphi.visualize.projection import CESProjection
    from pyphi.visualize.projection import InclusionOrder

    n = len(nodes)
    order = InclusionOrder(covers=((),) * n, rank=(0,) * n, size=(1,) * n)
    return CESProjection(
        nodes=tuple(nodes),
        edges=tuple(edges),
        mechanism_inclusion=order,
        purview_union_inclusion=order,
        unit_labels=UnitLabels(("A", "B", "C", "D"), (0, 1, 2, 3)),
    )


def _node(i, label, purview, phi=1.0, sum_phi=0.0, includes=False, included=False):
    from pyphi.visualize.projection import DistinctionNode

    return DistinctionNode(
        id=i,
        mechanism=(i,),
        label=label,
        cause_purview=purview,
        effect_purview=purview,
        mechanism_state=(0,),
        phi=phi,
        sum_phi_relations=sum_phi,
        includes=includes,
        included=included,
    )


@pytest.fixture
def varied_projection():
    """Distinct singleton purview unions (non-degenerate PCA), varied roles,
    one node disconnected."""
    from pyphi.visualize.projection import RelationEdge

    nodes = [
        _node(0, "a", (0,), sum_phi=1.0, includes=True, included=True),
        _node(1, "b", (1,), sum_phi=2.0, includes=True),
        _node(2, "c", (2,), sum_phi=3.0, included=True),
        _node(3, "d", (3,), sum_phi=0.0),
    ]
    edges = (
        RelationEdge(relata=(0, 1), degree=2, phi=1.0, overlap=()),
        RelationEdge(relata=(0, 1, 2), degree=3, phi=0.5, overlap=()),
        # A self-relation does not make node 3 "connected".
        RelationEdge(relata=(3,), degree=1, phi=0.2, overlap=()),
    )
    return _make_projection(nodes, edges)


def _render(projection, **kwargs):
    from pyphi.visualize.render.scatter import render_scatter
    from pyphi.visualize.theme import DEFAULT_THEME

    return render_scatter(projection, DEFAULT_THEME, **kwargs)


def test_scatter_figure_structure(varied_projection):
    import plotly.graph_objects as go

    fig = _render(varied_projection)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert len(trace.x) == 4
    assert tuple(trace.text) == ("a", "b", "c", "d")
    # Largest marker belongs to the highest sum_phi_relations.
    sizes = list(trace.marker.size)
    assert sizes.index(max(sizes)) == 2
    # Role colors from the theme.
    from pyphi.visualize.theme import DEFAULT_THEME

    roles = dict(DEFAULT_THEME.role_colors)
    assert fig.layout.paper_bgcolor == DEFAULT_THEME.background
    assert tuple(trace.marker.color) == (
        roles["extended"],
        roles["includes"],
        roles["included"],
        roles["none"],
    )
    # Connectedness symbols: node 3 only self-relates.
    assert tuple(trace.marker.symbol) == (
        "circle",
        "circle",
        "circle",
        "diamond-open",
    )


def test_scatter_positions_deterministic_and_distinct(varied_projection):
    a = _render(varied_projection).data[0]
    b = _render(varied_projection).data[0]
    assert tuple(a.x) == tuple(b.x) and tuple(a.y) == tuple(b.y)
    coords = set(zip(a.x, a.y, strict=True))
    assert len(coords) == 4


def test_scatter_xor_coords_distinct(xor_projection):
    # All xor purview unions are identical, but mechanisms differ, so the
    # composition embedding still separates the distinctions.
    trace = _render(xor_projection).data[0]
    coords = list(zip(trace.x, trace.y, strict=True))
    assert _min_pairwise_distance(coords) > 0.01 * _span(coords)
    # All roles are "none" and everything is connected.
    from pyphi.visualize.theme import DEFAULT_THEME

    roles = dict(DEFAULT_THEME.role_colors)
    assert set(trace.marker.color) == {roles["none"]}
    assert set(trace.marker.symbol) == {"circle"}


def test_scatter_numeric_color_channel(varied_projection):
    trace = _render(varied_projection, color_by="phi").data[0]
    assert tuple(trace.marker.color) == (1.0, 1.0, 1.0, 1.0)


def test_scatter_invalid_channels_raise(varied_projection):
    with pytest.raises(ValueError, match="size_by"):
        _render(varied_projection, size_by="bogus")
    with pytest.raises(ValueError, match="color_by"):
        _render(varied_projection, color_by="bogus")


def test_matrix_exact_values(varied_projection):
    import plotly.graph_objects as go

    from pyphi.visualize.render.matrix import render_matrix
    from pyphi.visualize.theme import DEFAULT_THEME

    fig = render_matrix(varied_projection, DEFAULT_THEME)
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert isinstance(trace, go.Heatmap)
    # Order: all mechanisms size 1, so label order a, b, c, d.
    assert tuple(trace.x) == ("a", "b", "c", "d")
    z = [list(row) for row in trace.z]
    # Off-diagonal: (0,1) edge phi 1.0 plus (0,1,2) edge phi 0.5.
    assert z[0][1] == pytest.approx(1.5)
    assert z[1][0] == pytest.approx(1.5)
    assert z[0][2] == pytest.approx(0.5)
    assert z[1][2] == pytest.approx(0.5)
    # Diagonal: only node 3 has a self-relation.
    assert z[3][3] == pytest.approx(0.2)
    assert z[0][0] == z[1][1] == z[2][2] == 0.0
    # Node 3 shares no relations.
    assert z[0][3] == z[3][0] == 0.0


def test_matrix_xor_smoke(xor_projection):
    from pyphi.visualize.render.matrix import render_matrix
    from pyphi.visualize.theme import DEFAULT_THEME

    trace = render_matrix(xor_projection, DEFAULT_THEME).data[0]
    # Pairs (size 2) before abc (size 3).
    assert tuple(trace.x) == ("ab", "ac", "bc", "abc")
    assert len(trace.z) == 4


def test_plot_ces_scatter_and_matrix_views():
    import plotly.graph_objects as go

    from pyphi import examples
    from pyphi.visualize import plot_ces

    ces = examples.xor_system().ces()
    fig = plot_ces(ces, view="scatter")
    assert isinstance(fig.data[0], go.Scatter)
    fig = plot_ces(ces, view="scatter", color_by="phi")
    assert tuple(fig.data[0].marker.color) != ()
    fig = plot_ces(ces, view="matrix")
    assert isinstance(fig.data[0], go.Heatmap)


def test_scatter_coincident_points_are_spread():
    # Two distinctions with identical composition vectors (only possible in
    # hand-crafted data) land on the same PCA point; the renderer spreads
    # them apart deterministically so markers and labels stay legible.
    nodes = [
        _node(0, "a", (0,)),
        _node(1, "b", (0,)),  # same mechanism units and purviews as node 0
        _node(2, "c", (2,)),
        _node(3, "d", (3,)),
    ]
    nodes[1] = nodes[0].__class__(**{**nodes[1].__dict__, "mechanism": (0,)})
    projection = _make_projection(nodes)
    trace = _render(projection).data[0]
    coords = list(zip(trace.x, trace.y, strict=True))
    assert _min_pairwise_distance(coords) > 0.01 * _span(coords)
    again = _render(projection).data[0]
    assert coords == list(zip(again.x, again.y, strict=True))


def _span(coords):
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def _min_pairwise_distance(coords):
    from itertools import combinations

    return min(
        ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        for a, b in combinations(coords, 2)
    )


# --- The matrix and scatter views are totals over every relation ----------


def _fig1a_ces(analytical=True):
    import pyphi
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    computation = "ANALYTICAL" if analytical else "CONCRETE"
    with (
        IIT_4_CONFIG,
        pyphi.config.override(progress_bars=False, relation_computation=computation),
    ):
        return examples.iit4_2023_fig1a_system().ces()


def _matrix_by_label(fig):
    """The heatmap's cells keyed by the pair of row and column labels."""
    trace = fig.data[0]
    return {
        (row, column): trace.z[r][c]
        for r, row in enumerate(trace.y)
        for c, column in enumerate(trace.x)
    }


def _enumerated_matrix(ces):
    """Cells by listing every relation: an off-diagonal cell sums the φ_r of
    the relations containing both distinctions, a diagonal cell is the φ_r
    of the self-relation."""
    from itertools import combinations

    labels = {
        tuple(d.mechanism): d.unit_labels.label_string(d.mechanism, d.mechanism_state)
        for d in ces.distinctions
    }
    cells = {(a, b): 0.0 for a in labels.values() for b in labels.values()}
    for relation in ces.relations.materialize():
        names = sorted(labels[tuple(m)] for m in relation.mechanisms)
        if len(relation) == 1:
            cells[names[0], names[0]] += relation.phi
            continue
        for a, b in combinations(names, 2):
            cells[a, b] += relation.phi
            cells[b, a] += relation.phi
    return cells


@pytest.mark.parametrize("max_relations", [None, 0, 1, 10])
def test_matrix_is_exact_whatever_the_relation_limit(max_relations):
    """Drawn from the strongest relations alone, the heatmap understates
    every cell that a weaker relation contributes to and shows it as
    complete. It is drawn from closed-form totals over all 45 relations."""
    from pyphi.visualize import plot_ces

    ces = _fig1a_ces()
    assert ces.relations.num_relations() == 45
    fig = plot_ces(ces, view="matrix", max_relations=max_relations)
    found = _matrix_by_label(fig)
    expected = _enumerated_matrix(ces)
    assert found.keys() == expected.keys()
    for key, value in expected.items():
        assert found[key] == pytest.approx(value, abs=1e-12), key
    # The cells are not all zero, so the comparison has something to miss.
    assert sum(1 for value in expected.values() if value > 0) > len(ces.distinctions)


def test_matrix_from_capped_edges_would_understate_the_cells():
    """The truncated sums the heatmap is no longer drawn from: with one
    relation carried, the edges account for a small part of the total."""
    import numpy as np

    from pyphi.visualize.projection import project_ces
    from pyphi.visualize.render.matrix import _pair_sums_from_edges

    projection = project_ces(_fig1a_ces(), max_relations=1)
    from_edges = _pair_sums_from_edges(projection)
    exact = np.array(projection.pair_sum_phi)
    assert from_edges.sum() < 0.25 * exact.sum()
    assert ((from_edges == 0) & (exact > 0)).sum() > 0


def test_matrix_hover_and_colorbar_name_the_quantity():
    from pyphi.visualize import plot_ces

    trace = plot_ces(_fig1a_ces(), view="matrix").data[0]
    assert trace.colorbar.title.text == "Σφ_r"
    assert all("Σφ_r = " in text for row in trace.hovertext for text in row)


@pytest.mark.parametrize("analytical", [True, False])
@pytest.mark.parametrize("max_relations", [None, 0, 1])
def test_scatter_symbols_are_exact_whatever_the_relation_limit(
    analytical, max_relations
):
    """A distinction is drawn as unrelated to the others only when it is.
    Read off the strongest relations alone, a distinction whose relations
    all fall below the limit would be drawn with the open diamond."""
    from pyphi.visualize import plot_ces

    ces = _fig1a_ces(analytical=analytical)
    trace = plot_ces(ces, view="scatter", max_relations=max_relations).data[0]
    # Every distinction of this structure shares a relation with another.
    cells = _enumerated_matrix(ces)
    labels = list(trace.text)
    for label, symbol in zip(labels, trace.marker.symbol, strict=True):
        related = any(cells[label, other] > 0 for other in labels if other != label)
        assert symbol == ("circle" if related else "diamond-open")
    assert set(trace.marker.symbol) == {"circle"}


def test_scatter_marks_a_distinction_with_no_shared_relation():
    """An induced substructure of one distinction has no relation with
    another distinction, and is the case the open diamond stands for."""
    from pyphi.visualize import plot_ces

    ces = _fig1a_ces()
    alone = ces.induce([ces.distinctions[0]])
    trace = plot_ces(alone, view="scatter").data[0]
    assert tuple(trace.marker.symbol) == ("diamond-open",)


def test_hover_shows_purviews_cased_by_state_in_every_view():
    """The lattice and scatter views show a distinction's purviews as the
    hypergraph view does, each unit cased by its specified state."""
    from pyphi.visualize import plot_ces
    from pyphi.visualize.projection import project_ces

    ces = _fig1a_ces()
    projection = project_ces(ces)
    lattice = plot_ces(ces, view="lattice").data[1]
    scatter = plot_ces(ces, view="scatter").data[0]
    for node in projection.nodes:
        cause = projection.endpoints[2 * node.id].label
        effect = projection.endpoints[2 * node.id + 1].label
        expected = f"cause {cause} · effect {effect}"
        assert expected in lattice.hovertext[node.id]
        assert expected in scatter.hovertext[node.id]
        assert "Σφ_r = " in lattice.hovertext[node.id]
        assert "Σφ_r = " in scatter.hovertext[node.id]
    # Some purview of this structure has a unit specified OFF (lower case),
    # which the bare unit labels would not show.
    assert any(e.label != e.label.upper() for e in projection.endpoints)
