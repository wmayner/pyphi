"""The ``"hypergraph"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render._hypergraph_layout import _ELEMENTS
from pyphi.visualize.render._hypergraph_layout import EMBEDDING_METHODS
from pyphi.visualize.render._hypergraph_layout import ENDPOINT_PLACEMENTS
from pyphi.visualize.render._hypergraph_layout import LAYOUTS
from pyphi.visualize.render._hypergraph_layout import HypergraphGeometry
from pyphi.visualize.render._hypergraph_layout import Point
from pyphi.visualize.render._hypergraph_layout import Rings
from pyphi.visualize.render._hypergraph_layout import _anchored_offsets
from pyphi.visualize.render._hypergraph_layout import _circular_mean
from pyphi.visualize.render._hypergraph_layout import _endpoint_positions
from pyphi.visualize.render._hypergraph_layout import _mechanism_positions
from pyphi.visualize.render._hypergraph_layout import _polygon_points
from pyphi.visualize.render._hypergraph_layout import _positions_3d
from pyphi.visualize.render._hypergraph_layout import _positions_from_rings
from pyphi.visualize.render._hypergraph_layout import _reorder_rings
from pyphi.visualize.render._hypergraph_layout import _ring_angles
from pyphi.visualize.render._hypergraph_layout import _rings
from pyphi.visualize.render._hypergraph_layout import _shell_positions
from pyphi.visualize.render._hypergraph_layout import _subset_graph
from pyphi.visualize.render._hypergraph_layout import check_star_min_degree
from pyphi.visualize.render.common import normalize_degrees
from pyphi.visualize.render.common import normalize_show
from pyphi.visualize.render.common import rescale
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

__all__ = [
    "EMBEDDING_METHODS",
    "ENDPOINT_PLACEMENTS",
    "LAYOUTS",
    "_ELEMENTS",
    "HypergraphGeometry",
    "Point",
    "Rings",
    "_anchored_offsets",
    "_circular_mean",
    "_endpoint_positions",
    "_mechanism_positions",
    "_polygon_points",
    "_positions_3d",
    "_positions_from_rings",
    "_reorder_rings",
    "_ring_angles",
    "_rings",
    "_shell_positions",
    "_subset_graph",
    "check_star_min_degree",
    "render_hypergraph",
]


def _segments(
    paths: Iterable[tuple[Point, ...]],
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Join paths into one list per coordinate, with ``None`` where a path ends."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for path in paths:
        for x, y, z in path:
            xs.append(x)
            ys.append(y)
            zs.append(z)
        xs.append(None)
        ys.append(None)
        zs.append(None)
    return xs, ys, zs


# Points sampled along each curved spoke; higher is smoother but heavier.
_SPOKE_ARC_SEGMENTS = 8


def _unit_perp(d: Point) -> Point:
    """Return a vector of length 1 perpendicular to ``d``, or zero if ``d`` is zero."""
    dx, dy, dz = d
    ref = (0.0, 1.0, 0.0) if abs(dx) < 1e-9 and abs(dy) < 1e-9 else (0.0, 0.0, 1.0)
    px = dy * ref[2] - dz * ref[1]
    py = dz * ref[0] - dx * ref[2]
    pz = dx * ref[1] - dy * ref[0]
    norm = math.sqrt(px * px + py * py + pz * pz)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0)
    return (px / norm, py / norm, pz / norm)


def _arc(p0: Point, p1: Point, curvature: float) -> tuple[Point, ...]:
    """Return points along a curve from ``p0`` to ``p1``.

    The curve is a quadratic Bézier curve, bent sideways by ``curvature`` times its
    length. With a curvature of 0, only the two ends are returned.
    """
    if curvature <= 0.0:
        return (p0, p1)
    d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    length = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    perp = _unit_perp(d)
    off = curvature * length
    ctrl = (
        (p0[0] + p1[0]) / 2 + perp[0] * off,
        (p0[1] + p1[1]) / 2 + perp[1] * off,
        (p0[2] + p1[2]) / 2 + perp[2] * off,
    )
    points = []
    for step in range(_SPOKE_ARC_SEGMENTS + 1):
        t = step / _SPOKE_ARC_SEGMENTS
        u = 1.0 - t
        a, b, c = u * u, 2 * u * t, t * t
        points.append(
            (
                a * p0[0] + b * ctrl[0] + c * p1[0],
                a * p0[1] + b * ctrl[1] + c * p1[1],
                a * p0[2] + b * ctrl[2] + c * p1[2],
            )
        )
    return tuple(points)


def _basic_endpoint_hover(e):
    """Return the hover text of a cause or effect if there is no projection."""
    return f"<b>{e.label}</b> ({e.direction}) · φ = {e.phi:.4g}"


def _basic_distinction_hover(n):
    """Return the hover text of a distinction if there is no projection."""
    return f"<b>{n.label}</b> · φ_d = {n.phi:.4g}"


def _purview_trace(
    endpoints, pos, theme, show_colorbar=True, hover_for=_basic_endpoint_hover
):
    go = require_plotly()
    hover = [hover_for(e) for e in endpoints]
    return go.Scatter3d(
        x=[pos[e.id][0] for e in endpoints],
        y=[pos[e.id][1] for e in endpoints],
        z=[pos[e.id][2] for e in endpoints],
        mode="markers+text",
        text=[e.label for e in endpoints],
        textposition="top center",
        textfont={
            "size": theme.text_size,
            "color": [
                theme.cause_color if e.direction == "cause" else theme.effect_color
                for e in endpoints
            ],
        },
        hovertext=hover,
        hoverinfo="text",
        marker={
            "size": rescale([e.phi for e in endpoints], *theme.node_size_range),
            "color": [e.phi for e in endpoints],
            "colorscale": theme.colorscale,
            "showscale": show_colorbar,
            "colorbar": {"title": "φ", "x": 1.02, "len": 0.6},
            "line": {"width": 1, "color": "rgba(0,0,0,0.5)"},
        },
        showlegend=False,
    )


def _mechanism_trace(nodes, pos, theme, hover_for=_basic_distinction_hover):
    go = require_plotly()
    hover = [hover_for(n) for n in nodes]
    return go.Scatter3d(
        x=[pos[n.id][0] for n in nodes],
        y=[pos[n.id][1] for n in nodes],
        z=[pos[n.id][2] for n in nodes],
        mode="text",
        text=[n.label for n in nodes],
        textfont={"size": theme.text_size},
        hovertext=hover,
        hoverinfo="text",
        showlegend=False,
    )


def _link_trace(paths, theme):
    go = require_plotly()
    xs, ys, zs = _segments(paths)
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line={"color": theme.edge_color, "width": 2 * theme.edge_width},
        hoverinfo="skip",
        showlegend=False,
    )


_RELATION_COLORBAR = {"title": "relation φ", "x": 1.14, "len": 0.6}


def _relation_colorscale(theme):
    """Return a scale of one color, from transparent for low φ to opaque for high φ."""
    r, g, b = theme.relation_rgb
    lo, hi = theme.relation_alpha_range
    return [[0.0, f"rgba({r}, {g}, {b}, {lo})"], [1.0, f"rgba({r}, {g}, {b}, {hi})"]]


def _basic_face_hover(face):
    """Return the hover text of a relation face if there is no projection."""
    return f"{face.degree}-face · φ = {face.phi:.4g}"


def _face_hover_fn(projection):
    """Return a function that gives the hover text of a relation face.

    The text has the degree, φ, the units that overlap, and each cause and effect in the
    face.
    """
    endpoint_by_id = {e.id: e for e in projection.endpoints}
    node_by_did = {n.id: n for n in projection.nodes}
    labels = projection.unit_labels

    def hover(face):
        endpoints = [endpoint_by_id[i] for i in face.endpoints]
        # The causes and effects of a face agree about the units they share.
        states = dict(
            zip(endpoints[0].purview, endpoints[0].specified_state, strict=True)
        )
        overlap = [states[unit] for unit in face.overlap]
        relata = "<br>".join(
            f"  {node_by_did[ep.distinction_id].label}: {ep.direction} {ep.label}"
            for ep in endpoints
        )
        return (
            f"<b>{face.degree}-face</b> · φ = {face.phi:.4g}"
            f"<br>overlap: {labels.label_string(face.overlap, overlap)}"
            f"<br>relata:<br>{relata}"
        )

    return hover


def _endpoint_hover_fn(projection):
    """Return a function that gives the hover text of a cause or effect.

    The text has the purview, its φ, and the distinction that it belongs to.
    """
    nodes_by_id = {n.id: n for n in projection.nodes}
    endpoints = projection.endpoints

    def hover(e):
        node = nodes_by_id[e.distinction_id]
        sibling = endpoints[e.id ^ 1]
        other = "effect" if e.direction == "cause" else "cause"
        return (
            f"<b>{e.label}</b> ({e.direction}) · φ = {e.phi:.4g}"
            f"<br>distinction {node.label} · φ_d = {node.phi:.4g}"
            f"<br>{other}: {sibling.label}"
        )

    return hover


def _distinction_hover_fn(projection):
    """Return a function that gives the hover text of a distinction.

    The text has the mechanism, φ_d, both purviews with their φ, and the sum of φ_r over
    the relations that contain the distinction.
    """
    endpoints = projection.endpoints

    def hover(node):
        cause = endpoints[2 * node.id]
        effect = endpoints[2 * node.id + 1]
        return (
            f"<b>{node.label}</b> · φ_d = {node.phi:.4g}"
            f"<br>cause: {cause.label} · φ = {cause.phi:.4g}"
            f"<br>effect: {effect.label} · φ = {effect.phi:.4g}"
            f"<br>Σφ_r = {node.sum_phi_relations:.4g}"
        )

    return hover


def _two_face_trace(
    faces,
    endpoint_pos,
    theme,
    show_colorbar=True,
    cmin=None,
    cmax=None,
    hover_for_face=_basic_face_hover,
):
    go = require_plotly()
    xs, ys, zs = _segments(tuple(endpoint_pos[i] for i in f.endpoints) for f in faces)
    # One color value per vertex, including the None separators.
    colors = [phi for f in faces for phi in [f.phi] * 3]
    hover = [hover_for_face(f) for f in faces for _ in range(3)]
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line={
            "color": colors,
            "colorscale": _relation_colorscale(theme),
            "cmin": cmin,
            "cmax": cmax,
            "width": 2 * theme.edge_width,
            "showscale": show_colorbar,
            "colorbar": _RELATION_COLORBAR,
        },
        hovertext=hover,
        hoverinfo="text",
        showlegend=False,
    )


def _three_face_trace(
    faces, endpoint_pos, theme, show_colorbar=True, cmin=None, cmax=None
):
    go = require_plotly()
    n = max(endpoint_pos) + 1
    xs = [endpoint_pos[i][0] for i in range(n)]
    ys = [endpoint_pos[i][1] for i in range(n)]
    zs = [endpoint_pos[i][2] for i in range(n)]
    return go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=[f.endpoints[0] for f in faces],
        j=[f.endpoints[1] for f in faces],
        k=[f.endpoints[2] for f in faces],
        intensity=[f.phi for f in faces],
        intensitymode="cell",
        colorscale=_relation_colorscale(theme),
        cmin=cmin,
        cmax=cmax,
        opacity=theme.face_opacity,
        showscale=show_colorbar,
        colorbar=_RELATION_COLORBAR,
        hoverinfo="skip",
    )


def _higher_face_trace(
    faces,
    endpoint_pos,
    theme,
    show_colorbar=True,
    cmin=None,
    cmax=None,
    hover_for_face=_basic_face_hover,
):
    """Draw relation faces as diamonds, connected by lines to their causes and effects.

    A diamond is at the mean position of these. It is larger and more opaque the higher φ
    is. The result has one trace for the diamonds and one for the lines.
    """
    go = require_plotly()
    hubs = []
    spoke_paths = []
    for face in faces:
        coords = [endpoint_pos[i] for i in face.endpoints]
        hub = (
            sum(c[0] for c in coords) / len(coords),
            sum(c[1] for c in coords) / len(coords),
            sum(c[2] for c in coords) / len(coords),
        )
        hubs.append((hub, face))
        spoke_paths.extend(_arc(hub, c, theme.spoke_curvature) for c in coords)
    hub_trace = go.Scatter3d(
        x=[h[0] for h, _ in hubs],
        y=[h[1] for h, _ in hubs],
        z=[h[2] for h, _ in hubs],
        mode="markers",
        marker={
            "size": rescale([f.phi for _, f in hubs], *theme.hub_size_range),
            "color": [f.phi for _, f in hubs],
            "colorscale": _relation_colorscale(theme),
            "cmin": cmin,
            "cmax": cmax,
            "symbol": "diamond",
            "showscale": show_colorbar,
            "colorbar": _RELATION_COLORBAR,
        },
        hovertext=[hover_for_face(f) for _, f in hubs],
        hoverinfo="text",
        showlegend=False,
    )
    xs, ys, zs = _segments(spoke_paths)
    spoke_trace = go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line={"color": theme.spoke_color, "width": theme.spoke_width},
        hoverinfo="skip",
        showlegend=False,
    )
    return [hub_trace, spoke_trace]


def render_hypergraph(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    geometry: HypergraphGeometry | None = None,
    show: tuple[str, ...] = _ELEMENTS,
    only_distinctions: set[int] | None = None,
    layout: str = "barycentric",
    show_colorbars: bool = True,
    degrees: tuple[int, ...] | int | None = None,
    star_min_degree: int = 2,
    incident_faces: bool = False,
) -> go.Figure:
    """Draw the causes, effects and relations of a structure in three dimensions.

    This is the ``"hypergraph"`` view of :func:`~pyphi.visualize.plot_ces`, which
    explains the figure. If ``projection.edges`` has only the strongest relations, the
    title says how many there are in all.

    Parameters
    ----------
    projection : CESProjection
        The structure, from :func:`~pyphi.visualize.project_ces`.
    theme : Theme
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.
    geometry, show, layout, degrees, star_min_degree
        As in :func:`~pyphi.visualize.plot_ces`.
    only_distinctions : set of int, optional
        Draw only these distinctions, given by their ``DistinctionNode.id``. Their
        positions are the same as in a figure of the whole structure, so that one can be
        drawn over the other. By default, all are drawn.
    show_colorbars : bool, optional
        Whether to show the color scales. Default True.
    incident_faces : bool, optional
        Which relation faces to draw with ``only_distinctions``. If True, those that
        contain at least one of the distinctions, as in a Φ-fold. If False, the default,
        those that contain no others.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If ``show`` or ``degrees`` has the wrong type.
    ValueError
        If ``show``, ``layout`` or ``star_min_degree`` is not one of the values accepted.
    """
    go = require_plotly()
    show = normalize_show(show, _ELEMENTS)
    degrees = normalize_degrees(degrees)
    check_star_min_degree(star_min_degree)
    if geometry is None:
        geometry = HypergraphGeometry()
    endpoint_pos, mechanism_pos = _positions_3d(projection, geometry, layout=layout)
    included = (
        set(range(len(projection.nodes)))
        if only_distinctions is None
        else set(only_distinctions)
    )
    endpoints = [e for e in projection.endpoints if e.distinction_id in included]
    nodes = [n for n in projection.nodes if n.id in included]
    keep = any if incident_faces else all
    faces = [
        f
        for f in projection.faces
        if keep(projection.endpoints[i].distinction_id in included for i in f.endpoints)
    ]
    if degrees is not None:
        faces = [f for f in faces if f.degree in degrees]
    two_faces = [f for f in faces if f.degree == 2 and star_min_degree > 2]
    three_faces = [f for f in faces if f.degree == 3 and star_min_degree > 3]
    higher_faces = [f for f in faces if f.degree >= star_min_degree]
    # All relation faces share one color scale, so color means absolute phi
    # across degrees; exactly one face class draws the shared colorbar.
    relation_phis = [f.phi for f in faces if math.isfinite(f.phi)]
    rel_cmin = min(relation_phis) if relation_phis else None
    rel_cmax = max(relation_phis) if relation_phis else None
    if not show_colorbars:
        bar_owner = None
    elif "two_faces" in show and two_faces:
        bar_owner = "two_faces"
    elif "three_faces" in show and three_faces:
        bar_owner = "three_faces"
    elif "higher_faces" in show and higher_faces:
        bar_owner = "higher_faces"
    else:
        bar_owner = None
    hover_for_face = _face_hover_fn(projection)
    traces = []
    if "purviews" in show:
        traces.append(
            _purview_trace(
                endpoints,
                endpoint_pos,
                theme,
                show_colorbars,
                hover_for=_endpoint_hover_fn(projection),
            )
        )
    if "mechanisms" in show:
        traces.append(
            _mechanism_trace(
                nodes,
                mechanism_pos,
                theme,
                hover_for=_distinction_hover_fn(projection),
            )
        )
    if "cause_effect_links" in show:
        traces.append(
            _link_trace(
                ((endpoint_pos[2 * n.id], endpoint_pos[2 * n.id + 1]) for n in nodes),
                theme,
            )
        )
    if "mechanism_purview_links" in show:
        traces.append(
            _link_trace(
                (
                    (
                        endpoint_pos[2 * n.id],
                        mechanism_pos[n.id],
                        endpoint_pos[2 * n.id + 1],
                    )
                    for n in nodes
                ),
                theme,
            )
        )
    if "two_faces" in show and two_faces:
        traces.append(
            _two_face_trace(
                two_faces,
                endpoint_pos,
                theme,
                show_colorbar=bar_owner == "two_faces",
                cmin=rel_cmin,
                cmax=rel_cmax,
                hover_for_face=hover_for_face,
            )
        )
    if "three_faces" in show and three_faces:
        traces.append(
            _three_face_trace(
                three_faces,
                endpoint_pos,
                theme,
                show_colorbar=bar_owner == "three_faces",
                cmin=rel_cmin,
                cmax=rel_cmax,
            )
        )
    if "higher_faces" in show and higher_faces:
        traces.extend(
            _higher_face_trace(
                higher_faces,
                endpoint_pos,
                theme,
                show_colorbar=bar_owner == "higher_faces",
                cmin=rel_cmin,
                cmax=rel_cmax,
                hover_for_face=hover_for_face,
            )
        )
    figure = go.Figure() if fig is None else fig
    figure.add_traces(traces)
    axis = {"visible": False}
    figure.update_layout(
        scene={
            "xaxis": axis,
            "yaxis": axis,
            "zaxis": axis,
            "aspectmode": "data",
        },
        paper_bgcolor=theme.background,
        font={"family": theme.font_family},
        showlegend=False,
    )
    total = projection.num_relations
    if total is not None and len(projection.edges) < total:
        figure.update_layout(
            title={
                "text": (f"strongest {len(projection.edges):,} of {total:,} relations"),
                "font": {"size": theme.text_size},
            }
        )
    return figure
