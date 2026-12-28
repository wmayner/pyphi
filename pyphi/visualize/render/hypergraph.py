"""The ``"hypergraph"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Collection
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._labels import hover_text
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.projection import DistinctionNode
from pyphi.visualize.projection import RelationFaceEdge
from pyphi.visualize.render._hypergraph_layout import HypergraphGeometry
from pyphi.visualize.render._hypergraph_layout import positions_3d
from pyphi.visualize.render.common import color_scale
from pyphi.visualize.render.common import distinction_hover_text
from pyphi.visualize.render.common import rescale
from pyphi.visualize.render.common import spread_coincident
from pyphi.visualize.render.common import structure_title
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

ELEMENTS = (
    "purviews",
    "mechanisms",
    "cause_effect_links",
    "mechanism_purview_links",
    "two_faces",
    "three_faces",
    "higher_faces",
)
"""What the view can show, for the argument ``show``."""

# The direction from which the scene is seen: from the front, so that causes are on the
# left and effects on the right, and slightly from above.
_VIEW = np.array([0.27, -0.88, 0.39])

# Points on each curved line; more make it smoother.
_ARC_SEGMENTS = 8

# Plotly draws traces with an opacity below 1 last and in their order, each over those
# before. So nothing hides points and labels that have this opacity and come last.
_ON_TOP = 0.99


def _xyz(points: np.ndarray) -> dict[str, np.ndarray]:
    """Return points as arguments of a trace: one array for each coordinate.

    Single precision is enough for a picture and halves the size of the figure.
    """
    return dict(zip("xyz", points.reshape(-1, 3).T.astype(np.float32), strict=True))


def _joined(paths: np.ndarray) -> np.ndarray:
    """Return the points of all paths one after the other, with a gap after each path."""
    gaps = np.full((len(paths), 1, 3), np.nan)
    return np.concatenate([paths, gaps], axis=1).reshape(-1, 3)


def _arcs(starts: np.ndarray, ends: np.ndarray, curvature: float) -> np.ndarray:
    """Return paths between points, bent sideways by ``curvature`` times their length.

    With a curvature of 0, a path has only its two ends.
    """
    if not curvature:
        return np.stack([starts, ends], axis=1)
    along = ends - starts
    x, y, z = along.T
    flat = np.zeros(len(along))
    # Horizontal and perpendicular to the line. Any direction does for a vertical one.
    vertical = (x == 0) & (y == 0)
    sideways = np.column_stack([np.where(vertical, z, y), -x, flat])
    lengths = np.linalg.norm(sideways, axis=1)
    sideways *= (np.linalg.norm(along, axis=1) / np.where(lengths, lengths, 1))[:, None]
    middle = (starts + ends) / 2 + curvature * sideways
    t = np.linspace(0, 1, _ARC_SEGMENTS + 1)[:, None]
    return (
        (1 - t) ** 2 * starts[:, None]
        + 2 * t * (1 - t) * middle[:, None]
        + t**2 * ends[:, None]
    )


def _lines(paths: np.ndarray, color: str, width: float) -> Any:
    """Return lines of one color, fainter the more there are.

    The alpha of the color becomes the opacity of the whole trace. In three dimensions,
    Plotly lets only the latter show what is behind a line.
    """
    rgba = re.fullmatch(r"rgba\((.*),([^,]*)\)", color)
    alpha = float(rgba[2]) if rgba else 1.0
    return require_plotly().Scatter3d(
        **_xyz(_joined(paths)),
        mode="lines",
        line={"color": f"rgb({rgba[1]})" if rgba else color, "width": width},
        opacity=alpha * max(0.07, math.sqrt(30 / max(30, len(paths)))),
        hoverinfo="skip",
        showlegend=False,
    )


def _purviews(
    projection: CESProjection,
    nodes: Sequence[DistinctionNode],
    positions: np.ndarray,
    theme: Theme,
    show_scale: bool,
) -> Any:
    """Return the causes and effects of some distinctions."""
    ids = [2 * node.id + k for node in nodes for k in (0, 1)]
    endpoints = [projection.endpoints[i] for i in ids]
    phis = [e.phi for e in endpoints]
    all_phis = [e.phi for e in projection.endpoints]
    colors = {"cause": theme.cause_color, "effect": theme.effect_color}
    hovertext = []
    for e in endpoints:
        node = projection.nodes[e.distinction_id]
        other = projection.endpoints[e.id ^ 1]
        values = {
            "φ": e.phi,
            "distinction": node.label,
            "φ_d": node.phi,
            other.direction: other.label,
        }
        hovertext.append(hover_text(f"{e.label} ({e.direction})", values))
    return require_plotly().Scatter3d(
        **_xyz(positions[ids]),
        mode="markers+text",
        text=[e.label for e in endpoints],
        textposition="top center",
        textfont={
            "size": theme.text_size,
            "color": [colors[e.direction] for e in endpoints],
        },
        hovertext=hovertext,
        hoverinfo="text",
        opacity=_ON_TOP,
        marker={
            "opacity": 1,
            "size": rescale(phis, *theme.node_size_range, all_phis),
            "line": {"width": 1, "color": "rgba(0, 0, 0, 0.5)"},
            **color_scale(
                phis, "φ", theme.colorscale, show_scale, all_phis, y=0.75, len=0.5
            ),
        },
        showlegend=False,
    )


def _face_hover_text(projection: CESProjection, face: RelationFaceEdge) -> str:
    """Return the text shown when the pointer is over a relation face, as HTML."""
    relata = [projection.endpoints[i] for i in face.endpoints]
    # The causes and effects of a face agree about the units that they share.
    state = dict(zip(relata[0].purview, relata[0].specified_state or (), strict=True))
    purview = projection.unit_labels.label_string(
        face.overlap, [state[unit] for unit in face.overlap]
    )
    return hover_text(
        f"{purview} (relation face)",
        {"φ_r": face.phi, "degree": face.degree}
        | {
            f"{projection.nodes[e.distinction_id].label}, {e.direction}": e.label
            for e in relata
        },
    )


def _centers(
    faces: Sequence[RelationFaceEdge], positions: np.ndarray
) -> dict[tuple[int, ...], np.ndarray]:
    """Return the place of the diamond of each face, by the face's ``endpoints``.

    It is in the middle of the causes and effects, or a little beside it if the diamond
    of another face would be in the same place.
    """
    if not faces:
        return {}
    centers = np.array([positions[list(f.endpoints)].mean(axis=0) for f in faces])
    centers = spread_coincident(centers, 0.02 * np.ptp(positions, axis=0).max())
    return {f.endpoints: center for f, center in zip(faces, centers, strict=True)}


def _faces(
    projection: CESProjection,
    faces: dict[str, list[RelationFaceEdge]],
    positions: np.ndarray,
    centers: dict[tuple[int, ...], np.ndarray],
    theme: Theme,
    all_phis: Sequence[float],
) -> tuple[list[Any], list[Any]]:
    """Return the lines and triangles of relation faces, and the diamonds.

    The higher their φ_r, the less transparent they are. ``all_phis`` has the φ_r of all
    faces in the figure, with which these are compared, and ``centers`` the places of all
    diamonds.
    """
    go = require_plotly()

    def colors(group: list[RelationFaceEdge], multiplied: bool = True) -> list[str]:
        """Return a color for each face.

        Plotly expects that the colors of lines and points in three dimensions are
        multiplied by their alpha. Without that, a faint point brightens what is behind
        it.
        """
        alphas = rescale([f.phi for f in group], *theme.relation_alpha_range, all_phis)
        return [
            "rgba({:.0f}, {:.0f}, {:.0f}, {:.3f})".format(
                *(c * (a if multiplied else 1) for c in theme.relation_rgb), a
            )
            for a in alphas
        ]

    lines: list[Any] = []
    diamonds: list[Any] = []
    if group := faces["two_faces"]:
        # Each line has two ends and a gap.
        line = go.Scatter3d(
            **_xyz(_joined(positions[[f.endpoints for f in group]])),
            mode="lines",
            line={
                "width": 2 * theme.edge_width,
                "color": [c for c in colors(group) for _ in range(3)],
            },
            hovertext=[t for f in group for t in [_face_hover_text(projection, f)] * 3],
            hoverinfo="text",
            showlegend=False,
        )
        lines.append(line)
    if group := faces["three_faces"]:
        corners = np.array([f.endpoints for f in group]).T
        triangles = go.Mesh3d(
            **_xyz(positions),
            **dict(zip("ijk", corners, strict=True)),
            facecolor=colors(group, multiplied=False),
            opacity=theme.face_opacity,
            hoverinfo="skip",
        )
        lines.append(triangles)
    if group := faces["higher_faces"]:
        places = np.array([centers[f.endpoints] for f in group])
        starts = np.repeat(places, [f.degree for f in group], axis=0)
        ends = positions[[i for f in group for i in f.endpoints]]
        spokes = _arcs(starts, ends, theme.spoke_curvature)
        lines.append(_lines(spokes, theme.spoke_color, theme.spoke_width))
        diamond = go.Scatter3d(
            **_xyz(places),
            mode="markers",
            marker={
                "symbol": "diamond",
                "opacity": 1,
                "line": {"width": 0},
                "size": rescale([f.phi for f in group], *theme.hub_size_range, all_phis),
                "color": colors(group),
            },
            hovertext=[_face_hover_text(projection, f) for f in group],
            hoverinfo="text",
            showlegend=False,
        )
        diamonds.append(diamond)
    return lines, diamonds


def _scene(points: np.ndarray) -> dict[str, Any]:
    """Return axes and a camera with which all points are in the picture.

    All axes have the same length, which keeps the proportions, also of a flat structure.
    """
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    points = points - center
    # With some room, because Plotly doesn't draw what is outside the axes.
    reach = 1.01 * (np.linalg.norm(points, axis=1).max() or 1)
    toward = _VIEW / np.linalg.norm(_VIEW)
    right = np.array([-toward[1], toward[0], 0]) / np.hypot(*toward[:2])
    x, y, depth = np.array([right, np.cross(toward, right), toward]) @ points.T
    # Plotly's camera sees 45° from the bottom to the top of the picture, and more to the
    # sides, because pictures are wider than high. The labels need some of that.
    distance = (depth + np.maximum(abs(x) / 1.4, abs(y)) / 0.35).max()
    eye = toward * max(distance / (2 * reach), 0.6)
    axes = {
        f"{axis}axis": {"visible": False, "range": [c - reach, c + reach]}
        for axis, c in zip("xyz", center, strict=True)
    }
    camera = {"eye": dict(zip("xyz", eye, strict=True))}
    return {**axes, "aspectmode": "cube", "camera": camera}


def _muted(theme: Theme) -> Theme:
    """Return a theme that draws everything in the neutral color or in pale gray."""
    neutral = theme.neutral_color
    return dataclasses.replace(
        theme,
        colorscale=[[0, neutral], [1, neutral]],
        text_color=neutral,
        cause_color=neutral,
        effect_color=neutral,
        edge_color="rgba(150, 150, 150, 0.3)",
        spoke_color="rgba(150, 150, 150, 0.2)",
        face_opacity=theme.face_opacity / 4,
        relation_rgb=(170, 170, 170),
        relation_alpha_range=(0.0, 0.3),
    )


def render_hypergraph(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    *,
    geometry: HypergraphGeometry | None = None,
    show: Collection[str] = ELEMENTS,
    layout: str = "barycentric",
    degrees: Collection[int] | None = None,
    star_min_degree: int = 2,
    highlight: tuple[Collection[int], Collection[frozenset[int]]] | None = None,
    title: str | None = None,
) -> go.Figure:
    """Draw the causes, effects and relations of a structure in three dimensions.

    This is the ``"hypergraph"`` view of :func:`~pyphi.visualize.plot_ces`, which
    explains the figure.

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
    highlight : tuple of collection of int and collection of frozenset of int, optional
        The distinctions to draw in color, by their ``DistinctionNode.id``, and the
        relations, each as the set of its distinctions. The rest is gray. By default,
        everything is in color.
    title : str, optional
        By default, the numbers of distinctions and relations.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    purview_at, mechanism_at = positions_3d(
        projection, geometry or HypergraphGeometry(), layout=layout
    )

    def form(face: RelationFaceEdge) -> str:
        if face.degree >= star_min_degree:
            return "higher_faces"
        return "two_faces" if face.degree == 2 else "three_faces"

    nodes = projection.nodes
    faces = [
        face
        for face in projection.faces
        if form(face) in show and (degrees is None or face.degree in degrees)
    ]
    parts = [(theme, nodes, faces)]
    if highlight is not None:
        chosen, relations = highlight
        gray, in_color = [], []
        for face in faces:
            relation = frozenset(i // 2 for i in face.endpoints)
            (in_color if relation in relations else gray).append(face)
        parts = [
            (_muted(theme), [n for n in nodes if n.id not in chosen], gray),
            (theme, [n for n in nodes if n.id in chosen], in_color),
        ]

    all_phis = [face.phi for face in faces]
    centers = _centers([f for f in faces if form(f) == "higher_faces"], purview_at)
    lines: list[Any] = []
    points: list[Any] = []
    for colors, some_nodes, some_faces in parts:
        groups: dict[str, list[RelationFaceEdge]] = {name: [] for name in ELEMENTS[4:]}
        for face in some_faces:
            groups[form(face)].append(face)
        face_lines, diamonds = _faces(
            projection, groups, purview_at, centers, colors, all_phis
        )
        lines += face_lines
        points += diamonds
        if not some_nodes:
            continue
        ids = np.array([node.id for node in some_nodes])
        causes, effects = purview_at[2 * ids], purview_at[2 * ids + 1]
        links = {
            "cause_effect_links": [causes, effects],
            "mechanism_purview_links": [causes, mechanism_at[ids], effects],
        }
        lines += [
            _lines(np.stack(path, axis=1), colors.edge_color, 2 * colors.edge_width)
            for name, path in links.items()
            if name in show
        ]
        if "purviews" in show:
            points.append(
                _purviews(projection, some_nodes, purview_at, colors, colors is theme)
            )
        if "mechanisms" in show:
            labels = go.Scatter3d(
                **_xyz(mechanism_at[ids]),
                mode="text",
                text=[node.label for node in some_nodes],
                textfont={"size": theme.text_size, "color": colors.text_color},
                hovertext=[distinction_hover_text(projection, n) for n in some_nodes],
                hoverinfo="text",
                opacity=_ON_TOP,
                showlegend=False,
            )
            points.append(labels)

    figure = go.Figure() if fig is None else fig
    figure.add_traces(lines + points)
    details = []
    if "purviews" in show:
        details.append(f'<span style="color: {theme.cause_color}">causes</span>')
        details.append(f'<span style="color: {theme.effect_color}">effects</span>')
    if any(form(face) == "higher_faces" for face in faces):
        details.append("◆ relation faces")
    if highlight is not None:
        rest = "the rest of the structure"
        details.append(f'<span style="color: {theme.neutral_color}">{rest}</span>')
    if faces:
        low, high = theme.relation_alpha_range
        red, green, blue = theme.relation_rgb
        scale = [
            [k, f"rgba({red}, {green}, {blue}, {a})"] for k, a in ((0, low), (1, high))
        ]
        # Without a point: only the color bar.
        figure.add_scatter3d(
            **_xyz(np.full((1, 3), np.nan)),
            mode="markers",
            marker=color_scale([0], "φ_r", scale, True, all_phis, y=0.25, len=0.5),
            hoverinfo="skip",
            showlegend=False,
        )
    title = title or structure_title(projection, shown=len(projection.edges))
    finish(figure, theme, title, details=" · ".join(details))
    figure.update_layout(margin={"l": 0, "r": 0, "b": 0})
    if fig is None:
        figure.update_layout(scene=_scene(np.concatenate([purview_at, mechanism_at])))
    return figure
