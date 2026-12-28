"""The ``"scatter"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.common import distinction_hover_text
from pyphi.visualize.render.common import rescale
from pyphi.visualize.render.common import spread_coincident
from pyphi.visualize.render.embedding import pca_embed
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _pca_coords(projection: CESProjection) -> list[tuple[float, float]]:
    """Return the first two principal components of the units in each distinction.

    They are computed from which units are in the mechanism, the cause purview and the
    effect purview. The same structure always gives the same coordinates. Distinctions
    that would have the same position are moved apart, onto a small circle.
    """
    units = sorted(
        {
            u
            for n in projection.nodes
            for u in (*n.mechanism, *n.cause_purview, *n.effect_purview)
        }
    )
    column = {u: k for k, u in enumerate(units)}
    width = len(units)
    members = np.zeros((len(projection.nodes), 3 * width))
    for n in projection.nodes:
        subsets = (n.mechanism, n.cause_purview, n.effect_purview)
        for block, subset in enumerate(subsets):
            for u in subset:
                members[n.id, block * width + column[u]] = 1.0
    coords = pca_embed(members, n_components=2)
    span = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1]))) or 1.0
    spread = spread_coincident(coords, 0.03 * span)
    return [(float(x), float(y)) for x, y in spread]


def _role(node) -> str:
    if node.includes and node.included:
        return "extended"
    if node.includes:
        return "includes"
    if node.included:
        return "included"
    return "none"


def _connected(projection: CESProjection) -> set[int]:
    """Return the ids of the distinctions that have a relation with at least one other.

    If ``projection.related`` is ``None``, ``projection.edges`` are taken to be all the
    relations.
    """
    if projection.related is not None:
        return set(projection.related)
    connected: set[int] = set()
    for e in projection.edges:
        relata = set(e.relata)
        if len(relata) > 1:
            connected |= relata
    return connected


def render_scatter(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    size_by: str | None = "sum_phi_relations",
    color_by: str = "role",
) -> go.Figure:
    """Draw which distinctions of a structure consist of similar units.

    This is the ``"scatter"`` view of :func:`~pyphi.visualize.plot_ces`, which explains
    the figure. It covers every relation of the structure, however many are in
    ``projection.edges``.

    Parameters
    ----------
    projection : CESProjection
        The structure, from :func:`~pyphi.visualize.project_ces`.
    theme : Theme
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.
    size_by, color_by
        As in :func:`~pyphi.visualize.plot_ces`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    check_choice("size_by", size_by, (None, *CHANNEL_TITLES))
    check_choice("color_by", color_by, ("role", *CHANNEL_TITLES))
    nodes = projection.nodes
    coords = _pca_coords(projection)
    connected = _connected(projection)
    roles = [_role(n) for n in nodes]
    if color_by == "role":
        palette = dict(theme.role_colors)
        marker_color = {"color": [palette[r] for r in roles]}
    else:
        marker_color = {
            "color": [getattr(n, color_by) for n in nodes],
            "colorscale": theme.colorscale,
            "colorbar": {"title": CHANNEL_TITLES[color_by]},
        }
    smin, smax = theme.node_size_range
    sizes = (
        [(smin + smax) / 2.0] * len(nodes)
        if size_by is None
        else rescale([getattr(n, size_by) for n in nodes], smin, smax)
    )
    hover = [
        distinction_hover_text(projection, n, role=role)
        for n, role in zip(nodes, roles, strict=True)
    ]
    trace = go.Scatter(
        x=[coords[n.id][0] for n in nodes],
        y=[coords[n.id][1] for n in nodes],
        mode="markers+text",
        text=[n.label for n in nodes],
        textposition="top center",
        hovertext=hover,
        hoverinfo="text",
        marker={
            "size": sizes,
            "symbol": ["circle" if n.id in connected else "diamond-open" for n in nodes],
            "line": {"width": 1, "color": "rgba(0,0,0,0.5)"},
            **marker_color,
        },
        showlegend=False,
    )
    figure = go.Figure() if fig is None else fig
    figure.add_trace(trace)
    figure.update_layout(
        plot_bgcolor=theme.background,
        paper_bgcolor=theme.background,
        font={"family": theme.font_family},
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return figure
