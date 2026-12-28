"""The ``"lattice"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.projection import InclusionOrder
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.common import distinction_hover_text
from pyphi.visualize.render.common import rescale
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

_N_BARYCENTRIC_SWEEPS = 4


def _spread(order: dict[int, list[int]]) -> dict[int, tuple[float, float]]:
    """Place the distinctions of each rank evenly on a horizontal line at that height."""
    positions: dict[int, tuple[float, float]] = {}
    for rank, members in order.items():
        width = len(members) - 1
        for k, i in enumerate(members):
            positions[i] = (k - width / 2.0, float(rank))
    return positions


def _spread_level(
    rank: int, members: list[int], positions: dict[int, tuple[float, float]]
) -> None:
    """Set the positions of the distinctions of one rank."""
    width = len(members) - 1
    y = float(rank)
    for k, i in enumerate(members):
        positions[i] = (k - width / 2.0, y)


def _positions(
    projection: CESProjection,
    inclusion: InclusionOrder,
    layout: str = "barycentric",
    rank: str = "chain",
) -> dict[int, tuple[float, float]]:
    """Return the position of each distinction.

    Height is the inclusion rank (``rank="chain"``) or the number of units
    (``rank="size"``). From left to right, distinctions at the same height are in the
    order of their labels (``layout="sorted"``), or in one that puts them near those they
    are connected to, so that fewer lines cross (``layout="barycentric"``).
    """
    check_choice("layout", layout, ("barycentric", "sorted"))
    check_choice("rank", rank, ("chain", "size"))
    levels = inclusion.rank if rank == "chain" else inclusion.size
    by_rank: dict[int, list[int]] = defaultdict(list)
    for node in projection.nodes:
        by_rank[levels[node.id]].append(node.id)
    order = {
        lvl: sorted(members, key=lambda i: projection.nodes[i].label)
        for lvl, members in by_rank.items()
    }
    xs = _spread(order)
    if layout == "sorted":
        return xs
    neighbors: dict[int, list[int]] = defaultdict(list)
    for a, cov in enumerate(inclusion.covers):
        for b in cov:
            neighbors[a].append(b)
            neighbors[b].append(a)
    ranks = sorted(order)
    for sweep in range(_N_BARYCENTRIC_SWEEPS):
        sweep_ranks = ranks if sweep % 2 == 0 else list(reversed(ranks))
        # The first level in the sweep direction stays fixed as the anchor.
        for level in sweep_ranks[1:]:
            key = {
                i: (
                    (
                        sum(xs[j][0] for j in neighbors[i]) / len(neighbors[i])
                        if neighbors[i]
                        else xs[i][0]
                    ),
                    projection.nodes[i].label,
                )
                for i in order[level]
            }
            order[level] = sorted(order[level], key=key.__getitem__)
            _spread_level(level, order[level], xs)
    return xs


def _node_sizes(
    projection: CESProjection, theme: Theme, size_by: str | None
) -> list[float]:
    smin, smax = theme.node_size_range
    if size_by is None:
        return [(smin + smax) / 2.0] * len(projection.nodes)
    return rescale([getattr(n, size_by) for n in projection.nodes], smin, smax)


def render_lattice(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    layout: str = "barycentric",
    order: str = "mechanism",
    rank: str = "chain",
    size_by: str | None = "sum_phi_relations",
    color_by: str = "phi",
) -> go.Figure:
    """Draw which distinctions of a structure include which others.

    This is the ``"lattice"`` view of :func:`~pyphi.visualize.plot_ces`, which explains
    the figure.

    Parameters
    ----------
    projection : CESProjection
        The structure, from :func:`~pyphi.visualize.project_ces`.
    theme : Theme
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.
    layout, order, rank, size_by, color_by
        As in :func:`~pyphi.visualize.plot_ces`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    check_choice("size_by", size_by, (None, *CHANNEL_TITLES))
    check_choice("color_by", color_by, tuple(CHANNEL_TITLES))
    inclusion = projection.inclusion(order)
    pos = _positions(projection, inclusion, layout=layout, rank=rank)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for a, cov in enumerate(inclusion.covers):
        for b in cov:
            edge_x += [pos[a][0], pos[b][0], None]
            edge_y += [pos[a][1], pos[b][1], None]

    hover = [distinction_hover_text(projection, n) for n in projection.nodes]
    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={"color": theme.edge_color, "width": theme.edge_width},
        hoverinfo="skip",
        showlegend=False,
    )
    node_trace = go.Scatter(
        x=[pos[n.id][0] for n in projection.nodes],
        y=[pos[n.id][1] for n in projection.nodes],
        mode="markers+text",
        text=[n.label for n in projection.nodes],
        textposition="top center",
        hovertext=hover,
        hoverinfo="text",
        marker={
            "size": _node_sizes(projection, theme, size_by),
            "color": [getattr(n, color_by) for n in projection.nodes],
            "colorscale": theme.colorscale,
            "colorbar": {"title": CHANNEL_TITLES[color_by]},
            "line": {"width": 1, "color": "rgba(0,0,0,0.5)"},
        },
        showlegend=False,
    )
    figure = go.Figure() if fig is None else fig
    figure.add_traces([edge_trace, node_trace])
    figure.update_layout(
        plot_bgcolor=theme.background,
        paper_bgcolor=theme.background,
        font={"family": theme.font_family},
        xaxis={"visible": False},
        yaxis={
            "title": (
                "inclusion rank"
                if rank == "chain"
                else order.replace("_", "-") + " size"
            ),
            "dtick": 1,
        },
    )
    return figure
