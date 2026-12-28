"""The ``"lattice"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean
from typing import TYPE_CHECKING

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._labels import quantity_label
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import color_scale
from pyphi.visualize.render.common import distinction_hover_text
from pyphi.visualize.render.common import marker_sizes
from pyphi.visualize.render.common import structure_title
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

_SWEEPS = 4


def _positions(
    projection: CESProjection, order: str, rank: str, layout: str
) -> list[tuple[float, int]]:
    """Return the position of each distinction.

    Height is the inclusion rank (``rank="chain"``) or the number of units
    (``rank="size"``). From left to right, distinctions at the same height are in the
    order of their units (``layout="sorted"``), or in one that puts them near those they
    are connected to, so that fewer lines cross (``layout="barycentric"``).
    """
    inclusion = projection.inclusion(order)
    heights = inclusion.rank if rank == "chain" else inclusion.size
    mechanisms = [(len(n.mechanism), n.mechanism) for n in projection.nodes]
    rows: dict[int, list[int]] = defaultdict(list)
    for i in sorted(range(len(mechanisms)), key=mechanisms.__getitem__):
        rows[heights[i]].append(i)
    x: dict[int, float] = {}

    def spread(row: list[int]) -> None:
        x.update((i, k - (len(row) - 1) / 2) for k, i in enumerate(row))

    for row in rows.values():
        spread(row)
    if layout == "barycentric":
        connected: dict[int, list[int]] = {i: [] for i in x}
        for a, covered in enumerate(inclusion.covers):
            for b in covered:
                connected[a].append(b)
                connected[b].append(a)

        def center(i: int) -> float:
            return fmean(x[j] for j in connected[i]) if connected[i] else x[i]

        for sweep in range(_SWEEPS):
            # Up and down in turn. The row where a sweep starts stays as it is.
            for height in sorted(rows, reverse=sweep % 2 == 1)[1:]:
                rows[height].sort(key=lambda i: (center(i), mechanisms[i]))
                spread(rows[height])
    return [(x[i], heights[i]) for i in range(len(heights))]


def render_lattice(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    *,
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
    figure = require_plotly().Figure() if fig is None else fig
    positions = _positions(projection, order, rank, layout)
    lines = [
        point
        for a, covered in enumerate(projection.inclusion(order).covers)
        for b in covered
        for point in (positions[a], positions[b], (None, None))
    ]
    nodes = projection.nodes
    figure.add_scatter(
        x=[x for x, _ in lines],
        y=[y for _, y in lines],
        mode="lines",
        line={"color": theme.edge_color, "width": theme.edge_width},
        hoverinfo="skip",
        showlegend=False,
    )
    figure.add_scatter(
        x=[x for x, _ in positions],
        y=[y for _, y in positions],
        mode="markers+text",
        text=[n.label for n in nodes],
        textposition="top center",
        hovertext=[distinction_hover_text(projection, n) for n in nodes],
        hoverinfo="text",
        cliponaxis=False,
        marker={
            "opacity": 1,
            "size": marker_sizes(projection, theme, size_by),
            "line": {"width": 1, "color": "rgba(0, 0, 0, 0.5)"},
            **color_scale(
                [getattr(n, color_by) for n in nodes],
                CHANNEL_TITLES[color_by],
                theme.colorscale,
            ),
        },
        showlegend=False,
    )
    details = []
    if size_by:
        details.append(f"Size: {quantity_label(CHANNEL_TITLES[size_by])}.")
    of_mechanisms = order == "mechanism"
    if lines and of_mechanisms:
        details.append("Lines connect a mechanism to those contained in it.")
    elif lines:
        details.append("Lines connect purviews to those contained in them.")
    finish(figure, theme, structure_title(projection), details=" ".join(details))
    figure.update_xaxes(visible=False)
    if rank == "chain":
        height = "level of inclusion"
    else:
        height = f"units in the {'mechanism' if of_mechanisms else 'purviews'}"
    levels = sorted({y for _, y in positions})
    figure.update_yaxes(title=height, tickvals=levels, zeroline=False)
    if fig is None:
        # The rows are centered at 0. The labels of the outer markers need some room.
        reach = max(abs(x) for x, _ in positions) or 1
        reach *= 1.1 + 0.013 * max(len(n.label) for n in nodes)
        figure.update_xaxes(range=[-reach, reach])
    return figure
