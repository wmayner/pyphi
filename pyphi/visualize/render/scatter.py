"""The ``"scatter"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._labels import quantity_label
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.projection import DistinctionNode
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import color_scale
from pyphi.visualize.render.common import distinction_hover_text
from pyphi.visualize.render.common import marker_sizes
from pyphi.visualize.render.common import spread_coincident
from pyphi.visualize.render.common import structure_title
from pyphi.visualize.render.embedding import membership
from pyphi.visualize.render.embedding import pca_embed
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _coordinates(nodes: tuple[DistinctionNode, ...]) -> np.ndarray:
    """Return the first two principal components of the units in each distinction.

    They are computed from which units are in the mechanism, the cause purview and the
    effect purview. The same structure always gives the same coordinates. Distinctions
    that would have the same position are moved apart, onto a small circle.
    """
    units = [
        membership([n.mechanism for n in nodes]),
        membership([n.cause_purview for n in nodes]),
        membership([n.effect_purview for n in nodes]),
    ]
    coordinates = pca_embed(np.hstack(units), n_components=2)
    return spread_coincident(
        coordinates, 0.03 * (np.ptp(coordinates, axis=0).max() or 1)
    )


def render_scatter(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
    *,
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
    figure = require_plotly().Figure() if fig is None else fig
    sizes = marker_sizes(projection, theme, size_by)
    # The largest come first, so that they don't hide the others.
    ids = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    nodes = [projection.nodes[i] for i in ids]
    coordinates = _coordinates(projection.nodes)[ids]
    # Whether the units of the purviews include, and are included in, those of another
    # distinction.
    groups = {
        (True, False): ("contain another's", theme.accent_color),
        (False, True): ("contained in another's", theme.warning_color),
        (True, True): ("both", theme.highlight_color),
        (False, False): ("no inclusion", theme.neutral_color),
    }
    group_of = [(n.includes, n.included) for n in nodes]
    if color_by == "role":
        colors = {"color": [groups[group][1] for group in group_of]}
    else:
        values = [getattr(n, color_by) for n in nodes]
        colors = color_scale(values, CHANNEL_TITLES[color_by], theme.colorscale)
    related = [n.id in projection.related for n in nodes]
    figure.add_scatter(
        x=coordinates[:, 0],
        y=coordinates[:, 1],
        mode="markers+text",
        text=[n.label for n in nodes],
        textposition="top center",
        hovertext=[distinction_hover_text(projection, n) for n in nodes],
        hoverinfo="text",
        marker={
            "opacity": 1,
            "size": [sizes[i] for i in ids],
            "symbol": ["circle" if x else "diamond-open" for x in related],
            "line": {"width": 1, "color": "rgba(0, 0, 0, 0.5)"},
            **colors,
        },
        showlegend=False,
    )
    if color_by == "role":
        for group, (name, color) in groups.items():
            if group in group_of:
                # Without a point, this only adds an entry to the legend.
                figure.add_scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker={"size": 10, "color": color},
                    name=name,
                    showlegend=True,
                )
        figure.update_layout(legend_title="Units of the purviews")
    details = "Distinctions of similar units are near each other."
    if size_by:
        details = f"Size: {quantity_label(CHANNEL_TITLES[size_by])}. {details}"
    if not all(related):
        details += " ◇ not related to another."
    finish(figure, theme, structure_title(projection), details=details)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, scaleanchor="x")
    return figure
