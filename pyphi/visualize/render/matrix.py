"""The ``"matrix"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def render_matrix(
    projection: CESProjection,
    theme: Theme,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Draw how strongly each pair of distinctions is related.

    This is the ``"matrix"`` view of :func:`~pyphi.visualize.plot_ces`, which explains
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

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    order = sorted(projection.nodes, key=lambda n: (len(n.mechanism), n.label))
    labels = [n.label for n in order]
    n = len(order)
    ids = [node.id for node in order]
    z = projection.pair_sum_phi[np.ix_(ids, ids)]
    hover = [
        [f"{labels[r]} · {labels[c]}<br>Σφ_r = {z[r, c]:.4g}" for c in range(n)]
        for r in range(n)
    ]
    trace = go.Heatmap(
        z=z,
        x=labels,
        y=labels,
        colorscale=theme.colorscale,
        colorbar={"title": "Σφ_r"},
        hovertext=hover,
        hoverinfo="text",
    )
    figure = go.Figure() if fig is None else fig
    figure.add_trace(trace)
    figure.update_layout(
        plot_bgcolor=theme.background,
        paper_bgcolor=theme.background,
        font={"family": theme.font_family},
        yaxis={"autorange": "reversed"},
    )
    return figure
