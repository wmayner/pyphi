"""The ``"matrix"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _pair_sums_from_edges(projection: CESProjection) -> np.ndarray:
    """Return the sum of φ_r over the relations in ``edges``, by pair of distinctions."""
    n = len(projection.nodes)
    sums = np.zeros((n, n))
    for e in projection.edges:
        relata = set(e.relata)
        if len(relata) == 1:
            (i,) = relata
            sums[i, i] += e.phi
        else:
            for a, b in combinations(sorted(relata), 2):
                sums[a, b] += e.phi
                sums[b, a] += e.phi
    return sums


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
        The structure, from :func:`~pyphi.visualize.project_ces`. If you made it yourself
        without ``pair_sum_phi``, its ``edges`` are taken to be all the relations.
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
    by_id = (
        _pair_sums_from_edges(projection)
        if projection.pair_sum_phi is None
        else np.array(projection.pair_sum_phi, dtype=float).reshape(n, n)
    )
    ids = [node.id for node in order]
    z = by_id[np.ix_(ids, ids)]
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
