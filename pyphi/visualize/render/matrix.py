"""The ``"matrix"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from collections import Counter

import numpy as np

from pyphi._optional import go
from pyphi.visualize._plotly import NAMES
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import color_scale
from pyphi.visualize.render.common import structure_title
from pyphi.visualize.theme import Theme


def _distinct(labels: list[str]) -> list[str]:
    """Return labels with a number after each repeated one, so that all are different."""
    seen: Counter[str] = Counter()
    names = []
    for label in labels:
        seen[label] += 1
        names.append(label if seen[label] == 1 else f"{label} ({seen[label]})")
    return names


def render_matrix(
    projection: CESProjection, theme: Theme, fig: go.Figure | None = None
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
        Colors, sizes, and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    figure = go.Figure() if fig is None else fig
    nodes = sorted(projection.nodes, key=lambda n: (len(n.mechanism), n.mechanism))
    ids = [n.id for n in nodes]
    names = _distinct([n.label for n in nodes])
    sums = np.asarray(projection.pair_sum_phi, dtype=float)[np.ix_(ids, ids)]
    colors = color_scale(sums.ravel().tolist(), "Σφ_r", theme.colorscale)
    figure.add_heatmap(
        x=names,
        y=names,
        z=sums,
        zmin=colors["cmin"],
        zmax=colors["cmax"],
        colorscale=colors["colorscale"],
        colorbar=colors["colorbar"],
        hovertemplate="%{y} and %{x}<br>Σφ<sub>r</sub> = %{z:.4g}<extra></extra>",
    )
    details = "Relations that contain both distinctions. Diagonal: self-relations."
    finish(figure, theme, structure_title(projection), details=details)
    # Names that are wider than a column end at it. By default, they begin at it and run
    # into the color bar.
    wide = len(names) * max(map(len, names), default=0) > 90
    figure.update_xaxes(constrain="domain", tickangle=-45 if wide else None, **NAMES)
    figure.update_yaxes(
        autorange="reversed", scaleanchor="x", constrain="domain", **NAMES
    )
    return figure
