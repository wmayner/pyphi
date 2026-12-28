"""The ``"spectrum"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyphi.visualize._deps import require_plotly
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def render_relation_spectrum(
    projection: CESProjection, theme: Theme, fig: go.Figure | None = None
) -> go.Figure:
    """Draw the sum of φ_r over the relations of each degree.

    This is the ``"spectrum"`` view of :func:`~pyphi.visualize.plot_ces`. The number of
    relations of each degree is shown when the pointer is over a bar. It covers every
    relation of the structure, however many are in ``projection.edges``.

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
    spectrum = projection.degree_spectrum
    degrees = sorted(spectrum)
    count = {d: spectrum[d][0] for d in degrees}
    sum_phi = {d: spectrum[d][1] for d in degrees}
    figure = go.Figure() if fig is None else fig
    figure.add_trace(
        go.Bar(
            x=degrees,
            y=[sum_phi[d] for d in degrees],
            customdata=[[count[d]] for d in degrees],
            marker={
                "color": [sum_phi[d] for d in degrees],
                "colorscale": theme.face_colorscale,
            },
            hovertemplate=(
                "degree %{x}<br>Σφ_r = %{y:.4g}<br>"
                "count = %{customdata[0]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        xaxis={"title": "relation degree", "dtick": 1},
        yaxis={"title": "Σφ_r"},
        plot_bgcolor=theme.background,
        paper_bgcolor=theme.background,
        font={"family": theme.font_family},
        showlegend=False,
    )
    return figure
