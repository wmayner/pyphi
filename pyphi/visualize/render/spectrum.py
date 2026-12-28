"""The ``"spectrum"`` view of :func:`~pyphi.visualize.plot_ces`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._labels import count
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import CESProjection
from pyphi.visualize.render.common import structure_title
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def render_relation_spectrum(
    projection: CESProjection, theme: Theme, fig: go.Figure | None = None
) -> go.Figure:
    """Draw the sum of φ_r over the relations of each degree.

    This is the ``"spectrum"`` view of :func:`~pyphi.visualize.plot_ces`. It covers every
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
    figure = require_plotly().Figure() if fig is None else fig
    spectrum = dict(sorted(projection.degree_spectrum.items()))
    numbers = [count(n, "relation") for n, _ in spectrum.values()]
    figure.add_bar(
        x=list(spectrum),
        y=[sum_phi for _, sum_phi in spectrum.values()],
        # Above many bars there is no room for the numbers.
        text=numbers if len(spectrum) <= 8 else None,
        textposition="outside",
        cliponaxis=False,
        customdata=numbers,
        marker={"color": theme.accent_color},
        hovertemplate=(
            "degree %{x}<br>Σφ<sub>r</sub> = %{y:.4g}<br>%{customdata}<extra></extra>"
        ),
    )
    finish(
        figure,
        theme,
        structure_title(projection),
        empty=None if spectrum else "No relations",
    )
    if spectrum:
        figure.update_xaxes(title="degree (number of distinctions)", showgrid=False)
        figure.update_yaxes(title="Σφ<sub>r</sub>")
        if len(spectrum) <= 30:
            figure.update_xaxes(dtick=1)
    return figure
