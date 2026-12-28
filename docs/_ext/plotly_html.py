"""Show Plotly figures in executed pages of the documentation.

A page runs this file in a hidden cell, before its first Plotly figure::

    %run ../_ext/plotly_html.py

Plotly's own notebook renderers load a second copy of MathJax, which conflicts with
the copy that Sphinx provides. This one loads Plotly once per page, without MathJax,
and lets each figure fill the width of the page.
"""

from itertools import count

from IPython import get_ipython
from IPython.display import HTML
from IPython.display import display
from plotly.graph_objects import Figure

_plots = count()

# Plotly follows changes in the size of the window, but the width of the text column also
# changes while the page loads, when the sidebars appear.
_FOLLOW_COLUMN = """
new ResizeObserver(() => Plotly.Plots.resize('{plot_id}'))
    .observe(document.getElementById('{plot_id}'));
"""


def display_plotly(figure: Figure) -> None:
    """Display a figure as an HTML fragment that adapts to the page's width."""
    index = next(_plots)
    figure = Figure(figure)
    figure.update_layout(width=None, autosize=True)
    display(
        HTML(
            figure.to_html(
                full_html=False,
                include_plotlyjs="cdn" if index == 0 else False,
                include_mathjax=False,
                div_id=f"pyphi-plot-{index}",
                default_width="100%",
                config={"responsive": True},
                post_script=_FOLLOW_COLUMN,
            )
        )
    )


get_ipython().display_formatter.ipython_display_formatter.for_type(
    Figure, display_plotly
)
