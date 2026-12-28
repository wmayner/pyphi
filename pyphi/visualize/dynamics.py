# visualize/dynamics.py
"""Plots of a sequence of states."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyphi.visualize._deps import require_matplotlib
from pyphi.visualize._mpl_style import apply_theme_to_mpl
from pyphi.visualize._mpl_style import resolve_mpl_cmap
from pyphi.visualize.theme import Theme

# The colorbar a call drew for an axes, so that a later call into the same
# axes replaces it and does not add a second one.
_COLORBAR_ATTRIBUTE = "_pyphi_dynamics_colorbar"


def plot_dynamics(
    data: ArrayLike,
    unit_labels: Any = None,
    title: str = "",
    fig: Any = None,
    ax: Any = None,
    figsize: tuple[float, float] = (25, 5),
    num_states: int | None = None,
    *,
    theme: Theme | None = None,
) -> tuple[Any, Any]:
    """Plot how the state of each unit changes over time.

    Each row is a unit, with the first at the top, and each column a time step. Color
    shows the state.

    Parameters
    ----------
    data : array_like
        The states, one per row: an array of shape ``(time steps, units)``, such as
        :func:`pyphi.dynamics.simulate` returns.
    unit_labels : Sequence[str], optional
        Labels of the units. By default they are numbered.
    title : str, optional
        Title of the plot.
    fig, ax : matplotlib Figure and Axes, optional
        An existing figure or axes to draw in.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    num_states : int, optional
        How many states the color scale covers. By default it ends at the highest state
        in ``data``, or at 1 if that is higher. Give the number of states of the units if
        several plots are to have the same colors.
    theme : Theme, optional
        Background color, colormap and fonts.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    ValueError
        If a state is negative, or is ``num_states`` or higher.
    """
    plt = require_matplotlib()
    # Plot time horizontally.
    arr = np.transpose(np.asarray(data))
    if arr.size and arr.min() < 0:
        raise ValueError("states must be non-negative state indices")
    highest = int(arr.max()) if arr.size else 1
    if num_states is None:
        num_states = max(highest + 1, 2)
    elif highest >= num_states:
        raise ValueError(
            f"data holds the state {highest}, but num_states is {num_states}; "
            f"state indices run from 0 to num_states - 1"
        )
    if ax is None:
        figure = plt.figure(figsize=figsize) if fig is None else fig
        axes = figure.gca()
    else:
        axes = ax
        figure = fig if fig is not None else axes.figure
    # One color per state, each state centered in its own band of the scale,
    # so a unit with more than two states is not clipped to the binary range.
    cmap_name = (
        resolve_mpl_cmap(theme.colorscale)
        if theme is not None
        else plt.rcParams["image.cmap"]
    )
    cmap = plt.get_cmap(cmap_name).resampled(num_states)
    im = axes.imshow(
        arr,
        aspect="auto",
        interpolation="none",
        cmap=cmap,
        vmin=-0.5,
        vmax=num_states - 0.5,
    )
    axes.grid(False)
    axes.set_title(title)
    axes.set_ylabel("Substrate state")
    axes.set_xlabel("Time")
    if unit_labels is not None:
        axes.set_yticks(range(len(unit_labels)), unit_labels)
    previous = getattr(axes, _COLORBAR_ATTRIBUTE, None)
    if previous is not None:
        previous.remove()
    colorbar = figure.colorbar(im, ax=axes, ticks=range(num_states))
    colorbar.set_label("state")
    setattr(axes, _COLORBAR_ATTRIBUTE, colorbar)
    apply_theme_to_mpl(figure, axes, theme)
    return figure, axes
