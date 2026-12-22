# visualize/dynamics.py
"""Visualize state trajectories."""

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
    """Plot an array of states over time.

    States are shown as an image with time on the horizontal axis and substrate
    units on the vertical axis; cell color encodes each unit's state, with one
    color per state.

    Parameters
    ----------
    data : ArrayLike
        An array of states with shape ``(timesteps, units)``, each entry a
        state index (0 or 1 for a binary unit, 0 to k − 1 for a unit with k
        states).
    unit_labels : optional
        Labels for the substrate units, used as y-axis tick labels.
    title : str, optional
        Axes title.
    fig : matplotlib.figure.Figure, optional
        Existing figure to draw into.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    figsize : tuple of float, optional
        Figure size, used only when a new figure is created.
    num_states : int, optional
        The number of states of the unit with the most states, which fixes
        the color scale. Defaults to the largest state index in ``data`` plus
        one, and to no fewer than 2. Pass it so that several trajectories
        share one scale even when one of them never visits the highest state.
    theme : Theme, optional
        Visual theme applied to the figure background, colormap, and typography.

    Returns
    -------
    tuple
        The matplotlib figure and axes.

    Raises
    ------
    ValueError
        If ``data`` holds a negative state, or a state index at or above
        ``num_states``.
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
