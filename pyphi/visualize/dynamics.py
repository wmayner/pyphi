"""Plots of a sequence of states."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyphi._optional import plt
from pyphi.visualize._matplotlib import colormap
from pyphi.visualize._matplotlib import finish
from pyphi.visualize._matplotlib import name_positions
from pyphi.visualize._matplotlib import new_axes
from pyphi.visualize.theme import Theme

# The color bar that was drawn for some axes, so that a later call for the same axes
# replaces it and does not add a second one.
_COLORBAR_ATTRIBUTE = "_pyphi_dynamics_colorbar"


def plot_dynamics(
    data: ArrayLike,
    *,
    unit_labels: Sequence[str] | None = None,
    num_states: int | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot how the state of each unit changes over time.

    Each row is a unit, with the first at the top, and each column a time step. Color
    shows the state.

    Parameters
    ----------
    data : array_like
        The states, one per row: an array of shape ``(time steps, units)``, such as
        :func:`pyphi.dynamics.simulate` returns.
    unit_labels : Sequence of str, optional
        Labels of the units. By default they are numbered.
    num_states : int, optional
        How many states the color scale covers. By default, the scale spans up to the
        highest state in ``data`` (or 1 if ``data`` contains only 0s). Specify the
        state-space size explicitly to share a consistent color scale across plots.
    title : str, optional
        Title of the plot.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches. By default, the height scales with
        the number of units.
    theme : Theme, optional
        Colors and fonts. The default is Matplotlib's settings.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    ValueError
        If a state is negative, or is ``num_states`` or higher.
    """
    states = np.transpose(np.asarray(data))
    if states.size and states.min() < 0:
        raise ValueError("states must be non-negative state indices")
    highest = int(states.max()) if states.size else 1
    if num_states is None:
        num_states = max(highest + 1, 2)
    elif highest >= num_states:
        raise ValueError(
            f"data holds the state {highest}, but num_states is {num_states}; "
            f"state indices run from 0 to num_states - 1"
        )
    ax = new_axes(ax, figsize or (10, min(12, 1.2 + 0.3 * len(states))))
    # One color per state, each state centered in its own band of the scale.
    colors = plt.get_cmap(colormap(theme, plt.rcParams["image.cmap"]))
    image = ax.imshow(
        states,
        aspect="auto",
        interpolation="none",
        cmap=colors.resampled(num_states),
        vmin=-0.5,
        vmax=num_states - 0.5,
    )
    ax.grid(False)
    ax.set_xlabel("time step")
    steps = plt.MaxNLocator("auto", integer=True)  # pyright: ignore[reportPrivateImportUsage]
    ax.xaxis.set_major_locator(steps)
    ax.set_ylabel("unit")
    names = range(len(states)) if unit_labels is None else unit_labels
    name_positions(ax.yaxis, [str(name) for name in names])
    if title is not None:
        ax.set_title(title)
    previous = getattr(ax, _COLORBAR_ATTRIBUTE, None)
    if previous is not None:
        previous.remove()
    colorbar = ax.figure.colorbar(image, ax=ax, ticks=range(num_states), label="state")
    setattr(ax, _COLORBAR_ATTRIBUTE, colorbar)
    return finish(ax, theme)
