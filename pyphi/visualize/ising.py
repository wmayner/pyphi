"""Plots of how Ising units respond to their input.

:func:`plot` draws the probability that a unit is ON for every state of its inputs. See
:mod:`pyphi.substrate_generator.ising` for the formula.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pyphi.substrate_generator import utils
from pyphi.substrate_generator.ising import energy
from pyphi.utils import all_states
from pyphi.visualize._labels import state_labels
from pyphi.visualize._matplotlib import css_color
from pyphi.visualize._matplotlib import finish
from pyphi.visualize._matplotlib import new_axes
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme


def plot_sigmoid(
    x: Any,
    *,
    temperature: float = 1.0,
    field: float = 0.0,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot the probability that an Ising unit is ON against its weighted input.

    The curve is ``1 / (1 + exp(−(x − field) / temperature))``.

    Parameters
    ----------
    x : array_like
        Values of the weighted input at which to draw the curve.
    temperature : float, optional
        The higher it is, the flatter the curve. Default 1.
    field : float, optional
        The weighted input at which the probability is 0.5. Default 0.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    theme : Theme, optional
        Background color, line color and fonts.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    ax = new_axes(ax, figsize)
    color = css_color((theme or DEFAULT_THEME).effect_color)
    x = np.asarray(x, dtype=float)
    y = utils.sigmoid(x, temperature=temperature, field=field)
    ax.axvline(0, color="grey", linewidth=1)
    ax.plot(x, y, color=color, linewidth=3)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("weighted input")
    ax.set_ylabel("Pr(ON)")
    ax.set_title(f"T = {temperature:g}")
    return finish(ax, theme)


def plot_inputs(
    data: Any,
    *,
    x: str,
    y: str,
    label: str,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot labeled points, with the labels of points at the same x one above the other.

    :func:`plot` uses this to mark the states on the curve.

    Parameters
    ----------
    data : pandas.DataFrame
        The points, one per row.
    x, y, label : str
        The columns with the coordinates and the label. Points with the same x must
        have the same y.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    theme : Theme, optional
        Background color, marker color and fonts.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    ax = new_axes(ax, figsize)
    color = css_color((theme or DEFAULT_THEME).cause_color)
    ax.scatter(data[x], data[y], s=60, color=color, alpha=0.6, zorder=3)
    # Sums of the same weights in another order can differ in the last digit.
    for _, points in data.groupby(data[x].round(9)):
        height = points[y].iloc[0]
        # The free side of a curve that rises from 0 to 1.
        above = height < 0.5
        ax.annotate(
            "\n".join(points[label]),
            (points[x].iloc[0], height),
            xytext=(0, 8 if above else -8),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
        )
    return finish(ax, theme)


def _responses(
    weights: np.ndarray, temperature: float, field: float, spin: int
) -> pd.DataFrame:
    """Return the weighted input of a unit and its probability of being ON, by state."""
    states = list(all_states(len(weights)))
    inputs = np.array(
        [energy(spin, weights, utils.binary2spin(state)) for state in states]
    )
    return pd.DataFrame(
        {
            "input": inputs,
            "probability": utils.sigmoid(inputs, temperature=temperature, field=field),
            "state": state_labels(states),
        }
    )


def plot(
    weights: np.ndarray,
    *,
    temperature: float,
    field: float,
    N: int | None = None,
    spin: int = 0,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
) -> tuple[Any, Any]:
    """Plot the probability that an Ising unit is ON, with a point for each state.

    The curve shows the probability against the weighted input ``Σᵢ wᵢ xᵢ``, where
    ``xᵢ`` is the state of unit ``i`` as −1 or +1. Each point is a current state of all
    the units, written with the first unit first.

    Parameters
    ----------
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit ``j``.
    temperature : float
        The higher it is, the flatter the curve.
    field : float
        The weighted input at which the probability is 0.5.
    N : int, optional
        Use only the first ``N`` units. The number of points is ``2**N``.
    spin : int, optional
        Index of the unit whose probability is plotted. Default 0.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches. Default 10 and 5.
    theme : Theme, optional
        Background color, line and marker colors, and fonts.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    weights = np.asarray(weights)[:N, :N]
    data = _responses(weights, temperature, field, spin)
    limit = data["input"].abs().max()
    ax = new_axes(ax, figsize or (10, 5))
    options = {"theme": theme, "ax": ax}
    curve = np.linspace(-limit, limit, num=200)
    plot_sigmoid(curve, temperature=temperature, field=field, **options)
    return plot_inputs(data, x="input", y="probability", label="state", **options)
