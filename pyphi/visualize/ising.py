# visualize/ising.py
"""Plots of how Ising units respond to their input.

:func:`plot` draws the probability that a unit is ON for every state of its inputs. See
:mod:`pyphi.substrate_generator.ising` for the formula.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyphi.substrate_generator import utils
from pyphi.substrate_generator.ising import energy
from pyphi.utils import all_states
from pyphi.visualize._deps import require_matplotlib
from pyphi.visualize._deps import require_seaborn
from pyphi.visualize._mpl_style import apply_theme_to_mpl
from pyphi.visualize.theme import Theme


def plot_sigmoid(
    x: Any,
    temperature: float = 1.0,
    field: float = 0.0,
    ax: Any = None,
    *,
    theme: Theme | None = None,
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
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. The default is the current axes.
    theme : Theme, optional
        Background color, line color and fonts.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    sb = require_seaborn()
    y = utils.sigmoid(x, temperature=temperature, field=field)
    line_kwargs: dict[str, Any] = {"linewidth": 3, "ax": ax}
    if theme is not None:
        line_kwargs["color"] = theme.effect_color
    ax = sb.lineplot(x=x, y=y, **line_kwargs)
    ax.set_title(f"T = {temperature}")
    ax.vlines(x=0, ymin=0, ymax=1, color="grey", linewidth=1)
    apply_theme_to_mpl(ax.figure, ax, theme)
    return ax.figure, ax


def plot_inputs(
    data: Any,
    x: str,
    y: str,
    label: str,
    ax: Any = None,
    sep: float = 0.015,
    *,
    theme: Theme | None = None,
) -> tuple[Any, Any]:
    """Plot labeled points, with the labels of points at the same x one above the other.

    :func:`plot` uses this to mark the states on the curve.

    Parameters
    ----------
    data : pandas.DataFrame
        The points, one per row.
    x, y, label : str
        The columns with the coordinates and the label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. The default is the current axes.
    sep : float, optional
        Vertical distance between the labels, in the units of ``y``.
    theme : Theme, optional
        Background color, marker color and fonts.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    sb = require_seaborn()
    color = theme.cause_color if theme is not None else "red"
    ax = sb.scatterplot(data=data, x=x, y=y, ax=ax, s=100, color=color, alpha=0.25)
    seen: dict[Any, float] = {}
    for _, row in data.iterrows():
        if row[x] in seen:
            seen[row[x]] += sep
        else:
            seen[row[x]] = sep
        ax.text(x=row[x], y=row[y] + seen[row[x]], s=row[label])
    apply_theme_to_mpl(ax.figure, ax, theme)
    return ax.figure, ax


def _state_energies(
    weights: np.ndarray,
    temperature: float,
    field: float,
    N: int | None = None,
    spin: int = 0,
):
    """Return a unit's weighted input and probability of being ON in each state."""
    import pandas as pd

    if N is None:
        n_units = int(weights.shape[0])
    else:
        n_units = int(N)
        weights = weights[:n_units, :n_units]
    rows = []
    for state in all_states(n_units):
        spin_state = utils.binary2spin(state)
        # Probability that the spin is "on" in the next micro-timestep.
        e = energy(spin, weights, spin_state)
        rows.append(
            {
                "energy": e,
                "probability": utils.sigmoid(e, temperature=temperature, field=field),
                "state": "".join(map(str, state)),
            }
        )
    return pd.DataFrame(rows)


def plot(
    weights: np.ndarray,
    temperature: float,
    field: float,
    N: int | None = None,
    spin: int = 0,
    *,
    theme: Theme | None = None,
) -> tuple[Any, Any]:
    """Plot the probability that an Ising unit is ON, with a point for each state.

    The curve shows the probability against the weighted input ``Σᵢ wᵢ xᵢ`` (*energy* on
    the axis), where ``xᵢ`` is the state of unit ``i`` as −1 or +1. Each point is a
    current state of all the units, written with the first unit first.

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
    theme : Theme, optional
        Background color, line and marker colors, and fonts.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.
    """
    plt = require_matplotlib()
    data = _state_energies(weights, temperature, field, N=N, spin=spin)
    limit = np.max(np.abs(data["energy"]))
    x = np.linspace(-limit, limit, num=200)
    fig, ax = plt.subplots(figsize=(15, 6))
    plot_sigmoid(x, temperature=temperature, field=field, ax=ax, theme=theme)
    plot_inputs(
        data=data,
        x="energy",
        y="probability",
        label="state",
        ax=ax,
        sep=0.05,
        theme=theme,
    )
    return fig, ax
