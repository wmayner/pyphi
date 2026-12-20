# visualize/ising.py
"""Visualize the Ising model."""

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
    """Plot the Ising activation probability against the input energy.

    Parameters
    ----------
    x : array_like
        Input energies.
    temperature : float, optional
        Temperature of the logistic activation.
    field : float, optional
        External field (threshold) of the activation.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; the current axes by default.
    theme : Theme, optional
        Visual theme applied to the figure background and typography.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.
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
    """Scatter labeled points, offsetting labels that share an x value.

    Parameters
    ----------
    data : pandas.DataFrame
        The points.
    x, y, label : str
        The columns holding each point's coordinates and label.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; the current axes by default.
    sep : float, optional
        Vertical offset between labels at the same x value.
    theme : Theme, optional
        Visual theme applied to marker color, background, and typography.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.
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
    """Energy and activation probability of one spin across all states."""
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
    """Plot one spin's activation sigmoid with every state's input energy.

    Parameters
    ----------
    weights : numpy.ndarray
        Coupling matrix.
    temperature : float
        Temperature of the logistic activation.
    field : float
        External field (threshold) of the activation.
    N : int, optional
        Use only the first ``N`` units of ``weights``.
    spin : int, optional
        The spin whose activation is plotted.
    theme : Theme, optional
        Visual theme applied to the figure background, colors, and typography.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.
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
