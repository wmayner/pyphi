# visualize/distribution.py
"""Plots of probability distributions over states."""

from __future__ import annotations

import string
from math import log2
from typing import Any

import numpy as np

from pyphi import config
from pyphi import distribution
from pyphi import utils
from pyphi.direction import Direction
from pyphi.visualize._deps import require_matplotlib
from pyphi.visualize._deps import require_seaborn
from pyphi.visualize._mpl_style import apply_theme_to_mpl
from pyphi.visualize.theme import Theme


def all_states_str(*args: Any, **kwargs: Any):
    """Yield every state as a string of digits, in little-endian order.

    Parameters
    ----------
    *args, **kwargs : Any
        Passed to ``pyphi.utils.all_states``: the number of binary units, or the
        number of states of each unit.

    Examples
    --------
    >>> list(all_states_str(2))
    ['00', '10', '01', '11']
    """
    for state in utils.all_states(*args, **kwargs):
        yield "".join(map(str, state))


def _inferred_states(dist: Any, length: int, lineplot_threshold: int):
    """State labels and a state-space label read off a distribution's shape.

    A distribution with one axis per unit names its own state space: the
    axes longer than 1 are the units, and their lengths the alphabet sizes.
    A flat vector does not, so one whose length is a power of two is taken
    to cover binary units. Distributions too long for the bar panel, and
    flat vectors of any other length, get integer state indices.
    """
    if length > lineplot_threshold:
        return np.arange(length), None
    shape = np.shape(dist)
    sizes = [size for size in shape if size > 1]
    if len(shape) > 1 and sizes:
        separator = "" if max(sizes) <= 10 else ","
        states = [separator.join(map(str, s)) for s in utils.all_states(sizes)]
        return states, string.ascii_uppercase[: len(sizes)]
    n = log2(length)
    if n.is_integer():
        return list(all_states_str(int(n))), string.ascii_uppercase[: int(n)]
    return np.arange(length), None


def _distribution_frame(
    distributions: Any,
    states: Any = None,
    labels: Any = None,
    lineplot_threshold: int = 64,
    validate: bool = True,
):
    """Return the probabilities in long format, and the label for the axis of states.

    There is a row for each state in each distribution. The label has a letter for each
    unit. It is ``None`` if ``states`` is given or if the states are only numbered.
    """
    import pandas as pd

    if not distributions:
        raise TypeError("plot_distribution needs at least one distribution to plot")
    if validate and not all(np.allclose(d.sum(), 1, rtol=1e-4) for d in distributions):
        raise ValueError("a distribution does not sum to 1!")
    series = [pd.Series(distribution.flatten(d)) for d in distributions]
    first = series[0]
    if validate and not all((first.index == s.index).all() for s in series):
        raise ValueError("distribution indices do not match")
    default_label = None
    if states is None:
        states, default_label = _inferred_states(
            distributions[0], len(first), lineplot_threshold
        )
    if labels is None:
        labels = list(map(str, range(len(series))))
    frame = pd.concat(
        [
            pd.DataFrame({"probability": s, "state": states, "hue": [lab] * len(s)})
            for s, lab in zip(series, labels, strict=False)
        ]
    ).reset_index(drop=True)
    return frame, default_label


def _plot_distribution_bar(
    data: Any,
    ax: Any,
    label: Any,
    show_label: bool = True,
    label_font: str = "monospace",
    label_color: Any = None,
    **kwargs: Any,
):
    plt = require_matplotlib()
    sb = require_seaborn()
    if label_color is None:
        label_color = plt.rcParams["text.color"]
    sb.barplot(data=data, x="state", y="probability", ax=ax, **kwargs)

    xtick_pad = 6
    xtick_length = 6
    ax.tick_params(axis="x", pad=xtick_pad, length=xtick_length)
    plt.setp(
        ax.get_xticklabels(),
        rotation=90,
        ha="center",
        va="top",
        fontname=label_font,
    )

    if show_label:
        ax.annotate(
            str(label) if label is not None else "",
            xy=(-0.5, 0),
            xycoords="data",
            xytext=(0, -(xtick_pad + xtick_length)),
            textcoords="offset points",
            annotation_clip=False,
            rotation=90,
            ha="right",
            va="top",
            fontname=label_font,
            color=label_color,
        )
    return ax


def _plot_distribution_line(data: Any, ax: Any, **kwargs: Any):
    sb = require_seaborn()
    sb.lineplot(data=data, x="state", y="probability", ax=ax, **kwargs)
    return ax


def plot_distribution(
    *distributions: Any,
    states: Any = None,
    label: Any = None,
    figsize: tuple[float, float] = (9, 3),
    fig: Any = None,
    ax: Any = None,
    lineplot_threshold: int = 64,
    title: str | None = None,
    y_label: str = "Pr(state)",
    validate: bool = True,
    labels: Any = None,
    theme: Theme | None = None,
    **kwargs: Any,
):
    """Plot one or more probability distributions over the same states.

    Each state has a bar whose height is its probability, with one color per
    distribution. Above ``lineplot_threshold`` states, each distribution is a line
    instead.

    Parameters
    ----------
    *distributions : array_like
        The distributions, such as cause or effect repertoires.
    states : Iterable, optional
        Labels of the states, in little-endian order. By default, a state is written as
        the states of the units, first unit first. This needs an array with one axis per
        unit, as repertoires have. A flat array is taken to be over binary units if its
        length is a power of 2, and otherwise the states are numbered.
    label : str, optional
        Text at the left of the state labels, by default the letters ``AB...`` for the
        units.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    fig, ax : matplotlib Figure and Axes, optional
        An existing figure or axes to draw in.
    lineplot_threshold : int, optional
        The largest number of states for which bars are drawn. Default 64.
    title : str, optional
        Title of the plot.
    y_label : str, optional
        Label of the vertical axis.
    validate : bool, optional
        Whether to check that each distribution sums to 1. Default True.
    labels : list of str, optional
        Names of the distributions, for the legend. By default they are numbered.
    theme : Theme, optional
        Background color and fonts.
    **kwargs : Any
        Passed to ``seaborn.barplot``, or to ``seaborn.lineplot`` for lines.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    TypeError
        If no distribution is given.
    ValueError
        If ``validate`` is True and a distribution does not sum to 1, or if the
        distributions are not over the same number of states.
    """
    plt = require_matplotlib()
    data, default_label = _distribution_frame(
        distributions,
        states=states,
        labels=labels,
        lineplot_threshold=lineplot_threshold,
        validate=validate,
    )
    if label is None:
        label = default_label

    if ax is None:
        if fig is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            ax = fig.gca()
    elif fig is None:
        fig = ax.figure

    n_points = len(data) // len(distributions)
    if n_points > lineplot_threshold:
        ax = _plot_distribution_line(data, ax, hue="hue", **kwargs)
    else:
        ax = _plot_distribution_bar(data, ax, label, hue="hue", **kwargs)

    if title is not None:
        ax.set_title(title)
    ax.set_ylabel(y_label, labelpad=12)
    ax.set_xlabel("state", labelpad=12)
    if len(distributions) == 1 and labels is None:
        # One unnamed series: a legend would hold only its index.
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    else:
        ax.legend(bbox_to_anchor=(1.1, 1.05))

    apply_theme_to_mpl(fig, ax, theme)
    return fig, ax


#: The mechanism-level measures whose forward repertoires ``plot_repertoires``
#: compares; both belong to IIT 4.0.
_FORWARD_REPERTOIRE_MEASURES = (
    "GENERALIZED_INTRINSIC_DIFFERENCE",
    "INTRINSIC_INFORMATION",
)

#: Y-axis label of each panel of ``plot_repertoires``. The forward repertoire
#: in the cause direction is a likelihood over candidate cause states, not a
#: distribution over them.
_REPERTOIRE_AXIS_LABELS = {
    Direction.CAUSE: ("cause state", "Pr(current state | cause state)"),
    Direction.EFFECT: ("effect state", "Pr(effect state | current state)"),
}


def _repertoire_comparison(system: Any, sia: Any):
    """Return the forward repertoires of the system and of the partitioned system.

    They are keyed by direction, then by "unpartitioned" and "partitioned".
    """
    measure = config.formalism.iit.mechanism_phi_measure
    if measure not in _FORWARD_REPERTOIRE_MEASURES:
        raise NotImplementedError(
            "plot_repertoires compares the forward repertoires of IIT 4.0, "
            "which the current configuration does not use "
            f"(mechanism_phi_measure = {measure}; it must be one of "
            f"{', '.join(_FORWARD_REPERTOIRE_MEASURES)}). An IIT 3.0 analysis "
            "has no such comparison to draw."
        )
    if getattr(sia, "partition", None) is None:
        raise ValueError(
            "this system irreducibility analysis has no partition to compare "
            "against: no partition was evaluated for the system"
        )
    systems = {
        "unpartitioned": system,
        "partitioned": system.apply_partition(sia.partition),
    }
    return {
        direction: {
            label: s.forward_repertoire(direction, s.unit_indices, s.unit_indices)
            for label, s in systems.items()
        }
        for direction in Direction.both()
    }


def plot_repertoires(
    system: Any, sia: Any, *, theme: Theme | None = None, **kwargs: Any
):
    """Plot the cause and effect probabilities of a system before and after partition.

    The figure shows what the minimum partition changes, which is what φₛ measures. Each
    panel has two bars per state, for the intact and for the partitioned system. The
    upper panel shows, for each cause state, the probability of the current state given
    that cause state. These bars do not have to sum to 1. The lower panel shows the
    probability of each effect state given the current state.

    Parameters
    ----------
    system : System
        The system.
    sia : SystemIrreducibilityAnalysis or pyphi.Analysis
        Its system irreducibility analysis, or its full analysis. This gives the
        partition.
    theme : Theme, optional
        Background color, fonts, and the colors of causes and effects.
    **kwargs : Any
        Passed to :func:`plot_distribution`.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and its two axes, for causes and for effects.

    Raises
    ------
    NotImplementedError
        If the configuration is for IIT 3.0, which does not use these probabilities.
    ValueError
        If ``sia`` has no partition.
    """
    plt = require_matplotlib()
    if not hasattr(sia, "partition") and hasattr(sia, "sia"):
        sia = sia.sia
    repertoires = _repertoire_comparison(system, sia)
    labels = ["unpartitioned", "partitioned"]
    fig = plt.figure(figsize=(12, 9))
    axes = fig.subplots(2, 1)
    for ax, direction in zip(axes, Direction.both(), strict=False):
        x_label, y_label = _REPERTOIRE_AXIS_LABELS[direction]
        panel_kwargs: dict[str, Any] = {"y_label": y_label, **kwargs}
        if theme is not None and "palette" not in panel_kwargs:
            accent = (
                theme.cause_color if direction is Direction.CAUSE else theme.effect_color
            )
            panel_kwargs["palette"] = [accent, "#999999"]
        plot_distribution(
            repertoires[direction][labels[0]],
            repertoires[direction][labels[1]],
            validate=False,
            title=str(direction),
            labels=labels,
            fig=fig,
            ax=ax,
            theme=theme,
            **panel_kwargs,
        )
        ax.set_xlabel(x_label, labelpad=12)
        if theme is not None:
            accent = (
                theme.cause_color if direction is Direction.CAUSE else theme.effect_color
            )
            ax.title.set_color(accent)
    fig.tight_layout(h_pad=0.5)
    for ax in axes:
        ax.legend(bbox_to_anchor=(1.1, 1.1))
    return fig, axes
