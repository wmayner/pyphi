# visualize/distribution.py
"""Visualize distributions."""

import string
from math import log2

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb

from pyphi import config
from pyphi import distribution
from pyphi import utils
from pyphi.direction import Direction


def all_states_str(*args, **kwargs):
    """Return all states as bit strings."""
    for state in utils.all_states(*args, **kwargs):
        yield "".join(map(str, state))


def _inferred_states(distribution, length, lineplot_threshold):
    """State labels and a state-space label read off a distribution's shape.

    A distribution with one axis per unit names its own state space: the
    axes longer than 1 are the units, and their lengths the alphabet sizes.
    A flat vector does not, so one whose length is a power of two is taken
    to cover binary units. Distributions too long for the bar panel, and
    flat vectors of any other length, get integer state indices.
    """
    if length > lineplot_threshold:
        return np.arange(length), None
    shape = np.shape(distribution)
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
    distributions, states=None, labels=None, lineplot_threshold=64, validate=True
):
    """Tidy frame of probabilities by state and series, plus the default
    state-space label (unit names) when the states are inferred."""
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
    data,
    ax,
    label,
    show_label=True,
    label_font="monospace",
    label_color=None,
    **kwargs,
):
    if label_color is None:
        label_color = plt.rcParams["text.color"]
    sb.barplot(data=data, x="state", y="probability", ax=ax, **kwargs)

    # Set xtick labels rotation and alignment using correct matplotlib API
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

    # Add state label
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


def _plot_distribution_line(data, ax, **kwargs):
    sb.lineplot(data=data, x="state", y="probability", ax=ax, **kwargs)
    return ax


def plot_distribution(
    *distributions,
    states=None,
    label=None,
    figsize=(9, 3),
    fig=None,
    ax=None,
    lineplot_threshold=64,
    title=None,
    y_label="Pr(state)",
    validate=True,
    labels=None,
    **kwargs,
):
    """Plot one or more distributions over states.

    Distributions with at most ``lineplot_threshold`` states are drawn as a bar
    panel; larger ones are drawn as a line plot.

    Parameters
    ----------
    *distributions : array_like
        The distributions to plot, at least one, all over the same states.
        Multidimensional distributions are flattened with
        :func:`pyphi.distribution.flatten`, in little-endian order.
    states : Iterable or None, optional
        The states corresponding to the probabilities. If ``None``, they are
        inferred. A distribution with one axis per unit (a repertoire) is
        labeled with its states in little-endian order, whatever the number
        of states per unit. A flat vector does not say how many states each
        unit has: one whose length is a power of 2 is taken to cover binary
        units and labeled with little-endian bit strings, and one of any
        other length is labeled with integer indices. Pass ``states`` for a
        flat vector over multi-valued units.
    label : str or None, optional
        State-space label drawn beneath the bar panel. Defaults to the unit
        names (``A``, ``B``, ...) inferred alongside the states.
    figsize : tuple of float, optional
        Figure size, used only when a new figure is created.
    fig : matplotlib.figure.Figure or None, optional
        Existing figure to draw into.
    ax : matplotlib.axes.Axes or None, optional
        Existing axes to draw into.
    lineplot_threshold : int, optional
        Above this many states, the distribution is drawn as a line plot rather
        than a bar plot.
    title : str or None, optional
        Axes title.
    y_label : str, optional
        Y-axis label.
    validate : bool, optional
        If true, check that each distribution sums to 1 and that their indices
        match.
    labels : list of str or None, optional
        Series labels shown in the legend; default is the series index. A
        single distribution with no label is drawn without a legend.
    **kwargs
        Passed to :func:`seaborn.barplot` (or :func:`seaborn.lineplot` above
        ``lineplot_threshold``).

    Returns
    -------
    tuple
        The matplotlib figure and axes.

    Raises
    ------
    TypeError
        If no distribution is given.
    ValueError
        If ``validate`` is true and a distribution does not sum to 1, or the
        distributions are not over the same states.
    """
    data, default_label = _distribution_frame(
        distributions,
        states=states,
        labels=labels,
        lineplot_threshold=lineplot_threshold,
        validate=validate,
    )
    if label is None:
        label = default_label

    if fig is None and ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    if fig is None:
        fig = plt.gcf()
    if ax is None:
        ax = plt.gca()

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


def _repertoire_comparison(system, sia):
    """Forward repertoires of the system and its partitioned counterpart,
    keyed by direction, then by "unpartitioned"/"partitioned"."""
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
            label: s.forward_repertoire(direction, s.node_indices, s.node_indices)
            for label, s in systems.items()
        }
        for direction in Direction.both()
    }


def plot_repertoires(system, sia, **kwargs):
    """Compare a system's forward repertoires with those of its MIP.

    One panel per direction overlays the unpartitioned and partitioned
    forward repertoires of the whole system. The function draws IIT 4.0
    results; under an IIT 3.0 configuration it raises.

    Parameters
    ----------
    system : System
        The system.
    sia : SystemIrreducibilityAnalysis or ~pyphi.Analysis
        Its system irreducibility analysis, whose partition is applied. A
        full analysis is accepted in its place and its ``sia`` is used.
    **kwargs
        Passed to :func:`plot_distribution`.

    Returns
    -------
    tuple
        The Matplotlib figure and its two axes (cause, effect).

    Raises
    ------
    NotImplementedError
        If the current configuration is not an IIT 4.0 one.
    ValueError
        If the analysis has no partition.

    Notes
    -----
    The two panels show different kinds of quantity, and their axes are
    labeled accordingly. The effect panel is a probability distribution over
    the next states of the system given its current state, and sums to 1.
    The cause panel gives, for each candidate cause state, the probability
    of the current state given that cause state. It is a likelihood over the
    cause states, so its bars need not sum to 1.
    """
    if not hasattr(sia, "partition") and hasattr(sia, "sia"):
        sia = sia.sia
    repertoires = _repertoire_comparison(system, sia)
    labels = ["unpartitioned", "partitioned"]
    fig = plt.figure(figsize=(12, 9))
    axes = fig.subplots(2, 1)
    for ax, direction in zip(axes, Direction.both(), strict=False):
        x_label, y_label = _REPERTOIRE_AXIS_LABELS[direction]
        panel_kwargs = {"y_label": y_label, **kwargs}
        plot_distribution(
            repertoires[direction][labels[0]],
            repertoires[direction][labels[1]],
            validate=False,
            title=str(direction),
            labels=labels,
            ax=ax,
            **panel_kwargs,
        )
        ax.set_xlabel(x_label, labelpad=12)
    fig.tight_layout(h_pad=0.5)
    for ax in axes:
        ax.legend(bbox_to_anchor=(1.1, 1.1))
    return fig, axes
