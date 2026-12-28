"""Plots of probability distributions over states."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi import config
from pyphi import utils
from pyphi._optional import sns
from pyphi.direction import Direction
from pyphi.formalism._reuse import check_sia
from pyphi.labels import UnitLabels
from pyphi.models.fmt import fmt_units
from pyphi.visualize._labels import state_labels
from pyphi.visualize._matplotlib import css_color
from pyphi.visualize._matplotlib import finish
from pyphi.visualize._matplotlib import name_positions
from pyphi.visualize._matplotlib import new_axes
from pyphi.visualize.theme import Theme


def _states_of(
    shape: tuple[int, ...], unit_labels: Sequence[str] | None
) -> tuple[list[str], str]:
    """Return the labels of the states of a distribution, and a title for their axis."""
    one_unit = unit_labels is not None and len(unit_labels) == 1
    if len(shape) == 1 and shape[0].bit_count() == 1 and not one_unit:
        shape = (2,) * (shape[0].bit_length() - 1)
    units = [i for i, size in enumerate(shape) if size > 1]
    states = state_labels(utils.all_states([shape[i] for i in units]))
    if unit_labels is None:
        return states, "state"
    if len(unit_labels) == len(shape):
        labels = UnitLabels(unit_labels, range(len(shape)))
    elif isinstance(unit_labels, UnitLabels) and set(units) <= set(
        unit_labels.unit_indices
    ):
        labels = unit_labels
    else:
        raise ValueError(
            f"unit_labels has {len(unit_labels)} labels for {len(shape)} units"
        )
    return states, f"state of {fmt_units(units, labels)}"


def plot_distribution(
    *distributions: Any,
    states: Iterable[str] | None = None,
    unit_labels: Sequence[str] | None = None,
    series_labels: Sequence[str] | None = None,
    title: str | None = None,
    y_label: str = "probability",
    lineplot_threshold: int = 64,
    validate: bool = True,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Plot one or more probability distributions over the same states.

    Each state has a bar whose height is its probability, with one color per
    distribution. Above ``lineplot_threshold`` states, each distribution is a line
    instead.

    Parameters
    ----------
    *distributions : array_like
        The distributions, such as cause or effect repertoires. They must have the same
        shape.
    states : Iterable of str, optional
        Labels of the states, in little-endian order. By default, a state is written as
        the states of the units, first unit first. This needs an array with one axis per
        unit, as repertoires have. A flat array is taken to be over binary units if its
        length is a power of 2, unless ``unit_labels`` has only one label. Otherwise, the
        states are numbered.
    unit_labels : Sequence of str, optional
        Labels of the units, one for each axis of the array, for the title of the
        horizontal axis. A repertoire has an axis for every unit of the substrate, but
        ``system.unit_labels`` is enough, because the title only names the purview.
    series_labels : Sequence of str, optional
        Names of the distributions, for the legend. By default they are numbered.
    title : str, optional
        Title of the plot.
    y_label : str, optional
        Title of the vertical axis.
    lineplot_threshold : int, optional
        The largest number of states for which bars are drawn. Default 64.
    validate : bool, optional
        Whether to check that each distribution sums to 1. Default True.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches. By default, it is wider for more
        states.
    theme : Theme, optional
        Colors and fonts. The default is Matplotlib's settings.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.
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
        If the distributions have different shapes, if ``validate`` is True and one of
        them does not sum to 1, or if there are more or fewer labels than states, units
        or distributions.

    Examples
    --------
    >>> import pyphi
    >>> system = pyphi.examples.basic_system()
    >>> repertoire = system.effect_repertoire(("A", "B"), ("C",))
    >>> figure, axes = plot_distribution(repertoire, unit_labels=system.unit_labels)
    >>> axes.get_xlabel()
    'state of C'
    """
    import pandas as pd

    if not distributions:
        raise TypeError("plot_distribution needs at least one distribution to plot")
    arrays = [np.asarray(d, dtype=float) for d in distributions]
    shape = arrays[0].shape
    if any(array.shape != shape for array in arrays):
        shapes = ", ".join(str(array.shape) for array in arrays)
        raise ValueError(f"the distributions have different shapes: {shapes}")
    if validate and not all(np.isclose(a.sum(), 1, rtol=1e-4) for a in arrays):
        raise ValueError("a distribution does not sum to 1")
    names = (
        [str(i) for i in range(len(arrays))]
        if series_labels is None
        else list(series_labels)
    )
    if len(names) != len(arrays):
        raise ValueError(
            f"series_labels has {len(names)} names for {len(arrays)} distributions"
        )
    labels, x_label = _states_of(shape, unit_labels)
    if states is not None:
        labels = [str(state) for state in states]
    n_states = math.prod(shape)
    if len(labels) != n_states:
        raise ValueError(f"states has {len(labels)} labels for {n_states} states")

    ax = new_axes(ax, figsize or (min(10, 3 + 0.3 * n_states), 3))
    table = pd.concat(
        pd.DataFrame(
            {
                "state": np.arange(n_states),
                "probability": np.ravel(array, order="F"),
                "distribution": name,
            }
        )
        for name, array in zip(names, arrays, strict=True)
    )
    options = {"x": "state", "y": "probability", "hue": "distribution", "ax": ax}
    if n_states <= lineplot_threshold:
        sns.barplot(table, **(options | {"saturation": 1} | kwargs))
    else:
        sns.lineplot(table, **(options | kwargs))
    name_positions(ax.xaxis, labels)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title is not None:
        ax.set_title(title)
    if ax.get_legend() is not None:
        if series_labels is None and len(arrays) == 1:
            ax.get_legend().remove()
        else:
            sns.move_legend(ax, "upper left", bbox_to_anchor=(1.01, 1), title=None)
    return finish(ax, theme)


# What each panel of ``plot_repertoires`` shows. The forward repertoire in the cause
# direction is a likelihood of cause states, not a distribution over them.
_PANELS = {
    Direction.CAUSE: ("Cause", "cause", "Pr(current state | cause state)"),
    Direction.EFFECT: ("Effect", "effect", "Pr(effect state | current state)"),
}
_FORWARD_REPERTOIRE_MEASURES = (
    "GENERALIZED_INTRINSIC_DIFFERENCE",
    "INTRINSIC_INFORMATION",
)


def _repertoire_comparison(system: Any, sia: Any) -> dict[Direction, tuple[Any, Any]]:
    """Return the forward repertoires of a system before and after its partition."""
    measure = config.formalism.iit.mechanism_phi_measure
    if measure not in _FORWARD_REPERTOIRE_MEASURES:
        raise NotImplementedError(
            "plot_repertoires compares the forward repertoires of IIT 4.0, which "
            f"this analysis does not use (mechanism_phi_measure = {measure}; it must "
            f"be one of {', '.join(_FORWARD_REPERTOIRE_MEASURES)})"
        )
    if sia.partition is None:
        raise ValueError(
            "this system irreducibility analysis has no partition to compare "
            "against: no partition was evaluated for the system"
        )
    units = system.unit_indices
    partitioned = system.apply_partition(sia.partition)
    return {
        direction: (
            system.forward_repertoire(direction, units, units),
            partitioned.forward_repertoire(direction, units, units),
        )
        for direction in Direction.both()
    }


def plot_repertoires(
    system: Any,
    sia: Any,
    *,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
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
        partition. The probabilities are computed with the settings of the analysis.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches. By default, it is wider for more
        states.
    theme : Theme, optional
        Colors and fonts. The default is Matplotlib's settings.
    ax : Sequence of matplotlib.axes.Axes, optional
        Two axes to draw in, for causes and for effects. By default, a new figure is
        made.
    **kwargs : Any
        Passed to :func:`plot_distribution`.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and its two axes, for causes and for effects.

    Raises
    ------
    NotImplementedError
        If the analysis is for IIT 3.0, which does not use these probabilities.
    ValueError
        If ``sia`` belongs to another system, or has no partition.
    """
    recorded = sia.config
    sia = getattr(sia, "sia", sia)
    check_sia(system, sia, for_ces=False)
    recorded = recorded or config
    with config.override(formalism=recorded.formalism, numerics=recorded.numerics):
        system._recheck_state()
        repertoires = _repertoire_comparison(system, sia)

    n_states = repertoires[Direction.CAUSE][0].size
    axes = new_axes(ax, figsize or (min(10, 4.5 + 0.3 * n_states), 6), rows=2)
    for axis, (direction, pair) in zip(axes, repertoires.items(), strict=True):
        title, side, y_label = _PANELS[direction]
        options = {
            "title": title,
            "y_label": y_label,
            "series_labels": ("unpartitioned", "partitioned"),
            "unit_labels": system.unit_labels,
            **kwargs,
        }
        if theme is not None:
            color = theme.cause_color if side == "cause" else theme.effect_color
            palette = [css_color(color), css_color(theme.neutral_color)]
            options.setdefault("palette", palette)
        plot_distribution(*pair, validate=False, theme=theme, ax=axis, **options)
        axis.set_xlabel(f"{side} {axis.get_xlabel()}")
    return axes[0].figure, axes
