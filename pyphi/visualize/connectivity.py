# visualize/connectivity.py
"""Plots of the connections between units and of transition probabilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyphi import utils
from pyphi.visualize._deps import require_matplotlib
from pyphi.visualize._deps import require_matplotlib_colors
from pyphi.visualize._deps import require_networkx
from pyphi.visualize._mpl_style import apply_theme_to_mpl
from pyphi.visualize._mpl_style import resolve_mpl_cmap
from pyphi.visualize.theme import Theme

#: The largest number of states whose state-by-state TPM :func:`plot_tpm`
#: builds or draws unless told otherwise. 4,096 states (12 binary units) is a
#: 16.8-million-cell image, about 134 MB as float64.
MAX_TPM_STATES = 4096

NODE_COLORS = {
    # (in system, state)
    (False, 0): "lightgrey",
    (False, 1): "darkgrey",
    (True, 0): "lightblue",
    (True, 1): "darkblue",
}


def _node_color(in_system: bool, state: int, num_states: int) -> Any:
    """Color for one unit: hue family by membership, intensity by state.

    Binary units keep the exact ``NODE_COLORS`` entries; units with a larger
    alphabet interpolate the same family from its light end (state 0) to its
    dark end (state ``num_states - 1``).
    """
    if num_states <= 2:
        return NODE_COLORS[(in_system, state)]
    mcolors = require_matplotlib_colors()
    light, dark = ("lightblue", "darkblue") if in_system else ("lightgrey", "darkgrey")
    fraction = state / (num_states - 1)
    return tuple(
        (1 - fraction) * np.array(mcolors.to_rgb(light))
        + fraction * np.array(mcolors.to_rgb(dark))
    )


def plot_graph(g: Any, *, theme: Theme | None = None, **kwargs: Any) -> tuple[Any, Any]:
    """Draw a directed graph as labeled circles connected by arrows.

    To draw a substrate or a system, use :func:`plot_system`, which labels the units and
    shows their states.

    Parameters
    ----------
    g : networkx.DiGraph or array_like
        The graph, or a connectivity matrix, in which ``g[i][j]`` is nonzero if there is
        an arrow from ``i`` to ``j``.
    theme : Theme, optional
        Background color and fonts.
    **kwargs : Any
        Passed to ``networkx.draw_networkx``. Pass ``ax`` to draw in existing axes;
        the default is the current axes. Pass ``pos`` to choose the positions, which
        otherwise have no meaning and differ from call to call.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    TypeError
        If ``g`` is neither a graph nor a square array.
    """
    nx = require_networkx()
    plt = require_matplotlib()
    if not isinstance(g, nx.Graph):
        try:
            matrix = np.asarray(g)
        except Exception:
            matrix = None
        if (
            matrix is None
            or matrix.dtype == object
            or matrix.ndim != 2
            or matrix.shape[0] != matrix.shape[1]
        ):
            raise TypeError(
                "plot_graph draws a networkx graph or a square connectivity "
                f"matrix, not a {type(g).__name__}; for a substrate or a "
                "system use plot_system"
            )
        g = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    draw_kwargs = {
        "with_labels": True,
        "arrowsize": 20,
        "node_size": 600,
        "font_color": "white",
        **kwargs,
    }
    ax = draw_kwargs.get("ax")
    if ax is None:
        ax = plt.gca()
    draw_kwargs["ax"] = ax
    nx.draw_networkx(g, **draw_kwargs)
    ax.set_axis_off()
    apply_theme_to_mpl(ax.figure, ax, theme)
    return ax.figure, ax


def _system_graph(system: Any) -> tuple[Any, list[Any]]:
    """Directed graph of the system's connectivity and per-unit colors."""
    nx = require_networkx()
    g = nx.from_numpy_array(system.cm, create_using=nx.DiGraph)
    nx.relabel_nodes(
        g,
        dict(zip(range(system.substrate.size), system.unit_labels, strict=False)),
        copy=False,
    )
    sizes = system.substrate.tpm.alphabet_sizes
    colors = [
        _node_color(i in system.unit_indices, system.state[i], sizes[i])
        for i in range(system.substrate.size)
    ]
    return g, colors


def plot_system(
    system: Any, *, theme: Theme | None = None, **kwargs: Any
) -> tuple[Any, Any]:
    """Draw the units of a system or a substrate and the connections between them.

    An arrow means that one unit is an input to another. For a system, the figure shows
    the whole substrate: units of the system are blue and background units gray, light if
    they are OFF and dark if they are ON. A unit with more than two states is darker the
    higher its state. A substrate has no state, so its units all have the same color.

    Parameters
    ----------
    system : System or Substrate
        What to draw.
    theme : Theme, optional
        Background color and fonts.
    **kwargs : Any
        Passed to :func:`plot_graph`. ``pos`` gives the positions of the units, as a dict
        from label to ``(x, y)``.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    TypeError
        If ``system`` is neither a system nor a substrate.
    """
    if hasattr(system, "substrate") and hasattr(system, "unit_indices"):
        g, colors = _system_graph(system)
        kwargs.setdefault("node_color", colors)
        return plot_graph(g, theme=theme, **kwargs)
    if hasattr(system, "to_networkx"):
        kwargs.setdefault("node_color", NODE_COLORS[(True, 1)])
        return plot_graph(system.to_networkx(), theme=theme, **kwargs)
    raise TypeError(
        f"plot_system draws a System or a Substrate, not a {type(system).__name__}"
    )


def _tick_labels(n: int, square: bool, states: Any) -> list[str]:
    """Axis labels for a TPM axis of length ``n``.

    Explicit ``states`` win when their count matches; a square matrix with a
    power-of-two side is labeled with little-endian bit strings (a binary
    state-by-state TPM); anything else gets integer state indices.
    """
    if states is not None and len(states) == n:
        return list(states)
    if square and n >= 2 and (n & (n - 1)) == 0:
        return ["".join(map(str, s)) for s in utils.all_states(int(np.log2(n)))]
    return [str(i) for i in range(n)]


def _state_labels(alphabet_sizes: tuple[int, ...]) -> list[str]:
    """Every state as a string, in little-endian order.

    The units' state indices are written side by side (``"012"``), or
    separated by commas when a unit has more than ten states.
    """
    separator = "" if max(alphabet_sizes) <= 10 else ","
    return [
        separator.join(map(str, state)) for state in utils.all_states(alphabet_sizes)
    ]


def _check_tpm_size(num_states: int, max_states: int | None) -> None:
    """Raise unless a TPM over ``num_states`` states is within the limit."""
    if max_states is not None and num_states > max_states:
        raise ValueError(
            f"a state-by-state TPM over {num_states:,} states has "
            f"{num_states**2:,} cells, more than the {max_states:,} states "
            f"({max_states**2:,} cells) drawn by default. An image that "
            "large is not readable; plot a smaller substrate or a block of "
            "rows, or pass max_states=None to build and draw it anyway."
        )


def state_by_state(tpm: Any, max_states: int | None = MAX_TPM_STATES) -> np.ndarray:
    """Return the state-by-state transition probability matrix of a substrate.

    No plotting package is needed.

    Parameters
    ----------
    tpm : Substrate or FactoredTPM
        The substrate, or its TPM. Units can have any number of states.
    max_states : int or None, optional
        The largest number of states allowed, 4096 by default. ``None`` allows any
        number.

    Returns
    -------
    numpy.ndarray
        A square array. Entry ``[i, j]`` is the probability that the substrate is in
        state ``j`` at the next step if it is in state ``i``. States are in little-endian
        order: the first unit changes fastest.

    Raises
    ------
    ValueError
        If the substrate has more than ``max_states`` states.

    Notes
    -----
    Given the current state, the units are independent of each other, so each entry is a
    product of one probability per unit. Time and memory are proportional to the number
    of entries, the square of the number of states.
    """
    factored = getattr(tpm, "factored_tpm", tpm)
    sizes = tuple(int(k) for k in factored.alphabet_sizes)
    n = len(sizes)
    num_states = math.prod(sizes)
    _check_tpm_size(num_states, max_states)
    # Reversing the unit axes makes a row-major reshape enumerate the current
    # states in little-endian order.
    reverse = tuple(reversed(range(n)))
    matrix = np.ones((num_states, 1))
    for i, size in enumerate(sizes):
        per_state = (
            np.broadcast_to(factored.factor(i), (*sizes, size))
            .transpose(*reverse, n)
            .reshape(num_states, size)
        )
        # Unit ``i`` becomes the most significant digit of the next state.
        matrix = (per_state[:, :, None] * matrix[:, None, :]).reshape(num_states, -1)
    return matrix


def _tpm_matrix(tpm: Any, states: Any, max_states: int | None) -> tuple[np.ndarray, Any]:
    """The 2-D array ``plot_tpm`` draws and its state labels."""
    if hasattr(tpm, "factored_tpm") or (
        hasattr(tpm, "alphabet_sizes") and hasattr(tpm, "factor")
    ):
        matrix = state_by_state(tpm, max_states=max_states)
        if states is None:
            factored = getattr(tpm, "factored_tpm", tpm)
            if matrix.shape[0] > 0:
                states = _state_labels(tuple(int(k) for k in factored.alphabet_sizes))
        return matrix, states
    if hasattr(tpm, "substrate"):
        raise TypeError(
            "plot_tpm draws a substrate's TPM, not a System; pass "
            "system.substrate, or a 2-D array"
        )
    try:
        matrix = np.asarray(tpm, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(
            "plot_tpm draws a Substrate, a FactoredTPM or a 2-D array of "
            f"probabilities; this {type(tpm).__name__} does not hold numbers. "
            "Pass the substrate itself to plot its state-by-state TPM"
        ) from None
    if matrix.ndim != 2:
        raise ValueError(
            f"plot_tpm draws a 2-D array, but got one of shape {matrix.shape}; "
            "pass the substrate itself (or its TPM object) to plot the "
            "state-by-state TPM"
        )
    _check_tpm_size(max(matrix.shape), max_states)
    return matrix, states


def plot_tpm(
    tpm: Any,
    figsize: tuple[float, float] = (10, 12),
    clim: tuple[float, float] | None = None,
    cmap: str | None = None,
    label_fontsize: float = 8,
    show_label_threshold: int = 64,
    xticks_top: bool = True,
    states: Any = None,
    max_states: int | None = MAX_TPM_STATES,
    *,
    fig: Any = None,
    ax: Any = None,
    theme: Theme | None = None,
) -> tuple[Any, Any]:
    """Plot a transition probability matrix (TPM) as a heatmap.

    Each row is a current state and each column a next state. Color shows the probability
    of going from one to the other. A state is written as the states of the units, first
    unit first: ``10`` means that A is ON and B is OFF.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        A substrate or its TPM, drawn as the state-by-state matrix that
        :func:`state_by_state` returns. A 2-D array is drawn as it is.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    clim : tuple of float, optional
        Lowest and highest value of the color scale. The default is the range of the
        data.
    cmap : str, optional
        Name of a Matplotlib colormap. The default is that of ``theme``, or
        ``"viridis"``.
    label_fontsize : float, optional
        Font size of the state labels.
    show_label_threshold : int, optional
        The largest number of states for which each state is labeled. Default 64.
    xticks_top : bool, optional
        Whether the labels of the next states are above the matrix (the default) or
        below.
    states : Sequence[str], optional
        Labels of the states. The default is as above for a substrate or its TPM. The
        states of a square array whose size is a power of 2 are labeled as those of
        binary units, in little-endian order, and those of any other array are numbered.
    max_states : int or None, optional
        The largest number of states allowed, 4096 by default. ``None`` allows any
        number.
    fig, ax : matplotlib Figure and Axes, optional
        An existing figure or axes to draw in.
    theme : Theme, optional
        Background color, colormap and fonts.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and its axes.

    Raises
    ------
    TypeError
        If ``tpm`` is a system (pass ``system.substrate``) or does not hold numbers.
    ValueError
        If ``tpm`` is an array that is not 2-D, or there are more than ``max_states``
        states.
    """
    plt = require_matplotlib()
    tpm, states = _tpm_matrix(tpm, states, max_states)
    resolved_cmap = (
        cmap
        if cmap is not None
        else (resolve_mpl_cmap(theme.colorscale) if theme is not None else "viridis")
    )
    if ax is None:
        figure = plt.figure(figsize=figsize) if fig is None else fig
        axes = figure.add_subplot(111)
        im = axes.imshow(tpm, cmap=resolved_cmap)
        axes.grid(False)
        for spine in axes.spines.values():
            spine.set_visible(False)
        pos = axes.get_position()
        cax = figure.add_axes((pos.x1 + 0.05, pos.y0, 0.05, pos.height))
        figure.colorbar(im, cax=cax)
    else:
        axes = ax
        figure = axes.figure if fig is None else fig
        im = axes.imshow(tpm, cmap=resolved_cmap)
        axes.grid(False)
        for spine in axes.spines.values():
            spine.set_visible(False)
        figure.colorbar(im, ax=axes)
    if clim is not None:
        im.set_clim(*clim)
    square = tpm.shape[0] == tpm.shape[1]
    if tpm.shape[1] <= show_label_threshold:
        axes.set_xticks(
            list(range(tpm.shape[1])),
            labels=_tick_labels(tpm.shape[1], square, states),
            rotation=90,
            fontsize=label_fontsize,
        )
        axes.xaxis.set_ticks_position("top" if xticks_top else "bottom")
        axes.xaxis.set_label_position("top" if xticks_top else "bottom")
    if tpm.shape[0] <= show_label_threshold:
        axes.set_yticks(
            list(range(tpm.shape[0])),
            labels=_tick_labels(tpm.shape[0], square, states),
            fontsize=label_fontsize,
        )
    apply_theme_to_mpl(figure, axes, theme)
    return figure, axes
