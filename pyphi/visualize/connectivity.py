"""Plots of the connections between units and of transition probabilities."""

from __future__ import annotations

import math
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi import utils
from pyphi.visualize._deps import require_matplotlib
from pyphi.visualize._deps import require_matplotlib_colors
from pyphi.visualize._deps import require_networkx
from pyphi.visualize._labels import state_labels
from pyphi.visualize._matplotlib import colormap
from pyphi.visualize._matplotlib import css_color
from pyphi.visualize._matplotlib import finish
from pyphi.visualize._matplotlib import name_positions
from pyphi.visualize._matplotlib import new_axes
from pyphi.visualize.theme import Theme

#: The largest number of states whose state-by-state TPM :func:`plot_tpm`
#: builds or draws unless told otherwise. 4,096 states (12 binary units) is a
#: 16.8-million-cell image, about 134 MB as float64.
MAX_TPM_STATES = 4096


def _unit_color(in_system: bool, state: int, n_states: int) -> tuple[float, ...]:
    """Return the color of a unit, which is darker the higher its state.

    Black text can be read on all of them.
    """
    ends = ("lightblue", "steelblue") if in_system else ("lightgrey", "darkgrey")
    light, dark = map(np.array, map(require_matplotlib_colors().to_rgb, ends))
    return tuple(light + (dark - light) * state / max(1, n_states - 1))


def plot_graph(
    g: Any,
    *,
    pos: Mapping[Any, Sequence[float]] | None = None,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Draw a directed graph as labeled circles connected by arrows.

    To draw a substrate or a system, use :func:`plot_system`, which labels the units and
    shows their states.

    Parameters
    ----------
    g : networkx.DiGraph or array_like
        The graph, or a connectivity matrix, in which ``g[i][j]`` is nonzero if there is
        an arrow from ``i`` to ``j``.
    pos : dict, optional
        The position ``(x, y)`` of each node. By default, the nodes are on a circle,
        clockwise from the left.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches.
    theme : Theme, optional
        Colors and fonts. The default is Matplotlib's settings.
    ax : matplotlib.axes.Axes, optional
        Axes to draw in. By default, a new figure is made.
    **kwargs : Any
        Passed to ``networkx.draw_networkx``.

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
    ax = new_axes(ax, figsize)
    if pos is None:
        angles = np.pi * (1 - 2 * np.arange(len(g)) / max(1, len(g)))
        circle = np.column_stack([np.cos(angles), np.sin(angles)])
        # Rounded because the size of the loops depends on the height of the drawing.
        circle = (circle * min(1, len(g) - 1)).round(12)
        pos = dict(zip(g, circle, strict=True))
        ax.update_datalim([(-1, -1), (1, 1)])
    line_color = css_color(theme.text_color) if theme else plt.rcParams["text.color"]
    options = {
        "with_labels": True,
        "arrowsize": 20,
        "node_size": 700,
        "node_color": "white",
        "edgecolors": line_color,
        "edge_color": line_color,
    }
    nx.draw_networkx(g, pos=pos, ax=ax, **(options | kwargs))
    ax.set_axis_off()
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.15)
    return finish(ax, theme)


def plot_system(system: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Draw the units of a system or a substrate and the connections between them.

    An arrow from A to B means that the next state of B depends on A. For a system, the
    figure shows the whole substrate, without the connections that are cut. Units of the
    system are blue and background units gray, light if they are OFF and dark if they are
    ON. A unit with more than two states is darker the higher its state. A substrate has
    no state, so its units are white.

    Parameters
    ----------
    system : System or Substrate
        What to draw.
    **kwargs : Any
        Options of :func:`plot_graph`, such as ``pos``, ``figsize``, ``theme`` and
        ``ax``. ``pos`` gives the positions of the units, as a dict from label to
        ``(x, y)``.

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
        nx = require_networkx()
        graph = nx.from_numpy_array(system._effective_cm, create_using=nx.DiGraph)
        graph = nx.relabel_nodes(graph, dict(enumerate(system.unit_labels)))
        sizes = system.substrate.tpm.alphabet_sizes
        colors = [
            _unit_color(i in system.unit_indices, state, size)
            for i, (state, size) in enumerate(zip(system.state, sizes, strict=True))
        ]
        kwargs.setdefault("node_color", colors)
    elif hasattr(system, "to_networkx"):
        graph = system.to_networkx()
    else:
        raise TypeError(
            f"plot_system draws a System or a Substrate, not a {type(system).__name__}"
        )
    return plot_graph(graph, **kwargs)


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
    """Return the 2-D array that ``plot_tpm`` draws, and the labels of its states."""
    if hasattr(tpm, "alphabet_sizes") or hasattr(tpm, "factored_tpm"):
        matrix = state_by_state(tpm, max_states=max_states)
        if states is None:
            space = tpm.state_space
            states = state_labels(
                [names[i] for names, i in zip(space, state, strict=True)]
                for state in utils.all_states([len(names) for names in space])
            )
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
    size = matrix.shape[0]
    if states is None and matrix.shape == (size, size) and size.bit_count() == 1:
        states = state_labels(utils.all_states(size.bit_length() - 1))
    return matrix, states


def plot_tpm(
    tpm: Any,
    *,
    states: Sequence[str] | None = None,
    clim: tuple[float, float] | None = None,
    cmap: str | None = None,
    label_fontsize: float = 8,
    show_label_threshold: int = 64,
    xticks_top: bool = True,
    max_states: int | None = MAX_TPM_STATES,
    figsize: tuple[float, float] | None = None,
    theme: Theme | None = None,
    ax: Any = None,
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
    states : Sequence of str, optional
        Labels of the states. The default is as above for a substrate or its TPM. The
        states of a square array whose size is a power of 2 are labeled as those of
        binary units, in little-endian order, and those of any other array are numbered.
    clim : tuple of float, optional
        Lowest and highest value of the color scale. The default is the range of the
        data.
    cmap : str, optional
        Name of a Matplotlib colormap. The default is that of ``theme``, or
        ``"viridis"``.
    label_fontsize : float, optional
        Font size of the state labels.
    show_label_threshold : int, optional
        The largest number of states for which the axes have these labels, 64 by default.
        If there is no room for all of them, only every second, third and so on is given.
    xticks_top : bool, optional
        Whether the labels of the next states are above the matrix (the default) or
        below.
    max_states : int or None, optional
        The largest number of states allowed, 4096 by default. ``None`` allows any
        number.
    figsize : tuple of float, optional
        Width and height of a new figure, in inches. By default, it is larger for more
        states.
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
    TypeError
        If ``tpm`` is a system (pass ``system.substrate``) or does not hold numbers.
    ValueError
        If ``tpm`` is an array that is not 2-D, there are more than ``max_states``
        states, or ``states`` has more or fewer labels than there are states.
    """
    matrix, states = _tpm_matrix(tpm, states, max_states)
    if states is not None and len(states) not in matrix.shape:
        raise ValueError(
            f"states has {len(states)} labels for a matrix of shape {matrix.shape}"
        )
    n_rows, n_columns = matrix.shape
    side = 2.5 + 0.13 * min(64, max(n_rows, n_columns))
    ax = new_axes(ax, figsize or (side + 1.2, side + 0.4))
    image = ax.imshow(matrix, cmap=cmap or colormap(theme, "viridis"))
    if clim is not None:
        image.set_clim(*clim)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_ylabel("current state")
    if n_rows == n_columns:
        ax.set_xlabel("next state")
    for axis, size in ((ax.xaxis, n_columns), (ax.yaxis, n_rows)):
        labels = states if states is not None and len(states) == size else range(size)
        if size <= show_label_threshold:
            name_positions(axis, [str(label) for label in labels], label_fontsize)
    if xticks_top:
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
    ax.figure.colorbar(image, ax=ax, label="probability")
    return finish(ax, theme)
