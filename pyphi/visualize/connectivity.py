# visualize/connectivity.py
"""Visualize system connectivity information."""

import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from pyphi import utils

from .distribution import all_states_str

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


def _node_color(in_system, state, num_states):
    """Color for one unit: hue family by membership, intensity by state.

    Binary units keep the exact ``NODE_COLORS`` entries; units with a larger
    alphabet interpolate the same family from its light end (state 0) to its
    dark end (state ``num_states - 1``).
    """
    if num_states <= 2:
        return NODE_COLORS[(in_system, state)]
    light, dark = ("lightblue", "darkblue") if in_system else ("lightgrey", "darkgrey")
    fraction = state / (num_states - 1)
    return tuple(
        (1 - fraction) * np.array(mcolors.to_rgb(light))
        + fraction * np.array(mcolors.to_rgb(dark))
    )


def plot_graph(g, **kwargs):
    """Draw a directed graph with labeled nodes.

    Parameters
    ----------
    g : networkx.DiGraph or array_like
        The graph to draw. A square array is read as a connectivity matrix,
        with ``g[i][j]`` nonzero meaning an edge from node ``i`` to node
        ``j``.
    **kwargs
        Passed to :func:`networkx.draw_networkx`, overriding the defaults
        (labels on, ``arrowsize=20``, ``node_size=600``, white labels). Pass
        ``ax`` to draw into existing axes; otherwise the current axes are
        used.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.

    Raises
    ------
    TypeError
        If ``g`` is neither a graph nor a square array.
    """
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
    kwargs = {
        **{
            "with_labels": True,
            "arrowsize": 20,
            "node_size": 600,
            "font_color": "white",
        },
        **kwargs,
    }
    ax = kwargs.setdefault("ax", None) or plt.gca()
    kwargs["ax"] = ax
    nx.draw_networkx(g, **kwargs)
    ax.set_axis_off()
    return ax.figure, ax


def _system_graph(system):
    """Directed graph of the system's connectivity and per-unit colors."""
    g = nx.from_numpy_array(system.cm, create_using=nx.DiGraph)
    nx.relabel_nodes(
        g,
        dict(zip(range(system.substrate.size), system.node_labels, strict=False)),
        copy=False,
    )
    sizes = system.substrate.tpm.alphabet_sizes
    colors = [
        _node_color(i in system.node_indices, system.state[i], sizes[i])
        for i in range(system.substrate.size)
    ]
    return g, colors


def plot_system(system, **kwargs):
    """Draw the connectivity graph of a system or of a substrate.

    For a system, each node is colored by whether it belongs to the system
    (blue) or the background (grey), darker for higher states. A substrate
    has no state and no candidate system, so its units share one color.

    Parameters
    ----------
    system : System or Substrate
        What to draw.
    **kwargs
        Passed to :func:`plot_graph`.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.

    Raises
    ------
    TypeError
        If ``system`` is neither a system nor a substrate.
    """
    if hasattr(system, "substrate") and hasattr(system, "node_indices"):
        g, colors = _system_graph(system)
        kwargs.setdefault("node_color", colors)
        return plot_graph(g, **kwargs)
    if hasattr(system, "to_networkx"):
        kwargs.setdefault("node_color", NODE_COLORS[(True, 1)])
        return plot_graph(system.to_networkx(), **kwargs)
    raise TypeError(
        f"plot_system draws a System or a Substrate, not a {type(system).__name__}"
    )


def _tick_labels(n, square, states):
    """Axis labels for a TPM axis of length ``n``.

    Explicit ``states`` win when their count matches; a square matrix with a
    power-of-two side is labeled with little-endian bit strings (a binary
    state-by-state TPM); anything else gets integer state indices.
    """
    if states is not None and len(states) == n:
        return list(states)
    if square and n >= 2 and (n & (n - 1)) == 0:
        return list(all_states_str(int(np.log2(n))))
    return [str(i) for i in range(n)]


def _state_labels(alphabet_sizes):
    """Every state as a string, in little-endian order.

    The units' state indices are written side by side (``"012"``), or
    separated by commas when a unit has more than ten states.
    """
    separator = "" if max(alphabet_sizes) <= 10 else ","
    return [
        separator.join(map(str, state)) for state in utils.all_states(alphabet_sizes)
    ]


def _check_tpm_size(num_states, max_states):
    """Raise unless a TPM over ``num_states`` states is within the limit."""
    if max_states is not None and num_states > max_states:
        raise ValueError(
            f"a state-by-state TPM over {num_states:,} states has "
            f"{num_states**2:,} cells, more than the {max_states:,} states "
            f"({max_states**2:,} cells) drawn by default. An image that "
            "large is not readable; plot a smaller substrate or a block of "
            "rows, or pass max_states=None to build and draw it anyway."
        )


def state_by_state(tpm, max_states=MAX_TPM_STATES):
    """Return the state-by-state transition probability matrix of a substrate.

    Parameters
    ----------
    tpm : Substrate or FactoredTPM
        The substrate, or its TPM. Units may have any number of states.
    max_states : int or None, optional
        Refuse a state space larger than this; None removes the limit.

    Returns
    -------
    numpy.ndarray
        A square array with one row and one column per state. Entry
        ``[i, j]`` is the probability that the substrate is in state ``j``
        at the next step given that it is in state ``i`` now. States are in
        little-endian order (the first unit varies fastest), the order of
        :func:`pyphi.utils.all_states`.

    Raises
    ------
    ValueError
        If the substrate has more than ``max_states`` states.

    Notes
    -----
    Units are conditionally independent given the current state, so each
    entry is the product over units of the unit's next-state probability.
    The matrix is built with array operations, one unit at a time, and takes
    time and memory proportional to the number of its cells.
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


def _tpm_matrix(tpm, states, max_states):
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
    tpm,
    figsize=(10, 12),
    clim=None,
    cmap="viridis",
    label_fontsize=8,
    show_label_threshold=64,
    xticks_top=True,
    states=None,
    max_states=MAX_TPM_STATES,
):
    """Plot a TPM as a heatmap with state tick labels.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        A substrate or its TPM, drawn as the state-by-state matrix (see
        :func:`state_by_state`), with units of any number of states; or a
        2-D array, drawn as it is, with rows as current states.
    figsize : tuple of float, optional
        Figure size.
    clim : tuple of float, optional
        Lower and upper limits of the color scale. Defaults to the range of
        the data.
    cmap : str, optional
        Matplotlib colormap name.
    label_fontsize : float, optional
        Font size of the state tick labels.
    show_label_threshold : int, optional
        An axis longer than this many states gets Matplotlib's default ticks
        and no state labels.
    xticks_top : bool, optional
        Put the next-state tick labels above the image (the default) or
        below it.
    states : Sequence[str], optional
        Explicit state labels. An axis is labeled with them when its length
        equals ``len(states)``. If None, a substrate or TPM object is labeled
        with its states in little-endian order, each written as the units'
        state indices side by side. A bare array carries no alphabet: a
        square one with a power-of-two side is taken to describe binary
        units and labeled with little-endian bit strings, and any other
        gets integer state indices.
    max_states : int or None, optional
        Refuse to build or draw a matrix over more states than this (4,096
        by default); None removes the limit.

    Returns
    -------
    tuple
        The Matplotlib figure and axes.

    Raises
    ------
    TypeError
        If ``tpm`` is a system, or an array that does not hold numbers.
    ValueError
        If ``tpm`` is an array that is not 2-D, or the matrix has more than
        ``max_states`` states.
    """
    tpm, states = _tpm_matrix(tpm, states, max_states)
    fig = plt.figure(figsize=figsize)
    ax = plt.axes()
    im = ax.imshow(tpm, cmap=cmap)
    plt.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes(  # pyright: ignore[reportCallIssue]
        [  # pyright: ignore[reportArgumentType]
            ax.get_position().x1 + 0.05,
            ax.get_position().y0,
            0.05,
            ax.get_position().height,
        ]
    )
    plt.colorbar(im, cax=cax)
    if clim is not None:
        im.set_clim(*clim)
    square = tpm.shape[0] == tpm.shape[1]
    if tpm.shape[1] <= show_label_threshold:
        ax.set_xticks(
            list(range(tpm.shape[1])),
            labels=_tick_labels(tpm.shape[1], square, states),
            rotation=90,
            fontsize=label_fontsize,
        )
        ax.xaxis.set_ticks_position("top" if xticks_top else "bottom")
        ax.xaxis.set_label_position("top" if xticks_top else "bottom")
    if tpm.shape[0] <= show_label_threshold:
        ax.set_yticks(
            list(range(tpm.shape[0])),
            labels=_tick_labels(tpm.shape[0], square, states),
            fontsize=label_fontsize,
        )
    return fig, ax
