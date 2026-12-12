# connectivity.py
"""Functions for determining substrate connectivity properties."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray


def subadjacency(
    cm: ArrayLike, source: tuple[int, ...], target: tuple[int, ...] | None = None
) -> NDArray[np.int_]:
    """Return the sub-adjacency matrix for two groups of nodes.

    This gives the connections from the first group to the second group.

    Parameters
    ----------
    cm : ArrayLike
        A connectivity matrix.
    source : tuple[int]
        The source nodes.
    target : tuple[int] or None
        The target nodes. If ``None``, defaults to the same nodes as
        ``source``.

    Examples
    --------
    >>> cm = np.identity(5)
    >>> subadjacency(cm, (2, 3))
    array([[1., 0.],
           [0., 1.]])
    >>> subadjacency(cm, (0, 1), (1, 2))
    array([[0., 0.],
           [1., 0.]])
    """
    cm_array = np.asarray(cm)
    if target is None:
        target = source
    return cm_array[np.ix_(source, target)]


def apply_boundary_conditions_to_cm(
    external_indices: tuple[int, ...], cm: ArrayLike
) -> NDArray[np.int_]:
    """Remove connections to or from external nodes."""
    cm_array = np.asarray(cm).copy()
    cm_array[external_indices, :] = 0  # Zero-out row
    cm_array[:, external_indices] = 0  # Zero-out columnt
    return cm_array


def get_inputs_from_cm(index: int, cm: ArrayLike) -> tuple[int, ...]:
    """Return indices of inputs to the node with the given index."""
    cm_array = np.asarray(cm)
    return tuple(i for i in range(cm_array.shape[0]) if cm_array[i][index])


def get_outputs_from_cm(index: int, cm: ArrayLike) -> tuple[int, ...]:
    """Return indices of the outputs of node with the given index."""
    cm_array = np.asarray(cm)
    return tuple(i for i in range(cm_array.shape[0]) if cm_array[index][i])


def causally_significant_nodes(cm: ArrayLike) -> tuple[int, ...]:
    """Return indices of nodes that have both inputs and outputs."""
    cm_array = np.asarray(cm)
    inputs = cm_array.sum(0)
    outputs = cm_array.sum(1)
    nodes_with_inputs_and_outputs = np.logical_and(inputs > 0, outputs > 0)
    return tuple(int(i) for i in np.where(nodes_with_inputs_and_outputs)[0])


# TODO: better name?
def relevant_connections(
    n: int, _from: tuple[int, ...], to: tuple[int, ...]
) -> NDArray[np.float64]:
    """Construct a connectivity matrix.

    Parameters
    ----------
    n : int
        The number of nodes (the matrix is ``n`` × ``n``).
    _from : tuple[int]
        Nodes with outgoing connections to ``to``.
    to : tuple[int]
        Nodes with incoming connections from ``_from``.

    Returns
    -------
    np.ndarray
        An ``n`` × ``n`` connectivity matrix whose ``(i, j)``-th entry is ``1``
        if ``i`` is in ``_from`` and ``j`` is in ``to``, and ``0`` otherwise.
    """
    cm = np.zeros((n, n))

    # Don't try and index with empty arrays. Older versions of NumPy
    # (at least up to 1.9.3) break with empty array indices.
    if not _from or not to:
        return cm

    cm[np.ix_(_from, to)] = 1
    return cm


def block_cm(cm: ArrayLike) -> bool:
    """Return whether ``cm`` can be arranged as a block connectivity matrix.

    If so, the corresponding mechanism/purview is trivially reducible.
    Technically, only square matrices are "block diagonal", but the notion of
    connectivity carries over.

    We test for block connectivity by trying to grow a block of nodes such
    that:

    - 'source' nodes only input to nodes in the block
    - 'sink' nodes only receive inputs from source nodes in the block

    For example, the following connectivity matrix represents connections from
    ``nodes1 = A, B, C`` to ``nodes2 = D, E, F, G`` (without loss of
    generality, note that ``nodes1`` and ``nodes2`` may share elements)::

         D  E  F  G
      A [1, 1, 0, 0]
      B [1, 1, 0, 0]
      C [0, 0, 1, 1]

    Since nodes AB only connect to nodes DE, and node C only connects to
    nodes FG, the subgraph is reducible, because the cut ::

      A,B    C
      ─── ✕ ───
      D,E   F,G

    does not change the structure of the graph.
    """
    cm_array = np.asarray(cm)
    if np.any(cm_array.sum(1) == 0):
        return True
    if np.all(cm_array.sum(1) == 1):
        return True

    outputs = list(range(cm_array.shape[1]))

    # CM helpers:
    def outputs_of(nodes: list[int] | NDArray[np.intp]) -> NDArray[np.intp]:
        """Return all nodes that `nodes` connect to (output to)."""
        return np.where(cm_array[nodes, :].sum(0))[0]

    def inputs_to(nodes: list[int] | NDArray[np.intp]) -> NDArray[np.intp]:
        """Return all nodes which connect to (input to) `nodes`."""
        return np.where(cm_array[:, nodes].sum(1))[0]

    # Start: source node with most outputs
    sources = [int(np.argmax(cm_array.sum(1)))]
    sinks = outputs_of(sources)
    sink_inputs = inputs_to(sinks)

    while True:
        if np.array_equal(sink_inputs, sources):
            # sources exclusively connect to sinks.
            # There are no other nodes which connect sink nodes,
            # hence set(sources) + set(sinks) form a component
            # which is not connected to the rest of the graph
            return True

        # Recompute sources, sinks, and sink_inputs
        sources = sink_inputs
        sinks = outputs_of(sources)
        sink_inputs = inputs_to(sinks)

        # Considering all output nodes?
        if np.array_equal(sinks, outputs):
            return False


@lru_cache(maxsize=8)
def _row_masks(
    shape: tuple[int, ...], dtype: np.dtype, edges: bytes
) -> tuple[list[int], list[int]]:
    """Pack outgoing edges into integers, keyed by the current matrix contents."""
    array = np.frombuffer(edges, dtype=dtype).reshape(shape)
    packed = np.packbits(array, axis=1, bitorder="little")
    return [int.from_bytes(row, "little") for row in packed], [
        1 << j for j in range(shape[1])
    ]


def _cm_masks(cm: ArrayLike) -> tuple[list[int], list[int]]:
    """Return cached ``(row_masks, bit_masks)`` for connectivity matrix ``cm``."""
    matrix = np.asarray(cm)
    if matrix.dtype.kind not in "biu":
        matrix = matrix.astype(bool)
    return _row_masks(matrix.shape, matrix.dtype, matrix.tobytes())


def _block_reducible_masks(
    rows: list[int],
    bits: list[int],
    nodes1: tuple[int, ...],
    nodes2: tuple[int, ...],
) -> bool:
    """Return whether connections from ``nodes1`` to ``nodes2`` are reducible
    using precomputed ``(rows, bits)`` from :func:`_cm_masks`."""
    if not nodes1 or not nodes2:
        return True
    targets = 0
    for j in nodes2:
        targets |= bits[j]

    # Grow the component of the first source on the sink side of the
    # bipartite graph. Every source must touch it and every sink be reached.
    reached = rows[nodes1[0]] & targets
    while reached:
        previous = reached
        all_sources = True
        for i in nodes1:
            neighbors = rows[i] & targets
            if not neighbors:
                return True
            if neighbors & reached:
                reached |= neighbors
            else:
                all_sources = False
        if reached == previous or all_sources:
            return reached != targets or not all_sources
    return True


def block_reducible(
    cm: ArrayLike, nodes1: tuple[int, ...], nodes2: tuple[int, ...]
) -> bool:
    """Return whether connections from ``nodes1`` to ``nodes2`` are reducible.

    Parameters
    ----------
    cm : np.ndarray
        The substrate's connectivity matrix.
    nodes1 : tuple[int]
        Source nodes.
    nodes2 : tuple[int]
        Sink nodes.
    """
    if not nodes1 or not nodes2:
        return True
    rows, bits = _cm_masks(cm)
    return _block_reducible_masks(rows, bits, nodes1, nodes2)


def _reaches_all(adj: list[int], n: int) -> bool:
    """Return whether vertex 0 reaches all ``n`` vertices along bitmask edges."""
    visited = 1
    frontier = 1
    full = (1 << n) - 1
    while frontier:
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            nxt |= adj[lsb.bit_length() - 1]
            f ^= lsb
        frontier = nxt & ~visited
        visited |= frontier
        if visited == full:
            return True
    return False


def _connected(cm: ArrayLike, nodes: tuple[int, ...] | None, connection: str) -> bool:
    """Test connectivity for the connectivity matrix."""
    cm_arr = np.asarray(subadjacency(cm, nodes) if nodes is not None else cm)
    n = cm_arr.shape[0]
    if n <= 1:
        return True
    nonzero = cm_arr != 0
    fwd = [0] * n
    rev = [0] * n
    for i in range(n):
        row = nonzero[i]
        mask = 0
        for j in range(n):
            if row[j]:
                mask |= 1 << j
                rev[j] |= 1 << i
        fwd[i] = mask
    if connection == "weak":
        undir = [fwd[i] | rev[i] for i in range(n)]
        return _reaches_all(undir, n)
    if connection == "strong":
        return _reaches_all(fwd, n) and _reaches_all(rev, n)
    raise ValueError(
        f"Unknown connection type {connection!r}; expected 'weak' or 'strong'"
    )


def is_strong(cm: ArrayLike, nodes: tuple[int, ...] | None = None) -> bool:
    """Return whether the connectivity matrix is strongly connected.

    Remember that a singleton graph is strongly connected.

    Parameters
    ----------
    cm : np.ndarray
        A square connectivity matrix.
    nodes : tuple[int] or None
        A subset of nodes to consider. If ``None`` (the default), all nodes
        are considered.
    """
    return _connected(cm, nodes, "strong")


def is_weak(cm: ArrayLike, nodes: tuple[int, ...] | None = None) -> bool:
    """Return whether the connectivity matrix is weakly connected.

    Parameters
    ----------
    cm : np.ndarray
        A square connectivity matrix.
    nodes : tuple[int] or None
        A subset of nodes to consider. If ``None`` (the default), all nodes
        are considered.
    """
    return _connected(cm, nodes, "weak")


def is_full(cm: ArrayLike, nodes1: tuple[int, ...], nodes2: tuple[int, ...]) -> bool:
    """Test connectivity of one set of nodes to another.

    Parameters
    ----------
    cm : np.ndarray
        The connectivity matrix.
    nodes1 : tuple[int]
        The nodes whose outputs to ``nodes2`` will be tested.
    nodes2 : tuple[int]
        The nodes whose inputs from ``nodes1`` will be tested.

    Returns
    -------
    bool
        ``True`` if all elements in ``nodes1`` output to some element in
        ``nodes2`` and all elements in ``nodes2`` have an input from some
        element in ``nodes1``, or if either set of nodes is empty; ``False``
        otherwise.
    """
    if not nodes1 or not nodes2:
        return True

    cm_sub = subadjacency(cm, nodes1, nodes2)

    # Do all nodes have at least one connection?
    return bool(cm_sub.sum(0).all() and cm_sub.sum(1).all())
