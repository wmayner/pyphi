# connectivity.py
"""Functions on connectivity matrices.

Entry ``[i, j]`` of a connectivity matrix is 1 if there is a connection from
unit ``i`` to unit ``j``, and 0 if there is not. Rows are therefore sources and
columns are targets. See :ref:`cm-conventions`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache


def subadjacency(
    cm: ArrayLike, source: tuple[int, ...], target: tuple[int, ...] | None = None
) -> NDArray[np.int_]:
    """Return the connections from one group of units to another, as a matrix.

    Parameters
    ----------
    cm : array_like
        A connectivity matrix.
    source : tuple of int
        The units that the connections come from.
    target : tuple of int, optional
        The units that the connections go to. ``None`` uses the units in
        ``source``.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(len(source), len(target))``. Entry ``[i, j]`` is the
        connection from ``source[i]`` to ``target[j]``.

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
    """Return a copy of a connectivity matrix without the connections of some units.

    Parameters
    ----------
    external_indices : tuple of int
        The units to disconnect.
    cm : array_like
        A connectivity matrix.

    Returns
    -------
    numpy.ndarray
        The new matrix, of the same shape, with the rows and columns of those
        units set to 0.
    """
    cm_array = np.asarray(cm).copy()
    cm_array[external_indices, :] = 0  # Zero-out row
    cm_array[:, external_indices] = 0  # Zero-out column
    return cm_array


def get_inputs_from_cm(index: int, cm: ArrayLike) -> tuple[int, ...]:
    """Return the units that have a connection to a given unit.

    Parameters
    ----------
    index : int
        The index of the unit.
    cm : array_like
        A connectivity matrix.

    Returns
    -------
    tuple of int
        The indices of its input units, in ascending order.
    """
    cm_array = np.asarray(cm)
    return tuple(i for i in range(cm_array.shape[0]) if cm_array[i][index])


def get_outputs_from_cm(index: int, cm: ArrayLike) -> tuple[int, ...]:
    """Return the units that a given unit has a connection to.

    Parameters
    ----------
    index : int
        The index of the unit.
    cm : array_like
        A connectivity matrix.

    Returns
    -------
    tuple of int
        The indices of its output units, in ascending order.
    """
    cm_array = np.asarray(cm)
    return tuple(i for i in range(cm_array.shape[0]) if cm_array[index][i])


def causally_significant_units(cm: ArrayLike) -> tuple[int, ...]:
    """Return the units that have at least one input and at least one output.

    A system that contains any other unit has φₛ = 0, because it is not strongly
    connected or is a single unit with no connection to itself. A search for
    complexes therefore needs to consider only the units returned here.

    Parameters
    ----------
    cm : array_like
        A connectivity matrix.

    Returns
    -------
    tuple of int
        The indices of those units, in ascending order.
    """
    cm_array = np.asarray(cm)
    inputs = cm_array.sum(0)
    outputs = cm_array.sum(1)
    nodes_with_inputs_and_outputs = np.logical_and(inputs > 0, outputs > 0)
    return tuple(int(i) for i in np.where(nodes_with_inputs_and_outputs)[0])


def relevant_connections(
    n: int, _from: tuple[int, ...], to: tuple[int, ...]
) -> NDArray[np.float64]:
    """Return a matrix with every connection from one group of units to another.

    Parameters
    ----------
    n : int
        The number of units in the substrate.
    _from : tuple of int
        The units that the connections come from.
    to : tuple of int
        The units that the connections go to.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(n, n)``. Entry ``[i, j]`` is 1 if ``i`` is in
        ``_from`` and ``j`` is in ``to``, and 0 otherwise.
    """
    cm = np.zeros((n, n))

    # An empty source or target set gives an all-zero matrix.
    if not _from or not to:
        return cm

    cm[np.ix_(_from, to)] = 1
    return cm


def block_cm(cm: ArrayLike) -> bool:
    """Return whether a connectivity matrix splits into blocks that are not connected.

    It does if its sources (rows) and targets (columns) can be divided into two
    groups such that no source in one group connects to a target in the other. If
    these are a mechanism and a purview, the purview can't be the mechanism's maximal
    cause or effect. Either a partition between the two groups cuts no connection, so
    φ is zero, or a purview unit has no connection with the mechanism, and φ is at
    least as large without this unit.

    Parameters
    ----------
    cm : array_like
        The connections from a group of sources to a group of targets, which may
        be different units and different in number.

    Returns
    -------
    bool
        True if the matrix splits into blocks. An empty matrix does.

    Raises
    ------
    ValueError
        If ``cm`` is not two-dimensional.

    Notes
    -----
    In this matrix, A and B connect only to D and E, and C connects only to F and
    G::

         D  E  F  G
      A [1, 1, 0, 0]
      B [1, 1, 0, 0]
      C [0, 0, 1, 1]

    Cutting between the groups {A, B; D, E} and {C; F, G} removes no connection.
    """
    cm_array = np.asarray(cm)
    if cm_array.size == 0:
        return True
    if cm_array.ndim != 2:
        raise ValueError(f"connectivity matrix must be 2-D; got shape {cm_array.shape}")
    nrows, ncols = cm_array.shape
    return block_reducible(cm_array, tuple(range(nrows)), tuple(range(ncols)))


@lru_cache(maxsize=8)
def _row_masks(
    shape: tuple[int, ...], dtype: np.dtype, edges: bytes
) -> tuple[list[int], list[int]]:
    """Pack the outgoing connections of each unit into the bits of an integer."""
    array = np.frombuffer(edges, dtype=dtype).reshape(shape)
    packed = np.packbits(array, axis=1, bitorder="little")
    return [int.from_bytes(row, "little") for row in packed], [
        1 << j for j in range(shape[1])
    ]


_register_cache(_FunctoolsCacheAdapter("connectivity.row_masks", _row_masks))


def _cm_masks(cm: ArrayLike) -> tuple[list[int], list[int]]:
    """Return the rows of a connectivity matrix as integers, and each column's bit."""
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
    """Compute :func:`block_reducible` for a matrix packed by :func:`_cm_masks`."""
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
    """Return whether the connections between two groups split into separate blocks.

    This is :func:`block_cm` for the part of a substrate's connectivity matrix that
    connects the two groups.

    Parameters
    ----------
    cm : array_like
        The connectivity matrix of the substrate.
    nodes1 : tuple of int
        The units that the connections come from.
    nodes2 : tuple of int
        The units that the connections go to.

    Returns
    -------
    bool
        True if the units can be divided into two groups with no connection from
        ``nodes1`` to ``nodes2`` between them, or if either group is empty.
    """
    if not nodes1 or not nodes2:
        return True
    rows, bits = _cm_masks(cm)
    return _block_reducible_masks(rows, bits, nodes1, nodes2)


def _reaches_all(adj: list[int], n: int) -> bool:
    """Return whether vertex 0 reaches all ``n`` vertices, given their edges as bits."""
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
    """Return whether units are connected, in the ``"weak"`` or ``"strong"`` sense."""
    cm_arr = np.asarray(subadjacency(cm, nodes) if nodes is not None else cm)
    n = cm_arr.shape[0]
    if n <= 1:
        return True
    nonzero = np.ascontiguousarray(cm_arr != 0)
    fwd = [
        int.from_bytes(row, "little")
        for row in np.packbits(nonzero, axis=1, bitorder="little")
    ]
    rev = [
        int.from_bytes(row, "little")
        for row in np.packbits(
            np.ascontiguousarray(nonzero.T), axis=1, bitorder="little"
        )
    ]
    if connection == "weak":
        undir = [fwd[i] | rev[i] for i in range(n)]
        return _reaches_all(undir, n)
    if connection == "strong":
        return _reaches_all(fwd, n) and _reaches_all(rev, n)
    raise ValueError(
        f"Unknown connection type {connection!r}; expected 'weak' or 'strong'"
    )


def is_strong(cm: ArrayLike, nodes: tuple[int, ...] | None = None) -> bool:
    """Return whether a set of units is strongly connected.

    It is if every unit can be reached from every other unit along the direction of
    the connections. A single unit is strongly connected, with or without a
    connection to itself. A system that is not strongly connected has φₛ = 0
    (Albantakis et al. 2023).

    Parameters
    ----------
    cm : array_like
        A square connectivity matrix.
    nodes : tuple of int, optional
        The units to consider, using only the connections among them. ``None``
        considers every unit.

    Returns
    -------
    bool
    """
    return _connected(cm, nodes, "strong")


def is_weak(cm: ArrayLike, nodes: tuple[int, ...] | None = None) -> bool:
    """Return whether a set of units is weakly connected.

    It is if every unit can be reached from every other unit when the direction of
    the connections is ignored. A single unit is weakly connected.

    Parameters
    ----------
    cm : array_like
        A square connectivity matrix.
    nodes : tuple of int, optional
        The units to consider, using only the connections among them. ``None``
        considers every unit.

    Returns
    -------
    bool
    """
    return _connected(cm, nodes, "weak")


def is_full(cm: ArrayLike, nodes1: tuple[int, ...], nodes2: tuple[int, ...]) -> bool:
    """Return whether every unit in two groups takes part in a connection between them.

    Parameters
    ----------
    cm : array_like
        A connectivity matrix.
    nodes1 : tuple of int
        The units that the connections come from.
    nodes2 : tuple of int
        The units that the connections go to.

    Returns
    -------
    bool
        True if each unit in ``nodes1`` has a connection to at least one unit in
        ``nodes2``, and each unit in ``nodes2`` has a connection from at least one
        unit in ``nodes1``. Not every pair need be connected. Also true if either
        group is empty.
    """
    if not nodes1 or not nodes2:
        return True

    cm_sub = subadjacency(cm, nodes1, nodes2)

    # Do all nodes have at least one connection?
    return bool(cm_sub.sum(0).all() and cm_sub.sum(1).all())
