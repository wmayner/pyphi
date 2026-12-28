# connectivity.py
"""Functions on connectivity matrices.

Entry ``[i, j]`` of a connectivity matrix is 1 if there is a connection from
unit ``i`` to unit ``j``, and 0 if there is not. Rows are therefore sources and
columns are targets. See :ref:`cm-conventions`.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.direction import Direction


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


def _mechanism_links(
    cm: ArrayLike, direction: Direction, mechanism: tuple[int, ...]
) -> tuple[list[int], int]:
    """Return which mechanism units each unit is connected with, as bits of an integer.

    For ``CAUSE`` these are the mechanism units that the unit has a connection to, and
    for ``EFFECT`` those that have a connection to the unit. The second value has the
    bits of all the mechanism's units.
    """
    matrix = np.asarray(cm)
    rows, bits = _cm_masks(matrix if direction == Direction.CAUSE else matrix.T)
    whole = 0
    for i in mechanism:
        whole |= bits[i]
    return [row & whole for row in rows], whole


def reachable_units(
    cm: ArrayLike,
    direction: Direction,
    mechanism: tuple[int, ...],
    units: Iterable[int],
) -> tuple[int, ...]:
    """Return the units that a mechanism is directly connected with.

    Parameters
    ----------
    cm : array_like
        A connectivity matrix.
    direction : Direction
        ``CAUSE`` for units with a connection to the mechanism, or ``EFFECT`` for units
        with a connection from it.
    mechanism : tuple of int
        The indices of the mechanism's units.
    units : iterable of int
        The units to consider.

    Returns
    -------
    tuple of int
        Those of ``units`` that are connected with at least one mechanism unit.
    """
    links, _ = _mechanism_links(cm, direction, mechanism)
    return tuple(u for u in units if links[u])


def irreducibility_test(
    cm: ArrayLike, direction: Direction, mechanism: tuple[int, ...]
) -> Callable[[tuple[int, ...]], bool]:
    """Return a function that tells whether φ over a purview can be positive.

    φ is zero if some mechanism unit has no connection with the purview, or if the
    connections between them fall into separate groups. Some partition of the mechanism
    and the purview then cuts no connection.

    A purview unit that has no connection with the mechanism is not enough to make φ
    zero. IIT 4.0 has no partition that separates only this unit, because the whole
    mechanism would then stay together with the rest of the purview (Albantakis et al.
    2023, Eq. 38).

    Parameters
    ----------
    cm : array_like
        A connectivity matrix.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple of int
        The indices of the mechanism's units.

    Returns
    -------
    callable
        A function of the purview, given as unit indices. If it returns True, φ can
        still be zero because of the transition probabilities.

    Examples
    --------
    A and B are inputs to D, and C is an input to E.

    >>> cm = np.zeros((5, 5), dtype=int)
    >>> cm[[0, 1, 2], [3, 3, 4]] = 1
    >>> allows_phi = irreducibility_test(cm, Direction.EFFECT, (0, 1))
    >>> allows_phi((3,)), allows_phi((3, 4)), allows_phi((4,))
    (True, True, False)
    >>> irreducibility_test(cm, Direction.EFFECT, (0, 1, 2))((3, 4))
    False
    """
    links, whole = _mechanism_links(cm, direction, mechanism)

    def irreducible(purview: tuple[int, ...]) -> bool:
        apart = [links[u] for u in purview if links[u]]
        # Grow one group of mechanism units from the first link.
        group = apart[0] if apart else 0
        while apart:
            before = group
            rest = []
            for link in apart:
                if link & group:
                    group |= link
                else:
                    rest.append(link)
            if rest and group == before:
                return False
            apart = rest
        return 0 < group == whole

    return irreducible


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
