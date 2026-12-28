# pyright: strict
# distribution.py
"""Basic operations on probability distributions over the states of units.

A *repertoire* is an array with one axis for each unit of a substrate. The axis of a
unit that the distribution is over (a unit of the *purview*) has one entry for each of
the unit's states. The axis of any other unit has size 1.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .cache import cache
from .types import Purview
from .types import Repertoire
from .types import UnitIndices
from .utils import np_immutable


def normalize(a: Repertoire) -> Repertoire:
    """Return a distribution divided by its sum, so that it sums to 1.

    Parameters
    ----------
    a : numpy.ndarray
        The distribution.

    Returns
    -------
    numpy.ndarray
        The normalized distribution, or ``a`` itself if its sum is 0.
    """
    sum_a = a.sum()
    if sum_a == 0:
        return a
    return a / sum_a


def uniform_distribution(number_of_nodes: int) -> Repertoire:
    """Return the uniform distribution over the states of some binary units.

    Parameters
    ----------
    number_of_nodes : int
        The number of units.

    Returns
    -------
    numpy.ndarray
        An array with one axis of size 2 for each unit. Every entry is
        ``1 / 2**number_of_nodes``.

    Raises
    ------
    ValueError
        If ``number_of_nodes`` is negative.
    """
    if number_of_nodes < 0:
        raise ValueError(f"number_of_nodes must be non-negative; got {number_of_nodes}")
    # The size of the state space for binary nodes is 2^(number of nodes).
    number_of_states = 1 << number_of_nodes
    return np.full((2,) * number_of_nodes, 1.0 / number_of_states)


def marginal_zero(repertoire: Repertoire, node_index: int) -> np.floating:
    """Return the probability that a unit is in state 0.

    Parameters
    ----------
    repertoire : numpy.ndarray
        The distribution.
    node_index : int
        The index of the unit.

    Returns
    -------
    float
        The sum of the probabilities of all states in which the unit is in state 0.
    """
    index: list[slice | int] = [slice(None)] * repertoire.ndim
    index[node_index] = 0

    return repertoire[tuple(index)].sum()


def marginal(repertoire: Repertoire, node_index: int) -> Repertoire:
    """Return the distribution over the states of a single unit.

    Parameters
    ----------
    repertoire : numpy.ndarray
        The distribution over the states of several units.
    node_index : int
        The index of the unit.

    Returns
    -------
    numpy.ndarray
        The distribution summed over the states of all other units. It has the same
        number of axes, of which only the unit's own is larger than 1.
    """
    index = tuple(i for i in range(repertoire.ndim) if i != node_index)

    return repertoire.sum(index, keepdims=True)


def purview(repertoire: Repertoire | None) -> Purview | None:
    """Return the units that a repertoire is a distribution over.

    Parameters
    ----------
    repertoire : numpy.ndarray or None
        The repertoire. ``None`` gives ``None``.

    Returns
    -------
    tuple of int or None
        The indices of the units whose axes are larger than 1.
    """
    if repertoire is None:
        return None

    return tuple(i for i, dim in enumerate(repertoire.shape) if dim > 1)


def purview_size(repertoire: Repertoire | None) -> int:
    """Return the number of units that a repertoire is a distribution over.

    Parameters
    ----------
    repertoire : numpy.ndarray or None
        The repertoire. ``None`` gives 0.

    Returns
    -------
    int
        The number of units.
    """
    p = purview(repertoire)
    if p is None:
        return 0
    return len(p)


def repertoire_shape(
    all_node_indices: UnitIndices | Iterable[int],
    purview: Purview | Iterable[int],
    alphabet_sizes: tuple[int, ...] | None = None,
) -> list[int]:
    """Return the shape of a repertoire over a given purview.

    Parameters
    ----------
    all_node_indices : iterable of int
        The indices of all units of the substrate.
    purview : iterable of int
        The indices of the purview's units.
    alphabet_sizes : tuple of int, optional
        The number of states of each unit, in unit order. By default every unit is
        binary.

    Returns
    -------
    list of int
        The size of each unit's axis: its number of states if it is in the purview,
        and 1 if not.

    Examples
    --------
    >>> repertoire_shape(range(3), purview=(0, 2))
    [2, 1, 2]
    """
    purview_set = set(purview)
    if alphabet_sizes is None:
        return [2 if i in purview_set else 1 for i in all_node_indices]
    return [alphabet_sizes[i] if i in purview_set else 1 for i in all_node_indices]


def flatten(
    repertoire: Repertoire | None, big_endian: bool = False
) -> Repertoire | None:
    """Return a repertoire as a one-dimensional array.

    Parameters
    ----------
    repertoire : numpy.ndarray or None
        The repertoire. ``None`` gives ``None``.
    big_endian : bool, optional
        The order of the states. By default it is little-endian: from one entry to the
        next, the state of the first purview unit changes fastest. If ``True``, the
        state of the last unit does.

    Returns
    -------
    numpy.ndarray or None
        The probability of each state of the purview. It can share memory with
        ``repertoire``.

    Examples
    --------
    The states of two units come in the order (0, 0), (1, 0), (0, 1), (1, 1):

    >>> repertoire = np.array([[0.1, 0.3], [0.2, 0.4]])
    >>> repertoire[1, 0]
    np.float64(0.2)
    >>> flatten(repertoire)
    array([0.1, 0.2, 0.3, 0.4])
    """
    if repertoire is None:
        return None

    order = "C" if big_endian else "F"
    # For efficiency, use `ravel` (which returns a view of the array) instead
    # of `np.flatten` (which copies the whole array).
    return repertoire.squeeze().ravel(order=order)


def unflatten(
    repertoire: Repertoire,
    purview: Purview,
    N: int,
    big_endian: bool = False,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> Repertoire:
    """Return a one-dimensional array of probabilities as a repertoire.

    This is the inverse of :func:`flatten`.

    Parameters
    ----------
    repertoire : numpy.ndarray
        The probability of each state of the purview.
    purview : iterable of int
        The indices of the purview's units.
    N : int
        The number of units in the substrate.
    big_endian : bool, optional
        The order of the states in ``repertoire``, as for :func:`flatten`.
    alphabet_sizes : tuple of int, optional
        The number of states of each unit, in unit order. By default every unit is
        binary.

    Returns
    -------
    numpy.ndarray
        The repertoire, with one axis for each unit of the substrate.
    """
    order = "C" if big_endian else "F"
    return repertoire.reshape(
        repertoire_shape(range(N), purview, alphabet_sizes=alphabet_sizes),
        order=order,
    )


@cache()
def max_entropy_distribution(
    all_node_indices: UnitIndices,
    purview: Purview,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> Repertoire:
    """Return the uniform distribution over the states of a purview.

    It is the distribution with the largest entropy.

    Parameters
    ----------
    all_node_indices : tuple of int
        The indices of all units of the substrate.
    purview : tuple of int
        The indices of the purview's units.
    alphabet_sizes : tuple of int, optional
        The number of states of each unit, in unit order. By default every unit is
        binary.

    Returns
    -------
    numpy.ndarray
        The repertoire. The array is cached and read-only.
    """
    distribution = np.ones(
        repertoire_shape(all_node_indices, purview, alphabet_sizes=alphabet_sizes)
    )
    return np_immutable(distribution / distribution.size)
