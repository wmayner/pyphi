# pyright: strict
# utils.py
"""General-purpose functions for states, subsets and arrays."""

import hashlib
import re
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from itertools import chain
from itertools import combinations
from itertools import product
from typing import Any

import numpy as np


def substate(
    nodes: tuple[int, ...], state: tuple[int, ...], node_subset: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the states of some units, from the states of a larger group of units.

    Parameters
    ----------
    nodes : tuple of int
        The units that ``state`` describes.
    state : tuple of int
        The state of each unit in ``nodes``, in the same order.
    node_subset : tuple of int
        The units to look up, which must all be in ``nodes``.

    Returns
    -------
    tuple of int
        The state of each unit in ``node_subset``, in the same order.
    """
    if len(node_subset) > 4:
        index_of = {node: i for i, node in enumerate(nodes)}
        return tuple(state[index_of[n]] for n in node_subset)
    return tuple(state[nodes.index(n)] for n in node_subset)


def state_of(
    nodes: tuple[int, ...], substrate_state: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the states of some units, from the state of the whole substrate.

    Parameters
    ----------
    nodes : tuple of int
        The indices of the units.
    substrate_state : tuple of int
        The state of every unit of the substrate.

    Returns
    -------
    tuple of int
        The state of each unit in ``nodes``, in the same order.
    """
    return tuple(substrate_state[n] for n in nodes) if nodes else ()


def state_of_system_units(
    unit_indices: tuple[int, ...],
    nodes: tuple[int, ...],
    system_state: tuple[int, ...],
) -> tuple[int, ...]:
    """Return the states of some units, from the state of the system that contains them.

    Parameters
    ----------
    unit_indices : tuple of int
        The units of the system.
    nodes : tuple of int
        The units to look up, by their indices in the substrate.
    system_state : tuple of int
        The state of each unit in ``unit_indices``, in the same order.

    Returns
    -------
    tuple of int
        The state of each unit in ``nodes``, in the same order.
    """
    # Get indices relative to system indices
    return state_of(tuple(unit_indices.index(n) for n in nodes), system_state)


def all_states(
    spec: int | Sequence[int],
    big_endian: bool = False,
) -> Generator[tuple[int, ...]]:
    """Yield every possible state of a set of units.

    By default the states come in little-endian order: the first unit's state changes
    fastest. This is the order of the rows of a state-by-unit or state-by-state TPM
    (see :ref:`little-endian-convention`).

    Parameters
    ----------
    spec : int or sequence of int
        The number of binary units, or the number of states of each unit.
    big_endian : bool, optional
        Whether the last unit's state changes fastest instead.

    Yields
    ------
    tuple of int
        A state, with one entry per unit.

    Raises
    ------
    ValueError
        If a number is negative.

    Examples
    --------
    Two binary units:

    >>> from pyphi.utils import all_states
    >>> list(all_states(2))
    [(0, 0), (1, 0), (0, 1), (1, 1)]

    A unit with three states and a binary one:

    >>> list(all_states((3, 2)))
    [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]

    No units have exactly one state, the empty one:

    >>> list(all_states(()))
    [()]
    """
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"number of nodes must be non-negative; got {spec}")
        alphabet_sizes: tuple[int, ...] = (2,) * spec
    else:
        alphabet_sizes = tuple(spec)
        if any(k < 0 for k in alphabet_sizes):
            raise ValueError(
                f"alphabet sizes must be non-negative; got {alphabet_sizes}"
            )

    ranges = [range(k) for k in alphabet_sizes]
    if big_endian:
        for state in product(*ranges):
            yield state
    else:
        for state in product(*reversed(ranges)):
            yield state[::-1]


def np_immutable(a: np.ndarray) -> np.ndarray:
    """Make a NumPy array read-only and return it.

    The array itself is changed. No copy is made.
    """
    a.flags.writeable = False
    return a


def np_hash(a: np.ndarray | None) -> int:
    """Return a hash of a NumPy array's shape, data type and contents.

    It is the same in every Python process. ``None`` is also accepted.
    """
    if a is None:
        return hash(None)
    # ascontiguousarray turns a scalar into a one-element vector. Capture
    # the original shape first and keep structured field names in the dtype.
    a = np.asarray(a)
    digest = hashlib.sha1(repr((a.shape, a.dtype)).encode())
    digest.update(np.ascontiguousarray(a))
    return int.from_bytes(digest.digest(), "big")


class np_hashable:
    """A read-only copy of a NumPy array that can be a dictionary key or set member.

    Two of them are equal when their arrays have the same shape and equal values
    (:func:`numpy.array_equal`), whatever the data types.

    Parameters
    ----------
    array : numpy.ndarray
        The array to copy.

    Notes
    -----
    Boolean, integer and real floating-point arrays with the same values are equal,
    and so are arrays that differ only in the sign of a zero. Their hash is therefore
    computed from the values as ``float64``, with ``-0.0`` replaced by ``0.0``. Arrays
    of other data types are hashed as stored.
    """

    # pylint: disable=protected-access

    def __init__(self, array: np.ndarray) -> None:
        self._array = np_immutable(array.copy())
        self._hash: int | None = None

    def __hash__(self) -> int:
        if self._hash is None:
            array = self._array
            if array.dtype.kind in "biuf":
                # Adding 0.0 turns ``-0.0`` into ``0.0``.
                array = np.add(array, 0.0, dtype=np.float64)
            self._hash = np_hash(array)
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, np_hashable):
            return NotImplemented
        return np.array_equal(self._array, other._array)

    def __repr__(self) -> str:
        return repr(self._array)


def is_falsy(x: object) -> bool:
    """Return whether a value counts as false."""
    return not x


def positive_part(x: float) -> float:
    """Return the positive part of a number: the number itself, or 0 if it is negative.

    This is the operator ``|·|₊`` in the definitions of integrated cause and effect
    information (Albantakis et al. 2023, Eqs. 19 and 20). The value there is negative
    if a partition raises the probability instead of lowering it, and then counts as
    0. NaN, which stands for an unknown value, stays NaN.
    """
    x = float(x)
    return 0.0 if x <= 0 else x


def explicit_subsets(
    indices: Iterable[int],
    requested: Iterable[tuple[int, ...]],
    *,
    max_size: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return those of the requested sets of units that are valid, in a standard order.

    Parameters
    ----------
    indices : iterable of int
        The units that a set may contain.
    requested : iterable of tuple of int
        The sets of units. Empty sets, sets with repeated units and sets with
        other units are left out.
    max_size : int, optional
        The largest number of units in a set. Larger sets are left out. ``None``
        sets no limit.

    Returns
    -------
    tuple of tuple of int
        Each remaining set once, in ascending unit order. The sets are ordered by
        size and then by their units, as in :func:`powerset`.
    """
    pool = frozenset(indices)
    selected = {
        tuple(sorted(units))
        for units in requested
        if units
        and (max_size is None or len(units) <= max_size)
        and pool.issuperset(units)
        and len(set(units)) == len(units)
    }
    return tuple(sorted(selected, key=lambda units: (len(units), units)))


# see http://stackoverflow.com/questions/16003217


def powerset(
    iterable: Iterable[Any],
    nonempty: bool = False,
    reverse: bool = False,
    min_size: int = 0,
    max_size: int | None = None,
) -> chain[Any]:
    """Return every subset of a collection, as tuples.

    Parameters
    ----------
    iterable : iterable
        The collection.
    nonempty : bool, optional
        Whether to leave out the empty set.
    reverse : bool, optional
        Whether to give the subsets in the opposite order, largest first, with the
        elements of each also in the opposite order.
    min_size : int, optional
        The smallest size of a subset.
    max_size : int, optional
        The largest size of a subset. ``None`` sets no limit.

    Returns
    -------
    iterator of tuple
        The subsets, in order of size. Subsets of equal size follow the order of
        the collection.

    Examples
    --------
    >>> list(powerset(range(2)))
    [(), (0,), (1,), (0, 1)]
    >>> list(powerset(range(2), nonempty=True))
    [(0,), (1,), (0, 1)]
    >>> list(powerset(range(2), nonempty=True, reverse=True))
    [(1, 0), (1,), (0,)]
    >>> list(powerset(range(3), max_size=2))
    [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    >>> list(powerset(range(3), min_size=2, max_size=2))
    [(0, 1), (0, 2), (1, 2)]
    """
    iterable = list(iterable)

    if nonempty and min_size <= 0:  # Don't include 0-length subsets
        min_size = 1

    if max_size is None:
        max_size = len(iterable)

    _seq_sizes = range(min_size, max_size + 1)

    if reverse:
        seq_sizes: Iterable[int] = reversed(_seq_sizes)
        iterable.reverse()
    else:
        seq_sizes = _seq_sizes

    return chain.from_iterable(combinations(iterable, r) for r in seq_sizes)


def _try_len(iterable: object) -> int | None:
    """Return the length of an object, or ``None`` if it has none."""
    try:
        # Any object is accepted; the TypeError is caught.
        return len(iterable)  # pyright: ignore[reportArgumentType]
    except TypeError:
        return None


def try_len(*iterables: object) -> int | None:
    """Return the smallest length among some iterables, or ``None`` if none has one."""
    lengths = (_try_len(it) for it in iterables)
    return min((length for length in lengths if length is not None), default=None)


def assume_integer(x: float) -> int:
    """Return a number as an ``int``.

    Raises
    ------
    ValueError
        If it is a ``float`` with a fractional part.
    """
    if isinstance(x, float) and not x.is_integer():
        raise ValueError(f"expected integer, got {type(x)} {x}")
    return int(x)


NO_DEFAULT = object()
"""The absence of a default in :func:`iter_with_default`. ``None`` is a valid default."""


def iter_with_default(seq: Iterable[Any], default: object) -> Generator[Any]:
    """Iterate over a sequence, or over a single default value if it is empty.

    Parameters
    ----------
    seq : iterable
        The sequence.
    default : object
        The value for an empty sequence. :data:`NO_DEFAULT` raises an error instead.

    Yields
    ------
    object
        Each element, or ``default``.

    Raises
    ------
    ValueError
        If the sequence is empty and ``default`` is :data:`NO_DEFAULT`.
    """
    yielded = False
    for item in seq:
        yield item
        yielded = True
    if not yielded:
        if default is NO_DEFAULT:
            raise ValueError("Cannot iterate over empty sequence without default")
        yield default


def missing_attribute(
    obj: object, name: str, replacements: Mapping[str, str] | None = None
) -> Any:
    """Raise the error of an attribute that an object does not have.

    This is for the ``__getattr__`` method of a class with attributes that PyPhi 2.0
    renamed or removed. Python calls that method also when a property raises
    :exc:`AttributeError`. The property is then read again, so that the error says
    what the property itself was missing.

    Parameters
    ----------
    obj : object
        The object.
    name : str
        The attribute.
    replacements : Mapping[str, str], optional
        What to use instead of an attribute: the name of another one, or an expression
        that starts with it, such as ``"sia().phi"``. The message gives it if ``obj``
        has that other attribute.

    Raises
    ------
    AttributeError
        If ``obj`` has no such attribute, or the property raises it.
    """
    if hasattr(type(obj), name):
        return object.__getattribute__(obj, name)
    message = f"{type(obj).__name__!r} object has no attribute {name!r}"
    new = (replacements or {}).get(name)
    if new is not None and hasattr(obj, re.split(r"\W", new)[0]):
        message += f". Use `{new}` instead"
    raise AttributeError(message)


# PyPhi 1.x comparison helpers that 2.0 moved to ``pyphi.numerics``.
_MOVED_TO_NUMERICS = frozenset({"eq", "is_positive", "is_nonpositive"})


def __getattr__(name: str) -> Any:
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _MOVED_TO_NUMERICS:
        message += f". PyPhi 2.0 moved it to `pyphi.numerics.{name}`"
    raise AttributeError(message)
