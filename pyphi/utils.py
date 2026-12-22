# pyright: strict
# utils.py
"""Package-wide utilities."""

import hashlib
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Sequence
from itertools import chain
from itertools import combinations
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np


def substate(
    nodes: tuple[int, ...], state: tuple[int, ...], node_subset: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the state restricted to ``node_subset`` using ``nodes`` indexing."""
    if len(node_subset) > 4:
        index_of = {node: i for i, node in enumerate(nodes)}
        return tuple(state[index_of[n]] for n in node_subset)
    return tuple(state[nodes.index(n)] for n in node_subset)


def state_of(
    nodes: tuple[int, ...], substrate_state: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the state-tuple of the given nodes."""
    return tuple(substrate_state[n] for n in nodes) if nodes else ()


def state_of_system_units(
    unit_indices: tuple[int, ...],
    nodes: tuple[int, ...],
    system_state: tuple[int, ...],
) -> tuple[int, ...]:
    """Return the state of the nodes, given a system state-tuple.

    Deals with using the substrate-relative node indices nodes with a state-tuple
    for only the system nodes.
    """
    # Get indices relative to system indices
    return state_of(tuple(unit_indices.index(n) for n in nodes), system_state)


def all_states(
    spec: int | Sequence[int],
    big_endian: bool = False,
) -> Generator[tuple[int, ...]]:
    """Return all states for a system.

    Parameters
    ----------
    spec : int or Sequence[int]
        Either an integer ``n`` (binary system, ``n`` nodes) or a sequence of
        per-node alphabet sizes.
    big_endian : bool
        Return states in big-endian order if ``True``, otherwise little-endian
        (index 0 varies fastest).

    Yields
    ------
    tuple[int, ...]
        Each possible state.

    Examples
    --------
    Binary, 2 nodes (little-endian):

    >>> from pyphi.utils import all_states
    >>> list(all_states(2))
    [(0, 0), (1, 0), (0, 1), (1, 1)]

    Ternary first node, binary second (little-endian):

    >>> list(all_states((3, 2)))
    [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]

    An empty node set has exactly one state, the empty tuple:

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
    """Make a NumPy array immutable."""
    a.flags.writeable = False
    return a


def np_hash(a: np.ndarray | None) -> int:
    """Return a hash of a NumPy array."""
    if a is None:
        return hash(None)
    # Ensure that hashes are equal whatever the ordering in memory (C or
    # Fortran)
    a = np.ascontiguousarray(a)
    # Include the shape and dtype so that arrays with identical raw bytes
    # but different shapes or dtypes (e.g. (2, 2) vs (4,), or int32 vs
    # float64) do not collide.
    digest = hashlib.sha1()
    digest.update(repr(tuple(a.shape)).encode())
    digest.update(a.dtype.str.encode())
    digest.update(a.tobytes())
    # Compute the digest and return a decimal int
    return int(digest.hexdigest(), 16)


class np_hashable:
    """A hashable wrapper around a NumPy array.

    Two wrappers are equal when their arrays have the same shape and equal
    values (:func:`numpy.array_equal`), whatever the dtypes.

    Notes
    -----
    Equality is by value, so a boolean, an integer and a real floating-point
    array with the same values are equal, and so are two arrays that differ
    only in the sign of a zero. The hash of such an array is computed from
    its values as ``float64`` with ``-0.0`` replaced by ``0.0``, so that
    equal wrappers of these dtypes have equal hashes. An array of any other
    dtype is hashed from its bytes as stored.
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
    """Return True if x is a falsy value."""
    return not x


def positive_part(x: float) -> float:
    """Return ``max(0, x)``, the positive-part operator ``|·|⁺``.

    Rectifies a signed integration value by setting negative values to zero.
    This operator appears in the definitions of the integrated effect and
    cause information φ (Albantakis et al., 2023, Eqs. 19 and 20):
    a partition that lowers the probability of the effect or cause state
    yields a negative value, which is clamped to zero so that only genuine
    increases in probability contribute.
    """
    return max(0.0, float(x))


def explicit_subsets(
    indices: Iterable[int],
    requested: Iterable[tuple[int, ...]],
    *,
    max_size: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return the requested nonempty subsets in canonical order.

    Keep only subsets of ``indices`` no larger than ``max_size`` (unlimited
    by default). Each subset appears once, sorted by size and then by its
    unit indices, just as in a filtered powerset of the sorted units.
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
    """Generate the power set of an iterable.

    Parameters
    ----------
    iterable : Iterable
        The iterable of which to generate the power set.
    nonempty : bool
        If ``True``, do not include the empty set.
    reverse : bool
        If ``True``, reverse the order of the power set.
    min_size : int
        Only generate subsets of this size or larger (default 0). When greater
        than 0, this supersedes ``nonempty``.
    max_size : int or None
        Only generate subsets of this size or smaller. If ``None`` (the
        default), the maximum is the length of ``iterable``.

    Returns
    -------
    Iterable
        An iterator over the power set.

    Examples
    --------
    >>> ps = powerset(range(2))
    >>> list(ps)
    [(), (0,), (1,), (0, 1)]
    >>> ps = powerset(range(2), nonempty=True)
    >>> list(ps)
    [(0,), (1,), (0, 1)]
    >>> ps = powerset(range(2), nonempty=True, reverse=True)
    >>> list(ps)
    [(1, 0), (1,), (0,)]
    >>> ps = powerset(range(3), max_size=2)
    >>> list(ps)
    [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    >>> ps = powerset(range(3), min_size=2)
    >>> list(ps)
    [(0, 1), (0, 2), (1, 2), (0, 1, 2)]
    >>> ps = powerset(range(3), min_size=2, max_size=2)
    >>> list(ps)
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


def load_data(
    directory: str, num: int, *, allow_pickle: bool = False
) -> list[np.ndarray]:
    """Load numpy data from the data directory.

    The files should be stored in ``../data/<directory>`` and named
    ``0.npy, 1.npy, ... <num - 1>.npy``.

    Parameters
    ----------
    directory : str
        Subdirectory under ``pyphi/data/``.
    num : int
        Number of files to load (``0.npy`` through ``<num - 1>.npy``).
    allow_pickle : bool, optional
        Whether to allow loading pickled object arrays (default ``False``).

    Returns
    -------
    list
        A list of loaded data, such that ``list[i]`` contains the contents of
        ``i.npy``.
    """
    root = Path(__file__).parent.resolve()

    def get_path(i: int) -> Path:  # pylint: disable=missing-docstring
        return root / "data" / directory / f"{i}.npy"

    return [np.load(get_path(i), allow_pickle=allow_pickle) for i in range(num)]


def _try_len(iterable: object) -> int | None:
    """Return ``len(iterable)`` if available, otherwise ``None``."""
    try:
        # Any object is accepted; the TypeError is caught.
        return len(iterable)  # pyright: ignore[reportArgumentType]
    except TypeError:
        return None


def try_len(*iterables: object) -> int | None:
    """Return the minimum length of iterables, or ``None`` if none have a length."""
    lengths = (_try_len(it) for it in iterables)
    return min((length for length in lengths if length is not None), default=None)


def assume_integer(x: float) -> int:
    """Attempt cast to integer, raising an error if it is not an integer."""
    if isinstance(x, float) and not x.is_integer():
        raise ValueError(f"expected integer, got {type(x)} {x}")
    return int(x)


NO_DEFAULT = object()
"""Sentinel distinguishing "no default given" from an explicit ``None``."""


def iter_with_default(seq: Iterable[Any], default: object) -> Generator[Any]:
    """Iterate over ``seq``, yielding ``default`` if ``seq`` is empty."""
    yielded = False
    for item in seq:
        yield item
        yielded = True
    if not yielded:
        if default is NO_DEFAULT:
            raise ValueError("Cannot iterate over empty sequence without default")
        yield default


# PyPhi 1.x comparison helpers that 2.0 moved to ``pyphi.numerics``.
_MOVED_TO_NUMERICS = frozenset({"eq", "is_positive", "is_nonpositive"})


def __getattr__(name: str) -> Any:
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _MOVED_TO_NUMERICS:
        message += f". PyPhi 2.0 moved it to `pyphi.numerics.{name}`"
    raise AttributeError(message)
