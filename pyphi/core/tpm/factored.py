"""The transition probability matrix (TPM) of a substrate, stored unit by unit.

The probability that a substrate in state ``s`` is in state ``s'`` next is the
product over its units of ``P(s'_i | s)``, the probability that unit ``i`` is in
state ``s'_i`` next: given the current state, the units update independently of
each other (Albantakis et al. 2023, Eq. 2). :class:`FactoredTPM` stores one
table of these conditional probabilities per unit, called the unit's *factor*.

A factor is stored over the unit's *parents* only, the units it is declared to
depend on. The table of unit ``i`` has one axis per parent, in ascending unit
order, followed by an axis for the unit's own next state. Its shape is
``(*(a_p for p in parents(i)), a_i)``, where ``a_j`` is the number of states of
unit ``j``. Storage therefore grows with the number of parents of each unit and
not with the number of units.

The same factor is also available with one input axis per unit, in the shape
``(a_1 or 1, ..., a_N or 1, a_i)``, where the axis of a unit that is not a
parent has size 1. This *full-rank layout* is a view of the stored table. It
exists while ``N + 1`` is within NumPy's limit on the number of array
dimensions.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from pyphi import exceptions
from pyphi._units import as_integer
from pyphi.conf import config
from pyphi.display import LOW
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.numerics import relatively_close

from . import _display

# The name a ``FactoredTPM`` records when no ``backend`` is requested.
_FACTORED_TPM_DEFAULT_BACKEND: Literal["ndarray", "xarray"] = "ndarray"

# Type alias for the state_space argument.
StateSpace = Sequence[Any] | Sequence[Sequence[Any]] | None

# Ends the errors about a table whose shape only suits binary units.
MULTIVALUED_FORMS = (
    "For units with more than two states, pass marginals=[...] with one array per "
    "unit of shape (*alphabet_sizes, k_i), or one array of shape (*alphabet_sizes, "
    "n_units, max(alphabet_sizes)), together with state_space= or alphabet=."
)


def _numpy_max_ndim() -> int:
    """Return the largest number of axes that a NumPy array can have."""
    try:
        np.empty((1,) * 64)
    except ValueError:
        return 32
    return 64


_MAX_NDIM = _numpy_max_ndim()

# A dense array smaller than this many bytes is materialized without asking
# the operating system how much memory is available.
_UNCHECKED_DENSE_BYTES = 2**26


def probability_tolerance() -> float:
    """Return how far a TPM entry or row sum may be from a valid value.

    Returns
    -------
    float
        ``10 ** -config.numerics.precision``, but at least 1e-15.
    """
    return max(10 ** (-config.numerics.precision), 1e-15)


def checked_on_probabilities(factors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return state 1's probabilities in binary factors, if they determine state 0's.

    A state-by-unit TPM stores only the probability that a unit is in state 1. The
    probability of state 0 is then its complement, which floating-point rounding
    can lose when it is very small.

    Parameters
    ----------
    factors : numpy.ndarray
        Probabilities whose last axis has size 2, for states 0 and 1.

    Returns
    -------
    numpy.ndarray
        ``factors[..., 1]``.

    Raises
    ------
    ValueError
        If ``1 - factors[..., 1]`` differs from ``factors[..., 0]`` by more than
        :func:`probability_tolerance` times the latter.
    """
    off, on = factors[..., 0], factors[..., 1]
    if not relatively_close(1.0 - on, off, probability_tolerance()).all():
        raise ValueError(
            "The ON-only TPM would lose OFF probabilities. Keep both letters "
            "in the explicit factors or use the state-by-state TPM."
        )
    return on


def format_nonunit_sum(total: float, tol: float) -> str:
    """Format a row sum that is not 1 so that it does not read as 1.

    Parameters
    ----------
    total : float
        The row sum.
    tol : float
        The tolerance that the sum exceeded.

    Returns
    -------
    str
        The sum to six significant digits, or to 17 digits with its difference
        from 1 and the tolerance when six digits would print ``1``.
    """
    shown = f"{total:.6g}"
    if shown == "1":
        return f"{total:.17g} (off by {total - 1.0:+.3e}, tolerance {tol:.3g})"
    return shown


def sum_axes_pairwise(
    array: NDArray[np.float64],
    axes: tuple[int, ...],
    *,
    keepdims: bool = False,
) -> NDArray[np.float64]:
    """Sum an array over several axes with pairwise summation.

    Parameters
    ----------
    array : numpy.ndarray
        The array to sum.
    axes : tuple of int
        The axes to sum over. An empty tuple returns ``array`` unchanged.
    keepdims : bool, optional
        Keep the summed axes with size 1. They are dropped by default.

    Returns
    -------
    numpy.ndarray
        The sums.

    Notes
    -----
    NumPy uses pairwise summation, whose rounding error grows as O(log N), only
    along a contiguous axis. Along other axes the error grows as O(N), and can
    exceed :func:`probability_tolerance` for sums over about 2^14 states or more.
    The summed axes are therefore first copied into one contiguous axis.
    """
    if not axes:
        return array
    ndim = array.ndim
    norm = tuple(a % ndim for a in axes)
    sum_set = set(norm)
    reduce_size = math.prod(int(array.shape[a]) for a in norm)
    if reduce_size == 1:
        return np.asarray(array.sum(axis=norm, keepdims=keepdims), dtype=np.float64)
    kept = tuple(a for a in range(ndim) if a not in sum_set)
    perm = (*kept, *norm)
    moved = np.transpose(array, perm) if perm != tuple(range(ndim)) else array
    contiguous = np.ascontiguousarray(moved, dtype=np.float64)
    kept_shape = tuple(int(array.shape[a]) for a in kept)
    summed = contiguous.reshape(*kept_shape, reduce_size).sum(axis=-1)
    if keepdims:
        out_shape = tuple(
            1 if a in sum_set else int(array.shape[a]) for a in range(ndim)
        )
        return np.asarray(summed.reshape(out_shape), dtype=np.float64)
    return np.asarray(summed, dtype=np.float64)


def mean_axes_pairwise(
    array: NDArray[np.float64],
    axes: tuple[int, ...],
    *,
    keepdims: bool = False,
) -> NDArray[np.float64]:
    """Average an array over several axes with pairwise summation.

    Parameters
    ----------
    array : numpy.ndarray
        The array to average.
    axes : tuple of int
        The axes to average over. An empty tuple returns ``array`` unchanged.
    keepdims : bool, optional
        Keep the averaged axes with size 1. They are dropped by default.

    Returns
    -------
    numpy.ndarray
        The means. See :func:`sum_axes_pairwise` for the rounding error.
    """
    if not axes:
        return array
    ndim = array.ndim
    reduce_size = math.prod(int(array.shape[a % ndim]) for a in axes)
    return sum_axes_pairwise(array, axes, keepdims=keepdims) / reduce_size


def first_improbable_entry(array: NDArray[Any], tol: float) -> tuple[int, ...] | None:
    """Return the index of the first entry of an array that is not a probability.

    Parameters
    ----------
    array : numpy.ndarray
        The array to check.
    tol : float
        How far outside ``[0, 1]`` an entry may be.

    Returns
    -------
    tuple of int or None
        The index of the first entry, in C order, that is not finite or lies
        outside ``[0, 1]`` by more than ``tol``, or ``None`` if there is none.
    """
    # NaN propagates through min and max, so this test also rejects NaN.
    if array.size == 0 or (array.min() >= -tol and array.max() <= 1 + tol):
        return None
    valid = (array >= -tol) & (array <= 1 + tol)
    return tuple(int(k) for k in np.argwhere(~valid)[0])


def _repair_roundoff(factor: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a unit's table with values slightly below 0 or above 1 moved to 0 or 1.

    Rounding in a caller's arithmetic produces such values: ``1 - p`` is negative if
    ``p`` is slightly above 1. A row that has one is rescaled to sum to 1 again.

    Parameters
    ----------
    factor : numpy.ndarray
        The table. Its last axis is the unit's next state. No entry is below 0 or above 1
        by more than :func:`probability_tolerance`.

    Returns
    -------
    numpy.ndarray
        ``factor`` itself if no entry is below 0 or above 1, or else a read-only
        corrected copy.

    Notes
    -----
    Even a tiny negative probability would do harm, because its logarithm is ``nan``.
    """
    if factor.size == 0 or (factor.min() >= 0.0 and factor.max() <= 1.0):
        return factor
    repaired = np.clip(factor, 0.0, 1.0)
    rows = ((factor < 0.0) | (factor > 1.0)).any(axis=-1)
    repaired[rows] /= repaired[rows].sum(axis=-1, keepdims=True)
    repaired.flags.writeable = False
    return repaired


def _freeze(
    tables: Sequence[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]]:
    """Copy tables into one block of memory that can never be made writable.

    Parameters
    ----------
    tables : sequence of numpy.ndarray
        The tables of floats.

    Returns
    -------
    flat : numpy.ndarray
        The entries of all tables, one table after another, each in C order.
    views : tuple of numpy.ndarray
        The tables, as views of ``flat``.

    Notes
    -----
    The memory belongs to a ``bytes`` object, so NumPy refuses to make the array or a
    view of it writable. The flag of an ordinary read-only array can be set back.
    """
    flat = np.frombuffer(
        b"".join(np.ascontiguousarray(table) for table in tables), dtype=np.float64
    )
    views = []
    offset = 0
    for table in tables:
        views.append(flat[offset : offset + table.size].reshape(table.shape))
        offset += table.size
    return flat, tuple(views)


def _require_dense(shape: Sequence[int], what: str) -> None:
    """Raise an error if an array of floats would not fit in memory.

    Parameters
    ----------
    shape : sequence of int
        The shape of the array.
    what : str
        A description of the array, for the error message.

    Raises
    ------
    MemoryError
        If the array has more axes than NumPy allows or needs more memory than is
        available.

    Notes
    -----
    On some systems an array that is too large can be created, and the process is stopped
    later, while the array is being filled.
    """
    entries = math.prod(int(size) for size in shape)
    required = 8 * entries
    if len(shape) <= _MAX_NDIM and required <= _UNCHECKED_DENSE_BYTES:
        return
    import psutil

    available = int(psutil.virtual_memory().available)
    if len(shape) <= _MAX_NDIM and required <= available:
        return
    raise MemoryError(
        f"the {what} has about 2^{math.log2(max(entries, 1)):.1f} entries "
        f"(2^{math.log2(max(required, 1)):.1f} bytes as float64), more than "
        f"the {available / 2**30:.1f} GiB of memory available. "
        "FactoredTPM.row(state), transition_probability(...) and "
        "compact_factor(i) read the TPM without materializing it."
    )


def _is_sequence_not_string(x: Any) -> bool:
    return hasattr(x, "__iter__") and not isinstance(x, (str, bytes))


def _normalize_state_space(
    raw: StateSpace,
    factors: Sequence[NDArray[np.float64]],
) -> tuple[tuple[Any, ...], ...]:
    """Normalize the ``state_space`` argument to one tuple of labels per unit.

    ``raw`` may be:

    - ``None``: integer labels ``0..k-1``, inferred from the size of each
      factor's last axis.
    - A flat sequence: the same labels for every unit.
    - A sequence of sequences: one sequence of labels per unit.

    NumPy scalars become the corresponding Python values.
    """
    n_factors = len(factors)
    if raw is None:
        return tuple(tuple(range(int(f.shape[-1]))) for f in factors)

    def labels(sequence: Any) -> tuple[Any, ...]:
        return tuple(x.item() if isinstance(x, np.generic) else x for x in sequence)

    raw_tuple = tuple(raw)
    if len(raw_tuple) == 0:
        raise ValueError("state_space cannot be empty")

    if all(_is_sequence_not_string(elem) for elem in raw_tuple):
        # Per-node form: each element is a sub-sequence of labels.
        if len(raw_tuple) != n_factors:
            raise exceptions.InvalidTPM(
                f"state_space has {len(raw_tuple)} per-node entries; "
                f"factors imply {n_factors} nodes"
            )
        return tuple(labels(elem) for elem in raw_tuple)
    # Uniform form: same labels for all nodes.
    return (labels(raw_tuple),) * n_factors


def _resolve_backend(requested: str | None) -> Literal["ndarray", "xarray"]:
    """Return the name of the backend to use, or raise an error if it is missing."""
    name = requested or _FACTORED_TPM_DEFAULT_BACKEND
    if name == "ndarray":
        return "ndarray"
    if name == "xarray":
        if importlib.util.find_spec("xarray") is None:
            raise ModuleNotFoundError(
                "backend='xarray' requires the optional 'xarray' dependency; "
                "install with `pip install pyphi[xarray]`."
            )
        return "xarray"
    raise ValueError(f"Unknown backend {name!r}; expected 'ndarray' or 'xarray'.")


def _validate_structure(
    n: int,
    state_space: tuple[tuple[Any, ...], ...],
    unit_labels: tuple[str, ...] | None,
) -> None:
    """Validate the unit count, state labels and unit labels of a new TPM."""
    sizes = tuple(len(labels) for labels in state_space)
    if len(state_space) != n:
        raise exceptions.InvalidTPM(
            f"state_space has {len(state_space)} entries; n_units={n}"
        )
    for i, labels in enumerate(state_space):
        if len(set(labels)) != len(labels):
            raise exceptions.InvalidTPM(
                f"state_space[{i}] has duplicate labels: {labels}"
            )
    if any(size < 2 for size in sizes):
        raise exceptions.InvalidTPM(f"alphabet_sizes must all be >= 2; got {sizes}")
    if unit_labels is not None and len(unit_labels) != n:
        raise exceptions.InvalidTPM(
            f"unit_labels has {len(unit_labels)} entries; n_units={n}"
        )


def _input_state(
    parent_state: Sequence[int], parents: Sequence[int], n: int
) -> tuple[int, ...]:
    """Return an input state with ``parent_state`` at ``parents`` and 0 elsewhere."""
    state = [0] * n
    for parent, value in zip(parents, parent_state, strict=True):
        state[parent] = int(value)
    return tuple(state)


def _checked_table(
    i: int,
    table: NDArray[np.float64],
    parents: tuple[int, ...],
    n: int,
    tol: float,
) -> NDArray[np.float64]:
    """Return unit ``i``'s table after checking that it holds conditional probabilities.

    Values slightly below 0 or above 1 are corrected (:func:`_repair_roundoff`).

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If an entry is not a probability, or if the probabilities of the unit's next
        states do not sum to 1 for some input state. Differences up to ``tol`` are
        allowed.
    """
    bad = first_improbable_entry(table, tol)
    if bad is not None:
        *parent_state, value = bad
        raise exceptions.InvalidTPM(
            f"unit {i} at input state {_input_state(parent_state, parents, n)}: "
            f"P(unit {i} = {value}) = {float(table[bad])}, which is not a "
            "probability in [0, 1]"
        )
    sums = table.sum(axis=-1)
    if not np.allclose(sums, 1.0, rtol=0, atol=tol):
        worst = np.unravel_index(np.abs(sums - 1.0).argmax(), sums.shape)
        raise exceptions.InvalidTPM(
            f"unit {i} at input state {_input_state(worst, parents, n)}: the "
            f"probabilities of its next states sum to "
            f"{format_nonunit_sum(float(sums[worst]), tol)}, not 1"
        )
    return _repair_roundoff(table)


class FactoredTPM(Displayable, ToPandasMixin):
    """The transition probability matrix (TPM) of a substrate, one table per unit.

    Unit ``i``'s table, its *factor*, gives the distribution of the unit's next
    state for every current state of its *parents*, the units it is declared to
    depend on. This is the form in which PyPhi stores every TPM, including
    :attr:`Substrate.tpm <pyphi.substrate.Substrate.tpm>`.

    To build one from an array, use

    - :meth:`from_state_by_unit` for a binary state-by-unit TPM: one row per
      current state, one column per unit, each entry the probability that the
      unit is in state 1 next;
    - :meth:`from_factors` for one table per unit over its parents, which suits
      sparse and large substrates;
    - :meth:`from_joint` for an array with one axis per unit for the current
      state.

    To read one, use ``np.asarray(tpm)`` for the state-by-unit array of a binary
    TPM, :meth:`to_pandas` for a labeled table, :meth:`row` for every unit's
    next-state distribution given one current state, or :meth:`factor` and
    :meth:`compact_factor` for one unit's table.

    Parameters
    ----------
    factors : sequence of array_like
        One array per unit. Array ``i`` has one axis per unit for the current
        state, then an axis for unit ``i``'s own next state:
        ``(a_1 or 1, ..., a_N or 1, a_i)``, where ``a_j`` is the number of states
        of unit ``j``. An input axis of size 1 declares that unit ``i`` does not
        depend on that unit. An array cannot have this shape when ``N + 1``
        exceeds NumPy's limit on array dimensions; use :meth:`from_factors`
        instead.
    state_space : sequence, optional
        The labels of the units' states: a flat sequence to give every unit the
        same labels, or one sequence per unit. ``None`` labels each unit's states
        with the integers from 0.
    backend : {"ndarray", "xarray"}, optional
        A name recorded on the instance. It has no effect: factors are stored as
        NumPy arrays whichever name is given.
    unit_labels : sequence of str, optional
        One display label per unit.

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If the factors, state labels or unit labels are inconsistent, or a
        factor is not a table of conditional probabilities.

    Notes
    -----
    A TPM cannot change after it is built: the factors are copied into read-only
    memory.

    An entry outside ``[0, 1]`` by no more than :func:`probability_tolerance` is
    treated as floating-point roundoff. It is stored as 0 or 1 and its row is
    rescaled to sum to 1. An entry farther outside is an error.

    Two TPMs are equal when they have the same alphabet sizes, the same parents
    for every unit and equal tables, whatever their labels. A factor declared
    over a parent that it does not vary with is therefore a different TPM from
    one declared without that parent, although both describe the same
    transitions.
    """

    __slots__ = (
        "_alphabet_sizes",
        "_backend_name",
        "_canonical_hash",
        "_compact",
        "_flat",
        "_hash",
        "_inferred_cm",
        "_lookup",
        "_parents",
        "_state_space",
        "_unit_labels",
        "_views",
    )

    _alphabet_sizes: tuple[int, ...]
    _backend_name: Literal["ndarray", "xarray"]
    _canonical_hash: int | None
    _compact: tuple[NDArray[np.float64], ...]
    _flat: NDArray[np.float64]
    _hash: int | None
    _inferred_cm: NDArray[np.int_] | None
    _lookup: tuple[Any, ...] | None
    _unit_labels: tuple[str, ...] | None
    _parents: tuple[tuple[int, ...], ...]
    _state_space: tuple[tuple[Any, ...], ...]
    _views: list[NDArray[np.float64] | None]

    def __init__(
        self,
        factors: Sequence[ArrayLike],
        state_space: StateSpace = None,
        backend: Literal["ndarray", "xarray"] | None = None,
        unit_labels: Sequence[str] | None = None,
    ) -> None:
        arrays = tuple(np.asarray(f, dtype=np.float64) for f in factors)
        spaces = _normalize_state_space(state_space, arrays)
        labels = tuple(unit_labels) if unit_labels is not None else None
        backend_name = _resolve_backend(backend)
        n = len(arrays)
        _validate_structure(n, spaces, labels)
        sizes = tuple(len(space) for space in spaces)
        tol = probability_tolerance()
        tables: list[NDArray[np.float64]] = []
        parents: list[tuple[int, ...]] = []
        for i, f in enumerate(arrays):
            if f.ndim != n + 1:
                raise exceptions.InvalidTPM(
                    f"factor {i} has {f.ndim - 1} leading axes; expected {n} "
                    f"(one per substrate unit). Factors must be full-dimension "
                    f"(*alphabet_sizes, k_i)."
                )
            if f.shape[-1] != sizes[i]:
                raise exceptions.InvalidTPM(
                    f"state_space[{i}] has {sizes[i]} labels but "
                    f"factor[{i}] last-dim size is {f.shape[-1]}"
                )
            for j, dim_size in enumerate(f.shape[:-1]):
                if dim_size not in (1, sizes[j]):
                    raise exceptions.InvalidTPM(
                        f"factor {i} input dim {j} has size {dim_size}; "
                        f"expected 1 (non-input) or {sizes[j]} (input)"
                    )
            # Alphabet sizes are at least 2, so a size-1 axis is a non-input.
            unit_parents = tuple(j for j, dim in enumerate(f.shape[:-1]) if dim != 1)
            table = f.reshape((*(sizes[p] for p in unit_parents), sizes[i]))
            tables.append(_checked_table(i, table, unit_parents, n, tol))
            parents.append(unit_parents)
        self._assign(tables, tuple(parents), spaces, backend_name, labels)

    def _assign(
        self,
        tables: Sequence[NDArray[np.float64]],
        parents: tuple[tuple[int, ...], ...],
        state_space: tuple[tuple[Any, ...], ...],
        backend_name: Literal["ndarray", "xarray"],
        unit_labels: tuple[str, ...] | None,
    ) -> None:
        """Store tables that have been checked, with their parents in ascending order."""
        self._flat, self._compact = _freeze(tables)
        self._parents = parents
        self._state_space = state_space
        self._alphabet_sizes = tuple(len(space) for space in state_space)
        self._backend_name = backend_name
        # Optional per-unit display labels (node names); do not affect equality
        # or hashing — purely for rendering. None falls back to integer indices.
        self._unit_labels = unit_labels
        self._views = [None] * len(tables)
        self._lookup = None
        self._hash = None
        self._canonical_hash = None
        self._inferred_cm = None

    def _derive(
        self,
        tables: Sequence[NDArray[np.float64]],
        parents: Sequence[tuple[int, ...]],
        state_space: tuple[tuple[Any, ...], ...] | None = None,
        unit_labels: tuple[str, ...] | None = None,
        *,
        keep_labels: bool = True,
    ) -> FactoredTPM:
        """Return a TPM made of tables that are known to be valid.

        This is for tables whose entries are taken from this TPM or are averages of its
        entries.
        """
        out = object.__new__(type(self))
        out._assign(
            tables,
            tuple(parents),
            self._state_space if state_space is None else state_space,
            self._backend_name,
            self._unit_labels if keep_labels else unit_labels,
        )
        return out

    @classmethod
    def from_factors(
        cls,
        factors: Sequence[ArrayLike],
        parents: Sequence[Sequence[int]],
        state_space: StateSpace = None,
        unit_labels: Sequence[str] | None = None,
    ) -> FactoredTPM:
        """Build a TPM from each unit's table over its parents.

        This constructor suits sparse and large substrates. Its cost depends on how
        many parents each unit has, and the number of units is not limited.

        Parameters
        ----------
        factors : sequence of array_like
            One table per unit. Table ``i`` has shape
            ``(*(a_p for p in parents[i]), a_i)``: one axis per parent, in the
            order ``parents[i]`` lists them, then an axis for unit ``i``'s own next
            state. ``factors[i][s_p1, ..., s_pd]`` is the distribution of unit
            ``i``'s next state when its parents are in states ``s_p1, ..., s_pd``.
        parents : sequence of sequence of int
            For each unit, the distinct units that its table is indexed by. A
            parent may be listed although the table does not vary along it.
        state_space : sequence, optional
            State labels, as for the class constructor.
        unit_labels : sequence of str, optional
            One display label per unit.

        Returns
        -------
        FactoredTPM
            The TPM, with each unit's parents stored in ascending order.

        Raises
        ------
        pyphi.exceptions.InvalidTPM
            If ``parents`` and ``factors`` disagree in length or shape, a parent
            index is repeated or out of range, or a table is not a table of
            conditional probabilities.

        Examples
        --------
        A ring of 100 binary units, each copying its left neighbor with
        probability 0.9. The full-rank layout cannot represent it.

        >>> import numpy as np
        >>> copy = np.array([[0.9, 0.1], [0.1, 0.9]])
        >>> tpm = FactoredTPM.from_factors(
        ...     [copy] * 100, [((i - 1) % 100,) for i in range(100)]
        ... )
        >>> tpm.n_units, tpm.parents(0), tpm.compact_factor(0).shape
        (100, (99,), (2, 2))
        >>> state = (1,) + (0,) * 99
        >>> tpm.row(state)[:3, 1].tolist()
        [0.1, 0.9, 0.1]
        """
        arrays = [np.asarray(f, dtype=np.float64) for f in factors]
        parent_lists = [
            tuple(as_integer("parent index", p) for p in unit_parents)
            for unit_parents in parents
        ]
        n = len(arrays)
        if len(parent_lists) != n:
            raise exceptions.InvalidTPM(
                f"parents has {len(parent_lists)} entries; factors imply {n} units"
            )
        for i, table in enumerate(arrays):
            if table.ndim != len(parent_lists[i]) + 1:
                raise exceptions.InvalidTPM(
                    f"factor {i} has {table.ndim} axes; expected "
                    f"{len(parent_lists[i]) + 1}: one per parent "
                    f"{parent_lists[i]}, then the unit's own next state"
                )
        spaces = _normalize_state_space(state_space, arrays)
        labels = tuple(unit_labels) if unit_labels is not None else None
        _validate_structure(n, spaces, labels)
        sizes = tuple(len(space) for space in spaces)
        tol = probability_tolerance()
        tables: list[NDArray[np.float64]] = []
        ordered: list[tuple[int, ...]] = []
        for i, (given, unit_parents) in enumerate(
            zip(arrays, parent_lists, strict=True)
        ):
            if len(set(unit_parents)) != len(unit_parents) or any(
                not 0 <= p < n for p in unit_parents
            ):
                raise exceptions.InvalidTPM(
                    f"the parents of unit {i} must be distinct unit indices in "
                    f"range({n}); got {unit_parents}"
                )
            expected = (*(sizes[p] for p in unit_parents), sizes[i])
            if given.shape != expected:
                raise exceptions.InvalidTPM(
                    f"factor {i} has shape {given.shape}; expected {expected}: "
                    f"one axis per parent {unit_parents}, then the unit's "
                    f"{sizes[i]} next states"
                )
            order = sorted(range(len(unit_parents)), key=unit_parents.__getitem__)
            ascending = tuple(unit_parents[axis] for axis in order)
            table = given.transpose((*order, len(order)))
            tables.append(_checked_table(i, table, ascending, n, tol))
            ordered.append(ascending)
        out = object.__new__(cls)
        out._assign(tables, tuple(ordered), spaces, _resolve_backend(None), labels)
        return out

    @classmethod
    def from_state_by_unit(
        cls,
        tpm: ArrayLike,
        parents: Sequence[Sequence[int]] | None = None,
        unit_labels: Sequence[str] | None = None,
    ) -> FactoredTPM:
        """Build a binary TPM from a state-by-unit array.

        Parameters
        ----------
        tpm : array_like
            The probability that each unit is in state 1 next, for every current
            state. The array is either two-dimensional with shape ``(2**n, n)``,
            with one row per current state in little-endian order (the first unit
            varies fastest) and one column per unit, or multidimensional with
            shape ``(2,) * n + (n,)``, indexed by the current state and then the
            unit.
        parents : sequence of sequence of int, optional
            For each unit, the units it depends on. Each unit's table is then
            stored over those parents only. With ``None``, every unit is stored as
            depending on every unit.
        unit_labels : sequence of str, optional
            One display label per unit.

        Returns
        -------
        FactoredTPM
            The binary TPM.

        Raises
        ------
        ValueError
            If ``tpm`` has neither of the two shapes.
        pyphi.exceptions.InvalidTPM
            If an entry is not a probability, or a unit's column varies by more
            than :func:`probability_tolerance` with a unit that ``parents`` does
            not list for it.

        Examples
        --------
        Two units that copy each other. The rows are the current states (0, 0),
        (1, 0), (0, 1) and (1, 1).

        >>> import numpy as np
        >>> tpm = FactoredTPM.from_state_by_unit(
        ...     [[0, 0], [0, 1], [1, 0], [1, 1]], parents=[(1,), (0,)]
        ... )
        >>> tpm.parents(0), tpm.compact_factor(0).shape
        ((1,), (2, 2))
        >>> np.asarray(tpm).tolist()
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        """
        array = np.asarray(tpm, dtype=np.float64)
        if array.ndim == 2 and array.shape[0] == 2 ** array.shape[1]:
            n = array.shape[1]
            array = array.reshape((2,) * n + (n,), order="F")
        elif array.ndim >= 2 and array.shape == (2,) * (array.ndim - 1) + (
            array.ndim - 1,
        ):
            n = array.ndim - 1
        else:
            raise ValueError(
                f"a state-by-unit TPM has shape (2**n, n) or (2,)*n + (n,); "
                f"got shape {array.shape}"
            )
        if parents is None:
            out = cls.from_joint(array)
            if unit_labels is not None:
                _validate_structure(n, out._state_space, tuple(unit_labels))
                out._unit_labels = tuple(unit_labels)
            return out
        parent_lists = [
            tuple(as_integer("parent index", p) for p in unit_parents)
            for unit_parents in parents
        ]
        if len(parent_lists) != n:
            raise exceptions.InvalidTPM(
                f"parents has {len(parent_lists)} entries; the TPM has {n} units"
            )
        tol = probability_tolerance()
        tables = []
        ascending = []
        for i, unit_parents in enumerate(parent_lists):
            if len(set(unit_parents)) != len(unit_parents) or any(
                not 0 <= p < n for p in unit_parents
            ):
                raise exceptions.InvalidTPM(
                    f"the parents of unit {i} must be distinct unit indices in "
                    f"range({n}); got {unit_parents}"
                )
            column = array[..., i]
            # The column at state 0 of every unit that is not a parent; its
            # axes are the parents in ascending order.
            keep = set(unit_parents)
            p_on = column[tuple(slice(None) if j in keep else 0 for j in range(n))]
            if not np.allclose(
                column,
                p_on.reshape(tuple(2 if j in keep else 1 for j in range(n))),
                rtol=0,
                atol=tol,
            ):
                raise exceptions.InvalidTPM(
                    f"unit {i} varies with a unit outside its parents {unit_parents}"
                )
            tables.append(np.stack([1.0 - p_on, p_on], axis=-1))
            ascending.append(tuple(sorted(unit_parents)))
        return cls.from_factors(tables, ascending, unit_labels=unit_labels)

    @property
    def state_space(self) -> tuple[tuple[Any, ...], ...]:
        """Each unit's state labels, such as ``((0, 1), (0, 1))`` for two units."""
        return self._state_space

    @property
    def unit_labels(self) -> tuple[str, ...] | None:
        """The units' display labels, or ``None`` if they were not given."""
        return self._unit_labels

    @property
    def alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each unit, in unit order."""
        return self._alphabet_sizes

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of states of each unit, followed by the number of units.

        For binary units this is the shape of the multidimensional state-by-unit
        form, ``(2,) * n + (n,)``. It is not the shape of ``np.asarray(tpm)``, which
        is ``(2**n, n)``, or of :meth:`to_joint`, which has one more axis.
        """
        return (*self._alphabet_sizes, self.n_units)

    @property
    def n_units(self) -> int:
        """The number of units."""
        return len(self._compact)

    def __len__(self) -> int:
        return len(self._compact)

    def parents(self, i: int) -> tuple[int, ...]:
        """Return the units that unit ``i`` is declared to depend on, in index order.

        These are the input axes of :meth:`compact_factor`, and the axes of
        :meth:`factor` whose size is not 1. A unit's next state need not actually
        vary with a declared parent; :meth:`infer_edge` tests whether it does.

        Parameters
        ----------
        i : int
            The index of the unit.

        Returns
        -------
        tuple of int
            The indices of its parents.
        """
        return self._parents[i]

    def compact_factor(self, i: int) -> NDArray[np.float64]:
        """Return unit ``i``'s transition probabilities, as a table over its parents.

        Parameters
        ----------
        i : int
            The index of the unit.

        Returns
        -------
        numpy.ndarray
            A read-only array of shape ``(*(a_p for p in parents(i)), a_i)``.
            Indexing it with the states of the parents, in the order of
            :meth:`parents`, gives the distribution of unit ``i``'s next state. It
            has one more dimension than the unit has parents, whatever the number
            of units.
        """
        return self._compact[i]

    def _full_shape(self, i: int) -> tuple[int, ...]:
        """Return the shape of unit ``i``'s table with one input axis for every unit."""
        n = self.n_units
        if n + 1 > _MAX_NDIM:
            raise ValueError(
                f"factor({i}) has one axis per unit and one more, {n + 1} for "
                f"this TPM of {n} units, and a NumPy array has at most "
                f"{_MAX_NDIM}. Use compact_factor({i}), whose axes are "
                f"parents({i}) followed by the unit's own next state."
            )
        shape = [1] * n
        for parent in self._parents[i]:
            shape[parent] = self._alphabet_sizes[parent]
        return (*shape, self._alphabet_sizes[i])

    def factor(self, i: int) -> NDArray[np.float64]:
        """Return unit ``i``'s transition probabilities, with one input axis per unit.

        Parameters
        ----------
        i : int
            The index of the unit.

        Returns
        -------
        numpy.ndarray
            A read-only view of :meth:`compact_factor` with shape
            ``(a_1 or 1, ..., a_N or 1, a_i)``. The input axis of a parent has
            that parent's number of states, and the axis of any other unit has
            size 1. When every unit is a parent, indexing the array with the
            current state of the substrate gives the distribution of unit ``i``'s
            next state.

        Raises
        ------
        ValueError
            If the TPM has too many units for an array with one axis per unit
            (``N + 1`` exceeds NumPy's limit of 64 dimensions). Use
            :meth:`compact_factor` instead.
        """
        view = self._views[i]
        if view is None:
            view = self._views[i] = self._compact[i].reshape(self._full_shape(i))
        return view

    @property
    def factors(self) -> tuple[NDArray[np.float64], ...]:
        """Every unit's factor, in the layout of :meth:`factor`."""
        return tuple(self.factor(i) for i in range(self.n_units))

    def _factor_at(self, i: int, state: Sequence[int]) -> NDArray[np.float64]:
        """Return the distribution of unit ``i``'s next state for one state of all units.

        Only the states of the unit's parents matter.
        """
        return self._compact[i][tuple(int(state[p]) for p in self._parents[i])]

    def _row_lookup(self) -> tuple[Any, ...]:
        """Return the arrays that locate each unit's distribution in the stored block.

        They are ``(sizes, parent_index, strides, offsets, columns, padding)``. For the
        current state ``s``, unit ``i``'s distribution starts at ``offsets[i]`` plus the
        sum over ``d`` of ``s[parent_index[i, d]] * strides[i, d]``. A unit with fewer
        parents than others has strides of 0 for the missing ones. ``columns[i]`` gives
        the positions of the unit's states after this start, with the last one repeated
        if other units have more states. ``padding`` marks the repeated ones, and is
        ``None`` if there are none.
        """
        lookup = self._lookup
        if lookup is None:
            n = self.n_units
            sizes = np.array(self._alphabet_sizes, dtype=np.intp)
            degree = max((len(parents) for parents in self._parents), default=0)
            parent_index = np.zeros((n, degree), dtype=np.intp)
            strides = np.zeros((n, degree), dtype=np.intp)
            offsets = np.zeros(n, dtype=np.intp)
            offset = 0
            for i, (unit_parents, table) in enumerate(
                zip(self._parents, self._compact, strict=True)
            ):
                offsets[i] = offset
                offset += table.size
                stride = table.shape[-1]
                for axis in reversed(range(len(unit_parents))):
                    parent_index[i, axis] = unit_parents[axis]
                    strides[i, axis] = stride
                    stride *= table.shape[axis]
            width = np.arange(int(sizes.max()) if n else 0)
            columns = np.minimum(width, sizes[:, np.newaxis] - 1)
            padding = width >= sizes[:, np.newaxis]
            lookup = self._lookup = (
                sizes,
                parent_index,
                strides,
                offsets,
                columns,
                padding if padding.any() else None,
            )
        return lookup

    def _state_index(self, state: Sequence[int], sizes: NDArray[np.intp]) -> Any:
        """Return a state as an array of indices, or raise an error if it is invalid."""
        index = np.asarray(state)
        if index.shape != sizes.shape:
            raise ValueError(
                f"a state has one entry per unit ({sizes.size}); got {state!r}"
            )
        if index.dtype.kind not in "iub":
            raise TypeError(f"a state holds integer state indices; got {state!r}")
        index = index.astype(np.intp, copy=False)
        # Viewed as unsigned, a negative entry is larger than any alphabet.
        if (index.view(np.uintp) >= sizes).any():
            raise ValueError(
                f"state {tuple(int(s) for s in index)} has an entry outside its "
                f"unit's alphabet; the alphabet sizes are {self._alphabet_sizes}"
            )
        return index

    def row(self, state: Sequence[int]) -> NDArray[np.float64]:
        """Return every unit's next-state distribution, given one current state.

        Parameters
        ----------
        state : sequence of int
            The current state: one state index per unit.

        Returns
        -------
        numpy.ndarray
            A new array of shape ``(n_units, max(alphabet_sizes))``. Entry
            ``[i, v]`` is the probability that unit ``i`` is in state ``v`` next.
            Entries past a unit's own number of states are 0. For a binary TPM,
            column 1 is the corresponding row of the state-by-unit form.

        Raises
        ------
        ValueError
            If ``state`` has the wrong length or an entry that is not a state of
            its unit.
        TypeError
            If ``state`` does not hold integers.

        Notes
        -----
        The result equals ``to_joint()[tuple(state)]``, without building that array. Only
        the states of each unit's parents are read, so the cost grows with the number of
        units and of their parents, not with the number of states of the substrate.
        """
        sizes, parent_index, strides, offsets, columns, padding = self._row_lookup()
        index = self._state_index(state, sizes)
        start = offsets + (index[parent_index] * strides).sum(axis=1)
        out = self._flat[start[:, np.newaxis] + columns]
        if padding is not None:
            out[padding] = 0.0
        return out

    def __getitem__(self, state: Sequence[int]) -> NDArray[np.float64]:
        """Return the row of a state, as :meth:`row` does."""
        return self.row(state)

    def transition_probability(
        self, current_state: Sequence[int], next_state: Sequence[int]
    ) -> float:
        """Return the probability that one state of the substrate leads to another.

        This is the product over units of the probability that the unit enters its
        state in ``next_state`` given ``current_state``.

        Parameters
        ----------
        current_state : sequence of int
            The state at t: one state index per unit.
        next_state : sequence of int
            The state at t + 1, in the same form.

        Returns
        -------
        float
            ``P(next_state | current_state)``.

        Raises
        ------
        ValueError
            If either state has the wrong length or an entry that is not a state of
            its unit.
        """
        row = self.row(current_state)
        sizes = self._row_lookup()[0]
        following = self._state_index(next_state, sizes)
        return float(np.prod(row[np.arange(sizes.size), following]))

    @classmethod
    def from_joint(
        cls,
        joint: ArrayLike,
        /,
        state_space: StateSpace = None,
    ) -> FactoredTPM:
        """Build a TPM from an array with one axis per unit for the current state.

        Parameters
        ----------
        joint : array_like
            The transition probabilities, in one of two forms:

            - Multidimensional state-by-unit form, for binary units, with shape
              ``(2,) * n + (n,)``. Entry ``[*s, i]`` is the probability that unit
              ``i`` is in state 1 next when the current state is ``s``.
            - Explicit-alphabet form, for units with any number of states, with
              shape ``(a_1, ..., a_n, n, max(a_1, ..., a_n))``. Entry
              ``[*s, i, v]`` is the probability that unit ``i`` is in state ``v``
              next. Entries past a unit's own number of states are ignored.
              :meth:`to_joint` returns this form.
        state_space : sequence, optional
            State labels, as for the class constructor.

        Returns
        -------
        FactoredTPM
            The TPM, in which every unit has every unit as a parent.

        Raises
        ------
        ValueError
            If the array has neither shape. For a two-dimensional state-by-unit
            array, use :meth:`from_state_by_unit`.
        pyphi.exceptions.InvalidTPM
            If an entry is not a probability, or the probabilities of a unit's next
            states do not sum to 1.
        """
        joint_arr = np.asarray(joint, dtype=np.float64)
        ndim = joint_arr.ndim

        # Determine alphabet_sizes from state_space or infer from shape.
        if state_space is None:
            # Try explicit-alphabet shape first: (a_1, ..., a_N, N, max_alpha).
            # Identified by ndim >= 3, second-to-last axis equals N, leading
            # axes give the per-unit alphabet sizes, and the last axis equals
            # max(alphabet_sizes).
            if ndim >= 3:
                n_cand = int(joint_arr.shape[-2])
                if ndim == n_cand + 2:
                    leading = joint_arr.shape[:n_cand]
                    if all(s >= 2 for s in leading) and joint_arr.shape[-1] == max(
                        leading
                    ):
                        n = n_cand
                        alphabet_sizes: tuple[int, ...] = leading
                        factors = tuple(
                            joint_arr[..., i, : alphabet_sizes[i]] for i in range(n)
                        )
                        return cls(factors=factors, state_space=None)
            if ndim < 2 or joint_arr.shape[-1] != ndim - 1:
                raise ValueError(
                    f"Cannot infer state_space from joint shape "
                    f"{joint_arr.shape}; expected legacy form "
                    f"(2,)*n + (n,) or pass state_space explicitly."
                )
            n = ndim - 1
            alphabet_sizes = (2,) * n
        else:
            # The per-node form gives n directly; the flat form needs the
            # joint's shape.
            raw_tuple = tuple(state_space)

            if all(_is_sequence_not_string(elem) for elem in raw_tuple):
                # Per-node form.
                n = len(raw_tuple)
                alphabet_sizes = tuple(len(elem) for elem in raw_tuple)
            else:
                # Uniform form: need n from joint shape.
                if (
                    ndim >= 3
                    and joint_arr.shape[-2] == ndim - 2
                    and joint_arr.shape[:-2] == (len(raw_tuple),) * (ndim - 2)
                    and joint_arr.shape[-1] == len(raw_tuple)
                ):
                    return cls(
                        factors=tuple(joint_arr[..., i, :] for i in range(ndim - 2)),
                        state_space=raw_tuple,
                    )
                if ndim < 2 or joint_arr.shape[-1] != ndim - 1:
                    raise ValueError(
                        f"Cannot infer n_units from joint shape "
                        f"{joint_arr.shape} with flat state_space; expected legacy form "
                        f"(2,)*n + (n,) or use per-node state_space."
                    )
                n = ndim - 1
                alphabet_sizes = (len(raw_tuple),) * n

        if joint_arr.shape[:-1] != alphabet_sizes:
            # Explicit-alphabet form: (a_1, ..., a_N, N, a_max)
            if (
                ndim == n + 2
                and joint_arr.shape[:n] == alphabet_sizes
                and joint_arr.shape[n] == n
            ):
                factors = tuple(joint_arr[..., i, : alphabet_sizes[i]] for i in range(n))
                return cls(factors=factors, state_space=state_space)
            raise ValueError(
                f"with one axis per unit, the TPM has shape {joint_arr.shape}, which "
                f"doesn't fit units with {alphabet_sizes} states. {MULTIVALUED_FORMS}"
            )

        if joint_arr.shape[-1] != n:
            raise ValueError(
                f"Legacy joint shape requires last dim == n_units={n}; "
                f"got shape {joint_arr.shape}."
            )
        if alphabet_sizes != (2,) * n:
            raise ValueError(
                f"Legacy joint form is binary-only; "
                f"alphabet_sizes={alphabet_sizes} requires explicit-form joint."
            )

        bad = first_improbable_entry(joint_arr, probability_tolerance())
        if bad is not None:
            *state, unit = bad
            row = sum(s << k for k, s in enumerate(state))
            raise exceptions.InvalidTPM(
                f"unit {unit} at input state {tuple(state)} (row {row} in "
                f"state-by-unit form): P(unit {unit} = 1) = "
                f"{float(joint_arr[bad])}, which is not a probability in [0, 1]"
            )
        factors_list: list[NDArray[np.float64]] = []
        for i in range(n):
            p_on = joint_arr[..., i]
            factor_i = np.stack([1.0 - p_on, p_on], axis=-1)
            factors_list.append(factor_i)
        return cls(factors=tuple(factors_list), state_space=state_space)

    def tpm_indices(self) -> tuple[int, ...]:
        """Return the indices of the units, ``(0, ..., n_units - 1)``."""
        return tuple(range(self.n_units))

    def _checked_unit(self, unit: Any) -> int:
        """Return the index of a unit that is given by its index or its label."""
        from ._unit_ops import resolve_unit_index

        return resolve_unit_index(unit, self.n_units, self._unit_labels)

    def _checked_fixed(self, fixed: Any) -> dict[int, int]:
        """Return a mapping from units to states, with labels converted to indices."""
        from ._unit_ops import resolve_fixed_map

        return resolve_fixed_map(fixed, self._alphabet_sizes, self._unit_labels)

    def _conditioned(
        self, i: int, fixed: Mapping[int, int]
    ) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """Return unit ``i``'s table with some units held, and its remaining parents."""
        unit_parents = self._parents[i]
        table = self._compact[i][tuple(fixed.get(p, slice(None)) for p in unit_parents)]
        return table, tuple(p for p in unit_parents if p not in fixed)

    def condition(
        self, fixed: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int]
    ) -> FactoredTPM:
        """Return the TPM with some units held in given current states.

        Parameters
        ----------
        fixed : mapping of int or str to int
            The units to hold, as indices or labels, each with the index of the
            state it is held in.

        Returns
        -------
        FactoredTPM
            A TPM over the same units in which each factor is evaluated at the
            fixed states, so that no unit has a fixed unit as a parent. The fixed
            units keep their own factors. :meth:`subtpm` removes them instead.

        Raises
        ------
        IndexError
            If a unit or state index is out of range.
        ValueError
            If a unit label is unknown or the TPM has no ``unit_labels``.
        """
        checked = self._checked_fixed(fixed)
        conditioned = [self._conditioned(i, checked) for i in range(self.n_units)]
        return self._derive(
            [table for table, _ in conditioned],
            [unit_parents for _, unit_parents in conditioned],
        )

    def condition_factor(
        self,
        i: int,
        fixed: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int],
    ) -> NDArray[np.float64]:
        """Return unit ``i``'s factor with some units held in given current states.

        Parameters
        ----------
        i : int
            The index of the unit.
        fixed : mapping of int or str to int
            The units to hold and their states, as for :meth:`condition`.

        Returns
        -------
        numpy.ndarray
            The factor in the layout of :meth:`factor`, with an axis of size 1 for
            each fixed unit. It equals ``condition(fixed).factor(i)``.
        """
        table, unit_parents = self._conditioned(i, self._checked_fixed(fixed))
        shape = [1] * self.n_units
        for parent in unit_parents:
            shape[parent] = self._alphabet_sizes[parent]
        self._full_shape(i)  # raises when the full-rank layout does not exist
        return table.reshape((*shape, self._alphabet_sizes[i]))

    def marginalize_out(self, units: Iterable[int | str]) -> FactoredTPM:
        """Return the TPM averaged over the current states of some units.

        Each factor is averaged over the states of the given units with equal
        weight. This is causal marginalization with a uniform distribution, which
        replaces those inputs with independent noise (Albantakis et al. 2023,
        Eqs. 18 and 28).

        Parameters
        ----------
        units : iterable of int or str
            The units to marginalize out, as indices or labels.

        Returns
        -------
        FactoredTPM
            A TPM over the same units in which no unit has a marginalized unit as a
            parent. The marginalized units keep their own factors.

        Raises
        ------
        IndexError
            If a unit index is out of range.
        ValueError
            If a unit label is unknown or the TPM has no ``unit_labels``.
        """
        drop = {self._checked_unit(unit) for unit in units}
        tables = []
        parents = []
        for i, unit_parents in enumerate(self._parents):
            table = self._compact[i]
            for axis, parent in enumerate(unit_parents):
                if parent in drop:
                    table = table.mean(axis=axis, keepdims=True)
            kept = tuple(p for p in unit_parents if p not in drop)
            tables.append(
                table.reshape(
                    (*(self._alphabet_sizes[p] for p in kept), self._alphabet_sizes[i])
                )
            )
            parents.append(kept)
        return self._derive(tables, parents)

    def to_array(self) -> NDArray[np.float64]:
        """Return the array returned by :meth:`to_joint`.

        ``np.asarray(tpm)`` gives a different array, the two-dimensional
        state-by-unit form.
        """
        return self.to_joint()

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> NDArray[Any]:
        """Return the state-by-unit array of a binary TPM.

        It has shape ``(2**n, n)``: one row per current state in little-endian
        order and one column per unit. Each entry is the probability that the unit
        is in state 1 next.

        Raises
        ------
        TypeError
            If a unit has more than two states, since one probability per unit then
            does not describe its next state.
        ValueError
            If the probability of a unit's state 0 is too small to recover as 1
            minus the probability of its state 1. :meth:`to_joint` keeps both.
        MemoryError
            If the array would not fit in the available memory.
        """
        if any(size != 2 for size in self._alphabet_sizes):
            raise TypeError(
                "a TPM with multi-valued units has no state-by-unit array; use "
                ".to_pandas() for a table of next-state probabilities or "
                ".to_joint() for the joint array"
            )
        _require_dense((*self._alphabet_sizes, self.n_units), "state-by-unit array")
        on = [
            np.broadcast_to(
                checked_on_probabilities(self.factor(i)), self._alphabet_sizes
            )
            for i in range(self.n_units)
        ]
        array = np.stack(on, axis=-1).reshape((-1, self.n_units), order="F")
        return array.astype(dtype) if dtype is not None else array

    def to_joint(self) -> NDArray[np.float64]:
        """Return the next-state distributions of all units as one array.

        Returns
        -------
        numpy.ndarray
            A new array of shape ``(*alphabet_sizes, n_units, max(alphabet_sizes))``.
            Entry ``[*s, i, v]`` is the probability that unit ``i`` is in state
            ``v`` next when the current state is ``s``. Entries past a unit's own
            number of states are 0.

        Raises
        ------
        MemoryError
            If the array would not fit in the available memory. This is checked
            before anything is allocated.

        Notes
        -----
        The size of the array grows exponentially with the number of units.
        :meth:`row` gives the part for one current state without building the rest,
        and :meth:`transition_probability` gives the probability of a whole next
        state.
        """
        n = self.n_units
        a = self._alphabet_sizes
        max_alphabet = max(a)
        shape = (*a, n, max_alphabet)
        _require_dense(shape, "joint TPM")
        out = np.zeros(shape, dtype=np.float64)
        for i in range(n):
            factor = self.factor(i)
            a_i = a[i]
            broadcast_shape = (*a, a_i)
            out[..., i, :a_i] = np.broadcast_to(factor, broadcast_shape)
        return out

    @staticmethod
    def _varies_along_axis(factor: NDArray[np.float64], axis: int) -> bool:
        """Return whether a table's probabilities depend on the parent of a given axis.

        They are compared exactly, because even a tiny difference between two
        probabilities can make their ratio large.
        """
        return factor.shape[axis] > 1 and not bool(
            np.all(factor == np.take(factor, [0], axis=axis))
        )

    def infer_edge(self, a: int, b: int) -> bool:
        """Return whether unit ``b``'s next state depends on unit ``a``'s current state.

        Parameters
        ----------
        a : int
            The index of the source unit. Labels are not accepted.
        b : int
            The index of the target unit.

        Returns
        -------
        bool
            True if two current states that differ only in unit ``a`` give unit
            ``b`` different next-state distributions. The probabilities are
            compared exactly, without a tolerance.
        """
        unit_parents = self._parents[b]
        if a not in unit_parents:
            return False
        return self._varies_along_axis(self._compact[b], unit_parents.index(a))

    def infer_cm(self) -> NDArray[np.int_]:
        """Return the connectivity matrix implied by the transition probabilities.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(n_units, n_units)``. Entry ``[a, b]`` is 1 if unit
            ``b``'s next state depends on unit ``a``'s current state, as tested by
            :meth:`infer_edge`, and 0 otherwise.
        """
        return self._effective_cm_array().copy()

    def _effective_cm_array(self) -> NDArray[np.int_]:
        """Cached read-only connectivity matrix implied by this TPM."""
        cached = self._inferred_cm
        if cached is not None:
            return cached
        n = self.n_units
        cm = np.zeros((n, n), dtype=int)
        for b in range(n):
            table = self._compact[b]
            for axis, a in enumerate(self._parents[b]):
                if self._varies_along_axis(table, axis):
                    cm[a, b] = 1
        cm.setflags(write=False)
        self._inferred_cm = cm
        return cm

    def parents_cm(self) -> NDArray[np.int_]:
        """Return the connectivity matrix of the declared parents.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(n_units, n_units)``. Entry ``[a, b]`` is 1 if unit
            ``a`` is a declared parent of unit ``b``, and 0 otherwise. It has every
            connection of :meth:`infer_cm`, and may have others on which the
            probabilities do not depend.
        """
        n = self.n_units
        cm = np.zeros((n, n), dtype=int)
        for b, unit_parents in enumerate(self._parents):
            for a in unit_parents:
                cm[a, b] = 1
        return cm

    def is_deterministic(self) -> bool:
        """Return whether every transition probability is exactly 0 or 1.

        If so, the current state of the substrate determines its next state.
        """
        return bool(np.all((self._flat == 0.0) | (self._flat == 1.0)))

    def permute_units(self, permutation: Sequence[int]) -> FactoredTPM:
        """Return the same TPM with its units in a different order.

        Parameters
        ----------
        permutation : sequence of int
            A permutation of ``range(n_units)``. Unit ``permutation[k]`` of this TPM
            is unit ``k`` of the result.

        Returns
        -------
        FactoredTPM
            The reordered TPM. The factors, their input axes, the state labels and
            the unit labels all follow the new order.

        Raises
        ------
        ValueError
            If ``permutation`` is not a permutation of ``range(n_units)``.
        """
        perm = tuple(int(p) for p in permutation)
        n = self.n_units
        if len(perm) != n:
            raise ValueError(f"permutation must have length {n}; got {len(perm)}")
        if sorted(perm) != list(range(n)):
            raise ValueError(
                f"permutation must be a permutation of range({n}); got {perm}"
            )
        position = {old: new for new, old in enumerate(perm)}
        tables = []
        parents = []
        for old in perm:
            moved = [position[p] for p in self._parents[old]]
            order = sorted(range(len(moved)), key=moved.__getitem__)
            tables.append(self._compact[old].transpose((*order, len(order))))
            parents.append(tuple(moved[axis] for axis in order))
        state_space = tuple(self._state_space[p] for p in perm)
        unit_labels = (
            tuple(self._unit_labels[p] for p in perm)
            if self._unit_labels is not None
            else None
        )
        return self._derive(tables, parents, state_space, unit_labels, keep_labels=False)

    def subtpm(self, fixed_nodes: Sequence[int], state: Sequence[int]) -> FactoredTPM:
        """Return the TPM of the other units when some are held in given states.

        Parameters
        ----------
        fixed_nodes : sequence of int or str
            The units to hold and remove, as indices or labels.
        state : sequence of int
            The index of the state that each of them is held in, in the same order.

        Returns
        -------
        FactoredTPM
            A TPM over the other units only, in ascending order. :meth:`condition`
            keeps the fixed units instead.

        Raises
        ------
        IndexError
            If a unit or state index is out of range.
        ValueError
            If every unit is fixed, ``state`` has a different length from
            ``fixed_nodes``, or a unit label is unknown.
        """
        fixed = self._checked_fixed(dict(zip(fixed_nodes, state, strict=True)))
        free = [i for i in range(self.n_units) if i not in fixed]
        if not free:
            raise ValueError("subtpm needs at least one free unit; every unit is fixed")
        position = {old: new for new, old in enumerate(free)}
        tables = []
        parents = []
        for i in free:
            table, unit_parents = self._conditioned(i, fixed)
            tables.append(table)
            parents.append(tuple(position[p] for p in unit_parents))
        state_space = tuple(self._state_space[i] for i in free)
        unit_labels = (
            tuple(self._unit_labels[i] for i in free)
            if self._unit_labels is not None
            else None
        )
        return self._derive(tables, parents, state_space, unit_labels, keep_labels=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FactoredTPM):
            return NotImplemented
        # Equal alphabet sizes and parents give every table the same shape,
        # so comparing the buffers compares the tables. ``-0.0`` equals ``0.0``.
        return (
            self._alphabet_sizes == other._alphabet_sizes
            and self._parents == other._parents
            and np.array_equal(self._flat, other._flat)
        )

    def __hash__(self) -> int:
        value = self._hash
        if value is None:
            # Adding 0.0 turns ``-0.0`` into ``0.0``, so that tables that
            # compare equal hash equal.
            value = self._hash = hash(
                (self._alphabet_sizes, self._parents, (self._flat + 0.0).tobytes())
            )
        return value

    def _essential_factors(
        self,
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[NDArray[np.float64], ...]]:
        """Return each unit's parents and table without the parents that have no effect.

        Two TPMs give the same probabilities if and only if they have the same numbers of
        states and the same result here.
        """
        ess_parents: list[tuple[int, ...]] = []
        reduced: list[NDArray[np.float64]] = []
        for table, unit_parents in zip(self._compact, self._parents, strict=True):
            keep: list[int] = []
            index: list[slice | int] = []
            for axis, parent in enumerate(unit_parents):
                if not self._varies_along_axis(table, axis):
                    index.append(0)
                else:
                    keep.append(parent)
                    index.append(slice(None))
            ess_parents.append(tuple(keep))
            reduced.append(
                table[tuple(index)] if len(keep) < len(unit_parents) else table
            )
        return tuple(ess_parents), tuple(reduced)

    def _same_dynamics(self, other: FactoredTPM) -> bool:
        """Return whether another TPM gives the same probabilities in every state.

        Parents that are declared but have no effect are ignored.
        """
        if self._alphabet_sizes != other._alphabet_sizes:
            return False
        if self._parents == other._parents:
            return bool(np.array_equal(self._flat, other._flat))
        p1, t1 = self._essential_factors()
        p2, t2 = other._essential_factors()
        return p1 == p2 and all(
            np.array_equal(a, b) for a, b in zip(t1, t2, strict=True)
        )

    def _canonical_dynamics_hash(self) -> int:
        """Return a hash of the probabilities that ignores parents without an effect."""
        value = self._canonical_hash
        if value is None:
            ess_parents, tables = self._essential_factors()
            parts = [np.ascontiguousarray(t + 0.0).tobytes() for t in tables]
            value = self._canonical_hash = hash(
                (self._alphabet_sizes, ess_parents, b"".join(parts))
            )
        return value

    def unit_labels_for_display(self) -> list[str]:
        """Return the units' labels, or their indices as strings if they have none."""
        return list(self._unit_labels or (str(i) for i in range(self.n_units)))

    def grid_section(self) -> Section:
        """Return the table of probabilities shown when the TPM is displayed.

        Binary TPMs have one column per unit, the probability that it is in state 1
        next. Others have one column for each state of each unit.

        Returns
        -------
        pyphi.display.Section
            The labeled table, with one row per current state.
        """
        n = self.n_units
        a = self._alphabet_sizes
        unit_labels = self.unit_labels_for_display()
        shown_units = min(n, _display.MAX_GRID_COLUMNS)
        if all(size == 2 for size in a):
            grid = _display.state_by_unit_grid(
                unit_labels=unit_labels,
                state_axis_sizes=a,
                prob_on_for_state=lambda state: [
                    self._factor_at(i, state)[1] for i in range(shown_units)
                ],
            )
            label = "P(next unit on | current state)"
        else:
            grid = _display.distribution_grid(
                unit_labels=unit_labels,
                alphabet_sizes=a,
                dist_for_state=lambda state: [
                    self._factor_at(i, state).tolist() for i in range(shown_units)
                ],
            )
            label = "P(next unit = state | current state)"
        return Section(label=label, body=(grid,))

    def _to_pandas(self):
        import pandas as pd

        from pyphi import utils

        n = self.n_units
        a = self._alphabet_sizes
        _require_dense((*a, n), "table of next-state probabilities")
        labels = list(self.unit_labels_for_display())
        states = list(utils.all_states(a))
        if all(size == 2 for size in a):
            data = [[float(self._factor_at(i, s)[1]) for i in range(n)] for s in states]
            index = (
                pd.MultiIndex.from_tuples(states, names=[f"in_{i}" for i in range(n)])
                if n > 1
                else pd.Index([s[0] for s in states], name="in_0")
            )
            return pd.DataFrame(data, index=index, columns=pd.Index(labels))
        rows = [
            {
                "state": s,
                "unit": labels[i],
                "next_state": next_state,
                "probability": float(p),
            }
            for s in states
            for i in range(n)
            for next_state, p in enumerate(self._factor_at(i, s))
        ]
        return pd.DataFrame(rows)

    def _describe(self, verbosity: int) -> Description:
        from pyphi.display.numbers import format_count

        n = self.n_units
        a = self._alphabet_sizes
        if n <= _display.MAX_GRID_COLUMNS:
            compact = f"FactoredTPM(n_units={n}, alphabet_sizes={a})"
        elif a and all(size == a[0] for size in a):
            compact = f"FactoredTPM(n_units={n}, alphabet={a[0]})"
        else:
            compact = f"FactoredTPM(n_units={n}, alphabet_sizes=({a[0]}, …, {a[-1]}))"
        if verbosity == LOW:  # skip building the grid for the one-liner form
            return Description(title="FactoredTPM", compact=compact)
        total_str = format_count(math.prod(a))
        return Description(
            title="FactoredTPM",
            subtitle=f"{n} units · {total_str} states",
            sections=(
                Section(rows=(Row("Units", n), Row("States", total_str))),
                self.grid_section(),
            ),
            compact=compact,
        )

    def to_xarray(self) -> Any:
        """Return the TPM as a labeled :class:`xarray.Dataset`.

        This needs the optional ``xarray`` dependency.

        Returns
        -------
        xarray.Dataset
            One variable ``unit_{i}`` per unit, holding its next-state
            probabilities. Its dimensions are ``u0`` to ``u{N-1}`` for the current
            states of the units and ``u{i}_next`` for its own next state. The
            coordinates are the state labels in :attr:`state_space`.

        Raises
        ------
        MemoryError
            If the dataset, which holds every unit's factor over every current
            state of the substrate, would not fit in the available memory.
        ImportError
            If ``xarray`` is not installed.
        """
        xr = _display.require_xarray()
        n = self.n_units
        state_space = self.state_space
        _require_dense((*self._alphabet_sizes, n, max(self._alphabet_sizes)), "dataset")
        in_dims = tuple(f"u{j}" for j in range(n))
        in_coords = {in_dims[j]: list(state_space[j]) for j in range(n)}
        data_vars = {}
        for i in range(n):
            out_dim = f"u{i}_next"
            # Broadcast size-1 (non-input) axes to full extent so the dims
            # match the coordinate lengths.
            full = np.broadcast_to(
                self.factor(i), (*self._alphabet_sizes, len(state_space[i]))
            )
            data_vars[f"unit_{i}"] = xr.DataArray(
                full,
                dims=(*in_dims, out_dim),
                coords={**in_coords, out_dim: list(state_space[i])},
            )
        return xr.Dataset(data_vars)

    def __reduce__(self) -> tuple:
        return (
            _factored_tpm_from_compact,
            (
                self._compact,
                self._parents,
                self._state_space,
                self._backend_name,
                self._unit_labels,
            ),
        )


def _factored_tpm_from_compact(
    tables: tuple,
    parents: tuple,
    state_space: tuple,
    backend: str,
    unit_labels: tuple | None = None,
) -> FactoredTPM:
    """Rebuild a pickled :class:`FactoredTPM` from its tables over parents."""
    out = FactoredTPM.from_factors(
        tables, parents, state_space=state_space, unit_labels=unit_labels
    )
    out._backend_name = _resolve_backend(backend)
    return out


def _factored_tpm_from_pickle(
    factors: tuple,
    state_space: tuple,
    backend: Literal["ndarray", "xarray"],
    unit_labels: tuple | None = None,
) -> FactoredTPM:
    """Rebuild a pickled :class:`FactoredTPM` from tables with an axis for every unit."""
    return FactoredTPM(
        factors=factors,
        state_space=state_space,
        backend=backend,
        unit_labels=unit_labels,
    )
