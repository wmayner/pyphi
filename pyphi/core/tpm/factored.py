"""Per-node-factored conditional TPM.

Represents the joint conditional ``P(s_{t+1} | s_t)`` as a product of N
per-node conditional marginals ``P(s_{i,t+1} | s_t)``. The joint is the
product of the factors under conditional independence (IIT's standing
assumption that nodes update independently given the joint past).

Each unit's factor is stored over its *parents* only: the input units the
factor is declared to depend on. The stored table of unit ``i`` has one axis
per parent, in ascending unit order, followed by an axis for the unit's own
next state, so its shape is ``(*(a_p for p in parents(i)), a_i)``, where
``a_j`` is the alphabet size of node ``j``. Storage grows with a unit's
in-degree and not with the number of units.

The same factor is also available in the full-rank layout
``(a_1 or 1, ..., a_N or 1, a_i)``, which has one input axis per unit; the
axis of a unit that is not a parent has size 1. That layout is a reshaped
view of the stored table and exists while ``N + 1`` is within NumPy's limit
on the number of array dimensions.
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


def _numpy_max_ndim() -> int:
    """The largest number of dimensions a NumPy array can have."""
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
    """The tolerance within which a TPM entry or row sum counts as valid."""
    return max(10 ** (-config.numerics.precision), 1e-15)


def checked_on_probabilities(factors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return binary ON probabilities if their complements preserve the OFF law."""
    off, on = factors[..., 0], factors[..., 1]
    if not relatively_close(1.0 - on, off, probability_tolerance()).all():
        raise ValueError(
            "The ON-only TPM would lose OFF probabilities. Keep both letters "
            "in the explicit factors or use the state-by-state TPM."
        )
    return on


def format_nonunit_sum(total: float, tol: float) -> str:
    """Format a row sum that failed the unit-sum check without rounding to ``1``."""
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
    """Sum ``array`` over ``axes`` along a C-contiguous trailing axis.

    NumPy uses pairwise summation (O(log N) error) only when the reduced axis
    is contiguous; strided reductions fall back to sequential accumulation
    (O(N) error), which drifts past :func:`probability_tolerance` once ``axes``
    span ~2^14 states (for example when a trailing output-state axis follows
    many background axes).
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
    """Mean of ``array`` over ``axes`` using pairwise summation."""
    if not axes:
        return array
    ndim = array.ndim
    reduce_size = math.prod(int(array.shape[a % ndim]) for a in axes)
    return sum_axes_pairwise(array, axes, keepdims=keepdims) / reduce_size


def first_improbable_entry(array: NDArray[Any], tol: float) -> tuple[int, ...] | None:
    """The index of the first entry of ``array`` that is not a probability.

    An entry is a probability when it is finite and lies in ``[0, 1]`` up to
    ``tol``. Returns ``None`` when every entry is one.
    """
    # NaN propagates through min and max, so this test also rejects NaN.
    if array.size == 0 or (array.min() >= -tol and array.max() <= 1 + tol):
        return None
    valid = (array >= -tol) & (array <= 1 + tol)
    return tuple(int(k) for k in np.argwhere(~valid)[0])


def _repair_roundoff(factor: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a validated factor with boundary roundoff removed.

    Validation accepts entries up to :func:`probability_tolerance` outside
    ``[0, 1]``, which is how floating-point roundoff in the caller's
    arithmetic shows up (``1 - p`` for a ``p`` one unit in the last place
    above 1 is negative). Such entries are moved onto the boundary, and each
    row that had one is rescaled to sum to 1, so that a stored factor never
    carries negative mass. A factor with every entry in ``[0, 1]`` is
    returned as is, bit for bit.

    Parameters
    ----------
    factor : numpy.ndarray
        A factor whose entries lie in ``[0, 1]`` up to the tolerance; the
        trailing axis indexes the unit's next state.

    Returns
    -------
    numpy.ndarray
        ``factor`` itself when no entry lies outside ``[0, 1]``; otherwise a
        read-only repaired copy.

    Notes
    -----
    Negative mass is not harmless roundoff downstream: a measure that takes
    the logarithm of a probability ratio returns ``inf`` or ``nan`` on a
    negative entry. Rescaling a repaired row cannot push an entry above 1,
    because its entries are non-negative.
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
    """Copy tables into one buffer that can never be made writable.

    Parameters
    ----------
    tables : Sequence[numpy.ndarray]
        The float64 tables to store.

    Returns
    -------
    flat : numpy.ndarray
        Every table's entries in C order, one table after another.
    views : tuple of numpy.ndarray
        One view of ``flat`` per table, with that table's shape.

    Notes
    -----
    The buffer belongs to a ``bytes`` object. NumPy refuses
    ``setflags(write=True)`` on an array over a buffer that is not writable,
    and on every view of one, so the stored values cannot be changed through
    any array this module hands out. A read-only flag on an array that owns
    its memory gives no such guarantee, because the owner can set the flag
    back. The caller's arrays are copied once and never aliased.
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
    """Raise unless a float64 array of ``shape`` can be materialized.

    Parameters
    ----------
    shape : Sequence[int]
        The shape of the dense array about to be built.
    what : str
        A description of the array, for the error message.

    Raises
    ------
    MemoryError
        If the array has more dimensions than NumPy supports or needs more
        memory than the operating system reports as available.

    Notes
    -----
    The check runs before any allocation. On systems that overcommit memory
    an oversized ``numpy.zeros`` succeeds and the process is killed later,
    while the array is being filled.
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
    """Normalize state_space input to a per-node tuple-of-tuples.

    ``raw`` may be:

    - ``None``: integer labels ``0..k-1`` are inferred from each factor's
      last-dim size.
    - A flat sequence: the same labels are applied uniformly to all nodes.
    - A sequence of sequences: each inner sequence gives per-node labels.
    """
    n_factors = len(factors)
    if raw is None:
        return tuple(tuple(range(int(f.shape[-1]))) for f in factors)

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
        return tuple(tuple(elem) for elem in raw_tuple)
    # Uniform form: same labels for all nodes.
    uniform = tuple(raw_tuple)
    return tuple(uniform for _ in range(n_factors))


def _resolve_backend(requested: str | None) -> Literal["ndarray", "xarray"]:
    """Validate a requested backend name and return the name to record."""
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
    """Validate the unit count, state labels and node labels of a new TPM."""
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
    """A full input state with ``parent_state`` at ``parents`` and 0 elsewhere."""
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
    """Validate unit ``i``'s table as conditional probabilities.

    Returns the table with roundoff outside ``[0, 1]`` removed (see
    :func:`_repair_roundoff`).

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If an entry is not a probability, or the probabilities of the unit's
        next states do not sum to 1 for some input state, up to ``tol``.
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
    """Per-node-factored conditional TPM.

    Unit ``i``'s factor is stored as a dense table over its parents — the
    input units the factor is declared to depend on — and its own next state:
    :meth:`parents` gives the parent units and :meth:`compact_factor` the
    table. :meth:`factor` gives the same values with one input axis per unit,
    where the axis of a unit that is not a parent has size 1.

    Stored factors are read-only and independent of the arrays passed in.
    They are held in a buffer that cannot be made writable, so a hashed value
    type's contents cannot change after construction.

    Every stored entry is a probability in ``[0, 1]``. An input entry outside
    that interval by no more than :func:`probability_tolerance` is treated as
    floating-point roundoff: it is stored as 0 or 1 and its row is rescaled
    to sum to 1. An entry farther outside raises
    :class:`~pyphi.exceptions.InvalidTPM`.

    Parameters
    ----------
    factors : Sequence[ArrayLike]
        One factor per unit in the full-rank layout
        ``(a_1 or 1, ..., a_N or 1, a_i)``: an input axis of size 1 declares
        that the unit does not depend on that input. Use :meth:`from_factors`
        to pass tables over the parents only, which is the only form
        available when ``N + 1`` exceeds NumPy's limit on array dimensions.
    state_space : optional
        State labels: ``None`` for integers ``0..k-1`` per unit, a flat
        sequence for the same labels on every unit, or one sequence per unit.
    backend : {"ndarray", "xarray"}, optional
        Accepted for compatibility and recorded on the instance. Factors are
        stored as NumPy arrays whichever name is given.
    unit_labels : Sequence[str], optional
        Per-unit display labels. They do not affect equality or hashing.

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If the factors, state labels or node labels are inconsistent, or a
        factor is not a table of conditional probabilities.

    Notes
    -----
    Two TPMs are equal when they have the same alphabet sizes, the same
    parents for every unit, and equal tables. A factor declared over a parent
    it happens not to vary with is therefore a different TPM from the one
    declared without that parent, although both describe the same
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
        """Store validated tables over ascending ``parents``."""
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
        """A TPM built from tables already known to be valid.

        Used for results whose entries are selected from, or are averages of,
        this TPM's stored probabilities, which need no validation: a selection
        keeps whole rows, and a mean of probabilities whose rows sum to 1 is a
        probability whose rows sum to 1.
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

        This is the constructor for sparse substrates: its cost depends on
        the units' in-degrees, and it has no limit on the number of units.

        Parameters
        ----------
        factors : Sequence[ArrayLike]
            One table per unit. Table ``i`` has shape
            ``(*(a_p for p in parents[i]), a_i)``: one axis per parent, in the
            order ``parents[i]`` lists them, then the unit's own next state.
            ``factors[i][s_p1, ..., s_pd]`` is the distribution of unit
            ``i``'s next state when its parents are in states
            ``s_p1, ..., s_pd``.
        parents : Sequence[Sequence[int]]
            For each unit, the distinct units its table is indexed by. A unit
            may be listed as a parent without the table varying along it.
        state_space : optional
            As for the class constructor.
        unit_labels : Sequence[str], optional
            Per-unit display labels.

        Returns
        -------
        FactoredTPM
            The TPM, with each unit's parents stored in ascending order.

        Raises
        ------
        pyphi.exceptions.InvalidTPM
            If ``parents`` and ``factors`` disagree in length or shape, a
            parent index is repeated or out of range, or a table is not a
            table of conditional probabilities.

        Examples
        --------
        A ring of 100 binary units, each copying its left neighbour with
        probability 0.9, which the full-rank layout cannot represent:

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
        tpm : ArrayLike
            The probability that each unit is in state 1 next, for every
            input state. Either two-dimensional with shape ``(2**n, n)``,
            whose rows are input states in little-endian order (the first
            unit varies fastest), or multidimensional with shape
            ``(2,) * n + (n,)``, indexed by the input state.
        parents : Sequence[Sequence[int]], optional
            For each unit, the units it depends on. Each unit's table is then
            stored over those parents only. When ``None``, every unit is
            stored as depending on every unit.
        unit_labels : Sequence[str], optional
            Per-unit display labels.

        Returns
        -------
        FactoredTPM
            The binary TPM.

        Raises
        ------
        ValueError
            If ``tpm`` has neither of the two shapes.
        pyphi.exceptions.InvalidTPM
            If an entry is not a probability, or a unit's column varies with
            a unit that ``parents`` does not list for it, by more than
            :func:`probability_tolerance`.

        Examples
        --------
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
        """Per-node label tuples, e.g. ``((0, 1), (0, 1))`` for binary nodes."""
        return self._state_space

    @property
    def unit_labels(self) -> tuple[str, ...] | None:
        """Per-unit display labels (node names), or ``None`` for integer indices."""
        return self._unit_labels

    @property
    def alphabet_sizes(self) -> tuple[int, ...]:
        """Number of states per node, derived from ``state_space``."""
        return self._alphabet_sizes

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self._alphabet_sizes, self.n_units)

    @property
    def n_units(self) -> int:
        return len(self._compact)

    def __len__(self) -> int:
        return len(self._compact)

    def parents(self, i: int) -> tuple[int, ...]:
        """The units that unit ``i``'s factor is stored over, ascending.

        These are the declared inputs of the unit: the axes of
        :meth:`compact_factor`, and the axes of :meth:`factor` whose size is
        not 1. A parent is declared, not inferred, so the factor may be
        constant along one; :meth:`infer_edge` tests actual dependence.
        """
        return self._parents[i]

    def compact_factor(self, i: int) -> NDArray[np.float64]:
        """Unit ``i``'s factor as a table over its parents.

        Parameters
        ----------
        i : int
            The unit.

        Returns
        -------
        numpy.ndarray
            A read-only array of shape ``(*(a_p for p in parents(i)), a_i)``.
            Indexing it with the states of the parents, in the order of
            :meth:`parents`, gives the distribution of unit ``i``'s next
            state. Its number of dimensions is the unit's in-degree plus 1,
            whatever the number of units.
        """
        return self._compact[i]

    def _full_shape(self, i: int) -> tuple[int, ...]:
        """The shape of unit ``i``'s factor in the full-rank layout."""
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
        """Unit ``i``'s factor with one input axis per unit.

        Parameters
        ----------
        i : int
            The unit.

        Returns
        -------
        numpy.ndarray
            A read-only view of :meth:`compact_factor` with shape
            ``(a_1 or 1, ..., a_N or 1, a_i)``: the input axis of a parent has
            that parent's alphabet size, and the axis of any other unit has
            size 1.

        Raises
        ------
        ValueError
            If the TPM has too many units for an array with one axis per unit
            (``N + 1`` exceeds NumPy's limit of 64 dimensions).
        """
        view = self._views[i]
        if view is None:
            view = self._views[i] = self._compact[i].reshape(self._full_shape(i))
        return view

    @property
    def factors(self) -> tuple[NDArray[np.float64], ...]:
        """Every unit's factor in the full-rank layout of :meth:`factor`."""
        return tuple(self.factor(i) for i in range(self.n_units))

    def _factor_at(self, i: int, state: Sequence[int]) -> NDArray[np.float64]:
        """Factor ``i``'s distribution at a full input state.

        Only the states of the unit's parents are read; the factor is
        constant in every other input.
        """
        return self._compact[i][tuple(int(state[p]) for p in self._parents[i])]

    def _row_lookup(self) -> tuple[Any, ...]:
        """Index arrays that locate every unit's distribution in the buffer.

        For unit ``i`` in input state ``s``, the entries of its distribution
        start at ``offsets[i] + sum_d s[parent_index[i, d]] * strides[i, d]``
        in the flat buffer. Units with fewer parents than the largest
        in-degree are padded with stride 0. ``columns[i]`` lists the offsets
        of the unit's states, repeating the last one where the unit has fewer
        states than the largest alphabet; ``padding`` marks those repeats, or
        is ``None`` when every unit has the same number of states.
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
        """A state as an index array, checked against the alphabets."""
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
        """Every unit's next-state distribution given one input state.

        Parameters
        ----------
        state : Sequence[int]
            The current state: one integer state index per unit.

        Returns
        -------
        numpy.ndarray
            A new array of shape ``(n_units, max(alphabet_sizes))``. Entry
            ``[i, v]`` is the probability that unit ``i`` is in state ``v``
            next; entries past a unit's own alphabet size are 0. For a binary
            TPM, column 1 is the row of the state-by-unit form. Equal to
            ``to_joint()[tuple(state)]``, without building the joint.

        Raises
        ------
        ValueError
            If ``state`` has the wrong length or an entry outside its unit's
            alphabet.
        TypeError
            If ``state`` does not hold integers.

        Notes
        -----
        The lookup reads only each unit's parents, in a fixed number of array
        operations, so its cost grows linearly with the number of units and
        does not depend on the number of states.
        """
        sizes, parent_index, strides, offsets, columns, padding = self._row_lookup()
        index = self._state_index(state, sizes)
        start = offsets + (index[parent_index] * strides).sum(axis=1)
        out = self._flat[start[:, np.newaxis] + columns]
        if padding is not None:
            out[padding] = 0.0
        return out

    def __getitem__(self, state: Sequence[int]) -> NDArray[np.float64]:
        """``tpm[state]`` is :meth:`row` of ``state``."""
        return self.row(state)

    def transition_probability(
        self, current_state: Sequence[int], next_state: Sequence[int]
    ) -> float:
        """The probability of one transition, ``P(next_state | current_state)``.

        The product over units of each unit's probability of its entry of
        ``next_state`` given ``current_state``, by conditional independence.

        Parameters
        ----------
        current_state : Sequence[int]
            The state at t: one integer state index per unit.
        next_state : Sequence[int]
            The state at t + 1, in the same form.

        Returns
        -------
        float
            The transition probability.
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
        """Convert a joint conditional TPM into the factored form.

        Accepts either:

        - Binary state-by-unit form: shape ``(2,) * n + (n,)``, where the
          last dim's entry ``i`` is ``P(node_i = 1 | s_t)``. Factor ``i`` is
          built by stacking ``[1 - p_on, p_on]`` along an explicit
          alphabet dim.

        - Explicit-alphabet form: shape ``(a_1, ..., a_N, N, a_i)``.
          Factor ``i`` is ``joint[..., i, :]``.

        ``state_space`` follows the same rules as ``FactoredTPM.__init__``.
        When ``None``, integer labels are inferred from the joint's shape.

        Every unit of the result has every unit as a parent.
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
                f"Joint shape {joint_arr.shape} not consistent with "
                f"alphabet_sizes {alphabet_sizes}."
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
        """Substrate-unit indices: one entry per output unit (the leading
        factor axes); the trailing alphabet axis is per-unit.
        """
        return tuple(range(self.n_units))

    def _checked_unit(self, unit: Any) -> int:
        """A unit index or label resolved to an ``int`` in range."""
        from ._unit_ops import resolve_unit_index

        return resolve_unit_index(unit, self.n_units, self._unit_labels)

    def _checked_fixed(self, fixed: Any) -> dict[int, int]:
        """A conditioning map with its units and states checked to be in range."""
        from ._unit_ops import resolve_fixed_map

        return resolve_fixed_map(fixed, self._alphabet_sizes, self._unit_labels)

    def _conditioned(
        self, i: int, fixed: Mapping[int, int]
    ) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """Unit ``i``'s table at the fixed states, and its remaining parents."""
        unit_parents = self._parents[i]
        table = self._compact[i][tuple(fixed.get(p, slice(None)) for p in unit_parents)]
        return table, tuple(p for p in unit_parents if p not in fixed)

    def condition(
        self, fixed: Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int]
    ) -> FactoredTPM:
        """The TPM with some input units held in given states.

        Parameters
        ----------
        fixed : Mapping[int | str, int]
            Unit index or label → the state it is held in.

        Returns
        -------
        FactoredTPM
            A TPM over the same units in which no factor has a fixed unit as
            a parent: each factor is evaluated at the fixed states. The fixed
            units keep their own factors.

        Raises
        ------
        IndexError
            If a unit or one of the states is out of range.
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
        """Unit ``i``'s factor at fixed input states, in the full-rank layout.

        The axes of the fixed units have size 1, as in
        ``condition(fixed).factor(i)``.
        """
        table, unit_parents = self._conditioned(i, self._checked_fixed(fixed))
        shape = [1] * self.n_units
        for parent in unit_parents:
            shape[parent] = self._alphabet_sizes[parent]
        self._full_shape(i)  # raises when the full-rank layout does not exist
        return table.reshape((*shape, self._alphabet_sizes[i]))

    def marginalize_out(self, units: Iterable[int | str]) -> FactoredTPM:
        """The TPM with some input units causally marginalized.

        Each factor is averaged over the states of the given input units,
        under a uniform distribution over them (causal marginalization;
        Albantakis et al. 2023, Eqs. 3 and 4).

        Parameters
        ----------
        units : Iterable[int | str]
            The input units (indices or labels) to marginalize out.

        Returns
        -------
        FactoredTPM
            A TPM over the same units in which no factor has a marginalized
            unit as a parent. The marginalized units keep their own factors.

        Raises
        ------
        IndexError
            If a unit is out of range.
        ValueError
            If a unit label is unknown or the TPM has no ``unit_labels``.

        Notes
        -----
        The average is taken one parent at a time, in ascending unit order,
        which keeps the rounding error of the order of the number of
        marginalized parents times machine epsilon, independent of the number
        of states averaged.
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
        return self.to_joint()

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> NDArray[Any]:
        """The state-by-unit array: one row per input state in little-endian
        order, one column per unit, each entry the probability that the unit
        is in state 1 next.

        Raises
        ------
        TypeError
            If a unit has more than two states, where one probability per
            unit does not describe its next state.
        ValueError
            If complementing the ON probabilities would lose an OFF probability.
            Use :meth:`to_joint` to retain both letters.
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
        """Materialize the joint conditional ``P(s_{t+1} | s_t)`` from the factors.

        Output shape is ``alphabet_sizes + (n_units, max_alphabet)``: the
        per-row last dim holds factor ``i``'s distribution in slots
        ``[:alphabet_sizes[i]]``; trailing slots are zero when alphabets are
        heterogeneous. For uniform alphabets this collapses to
        ``(a, ..., a, n, a)`` with no padding.

        Materializing the joint costs exponential space in the number of
        units, so this is used only at boundaries where a dense joint is
        required (serialization, ``Substrate.joint_tpm()``). :meth:`row` gives
        one input state's slice of the same array without building it.

        Raises
        ------
        MemoryError
            If the joint would not fit in the available memory, checked
            before anything is allocated.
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
        """Whether changing this parent changes any letter's probability.

        Structural independence requires identical slices. Even arbitrarily
        small positive probabilities can have a large likelihood ratio.
        """
        return factor.shape[axis] > 1 and not bool(
            np.all(factor == np.take(factor, [0], axis=axis))
        )

    def infer_edge(self, a: int, b: int) -> bool:
        """Whether the TPM implies a causal edge from node ``a`` to node ``b``.

        There is an edge iff node ``b``'s conditional distribution depends on
        node ``a``'s state — i.e. factor ``b`` is not constant along input axis
        ``a``. Equivalently, ``P(b | s) != P(b | s')`` for two input states
        ``s, s'`` differing only in node ``a``. Holds for any per-node alphabet
        size.
        """
        unit_parents = self._parents[b]
        if a not in unit_parents:
            return False
        return self._varies_along_axis(self._compact[b], unit_parents.index(a))

    def infer_cm(self) -> NDArray[np.int_]:
        """Infer the connectivity matrix implied by the TPM.

        Entry ``[a, b]`` is 1 iff the TPM implies an edge from node ``a`` to
        node ``b`` (see :meth:`infer_edge`); diagonal entries mark self-edges.
        Inferred per factor without materializing the joint. Only a unit's
        parents can have an edge into it, so the cost is the sum over units
        of in-degree times table size.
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
        """Binary adjacency matrix of the declared parents.

        Entry ``[a, b]`` is 1 iff unit ``a`` is in ``self.parents(b)``. For
        dense TPMs every entry is 1; for sparse TPMs built via
        :meth:`from_factors` or size-1 axes, this preserves the declared
        sparsity without scanning factor entries.
        """
        n = self.n_units
        cm = np.zeros((n, n), dtype=int)
        for b, unit_parents in enumerate(self._parents):
            for a in unit_parents:
                cm[a, b] = 1
        return cm

    def is_deterministic(self) -> bool:
        """Whether every transition is deterministic.

        True iff every factor's probabilities are all exactly 0 or 1, so each
        unit's next state is a deterministic function of the input state.
        """
        return bool(np.all((self._flat == 0.0) | (self._flat == 1.0)))

    def permute_units(self, permutation: Sequence[int]) -> FactoredTPM:
        """Reorder the substrate units by a permutation.

        Unit ``permutation[k]`` takes position ``k`` in the result: the factor
        list is reordered, each factor's input axes follow the same
        permutation (so axis ``k`` of :meth:`factor` still indexes the unit
        now at position ``k``), and ``state_space`` / ``unit_labels`` follow.

        Parameters
        ----------
        permutation : Sequence[int]
            A permutation of ``range(n_units)`` — one entry per unit.

        Returns
        -------
        FactoredTPM
            The relabeled TPM.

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
        """Return the TPM over the free units, conditioned on the fixed units.

        The units in ``fixed_nodes`` are frozen at ``state`` (in the same
        order) and removed; the result is a :class:`FactoredTPM` over just the
        remaining (free) units, whose transitions depend only on free-unit
        inputs.

        Parameters
        ----------
        fixed_nodes : Sequence[int]
            The units to condition on and drop.
        state : Sequence[int]
            The state (per-unit integer index) of each fixed unit.

        Returns
        -------
        FactoredTPM
            The conditioned TPM over the free units.

        Raises
        ------
        ValueError
            If no unit is left free.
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
        """Drop axes that are strictly constant in each unit's factor.

        Two TPMs describe identical transition probabilities on every state
        (up to ``-0.0 == 0.0``) iff they have the same alphabet sizes, the same
        essential parents, and equal reduced tables. Computed in time linear in
        the stored factor sizes without materializing the joint.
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
        """Whether ``self`` and ``other`` define identical transition probabilities
        at every state, independent of non-essential declared parents."""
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
        """Hash of the transition dynamics, invariant to constant declared parents."""
        value = self._canonical_hash
        if value is None:
            ess_parents, tables = self._essential_factors()
            parts = [np.ascontiguousarray(t + 0.0).tobytes() for t in tables]
            value = self._canonical_hash = hash(
                (self._alphabet_sizes, ess_parents, b"".join(parts))
            )
        return value

    def unit_labels_for_display(self) -> list[str]:
        """Per-unit display labels: node names if set, else integer indices."""
        return list(self._unit_labels or (str(i) for i in range(self.n_units)))

    def grid_section(self) -> Section:
        """The transition-probability grid as a labeled display :class:`Section`.

        Binary substrates get one ``P(on)`` column per unit; non-binary ones get
        one column per ``(unit, next-state)`` pair. Shared by this TPM's own card
        and the embedding :class:`~pyphi.substrate.Substrate` card.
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
        """Return the factored conditional as a labeled :class:`xarray.Dataset`.

        Each unit ``i`` is a data variable ``"unit_{i}"`` holding ``P(unit i
        next | inputs)`` with dims ``("u0", ..., "u{N-1}", "u{i}_next")`` and
        integer coordinates from :attr:`state_space`. Requires the optional
        ``xarray`` dependency.

        Raises
        ------
        MemoryError
            If the dataset, which holds every unit's factor over every input
            state, would not fit in the available memory.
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
    """Rebuild a :class:`FactoredTPM` pickled in the full-rank layout."""
    return FactoredTPM(
        factors=factors,
        state_space=state_space,
        backend=backend,
        unit_labels=unit_labels,
    )
