# pyright: strict
"""Per-unit-marginal array operations.

Marginalization and conditioning over a single unit's conditional
distribution, stored as a plain ndarray whose leading axes are the joint
input state at |t| and whose trailing axis is that unit's own state. These
are the array-level operations the repertoire algebra composes; they carry
no distribution type of their own.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from itertools import chain
from typing import Any

import numpy as np
from numpy.typing import NDArray

FixedStates = Mapping[int, int] | Mapping[str, int] | Mapping[int | str, int]

# At eight terms the contiguous and strided reduction orders can diverge.
PAIRWISE_MIN = 8

# Keep at most one MiB of packed rows, or a single row if it is larger.
_SUM_BLOCK_BYTES = 1 << 20


def _sum_rows(rows: NDArray[np.float64], out: NDArray[np.float64]) -> None:
    """Give NumPy a contiguous last axis for pairwise summation."""
    if (
        rows.flags.c_contiguous
        or rows.nbytes <= _SUM_BLOCK_BYTES
        or rows.size == rows.shape[-1]
    ):
        np.ascontiguousarray(rows).sum(axis=-1, keepdims=True, out=out)
        return
    # Split only between rows. Never change a sum to fit a block.
    axis = next(i for i, size in enumerate(rows.shape) if size > 1)
    count = rows.shape[axis]
    step = max(1, _SUM_BLOCK_BYTES * count // rows.nbytes)
    for start in range(0, count, step):
        block = (slice(None),) * axis + (slice(start, start + step),)
        _sum_rows(rows[block], out[block])


def sum_input(array: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    """Sum an input axis in the same order with or without the output axis."""
    if array.shape[axis] < PAIRWISE_MIN:
        return array.sum(axis=axis, keepdims=True)
    rows = array.swapaxes(axis, -1)
    out = np.empty((*rows.shape[:-1], 1), dtype=np.float64)
    _sum_rows(rows, out)
    return out.swapaxes(axis, -1)


def marginalize_out(
    array: NDArray[np.float64], unit_indices: Iterable[int]
) -> NDArray[np.float64]:
    """Marginalize the given input axes out of a per-unit conditional.

    Averages ``array`` over ``unit_indices`` (keeping those axes as
    singletons) under a uniform distribution over the marginalized units
    (causal marginalization; Albantakis et al. 2023, Eqs. 3 and 4).

    Parameters
    ----------
    array : numpy.ndarray
        A per-unit conditional whose leading axes index the input state.
    unit_indices : Iterable[int]
        Input axes to marginalize out.

    Returns
    -------
    numpy.ndarray
        ``array`` with each marginalized axis collapsed to a singleton.

    Notes
    -----
    Average one input at a time in ascending axis order. Within a large
    input, pair terms before taking the mean. This keeps the depth of
    the sum logarithmic in the alphabet size even when the output axis
    makes consecutive input states noncontiguous. Selecting an output
    before or after the mean then gives the same result.
    """
    indices = sorted(set(unit_indices))
    if not indices:
        return array
    for axis in indices:
        width = array.shape[axis]
        if width == 1:
            continue
        if width < PAIRWISE_MIN:
            # The divisor is known. Avoid the bookkeeping of a general
            # mean reduction on the many small conditional tables.
            array = array.sum(axis=axis, keepdims=True, dtype=np.float64)
        else:
            array = sum_input(array, axis)
        array /= width
    return array


def resolve_unit_index(
    unit: Any, n_units: int, unit_labels: tuple[str, ...] | None
) -> int:
    """Resolve a unit index or label to an integer index in ``range(n_units)``.

    Raises
    ------
    ValueError
        If ``unit`` is a label and the TPM has no ``unit_labels`` or does not
        contain that label.
    IndexError
        If ``unit`` is a non-label outside ``range(n_units)`` (or a ``bool``).
    """
    if isinstance(unit, str):
        if unit_labels is None:
            raise ValueError(
                f"TPM has no unit_labels; give unit as an integer index, not {unit!r}"
            )
        try:
            return unit_labels.index(unit)
        except ValueError:
            raise ValueError(
                f"unknown unit label {unit!r}; available labels: {unit_labels}"
            ) from None
    if isinstance(unit, bool):
        raise IndexError(f"unit {unit!r} is out of range for a TPM of {n_units} units")
    index = int(unit)
    if index != unit or not 0 <= index < n_units:
        raise IndexError(f"unit {unit!r} is out of range for a TPM of {n_units} units")
    return index


def resolve_fixed_map(
    fixed: FixedStates,
    alphabet_sizes: tuple[int, ...],
    unit_labels: tuple[str, ...] | None,
) -> dict[int, int]:
    """Validate and resolve a ``{unit: state}`` conditioning mapping."""
    n_units = len(alphabet_sizes)
    checked: dict[int, int] = {}
    for unit, value in fixed.items():
        index = resolve_unit_index(unit, n_units, unit_labels)
        if isinstance(value, bool):
            raise IndexError(
                f"state {value!r} is out of range for unit {index}, which "
                f"has {alphabet_sizes[index]} states"
            )
        state = int(value)
        if state != value or not 0 <= state < alphabet_sizes[index]:
            raise IndexError(
                f"state {value!r} is out of range for unit {index}, which "
                f"has {alphabet_sizes[index]} states"
            )
        if index in checked and checked[index] != state:
            raise ValueError(
                f"conflicting fixed states for unit {index}: "
                f"{checked[index]} and {state}"
            )
        checked[index] = state
    return checked


def condition(
    array: NDArray[np.float64], fixed: Mapping[int, int]
) -> NDArray[np.float64]:
    """Condition a per-unit conditional on fixed input states.

    Fixes each input axis ``i`` present in ``fixed`` to state ``fixed[i]``,
    re-inserting a singleton axis so the number of dimensions is unchanged.
    Axes already of size 1 are left untouched.

    Parameters
    ----------
    array : numpy.ndarray
        A per-unit conditional whose leading axes index the input state.
    fixed : Mapping[int, int]
        Input axis index → state to condition on.

    Returns
    -------
    numpy.ndarray
        ``array`` with the fixed axes collapsed to singletons at their state.
    """
    selectors: list[Any] = [[slice(None)]] * (array.ndim - 1)
    for i, state_i in fixed.items():
        if array.shape[i] != 1:
            selectors[i] = [state_i, np.newaxis]
    return array[tuple(chain.from_iterable(selectors))]
