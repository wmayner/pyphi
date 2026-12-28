# pyright: strict
"""Conditioning and marginalization of one unit's transition probabilities.

The functions work on a plain array that holds one unit's transition
probabilities: its leading axes index the current state of the substrate's units
and its last axis the unit's own next state.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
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
    """Sum an array over its last axis, from values that are contiguous in memory.

    NumPy adds the values in a different order if they are not contiguous, which can
    change the rounding. Large arrays are copied in blocks of whole rows.
    """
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
    """Sum an array over an input axis, with rounding that does not depend on its layout.

    The sum for one next state is therefore the same whether the array contains all next
    states or only this one.
    """
    if array.shape[axis] < PAIRWISE_MIN:
        return array.sum(axis=axis, keepdims=True)
    rows = array.swapaxes(axis, -1)
    out = np.empty((*rows.shape[:-1], 1), dtype=np.float64)
    _sum_rows(rows, out)
    return out.swapaxes(axis, -1)


def marginalize_out(
    array: NDArray[np.float64], unit_indices: Iterable[int]
) -> NDArray[np.float64]:
    """Average one unit's transition probabilities over some of its input units.

    The states of those units are weighted equally. This is causal
    marginalization with a uniform distribution (Albantakis et al. 2023, Eqs. 18
    and 28).

    Parameters
    ----------
    array : numpy.ndarray
        One unit's transition probabilities, whose leading axes index the input
        state.
    unit_indices : iterable of int
        The input axes to average over.

    Returns
    -------
    numpy.ndarray
        ``array`` with each of those axes reduced to size 1.

    Notes
    -----
    The inputs are averaged one at a time, in ascending axis order, and the terms
    of an input with many states are summed in pairs. The rounding error then
    grows only with the logarithm of a unit's number of states, and selecting an
    output state before or after averaging gives the same result.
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


def subset_table(
    array: NDArray[np.float64], states: Sequence[int]
) -> NDArray[np.float64]:
    """Average one unit's transition probabilities over every subset of its inputs.

    Parameters
    ----------
    array : numpy.ndarray
        One unit's transition probabilities, whose first ``len(states)`` axes index the
        states of its inputs. Any other axes are kept.
    states : sequence of int
        The state in which to hold each input when it is not averaged over.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(2**m, ...)`` for m inputs. In entry ``kept``, the inputs
        whose bits are set in ``kept`` are in their states. The others are averaged over,
        in the same way as by :func:`marginalize_out`.
    """
    table = np.asarray(array, dtype=np.float64)
    for axis, state in enumerate(states):
        if table.shape[axis] == 2:
            # Keep the axis, so that the sum is an array and can be halved in place.
            pair = table.swapaxes(0, axis)
            table = np.empty_like(table)
            result = table.swapaxes(0, axis)
            np.add(pair[:1], pair[1:], out=result[:1])
            result[:1] *= 0.5
            result[1] = pair[state]
        else:
            averaged = marginalize_out(table, (axis,))
            table = np.concatenate((averaged, table.take([state], axis=axis)), axis=axis)
    # Reverse the inputs, so that the first one is the least significant bit.
    n = len(states)
    order = (*reversed(range(n)), *range(n, table.ndim))
    return np.ascontiguousarray(table.transpose(order).reshape(2**n, *table.shape[n:]))


def resolve_unit_index(
    unit: Any, n_units: int, unit_labels: tuple[str, ...] | None
) -> int:
    """Return the index of a unit that is given by its index or its label.

    Raises
    ------
    ValueError
        If the unit is given by a label that the TPM does not have.
    IndexError
        If the unit is given by an index that is not in ``range(n_units)``, or by a
        boolean.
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
    """Check a mapping of units to fixed states and convert its labels to indices.

    Raises
    ------
    ValueError
        If a unit label is unknown, or one unit is given two different states.
    IndexError
        If a unit or state index is out of range.
    """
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
    """Return one unit's transition probabilities with some of its inputs held fixed.

    Parameters
    ----------
    array : numpy.ndarray
        One unit's transition probabilities, whose leading axes index the input
        state.
    fixed : mapping of int to int
        The input axes to fix, each with the state to fix it at.

    Returns
    -------
    numpy.ndarray
        ``array`` with each of those axes reduced to size 1, at its fixed state.
        An axis that already has size 1 is left as it is.
    """
    selectors: list[Any] = [[slice(None)]] * (array.ndim - 1)
    for i, state_i in fixed.items():
        if array.shape[i] != 1:
            selectors[i] = [state_i, np.newaxis]
    return array[tuple(chain.from_iterable(selectors))]
