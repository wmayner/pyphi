# pyright: strict
"""Per-node-marginal array operations.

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


def marginalize_out(
    array: NDArray[np.float64], node_indices: Iterable[int]
) -> NDArray[np.float64]:
    """Marginalize the given input axes out of a per-unit conditional.

    Averages ``array`` over ``node_indices`` (keeping those axes as
    singletons) under a uniform distribution over the marginalized units
    (causal marginalization; Albantakis et al. 2023, Eqs. 3 and 4).

    Parameters
    ----------
    array : numpy.ndarray
        A per-unit conditional whose leading axes index the input state.
    node_indices : Iterable[int]
        Input axes to marginalize out.

    Returns
    -------
    numpy.ndarray
        ``array`` with each marginalized axis collapsed to a singleton.

    Notes
    -----
    The average is taken one axis at a time, in ascending axis order. Each
    step averages only as many terms as the axis has states, so the rounding
    error is of the order of the number of marginalized axes times machine
    epsilon, independent of the number of states averaged. A single
    reduction over all the axes at once accumulates element by element, and
    its error grows in proportion to the number of states: about 2e-12 when
    2²⁰ states are averaged, which is above the default comparison
    tolerance. Averaging a constant over binary units is exact; over units
    with other alphabet sizes it is within a few units in the last place.
    """
    indices = sorted(set(node_indices))
    if not indices:
        return array
    for axis in indices:
        array = array.mean(axis=axis, keepdims=True)
    return array


def resolve_unit_index(
    unit: Any, n_nodes: int, node_labels: tuple[str, ...] | None
) -> int:
    """Resolve a unit index or label to an integer index in ``range(n_nodes)``.

    Raises
    ------
    ValueError
        If ``unit`` is a label and the TPM has no ``node_labels`` or does not
        contain that label.
    IndexError
        If ``unit`` is a non-label outside ``range(n_nodes)`` (or a ``bool``).
    """
    if isinstance(unit, str):
        if node_labels is None:
            raise ValueError(
                f"TPM has no node_labels; give unit as an integer index, not {unit!r}"
            )
        try:
            return node_labels.index(unit)
        except ValueError:
            raise ValueError(
                f"unknown unit label {unit!r}; available labels: {node_labels}"
            ) from None
    if isinstance(unit, bool):
        raise IndexError(f"unit {unit!r} is out of range for a TPM of {n_nodes} units")
    index = int(unit)
    if index != unit or not 0 <= index < n_nodes:
        raise IndexError(f"unit {unit!r} is out of range for a TPM of {n_nodes} units")
    return index


def resolve_fixed_map(
    fixed: FixedStates,
    alphabet_sizes: tuple[int, ...],
    node_labels: tuple[str, ...] | None,
) -> dict[int, int]:
    """Validate and resolve a ``{unit: state}`` conditioning mapping."""
    n_nodes = len(alphabet_sizes)
    checked: dict[int, int] = {}
    for unit, value in fixed.items():
        index = resolve_unit_index(unit, n_nodes, node_labels)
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
