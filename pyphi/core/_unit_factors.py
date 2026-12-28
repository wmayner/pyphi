# pyright: strict
"""Each unit's inputs, outputs and transition probabilities within a system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.connectivity import get_inputs_from_cm
from pyphi.connectivity import get_outputs_from_cm
from pyphi.core.tpm._unit_ops import marginalize_out
from pyphi.utils import state_of


@dataclass(frozen=True, slots=True)
class _UnitFactors:
    """One unit's connections and transition probabilities within a system.

    A :class:`~pyphi.system.System` keeps one for each of its units, for the
    functions of :mod:`pyphi.core.repertoire_algebra`. The public descriptions of
    a unit are :class:`~pyphi.core.unit.Unit` and
    :class:`~pyphi.models.state_specification.UnitState`.

    Attributes
    ----------
    index : int
        The unit's index in the substrate.
    state : int
        The unit's current state.
    inputs, outputs : frozenset of int
        The units with a connection to this unit, and those it has a connection
        to, after any partition of the system. ``inputs`` leaves out a unit that
        neither table has an axis for, even if the connection is declared.
    cause_marginal, effect_marginal : numpy.ndarray
        The unit's cause and effect transition probabilities, with one input axis
        per substrate unit and a last axis for the unit's own state. They are
        averaged over the states of the units that are not inputs, whose axes
        have size 1.
    """

    index: int
    state: int
    inputs: frozenset[int]
    outputs: frozenset[int]
    cause_marginal: NDArray[np.float64]
    effect_marginal: NDArray[np.float64]


def build_unit_factors(
    cause_marginal: Any,
    effect_marginal: Any,
    cm: NDArray[Any],
    substrate_state: tuple[int, ...],
    indices: tuple[int, ...],
) -> dict[int, _UnitFactors]:
    """Compute the connections and transition probabilities of each unit of a system.

    Parameters
    ----------
    cause_marginal, effect_marginal : CauseMarginals or FactoredTPM
        The system's cause and effect transition probabilities.
    cm : numpy.ndarray
        The connectivity matrix, without the connections that a partition cuts.
    substrate_state : tuple of int
        The current state of the whole substrate.
    indices : tuple of int
        The units of the system.

    Returns
    -------
    dict of int to _UnitFactors
        One entry per unit in ``indices``.
    """
    unit_states = state_of(indices, substrate_state)
    result: dict[int, _UnitFactors] = {}
    for index, state in zip(indices, unit_states, strict=True):
        cause_factor = cause_marginal.factor(index)
        effect_factor = effect_marginal.factor(index)
        inputs = frozenset(
            i
            for i in get_inputs_from_cm(index, cm)
            if max(cause_factor.shape[i], effect_factor.shape[i]) > 1
        )
        outputs = frozenset(get_outputs_from_cm(index, cm))

        cause_non_inputs = set(range(cause_factor.ndim - 1)) - inputs
        c_marg = marginalize_out(cause_factor, cause_non_inputs)

        effect_non_inputs = set(range(effect_factor.ndim - 1)) - inputs
        e_marg = marginalize_out(effect_factor, effect_non_inputs)

        result[index] = _UnitFactors(
            index=index,
            state=state,
            inputs=inputs,
            outputs=outputs,
            cause_marginal=c_marg,
            effect_marginal=e_marg,
        )
    return result
