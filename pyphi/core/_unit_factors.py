# pyright: strict
"""Internal per-unit marginalized TPM factors for repertoire algebra."""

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
    """Cached per-unit marginalized cause/effect factors and local wiring.

    Internal computation helper owned by :class:`~pyphi.system.System` for
    :mod:`pyphi.core.repertoire_algebra` and IIT 4.0 kernels. Public code
    uses :class:`~pyphi.core.unit.Unit` (substrate-level) and
    :class:`~pyphi.models.state_specification.UnitState` (system-level).
    """

    index: int
    state: int
    inputs: frozenset[int]
    outputs: frozenset[int]
    cause_marginal: NDArray[np.floating[Any]]
    effect_marginal: NDArray[np.floating[Any]]


def build_unit_factors(
    cause_marginal: Any,
    effect_marginal: Any,
    cm: NDArray[Any],
    substrate_state: tuple[int, ...],
    indices: tuple[int, ...],
) -> dict[int, _UnitFactors]:
    """Build per-unit marginalized cause/effect factors keyed by unit index."""
    unit_states = state_of(indices, substrate_state)
    result: dict[int, _UnitFactors] = {}
    for index, state in zip(indices, unit_states, strict=True):
        inputs = frozenset(get_inputs_from_cm(index, cm))
        outputs = frozenset(get_outputs_from_cm(index, cm))

        cause_factor = cause_marginal.factor(index)
        cause_non_inputs = set(range(cause_factor.ndim - 1)) - inputs
        c_marg = marginalize_out(cause_factor, cause_non_inputs)

        effect_factor = effect_marginal.factor(index)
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
