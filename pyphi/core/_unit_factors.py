# pyright: strict
"""The units' transition probabilities in the forms that the searches of IIT 4.0 read.

Everything here can be had from :class:`~pyphi.core._unit_tables.UnitTables`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.core.tpm.marginalization import CauseMarginals
from pyphi.direction import Direction

type _Tables = dict[int, NDArray[np.float64]]
type _Inputs = dict[int, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class UnitFactors:
    """One unit's current state and transition probabilities within a system.

    Attributes
    ----------
    state : int
        The unit's current state.
    cause_marginal, effect_marginal : numpy.ndarray
        The unit's cause and effect transition probabilities, with one axis per
        substrate unit and a last axis for the unit's own state. Axes of units that are
        not inputs have size 1.
    """

    state: int
    cause_marginal: NDArray[np.float64]
    effect_marginal: NDArray[np.float64]


def _compact(cs: Any, direction: Direction) -> tuple[_Tables, _Inputs]:
    """Return each unit's table over its inputs, and these inputs."""
    source = cs._unit_tables(direction)
    tables: _Tables = {}
    inputs: _Inputs = {}
    for unit in cs.unit_indices:
        within = source.inputs(unit).intersection(cs.unit_indices)
        tables[unit], inputs[unit] = source.average(unit, within)
    return tables, inputs


def unit_factors(cs: Any) -> dict[int, UnitFactors]:
    """Return each unit's probabilities, with one axis per unit of the substrate."""
    n = cs.substrate.size

    def spread(direction: Direction) -> _Tables:
        tables, inputs = _compact(cs, direction)
        result: _Tables = {}
        for unit, table in tables.items():
            shape = [1] * n
            for axis, size in zip(inputs[unit], table.shape, strict=False):
                shape[axis] = size
            result[unit] = table.reshape((*shape, table.shape[-1]))
        return result

    causes, effects = spread(Direction.CAUSE), spread(Direction.EFFECT)
    return {u: UnitFactors(cs.state[u], causes[u], effects[u]) for u in cs.unit_indices}


def compact_unit_factors(cs: Any) -> tuple[_Tables, _Inputs] | None:
    """Return nothing. The two directions are always read separately."""
    del cs
    return None


def compact_directional_unit_factors(
    cs: Any,
) -> tuple[_Tables, _Inputs, _Tables, _Inputs]:
    """Return each unit's effect table, its inputs, its cause table and its inputs."""
    return *_compact(cs, Direction.EFFECT), *_compact(cs, Direction.CAUSE)


def cause_tail(
    cs: Any, unit: int, value: int
) -> tuple[NDArray[np.float64], NDArray[np.int64], tuple[int, ...]] | None:
    """Return a unit's cause probabilities if an average could have rounded them to 0.

    They are given as mantissas and binary exponents, with the inputs that index them.
    """
    source = cs.cause_marginal
    parents = source.parents(unit)
    cut = [a for a, p in enumerate(parents) if not cs.cm[p, unit]]
    inputs = tuple(p for p in parents if cs.cm[p, unit])
    exact = source.exact.get(unit) if isinstance(source, CauseMarginals) else None
    if exact is None and not cut:
        return None
    if exact is None:
        mantissa, exponent = np.frexp(source.compact_factor(unit)[..., value])
    else:
        numerators, divisor = exact
        cells = [(int(x), int(divisor)) for x in numerators[..., value].flat]
        shifts = [x.bit_length() - d.bit_length() for x, d in cells]
        parts = [
            (x << -shift) / d if shift < 0 else x / (d << shift)
            for (x, d), shift in zip(cells, shifts, strict=True)
        ]
        shape = numerators.shape[:-1]
        mantissa, exponent = np.frexp(np.array(parts).reshape(shape))
        exponent = exponent + np.array(shifts, np.int64).reshape(shape)
    if cut:
        largest = int(exponent.max(initial=-1100, where=mantissa > 0))
        with np.errstate(under="ignore"):
            total = np.ldexp(mantissa, exponent - largest).sum(axis=tuple(cut))
        states = math.prod(mantissa.shape[a] for a in cut)
        mantissa, exponent = np.frexp(total / states)
        exponent = exponent + largest
    return np.asarray(mantissa), np.asarray(exponent, np.int64), inputs
