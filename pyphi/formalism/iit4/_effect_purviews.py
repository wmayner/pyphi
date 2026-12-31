"""Effect repertoires of one mechanism over many purviews at once.

Each candidate purview needs its effect repertoire and the unconstrained one with
which that is compared. The unconstrained repertoire is an average over the states of
the mechanism (Albantakis et al. 2023, Eq. 31). A single table can hold it for all
purviews. It has one axis per unit, with one entry for each of the unit's states and
one more for a purview without the unit. The repertoire of a purview is a slice.

Mechanisms and purviews must be nonempty and in ascending order.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi.core import repertoire_algebra as ra
from pyphi.core._mean_product import mean_product
from pyphi.direction import Direction

type EffectPair = Callable[[tuple[int, ...]], tuple[Any, Any]]

# The largest table (32 MiB).
_MAX_ENTRIES = 1 << 22

# Computing one purview's repertoire by itself takes about as long as this many
# entries of the table.
_ENTRIES_PER_PURVIEW = 1 << 13


def _table(system: Any, mechanism: tuple[int, ...], units: tuple[int, ...]) -> Any:
    """Return the unconstrained repertoires of all purviews among some units.

    Entry 0 of a unit's axis represents a purview without the unit, and entry ``1 + v``
    represents state ``v`` of the unit.
    """
    tables = system._unit_tables(Direction.EFFECT)
    factors = []
    for table, inputs in tables.averages(units, mechanism):
        # An entry of 1 leaves the unit out of the product.
        factor = np.ones((*table.shape[:-1], 1 + table.shape[-1]))
        factor[..., 1:] = table
        factors.append((factor, inputs))
    return mean_product(factors)


def by_purview(
    system: Any,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
) -> EffectPair:
    """Return a function giving a purview's effect and unconstrained repertoires.

    They are laid out as those of :mod:`pyphi.core.repertoire_algebra`. The function
    takes any of ``purviews``.
    """
    units = tuple(sorted({u for p in purviews for u in p}))
    tables = system._unit_tables(Direction.EFFECT)
    given = {m: system.state[m] for m in mechanism}
    constrained = {u: tables.distribution(u, given) for u in units}
    entries = math.prod(1 + table.size for table in constrained.values())
    unconstrained = None
    if entries <= min(_MAX_ENTRIES, _ENTRIES_PER_PURVIEW * len(purviews)):
        unconstrained = _table(system, mechanism, units)

    def repertoires(purview: tuple[int, ...]) -> tuple[Any, Any]:
        shape = ra._shape(system, purview, "effect repertoire")
        factors = map(constrained.__getitem__, purview)
        effect = functools.reduce(np.multiply.outer, factors).reshape(shape)
        if unconstrained is None:
            average = ra.unconstrained_forward_effect_repertoire(
                system, mechanism, purview
            )
        else:
            index = tuple(slice(1, None) if u in purview else 0 for u in units)
            average = np.ascontiguousarray(unconstrained[index]).reshape(shape)
        return ra._freeze(effect), ra._freeze(average)

    return repertoires
