"""Exact search for the minimum partition of a system.

For given specified states, the minimum partition is the directed set partition of the
system (Albantakis et al. 2023, Eq. 15) with the least normalized φ (Eq. 23). The general
search evaluates the partitions one at a time, each on a partitioned system. This module
finds the same φ from tables of probabilities, for a system of up to :data:`MAX_UNITS`
units:

- The partitions of a small system are all evaluated together, from a table of the
  partitions (:func:`partition_table`).
- For a larger system, :mod:`pyphi.formalism.iit4._search` finds the minimum without
  evaluating most of them.

A partition divides the system into parts, and severs the inputs of each part from the
other parts, its outputs to them, or both. By Eq. 16, a unit then keeps its connections

- from its own part, if the inputs of that part are severed, and otherwise
- from its own part and from every part whose outputs are not severed.

The partitioned probability is a product of one factor per unit, which depends only on
the units from which it keeps its connection (Eqs. 17 and 18). So a partition is
described here by one bitmask for each unit. φ is the lesser of the values for the cause
and for the effect (Eq. 21).

If φ is zero over some partition, the system is reducible, and any such partition shows
it. Which one is returned depends on the method: the first of the enumeration for a small
system, and the first that the search finds for a larger one.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi import resolve_ties
from pyphi.cache import cache
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism._ranking import Rule
from pyphi.formalism._ranking import system_criterion
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut
from pyphi.partition import _part_directions

from . import _tables
from ._minimum import PARTITION_RULES
from ._minimum import MinimumPartition
from ._minimum import prefers_largest_phi
from ._phi_terms import PartitionPhi
from ._phi_terms import TargetFactors
from ._phi_terms import phi_terms
from ._phi_terms import severed_weight
from ._search import SystemPartitions
from ._search import TooManyPartitions
from ._search import minimum_partitions

MAX_UNITS = 20
"""Largest system that is searched. The search stores numbers for each set of units."""

MIN_SEARCHED_UNITS = 8
"""Smallest system that is searched. With fewer units it is faster to evaluate every
partition: a system of seven units has 61,888 of them, and one of eight has 510,313."""

MAX_TABULATED_UNITS = 8
"""Largest system whose partitions are all evaluated if it can't be searched."""


# ---- when the module applies ----


def partition_rules() -> tuple[str, ...]:
    """Return the configured rules for ties between partitions."""
    return resolve_ties.rules(config.formalism.iit.sia_tie_resolution)


def solver(n_units: int, scheme: str | None = None, measure: Any = None) -> str:
    """Name the method that finds the minimum partition of a system.

    This module applies if the directed set partitions are compared by the generalized
    intrinsic difference and the rules for ties are built-in ones about φ or the
    partition.

    Parameters
    ----------
    n_units : int
        The number of units in the system.
    scheme : str, optional
        The partition scheme. By default, the configured one.
    measure : callable, optional
        The measure of φₛ. By default, the configured one.

    Returns
    -------
    str
        ``"tabulated"``, ``"searched"``, or ``"enumerated"`` for the general search.
    """
    if not (
        _tables.cover_system_partitions(scheme, measure)
        and PARTITION_RULES.issuperset(partition_rules())
    ):
        return "enumerated"
    return _solver(n_units)


def _solver(n_units: int) -> str:
    """Name the method for a system, given that this module applies."""
    if (
        MIN_SEARCHED_UNITS <= n_units <= MAX_UNITS
        and partition_rules()[0] == "NORMALIZED_PHI"
    ):
        return "searched"
    return "tabulated" if n_units <= MAX_TABULATED_UNITS else "enumerated"


# ---- tabulated partitions ----


@cache(maxsize=MAX_TABULATED_UNITS)
def partition_table(n_units: int) -> NDArray[np.intp]:
    """Tabulate the partitions of a system.

    Parameters
    ----------
    n_units : int
        The number of units.

    Returns
    -------
    numpy.ndarray
        One row for each partition: the units from which each unit keeps its connection,
        as bitmasks. The first row is the total partition, which severs every
        connection. The others follow in the order of
        :func:`pyphi.partition.directed_set_partitions`.
    """
    rows = [np.zeros((1, n_units), dtype=np.intp)]
    for blocks in combinatorics.set_partitions(range(n_units), nontrivial=True):
        part_of = np.empty(n_units, dtype=np.intp)
        for number, block in enumerate(blocks):
            part_of[block] = number
        parts = np.array([sum(1 << unit for unit in block) for block in blocks])
        directions = _part_directions(len(blocks))
        # The units whose outputs are not severed.
        sources = np.where(directions == Direction.CAUSE, parts, 0).sum(axis=1)
        keeps_inputs = directions == Direction.EFFECT
        kept = np.where(keeps_inputs, sources[:, None] | parts, parts)
        rows.append(kept[:, part_of])
    table = np.concatenate(rows)
    table.setflags(write=False)
    return table


# ---- the minimum partition of a system ----


@dataclass(frozen=True)
class SpecifiedSystem:
    """A system with its specified cause state, effect state or both.

    A partition is given by the units from which each unit keeps its connection, as
    bitmasks.
    """

    system: Any
    states: Mapping[Direction, tuple[int, ...]]

    def place(self, kept: Sequence[int]) -> tuple[Any, ...]:
        """Return a key that orders partitions as the enumeration does.

        The total partition comes first. The others are in the order of
        :func:`pyphi.partition.directed_set_partitions`.
        """
        if not any(kept):
            return (), ()
        # Units in the same part keep the same units, and units in different parts don't.
        order, blocks = combinatorics._set_partition_order(kept)
        parts = [sum(1 << unit for unit in block) for block in blocks]
        # What a part keeps from others is the same for every part that keeps its inputs.
        others = [
            kept[block[0]] ^ part for block, part in zip(blocks, parts, strict=True)
        ]
        sources = max(others)
        directions = tuple(
            Direction.EFFECT
            if other
            else Direction.CAUSE
            if part & sources or not sources
            else Direction.BIDIRECTIONAL
            for part, other in zip(parts, others, strict=True)
        )
        return order, directions

    def partition(self, kept: Sequence[int]) -> EdgeCut:
        """Return the partition."""
        units, labels = tuple(self.system.unit_indices), self.system.unit_labels
        if not any(kept):
            return TotalCut(units, unit_labels=labels)
        _, blocks = combinatorics._set_partition_order(kept)
        sources = np.arange(len(units))[:, None]
        severed = 1 - (np.array(kept) >> sources & 1)
        return DirectedSetPartition(
            units, severed, set_partition=blocks, unit_labels=labels
        )


def selectivities(
    system: Any, states: Mapping[Direction, tuple[int, ...]]
) -> dict[Direction, float]:
    """Return the probability of each specified state in the cause or effect repertoire.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    states : Mapping[Direction, tuple[int, ...]]
        The specified cause state, effect state or both.
    """
    units = tuple(system.unit_indices)
    return {
        direction: float(ra.repertoire(system, direction, units, units).squeeze()[state])
        for direction, state in states.items()
    }


def storage_error(system: Any, states: Mapping[Direction, tuple[int, ...]]) -> float:
    """Return how much storing the probabilities can change normalized φ.

    The parameters are those of :func:`selectivities`.
    """
    units = tuple(system.unit_indices)
    return max(
        TargetFactors(system, direction, units, units, states[direction]).storage_error(
            selectivity
        )
        for direction, selectivity in selectivities(system, states).items()
    )


def minimum_partition(
    system: Any, states: Mapping[Direction, tuple[int, ...]]
) -> MinimumPartition | None:
    """Find the minimum partition of a system for given specified states.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`solver` names one of the methods of this module.
    states : Mapping[Direction, tuple[int, ...]]
        The specified cause state, effect state or both.

    Returns
    -------
    MinimumPartition or None
        ``None`` if too many partitions tie. The caller then runs the general search.
    """
    units = tuple(system.unit_indices)
    sizes = system.substrate.factored_tpm.alphabet_sizes
    selectivity = selectivities(system, states)
    values = PartitionPhi(
        [
            phi_terms(system, direction, units, units, state, selectivity[direction])
            for direction, state in states.items()
        ],
        severed_weight(tuple(int(sizes[unit]) for unit in units)),
    )
    of = SpecifiedSystem(system, states)
    criterion = system_criterion(system, states, values.storage_error)
    iit = config.formalism.iit
    # The only partition of a single unit is the total one.
    include_total = len(units) == 1 or iit.system_partition_include_total
    if _solver(len(units)) == "tabulated":
        table = partition_table(len(units))[0 if include_total else 1 :]
        return MinimumPartition.of_table(
            of, values, table, criterion, stop=iit.shortcircuit_sia
        )
    partitions = SystemPartitions(len(units), include_total=include_total)
    rows = _searched(partitions, values, criterion.rules)
    return None if rows is None else MinimumPartition(of, values, rows, criterion)


def _searched(
    partitions: SystemPartitions, values: PartitionPhi, rules: tuple[Rule, ...]
) -> NDArray[np.intp] | None:
    """List the partitions up to the runner-up, or those that settle the result."""
    # If too many partitions tie to list them all, those with the largest φ are enough to
    # know the minimum partition. There is no runner-up then.
    for largest in (False, True) if prefers_largest_phi(rules) else (False,):
        try:
            rows, _ = minimum_partitions(
                partitions,
                values,
                floor=0.0 if config.formalism.iit.shortcircuit_sia else None,
                lowest="SIGNED_NORMALIZED_PHI" in rules,
                largest=largest,
            )
        except TooManyPartitions:
            continue
        return rows
    return None


__all__ = [
    "MAX_TABULATED_UNITS",
    "MAX_UNITS",
    "MIN_SEARCHED_UNITS",
    "SpecifiedSystem",
    "minimum_partition",
    "partition_rules",
    "partition_table",
    "selectivities",
    "solver",
    "storage_error",
]
