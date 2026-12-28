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

The caller, :func:`pyphi.formalism.iit4.sia`, evaluates the partitions that are found in
the same way as in the general search. If φ is zero over some partition, the system is
reducible, and any such partition shows it. Which one is returned depends on the method:
the first of the enumeration for a small system, and the first that the search finds for
a larger one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut
from pyphi.partition import _part_directions
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

from . import _kernels
from ._phi_terms import PartitionPhi
from ._ranking import PARTITION_RULES
from ._ranking import MinimumPartition
from ._ranking import Ranking
from ._ranking import prefers_largest_phi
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

type _Parts = tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]


# ---- when the module applies ----


def partition_rules() -> tuple[str, ...]:
    """Return the configured rules for ties between partitions."""
    strategy = config.formalism.iit.sia_tie_resolution
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def _configuration_is_reproduced(partition_scheme: str, partition_measure: Any) -> bool:
    """Whether the tables give what the configuration asks for."""
    return (
        partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types[partition_scheme] is directed_set_partitions
        and partition_measure is generalized_intrinsic_difference
        and PARTITION_RULES.issuperset(partition_rules())
    )


def config_uses_fast_system_kernel() -> bool:
    """Whether the active configuration allows this module to be used.

    Lets :mod:`pyphi.cost` estimate the work without constructing a system.
    """
    iit = config.formalism.iit
    return (
        iit.version.startswith("IIT_4_0")
        and _kernels.enabled()
        and _configuration_is_reproduced(
            iit.system_partition_scheme,
            _kernels.partition_measure(iit.system_phi_measure),
        )
    )


def solver(n_units: int) -> str:
    """Name the method that finds the minimum partition of a system.

    Whether the configuration and the system allow it is not checked here.

    Parameters
    ----------
    n_units : int
        The number of units.

    Returns
    -------
    str
        ``"tabulated"``, ``"searched"``, or ``"enumerated"`` for the general search.
    """
    if (
        MIN_SEARCHED_UNITS <= n_units <= MAX_UNITS
        and partition_rules()[0] == "NORMALIZED_PHI"
    ):
        return "searched"
    return "tabulated" if n_units <= MAX_TABULATED_UNITS else "enumerated"


def applicable(system: Any, partition_scheme: str, system_measure: Any) -> bool:
    """Whether this module gives the result of the general search for a system.

    It does for an unpartitioned system that is small enough (:func:`solver`), if the
    directed set partitions are compared by the generalized intrinsic difference and the
    rules for ties are built-in ones.
    """
    partition_measure = getattr(system_measure, "partition_measure", None)
    return (
        _kernels.enabled()
        and _configuration_is_reproduced(
            partition_scheme, partition_measure or system_measure
        )
        and _kernels.supports(system)
        and solver(len(system.unit_indices)) != "enumerated"
    )


# ---- tabulated partitions ----


@functools.lru_cache(maxsize=MAX_TABULATED_UNITS)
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


_register_cache(_FunctoolsCacheAdapter("kernel.system_partition_table", partition_table))


# ---- the minimum partition of a system ----


@dataclass(frozen=True)
class SpecifiedSystem:
    """A system with its specified cause state, effect state or both."""

    system: Any
    states: Mapping[Direction, tuple[int, ...]]

    def parts(self, kept: Sequence[int]) -> tuple[Hashable, _Parts]:
        """Return a partition's place in the enumeration, and its parts.

        Parameters
        ----------
        kept : Sequence[int]
            The units from which each unit keeps its connection, as bitmasks.

        Returns
        -------
        tuple
            A key that orders partitions as
            :func:`pyphi.partition.directed_set_partitions` does, and the partition:
            the positions of the units in each part, and ``kept``. The total partition
            comes first and has no parts.
        """
        if not any(kept):
            return ((), ()), ((), tuple(kept))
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
        return (order, directions), (blocks, tuple(kept))

    def partition(self, parts: _Parts) -> EdgeCut:
        """Return the partition with the given parts."""
        blocks, kept = parts
        units, labels = tuple(self.system.unit_indices), self.system.unit_labels
        if not blocks:
            return TotalCut(units, unit_labels=labels)
        sources = np.arange(len(units))[:, None]
        severed = 1 - (np.array(kept) >> sources & 1)
        return DirectedSetPartition(
            units, severed, set_partition=blocks, unit_labels=labels
        )

    def canonical_key(self) -> Callable[[Any], Any]:
        """Return the key by which ``PARTITION_LEX`` orders partitions."""
        from pyphi.automorphism import canonical_partition_key_fn

        cause, effect = (self.states.get(direction) for direction in Direction.both())
        return canonical_partition_key_fn(self.system, state_pair=(cause, effect))


def minimum_partition(
    system: Any, states: Mapping[Direction, tuple[int, ...]]
) -> MinimumPartition | None:
    """Find the minimum partition of a system for given specified states.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`applicable` holds.
    states : Mapping[Direction, tuple[int, ...]]
        The specified cause state, effect state or both.

    Returns
    -------
    MinimumPartition or None
        ``None`` if a probability is too small for a float to hold in full, or if too
        many partitions tie. The caller then runs the general search.
    """
    units = tuple(system.unit_indices)
    alphabet_sizes = system.substrate.factored_tpm.alphabet_sizes
    large = len(alphabet_sizes) > ra.MAX_REPERTOIRE_SUBSTRATE_SIZE
    repertoire = ra.compact_repertoire if large else ra.repertoire
    directions = []
    for direction, state in states.items():
        probabilities = repertoire(system, direction, units, units).squeeze()
        terms = _kernels.phi_terms(
            system, direction, units, units, state, float(probabilities[state])
        )
        if terms is None:
            return None
        directions.append(terms)
    sizes = tuple(int(alphabet_sizes[unit]) for unit in units)
    values = PartitionPhi(directions, _kernels.severed_weight(sizes))
    ranking = _ranked(values, len(units))
    if ranking is None:
        return None
    return MinimumPartition(SpecifiedSystem(system, states), ranking, partition_rules())


def _ranked(values: PartitionPhi, n_units: int) -> Ranking | None:
    """Rank all the partitions, or those that settle the result."""
    iit = config.formalism.iit
    stop = bool(iit.shortcircuit_sia)
    # The only partition of a single unit is the total one.
    include_total = n_units == 1 or bool(iit.system_partition_include_total)
    if solver(n_units) == "tabulated":
        table = partition_table(n_units)
        return Ranking.of_table(values, table[0 if include_total else 1 :], stop=stop)
    partitions = SystemPartitions(n_units, include_total=include_total)
    rules = partition_rules()
    # If too many partitions tie to list them all, there is no runner-up. The minimum
    # partition is still known if it is the one that severs the most connections.
    for largest in (False, True) if prefers_largest_phi(rules) else (False,):
        try:
            rows, _ = minimum_partitions(
                partitions,
                values,
                floor=0.0 if stop else None,
                lowest="SIGNED_NORMALIZED_PHI" in rules,
                largest=largest,
            )
        except TooManyPartitions:
            continue
        return Ranking(values, rows)
    return None


__all__ = [
    "MAX_TABULATED_UNITS",
    "MAX_UNITS",
    "MIN_SEARCHED_UNITS",
    "SpecifiedSystem",
    "applicable",
    "config_uses_fast_system_kernel",
    "minimum_partition",
    "partition_rules",
    "partition_table",
    "solver",
]
