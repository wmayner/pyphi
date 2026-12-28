"""Exact search for the minimum partition of a mechanism over a purview.

For a given specified state, the minimum partition is the disintegrating partition of
the mechanism and the purview (Albantakis et al. 2023, Eq. 38) with the least normalized
φ (Eq. 43). The general search in :mod:`pyphi.formalism._queries` evaluates the
partitions one at a time, each on a partitioned system. This module finds the same φ from
tables of probabilities, for a pair of any size up to :data:`MAX_SOURCES`:

- The partitions of a small pair are all evaluated together, from a table of the
  partitions (:func:`joint_partition_table`).
- For a larger pair, :mod:`pyphi.formalism.iit4._search` finds the minimum without
  evaluating most of them.

Here the *sources* of a pair are the units at the earlier end of its connections, which
are the mechanism for effects and the purview for causes. The *targets* are the units at
the later end.

The analysis that is returned is built as in the general search, with the φ that was
found here.

If φ is zero over some partition, the mechanism is reducible over the purview, and any
such partition shows it. Which one is returned depends on the method: the first of the
enumeration for a small pair, and the first that the search finds for a larger one.
"""

from __future__ import annotations

import functools
from collections.abc import Hashable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi import resolve_ties
from pyphi.cache import cache
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism._queries import evaluate_partition
from pyphi.formalism._ranking import Rule
from pyphi.formalism._ranking import mechanism_criterion
from pyphi.formalism._ranking import tie_width
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import _joint_assignments
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types

from . import _dependence
from . import _tables
from ._minimum import PARTITION_RULES
from ._minimum import MinimumPartition
from ._minimum import prefers_largest_phi
from ._phi_terms import PartitionPhi
from ._phi_terms import phi_terms
from ._phi_terms import severed_weight
from ._search import MechanismPartitions
from ._search import TooManyPartitions
from ._search import minimum_partitions

MAX_TABULATED_ENTRIES = 100_000
"""Largest table of partitions, in partitions times targets, for a pair that can be
searched too. The search takes about as long at this size.

Four mechanism units over five purview units have 9,195 partitions, and five over five
have 48,001."""

MAX_TABULATED_PARTITIONS = 50_000
"""Largest number of partitions to tabulate if the pair can't be searched."""

MAX_SOURCES = 16
"""Largest number of sources in a search, which needs a number for every set of them."""


class BelowCutoff(Exception):
    """φ over the minimum partition is shown not to exceed the cutoff."""


# ---- when the module applies ----


def partition_rules() -> tuple[str, ...]:
    """Return the configured rules for ties between partitions."""
    return resolve_ties.rules(config.formalism.iit.mip_tie_resolution)


def applies(measure: Any = None) -> bool:
    """Whether the configuration allows this module to be used.

    It does if all joint partitions are compared by the generalized intrinsic difference,
    normalized by the number of connections cut, and the rules for ties are built-in ones
    about φ or the partition.

    Parameters
    ----------
    measure : callable, optional
        The measure of φ. By default, the configured one.
    """
    iit = config.formalism.iit
    if not _tables.enabled():
        return False
    if measure is None:
        measure = resolve_mechanism_measure(iit.mechanism_phi_measure)
    return (
        iit.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        and partition_types["JOINT_PARTITION_ALL"] is all_joint_partitions
        and measure is generalized_intrinsic_difference
        and iit.distinction_phi_normalization == "NUM_CONNECTIONS_CUT"
        and PARTITION_RULES.issuperset(partition_rules())
    )


def solver(
    n_mechanism: int,
    n_purview: int,
    direction: Direction | None = None,
    measure: Any = None,
) -> str:
    """Name the method that finds the minimum partition of a pair.

    Parameters
    ----------
    n_mechanism, n_purview : int
        The number of units in the mechanism and in the purview.
    direction : Direction, optional
        Whether the pair is a cause or an effect. By default, the one with more sources
        is assumed.
    measure : callable, optional
        The measure of φ. By default, the configured one.

    Returns
    -------
    str
        ``"tabulated"``, ``"searched"``, or ``"enumerated"`` for the general search.
    """
    if not applies(measure):
        return "enumerated"
    return _solver(n_mechanism, n_purview, direction)


def _solver(n_mechanism: int, n_purview: int, direction: Direction | None) -> str:
    """Name the method for a pair, given that this module applies."""
    if direction is None:
        n_targets, n_sources = sorted((n_mechanism, n_purview))
    else:
        n_sources, n_targets = direction.order(n_mechanism, n_purview)
    count = combinatorics.joint_partition_count(n_mechanism, n_purview)
    if n_sources <= MAX_SOURCES and partition_rules()[:1] in (
        ("NORMALIZED_PHI",),
        ("SIGNED_NORMALIZED_PHI",),
    ):
        return "tabulated" if count * n_targets <= MAX_TABULATED_ENTRIES else "searched"
    return "tabulated" if count <= MAX_TABULATED_PARTITIONS else "enumerated"


# ---- tabulated partitions ----


@dataclass(frozen=True)
class JointPartitionTable:
    """Every partition of a mechanism and a purview with given numbers of units.

    The rows are in the order of :func:`pyphi.partition.all_joint_partitions`. A set of
    units is a bitmask, in which bit i stands for the i-th unit of the mechanism or of
    the purview.

    Attributes
    ----------
    mechanism_of : numpy.ndarray
        For each partition and purview unit, the mechanism units in the same part.
    purview_of : numpy.ndarray
        For each partition and mechanism unit, the purview units in the same part.
    n_severed : numpy.ndarray
        The number of connections that each partition severs.
    """

    mechanism_of: NDArray[np.intp]
    purview_of: NDArray[np.intp]
    n_severed: NDArray[np.float64]

    def kept(self, direction: Direction) -> NDArray[np.intp]:
        """Return the sources that each target keeps, one row for each partition."""
        return self.purview_of if direction == Direction.CAUSE else self.mechanism_of


@cache(maxsize=128)
def joint_partition_table(n_mechanism: int, n_purview: int) -> JointPartitionTable:
    """Tabulate the partitions of a mechanism and a purview of the given sizes."""

    @functools.cache
    def purview_parts(n_blocks: int) -> NDArray[np.intp]:
        """Tabulate the ways to assign the purview to the blocks of a mechanism."""
        assignments = _joint_assignments(tuple(range(n_purview)), n_blocks)
        return np.array(
            [[sum(1 << unit for unit in part) for part in row] for row in assignments],
            dtype=np.intp,
        )

    # The first partition severs the mechanism from its whole purview.
    rows = [np.zeros((1, n_mechanism), dtype=np.intp)]
    for blocks in combinatorics.set_partitions(
        range(n_mechanism), nontrivial=True, max_blocks=n_purview + 1
    ):
        block_of = [0] * n_mechanism
        for number, block in enumerate(blocks):
            for unit in block:
                block_of[unit] = number
        rows.append(purview_parts(len(blocks))[:, block_of])
    purview_of = np.concatenate(rows)
    # A purview unit keeps the mechanism units that keep it.
    mechanism_bits = 1 << np.arange(n_mechanism, dtype=np.intp)
    mechanism_of = np.stack(
        [(purview_of >> unit & 1) @ mechanism_bits for unit in range(n_purview)], axis=1
    )
    n_kept = np.bitwise_count(purview_of).sum(axis=1, dtype=np.int64)
    n_severed = (n_mechanism * n_purview - n_kept).astype(np.float64)
    for array in (mechanism_of, purview_of, n_severed):
        array.setflags(write=False)
    return JointPartitionTable(mechanism_of, purview_of, n_severed)


# ---- the minimum partition of a pair ----


def _units(mask: int) -> tuple[int, ...]:
    """Return the positions of the units in a bitmask, in ascending order."""
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)


@dataclass(frozen=True)
class Pair:
    """A mechanism and a purview in one direction, with the purview's specified state.

    A partition is given by the sources that each target keeps, as bitmasks.
    """

    system: Any
    direction: Direction
    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    state: tuple[int, ...]

    def _parts(
        self, kept: Sequence[int]
    ) -> tuple[Any, tuple[Any, ...], tuple[Any, ...]]:
        """Return the parts of a partition.

        Returns
        -------
        order : object
            Orders the ways to divide the mechanism.
        mechanism, purview : tuple[tuple[int, ...], ...]
            The positions of the units in each part.
        """
        n_mechanism, n_purview = len(self.mechanism), len(self.purview)
        if self.direction == Direction.EFFECT:
            kept = [
                sum(1 << j for j, mask in enumerate(kept) if mask >> i & 1)
                for i in range(n_mechanism)
            ]
        # Mechanism units in the same part have the same purview units.
        order, blocks = combinatorics._set_partition_order(kept)
        assigned = [kept[block[0]] for block in blocks]
        # The mechanism's parts take no purview unit twice, and the rest are alone.
        assigned.append((1 << n_purview) - 1 - sum(assigned))
        return order, (*blocks, ()), tuple(map(_units, assigned))

    def place(self, kept: Sequence[int]) -> tuple[Any, ...]:
        """Return a key that orders partitions as the enumeration does.

        That is the order of :func:`pyphi.partition.all_joint_partitions`.
        """
        order, _, assigned = self._parts(kept)
        nonempty = tuple(sorted(filter(None, assigned)))
        part_of = {unit: i for i, part in enumerate(nonempty) for unit in part}
        key, _ = combinatorics._set_partition_order(
            [part_of[unit] for unit in range(len(self.purview))]
        )
        return order, len(nonempty), key, assigned

    def partition(self, kept: Sequence[int]) -> JointPartition:
        """Return the partition."""
        _, blocks, assigned = self._parts(kept)
        labels = self.system.unit_labels
        parts = (
            Part(
                tuple(self.mechanism[i] for i in block),
                tuple(self.purview[j] for j in units),
                unit_labels=labels,
            )
            for block, units in zip(blocks, assigned, strict=True)
        )
        return JointPartition(*parts, unit_labels=labels)


def minimum_partition(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
    selectivity: float,
    *,
    phi_cutoff: float = 0.0,
) -> MinimumPartition | None:
    """Find the minimum partition of a pair for one specified state.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        A mechanism and a purview for which :func:`solver` names one of the methods of
        this module.
    state : tuple[int, ...]
        The specified state of the purview.
    selectivity : float
        The probability of that state in the cause or effect repertoire.
    phi_cutoff : float, optional
        The φ below which the result is of no interest.

    Returns
    -------
    MinimumPartition or None
        ``None`` if too many partitions tie. The caller then runs the general search.

    Raises
    ------
    BelowCutoff
        If the search finds that φ doesn't exceed a positive ``phi_cutoff``.
    """
    pair = Pair(system, direction, mechanism, purview, state)
    sizes = [int(size) for size in system.substrate.tpm.alphabet_sizes]
    sources, targets = direction.order(mechanism, purview)
    sizes = tuple(sizes[unit] for unit in sources)
    values = PartitionPhi(
        [phi_terms(system, direction, mechanism, purview, state, selectivity)],
        severed_weight(sizes),
    )
    criterion = mechanism_criterion(
        system, mechanism, purview, state, values.storage_error
    )
    if _solver(len(mechanism), len(purview), direction) == "tabulated":
        table = joint_partition_table(len(mechanism), len(purview))
        return MinimumPartition.of_table(
            pair,
            values,
            table.kept(direction),
            criterion,
            table.n_severed if set(sizes) == {2} else None,
            stop=config.formalism.iit.shortcircuit_sia,
        )
    rows = _searched(values, direction, len(targets), criterion.rules, phi_cutoff)
    return None if rows is None else MinimumPartition(pair, values, rows, criterion)


def _searched(
    values: PartitionPhi,
    direction: Direction,
    n_targets: int,
    rules: tuple[Rule, ...],
    phi_cutoff: float,
) -> NDArray[np.intp] | None:
    """List the partitions up to the runner-up, or those that settle the result."""
    n_sources = len(values.weight).bit_length() - 1
    partitions = MechanismPartitions(
        n_targets, n_sources, cause=direction == Direction.CAUSE
    )
    # φ is at most its normalized value times the largest maximum. The chosen partition
    # can tie with one whose normalized φ is lower.
    most = phi_cutoff / (n_targets * float(values.weight[0]))
    floor: float | None = most - tie_width(most, values.storage_error)
    if not floor and not config.formalism.iit.shortcircuit_sia:
        floor = None
    try:
        rows, complete = minimum_partitions(
            partitions,
            values,
            floor=floor,
            lowest="SIGNED_NORMALIZED_PHI" in rules,
            largest=prefers_largest_phi(rules),
        )
    except TooManyPartitions:
        return None
    if floor and not complete and len(rows) == 1:
        raise BelowCutoff
    return rows


# ---- the analysis of the minimum partition ----


def analysis(
    minimum: MinimumPartition,
    specified_state: Any,
    repertoire: Any,
    mechanism_measure: Any,
) -> Any:
    """Return the full analysis of the minimum partition, with its ties.

    Parameters
    ----------
    minimum : MinimumPartition
        The minimum partition.
    specified_state : StateSpecification
        The specified state for which it was found.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.
    mechanism_measure : callable
        The measure of the difference that a partition makes.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis.
    """
    pair = minimum.of
    assert isinstance(pair, Pair)
    ties = tuple(
        evaluate_partition(
            pair.system,
            pair.direction,
            pair.mechanism,
            pair.purview,
            partition,
            repertoire=repertoire,
            state=specified_state,
            mechanism_measure=mechanism_measure,
            signed_phi=phi,
        )
        for partition, (phi,) in minimum.ties
    )
    margin = minimum.margin
    for tie in ties:
        tie.set_partition_ties(ties, margin)
    return ties[0]


def find_mip(
    system: Any,
    specified_state: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    mechanism_measure: Any,
    *,
    known: dict[Hashable, MinimumPartition | None] | None = None,
) -> Any | None:
    """Find the minimum partition for one specified state, and evaluate it.

    This gives the result of :func:`pyphi.formalism._queries.find_mip_by_enumeration`
    without evaluating every partition.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    specified_state : StateSpecification
        The specified state of the purview.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.
    mechanism_measure : callable
        The measure of the difference that a partition makes.
    known : dict, optional
        The minimum partitions found for other specified states of the same purview.
        States that differ only in units that make no difference share one, and what is
        found is added.

    Returns
    -------
    RepertoireIrreducibilityAnalysis or None
        The analysis of the minimum partition, or ``None`` if the caller has to run the
        general search (see :func:`minimum_partition`).
    """
    state = tuple(specified_state.state)
    selectivity = float(np.asarray(repertoire).squeeze()[state])
    key: Hashable = None
    if known is None:
        known = {}
    else:
        (linked,) = _dependence.linked_positions(system, direction, mechanism, [purview])
        key = selectivity, tuple(state[i] for i in linked)
    if key not in known:
        known[key] = minimum_partition(
            system, direction, mechanism, purview, state, selectivity
        )
    minimum = known[key]
    if minimum is None:
        return None
    return analysis(minimum, specified_state, repertoire, mechanism_measure)
