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

The partitions that are found are then evaluated in the same way as in the general
search. The analysis that is returned has the values of that evaluation, and a
disagreement with the tables would be noticed.

If φ is zero over some partition, the mechanism is reducible over the purview, and any
such partition shows it. Which one is returned depends on the method: the first of the
enumeration for a small pair, and the first that the search finds for a larger one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism._queries import evaluate_partition
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import _joint_assignments
from pyphi.partition import _k_partition_key
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types

from . import _dependence
from . import _kernels
from ._phi_terms import PartitionPhi
from ._ranking import PARTITION_RULES
from ._ranking import MinimumPartition
from ._ranking import Ranking
from ._ranking import prefers_largest_phi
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

_NO_EFFECT = frozenset({"PURVIEW_SIZE", "NEGATIVE_PURVIEW_SIZE"})
"""Rules for ties that decide nothing here: every partition has the same purview."""

type _Parts = tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


class BelowCutoff(Exception):
    """φ over the minimum partition is shown not to exceed the cutoff."""


# ---- when the module applies ----


def partition_rules() -> tuple[str, ...]:
    """Return the configured rules for ties between partitions that can decide one."""
    strategy = config.formalism.iit.mip_tie_resolution
    rules = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    return tuple(rule for rule in rules if rule not in _NO_EFFECT)


def _configuration_is_reproduced(mechanism_measure: Any) -> bool:
    """Whether the tables give what the configuration asks for."""
    iit = config.formalism.iit
    return (
        iit.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        and partition_types["JOINT_PARTITION_ALL"] is all_joint_partitions
        and mechanism_measure is generalized_intrinsic_difference
        and iit.distinction_phi_normalization == "NUM_CONNECTIONS_CUT"
        and PARTITION_RULES.issuperset(partition_rules())
    )


def config_uses_fast_mechanism_kernel() -> bool:
    """Whether the active configuration allows this module to be used.

    Lets :mod:`pyphi.cost` and :mod:`pyphi.campaign.shards` estimate the work without
    constructing a system.
    """
    iit = config.formalism.iit
    return (
        iit.version.startswith("IIT_4_0")
        and _kernels.enabled()
        and _configuration_is_reproduced(
            _kernels.partition_measure(iit.mechanism_phi_measure)
        )
    )


def solver(n_mechanism: int, n_purview: int, direction: Direction | None = None) -> str:
    """Name the method that finds the minimum partition of a pair.

    Whether the configuration and the system allow it is not checked here.

    Parameters
    ----------
    n_mechanism, n_purview : int
        The number of units in the mechanism and in the purview.
    direction : Direction, optional
        Whether the pair is a cause or an effect. By default, the one with more sources
        is assumed.

    Returns
    -------
    str
        ``"tabulated"``, ``"searched"``, or ``"enumerated"`` for the general search.
    """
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


def _is_ascending_within(units: Sequence[int], system: Any) -> bool:
    """Whether ``units`` is a nonempty ascending selection of system units."""
    return (
        bool(units)
        and list(units) == sorted(set(units))
        and set(units) <= set(system.unit_indices)
    )


def supports(system: Any, mechanism: Sequence[int], mechanism_measure: Any) -> bool:
    """Whether the tables give the results of the general search for a mechanism.

    They do for an unpartitioned system and a nonempty mechanism in ascending order, if
    all joint partitions are compared by the generalized intrinsic difference, normalized
    by the number of connections cut, and the rules for ties are built-in ones. Whether a
    purview is too large is up to :func:`solver`.
    """
    return (
        _kernels.enabled()
        and _configuration_is_reproduced(mechanism_measure)
        and _kernels.supports(system)
        and _is_ascending_within(mechanism, system)
    )


def applicable(
    system: Any,
    direction: Direction,
    mechanism: Sequence[int],
    purview: Sequence[int],
    mechanism_measure: Any,
) -> bool:
    """Whether this module gives the result of the general search for a pair.

    See :func:`supports` and :func:`solver`. The purview must be nonempty and in
    ascending order.
    """
    return (
        supports(system, mechanism, mechanism_measure)
        and _is_ascending_within(purview, system)
        and solver(len(mechanism), len(purview), direction) != "enumerated"
    )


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


@functools.lru_cache(maxsize=128)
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


_register_cache(
    _FunctoolsCacheAdapter("kernel.joint_partition_table", joint_partition_table)
)


# ---- the minimum partition of a pair ----


def _units(mask: int) -> tuple[int, ...]:
    """Return the positions of the units in a bitmask, in ascending order."""
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)


@dataclass(frozen=True)
class Pair:
    """A mechanism and a purview in one direction, with the purview's specified state."""

    system: Any
    direction: Direction
    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    state: tuple[int, ...]

    def parts(self, kept: Sequence[int]) -> tuple[Hashable, _Parts]:
        """Return a partition's place in the enumeration, and its parts.

        Parameters
        ----------
        kept : Sequence[int]
            The sources that each target keeps, as bitmasks.

        Returns
        -------
        tuple
            A key that orders partitions as :func:`pyphi.partition.all_joint_partitions`
            does, and the units of the mechanism and of the purview in each part.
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
        arrangement = tuple(map(_units, assigned))
        nonempty = tuple(sorted(filter(None, arrangement)))
        place = (
            order,
            len(nonempty),
            _k_partition_key(nonempty, n_purview),
            arrangement,
        )
        parts = tuple(
            (
                tuple(self.mechanism[i] for i in block),
                tuple(self.purview[j] for j in assigned_units),
            )
            for block, assigned_units in zip((*blocks, ()), arrangement, strict=True)
        )
        return place, parts

    def partition(self, parts: _Parts) -> JointPartition:
        """Return the partition with the given parts."""
        labels = self.system.unit_labels
        return JointPartition(
            *(Part(*part, unit_labels=labels) for part in parts), unit_labels=labels
        )

    def canonical_key(self) -> Callable[[Any], Any]:
        """Return the key by which ``PARTITION_LEX`` orders partitions."""
        from pyphi.automorphism import canonical_partition_key_fn

        return canonical_partition_key_fn(
            self.system,
            mechanism=self.mechanism,
            purview=self.purview,
            specified_state=self.state,
        )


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
        A pair for which :func:`applicable` holds.
    state : tuple[int, ...]
        The specified state of the purview.
    selectivity : float
        The probability of that state in the cause or effect repertoire.
    phi_cutoff : float, optional
        The φ below which the result is of no interest.

    Returns
    -------
    MinimumPartition or None
        ``None`` if a probability is too small for a float to hold in full, or if too
        many partitions tie. The caller then runs the general search.

    Raises
    ------
    BelowCutoff
        If the search finds that φ doesn't exceed a positive ``phi_cutoff``.
    """
    terms = _kernels.phi_terms(system, direction, mechanism, purview, state, selectivity)
    if terms is None:
        return None
    sources, _ = direction.order(mechanism, purview)
    sizes = tuple(
        int(system.substrate.factored_tpm.alphabet_sizes[unit]) for unit in sources
    )
    values = PartitionPhi([terms], _kernels.severed_weight(sizes))
    rules = partition_rules()
    n_mechanism, n_purview = len(mechanism), len(purview)
    if solver(n_mechanism, n_purview, direction) == "tabulated":
        table = joint_partition_table(n_mechanism, n_purview)
        binary = all(size == 2 for size in sizes)
        ranking = Ranking.of_table(
            values,
            table.kept(direction),
            table.n_severed if binary else None,
            stop=bool(config.formalism.iit.shortcircuit_sia),
        )
    else:
        found = _searched(values, len(terms.table), direction, rules, phi_cutoff)
        if found is None:
            return None
        ranking = found
    pair = Pair(system, direction, mechanism, purview, state)
    return MinimumPartition(pair, ranking, rules)


def _searched(
    values: PartitionPhi,
    n_targets: int,
    direction: Direction,
    rules: tuple[str, ...],
    phi_cutoff: float,
) -> Ranking | None:
    """Rank the partitions up to the runner-up, or those that settle the result."""
    n_sources = len(values.weight).bit_length() - 1
    partitions = MechanismPartitions(
        n_targets, n_sources, cause=direction == Direction.CAUSE
    )
    # φ over the minimum partition is at most its normalized φ times the largest maximum.
    floor: float | None = phi_cutoff / (n_targets * float(values.weight[0]))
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
    return Ranking(values, rows)


# ---- the analysis of the minimum partition ----


def analysis(
    minimum: MinimumPartition,
    specified_state: Any,
    repertoire: Any,
    mechanism_measure: Any,
) -> Any | None:
    """Evaluate the minimum partition and its ties in full, and check them.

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
    RepertoireIrreducibilityAnalysis or None
        The analysis, or ``None``, with a ``RuntimeWarning``, if φ differs from the value
        that was found from the tables.
    """
    pair = minimum.of
    assert isinstance(pair, Pair)

    def evaluate(partition: JointPartition) -> Any:
        return evaluate_partition(
            pair.system,
            pair.direction,
            pair.mechanism,
            pair.purview,
            partition,
            repertoire=repertoire,
            state=specified_state,
            mechanism_measure=mechanism_measure,
        )

    ties = minimum.evaluated(evaluate)
    if ties is None:
        return None
    for tie in ties:
        tie.set_partition_ties(ties, minimum.margin)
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

    The counterpart of :func:`pyphi.formalism._queries.find_mip_by_enumeration` for a
    pair for which :func:`applicable` holds.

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
        general search (see :func:`minimum_partition` and :func:`analysis`).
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
