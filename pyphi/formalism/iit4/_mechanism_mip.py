"""Exact search for the minimum partition of a mechanism over a purview.

A disintegrating partition θ of a mechanism M and purview Z (Albantakis et
al. 2023, Eq. 38) is a set of parts, each a subset of M paired with a subset
of Z. Its partitioned probability is the product of the parts' forward
probabilities (Eq. 39), and each part's probability is in turn a product over
units:

- for effects, over the purview units of the part, each given the part's
  mechanism units alone, and
- for causes, over the mechanism units of the part, each given the part's
  purview units alone.

So the partitioned effect probability depends on the partition only through,
for each purview unit, the set of mechanism units that share its part; and
the partitioned cause probability only through, for each mechanism unit, the
set of purview units that share its part. Every probability can therefore be
read from the per-unit factor tables of :mod:`pyphi.formalism.iit4._kernels`,
without building a repertoire for each part of each partition.

Two searches use this. A pair with at most :data:`SEARCH_ABOVE_PARTITIONS`
partitions has all of them tabulated, in the order of
:func:`pyphi.partition.all_joint_partitions`, and every one evaluated. A
larger pair is searched by :mod:`pyphi.formalism.iit4._separable_mip`, which
finds the partitions that can be selected without visiting the rest; where
that search cannot decide, a pair with at most
:data:`MAX_TABULATED_PARTITIONS` partitions is tabulated after all. Both
select as the general search does: they stop where the general search stops
and break ties as it does.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.cost import partition_sweep_count
from pyphi.direction import Direction
from pyphi.formalism.queries import evaluate_partition
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types

from . import _kernels
from . import _separable_mip
from ._kernels import MechanismFactors
from ._kernels import Selection

MAX_TABULATED_PARTITIONS = 50_000
"""Largest number of partitions of a mechanism and purview that is tabulated.

Five mechanism units over five purview units have 48,001 partitions; six
over six have 1,444,149."""

SEARCH_ABOVE_PARTITIONS = 10_000
"""Number of partitions above which a pair is searched before it is tabulated.

Tabulating a pair costs time in proportion to its number of partitions, once
for each pair of sizes; the search of
:mod:`pyphi.formalism.iit4._separable_mip` costs far less than that for a
pair of this size. Four mechanism units over five purview units have 9,195
partitions and are tabulated; five over five have 48,001 and are searched,
and tabulated only if the search cannot decide."""

_SUPPORTED_STRATEGIES = frozenset(
    {
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
        "PHI",
        "NEGATIVE_PHI",
        "PURVIEW_SIZE",
        "NEGATIVE_PURVIEW_SIZE",
        "PARTITION_LEX",
        "NONE",
    }
)
"""The ``mip_tie_resolution`` components that the search reproduces."""


def _strategy() -> tuple[str, ...]:
    strategy = config.formalism.iit.mip_tie_resolution
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def _may_tabulate(n_mechanism: int, n_purview: int) -> bool:
    return partition_sweep_count(n_mechanism, n_purview) <= MAX_TABULATED_PARTITIONS


def _may_search(n_mechanism: int, n_purview: int) -> bool:
    """Whether the search for large pairs reproduces a sweep of this pair.

    It gathers the partitions nearest the least normalized φ, which are the
    partitions a strategy can select only if it compares that first.
    """
    return (
        max(n_mechanism, n_purview) <= _separable_mip.MAX_UNITS
        and _strategy()[0] == "NORMALIZED_PHI"
    )


def _configuration_is_reproduced(mechanism_measure: Any) -> bool:
    """Whether the configured search is one the kernels reproduce."""
    iit = config.formalism.iit
    return (
        iit.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        and partition_types["JOINT_PARTITION_ALL"] is all_joint_partitions
        and mechanism_measure is generalized_intrinsic_difference
        and iit.distinction_phi_normalization == "NUM_CONNECTIONS_CUT"
        and set(_strategy()) <= _SUPPORTED_STRATEGIES
    )


def _is_ascending_within(units: Sequence[int], system: Any) -> bool:
    """Whether ``units`` is a non-empty ascending selection of system units."""
    return (
        bool(units)
        and list(units) == sorted(set(units))
        and set(units) <= set(system.node_indices)
    )


def applicable(
    system: Any,
    mechanism: Sequence[int],
    purview: Sequence[int],
    mechanism_measure: Any,
) -> bool:
    """Whether the search reproduces the general search for a pair.

    It does for a plain, unpartitioned system and a non-empty mechanism and
    purview given in ascending order, under the scheme of all joint
    partitions, when partitions are compared by the generalized intrinsic
    difference normalized by the number of connections cut, and when every
    component of ``mip_tie_resolution`` is a built-in strategy. A pair too
    large to tabulate must in addition have at most
    :data:`pyphi.formalism.iit4._separable_mip.MAX_UNITS` units on each
    side, and ``mip_tie_resolution`` must compare normalized φ first.
    Anything else is left to the general search.
    """
    return (
        _kernels.enabled()
        and _kernels.supports(system)
        and _configuration_is_reproduced(mechanism_measure)
        and _is_ascending_within(mechanism, system)
        and _is_ascending_within(purview, system)
        and (
            _may_tabulate(len(mechanism), len(purview))
            or _may_search(len(mechanism), len(purview))
        )
    )


# ---- tabulated partitions ----


@dataclass(frozen=True)
class JointPartitionTable:
    """Every partition of m mechanism units and z purview units.

    Units are named by position: mechanism unit ``a`` is the ``a``-th
    mechanism unit, purview unit ``j`` the ``j``-th purview unit.

    Attributes
    ----------
    mechanism_of : numpy.ndarray
        Shape ``(rows, z)``. Entry ``[r, j]`` is the set of mechanism units
        in the part of partition r that holds purview unit j, as a bitmask.
    purview_of : numpy.ndarray
        Shape ``(rows, m)``. Entry ``[r, a]`` is the set of purview units in
        the part of partition r that holds mechanism unit a, as a bitmask.
    blocks : tuple
        The distinct sequences of mechanism parts, each a tuple of tuples of
        mechanism units. A part may be empty.
    blocks_of : numpy.ndarray
        For each row, the index into ``blocks`` of its mechanism parts.
    part_of : numpy.ndarray
        Shape ``(rows, z)``. Entry ``[r, j]`` is the index of the part that
        holds purview unit j.
    """

    mechanism_of: NDArray[np.uint16]
    purview_of: NDArray[np.uint16]
    blocks: tuple[tuple[tuple[int, ...], ...], ...]
    blocks_of: NDArray[np.int32]
    part_of: NDArray[np.uint8]

    def __len__(self) -> int:
        return len(self.blocks_of)

    def partition(self, row: int) -> _separable_mip.PositionalPartition:
        """Return partition ``row`` as pairs of mechanism part and purview part.

        Equal to the partition that
        :func:`pyphi.partition.all_joint_partitions` yields at that
        position, part for part, with units named by position.
        """
        part_of = self.part_of[row]
        return tuple(
            (block, tuple(int(j) for j in np.flatnonzero(part_of == index)))
            for index, block in enumerate(self.blocks[self.blocks_of[row]])
        )


@functools.lru_cache(maxsize=128)
def joint_partition_table(n_mechanism: int, n_purview: int) -> JointPartitionTable:
    """Tabulate the partitions of a mechanism and purview of the given sizes.

    The rows follow :func:`pyphi.partition.all_joint_partitions`, which is
    called to produce them, so the table holds exactly the partitions of the
    general search, in its order.
    """
    mechanism = tuple(range(n_mechanism))
    purview = tuple(range(n_purview))
    mechanism_of: list[list[int]] = []
    purview_of: list[list[int]] = []
    part_of: list[list[int]] = []
    blocks: list[tuple[tuple[int, ...], ...]] = []
    blocks_of: list[int] = []
    for partition in all_joint_partitions(mechanism, purview):
        mechanism_parts = tuple(part.mechanism for part in partition)
        if not blocks or blocks[-1] != mechanism_parts:
            blocks.append(mechanism_parts)
        blocks_of.append(len(blocks) - 1)
        mechanism_row = [0] * n_purview
        purview_row = [0] * n_mechanism
        part_row = [0] * n_purview
        for index, part in enumerate(partition):
            mechanism_mask = sum(1 << a for a in part.mechanism)
            purview_mask = sum(1 << j for j in part.purview)
            for j in part.purview:
                mechanism_row[j] = mechanism_mask
                part_row[j] = index
            for a in part.mechanism:
                purview_row[a] = purview_mask
        mechanism_of.append(mechanism_row)
        purview_of.append(purview_row)
        part_of.append(part_row)
    table = JointPartitionTable(
        mechanism_of=np.array(mechanism_of, dtype=np.uint16).reshape(-1, n_purview),
        purview_of=np.array(purview_of, dtype=np.uint16).reshape(-1, n_mechanism),
        blocks=tuple(blocks),
        blocks_of=np.array(blocks_of, dtype=np.int32),
        part_of=np.array(part_of, dtype=np.uint8).reshape(-1, n_purview),
    )
    for array in (table.mechanism_of, table.purview_of, table.blocks_of, table.part_of):
        array.setflags(write=False)
    return table


# ---- selection ----


def mechanism_factors(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    repertoire: Any,
) -> MechanismFactors:
    """Gather what determines φ over every partition of a pair.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview, ascending.
    specified_state : tuple[int, ...]
        The specified state of the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview,
        whose value at the specified state is the selectivity.
    """
    all_sizes = system.substrate.factored_tpm.alphabet_sizes
    # The source of a connection is the unit at its earlier end: a mechanism
    # unit for effects, a purview unit for causes.
    sources = mechanism if direction == Direction.EFFECT else purview
    binary = all(size == 2 for size in all_sizes)
    return MechanismFactors(
        factors=_kernels.factor_tables(system).intact_factors(
            direction, mechanism, purview, specified_state
        ),
        selectivity=float(np.asarray(repertoire).squeeze()[specified_state]),
        probability=float(
            ra.forward_probability(
                system, direction, mechanism, purview, specified_state
            )
        ),
        source_sizes=None if binary else tuple(int(all_sizes[i]) for i in sources),
    )


def _select(
    values: MechanismFactors,
    shared: NDArray[np.integer],
    signed_phi: NDArray[np.float64],
    lex_key: Callable[[int], bytes],
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Apply ``mip_tie_resolution`` to evaluated partitions.

    Parameters
    ----------
    values : MechanismFactors
        The pair's factors.
    shared : numpy.ndarray
        One row of bitmasks per partition, in enumeration order.
    signed_phi : numpy.ndarray
        φ of each partition before the positive-part operator.
    lex_key : Callable[[int], bytes]
        The canonical key of a row's partition.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The rows that tie as the minimum partition, ascending, and every
        row's normalized φ before the positive-part operator.
    """
    signed_normalized = values.signed_normalized_phi(signed_phi, shared)
    phi = np.maximum(signed_phi, 0.0)
    normalized = np.maximum(signed_normalized, 0.0)

    def constant(rows: NDArray[np.intp]) -> list[int]:
        return [0] * len(rows)

    keys = {
        "NORMALIZED_PHI": lambda rows: normalized[rows],
        "NEGATIVE_NORMALIZED_PHI": lambda rows: -normalized[rows],
        "SIGNED_NORMALIZED_PHI": lambda rows: signed_normalized[rows],
        "PHI": lambda rows: phi[rows],
        "NEGATIVE_PHI": lambda rows: -phi[rows],
        # Every partition has the same purview.
        "PURVIEW_SIZE": constant,
        "NEGATIVE_PURVIEW_SIZE": constant,
        "PARTITION_LEX": lambda rows: [lex_key(int(row)) for row in rows],
    }
    ties = _kernels.resolve_rows(_strategy(), len(signed_phi), keys, minimize=True)
    return ties, signed_normalized


def find_minimum_partition(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    repertoire: Any,
) -> Selection | None:
    """Search the partitions of a mechanism and purview for the minimum.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        A pair for which :func:`applicable` holds.
    specified_state : tuple[int, ...]
        The specified state of the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.

    Returns
    -------
    Selection or None
        The selected partitions, as partition objects, or ``None`` if the
        search cannot decide, in which case the general search does: when a
        partitioned probability is too small to represent, and, for a pair
        too large to tabulate, when a probability is zero or more
        partitions tie than the search gathers.

    Notes
    -----
    Follows the general search step for step. Partitions are taken in
    enumeration order; with ``shortcircuit_sia`` the search stops at the
    first whose φ is zero. The minimum partition is the one
    ``mip_tie_resolution`` selects among the partitions evaluated, by φ
    normalized by the maximum possible φ over the partition (Albantakis et
    al. 2023, Eq. 43) under the default strategy.
    """
    values = mechanism_factors(
        system, direction, mechanism, purview, specified_state, repertoire
    )
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    sizes = (len(mechanism), len(purview))
    found = None
    if partition_sweep_count(*sizes) > SEARCH_ABOVE_PARTITIONS and _may_search(*sizes):
        found = _searched(values, direction, *sizes, shortcircuit)
    if found is None and _may_tabulate(*sizes):
        found = _tabulated(values, direction, *sizes, shortcircuit)
    if found is None:
        return None
    shared, signed_phi, positional, complete, beyond = found

    @functools.cache
    def partition(row: int) -> JointPartition:
        return _materialize(positional(row), mechanism, purview, system.node_labels)

    ties, signed_normalized = _select(
        values, shared, signed_phi, lambda row: partition(row).lex_key()
    )
    winner = int(ties[0])
    nearest: tuple[JointPartition, ...] = ()
    if complete:
        rows = _kernels.nearest_rows(signed_normalized, winner)
        nearest = tuple(partition(int(row)) for row in rows)
        if not nearest:
            # The search found the minimum partition alone: look further.
            further = beyond()
            if further is None:
                return None
            nearest = tuple(
                _materialize(other, mechanism, purview, system.node_labels)
                for other in further
            )
    return Selection(
        ties=tuple(partition(int(row)) for row in ties),
        signed_phi=tuple(float(signed_phi[row]) for row in ties),
        runner_up=None,
        nearest=nearest,
        complete=complete,
    )


def _materialize(
    positional: _separable_mip.PositionalPartition,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    node_labels: Any,
) -> JointPartition:
    return JointPartition(
        *(
            Part(
                tuple(mechanism[a] for a in mechanism_part),
                tuple(purview[j] for j in purview_part),
                node_labels=node_labels,
            )
            for mechanism_part, purview_part in positional
        ),
        node_labels=node_labels,
    )


_Found = tuple[
    NDArray[np.integer],
    NDArray[np.float64],
    Callable[[int], _separable_mip.PositionalPartition],
    bool,
    Callable[[], Sequence[_separable_mip.PositionalPartition] | None],
]
"""The partitions to select among: their rows of bitmasks, their φ before
the positive-part operator, a function from a row to its partition, whether
they stand for every partition, and a function that returns the partitions
nearest above the minimum partition when it is the only row."""


def _tabulated(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    shortcircuit: bool,
) -> _Found | None:
    """Evaluate every partition of a pair, up to the first with φ = 0."""
    table = joint_partition_table(n_mechanism, n_purview)
    shared: NDArray[np.integer] = (
        table.mechanism_of if direction == Direction.EFFECT else table.purview_of
    )
    signed_phi = values.signed_phi(shared)
    if signed_phi is None:
        return None
    n_evaluated = len(signed_phi)
    if shortcircuit:
        stop = _kernels.first_reducible(np.maximum(signed_phi, 0.0))
        if stop is not None:
            n_evaluated = stop + 1
    return (
        shared[:n_evaluated],
        signed_phi[:n_evaluated],
        table.partition,
        n_evaluated == len(table),
        # A complete table with one row has no other partition.
        lambda: (),
    )


def _searched(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    shortcircuit: bool,
) -> _Found | None:
    """Find the partitions of a large pair that a sweep could select."""
    if not (
        np.all(values.factors > 0)
        and math.isfinite(values.selectivity)
        and values.selectivity > 0
        and math.isfinite(values.probability)
        and values.probability > 0
        # No partitioned probability may fall below the smallest normal
        # float, which the general search reports as an error.
        and float(np.prod(values.factors.min(axis=1))) >= ra._SMALLEST_NORMAL
    ):
        return None
    tolerance = 10.0 ** -int(config.numerics.precision)
    search = _separable_mip.Search(values, direction, n_mechanism, n_purview, tolerance)
    try:
        candidates = search.candidates(shortcircuit=shortcircuit)
    except _separable_mip.TooManyPartitions:
        return None
    if candidates is None:
        return None
    signed_phi = values.signed_phi(candidates.shared)
    if signed_phi is None:
        return None

    def beyond() -> Sequence[_separable_mip.PositionalPartition] | None:
        further = search.beyond()
        if further is None:
            return None
        phi = values.signed_phi(further.shared)
        if phi is None:
            return None
        normalized = values.signed_normalized_phi(phi, further.shared)
        winner = further.partitions.index(candidates.partitions[0])
        rows = _kernels.nearest_rows(normalized, winner)
        return [further.partitions[int(row)] for row in rows]

    return (
        candidates.shared,
        signed_phi,
        candidates.partitions.__getitem__,
        candidates.complete,
        beyond,
    )


# ---- the analysis of the minimum partition ----


def find_mip(
    system: Any,
    specified_state: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    mechanism_measure: Any,
) -> Any:
    """Find the minimum partition for one specified state from factor tables.

    The counterpart of
    :func:`pyphi.formalism.queries._find_mip_single_state` for pairs that
    :func:`applicable` accepts. The search decides which partitions are
    selected; each selected partition is then evaluated by
    :func:`pyphi.formalism.queries.evaluate_partition`, so the returned
    analysis and its ties hold the same values as the general search
    returns.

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
        The measure of the difference a partition makes.

    Returns
    -------
    RepertoireIrreducibilityAnalysis or None
        The analysis of the minimum partition, or ``None`` if the search
        cannot decide (see :func:`find_minimum_partition`) or disagrees with
        an evaluated partition, in which case the caller runs the general
        search.
    """
    selection = find_minimum_partition(
        system, direction, mechanism, purview, tuple(specified_state.state), repertoire
    )
    if selection is None:
        return None

    def evaluate(partition: Any) -> Any:
        return evaluate_partition(
            system,
            direction,
            mechanism,
            purview,
            partition,
            repertoire=repertoire,
            state=specified_state,
            mechanism_measure=mechanism_measure,
        )

    ties = tuple(evaluate(partition) for partition in selection.ties)
    for tied, expected in zip(ties, selection.signed_phi, strict=True):
        # numerics: exact — self-check of the tables at a fixed tolerance.
        if not math.isclose(
            float(tied.signed_phi), expected, rel_tol=1e-11, abs_tol=1e-11
        ):
            warnings.warn(
                "The factor tables give integrated information "
                f"{expected!r} over {tied.partition}, but evaluating the "
                f"partition gives {float(tied.signed_phi)!r}. Searching "
                "partitions one at a time instead; please report this.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    if selection.nearest and winner.normalized_phi is not None:
        # numerics: exact — reported margin, not a selection.
        nearest = min(
            float(evaluate(partition).normalized_phi) for partition in selection.nearest
        )
        gap = nearest - float(winner.normalized_phi)
        winner.partition_margin = max(0.0, gap)
    return winner
