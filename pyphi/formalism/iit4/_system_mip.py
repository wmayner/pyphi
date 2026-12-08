"""Exact search for the minimum partition of a system under IIT 4.0.

The search evaluates every directed set partition of a system (Albantakis et
al. 2023, Eq. 15) from the per-unit factor tables of
:mod:`pyphi.formalism.iit4._kernels`, without building a partitioned system
for each one, and returns the partitions that the general search would
select.

A directed set partition assigns to each part of a set partition of the
system one of three directions: the connections into the part are severed,
the connections out of it, or both. By Eq. 16 the set of units whose
connections to unit j are severed is

- every unit outside j's part, if the connections into that part are
  severed, and otherwise
- the units outside j's part that belong to a part whose outgoing
  connections are severed.

The partitioned probability is the product over units of a factor that
depends only on that set (Eqs. 17 and 18), so integrated information over a
partition (Eqs. 19 to 21) is a function of n table entries per direction.

Different direction assignments can sever the same connections. Over one set
partition, the assignments that leave no connection between parts intact
all sever every connection between parts; every other assignment severs a
set of connections that no other assignment severs. A set partition with k
parts therefore has ``3**k − 2**(k + 1) + 2`` distinct directed partitions,
and each is enumerated once, in the order in which
:func:`pyphi.partition.directed_set_partitions` yields them.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import TotalCut
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

from . import _kernels
from ._kernels import Selection

MAX_TABULATED_UNITS = 8
"""Largest system whose directed set partitions are tabulated all at once.

A system of 8 units has 510,313 directed set partitions; one of 9 units has
4,419,572, and each further unit multiplies the count by about nine."""

MAX_STREAMED_UNITS = 10
"""Largest system whose directed set partitions are evaluated in passing.

Above :data:`MAX_TABULATED_UNITS` the partitions are enumerated and
evaluated a block at a time, in the same order, and only the rows that can
be selected are kept. A system of 10 units has 40,124,922 directed set
partitions."""

MAX_KEPT_ROWS = 1_000_000
"""Largest number of rows a streamed search retains.

A search that would retain more is abandoned in favour of the general one.
That happens when a great many partitions tie with the least normalized
φ."""

_SET_PARTITIONS_PER_BLOCK = 1024
"""Number of set partitions whose directed partitions are evaluated at once
by a streamed search."""

_SUPPORTED_STRATEGIES = frozenset(
    {
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
        "PHI",
        "NEGATIVE_PHI",
        "PARTITION_LEX",
        "NONE",
    }
)
"""The ``sia_tie_resolution`` components that the search reproduces."""

_CAUSE, _EFFECT = 0, 1
"""Codes of the part directions that sever a part's inputs and its outputs;
any other code severs both. They follow the order of ``Direction.all()``."""


def _strategy_components(strategy: str | Sequence[str]) -> tuple[str, ...]:
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def applicable(
    system: Any,
    partition_scheme: str,
    system_measure: Any,
    directions: Iterable[Direction],
) -> bool:
    """Whether the table search reproduces the general search for a system.

    It does for a plain, unpartitioned system of at least two and at most
    :data:`MAX_STREAMED_UNITS` units, under the directed set partition
    scheme, when partitions are compared by the generalized intrinsic
    difference (alone, or as the partition measure of the intrinsic
    information), and when every component of ``sia_tie_resolution`` is a
    built-in strategy. Above :data:`MAX_TABULATED_UNITS` units the strategy
    must in addition compare normalized φ first. Anything else is left to
    the general search.
    """
    partition_measure = getattr(system_measure, "partition_measure", None)
    strategy = _strategy_components(config.formalism.iit.sia_tie_resolution)
    n_units = len(system.node_indices)
    directions = tuple(directions)
    if not (
        _kernels.enabled()
        and _kernels.supports(system)
        and partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types[partition_scheme] is directed_set_partitions
        and (partition_measure or system_measure) is generalized_intrinsic_difference
        and 2 <= n_units <= MAX_STREAMED_UNITS
        and tuple(directions)
        and set(directions) <= set(Direction.both())
        and set(strategy) <= _SUPPORTED_STRATEGIES
    ):
        return False
    # A streamed search keeps the rows nearest the least normalized φ, which
    # are the rows a strategy can select only if it compares that first.
    return n_units <= MAX_TABULATED_UNITS or strategy[0] == "NORMALIZED_PHI"


# ---- enumeration ----


@functools.cache
def _part_directions(n_parts: int) -> NDArray[np.int8]:
    """Return the direction assignments that sever distinct connections.

    Parameters
    ----------
    n_parts : int
        The number of parts of a set partition.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(3**k − 2**(k + 1) + 2, k)`` of direction codes,
        in the order of ``itertools.product(Direction.all(), repeat=k)``.

    Notes
    -----
    A connection from a unit in part a to a unit in part b stays intact only
    when a's inputs alone are severed and b's outputs alone are severed. An
    assignment without both kinds of part therefore severs every connection
    between parts. The first such assignment (every part's inputs severed)
    stands for all of them; the assignments with both kinds of part sever
    pairwise different sets of connections.
    """
    assignments = np.array(
        list(itertools.product(range(3), repeat=n_parts)), dtype=np.int8
    )
    keep = (assignments == _CAUSE).any(axis=1) & (assignments == _EFFECT).any(axis=1)
    keep[0] = True
    return assignments[keep]


def severed_inputs(
    set_partitions: Sequence[Sequence[Sequence[int]]], n_units: int
) -> tuple[NDArray[np.uint16], NDArray[np.int32], NDArray[np.int32]]:
    """Enumerate the directed partitions of some set partitions of a system.

    Parameters
    ----------
    set_partitions : Sequence
        Set partitions of ``range(n_units)``, each a sequence of at least
        two blocks.
    n_units : int
        The number of units, at most 16.

    Returns
    -------
    severed : numpy.ndarray
        An array of shape ``(rows, n_units)``. Entry ``[r, j]`` is the set
        of units whose connections to unit j directed partition r severs, as
        a bitmask (Albantakis et al. 2023, Eq. 16).
    owner : numpy.ndarray
        For each row, the index into ``set_partitions`` of its set
        partition.
    assignment : numpy.ndarray
        For each row, the index of its direction assignment within
        :func:`_part_directions`.

    Notes
    -----
    Rows are in the order of
    :func:`pyphi.partition.directed_set_partitions`: by set partition, then
    by direction assignment.
    """
    full = 2**n_units - 1
    sizes = np.array([len(blocks) for blocks in set_partitions], dtype=np.int64)
    counts = np.array([len(_part_directions(int(k))) for k in sizes], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    severed = np.empty((int(offsets[-1]), n_units), dtype=np.uint16)
    owner = np.repeat(np.arange(len(set_partitions), dtype=np.int32), counts)
    assignment = np.empty(int(offsets[-1]), dtype=np.int32)
    for n_parts in np.unique(sizes):
        members = np.flatnonzero(sizes == n_parts)
        directions = _part_directions(int(n_parts))
        block_masks = np.zeros((len(members), n_parts), dtype=np.int64)
        part_of = np.empty((len(members), n_units), dtype=np.int64)
        for row, index in enumerate(members):
            for part, block in enumerate(set_partitions[int(index)]):
                for unit in block:
                    block_masks[row, part] |= 1 << unit
                    part_of[row, unit] = part
        outputs_severed = (directions != _CAUSE).astype(np.int64)
        inputs_severed = directions != _EFFECT
        # The union of the parts whose outputs are severed; blocks are
        # disjoint, so the sum of their masks is their union.
        emitting = block_masks @ outputs_severed.T
        by_part = np.where(
            inputs_severed[None, :, :],
            (full ^ block_masks)[:, None, :],
            emitting[:, :, None] & ~block_masks[:, None, :],
        )
        by_unit = np.take_along_axis(
            by_part,
            np.broadcast_to(
                part_of[:, None, :], (len(members), len(directions), n_units)
            ),
            axis=2,
        )
        rows = offsets[members][:, None] + np.arange(len(directions))
        severed[rows.ravel()] = by_unit.reshape(-1, n_units)
        assignment[rows.ravel()] = np.tile(
            np.arange(len(directions), dtype=np.int32), len(members)
        )
    return severed, owner, assignment


@dataclass(frozen=True)
class PartitionTable:
    """Every directed set partition of a system of ``n_units`` units.

    Attributes
    ----------
    n_units : int
        The number of units.
    set_partitions : tuple
        The set partitions with at least two blocks, in the order of
        :func:`pyphi.combinatorics.set_partitions`.
    severed : numpy.ndarray
        Shape ``(rows, n_units)``: the units whose connections to each unit
        are severed, as bitmasks.
    owner : numpy.ndarray
        The index of each row's set partition.
    """

    n_units: int
    set_partitions: tuple[tuple[tuple[int, ...], ...], ...]
    severed: NDArray[np.uint16]
    owner: NDArray[np.int32]

    def __len__(self) -> int:
        return len(self.owner)


@functools.lru_cache(maxsize=MAX_TABULATED_UNITS)
def partition_table(n_units: int) -> PartitionTable:
    """Return the table of every directed set partition of ``n_units`` units."""
    set_partitions = tuple(
        tuple(tuple(block) for block in blocks)
        for blocks in combinatorics.set_partitions(list(range(n_units)), nontrivial=True)
    )
    severed, owner, _ = severed_inputs(set_partitions, n_units)
    severed.setflags(write=False)
    owner.setflags(write=False)
    return PartitionTable(n_units, set_partitions, severed, owner)


def cut_matrix(severed: NDArray[np.integer], n_units: int) -> NDArray[np.int_]:
    """Return the cut matrix of one directed partition.

    Entry ``[a, b]`` is 1 when the connection from unit a to unit b is
    severed, as in :class:`pyphi.models.partitions.EdgeCut`.
    """
    sources = np.arange(n_units)[:, None]
    return ((np.asarray(severed, dtype=np.int64)[None, :] >> sources) & 1).astype(int)


# ---- evaluation ----


def _bit_counts(n_bits: int) -> NDArray[np.int64]:
    counts = np.zeros(2**n_bits, dtype=np.int64)
    for bit in range(n_bits):
        counts += (np.arange(2**n_bits) >> bit) & 1
    return counts


def maximum_possible_phi(
    severed: NDArray[np.integer], alphabet_sizes: Sequence[int] | None
) -> NDArray[np.float64]:
    """Return the maximum possible φ over each directed partition.

    Parameters
    ----------
    severed : numpy.ndarray
        Shape ``(rows, n)``: the units whose connections to each unit are
        severed, as bitmasks over the system's units.
    alphabet_sizes : Sequence[int] or None
        The number of states of each system unit, or ``None`` when every
        unit of the substrate is binary.

    Returns
    -------
    numpy.ndarray
        Per row, the sum over severed connections of log₂ of the number of
        states of the source unit: the denominator of Albantakis et al.
        (2023), Eq. 23, which over binary units is the number of severed
        connections (Marshall et al. 2023, Theorem 1).

    Notes
    -----
    Matches :meth:`pyphi.models.partitions.EdgeCut.max_possible_phi`
    exactly: connections are counted per alphabet size and the terms are
    added in order of alphabet size with :func:`math.fsum`.
    """
    n_units = severed.shape[1]
    bit_counts = _bit_counts(n_units)
    if alphabet_sizes is None:
        return bit_counts[severed].sum(axis=1).astype(float)
    sizes = sorted(set(alphabet_sizes))
    counts = np.empty((len(severed), len(sizes)), dtype=np.int64)
    for column, size in enumerate(sizes):
        mask = sum(1 << p for p, k in enumerate(alphabet_sizes) if k == size)
        counts[:, column] = bit_counts[severed & mask].sum(axis=1)
    patterns, inverse = np.unique(counts, axis=0, return_inverse=True)
    maxima = np.array(
        [
            # A partition that severs only connections from binary units is
            # normalized by their number, as an integer.
            float(sum(pattern))
            if all(
                size == 2 for size, count in zip(sizes, pattern, strict=True) if count
            )
            else math.fsum(
                int(count) * math.log2(size)
                for size, count in zip(sizes, pattern, strict=True)
                if count
            )
            for pattern in patterns
        ]
    )
    return maxima[inverse.ravel()]


def partitioned_probabilities(
    severed: NDArray[np.integer], factors: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the partitioned probability under each directed partition.

    The product over units of the unit's factor for its severed inputs
    (Albantakis et al. 2023, Eqs. 17 and 18), multiplied in ascending unit
    order as :func:`pyphi.core.repertoire_algebra.effect_repertoire` does.
    """
    probability = factors[0][severed[:, 0]]
    for unit in range(1, severed.shape[1]):
        probability = probability * factors[unit][severed[:, unit]]
    return probability


def _system_alphabet_sizes(system: Any) -> tuple[int, ...] | None:
    sizes = system.substrate.factored_tpm.alphabet_sizes
    if all(size == 2 for size in sizes):
        return None
    return tuple(int(sizes[i]) for i in system.node_indices)


@dataclass(frozen=True)
class _Rows:
    """Directed partitions to select among, in enumeration order.

    Attributes
    ----------
    severed : numpy.ndarray
        Shape ``(rows, n)``: the units whose connections to each unit are
        severed, as bitmasks.
    signed_phi : numpy.ndarray
        φ of each row before the positive-part operator.
    blocks : Callable[[int], tuple or None]
        The set partition of a row; ``None`` for the total cut.
    complete : bool
        Whether the rows stand for a sweep of every partition.
    """

    severed: NDArray[np.integer]
    signed_phi: NDArray[np.float64]
    blocks: Callable[[int], tuple[tuple[int, ...], ...] | None]
    complete: bool


class _Evaluator:
    """Integrated information of directed partitions of one system.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    specified_states : dict[Direction, tuple[int, ...]]
        The specified cause and/or effect state of the system.
    """

    def __init__(
        self, system: Any, specified_states: dict[Direction, tuple[int, ...]]
    ) -> None:
        units = tuple(system.node_indices)
        tables = _kernels.factor_tables(system)
        self._alphabet_sizes = _system_alphabet_sizes(system)
        self._directions = [
            (
                float(ra.repertoire(system, direction, units, units).squeeze()[state]),
                float(ra.forward_probability(system, direction, units, units, state)),
                tables.severed_factors(direction, state),
            )
            for direction, state in specified_states.items()
        ]

    def signed_phi(self, severed: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each row before the positive-part operator.

        The minimum over the directions (Albantakis et al. 2023, Eq. 21),
        taken before the positive part so that the signed value is kept.
        """
        signed_phi: NDArray[np.float64] | None = None
        for selectivity, probability, factors in self._directions:
            value = _kernels.integrated_information(
                selectivity, probability, partitioned_probabilities(severed, factors)
            )
            signed_phi = value if signed_phi is None else np.minimum(signed_phi, value)
        assert signed_phi is not None
        return signed_phi

    def signed_normalized_phi(
        self, signed_phi: NDArray[np.float64], severed: NDArray[np.integer]
    ) -> NDArray[np.float64]:
        """Return each row's φ over its maximum possible φ (Eq. 23)."""
        return signed_phi * (1.0 / maximum_possible_phi(severed, self._alphabet_sizes))


def _tabulated_rows(evaluator: _Evaluator, n_units: int) -> _Rows:
    """Evaluate every directed partition, up to the first with φ = 0."""
    table = partition_table(n_units)
    severed: NDArray[np.integer] = table.severed
    include_total = bool(config.formalism.iit.system_partition_include_total)
    if include_total:
        total = np.full((1, n_units), 2**n_units - 1, dtype=severed.dtype)
        severed = np.concatenate([total, severed])

    def blocks(row: int) -> tuple[tuple[int, ...], ...] | None:
        if include_total and row == 0:
            return None
        return table.set_partitions[table.owner[row - include_total]]

    signed_phi = evaluator.signed_phi(severed)
    n_evaluated = len(signed_phi)
    if config.formalism.iit.shortcircuit_sia:
        stop = _kernels.first_reducible(np.maximum(signed_phi, 0.0))
        if stop is not None:
            n_evaluated = stop + 1
    return _Rows(
        severed=severed[:n_evaluated],
        signed_phi=signed_phi[:n_evaluated],
        blocks=blocks,
        complete=n_evaluated == len(signed_phi),
    )


def _streamed_rows(evaluator: _Evaluator, n_units: int) -> _Rows | None:
    """Evaluate the directed partitions a block at a time, keeping few rows.

    Returns
    -------
    _Rows or None
        The rows a sweep could select, in enumeration order, or ``None`` if
        more than :data:`MAX_KEPT_ROWS` qualify.

    Notes
    -----
    Rows are produced and evaluated exactly as for a table, in the same
    order, so the sweep stops at the same row. A row is dropped only when
    its normalized φ exceeds a bound that no selected row can exceed:

    - the minimum partition and its ties have the least normalized φ, up to
      the tolerance;
    - the runner-up has the least normalized φ among the rows that exceed
      the minimum partition's beyond the tolerance, up to a relative 10⁻⁶
      (:func:`pyphi.formalism.iit4._kernels.runner_up_row`);
    - the partition margin is measured to the least normalized φ among the
      other rows.

    So, writing v for the least normalized φ seen that exceeds the least by
    more than four times the tolerance, every row at or below
    v · (1 + 2 · 10⁻⁶) is kept. The bound only falls as rows arrive, so a
    row dropped under an earlier bound is never needed later.
    """
    tolerance = 10.0 ** -int(config.numerics.precision)
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    remaining = combinatorics.set_partitions(list(range(n_units)), nontrivial=True)
    severed_kept = np.empty((0, n_units), dtype=np.uint16)
    phi_kept = np.empty(0)
    normalized_kept = np.empty(0)
    blocks_kept: list[tuple[tuple[int, ...], ...] | None] = []
    first = True
    while True:
        set_partitions = [
            tuple(tuple(block) for block in blocks)
            for blocks in itertools.islice(remaining, _SET_PARTITIONS_PER_BLOCK)
        ]
        if not set_partitions:
            return _Rows(severed_kept, phi_kept, blocks_kept.__getitem__, complete=True)
        severed, owner, _ = severed_inputs(set_partitions, n_units)
        if first and config.formalism.iit.system_partition_include_total:
            total = np.full((1, n_units), 2**n_units - 1, dtype=severed.dtype)
            severed = np.concatenate([total, severed])
            owner = np.concatenate([[-1], owner])
        first = False
        signed_phi = evaluator.signed_phi(severed)
        n_block_rows = len(signed_phi)
        stop = None
        if shortcircuit:
            stop = _kernels.first_reducible(np.maximum(signed_phi, 0.0))
            if stop is not None:
                severed, owner = severed[: stop + 1], owner[: stop + 1]
                signed_phi = signed_phi[: stop + 1]
        normalized = np.maximum(
            evaluator.signed_normalized_phi(signed_phi, severed), 0.0
        )
        least = min(
            float(normalized.min()),
            float(normalized_kept.min()) if len(normalized_kept) else math.inf,
        )
        clear = least + 4 * tolerance * (1 + least)
        above = [
            float(values[values > clear].min())
            for values in (normalized, normalized_kept)
            if np.any(values > clear)
        ]
        bound = min(above) * (1 + 2e-6) + 1e-12 if above else math.inf
        old = np.flatnonzero(normalized_kept <= bound)
        new = np.flatnonzero(normalized <= bound)
        if len(old) + len(new) > MAX_KEPT_ROWS:
            return None
        severed_kept = np.concatenate([severed_kept[old], severed[new]])
        phi_kept = np.concatenate([phi_kept[old], signed_phi[new]])
        normalized_kept = np.concatenate([normalized_kept[old], normalized[new]])
        blocks_kept = [blocks_kept[row] for row in old] + [
            None if owner[row] < 0 else set_partitions[owner[row]] for row in new
        ]
        if stop is not None:
            # The sweep stops here. It is complete only if this was the
            # last row of the last block.
            complete = stop + 1 == n_block_rows and next(remaining, None) is None
            return _Rows(
                severed_kept, phi_kept, blocks_kept.__getitem__, complete=complete
            )


def find_minimum_partition(
    system: Any,
    specified_states: dict[Direction, tuple[int, ...]],
) -> Selection | None:
    """Search the directed set partitions of a system for its minimum.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`applicable` holds.
    specified_states : dict[Direction, tuple[int, ...]]
        The specified cause and/or effect state of the system. Integrated
        information is the minimum over the directions given (Albantakis et
        al. 2023, Eq. 21).

    Returns
    -------
    Selection or None
        The selected partitions, as partition objects, or ``None`` if a
        system too large to tabulate has more partitions tied with the
        least normalized φ than the search retains, in which case the
        general search decides.

    Notes
    -----
    Follows the general search step for step. Partitions are taken in
    enumeration order; with ``shortcircuit_sia`` the search stops at the
    first whose φ is zero. The minimum partition is the one
    ``sia_tie_resolution`` selects among the partitions evaluated, by
    normalized φ (Eq. 23) under the default strategy. The total cut is the
    first candidate when ``system_partition_include_total`` is set.
    """
    units = tuple(system.node_indices)
    n_units = len(units)
    evaluator = _Evaluator(system, specified_states)
    if n_units <= MAX_TABULATED_UNITS:
        rows = _tabulated_rows(evaluator, n_units)
    else:
        streamed = _streamed_rows(evaluator, n_units)
        if streamed is None:
            return None
        rows = streamed
    severed, signed_phi = rows.severed, rows.signed_phi
    n_evaluated = len(signed_phi)
    signed_normalized = evaluator.signed_normalized_phi(signed_phi, severed)
    phi = np.maximum(signed_phi, 0.0)
    normalized = np.maximum(signed_normalized, 0.0)

    @functools.cache
    def partition(row: int) -> Any:
        blocks = rows.blocks(row)
        if blocks is None:
            return TotalCut(units, node_labels=system.node_labels)
        return DirectedSetPartition(
            units,
            cut_matrix(severed[row], n_units),
            set_partition=[list(block) for block in blocks],
            node_labels=system.node_labels,
        )

    def lex_key(row: int) -> bytes:
        return partition(int(row)).lex_key()

    keys = {
        "NORMALIZED_PHI": lambda rows: normalized[rows],
        "NEGATIVE_NORMALIZED_PHI": lambda rows: -normalized[rows],
        "SIGNED_NORMALIZED_PHI": lambda rows: signed_normalized[rows],
        "PHI": lambda rows: phi[rows],
        "NEGATIVE_PHI": lambda rows: -phi[rows],
        "PARTITION_LEX": lambda rows: [lex_key(row) for row in rows],
    }
    strategy = config.formalism.iit.sia_tie_resolution
    ties = _kernels.resolve_rows(strategy, n_evaluated, keys, minimize=True)
    winner = int(ties[0])

    runner_up = None
    nearest: tuple[Any, ...] = ()
    if rows.complete:
        ranking = _runner_up_values(strategy, keys, n_evaluated)
        runner_up = _kernels.runner_up_row(ranking, float(ranking[winner]), lex_key)
        nearest = tuple(
            partition(int(row))
            for row in _kernels.nearest_rows(signed_normalized, winner)
        )
    return Selection(
        ties=tuple(partition(int(row)) for row in ties),
        signed_phi=tuple(float(signed_phi[row]) for row in ties),
        runner_up=None if runner_up is None else partition(runner_up),
        nearest=nearest,
        complete=rows.complete,
    )


def _runner_up_values(
    strategy: str | Sequence[str], keys: dict[str, Any], n_rows: int
) -> NDArray[np.float64]:
    """Return the quantity by which the runner-up is ranked, for every row.

    The key of the first component of ``strategy`` that is a φ value, and
    φ itself when there is none, as in
    :func:`pyphi.models.explanation.sia_runner_up_key`.
    """
    rows = np.arange(n_rows, dtype=np.intp)
    for name in _strategy_components(strategy):
        if name in ("NORMALIZED_PHI", "NEGATIVE_NORMALIZED_PHI", "PHI", "NEGATIVE_PHI"):
            return keys[name](rows)
    return keys["PHI"](rows)


__all__ = [
    "MAX_TABULATED_UNITS",
    "PartitionTable",
    "Selection",
    "applicable",
    "cut_matrix",
    "find_minimum_partition",
    "maximum_possible_phi",
    "partition_table",
    "partitioned_probabilities",
    "severed_inputs",
]
