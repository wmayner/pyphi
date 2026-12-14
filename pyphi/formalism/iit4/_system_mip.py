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
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import TotalCut
from pyphi.partition import _MAX_CACHED_PART_DIRECTIONS
from pyphi.partition import _direction_chunks
from pyphi.partition import _part_directions
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

from . import _kernels
from . import _system_dp
from ._kernels import Selection

MAX_TABULATED_UNITS = 8
"""Largest system whose directed set partitions are tabulated all at once.

A system of 8 units has 510,313 directed set partitions; one of 9 units has
4,419,572, and each further unit multiplies the count by about nine."""

MAX_STREAMED_UNITS = 20
"""Largest system whose directed set partitions use the fast kernel path.

Above :data:`MAX_TABULATED_UNITS` the exact ``O(4ⁿ)`` Dinkelbach-DP solver
(:mod:`pyphi.formalism.iit4._system_dp`) handles systems up to this cap with
``uint32`` bitmasks; where the DP declines, row-budgeted block streaming
evaluates at most :data:`_MAX_ROWS_PER_BLOCK` directed partitions per block in
the same order, keeping working memory flat (~40 MB). Only rows that can be
selected are kept."""

MAX_KEPT_ROWS = 1_000_000
"""Largest number of rows a streamed search retains.

A search that would retain more is abandoned in favour of the general one.
That happens when a great many partitions tie with the least normalized
φ."""

_SET_PARTITIONS_PER_BLOCK = 4096
"""Upper bound on set partitions bundled into a single streamed block."""

_MAX_ROWS_PER_BLOCK = 262_144
"""Target maximum number of directed partitions evaluated per streamed block.

Bounding blocks by directed-partition rows (rather than set partitions alone)
keeps peak temporary memory flat (~30 MB) even for large ``k``-part partitions
whose direction counts grow as ``3**k``."""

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


# The solver can decline independently for each tied pair of specified
# states. Count their combined fallback work in the caller's context.
_FALLBACK_ROWS: ContextVar[int | None] = ContextVar("pyphi_fallback_rows", default=None)


class FallbackLimitReached(RuntimeError):
    """Completing a fallback would exceed the caller's partition budget."""


@contextmanager
def fallback_limit(rows: int | None) -> Iterator[None]:
    """Limit fallback enumeration across one call, with ``None`` for no limit."""
    token = _FALLBACK_ROWS.set(rows)
    try:
        yield
    finally:
        _FALLBACK_ROWS.reset(token)


def charge_general_fallback(n_units: int) -> None:
    """Reserve a full sweep before the general search materializes its cuts."""
    if (remaining := _FALLBACK_ROWS.get()) is None:
        return
    count = _directed_set_partition_count(
        n_units, bool(config.formalism.iit.system_partition_include_total)
    )
    if count > remaining:
        raise FallbackLimitReached
    _FALLBACK_ROWS.set(remaining - count)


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


def config_uses_dp(n_units: int) -> bool:
    """Whether the active configuration routes an ``n_units`` plain system
    to the exact Dinkelbach-DP solver rather than enumerating partitions.

    Used by :mod:`pyphi.cost` and the MCP workload guard without needing to
    construct a :class:`~pyphi.system.System`. Shares its eligibility checks
    with :func:`applicable`.
    """
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    iit = config.formalism.iit
    if not (
        iit.version.startswith("IIT_4_0")
        and MAX_TABULATED_UNITS < n_units <= MAX_STREAMED_UNITS
        and _kernels.enabled()
        and iit.system_partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types.get("DIRECTED_SET_PARTITION")
        is directed_set_partitions
    ):
        return False
    name = iit.system_phi_measure
    measure = composite_measures.get(name) or state_aware_measures.get(name)
    partition_measure = getattr(measure, "partition_measure", None)
    if (partition_measure or measure) is not generalized_intrinsic_difference:
        return False
    strategy = _strategy_components(iit.sia_tie_resolution)
    return (
        bool(strategy)
        and set(strategy) <= _SUPPORTED_STRATEGIES
        and strategy[0] == "NORMALIZED_PHI"
    )


# ---- enumeration ----


def _part_directions_count(n_parts: int) -> int:
    """Return the number of distinct directed partitions of an ``n_parts`` partition."""
    return 3**n_parts - 2 ** (n_parts + 1) + 2


def _directed_set_partition_count(n_units: int, include_total: bool) -> int:
    """Exact count of distinct directed set partitions for progress reporting."""
    # Stirling numbers of the second kind S(n_units, k) via one DP row.
    row = [0] * (n_units + 1)
    row[0] = 1
    for n in range(1, n_units + 1):
        for k in range(n, 0, -1):
            row[k] = k * row[k] + row[k - 1]
        row[0] = 0
    return int(include_total) + sum(
        row[k] * _part_directions_count(k) for k in range(2, n_units + 1)
    )


@functools.cache
def _part_direction_masks(
    n_parts: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Return cached ``(outputs_severed_T, inputs_mask)`` arrays for ``n_parts``.

    ``outputs_severed_T`` has shape ``(n_parts, n_dirs)`` (``uint32``) with 1
    where a part's outputs are severed; ``inputs_mask`` has shape
    ``(n_dirs, n_parts)`` (``uint32``) with ``0xFFFFFFFF`` where a part's
    inputs are severed and ``0`` otherwise.
    """
    directions = _part_directions(n_parts)
    outputs_severed_t = np.ascontiguousarray((directions != _CAUSE).astype(np.uint32).T)
    inputs_mask = np.ascontiguousarray(
        np.where(directions != _EFFECT, np.uint32(0xFFFFFFFF), np.uint32(0))
    )
    outputs_severed_t.setflags(write=False)
    inputs_mask.setflags(write=False)
    return outputs_severed_t, inputs_mask


def _iter_part_direction_chunks(
    n_parts: int, max_rows: int
) -> Iterator[NDArray[np.int8]]:
    return _direction_chunks(n_parts, max_rows, cache_limit=_MAX_CACHED_PART_DIRECTIONS)


def _severed_for_single_partition(
    blocks: tuple[tuple[int, ...], ...],
    directions: NDArray[np.int8],
    n_units: int,
) -> NDArray[np.uint32]:
    """Compute severed input bitmasks for one set partition over a direction slice."""
    full = np.uint32((1 << n_units) - 1)
    part_of = [0] * n_units
    bm_list: list[int] = []
    for part, block in enumerate(blocks):
        mask = 0
        for unit in block:
            mask |= 1 << unit
            part_of[unit] = part
        bm_list.append(mask)
    block_masks = np.array(bm_list, dtype=np.uint32)
    outputs_severed = (directions != _CAUSE).astype(np.uint32)
    inputs_mask = np.where(directions != _EFFECT, np.uint32(0xFFFFFFFF), np.uint32(0))
    emitting = outputs_severed @ block_masks
    not_bm = full ^ block_masks
    by_part = emitting[:, None] | inputs_mask
    by_part &= not_bm
    return np.take(by_part, part_of, axis=1)


def _iter_directed_blocks(
    n_units: int,
) -> Iterator[
    tuple[NDArray[np.uint32], NDArray[np.int32], list[tuple[tuple[int, ...], ...]]]
]:
    """Stream directed set partitions in row-budgeted blocks, in exact order."""
    max_rows = max(1, int(_MAX_ROWS_PER_BLOCK))
    max_parts = max(1, int(_SET_PARTITIONS_PER_BLOCK))
    batch: list[tuple[tuple[int, ...], ...]] = []
    batch_rows = 0
    for raw_blocks in combinatorics.set_partitions(
        list(range(n_units)), nontrivial=True
    ):
        blocks = tuple(tuple(block) for block in raw_blocks)
        n_parts = len(blocks)
        part_rows = _part_directions_count(n_parts)
        if part_rows > max_rows or n_parts > _MAX_CACHED_PART_DIRECTIONS:
            if batch:
                severed, owner, _ = _fill_severed(
                    batch, n_units, include_assignment=False
                )
                yield severed, owner, batch
                batch = []
                batch_rows = 0
            single = [blocks]
            for chunk in _iter_part_direction_chunks(n_parts, max_rows):
                severed = _severed_for_single_partition(blocks, chunk, n_units)
                owner = np.zeros(len(severed), dtype=np.int32)
                yield severed, owner, single
            continue
        if batch and (batch_rows + part_rows > max_rows or len(batch) >= max_parts):
            severed, owner, _ = _fill_severed(batch, n_units, include_assignment=False)
            yield severed, owner, batch
            batch = []
            batch_rows = 0
        batch.append(blocks)
        batch_rows += part_rows
    if batch:
        severed, owner, _ = _fill_severed(batch, n_units, include_assignment=False)
        yield severed, owner, batch


def _fill_severed(
    set_partitions: Sequence[Sequence[Sequence[int]]],
    n_units: int,
    *,
    include_assignment: bool,
) -> tuple[NDArray[np.uint32], NDArray[np.int32], NDArray[np.int32]]:
    """Build ``(severed, owner, assignment)`` for a batch of set partitions."""
    full = np.uint32((1 << n_units) - 1)
    n_batch = len(set_partitions)
    sizes = [len(blocks) for blocks in set_partitions]
    counts = [_part_directions_count(k) for k in sizes]
    total_rows = sum(counts)
    offsets = np.empty(n_batch, dtype=np.int64)
    pos = 0
    for idx, count in enumerate(counts):
        offsets[idx] = pos
        pos += count
    severed = np.empty((total_rows, n_units), dtype=np.uint32)
    owner = np.repeat(np.arange(n_batch, dtype=np.int32), counts)
    assignment = (
        np.empty(total_rows, dtype=np.int32)
        if include_assignment
        else np.empty(0, dtype=np.int32)
    )
    by_k: dict[int, list[int]] = {}
    for idx, n_parts in enumerate(sizes):
        by_k.setdefault(n_parts, []).append(idx)
    for n_parts, members in by_k.items():
        outputs_severed_t, inputs_mask = _part_direction_masks(n_parts)
        n_dirs = inputs_mask.shape[0]
        bm_list: list[list[int]] = []
        po_list: list[list[int]] = []
        for idx in members:
            part_of = [0] * n_units
            bms: list[int] = []
            for part, block in enumerate(set_partitions[idx]):
                mask = 0
                for unit in block:
                    mask |= 1 << unit
                    part_of[unit] = part
                bms.append(mask)
            bm_list.append(bms)
            po_list.append(part_of)
        block_masks = np.array(bm_list, dtype=np.uint32)
        # The union of the parts whose outputs are severed; blocks are
        # disjoint, so the sum of their masks is their union (fits uint32).
        emitting = block_masks @ outputs_severed_t
        not_bm = full ^ block_masks
        if n_dirs >= 64:
            dir_indices = (
                np.arange(n_dirs, dtype=np.int32) if include_assignment else None
            )
            for row, idx in enumerate(members):
                offset = int(offsets[idx])
                by_part = emitting[row, :, None] | inputs_mask
                by_part &= not_bm[row]
                np.take(
                    by_part, po_list[row], axis=1, out=severed[offset : offset + n_dirs]
                )
                if dir_indices is not None:
                    assignment[offset : offset + n_dirs] = dir_indices
        else:
            po_arr = np.array(po_list, dtype=np.intp)
            by_part = (emitting[:, :, None] | inputs_mask[None, :, :]) & not_bm[
                :, None, :
            ]
            by_unit = np.take_along_axis(
                by_part,
                np.broadcast_to(po_arr[:, None, :], (len(members), n_dirs, n_units)),
                axis=2,
            )
            member_offsets = offsets[members]
            rows = member_offsets[:, None] + np.arange(n_dirs)
            severed[rows.ravel()] = by_unit.reshape(-1, n_units)
            if include_assignment:
                assignment[rows.ravel()] = np.tile(
                    np.arange(n_dirs, dtype=np.int32), len(members)
                )
    return severed, owner, assignment


def severed_inputs(
    set_partitions: Sequence[Sequence[Sequence[int]]], n_units: int
) -> tuple[NDArray[np.uint32], NDArray[np.int32], NDArray[np.int32]]:
    """Enumerate the directed partitions of some set partitions of a system.

    Parameters
    ----------
    set_partitions : Sequence
        Set partitions of ``range(n_units)``, each a sequence of at least
        two blocks.
    n_units : int
        The number of units, at most :data:`MAX_STREAMED_UNITS`.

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
    return _fill_severed(set_partitions, n_units, include_assignment=True)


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
    severed: NDArray[np.uint32]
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


@functools.cache
def _bit_counts(n_bits: int) -> NDArray[np.uint8]:
    counts = np.zeros(1 << n_bits, dtype=np.uint8)
    values = np.arange(1 << n_bits, dtype=np.uint32)
    for bit in range(n_bits):
        counts += ((values >> bit) & 1).astype(np.uint8)
    counts.setflags(write=False)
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
        return bit_counts[severed].sum(axis=1, dtype=np.int64).astype(float)
    sizes = sorted(set(alphabet_sizes))
    counts = np.empty((len(severed), len(sizes)), dtype=np.int64)
    for column, size in enumerate(sizes):
        mask = sum(1 << p for p, k in enumerate(alphabet_sizes) if k == size)
        counts[:, column] = bit_counts[severed & mask].sum(axis=1, dtype=np.int64)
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
        use_compact = (
            len(system.substrate.factored_tpm.alphabet_sizes)
            > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
        )
        self._directions = [
            (
                float(
                    (
                        ra.compact_repertoire(system, direction, units, units)
                        if use_compact
                        else ra.repertoire(system, direction, units, units).squeeze()
                    )[state]
                ),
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
      the minimum partition's beyond the configured tolerance
      (:func:`pyphi.formalism.iit4._kernels.runner_up_row`);
    - the partition margin is measured to the least normalized φ among the
      other rows.

    So, writing v for the least normalized φ seen that exceeds the least by
    more than four times the tolerance scaled by one plus the least score,
    keep all rows up to :func:`._system_dp.runner_up_ceiling` applied to v.
    The bound only falls as rows arrive, so a row dropped under an earlier
    bound is never needed later.
    """
    tolerance = 10.0 ** -int(config.numerics.precision)
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    include_total = bool(config.formalism.iit.system_partition_include_total)
    block_iter = _iter_directed_blocks(n_units)
    severed_kept = np.empty((0, n_units), dtype=np.uint32)
    phi_kept = np.empty(0)
    normalized_kept = np.empty(0)
    blocks_kept: list[tuple[tuple[int, ...], ...] | None] = []
    first = True
    evaluated = 0
    total_rows = _directed_set_partition_count(n_units, include_total)
    with tqdm(
        total=total_rows,
        desc="Evaluating partitions",
        disable=not config.progress_bars,
    ) as bar:
        for block_severed, block_owner, set_partitions in block_iter:
            severed, owner = block_severed, block_owner
            if first and include_total:
                total = np.full((1, n_units), (1 << n_units) - 1, dtype=severed.dtype)
                severed = np.concatenate([total, severed])
                owner = np.concatenate([np.array([-1], dtype=np.int32), owner])
            first = False
            # Include the total cut in the charge. An ordered early stop in
            # the permitted prefix is a valid answer, even on its last row.
            remaining = _FALLBACK_ROWS.get()
            if remaining is not None:
                if not remaining:
                    raise FallbackLimitReached
                severed, owner = severed[:remaining], owner[:remaining]
                _FALLBACK_ROWS.set(remaining - len(severed))
            signed_phi = evaluator.signed_phi(severed)
            stop = None
            if shortcircuit:
                stop = _kernels.first_reducible(np.maximum(signed_phi, 0.0))
                if stop is not None:
                    severed, owner = severed[: stop + 1], owner[: stop + 1]
                    signed_phi = signed_phi[: stop + 1]
            step = len(signed_phi)
            evaluated += step
            if stop is None and evaluated < total_rows and _FALLBACK_ROWS.get() == 0:
                raise FallbackLimitReached
            bar.update(step)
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
            bound = (
                _system_dp.runner_up_ceiling(min(above), tolerance)
                if above
                else math.inf
            )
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
                # The sweep stops here; it is complete only if this was the
                # final directed partition of the entire enumeration.
                return _Rows(
                    severed_kept,
                    phi_kept,
                    blocks_kept.__getitem__,
                    complete=evaluated == total_rows,
                )
    return _Rows(severed_kept, phi_kept, blocks_kept.__getitem__, complete=True)


@dataclass(frozen=True, eq=False)
class _Neighbors:
    """Re-iterable view of margin candidates from the current search."""

    rows: NDArray[np.intp]
    partition: Callable[[int], Any]

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Any]:
        return (self.partition(int(row)) for row in self.rows)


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
        found = _system_dp.search_rows(evaluator, n_units)
        if found is None:
            found = _streamed_rows(evaluator, n_units)
        if found is None:
            return None
        rows = found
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

    # Compare in ascending global unit order. Outside the subsystem all
    # matrices contain the same zeros, so we can omit those positions.
    order = np.argsort(units)
    sources = (np.uint32(1) << order.astype(np.uint32))[:, None]

    def lex_key(row: int) -> bytes:
        return ((sources & severed[int(row), order]) != 0).tobytes()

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
    nearest: Iterable[Any] = ()
    if rows.complete:
        ranking = _runner_up_values(strategy, keys, n_evaluated)
        runner_up = _kernels.runner_up_row(ranking, float(ranking[winner]), lex_key)
        nearest = _Neighbors(_kernels.nearest_rows(signed_normalized, winner), partition)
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
    "MAX_STREAMED_UNITS",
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
