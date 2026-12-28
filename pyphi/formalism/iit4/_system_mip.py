"""Exact search for the minimum partition of a system under IIT 4.0.

For given specified states, the minimum partition is the directed set
partition of the system (Albantakis et al. 2023, Eq. 15) with the least
normalized φ (Eq. 23). The general search builds a partitioned system for each
partition. This module finds the same minimum partition, ties, runner-up and
margin from the per-unit factor tables of
:mod:`pyphi.formalism.iit4._kernels`. :func:`pyphi.formalism.iit4.sia` uses it
for systems of 2 to 20 units when :func:`applicable` holds.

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

The method depends on the number of units:

- up to :data:`MAX_TABULATED_UNITS`, every partition is evaluated in one array;
- above that, :mod:`pyphi.formalism.iit4._system_dp` finds the partitions that
  could be selected without evaluating the others;
- where that search declines, every partition is evaluated in blocks, and only
  those that could be selected are kept.

Each gives the partitions that the general search would select. Values read
from the tables decide only clear comparisons. Near zero or near a tie, φ is
recomputed exactly from the stored probabilities
(:mod:`pyphi.formalism.iit4._partition_scores`). Where none of the methods can
decide, :func:`find_minimum_partition` returns ``None`` and the caller runs
the general search.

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
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.explanation import sia_runner_up_strategy
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import TotalCut
from pyphi.partition import _MAX_CACHED_PART_DIRECTIONS
from pyphi.partition import _direction_chunks
from pyphi.partition import _part_directions
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

from . import _kernels
from . import _partition_scores as scores
from . import _system_dp
from ._kernels import Selection

MAX_TABULATED_UNITS = 8
"""Largest system whose directed set partitions are all evaluated in one array.

A system of 8 units has 510,313 directed set partitions; one of 9 units has
4,419,572, and each further unit multiplies the count by nine or more.
"""

MAX_STREAMED_UNITS = 20
"""Largest system searched by this module.

Above :data:`MAX_TABULATED_UNITS` units the partitions are found by
:mod:`pyphi.formalism.iit4._system_dp` or, where it declines, evaluated in
blocks of at most :data:`_MAX_ROWS_PER_BLOCK`. Sets of units are ``uint32``
bitmasks.
"""

MAX_KEPT_ROWS = 1_000_000
"""Largest number of partitions kept while they are evaluated in blocks.

A search that would keep more is abandoned in favour of the general one. That
happens when very many partitions tie with the least normalized φ.
"""

_SET_PARTITIONS_PER_BLOCK = 4096
"""Largest number of set partitions evaluated in one block."""

_MAX_ROWS_PER_BLOCK = 262_144
"""Largest number of directed partitions evaluated in one block.

Counting directed partitions rather than set partitions bounds the memory that
a block needs, because a set partition with k parts has about 3ᵏ of them.
"""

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
    """An exhaustive search would evaluate more partitions than the caller allows."""


@contextmanager
def fallback_limit(rows: int | None) -> Iterator[None]:
    """Limit how many partitions exhaustive searches may evaluate in this context.

    The limit covers the evaluation in blocks and the general search together,
    over all the pairs of specified states. A search that would exceed it raises
    :exc:`FallbackLimitReached`.

    Parameters
    ----------
    rows : int or None
        The largest number of partitions, or ``None`` for no limit.
    """
    token = _FALLBACK_ROWS.set(rows)
    try:
        yield
    finally:
        _FALLBACK_ROWS.reset(token)


def charge_general_fallback(n_units: int) -> None:
    """Count a full enumeration by the general search against the caller's limit.

    Raises
    ------
    FallbackLimitReached
        If fewer partitions remain than a system of ``n_units`` units has.
    """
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
    """Whether this search gives the same result as the general search.

    It does for an unpartitioned system of 2 to :data:`MAX_STREAMED_UNITS` units
    under the directed set partition scheme, when partitions are compared by the
    generalized intrinsic difference (alone, or as the partition measure of the
    intrinsic information) and every component of ``sia_tie_resolution`` is a
    built-in one. Above :data:`MAX_TABULATED_UNITS` units, normalized φ must also
    be the first component.
    """
    partition_measure = getattr(system_measure, "partition_measure", None)
    strategy = _strategy_components(config.formalism.iit.sia_tie_resolution)
    n_units = len(system.unit_indices)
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


def _config_supports_fast_system_kernel() -> tuple[bool, tuple[str, ...]]:
    """Whether the configuration allows this search, and its tie-resolution rule."""
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    iit = config.formalism.iit
    if not (
        iit.version.startswith("IIT_4_0")
        and _kernels.enabled()
        and iit.system_partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types.get("DIRECTED_SET_PARTITION")
        is directed_set_partitions
    ):
        return False, ()
    name = iit.system_phi_measure
    measure = composite_measures.get(name) or state_aware_measures.get(name)
    partition_measure = getattr(measure, "partition_measure", None)
    if (partition_measure or measure) is not generalized_intrinsic_difference:
        return False, ()
    strategy = _strategy_components(iit.sia_tie_resolution)
    if not (strategy and set(strategy) <= _SUPPORTED_STRATEGIES):
        return False, ()
    return True, strategy


def config_uses_tabulated(n_units: int) -> bool:
    """Whether every partition of ``n_units`` units is evaluated in one array.

    The answer is for an unpartitioned system under the active configuration.
    """
    if not (2 <= n_units <= MAX_TABULATED_UNITS):
        return False
    ok, _strategy = _config_supports_fast_system_kernel()
    return ok


def config_uses_dp(n_units: int) -> bool:
    """Whether a system of ``n_units`` units is searched by dynamic programming.

    The answer is for an unpartitioned system under the active configuration, on
    the same conditions as :func:`applicable`. :mod:`pyphi.cost` uses it to estimate
    the work without constructing a :class:`~pyphi.system.System`.
    """
    if not (MAX_TABULATED_UNITS < n_units <= MAX_STREAMED_UNITS):
        return False
    ok, strategy = _config_supports_fast_system_kernel()
    return ok and strategy[0] == "NORMALIZED_PHI"


# ---- enumeration ----


def _part_directions_count(n_parts: int) -> int:
    """Return the number of distinct directed partitions of an ``n_parts`` partition."""
    return 3**n_parts - 2 ** (n_parts + 1) + 2


def _directed_set_partition_count(n_units: int, include_total: bool) -> int:
    """Return the number of distinct directed set partitions of ``n_units`` units."""
    return combinatorics.directed_set_partition_count(
        n_units, include_total=include_total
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
    """Yield the directed set partitions in order, in blocks of limited size."""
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


_register_cache(_FunctoolsCacheAdapter("kernel.system_partition_table", partition_table))


def cut_matrix(severed: NDArray[np.integer], n_units: int) -> NDArray[np.int_]:
    """Return the cut matrix of one directed partition.

    Entry ``[a, b]`` is 1 when the connection from unit a to unit b is
    severed, as in :class:`pyphi.models.partitions.EdgeCut`.
    """
    sources = np.arange(n_units)[:, None]
    return ((np.asarray(severed, dtype=np.int64)[None, :] >> sources) & 1).astype(int)


# ---- evaluation ----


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
    if alphabet_sizes is None:
        return np.bitwise_count(severed).sum(axis=1, dtype=np.int64).astype(float)
    return _kernels.mixed_cut_weights(severed, alphabet_sizes, retained=False)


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
    return tuple(int(sizes[i]) for i in system.unit_indices)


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
        Whether the rows stand for an evaluation of every partition.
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
        units = tuple(system.unit_indices)
        tables = _kernels.factor_tables(system)
        self._alphabet_sizes = _system_alphabet_sizes(system)
        self.replay = scores.Replay(system, specified_states)
        self.exact_products = tables.exact_products
        use_compact = (
            len(system.substrate.factored_tpm.alphabet_sizes)
            > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
        )
        self._directions: list[tuple[float, float, NDArray[np.float64]]] = []
        self.requires_scalar = False
        for direction, state in specified_states.items():
            rep = (
                ra.compact_repertoire(system, direction, units, units)
                if use_compact
                else ra.repertoire(system, direction, units, units).squeeze()
            )
            factors = tables.severed_factors(direction, state)
            # Every cut averages a slice containing the intact cell. If
            # those cells are positive, so is every partitioned product.
            # Rescale all columns together before a product loses precision.
            if (direction == Direction.CAUSE and tables.cause_tails) or (
                np.all(factors[:, 0] > 0.0)
                and float(np.prod(factors.min(axis=1))) < ra._SMALLEST_NORMAL
            ):
                factors = tables.severed_factors(direction, state, rescale=True)
                if float(np.prod(factors.min(axis=1))) < ra._SMALLEST_NORMAL:
                    self.requires_scalar = True
                probability = float(np.prod(factors[:, 0]))
            else:
                probability = float(
                    ra.forward_probability(system, direction, units, units, state)
                )
            self._directions.append((float(rep[state]), probability, factors))

    def loss(self, row: NDArray[np.integer]) -> scores.Loss:
        """Return the exact φ of one directed partition, given its severed inputs."""
        units = self.replay.system.unit_indices
        return self.replay.edges(
            frozenset(
                (source, target)
                for target, mask in zip(units, row.tolist(), strict=True)
                for bit, source in enumerate(units)
                if mask & (1 << bit)
            )
        )

    def crowded_losses(
        self,
        severed: NDArray[np.integer],
        rows: NDArray[np.intp],
        fallback: Callable[[int], scores.Loss],
    ) -> Callable[[int], scores.Loss]:
        """Return a function giving the exact φ of a row, sharing repeated products.

        Returns ``fallback`` when few rows are close to the minimum or the products
        cannot be indexed.
        """
        if (
            len(rows) < 32
            or self._alphabet_sizes is not None
            or severed.shape[1] > 14
            or self.replay.laws[0].tables.cause_tails
        ):
            return fallback
        losses: list[scores.Loss] = []
        inverse = np.empty(len(rows), dtype=np.intp)
        for offset in range(0, len(rows), 4096):
            batch = rows[offset : offset + 4096]
            unique, indices = self.replay.binary_losses(severed[batch])
            inverse[offset : offset + len(batch)] = indices + len(losses)
            losses.extend(unique)
        return scores.GroupedReplay(rows, losses, inverse, fallback)

    def stop(
        self, severed: NDArray[np.integer], signed: NDArray[np.float64]
    ) -> int | None:
        """Return the first row whose φ is proved zero or negative, or ``None``.

        Values too close to zero to decide are first replaced by exact ones.
        """
        if self.exact_products:
            return _kernels.first_reducible(signed)
        for row in np.flatnonzero(signed <= scores.GUARD):
            if signed[row] >= -scores.GUARD:
                signed[row] = self.loss(severed[row]).raw_value()
            if signed[row] <= 0:
                return int(row)
        return None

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
    """Evaluate every directed partition, up to the first that stops the search."""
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
        stop = evaluator.stop(severed, signed_phi)
        if stop is not None:
            n_evaluated = stop + 1
    return _Rows(
        severed=severed[:n_evaluated],
        signed_phi=signed_phi[:n_evaluated],
        blocks=blocks,
        complete=n_evaluated == len(signed_phi),
    )


def _streamed_rows(evaluator: _Evaluator, n_units: int) -> _Rows | None:
    """Evaluate the directed partitions in blocks and keep those that could be selected.

    Returns
    -------
    _Rows or None
        The partitions that could be selected, in enumeration order, or ``None``
        if there are more than :data:`MAX_KEPT_ROWS`.

    Notes
    -----
    The rows and their values are the same as in one table of all partitions, in
    the same order, so the search stops at the same row. A row is dropped only
    when its normalized φ exceeds a bound that no selected row can exceed:

    - the minimum and its ties have the least normalized φ,
    - the runner-up has the least strictly larger normalized φ,
    - the partition margin is measured to the least normalized φ among the
      other rows.

    Let v be the least normalized φ seen that exceeds the least by more than four
    times the roundoff guard, scaled by one plus the least. All rows up to
    :func:`._system_dp.runner_up_ceiling` applied to v are kept. The bound only
    falls as rows arrive, so a row dropped under an earlier bound is never needed
    later.
    """
    tolerance = scores.GUARD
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
                stop = evaluator.stop(severed, signed_phi)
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


def find_minimum_partition(
    system: Any,
    specified_states: dict[Direction, tuple[int, ...]],
) -> Selection | None:
    """Find the minimum partition of a system for given specified states.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`applicable` holds.
    specified_states : dict[Direction, tuple[int, ...]]
        The specified cause state, effect state or both. Integrated information
        is the minimum over the directions given (Albantakis et al. 2023, Eq. 21).

    Returns
    -------
    Selection or None
        The selected partitions, or ``None`` if a positive product may underflow
        even after rescaling or too many partitions tie to keep them all. The
        general search then evaluates the partitions in order.

    Notes
    -----
    Ties are resolved as in the general search. With ``shortcircuit_sia``, only
    the partitions up to the first over which signed φ is zero or negative can be
    selected; that partition has the least possible normalized φ, zero. The total
    cut is the first candidate when ``system_partition_include_total`` is set.
    """
    units = tuple(system.unit_indices)
    n_units = len(units)
    evaluator = _Evaluator(system, specified_states)
    if evaluator.requires_scalar:
        return None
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
            return TotalCut(units, unit_labels=system.unit_labels)
        return DirectedSetPartition(
            units,
            cut_matrix(severed[row], n_units),
            set_partition=[list(block) for block in blocks],
            unit_labels=system.unit_labels,
        )

    # Compare in ascending global unit order for runner-up ties, and in the
    # system's canonical frame when PARTITION_LEX breaks ties among winning cuts.
    order = np.argsort(units)
    sources = (np.uint32(1) << order.astype(np.uint32))[:, None]

    def lex_key(row: int) -> bytes:
        return ((sources & severed[int(row), order]) != 0).tobytes()

    def canonical_lex_keys(rows_idx: NDArray[np.intp]) -> list[Any]:
        from pyphi.automorphism import canonical_partition_key_fn

        key_fn = canonical_partition_key_fn(
            system,
            state_pair=(
                specified_states.get(Direction.CAUSE),
                specified_states.get(Direction.EFFECT),
            ),
        )
        return [key_fn(partition(int(row))) for row in rows_idx]

    keys = {
        "NORMALIZED_PHI": lambda rows: normalized[rows],
        "NEGATIVE_NORMALIZED_PHI": lambda rows: -normalized[rows],
        "SIGNED_NORMALIZED_PHI": lambda rows: signed_normalized[rows],
        "PHI": lambda rows: phi[rows],
        "NEGATIVE_PHI": lambda rows: -phi[rows],
        "PARTITION_LEX": canonical_lex_keys,
    }
    strategy = config.formalism.iit.sia_tie_resolution

    floor = float(normalized.min())
    close = np.flatnonzero(normalized <= floor + scores.GUARD * max(1, floor))

    @functools.cache
    def scalar_loss(row: int) -> scores.Loss:
        return evaluator.loss(severed[row])

    replay = evaluator.crowded_losses(severed, close, scalar_loss)
    ties = _kernels.resolve_rows(strategy, n_evaluated, keys, replay=replay)
    winner = int(ties[0])

    runner_up = None
    runner_up_gap: float | None = None
    zero_margin = False
    nearest: Iterable[Any] = ()
    if rows.complete:
        name = sia_runner_up_strategy(strategy)
        ranking = keys[name](np.arange(n_evaluated, dtype=np.intp))
        runner_up = scores.runner_row(ranking, winner, name, replay, lex_key)
        if runner_up is not None:
            a, b = float(ranking[winner]), float(ranking[runner_up])
            if not (a == b == 0.0) and abs(b - a) <= scores.GUARD * max(1, abs(a)):
                runner_up_gap = (
                    replay(runner_up).key(name).difference(replay(winner).key(name))
                )
        neighbors = _kernels.nearest_rows(signed_normalized, winner)
        if isinstance(replay, scores.GroupedReplay):
            peer = replay.peer(winner)
            if peer is not None:
                # A distinct directed partition with identical exact products
                # and cut weight proves the normalized margin is identically 0.
                zero_margin = True
                if len(neighbors) > 1:
                    i = int(neighbors.searchsorted(peer))
                    if i < len(neighbors) and neighbors[i] == peer:
                        neighbors[0], neighbors[i] = neighbors[i], neighbors[0]
        nearest = _kernels.LazyPartitions(neighbors, partition)
    return Selection(
        ties=_kernels.LazyPartitions(ties, partition),
        signed_phi=tuple(float(signed_phi[row]) for row in ties),
        runner_up=None if runner_up is None else partition(runner_up),
        nearest=nearest,
        complete=rows.complete,
        replay=evaluator.replay,
        runner_up_gap=runner_up_gap,
        zero_margin=zero_margin,
    )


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
