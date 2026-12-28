# pyright: strict
"""Heuristic search for partitions with low φ, for large systems and mechanisms.

These searches are used when ``config.formalism.iit.mip_search`` is
``"UPPER_BOUND"``. They evaluate a selection of partitions instead of proving
which one is the minimum. Each φ they report is exact for a valid partition of
the configured scheme. For a fixed specified state, its normalized φ is
therefore an upper bound on that of the minimum partition. φ itself need not be
an upper bound, because the minimum partition is the one with the least
normalized φ. For a system, normalized φ here is the value before the
intrinsic-information requirement, which can change the order of the values.

*Systems* (:func:`find_system_mip`). A partition is evaluated from a table for
each unit over the sets of its own inputs, so sparsely connected systems can be
large. The search starts from the cuts of single units, from divisions
suggested by how strongly each connection affects the probabilities, from the
partition into single units and from three random partitions with a fixed seed.
It improves the best of them by one change at a time: changing the direction of
a part, moving or separating a unit, or merging two parts. For binary units
arranged in a cycle it also tries three consecutive blocks.

*Systems with more than* :data:`DENSE_STATE_LIMIT` *states*
(:func:`factored_sia`). The specified states are found by variable elimination
over the units' own tables, without an array over all states, and the search for
a partition is the same. Whatever ``mip_search`` is,
:func:`pyphi.formalism.iit4.system_intrinsic_specification` finds the specified
states of a large system in this way too, and accepts them only if they are
proved to be the unique maxima.

*Mechanisms* (:func:`search_mechanism_mip`). The search first finds the best
partition that divides the units at the earlier end of the connections into two
blocks. It considers every division of up to 14 units, and a selection above. It
then tries single units as blocks, and improves the best candidates by one
change at a time. For causes it also tries severing all the inputs of one
mechanism unit. Mechanism and purview have at most :data:`MAX_MECHANISM_UNITS`
units each.

Because the searches are not exhaustive, ``partition_margin`` is ``None`` and
tied partitions are not reported.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi import utils
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.distribution import pointwise_mutual_information_vector
from pyphi.models import NullResultReason
from pyphi.models import RepertoireIrreducibilityAnalysis
from pyphi.models import StateSpecification
from pyphi.models import SystemStateSpecification
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

from . import _kernels
from . import _separable_mip
from ._kernels import MechanismFactors

# Part-direction codes for directed set partitions (Albantakis et al. 2023, Eq. 16).
_CAUSE_DIR = 0
_EFFECT_DIR = 1
_COMPLETE_DIR = 2
_ALL_DIRS = (_CAUSE_DIR, _EFFECT_DIR, _COMPLETE_DIR)
_TWO_BLOCK_DIRS = (
    [_CAUSE_DIR, _EFFECT_DIR],
    [_EFFECT_DIR, _CAUSE_DIR],
    [_COMPLETE_DIR, _COMPLETE_DIR],
)

MAX_MECHANISM_UNITS = 16
"""Largest mechanism or purview size searched by :func:`search_mechanism_mip`."""

_EXACT_TWO_BLOCK_MAX_SOURCES = 14
"""Largest number of sources for which every division into two blocks is tried."""

_CutKey = tuple[float, float, float]


# ============================================================================
# Shared comparison helpers
# ============================================================================


def _cut_key(signed_norm: float, signed_phi: float) -> _CutKey:
    """Return the key that ranks partitions: least normalized φ, then largest φ."""
    clamped_norm = float(utils.positive_part(signed_norm))
    clamped_phi = float(utils.positive_part(signed_phi))
    return (clamped_norm, signed_norm, -clamped_phi)


def _strictly_better(cand: _CutKey, incumbent: _CutKey, tol: float) -> bool:
    """Whether ``cand`` ranks before ``incumbent`` by more than ``tol``."""
    if cand[0] < incumbent[0] - tol:
        return True
    if abs(cand[0] - incumbent[0]) <= tol:
        if cand[1] < incumbent[1] - tol:
            return True
        if abs(cand[1] - incumbent[1]) <= tol and cand[2] < incumbent[2] - tol:
            return True
    return False


# ============================================================================
# System MIP upper-bound search (DIRECTED_SET_PARTITION)
# ============================================================================


def system_applicable(
    system: Any,
    partition_scheme: str,
    system_measure: Any,
    directions: Sequence[Direction],
) -> bool:
    """Whether :func:`find_system_mip` can be used for this system and these options."""
    if not (_kernels.enabled() and _kernels.supports(system)):
        return False
    if partition_scheme != "DIRECTED_SET_PARTITION":
        return False
    if system_partition_types["DIRECTED_SET_PARTITION"] is not directed_set_partitions:
        return False
    partition_distance = getattr(system_measure, "partition_measure", None)
    if (partition_distance or system_measure) is not generalized_intrinsic_difference:
        return False
    if len(system.unit_indices) < 2:
        return False
    return bool(directions) and set(directions) <= set(Direction.both())


def config_uses_upper_bound(n_units: int) -> bool:
    """Whether a system of ``n_units`` units is searched heuristically.

    The answer depends on the active configuration alone, with the same conditions
    as :func:`system_applicable`. :mod:`pyphi.cost` uses it to estimate the work
    without constructing a :class:`~pyphi.system.System`.
    """
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    iit = config.formalism.iit
    if not (
        n_units >= 2
        and iit.version.startswith("IIT_4_0")
        and iit.mip_search == "UPPER_BOUND"
        and _kernels.enabled()
        and iit.system_partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types.get("DIRECTED_SET_PARTITION")
        is directed_set_partitions
    ):
        return False
    name = iit.system_phi_measure
    measure = composite_measures.get(name) or state_aware_measures.get(name)
    partition_measure = getattr(measure, "partition_measure", None)
    return (partition_measure or measure) is generalized_intrinsic_difference


def estimate_factored_spec_entries(
    substrate: Any,
    indices: Sequence[int],
) -> int | None:
    """Count the table entries needed to find a large system's specified states.

    The order of elimination is planned as in
    :func:`factored_system_intrinsic_specification`, but no table is allocated.

    Parameters
    ----------
    substrate : pyphi.substrate.Substrate
        The substrate.
    indices : Sequence[int]
        The units of the system.

    Returns
    -------
    int or None
        ``None`` if every order found needs a table above the size limit, or if the
        configuration does not support this method.
    """
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    if not _kernels.enabled():
        return None
    spec_name = config.formalism.iit.specification_measure
    spec_measure = composite_measures.get(spec_name) or state_aware_measures.get(
        spec_name
    )
    spec_dist = getattr(spec_measure, "partition_measure", None)
    if (spec_dist or spec_measure) is not generalized_intrinsic_difference:
        return None

    ftpm = substrate.factored_tpm
    index_set = frozenset(indices)
    alphabet = ftpm.alphabet_sizes
    sizes: dict[Any, int] = {("m", u): int(alphabet[u]) for u in indices}
    scopes = [
        tuple(("m", p) for p in ftpm.parents(u) if p in index_set) for u in indices
    ]
    return ra.elimination_work_entries(scopes, sizes, ra.MAX_FORWARD_ARRAY_ENTRIES)


_LN2 = math.log(2.0)
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)

DENSE_STATE_LIMIT = 2**24
"""Number of system states above which no array over all states is stored.

The specified states are then found by variable elimination over the units' own
tables.
"""

_DENSE_CAUSE_CACHE_LIMIT = DENSE_STATE_LIMIT

_MAX_EFFECT_ASTAR_POPS = 64
"""Largest number of effect states evaluated in order of decreasing probability.

If they do not settle which effect state is specified, the best of them is
improved by changing one unit at a time.
"""


type _Likelihood = NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int64]]


def _cause_factors(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
) -> tuple[list[tuple[_Likelihood, tuple[Any, ...]]], dict[Any, int]]:
    """Collect likelihoods of the observed letters and label their inputs."""
    sizes: dict[Any, int] = {("m", u): int(tables.alphabet_sizes[u]) for u in units}
    factors: list[tuple[_Likelihood, tuple[Any, ...]]] = [
        (
            tables.cause_tails[unit]
            if unit in tables.cause_tails
            else tables.cause_likelihood(unit),
            tuple(("m", u) for u in tables.cause_inputs[unit]),
        )
        for unit in units
    ]
    return factors, sizes


_ELIMINATION_LIMIT = (
    "the specified cause posterior is infeasible at this size because "
    "the elimination table exceeds the entry limit"
)


def _cause_log_likelihood(
    factors: Sequence[tuple[_Likelihood, tuple[Any, ...]]], at: dict[Any, int]
) -> float:
    """Return the log probability of the current state given a selected cause state.

    Adding the log posterior to the log normalizer can turn a certain
    outcome into a probability above or below one. The cells used for elimination
    are read instead, including any separately stored exponents.
    """
    terms: list[float] = []
    for cells, axes in factors:
        index = tuple(at[v] for v in axes)
        if isinstance(cells, tuple):
            value = float(cells[0][index])
            exponent = int(cells[1][index])
        else:
            value = float(cells[index])
            exponent = 0
        if value == 0:
            return -math.inf
        terms.append(math.log(value) + exponent * _LN2)
    return math.fsum(terms)


def _cause_log_posterior_at(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    state: tuple[int, ...],
) -> tuple[float, float] | None:
    """Return the log posterior and log likelihood of a given cause state."""
    factors, sizes = _cause_factors(units, tables)
    at = dict(zip(sizes, state, strict=True))
    log_prob = _cause_log_likelihood(factors, at)
    if log_prob == -math.inf:
        return -math.inf, -math.inf
    result = ra.contract_log_posteriors(factors, sizes, at=at)
    if result is None:
        return None
    return result[0], log_prob


def _cause_selectivity_factored(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    state: tuple[int, ...],
) -> float | None:
    """Compute the posterior probability of a given cause state by elimination."""
    result = _cause_log_posterior_at(units, tables, state)
    return None if result is None else math.exp(result[0])


class _SparseDirection(NamedTuple):
    """Per-unit cut probabilities and log ratios for one specified state."""

    selectivity: float
    log_prob: float
    log_tables: list[NDArray[np.float64]]
    losses: list[NDArray[np.float64]]
    inputs: list[tuple[int, ...]]
    input_masks: list[int]
    full_losses: list[float]

    def mask(self, j: int, severed: int) -> int:
        """Index by the severed inputs that actually reach unit j."""
        mask = 0
        for bit, src in enumerate(self.inputs[j]):
            if (severed >> src) & 1:
                mask |= 1 << bit
        return mask

    def loss(self, j: int, severed: int) -> float:
        """Return log2(p_j / q_j) for the given cut."""
        # Most cuts of a sparse input set keep it whole or lose it
        # entirely. Only partial cuts need a global-to-local index.
        inputs = self.input_masks[j]
        removed = severed & inputs
        if not removed:
            return 0.0
        if removed == inputs:
            return self.full_losses[j]
        return float(self.losses[j][self.mask(j, removed)])

    def score(self, severed: Sequence[int]) -> float:
        """Sum the unit log ratios before weighting by selectivity."""
        if not math.isfinite(self.log_prob):
            return 0.0
        return self.selectivity * math.fsum(
            self.loss(j, cut) for j, cut in enumerate(severed)
        )


class _PartitionEvalState:
    """A directed set partition with running sums, to evaluate small changes to it."""

    __slots__ = (
        "block_count",
        "block_weight",
        "blocks",
        "c_eff",
        "dirs",
        "e_mask",
        "e_weight",
        "loss_sum",
        "s_diag",
        "unit_block",
        "unit_loss",
    )

    def __init__(
        self,
        ev: _SparseSystemEvaluator,
        blocks: list[int],
        dirs: list[int],
    ) -> None:
        self.blocks = blocks
        self.dirs = dirs
        n = ev.n
        self.unit_block = [0] * n
        self.block_count: list[int] = []
        self.block_weight: list[float] = []
        e_mask = 0
        e_weight = 0.0
        c_eff = 0
        s_diag = 0.0
        unit_bits = ev.unit_bits
        for bi, (mask, d) in enumerate(zip(blocks, dirs, strict=True)):
            cnt = mask.bit_count()
            if ev.is_binary:
                wt = float(cnt)
            else:
                wt = 0.0
            rem = mask
            while rem:
                lsb = rem & -rem
                u = lsb.bit_length() - 1
                self.unit_block[u] = bi
                if not ev.is_binary:
                    wt += unit_bits[u]
                rem ^= lsb
            self.block_count.append(cnt)
            self.block_weight.append(wt)
            s_diag += cnt * wt
            if d != _CAUSE_DIR:
                e_mask |= mask
                e_weight += wt
            if d == _EFFECT_DIR:
                c_eff += cnt
        self.e_mask = e_mask
        self.e_weight = e_weight
        self.c_eff = c_eff
        self.s_diag = s_diag

        severed = _blocks_to_severed(blocks, dirs, n)
        self.unit_loss: list[list[float]] = []
        self.loss_sum: list[float] = []
        for data in ev.directions.values():
            terms = [data.loss(j, cut) for j, cut in enumerate(severed)]
            self.unit_loss.append(terms)
            self.loss_sum.append(math.fsum(terms))


class _SparseSystemEvaluator:
    """Evaluates φ over system partitions from a table for each unit.

    The table of a unit with m inputs has 2ᵐ entries, one per set of severed
    inputs.
    """

    def __init__(
        self,
        system: Any,
        specified_states: dict[Direction, tuple[int, ...]],
        *,
        tables: _kernels.FactorTables | None = None,
        precomputed: dict[Direction, tuple[float, float]] | None = None,
    ) -> None:
        self.units: tuple[int, ...] = tuple(system.unit_indices)
        self.n: int = len(self.units)
        self.full_mask: int = (1 << self.n) - 1
        pos = {u: i for i, u in enumerate(self.units)}
        tables = _kernels.factor_tables(system) if tables is None else tables
        all_sizes = tables.alphabet_sizes
        n_states = math.prod(int(all_sizes[u]) for u in self.units)
        self.is_binary: bool = all(int(all_sizes[u]) == 2 for u in self.units)
        self.unit_bits: tuple[float, ...] = tuple(
            1.0 if self.is_binary else math.log2(int(all_sizes[u])) for u in self.units
        )
        self.total_bits: float = sum(self.unit_bits)
        self.directions: dict[Direction, _SparseDirection] = {}
        out_sets: list[set[int]] = [set() for _ in range(self.n)]
        adj_masks = [0] * self.n
        for direction, state in specified_states.items():
            losses: list[NDArray[np.float64]] = []
            log_tables: list[NDArray[np.float64]] = []
            unit_in_bits: list[tuple[int, ...]] = []
            log_prob = 0.0
            for idx_u, u in enumerate(self.units):
                powers = None
                if direction == Direction.EFFECT:
                    tbl = tables.effect_table(u)[:, state[idx_u]]
                    inps = tables.effect_inputs[u]
                else:
                    kept = tuple(state[pos[inp]] for inp in tables.cause_inputs[u])
                    if u in tables.cause_tails:
                        tbl, powers = tables.cause_subset_powers(u, kept)
                    else:
                        tbl = tables.cause_table(u, kept)
                    inps = tables.cause_inputs[u]
                arr = np.ascontiguousarray(tbl, dtype=np.float64)
                p0 = float(arr[0])
                shift = 0
                if p0 > 0.0 and float(arr.min()) < _SMALLEST_NORMAL:
                    # Every mean includes the positive intact cell. Scale
                    # before averaging, then undo the shift in log space.
                    # Even the least subnormal times 2**512 stays normal
                    # after division by the size of any input array.
                    shift = 512
                    if direction == Direction.EFFECT:
                        raw = tables.effect_likelihood(u, state[idx_u])
                        kept = tuple(tables.state[i] for i in inps)
                    else:
                        raw = tables.cause_likelihood(u)
                        kept = tuple(state[pos[i]] for i in inps)
                    arr = _kernels.subset_table(np.ldexp(raw, shift), kept)
                if p0 > 0.0:
                    log_arr = np.log(arr)
                    loss = pointwise_mutual_information_vector(float(arr[0]), arr)
                    if powers is not None:
                        log_arr += powers * _LN2
                        loss = loss + (powers[0] - powers)
                    elif shift:
                        log_arr -= shift * _LN2
                else:
                    with np.errstate(divide="ignore"):
                        log_arr = np.log(arr)
                    if powers is not None:
                        log_arr += powers * _LN2
                    loss = np.zeros_like(arr)
                in_bits = tuple(pos[inp] for inp in inps)
                # A positive intact cell occurs in every averaged slice.
                # Compute the finite ratio before summing across units,
                # avoiding cancellation between large negative logarithms.
                losses.append(loss)
                log_tables.append(log_arr)
                unit_in_bits.append(in_bits)
                for src_pos in in_bits:
                    out_sets[src_pos].add(idx_u)
                    adj_masks[src_pos] |= 1 << idx_u
                    adj_masks[idx_u] |= 1 << src_pos
                log_prob = -math.inf if p0 <= 0.0 else log_prob + math.log(p0)
                if powers is not None:
                    log_prob += int(powers[0]) * _LN2

            if precomputed is not None and direction in precomputed:
                sel, log_prob = precomputed[direction]
            elif direction == Direction.EFFECT or log_prob == -math.inf:
                # An impossible history needs neither elimination nor a dense fallback.
                sel = math.exp(log_prob)
            elif n_states <= _DENSE_CAUSE_CACHE_LIMIT:
                sel_rep = (
                    ra.compact_repertoire(system, direction, self.units, self.units)
                    if len(tables.alphabet_sizes) > ra.MAX_REPERTOIRE_SUBSTRATE_SIZE
                    else ra.repertoire(
                        system, direction, self.units, self.units
                    ).squeeze()
                )
                sel = float(sel_rep[state])
            else:
                factored_sel = _cause_selectivity_factored(self.units, tables, state)
                if factored_sel is None:
                    raise ValueError(_ELIMINATION_LIMIT)
                sel = factored_sel
            self.directions[direction] = _SparseDirection(
                sel,
                log_prob,
                log_tables,
                losses,
                unit_in_bits,
                [sum(1 << src for src in inputs) for inputs in unit_in_bits],
                [float(row[-1]) for row in losses],
            )

        self.out_adj: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(s)) for s in out_sets
        )
        self.adj_masks: tuple[int, ...] = tuple(adj_masks)

    def _capacity(self, severed: Sequence[int]) -> float:
        if self.is_binary:
            return float(sum(mask.bit_count() for mask in severed))
        total = 0.0
        bits = self.unit_bits
        for mask in severed:
            rem = mask
            while rem:
                lsb = rem & -rem
                total += bits[lsb.bit_length() - 1]
                rem ^= lsb
        return total

    def cap_from_moments(self, c_eff: int, e_weight: float, s_diag: float) -> float:
        """Return the capacity, the maximum possible φ, from sums over the parts."""
        return c_eff * e_weight + (self.n - c_eff) * self.total_bits - s_diag

    def eval_direction_cut(
        self, direction: Direction, severed: Sequence[int]
    ) -> tuple[float, float, float]:
        """Return (selectivity, log probability, log cut probability)."""
        data = self.directions[direction]
        log_q = math.fsum(
            float(data.log_tables[j][data.mask(j, cut)]) for j, cut in enumerate(severed)
        )
        return data.selectivity, data.log_prob, log_q

    def eval_delta(
        self,
        state: _PartitionEvalState,
        new_cap: float,
        updates: Sequence[tuple[int, int]],
    ) -> tuple[float, float]:
        """Evaluate a changed partition by updating only the units it affects.

        Returns normalized φ and φ, before the positive-part operator.
        """
        if new_cap <= 0.0:
            return (math.inf, math.inf)
        best_signed = math.inf
        for i, data in enumerate(self.directions.values()):
            value = 0.0
            if math.isfinite(data.log_prob):
                total = state.loss_sum[i]
                old = state.unit_loss[i]
                for j, cut in updates:
                    total += data.loss(j, cut) - old[j]
                value = data.selectivity * total
            best_signed = min(best_signed, value)
        return (best_signed / new_cap, best_signed)

    def eval_severed(self, severed: Sequence[int]) -> tuple[float, float]:
        """Return normalized φ and φ for the severed inputs of each unit.

        Both are values before the positive-part operator.
        """
        cap = self._capacity(severed)
        if cap <= 0.0:
            return (math.inf, math.inf)
        best = min(data.score(severed) for data in self.directions.values())
        return (best / cap, best)

    def uniform_cycle(self, successor: Sequence[int]) -> bool:
        """Whether each unit's only input is its predecessor, with equal losses."""
        return all(
            data.inputs[dst] == (src,)
            and np.array_equal(data.losses[dst], data.losses[0])
            for data in self.directions.values()
            for src, dst in enumerate(successor)
        )

    def sensitivity_matrix(self) -> NDArray[np.float64]:
        """Return how much severing each single connection changes log probability."""
        w = np.zeros((self.n, self.n), dtype=np.float64)
        for data in self.directions.values():
            for dst, inputs in enumerate(data.inputs):
                for bit, src in enumerate(inputs):
                    w[src, dst] += abs(float(data.losses[dst][1 << bit]))
        return w / max(1, len(self.directions))


def _blocks_to_severed(blocks: Sequence[int], dirs: Sequence[int], n: int) -> list[int]:
    """Return the severed inputs of each unit under a directed set partition."""
    full = (1 << n) - 1
    e_union = 0
    for b, d in zip(blocks, dirs, strict=True):
        if d in (_EFFECT_DIR, _COMPLETE_DIR):
            e_union |= b
    severed = [0] * n
    for b, d in zip(blocks, dirs, strict=True):
        sev = (e_union & ~b) if d == _EFFECT_DIR else (full & ~b)
        rem = b
        while rem:
            lsb = rem & -rem
            severed[lsb.bit_length() - 1] = sev
            rem ^= lsb
    return severed


def _build_system_partition(
    units: tuple[int, ...],
    unit_labels: Any,
    blocks: Sequence[int] | None,
    dirs: Sequence[int] | None,
) -> EdgeCut:
    """Build the partition object from its parts, or the total cut if there are none."""
    if blocks is None or dirs is None:
        return TotalCut(units, unit_labels=unit_labels)
    n = len(units)
    severed = _blocks_to_severed(blocks, dirs, n)
    cut_matrix = np.zeros((n, n), dtype=int)
    for dst, mask in enumerate(severed):
        rem = mask
        while rem:
            lsb = rem & -rem
            cut_matrix[lsb.bit_length() - 1, dst] = 1
            rem ^= lsb
    parts = sorted(
        (tuple(pos for pos in range(n) if (b >> pos) & 1) for b in blocks),
        key=lambda part: part[0],
    )
    return DirectedSetPartition(
        units,
        cut_matrix,
        unit_labels=unit_labels,
        set_partition=tuple(parts),
    )


def _cycle_trials(
    ev: _SparseSystemEvaluator, w: NDArray[np.float64]
) -> Iterator[list[int]]:
    """Try three consecutive blocks along a cycle of strongest inputs.

    The blocks cut inputs, outputs, and both, in that order. This breaks
    two cycle edges. With the first two blocks spanning s units, splitting
    them evenly maximizes the number of severed potential links at
    2s(n − s) + floor(s²/4). A second shape isolates two adjacent units
    to avoid cutting extra inputs within a long middle block.
    """
    n = len(w)
    if n < 3:
        return

    # Ignore self-loops. Only use a cycle forced by the strongest inputs,
    # so permuting the units cannot break an ambiguous choice arbitrarily.
    off_diag = w.copy()
    np.fill_diagonal(off_diag, 0.0)
    peak = off_diag.max(axis=0)
    if np.any(peak <= 0.0):
        return
    possible = off_diag == peak
    counts = possible.sum(axis=0)
    successor = [-1] * n
    for _ in range(n):
        forced = np.flatnonzero(counts == 1)
        if not forced.size:
            return
        dst = int(forced[0])
        src = int(np.argmax(possible[:, dst]))
        successor[src] = dst
        counts -= possible[src]
        possible[src] = False

    # The assignment is a permutation. Reject disjoint cycles.
    order = [0]
    while successor[order[-1]] != 0:
        order.append(successor[order[-1]])
    if len(order) != n:
        return

    span = max(range(n - 1, 1, -1), key=lambda s: 2 * s * (n - s) + s * s // 4)
    bits = [1 << i for i in order] * 2
    full = (1 << n) - 1
    uniform = ev.uniform_cycle(successor)
    for left, end in dict.fromkeys(((span // 2, span), (1, n - 1))):
        for start in range(n):
            a = sum(bits[start : start + left])
            b = sum(bits[start + left : start + end])
            yield [a, b, full ^ a ^ b]
            if uniform:
                return


def _system_seeds(
    n: int, full: int, w_sym: NDArray[np.float64]
) -> list[tuple[list[int], list[int]]]:
    """List the partitions from which the search starts.

    These are the cuts of single units; the divisions along the ordering of units
    given by the second eigenvector of the graph Laplacian of the connection
    strengths (a Fiedler sweep); the groups that remain connected when weak
    connections are removed; the partition into single units; and three random
    partitions with a fixed seed.
    """
    seeds: list[tuple[list[int], list[int]]] = []
    # 1. All 3n single-unit directed cuts
    for u in range(n):
        bit = 1 << u
        rest = full ^ bit
        seeds.extend(([bit, rest], list(d)) for d in _TWO_BLOCK_DIRS)

    # 2. Fiedler spectral sweep cuts of symmetrized sensitivity graph
    deg = w_sym.sum(axis=1)
    _, eigvecs = np.linalg.eigh(np.diag(deg) - w_sym)
    order = np.argsort(eigvecs[:, 1])
    left_mask = 0
    for split in range(1, n):
        left_mask |= 1 << int(order[split - 1])
        right_mask = full ^ left_mask
        seeds.extend(([left_mask, right_mask], list(d)) for d in _TWO_BLOCK_DIRS)

    # 3. Weak-edge percolation components
    edges = sorted(
        (
            (float(w_sym[i, j]), i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if w_sym[i, j] > 0.0
        ),
        reverse=True,
    )
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen_parts: set[tuple[int, ...]] = set()
    for _weight, u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        parent[ru] = rv
        comps: dict[int, int] = {}
        for node in range(n):
            root = find(node)
            comps[root] = comps.get(root, 0) | (1 << node)
        blocks = sorted(comps.values())
        if 2 <= len(blocks) <= min(n, 6) and tuple(blocks) not in seen_parts:
            seen_parts.add(tuple(blocks))
            if len(blocks) <= 3:
                seeds.extend(
                    (blocks, list(dc))
                    for dc in itertools.product(_ALL_DIRS, repeat=len(blocks))
                )
            else:
                seeds.append((blocks, [_COMPLETE_DIR] * len(blocks)))
                seeds.append(
                    (
                        blocks,
                        [
                            _CAUSE_DIR if i % 2 == 0 else _EFFECT_DIR
                            for i in range(len(blocks))
                        ],
                    )
                )

    # 4. All-singletons (complete + alternating 2-coloring)
    all_sing = [1 << u for u in range(n)]
    seeds.append((all_sing, [_COMPLETE_DIR] * n))
    seeds.append(
        (all_sing, [_CAUSE_DIR if i % 2 == 0 else _EFFECT_DIR for i in range(n)])
    )
    seeds.append(
        (all_sing, [_EFFECT_DIR if i % 2 == 0 else _CAUSE_DIR for i in range(n)])
    )

    # 5. Deterministic seeded random multi-part starts
    rng = np.random.default_rng(0)
    for _ in range(3):
        k = int(rng.integers(2, min(4, n) + 1))
        assign = rng.integers(0, k, size=n)
        blocks_map: dict[int, int] = {}
        for u, group in enumerate(assign):
            g = int(group)
            blocks_map[g] = blocks_map.get(g, 0) | (1 << u)
        blocks = list(blocks_map.values())
        if len(blocks) >= 2:
            dirs = [int(x) for x in rng.integers(0, 3, size=len(blocks))]
            seeds.append((blocks, dirs))
    return seeds


_Move = tuple[_CutKey, list[int], list[int]]


def _mask_units(mask: int) -> list[int]:
    """Return unit positions whose bits are set in ``mask``."""
    out: list[int] = []
    rem = mask
    while rem:
        lsb = rem & -rem
        out.append(lsb.bit_length() - 1)
        rem ^= lsb
    return out


def _best_flip_move(
    ev: _SparseSystemEvaluator,
    state: _PartitionEvalState,
    best_key: _CutKey,
    tol: float,
) -> _Move | None:
    """Find the best change of the direction of one part."""
    cur_b = state.blocks
    cur_d = state.dirs
    full = ev.full_mask
    best_move: _Move | None = None
    for bi, old_d in enumerate(cur_d):
        mask = cur_b[bi]
        cnt = state.block_count[bi]
        wt = state.block_weight[bi]
        old_in_e = old_d != _CAUSE_DIR
        old_is_eff = old_d == _EFFECT_DIR
        block_units = _mask_units(mask)
        # Out-neighbors of this block in other EFFECT blocks (affected only if E changes)
        ext_eff: list[int] = []
        seen_ext: set[int] = set()
        for u in block_units:
            for dst in ev.out_adj[u]:
                j_bi = state.unit_block[dst]
                if j_bi != bi and cur_d[j_bi] == _EFFECT_DIR and dst not in seen_ext:
                    seen_ext.add(dst)
                    ext_eff.append(dst)

        for nd in _ALL_DIRS:
            if nd == old_d:
                continue
            new_in_e = nd != _CAUSE_DIR
            new_is_eff = nd == _EFFECT_DIR
            new_c_eff = state.c_eff + (
                cnt
                if (new_is_eff and not old_is_eff)
                else (-cnt if (old_is_eff and not new_is_eff) else 0)
            )
            new_ew = state.e_weight + (
                wt
                if (new_in_e and not old_in_e)
                else (-wt if (old_in_e and not new_in_e) else 0.0)
            )
            new_cap = ev.cap_from_moments(new_c_eff, new_ew, state.s_diag)
            new_e = (state.e_mask | mask) if new_in_e else (state.e_mask & ~mask)

            updates: list[tuple[int, int]] = []
            if new_is_eff != old_is_eff:
                b_sev = (new_e & ~mask) if new_is_eff else (full & ~mask)
                updates.extend((u, b_sev) for u in block_units)
            if new_in_e != old_in_e:
                for dst in ext_eff:
                    j_bi = state.unit_block[dst]
                    updates.append((dst, new_e & ~cur_b[j_bi]))

            sn, sp = ev.eval_delta(state, new_cap, updates)
            ck = _cut_key(sn, sp)
            if _strictly_better(ck, best_key, tol):
                best_key = ck
                nd_list = list(cur_d)
                nd_list[bi] = nd
                best_move = (ck, list(cur_b), nd_list)
    return best_move


def _best_relocate_or_split_move(
    ev: _SparseSystemEvaluator,
    state: _PartitionEvalState,
    best_key: _CutKey,
    tol: float,
) -> _Move | None:
    """Find the best move of one unit to another part or to a part of its own."""
    cur_b = state.blocks
    cur_d = state.dirs
    n = ev.n
    k = len(cur_b)
    full = ev.full_mask
    unit_bits = ev.unit_bits
    unit_block = state.unit_block
    best_move: _Move | None = None

    for u in range(n):
        bit = 1 << u
        wu = unit_bits[u]
        src_bi = unit_block[u]
        src_mask = cur_b[src_bi]
        src_without = src_mask ^ bit
        src_d = cur_d[src_bi]
        src_cnt = state.block_count[src_bi]
        src_wt = state.block_weight[src_bi]
        src_in_e = src_d != _CAUSE_DIR
        src_is_eff = src_d == _EFFECT_DIR
        # Only u and units that take u as an input can change their local_mask.
        neighbors_u = ev.out_adj[u]
        affected_u = neighbors_u if u in neighbors_u else (u, *neighbors_u)

        # Removing u from src_bi changes s_diag by:
        # (src_cnt - 1)*(src_wt - wu) - src_cnt*src_wt = wu - src_wt - src_cnt*wu
        base_s_diag = state.s_diag + (src_cnt - 1) * (src_wt - wu) - src_cnt * src_wt

        # Relocations into existing blocks
        if src_without != 0 or k > 2:
            for dst_bi in range(k):
                if dst_bi == src_bi:
                    continue
                dst_mask = cur_b[dst_bi]
                dst_d = cur_d[dst_bi]
                dst_cnt = state.block_count[dst_bi]
                dst_wt = state.block_weight[dst_bi]
                dst_in_e = dst_d != _CAUSE_DIR
                dst_is_eff = dst_d == _EFFECT_DIR

                new_dst_mask = dst_mask | bit
                new_s_diag = (
                    base_s_diag + (dst_cnt + 1) * (dst_wt + wu) - dst_cnt * dst_wt
                )
                new_c_eff = state.c_eff + int(dst_is_eff) - int(src_is_eff)
                new_ew = state.e_weight + (
                    wu
                    if (dst_in_e and not src_in_e)
                    else (-wu if (src_in_e and not dst_in_e) else 0.0)
                )
                new_cap = ev.cap_from_moments(new_c_eff, new_ew, new_s_diag)
                new_e = (state.e_mask | bit) if dst_in_e else (state.e_mask & ~bit)

                updates: list[tuple[int, int]] = []
                for j in affected_u:
                    if j == u:
                        j_b, j_d = new_dst_mask, dst_d
                    else:
                        j_bi = unit_block[j]
                        j_d = cur_d[j_bi]
                        if j_bi == src_bi:
                            j_b = src_without
                        elif j_bi == dst_bi:
                            j_b = new_dst_mask
                        else:
                            j_b = cur_b[j_bi]
                    j_sev = (new_e & ~j_b) if j_d == _EFFECT_DIR else (full & ~j_b)
                    updates.append((j, j_sev))

                sn, sp = ev.eval_delta(state, new_cap, updates)
                ck = _cut_key(sn, sp)
                if _strictly_better(ck, best_key, tol):
                    best_key = ck
                    nb = list(cur_b)
                    nd_list = list(cur_d)
                    nb[dst_bi] = new_dst_mask
                    if src_without == 0:
                        nb.pop(src_bi)
                        nd_list.pop(src_bi)
                    else:
                        nb[src_bi] = src_without
                    best_move = (ck, nb, nd_list)

        # Splits into a new singleton block {u}
        if src_without != 0 and k < n:
            split_s_diag = base_s_diag + wu
            for new_d in _ALL_DIRS:
                new_in_e = new_d != _CAUSE_DIR
                new_is_eff = new_d == _EFFECT_DIR
                new_c_eff = state.c_eff + int(new_is_eff) - int(src_is_eff)
                new_ew = state.e_weight + (
                    wu
                    if (new_in_e and not src_in_e)
                    else (-wu if (src_in_e and not new_in_e) else 0.0)
                )
                new_cap = ev.cap_from_moments(new_c_eff, new_ew, split_s_diag)
                new_e = (state.e_mask | bit) if new_in_e else (state.e_mask & ~bit)

                updates = []
                for j in affected_u:
                    if j == u:
                        j_b, j_d = bit, new_d
                    else:
                        j_bi = unit_block[j]
                        j_d = cur_d[j_bi]
                        j_b = src_without if j_bi == src_bi else cur_b[j_bi]
                    j_sev = (new_e & ~j_b) if j_d == _EFFECT_DIR else (full & ~j_b)
                    updates.append((j, j_sev))

                sn, sp = ev.eval_delta(state, new_cap, updates)
                ck = _cut_key(sn, sp)
                if _strictly_better(ck, best_key, tol):
                    best_key = ck
                    nb = list(cur_b)
                    nb[src_bi] = src_without
                    nb.append(bit)
                    best_move = (ck, nb, [*cur_d, new_d])
    return best_move


def _best_merge_move(
    ev: _SparseSystemEvaluator,
    state: _PartitionEvalState,
    best_key: _CutKey,
    tol: float,
) -> _Move | None:
    """Find the best merger of two parts."""
    cur_b = state.blocks
    cur_d = state.dirs
    k = len(cur_b)
    if k < 3:
        return None
    full = ev.full_mask
    unit_block = state.unit_block
    block_units = [_mask_units(m) for m in cur_b]
    # For large block counts (e.g. singleton starts at n >= 16), restrict merges
    # to adjacent blocks sharing a causal edge to avoid O(n²) disconnected pairs.
    block_adj_masks: list[int] | None = None
    if k > 12:
        block_adj_masks = []
        for us in block_units:
            am = 0
            for u in us:
                am |= ev.adj_masks[u]
            block_adj_masks.append(am)

    best_move: _Move | None = None
    for i in range(k):
        bi_mask = cur_b[i]
        ci, wi, di = state.block_count[i], state.block_weight[i], cur_d[i]
        in_e_i = di != _CAUSE_DIR
        is_eff_i = di == _EFFECT_DIR
        for j in range(i + 1, k):
            if block_adj_masks is not None and (block_adj_masks[i] & cur_b[j]) == 0:
                continue
            bj_mask = cur_b[j]
            cj, wj, dj = state.block_count[j], state.block_weight[j], cur_d[j]
            in_e_j = dj != _CAUSE_DIR
            is_eff_j = dj == _EFFECT_DIR

            merged = bi_mask | bj_mask
            cm, wm = ci + cj, wi + wj
            new_s_diag = state.s_diag - ci * wi - cj * wj + cm * wm
            merged_units = block_units[i] + block_units[j]

            for md in _ALL_DIRS:
                in_e_m = md != _CAUSE_DIR
                is_eff_m = md == _EFFECT_DIR
                new_c_eff = (
                    state.c_eff
                    - (ci if is_eff_i else 0)
                    - (cj if is_eff_j else 0)
                    + (cm if is_eff_m else 0)
                )
                new_ew = (
                    state.e_weight
                    - (wi if in_e_i else 0.0)
                    - (wj if in_e_j else 0.0)
                    + (wm if in_e_m else 0.0)
                )
                new_cap = ev.cap_from_moments(new_c_eff, new_ew, new_s_diag)
                new_e = (state.e_mask | merged) if in_e_m else (state.e_mask & ~merged)

                merged_sev = (new_e & ~merged) if is_eff_m else (full & ~merged)
                updates: list[tuple[int, int]] = [(u, merged_sev) for u in merged_units]
                seen_ext: set[int] = set()
                if in_e_i != in_e_m:
                    for u in block_units[i]:
                        for dst in ev.out_adj[u]:
                            dbi = unit_block[dst]
                            if (
                                dbi not in (i, j)
                                and cur_d[dbi] == _EFFECT_DIR
                                and dst not in seen_ext
                            ):
                                seen_ext.add(dst)
                                updates.append((dst, new_e & ~cur_b[dbi]))
                if in_e_j != in_e_m:
                    for u in block_units[j]:
                        for dst in ev.out_adj[u]:
                            dbi = unit_block[dst]
                            if (
                                dbi not in (i, j)
                                and cur_d[dbi] == _EFFECT_DIR
                                and dst not in seen_ext
                            ):
                                seen_ext.add(dst)
                                updates.append((dst, new_e & ~cur_b[dbi]))

                sn, sp = ev.eval_delta(state, new_cap, updates)
                ck = _cut_key(sn, sp)
                if _strictly_better(ck, best_key, tol):
                    best_key = ck
                    nb = [cur_b[idx] for idx in range(k) if idx not in (i, j)]
                    nd_list = [cur_d[idx] for idx in range(k) if idx not in (i, j)]
                    nb.append(merged)
                    nd_list.append(md)
                    best_move = (ck, nb, nd_list)
    return best_move


def _refine_system_partition(
    start_key: _CutKey,
    start_b: list[int],
    start_d: list[int],
    ev: _SparseSystemEvaluator,
    tol: float,
    shortcircuit: bool,
) -> tuple[_CutKey, list[int], list[int]]:
    """Improve a partition by the best single change, up to 25 times."""
    cur_b = list(start_b)
    cur_d = list(start_d)
    cur_key = start_key
    for _ in range(25):
        state = _PartitionEvalState(ev, cur_b, cur_d)
        next_key = cur_key
        next_move: _Move | None = None
        for move in (
            _best_flip_move(ev, state, next_key, tol),
            _best_relocate_or_split_move(ev, state, next_key, tol),
            _best_merge_move(ev, state, next_key, tol),
        ):
            if move is not None and _strictly_better(move[0], next_key, tol):
                next_key = move[0]
                next_move = move
        if next_move is None:
            break
        cur_key, cur_b, cur_d = next_move
        if shortcircuit and cur_key[0] <= tol:
            break
    return cur_key, cur_b, cur_d


def _find_system_mip_with_evaluator(
    system: Any,
    ev: _SparseSystemEvaluator,
) -> tuple[EdgeCut, list[int]]:
    """Search for a partition with low normalized φ, given an evaluator.

    Also returns the severed inputs of each unit.
    """
    n = ev.n
    full = ev.full_mask
    tol = 10.0 ** -int(config.numerics.precision)
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    include_total = bool(config.formalism.iit.system_partition_include_total)

    eval_cache: dict[tuple[int, ...], tuple[float, float]] = {}

    def score(blocks: Sequence[int], dirs: Sequence[int]) -> tuple[float, float]:
        sev = _blocks_to_severed(blocks, dirs, n)
        key = tuple(sev)
        cached = eval_cache.get(key)
        if cached is not None:
            return cached
        res = ev.eval_severed(sev)
        eval_cache[key] = res
        return res

    w = ev.sensitivity_matrix()
    seeds = _system_seeds(n, full, 0.5 * (w + w.T))

    best_blocks: list[int] | None = None
    best_dirs: list[int] | None = None
    best_key: _CutKey = (math.inf, math.inf, math.inf)

    if include_total:
        sn, sp = ev.eval_severed([full] * n)
        best_key = _cut_key(sn, sp)
        if shortcircuit and best_key[0] <= tol:
            return (
                _build_system_partition(ev.units, system.unit_labels, None, None),
                [full] * n,
            )

    scored_seeds: list[tuple[_CutKey, list[int], list[int]]] = []
    for blocks, dirs in seeds:
        sn, sp = score(blocks, dirs)
        ck = _cut_key(sn, sp)
        scored_seeds.append((ck, blocks, dirs))
        if _strictly_better(ck, best_key, tol):
            best_key = ck
            best_blocks = list(blocks)
            best_dirs = list(dirs)
            if shortcircuit and best_key[0] <= tol:
                return (
                    _build_system_partition(
                        ev.units, system.unit_labels, best_blocks, best_dirs
                    ),
                    _blocks_to_severed(best_blocks, best_dirs, n),
                )

    scored_seeds.sort(key=lambda item: item[0])
    starts = list(scored_seeds[:4])
    multi_seed = next((s for s in scored_seeds[4:] if len(s[1]) >= 3), None)
    if multi_seed is not None:
        starts.append(multi_seed)

    for ck0, b0, d0 in starts:
        if shortcircuit and best_key[0] <= tol:
            break
        ck, cb, cd = _refine_system_partition(ck0, b0, d0, ev, tol, shortcircuit)
        if _strictly_better(ck, best_key, tol):
            best_key = ck
            best_blocks = cb
            best_dirs = cd

    # Extra trials cannot displace a local-search start or worsen its score.
    if ev.is_binary and best_key[0] > tol:
        for blocks in _cycle_trials(ev, w):
            ck = _cut_key(*score(blocks, _ALL_DIRS))
            if ck[0] <= best_key[0] and _strictly_better(ck, best_key, tol):
                best_key = ck
                best_blocks = blocks
                best_dirs = list(_ALL_DIRS)

    part = _build_system_partition(ev.units, system.unit_labels, best_blocks, best_dirs)
    severed = (
        [full] * n
        if best_blocks is None or best_dirs is None
        else _blocks_to_severed(best_blocks, best_dirs, n)
    )
    return part, severed


def find_system_mip(
    system: Any,
    specified_states: dict[Direction, tuple[int, ...]],
) -> EdgeCut:
    """Find a partition of a system with low normalized φ for given specified states.

    Parameters
    ----------
    system : pyphi.system.System
        The unpartitioned system.
    specified_states : dict[Direction, tuple[int, ...]]
        The specified cause and/or effect state of the system.

    Returns
    -------
    DirectedSetPartition or TotalCut
        The best partition found. It need not be the minimum.
    """
    ev = _SparseSystemEvaluator(system, specified_states)
    part, _ = _find_system_mip_with_evaluator(system, ev)
    return part


# ============================================================================
# Factored system-state & SIA for large sparse systems (> 2**24 states)
# ============================================================================


def _iter_top_product_states(
    log_qs: Sequence[NDArray[np.float64]],
    *,
    max_yield: int,
) -> Iterator[tuple[float, tuple[int, ...]]]:
    """Yield the states of independent units in order of decreasing probability.

    Each state has at most three successors in a tree that reaches every state once
    (Lawler's method), so the cost per state stays small for many units.
    """
    n = len(log_qs)
    orders: list[list[int]] = []
    sorted_lq: list[list[float]] = []
    for lq in log_qs:
        order = sorted(range(len(lq)), key=lambda s: float(lq[s]), reverse=True)
        orders.append(order)
        sorted_lq.append([float(lq[s]) for s in order])

    # Units with >= 2 states, sorted ascending by first drop Δ_j = lq[0] - lq[1].
    active = [j for j in range(n) if len(sorted_lq[j]) > 1]
    active.sort(key=lambda j: sorted_lq[j][0] - sorted_lq[j][1])
    m = len(active)

    base_lp = sum(sorted_lq[j][0] for j in range(n))
    mode = tuple(orders[j][0] for j in range(n))
    if max_yield <= 0:
        return
    yield base_lp, mode
    if max_yield == 1 or m == 0 or not math.isfinite(base_lp):
        return

    active_lq = [sorted_lq[j] for j in active]
    drops = [lq[0] - lq[1] for lq in active_lq]

    def _to_state(ranks: tuple[int, ...]) -> tuple[int, ...]:
        st = list(mode)
        for pos, rank in enumerate(ranks):
            if rank:
                u = active[pos]
                st[u] = orders[u][rank]
        return tuple(st)

    first_ranks = (1,) + (0,) * (m - 1)
    first_lp = base_lp - drops[0]
    if not math.isfinite(first_lp):
        return

    heap: list[tuple[float, int, int, tuple[int, ...]]] = [
        (-first_lp, 0, 0, first_ranks)
    ]
    counter = 1
    yielded = 1
    while heap and yielded < max_yield:
        neg_lp, _tie, pivot, ranks = heapq.heappop(heap)
        lp = -neg_lp
        if not math.isfinite(lp):
            break
        yield lp, _to_state(ranks)
        yielded += 1

        # Child 1: advance pivot to next rank
        r_piv = ranks[pivot]
        if r_piv + 1 < len(active_lq[pivot]):
            next_lp = lp - (active_lq[pivot][r_piv] - active_lq[pivot][r_piv + 1])
            if math.isfinite(next_lp):
                nr = list(ranks)
                nr[pivot] = r_piv + 1
                heapq.heappush(heap, (-next_lp, counter, pivot, tuple(nr)))
                counter += 1

        if pivot + 1 < m:
            # Child 2: open pivot + 1 at rank 1 (keeping pivot at r_piv)
            next_lp = lp - drops[pivot + 1]
            if math.isfinite(next_lp):
                nr = list(ranks)
                nr[pivot + 1] = 1
                heapq.heappush(heap, (-next_lp, counter, pivot + 1, tuple(nr)))
                counter += 1

            # Child 3: shift a lone rank-1 from pivot to pivot + 1
            if r_piv == 1:
                next_lp = lp + drops[pivot] - drops[pivot + 1]
                if math.isfinite(next_lp):
                    nr = list(ranks)
                    nr[pivot] = 0
                    nr[pivot + 1] = 1
                    heapq.heappush(heap, (-next_lp, counter, pivot + 1, tuple(nr)))
                    counter += 1


def _exact_cause_specification_factored(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    unit_labels: Any,
) -> tuple[StateSpecification, float, float, float, bool] | None:
    """Find the specified cause state by variable elimination.

    Intrinsic information increases with the posterior probability wherever it is
    nonnegative, so the state with the largest posterior is specified, and the
    second-largest posterior gives the margin.
    """
    factors, sizes = _cause_factors(units, tables)
    result = ra.contract_log_posteriors(factors, sizes)
    if result is None:
        return None
    log_sel_1, log_sel_2, assign, log_z = result
    log_top1 = _cause_log_likelihood(factors, assign)
    state_c = tuple(assign[("m", u)] for u in units)

    log_omega = math.fsum(math.log(int(tables.alphabet_sizes[u])) for u in units)
    log2_omega = log_omega / _LN2

    if not math.isfinite(log_z) or not math.isfinite(log_top1):
        sel_c = 0.0
        score_1 = 0.0
        i_diff_c = 0.0
        reported_runner_up: float | None = 0.0
        # With no supported history, a zero score cannot certify uniqueness.
        certified = False
    else:
        sel_c = math.exp(log_sel_1)
        score_1 = sel_c * (log2_omega + log_sel_1 / _LN2)
        i_diff_c = -log_sel_1 / _LN2
        if math.isfinite(log_sel_2):
            score_2 = math.exp(log_sel_2) * (log2_omega + log_sel_2 / _LN2)
        else:
            score_2 = 0.0
        # g(L) = (L/Z) log2(|Ω| L/Z) is strictly increasing on [Z/|Ω|, ∞)
        # (where g >= 0), but dips below 0 on (0, Z/|Ω|) while g(0) = 0.
        # Thus every non-winner state satisfies g(L) <= max(score_2, 0.0), and
        # score_2 is the exact runner-up iff score_2 >= 0.0.
        runner_upper_bound = max(score_2, 0.0)
        certified = not numerics.eq(score_1, runner_upper_bound)
        reported_runner_up = score_2 if score_2 >= 0.0 else None

    rep_scalar = np.asarray(
        math.exp(log_top1) if math.isfinite(log_top1) else 0.0, dtype=np.float64
    )
    uc_scalar = np.asarray(
        math.exp(log_z - log_omega) if math.isfinite(log_z) else 0.0, dtype=np.float64
    )
    spec = StateSpecification(
        direction=Direction.CAUSE,
        purview=units,
        state=state_c,
        intrinsic_specification=score_1,
        repertoire=rep_scalar,
        unconstrained_repertoire=uc_scalar,
        runner_up_intrinsic_specification=reported_runner_up,
        _unit_labels=unit_labels,
    )
    if certified:
        spec.set_ties((spec,))
    return spec, sel_c, log_top1, i_diff_c, certified


def _eval_effect_unconstrained_log(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    sizes: dict[Any, int],
    log_omega: float,
    candidate: Sequence[int],
) -> float | None:
    """Return the log unconstrained probability of an effect state by elimination."""
    with np.errstate(divide="ignore"):
        log_factors: list[tuple[Any, tuple[Any, ...]]] = [
            (
                np.log(tables.effect_likelihood(u, int(candidate[idx]))),
                tuple(("m", inp) for inp in tables.effect_inputs[u]),
            )
            for idx, u in enumerate(units)
        ]
    log_sum = ra.contract_log_sum_exp(log_factors, sizes)
    if log_sum is None:
        return None
    return log_sum - log_omega


def _effect_specification_factored(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    unit_labels: Any,
    *,
    max_pops: int = _MAX_EFFECT_ASTAR_POPS,
) -> tuple[StateSpecification, float, float, float, bool] | None:
    """Find the specified effect state by evaluating states in order of probability.

    The intrinsic information of a state is at most its probability times log₂|Ω|.
    The search is settled once this bound for the next state is below the best value
    found. Otherwise the best state after ``max_pops`` evaluations is improved one
    unit at a time, and it is not certified.
    """
    sizes: dict[Any, int] = {("m", u): int(tables.alphabet_sizes[u]) for u in units}
    log_omega = sum(math.log(int(tables.alphabet_sizes[u])) for u in units)
    log2_omega = log_omega / _LN2

    with np.errstate(divide="ignore"):
        log_qs = [
            np.log(np.asarray(tables.effect_table(u)[0], dtype=np.float64))
            for u in units
        ]
    has_zero_prob = any(not math.isfinite(float(x)) for lq in log_qs for x in lq)

    best_score = -math.inf
    best_state: tuple[int, ...] | None = None
    best_lp = -math.inf
    best_lpu = -math.inf
    runner_score: float | None = None
    runner_state: tuple[int, ...] | None = None
    exhausted = False
    last_unvisited_ub = math.inf

    gen = _iter_top_product_states(log_qs, max_yield=max_pops + 1)
    for popped, (lp, cand) in enumerate(gen):
        cand_ub = (math.exp(lp) * log2_omega) if math.isfinite(lp) else 0.0
        # The next state's probability bounds every remaining score,
        # including when we only peek because the budget ran out.
        if popped >= max_pops or (
            best_state is not None and numerics.lt(cand_ub, best_score)
        ):
            last_unvisited_ub = cand_ub
            break

        lpu = _eval_effect_unconstrained_log(units, tables, sizes, log_omega, cand)
        if lpu is None:
            return None

        if not math.isfinite(lp) or not math.isfinite(lpu):
            score = 0.0
        else:
            score = math.exp(lp) * (lp - lpu) / _LN2

        if best_state is None or numerics.lt(best_score, score):
            # A previous competitor can exceed the incumbent within
            # tolerance. Preserve the larger score when replacing it.
            if best_state is not None and (
                runner_score is None or best_score >= runner_score
            ):
                runner_score = best_score
                runner_state = best_state
            best_score = score
            best_state = cand
            best_lp = lp
            best_lpu = lpu
        elif runner_score is None or score > runner_score:
            runner_score = score
            runner_state = cand
    else:
        # All positive-probability states were visited. Any skipped
        # zero-probability states have exactly zero intrinsic information.
        exhausted = True
        last_unvisited_ub = 0.0

    assert best_state is not None
    # Tolerance ties are not transitive. Test the strongest alternative
    # against the final choice, including competitors seen before it won.
    certified = (runner_score is None or numerics.lt(runner_score, best_score)) and (
        (exhausted and not has_zero_prob) or numerics.lt(last_unvisited_ub, best_score)
    )
    # If A* did not prove global optimality within ``max_pops``, polish with a
    # bounded single-unit coordinate-ascent pass on exact i_spec_e.
    if not certified:
        n = len(units)
        cur = list(best_state)
        for j in range(min(n, 32)):
            k_j = len(log_qs[j])
            if k_j <= 1:
                continue
            orig = cur[j]
            for val in range(k_j):
                if val == orig:
                    continue
                cand_lp = best_lp - float(log_qs[j][orig]) + float(log_qs[j][val])
                if not math.isfinite(cand_lp):
                    continue
                cur[j] = val
                lpu = _eval_effect_unconstrained_log(
                    units, tables, sizes, log_omega, cur
                )
                if lpu is None:
                    cur[j] = orig
                    break
                cand_score = math.exp(cand_lp) * (cand_lp - lpu) / _LN2
                if numerics.lt(best_score, cand_score):
                    best_score = cand_score
                    best_state = tuple(cur)
                    best_lp = cand_lp
                    best_lpu = lpu
                    orig = val
                else:
                    cur[j] = orig

    sel_e = math.exp(best_lp) if math.isfinite(best_lp) else 0.0
    i_diff_e = (-best_lp / _LN2) if math.isfinite(best_lp) else 0.0
    rep_scalar = np.asarray(sel_e, dtype=np.float64)
    uc_scalar = np.asarray(
        math.exp(best_lpu) if math.isfinite(best_lpu) else 0.0, dtype=np.float64
    )
    # Only report runner-up when unvisited states (including skipped zero-prob
    # states with i_spec = 0.0) cannot beat it either; otherwise ``state_margin``
    # would be overestimated.
    runner_certified = (
        certified
        and runner_score is not None
        and (not has_zero_prob or runner_score >= 0.0)
        and (exhausted or numerics.lt(last_unvisited_ub, runner_score))
    )
    spec = StateSpecification(
        direction=Direction.EFFECT,
        purview=units,
        state=best_state,
        intrinsic_specification=best_score,
        repertoire=rep_scalar,
        unconstrained_repertoire=uc_scalar,
        runner_up_state=runner_state if runner_certified else None,
        runner_up_intrinsic_specification=runner_score if runner_certified else None,
        _unit_labels=unit_labels,
    )
    if certified:
        spec.set_ties((spec,))
    return spec, sel_e, best_lp, i_diff_e, certified


def factored_system_intrinsic_specification(
    system: Any,
    *,
    specification_measure: Any,
    directions: Sequence[Direction] = (Direction.CAUSE, Direction.EFFECT),
) -> tuple[SystemStateSpecification, bool] | None:
    """Find a system's specified states without an array over all its states.

    The cause state is found by variable elimination, which gives the two states
    with the largest posterior probability. Effect states are evaluated in order of
    decreasing probability, with ``p_e(s'|s) log₂|Ω|`` as an upper bound on the
    intrinsic information of each remaining state.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    specification_measure : callable
        The measure of intrinsic information. Only the generalized intrinsic
        difference is supported.
    directions : Sequence[Direction], optional
        The directions to evaluate. Both by default.

    Returns
    -------
    tuple[SystemStateSpecification, bool] or None
        The specified states, and whether each is proved to be the unique maximum
        at the configured precision. ``None`` if an elimination table would exceed
        the size limit, or if the system or measure is not supported.
    """
    spec_dist = getattr(specification_measure, "partition_measure", None)
    if (spec_dist or specification_measure) is not generalized_intrinsic_difference:
        return None
    if not (_kernels.enabled() and _kernels.supports(system)):
        return None
    units = tuple(system.unit_indices)
    tables = _kernels.factor_tables(system)
    unit_labels = system.unit_labels
    specs: dict[Direction, StateSpecification] = {}
    all_certified = True
    for direction in directions:
        if direction == Direction.CAUSE:
            res = _exact_cause_specification_factored(units, tables, unit_labels)
        else:
            res = _effect_specification_factored(units, tables, unit_labels)
        if res is None:
            return None
        spec, _, _, _, cert = res
        specs[direction] = spec
        all_certified = all_certified and cert
    system_state = SystemStateSpecification(
        cause=specs.get(Direction.CAUSE),
        effect=specs.get(Direction.EFFECT),
    )
    return system_state, all_certified


def factored_sia_applicable(
    system: Any,
    partition_scheme: str,
    system_measure: Any,
    specification_measure: Any,
    directions: Sequence[Direction],
) -> bool:
    """Whether :func:`factored_sia` can be used for this system and these options."""
    if not system_applicable(system, partition_scheme, system_measure, directions):
        return False
    spec_dist = getattr(specification_measure, "partition_measure", None)
    return (spec_dist or specification_measure) is generalized_intrinsic_difference


def factored_sia(
    system: Any,
    *,
    system_measure: Any,
    specification_measure: Any,
    directions: Sequence[Direction],
) -> Any | None:
    """Analyze the integration of a system with too many states to store in an array.

    The specified states are found as in
    :func:`factored_system_intrinsic_specification`, and a partition as in
    :func:`find_system_mip`.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    system_measure, specification_measure : callable
        The measures of integrated and of intrinsic information.
    directions : Sequence[Direction]
        The directions to evaluate.

    Returns
    -------
    SystemIrreducibilityAnalysis or None
        The analysis over the best partition found. Its
        ``specified_state_certified`` says whether the specified states are proved
        to be the unique maxima; nothing is proved about the partition. ``None`` if
        an elimination table would exceed the size limit, or if the system or the
        options are not supported.
    """
    from . import NullSystemIrreducibilityAnalysis

    if not factored_sia_applicable(
        system,
        config.formalism.iit.system_partition_scheme,
        system_measure,
        specification_measure,
        directions,
    ):
        return None

    units = tuple(system.unit_indices)
    tables = _kernels.factor_tables(system)
    unit_labels = system.unit_labels

    specs: dict[Direction, StateSpecification] = {}
    precomputed: dict[Direction, tuple[float, float]] = {}
    i_diff: dict[Direction, float] = {}
    all_certified = True

    for direction in directions:
        if direction == Direction.CAUSE:
            res = _exact_cause_specification_factored(units, tables, unit_labels)
        else:
            res = _effect_specification_factored(units, tables, unit_labels)
        if res is None:
            return None
        spec, sel, log_prob, diff_val, cert = res
        specs[direction] = spec
        precomputed[direction] = (sel, log_prob)
        i_diff[direction] = diff_val
        all_certified = all_certified and cert

    system_state = SystemStateSpecification(
        cause=specs.get(Direction.CAUSE),
        effect=specs.get(Direction.EFFECT),
    )

    if config.formalism.iit.shortcircuit_sia:
        reasons: list[NullResultReason] = []
        if Direction.CAUSE in specs and not numerics.is_positive(
            specs[Direction.CAUSE].intrinsic_specification
        ):
            reasons.append(NullResultReason.NO_CAUSE)
        if Direction.EFFECT in specs and not numerics.is_positive(
            specs[Direction.EFFECT].intrinsic_specification
        ):
            reasons.append(NullResultReason.NO_EFFECT)
        if reasons:
            null_sia = NullSystemIrreducibilityAnalysis(
                system_state=system_state,
                current_state=system.proper_state,
                unit_indices=units,
                unit_labels=unit_labels,
                reasons=reasons,
                specified_state_certified=all_certified,
            )
            return null_sia

    specified_states = {d: tuple(specs[d].state) for d in directions}
    ev = _SparseSystemEvaluator(
        system, specified_states, tables=tables, precomputed=precomputed
    )
    return _factored_cut_result(system, system_state, tables, ev, i_diff, all_certified)


def factored_mip_at_state(
    system: Any,
    system_state: SystemStateSpecification,
    directions: Sequence[Direction],
) -> Any:
    """Find a partition with low normalized φ for one supplied specified state.

    ``specified_state_certified`` is ``None`` in the result, because the state is
    not compared with others.
    """
    tables = _kernels.factor_tables(system)
    units = tuple(system.unit_indices)
    specified = {d: tuple(system_state.require(d).state) for d in directions}
    precomputed: dict[Direction, tuple[float, float]] = {}
    i_diff: dict[Direction, float] = {}
    if Direction.CAUSE in specified:
        result = _cause_log_posterior_at(units, tables, specified[Direction.CAUSE])
        if result is None:
            raise ValueError(_ELIMINATION_LIMIT)
        log_sel, log_prob = result
        precomputed[Direction.CAUSE] = math.exp(log_sel), log_prob
        i_diff[Direction.CAUSE] = -log_sel / _LN2 if math.isfinite(log_sel) else 0.0
    ev = _SparseSystemEvaluator(
        system, specified, tables=tables, precomputed=precomputed
    )
    if Direction.EFFECT in specified:
        log_sel = ev.directions[Direction.EFFECT].log_prob
        i_diff[Direction.EFFECT] = -log_sel / _LN2 if math.isfinite(log_sel) else 0.0
    # This call established no optimality certificate for the supplied state.
    return _factored_cut_result(system, system_state, tables, ev, i_diff, None)


def _factored_cut_result(
    system: Any,
    system_state: SystemStateSpecification,
    tables: _kernels.FactorTables,
    ev: _SparseSystemEvaluator,
    i_diff: dict[Direction, float],
    certified: bool | None,
) -> Any:
    """Search for a partition and build the analysis from the same unit ratios."""
    from . import SystemIrreducibilityAnalysis
    from . import normalization_factor
    from .formalism import signed_normalized_phi

    units = ev.units
    unit_labels = system.unit_labels
    winner_part, severed = _find_system_mip_with_evaluator(system, ev)
    alphabet_sizes = (
        None if all(s == 2 for s in tables.alphabet_sizes) else tables.alphabet_sizes
    )
    norm = normalization_factor(winner_part, alphabet_sizes)

    integration: dict[Direction, RepertoireIrreducibilityAnalysis] = {}
    raw_dir_vals: list[float] = []
    for direction in ev.directions:
        sel, log_prob, log_pcut = ev.eval_direction_cut(direction, severed)
        prob = math.exp(log_prob) if math.isfinite(log_prob) else 0.0
        prob_cut = math.exp(log_pcut) if math.isfinite(log_pcut) else 0.0
        # Preserve the raw probabilities as metadata even if both round
        # to zero. The search and reported score use the same unit ratios.
        raw_val = ev.directions[direction].score(severed)
        raw_dir_vals.append(raw_val)
        integration[direction] = RepertoireIrreducibilityAnalysis(
            signed_phi=raw_val,
            direction=direction,
            mechanism=units,
            purview=units,
            partition=winner_part,  # pyright: ignore[reportArgumentType]
            repertoire=np.asarray(prob),
            partitioned_repertoire=np.asarray(prob_cut),
            mechanism_state=system.proper_state,
            current_state=system.proper_state,
            specified_state=system_state.require(direction),
            unit_labels=unit_labels,
            selectivity=sel,
            signed_normalized_phi=signed_normalized_phi(
                raw_val, winner_part, direction, alphabet_sizes
            ),
        )

    raw_sys_val = min(raw_dir_vals)
    sia_result = SystemIrreducibilityAnalysis(
        phi=raw_sys_val,
        normalized_phi=raw_sys_val * norm,
        partition_score=float(utils.positive_part(raw_sys_val * norm)),
        specified_state_certified=certified,
        cause=integration.get(Direction.CAUSE),
        effect=integration.get(Direction.EFFECT),
        partition=winner_part,  # pyright: ignore[reportArgumentType]
        system_state=system_state,
        current_state=system.proper_state,
        unit_indices=units,
        unit_labels=unit_labels,
        intrinsic_differentiation=i_diff,
    )
    return sia_result


# ============================================================================
# Mechanism MIP upper-bound search (JOINT_PARTITION_ALL)
# ============================================================================


def _bits_to_tuple(mask: int) -> tuple[int, ...]:
    out: list[int] = []
    rem = mask
    while rem:
        lsb = rem & -rem
        out.append(lsb.bit_length() - 1)
        rem ^= lsb
    return tuple(out)


def _to_positional_partition(
    direction: Direction,
    source_blocks: Sequence[int],
    slots: Sequence[int],
    n_sources: int,
    n_targets: int,
) -> _separable_mip.PositionalPartition:
    """Convert ``(source_blocks, target_slots)`` into a valid ``PositionalPartition``."""
    by_slot: dict[int, list[int]] = {}
    for target, slot in enumerate(slots):
        by_slot.setdefault(int(slot), []).append(target)

    unused_mask = 0
    used_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for idx, block_mask in enumerate(source_blocks, start=1):
        tgts = by_slot.get(idx)
        if tgts:
            used_pairs.append((_bits_to_tuple(block_mask), tuple(tgts)))
        else:
            unused_mask |= block_mask

    empty_src_tgts = tuple(by_slot.get(0, ()))
    parts: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    if direction == Direction.EFFECT:
        if empty_src_tgts:
            parts.append(((), empty_src_tgts))
        if unused_mask:
            parts.append((_bits_to_tuple(unused_mask), ()))
        parts.extend(used_pairs)
    else:
        if empty_src_tgts:
            parts.append((empty_src_tgts, ()))
        parts.extend((tgt_t, src_t) for src_t, tgt_t in used_pairs)
        if unused_mask:
            parts.append(((), _bits_to_tuple(unused_mask)))

    if len(parts) < 2:
        full_src = tuple(range(n_sources))
        full_tgt = tuple(range(n_targets))
        return (
            ((full_src, ()), ((), full_tgt))
            if direction == Direction.EFFECT
            else ((full_tgt, ()), ((), full_src))
        )
    return tuple(parts)


def _optimal_slots_at_ratio(
    neg_logs: NDArray[np.float64],
    weights: NDArray[np.float64],
    direction: Direction,
    cols: Sequence[int],
    ratio: float,
) -> tuple[float, list[int]]:
    """Return the least reduced cost at λ = ``ratio`` and the assignment that has it."""
    num = neg_logs[:, cols]
    den = weights[list(cols)]
    red = num if not math.isfinite(ratio) else num - ratio * den[None, :]
    n_targets = num.shape[0]
    targets = np.arange(n_targets, dtype=np.intp)
    slots = _separable_mip.optimal_slots(red, direction)
    reduced_sum = float(red[targets, slots].sum())
    return reduced_sum, [int(s) for s in slots]


def _converge_source_blocks(
    neg_logs: NDArray[np.float64],
    offset: float,
    weights: NDArray[np.float64],
    direction: Direction,
    blocks: Sequence[int],
    init_ratio: float,
    tol: float,
) -> tuple[float, list[int]]:
    """Find the best assignment of targets to fixed blocks of sources.

    Dinkelbach's method starts from ``init_ratio``, which is returned if no
    assignment has a smaller normalized φ.
    """
    cols = [0, *blocks]
    num = neg_logs[:, cols]
    den = weights[cols]
    n_targets = num.shape[0]
    targets = np.arange(n_targets, dtype=np.intp)
    ratio = init_ratio
    best_slots = [0] * n_targets
    for _ in range(16):
        red_sum, slots = _optimal_slots_at_ratio(
            neg_logs, weights, direction, cols, ratio
        )
        if math.isfinite(ratio) and not offset + red_sum < -tol:
            break
        raw = offset + float(num[targets, slots].sum())
        denom = float(den[slots].sum())
        if denom <= 0.0 or not math.isfinite(raw):
            break
        new_ratio = raw / denom
        if new_ratio < ratio - tol:
            ratio = new_ratio
            best_slots = slots
        else:
            break
    return ratio, best_slots


def _two_block_masks_for_sources(
    n_sources: int,
    neg_logs: NDArray[np.float64],
) -> NDArray[np.intp]:
    """List the divisions of the sources into two blocks that are tried.

    Each row holds zero, a block and its complement. Above 14 sources these are the
    blocks of one or two sources, blocks that collect the sources in order of
    increasing influence, and 128 random ones with a fixed seed.
    """
    full = (1 << n_sources) - 1
    if n_sources <= _EXACT_TWO_BLOCK_MAX_SOURCES:
        n_rows = (1 << (n_sources - 1)) - 1
        m1 = np.arange(1, n_rows + 1, dtype=np.intp)
        return np.stack([np.zeros(n_rows, dtype=np.intp), m1, full ^ m1], axis=1)

    m1_set: set[int] = set()
    for s in range(n_sources):
        m = 1 << s
        m1_set.add(min(m, full ^ m))
    for i in range(n_sources):
        for j in range(i + 1, n_sources):
            m = (1 << i) | (1 << j)
            m1_set.add(min(m, full ^ m))
    base = neg_logs[:, full]
    sens = np.zeros(n_sources, dtype=np.float64)
    for s in range(n_sources):
        delta = neg_logs[:, full ^ (1 << s)] - base
        sens[s] = float(np.where(np.isfinite(delta), np.abs(delta), 10.0).sum())
    prefix = 0
    for idx in np.argsort(sens)[:-1]:
        prefix |= 1 << int(idx)
        m1_set.add(min(prefix, full ^ prefix))
    rng = np.random.default_rng(0)
    for _ in range(128):
        m = int(rng.integers(1, full))
        m1_set.add(min(m, full ^ m))
    m1 = np.array(sorted(m1_set), dtype=np.intp)
    return np.stack([np.zeros(len(m1), dtype=np.intp), m1, full ^ m1], axis=1)


def _two_block_mechanism_phase(
    neg_logs: NDArray[np.float64],
    offset: float,
    weights: NDArray[np.float64],
    direction: Direction,
    n_sources: int,
    n_targets: int,
    init_ratio: float,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
) -> tuple[float, list[int] | None, list[int] | None]:
    """Find the best partition that divides the sources into two blocks."""
    two_masks = _two_block_masks_for_sources(n_sources, neg_logs)
    n_rows = len(two_masks)
    num2 = np.ascontiguousarray(neg_logs[:, two_masks].transpose(1, 0, 2))
    den2 = weights[two_masks][:, None, :]
    targets = np.arange(n_targets, dtype=np.intp)
    ratio = init_ratio
    best_blocks: list[int] | None = None
    best_slots: list[int] | None = None
    for _ in range(16):
        red = num2 if not math.isfinite(ratio) else num2 - ratio * den2
        if direction == Direction.EFFECT:
            bounds = red.min(axis=2).sum(axis=1)
        else:
            choice = red.argmin(axis=2)
            flat_idx = np.arange(n_rows * n_targets, dtype=np.intp) * 3 + choice.ravel()
            least = red.ravel()[flat_idx].reshape(n_rows, n_targets)
            bounds = least.sum(axis=1)
            same = (choice == choice[:, :1]).all(axis=1) & (choice[:, 0] != 0)
            if same.any():
                bad = np.flatnonzero(same)
                alt = np.minimum(red[bad, :, 0], red[bad, :, 3 - choice[bad, 0]])
                bounds[bad] += (alt - least[bad]).min(axis=1)
        row = int(bounds.argmin())
        if math.isfinite(ratio) and not offset + float(bounds[row]) < -tolerance:
            break
        slots_arr = _separable_mip.optimal_slots(red[row], direction)
        raw = offset + float(num2[row, targets, slots_arr].sum())
        denom = float(den2[row, 0, slots_arr].sum())
        if denom <= 0.0 or not math.isfinite(raw):
            break
        new_ratio = raw / denom
        if not new_ratio < ratio - tolerance:
            break
        ratio = new_ratio
        best_blocks = [int(two_masks[row, 1]), int(two_masks[row, 2])]
        best_slots = [int(s) for s in slots_arr]
        if cutoff_ratio is not None and ratio < cutoff_ratio:
            raise _separable_mip.BelowCutoff
        if shortcircuit and ratio <= tolerance:
            break
    return ratio, best_blocks, best_slots


def _mechanism_block_neighbors(cur_b: list[int]) -> list[list[int]]:
    """List the source blocks after moving or separating one unit, or merging two."""
    neighbors: list[list[int]] = []
    for bi, mask in enumerate(cur_b):
        rem = mask
        while rem:
            lsb = rem & -rem
            rem ^= lsb
            without = mask ^ lsb
            for dst in range(len(cur_b)):
                if dst == bi:
                    continue
                nb = list(cur_b)
                nb[dst] |= lsb
                if without == 0:
                    nb.pop(bi)
                else:
                    nb[bi] = without
                if len(nb) >= 2:
                    neighbors.append(nb)
            if without != 0:
                nb = list(cur_b)
                nb[bi] = without
                nb.append(lsb)
                neighbors.append(nb)
    if len(cur_b) >= 3:
        for i in range(len(cur_b)):
            for j in range(i + 1, len(cur_b)):
                nb = [cur_b[k] for k in range(len(cur_b)) if k not in (i, j)]
                nb.append(cur_b[i] | cur_b[j])
                neighbors.append(nb)
    return neighbors


def _refine_mechanism_blocks(
    neg_logs: NDArray[np.float64],
    offset: float,
    weights: NDArray[np.float64],
    direction: Direction,
    start_ratio: float,
    start_blocks: list[int],
    start_slots: list[int],
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
) -> tuple[float, list[int], list[int]]:
    """Improve blocks of sources by the best single change, up to ten times."""
    cur_r = start_ratio
    cur_b = list(start_blocks)
    cur_sl = list(start_slots)
    for _ in range(10):
        best_cand: list[int] | None = None
        best_screen = -tolerance if math.isfinite(cur_r) else math.inf
        for nb in _mechanism_block_neighbors(cur_b):
            red_sum, _ = _optimal_slots_at_ratio(
                neg_logs, weights, direction, [0, *nb], cur_r
            )
            gap = offset + red_sum
            if gap < best_screen:
                best_screen = gap
                best_cand = nb
        if best_cand is None:
            break
        new_r, new_sl = _converge_source_blocks(
            neg_logs, offset, weights, direction, best_cand, cur_r, tolerance
        )
        if not new_r < cur_r - tolerance:
            break
        cur_r, cur_b, cur_sl = new_r, best_cand, new_sl
        if cutoff_ratio is not None and cur_r < cutoff_ratio:
            raise _separable_mip.BelowCutoff
        if shortcircuit and cur_r <= tolerance:
            break
    return cur_r, cur_b, cur_sl


def search_mechanism_mip(
    values: MechanismFactors,
    direction: Direction,
    *,
    shortcircuit: bool,
    phi_cutoff: float | None = None,
) -> (
    tuple[
        NDArray[np.integer],
        NDArray[np.float64],
        Callable[[int], _separable_mip.PositionalPartition],
        bool,
        Callable[[], Sequence[_separable_mip.PositionalPartition] | None],
        NDArray[np.float64] | None,
    ]
    | None
):
    """Find a partition of a mechanism and purview with low normalized φ.

    Parameters
    ----------
    values : MechanismFactors
        The factors, selectivity and probability of the pair.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    shortcircuit : bool
        Whether to stop once a partition with φ = 0 is found.
    phi_cutoff : float, optional
        A value of φ below which the result is not needed.

    Returns
    -------
    tuple or None
        The result in the form that
        :func:`pyphi.formalism.iit4._mechanism_mip._select_pending` expects from its
        searches, marked as incomplete so that no margin is reported. ``None`` if
        the selectivity or probability is not positive, a side has more than
        :data:`MAX_MECHANISM_UNITS` units, or a product may underflow.

    Raises
    ------
    pyphi.formalism.iit4._separable_mip.BelowCutoff
        If a valid partition proves that φ is below ``phi_cutoff``.
    """
    if not (
        math.isfinite(values.selectivity)
        and values.selectivity > 0.0
        and math.isfinite(values.probability)
        and values.probability > 0.0
    ):
        return None

    n_sources = values.n_sources
    n_targets = values.n_targets
    if n_sources > MAX_MECHANISM_UNITS or n_targets > MAX_MECHANISM_UNITS:
        return None

    tolerance = 10.0 ** -int(config.numerics.precision)
    offset, neg_logs = values.log_costs()
    weights = values.source_weights()

    total_weight = float(weights[0] * n_targets)
    cutoff_ratio: float | None = None
    if phi_cutoff is not None:
        pad = max((10.0 + total_weight) * tolerance, 1e-9) * max(1.0, abs(phi_cutoff))
        if phi_cutoff > pad:
            cutoff_ratio = (phi_cutoff - pad) / total_weight

    full = (1 << n_sources) - 1
    complete_ratio = (offset + float(neg_logs[:, 0].sum())) / total_weight
    best_ratio = complete_ratio
    best_blocks: list[int] = [full]
    best_slots: list[int] = [0] * n_targets
    if cutoff_ratio is not None and best_ratio < cutoff_ratio:
        raise _separable_mip.BelowCutoff

    best_2b_blocks: list[int] | None = None
    if n_sources >= 2 and not (shortcircuit and best_ratio <= tolerance):
        r2, b2, sl2 = _two_block_mechanism_phase(
            neg_logs,
            offset,
            weights,
            direction,
            n_sources,
            n_targets,
            best_ratio,
            tolerance,
            shortcircuit,
            cutoff_ratio,
        )
        if b2 is not None and sl2 is not None:
            best_ratio, best_blocks, best_slots = r2, b2, sl2
            best_2b_blocks = b2

    if n_sources >= 3 and not (shortcircuit and best_ratio <= tolerance):
        starts: list[tuple[float, list[int], list[int]]] = []
        if best_2b_blocks is not None:
            starts.append((best_ratio, list(best_2b_blocks), list(best_slots)))
        sing = [1 << s for s in range(n_sources)]
        r_sing, sl_sing = _converge_source_blocks(
            neg_logs, offset, weights, direction, sing, complete_ratio, tolerance
        )
        starts.append((r_sing, sing, sl_sing))
        if r_sing < best_ratio - tolerance:
            best_ratio, best_blocks, best_slots = r_sing, sing, sl_sing
            if cutoff_ratio is not None and best_ratio < cutoff_ratio:
                raise _separable_mip.BelowCutoff

        for r0, b0, sl0 in starts:
            if shortcircuit and best_ratio <= tolerance:
                break
            rr, rb, rsl = _refine_mechanism_blocks(
                neg_logs,
                offset,
                weights,
                direction,
                r0,
                b0,
                sl0,
                tolerance,
                shortcircuit,
                cutoff_ratio,
            )
            if rr < best_ratio - tolerance:
                best_ratio, best_blocks, best_slots = rr, rb, rsl

    # For causes all sources may stay with the same strict subset of
    # receivers. Disconnecting several receivers costs the mean of their
    # individual normalized losses, so one of the single cuts is as good.
    if (
        direction == Direction.CAUSE
        and n_targets > 1
        and best_ratio > tolerance
        and (values.factors[:, 0] > 0).all()
        and (values.factors[:, full] > 0).all()
    ):
        # Rank by the ratio before taking logs, then multiply in the same
        # order as signed_phi to account for rounding of the intact product.
        intact = values.factors[:, full]
        target = int((intact / values.factors[:, 0]).argmin())
        factors = intact.tolist()
        factors[target] = float(values.factors[target, 0])
        cut = math.prod(factors)
        if cut >= _SMALLEST_NORMAL:
            loss = values.selectivity * pointwise_mutual_information(
                values.probability, cut
            )
            ratio = loss / weights[0]
            if ratio < best_ratio - tolerance:
                best_blocks = [full]
                best_slots = [1] * n_targets
                best_slots[target] = 0
                if cutoff_ratio is not None and ratio < cutoff_ratio:
                    raise _separable_mip.BelowCutoff

    shared_row = [0 if s == 0 else best_blocks[s - 1] for s in best_slots]
    shared = np.array([shared_row], dtype=np.int64)
    signed_phi = values.signed_phi(shared)
    if signed_phi is None:
        return None
    part = _to_positional_partition(
        direction, best_blocks, best_slots, n_sources, n_targets
    )
    partitions = (part,)

    def _no_beyond() -> None:
        return None

    return (shared, signed_phi, partitions.__getitem__, False, _no_beyond, None)


__all__ = [
    "MAX_MECHANISM_UNITS",
    "find_system_mip",
    "search_mechanism_mip",
    "system_applicable",
]
