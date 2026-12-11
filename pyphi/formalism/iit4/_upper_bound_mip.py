# pyright: strict
"""Heuristic certified upper-bound MIP searches for IIT 4.0.

Selected when ``config.formalism.iit.mip_search == "UPPER_BOUND"``. Both
searches evaluate a structured subset of partitions directly from the exact
per-unit factor tables of :mod:`pyphi.formalism.iit4._kernels`, then pass the
winning partition through the exact reference evaluator so every returned φ is
the true value of a genuine valid partition of the configured scheme:

- **System MIP** (:func:`find_system_mip`): builds an ``O(n²)`` single-edge
  sensitivity graph from per-unit ``O(2^{m_j})`` factor tables (no ``2ⁿ``
  cut tables), seeds from single-unit cuts, Fiedler spectral sweeps, weak-edge
  percolation components, all-singletons, and deterministic random starts, and
  refines via greedy coordinate descent (direction flips, unit relocations,
  splits, and block merges). Removes the 20-unit / ``O(3ⁿ)`` exact SIA DP
  bottleneck (end-to-end ``sia()`` is then bounded only by exact system-state
  specification; direct :func:`find_system_mip` scales to 30+ sparse units).
- **Mechanism MIP** (:func:`search_mechanism_mip`): runs vectorized 2-block
  Dinkelbach fractional programming (exact over all 2-block source partitions
  up to 14 source units, sensitivity-seeded above) followed by an all-singletons
  check and single-pass Dinkelbach-screened greedy multi-block refinement.
  Lifts the 9-unit exact separable-MIP cap up to :data:`MAX_MECHANISM_UNITS`
  units per side.

Because the searches are not exhaustive, ``partition_margin`` is left unset
(``None``) and tie families are omitted.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import utils
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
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
"""Above this source count, 2-block rows are seeded from sensitivity rather than
enumerating all ``2**(S-1) - 1`` source bipartitions."""

_CutKey = tuple[float, float, float]


# ============================================================================
# Shared comparison helpers
# ============================================================================


def _cut_key(signed_norm: float, signed_phi: float) -> _CutKey:
    """Ranking key matching IIT 4.0's default normalized-φ selection rule."""
    clamped_norm = float(utils.positive_part(signed_norm))
    clamped_phi = float(utils.positive_part(signed_phi))
    return (clamped_norm, signed_norm, -clamped_phi)


def _strictly_better(cand: _CutKey, incumbent: _CutKey, tol: float) -> bool:
    """Whether ``cand`` strictly improves on ``incumbent`` beyond ``tol``."""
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
    """Whether :func:`find_system_mip` applies to this system search."""
    if not (_kernels.enabled() and _kernels.supports(system)):
        return False
    if partition_scheme != "DIRECTED_SET_PARTITION":
        return False
    if system_partition_types["DIRECTED_SET_PARTITION"] is not directed_set_partitions:
        return False
    partition_distance = getattr(system_measure, "partition_measure", None)
    if (partition_distance or system_measure) is not generalized_intrinsic_difference:
        return False
    if len(system.node_indices) < 2:
        return False
    return bool(directions) and set(directions) <= set(Direction.both())


_DENSE_CAUSE_CACHE_LIMIT = 2**24
"""State-space size above which cause selectivity uses factored elimination
rather than reading the dense cause repertoire."""


def _cause_selectivity_factored(
    units: tuple[int, ...],
    tables: _kernels.FactorTables,
    prob: float,
) -> float | None:
    """Compute cause selectivity ``p_c(s | s*) / Z_c`` via variable elimination.

    Avoids materializing a ``∏ k_u`` cause repertoire on large sparse systems
    by averaging out all past-state variables over the per-unit cause factors
    and multiplying by ``∏ k_u``. Returns ``None`` when the factor graph's
    treewidth exceeds the elimination array limit.
    """
    if prob <= 0.0:
        return 0.0
    sizes: dict[Any, int] = {("m", u): int(tables.alphabet_sizes[u]) for u in units}
    factors: list[tuple[Any, tuple[Any, ...]]] = [
        (tables.cause_likelihood(u), tuple(("m", inp) for inp in tables.cause_inputs[u]))
        for u in units
    ]
    mean_z = ra.contract_factor_mean(factors, sizes)
    if mean_z is None:
        return None
    n_states = math.prod(int(tables.alphabet_sizes[u]) for u in units)
    z_c = mean_z * float(n_states)
    return 0.0 if z_c <= 0.0 else prob / z_c


class _SparseSystemEvaluator:
    """Exact per-cut evaluator over per-unit ``O(2^{m_j})`` factor tables."""

    def __init__(
        self,
        system: Any,
        specified_states: dict[Direction, tuple[int, ...]],
    ) -> None:
        self.units: tuple[int, ...] = tuple(system.node_indices)
        self.n: int = len(self.units)
        self.full_mask: int = (1 << self.n) - 1
        pos = {u: i for i, u in enumerate(self.units)}
        tables = _kernels.factor_tables(system)
        all_sizes = tables.alphabet_sizes
        n_states = math.prod(int(all_sizes[u]) for u in self.units)
        self._binary: bool = all(int(all_sizes[u]) == 2 for u in self.units)
        self._src_bits: tuple[float, ...] = tuple(
            math.log2(int(all_sizes[u])) for u in self.units
        )
        self._dir_data: list[
            tuple[float, float, list[NDArray[np.float64]], list[tuple[int, ...]]]
        ] = []
        for direction, state in specified_states.items():
            unit_tables: list[NDArray[np.float64]] = []
            unit_in_bits: list[tuple[int, ...]] = []
            for idx_u, u in enumerate(self.units):
                if direction == Direction.EFFECT:
                    tbl = tables.effect_table(u)[:, state[idx_u]]
                    inps = tables.effect_inputs[u]
                else:
                    kept = tuple(state[pos[inp]] for inp in tables.cause_inputs[u])
                    tbl = tables.cause_table(u, kept)
                    inps = tables.cause_inputs[u]
                unit_tables.append(np.ascontiguousarray(tbl, dtype=np.float64))
                unit_in_bits.append(tuple(pos[inp] for inp in inps))
            prob = math.prod(float(tbl[0]) for tbl in unit_tables)
            if direction == Direction.EFFECT:
                sel = prob
            elif n_states <= _DENSE_CAUSE_CACHE_LIMIT:
                sel = float(
                    ra.repertoire(system, direction, self.units, self.units).squeeze()[
                        state
                    ]
                )
            else:
                factored_sel = _cause_selectivity_factored(self.units, tables, prob)
                sel = (
                    factored_sel
                    if factored_sel is not None
                    else float(
                        ra.repertoire(
                            system, direction, self.units, self.units
                        ).squeeze()[state]
                    )
                )
            self._dir_data.append((sel, prob, unit_tables, unit_in_bits))

    def _capacity(self, severed: list[int]) -> float:
        if self._binary:
            return float(sum(mask.bit_count() for mask in severed))
        total = 0.0
        bits = self._src_bits
        for mask in severed:
            rem = mask
            while rem:
                lsb = rem & -rem
                total += bits[lsb.bit_length() - 1]
                rem ^= lsb
        return total

    def eval_severed(self, severed: list[int]) -> tuple[float, float]:
        """Return ``(signed_normalized_phi, signed_phi)`` for a severed mask row."""
        cap = self._capacity(severed)
        if cap <= 0.0:
            return (math.inf, math.inf)
        best_signed = math.inf
        for sel, prob, unit_tables, unit_in_bits in self._dir_data:
            if sel <= 0.0 or prob <= 0.0:
                val = 0.0
            else:
                p_cut = 1.0
                for j in range(self.n):
                    sev = severed[j]
                    local_mask = 0
                    for bit, src_pos in enumerate(unit_in_bits[j]):
                        if (sev >> src_pos) & 1:
                            local_mask |= 1 << bit
                    p_cut *= float(unit_tables[j][local_mask])
                val = math.inf if p_cut <= 0.0 else sel * math.log2(prob / p_cut)
            best_signed = min(best_signed, val)
        return (best_signed / cap, best_signed)

    def sensitivity_matrix(self) -> NDArray[np.float64]:
        """``O(n²)`` single-edge sensitivity ``W[src, dst]``."""
        w = np.zeros((self.n, self.n), dtype=np.float64)
        for _sel, _prob, unit_tables, unit_in_bits in self._dir_data:
            for dst in range(self.n):
                p0 = float(unit_tables[dst][0])
                for bit, src in enumerate(unit_in_bits[dst]):
                    p1 = float(unit_tables[dst][1 << bit])
                    if p0 > 0.0 and p1 > 0.0:
                        w[src, dst] += abs(math.log2(p0 / p1))
                    elif p0 > 0.0:
                        w[src, dst] += 10.0
        return w / max(1, len(self._dir_data))


def _blocks_to_severed(blocks: Sequence[int], dirs: Sequence[int], n: int) -> list[int]:
    """Compute per-unit severed-input bitmasks for a directed set partition."""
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
    node_labels: Any,
    blocks: Sequence[int] | None,
    dirs: Sequence[int] | None,
) -> EdgeCut:
    """Build the ``DirectedSetPartition`` (or ``TotalCut``) for a winner."""
    if blocks is None or dirs is None:
        return TotalCut(units, node_labels=node_labels)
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
        node_labels=node_labels,
        set_partition=tuple(parts),
    )


def _system_seeds(
    n: int, full: int, w_sym: NDArray[np.float64]
) -> list[tuple[list[int], list[int]]]:
    """Generate deterministic structured seeds from the sensitivity graph."""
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


def _system_neighbors(
    cur_b: list[int], cur_d: list[int], n: int
) -> list[tuple[list[int], list[int]]]:
    """Return 1-step direction-flip, unit-move, split, and block-merge neighbors."""
    neighbors: list[tuple[list[int], list[int]]] = []
    # Direction flips
    for bi, old_d in enumerate(cur_d):
        for nd in _ALL_DIRS:
            if nd != old_d:
                nd_list = list(cur_d)
                nd_list[bi] = nd
                neighbors.append((list(cur_b), nd_list))

    # Unit relocations and splits into a new singleton block
    unit_block = [0] * n
    for bi, mask in enumerate(cur_b):
        rem = mask
        while rem:
            lsb = rem & -rem
            unit_block[lsb.bit_length() - 1] = bi
            rem ^= lsb
    for u in range(n):
        bit = 1 << u
        src_bi = unit_block[u]
        src_without = cur_b[src_bi] ^ bit
        for dst_bi in range(len(cur_b)):
            if dst_bi == src_bi:
                continue
            nb = list(cur_b)
            nd_list = list(cur_d)
            nb[dst_bi] |= bit
            if src_without == 0:
                nb.pop(src_bi)
                nd_list.pop(src_bi)
            else:
                nb[src_bi] = src_without
            if len(nb) >= 2:
                neighbors.append((nb, nd_list))
        if src_without != 0 and len(cur_b) < n:
            for new_d in _ALL_DIRS:
                nb = list(cur_b)
                nb[src_bi] = src_without
                nb.append(bit)
                neighbors.append((nb, [*cur_d, new_d]))

    # Pairwise block merges (effective from multi-block / singleton starts)
    if len(cur_b) >= 3:
        for i in range(len(cur_b)):
            for j in range(i + 1, len(cur_b)):
                merged_mask = cur_b[i] | cur_b[j]
                base_b = [cur_b[k] for k in range(len(cur_b)) if k not in (i, j)]
                base_d = [cur_d[k] for k in range(len(cur_d)) if k not in (i, j)]
                base_b.append(merged_mask)
                neighbors.extend((list(base_b), [*base_d, md]) for md in _ALL_DIRS)
    return neighbors


def _refine_system_partition(
    start_key: _CutKey,
    start_b: list[int],
    start_d: list[int],
    n: int,
    score: Callable[[Sequence[int], Sequence[int]], tuple[float, float]],
    tol: float,
    shortcircuit: bool,
) -> tuple[_CutKey, list[int], list[int]]:
    """Greedy coordinate descent from one directed-set-partition seed."""
    cur_b = list(start_b)
    cur_d = list(start_d)
    cur_key = start_key
    for _ in range(25):
        next_key = cur_key
        next_move: tuple[list[int], list[int]] | None = None
        for nb, nd in _system_neighbors(cur_b, cur_d, n):
            sn, sp = score(nb, nd)
            ck = _cut_key(sn, sp)
            if _strictly_better(ck, next_key, tol):
                next_key = ck
                next_move = (nb, nd)
        if next_move is None:
            break
        cur_b, cur_d = next_move
        cur_key = next_key
        if shortcircuit and cur_key[0] <= tol:
            break
    return cur_key, cur_b, cur_d


def find_system_mip(
    system: Any,
    specified_states: dict[Direction, tuple[int, ...]],
) -> EdgeCut:
    """Return a heuristic upper-bound MIP over ``DIRECTED_SET_PARTITION``.

    Parameters
    ----------
    system : pyphi.system.System
        The unpartitioned system.
    specified_states : dict[Direction, tuple[int, ...]]
        The specified cause and/or effect state of the system.

    Returns
    -------
    DirectedSetPartition or TotalCut
        The best disconnecting partition found by sensitivity-guided seeding
        and greedy coordinate descent.
    """
    ev = _SparseSystemEvaluator(system, specified_states)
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
            return _build_system_partition(ev.units, system.node_labels, None, None)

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
                return _build_system_partition(
                    ev.units, system.node_labels, best_blocks, best_dirs
                )

    scored_seeds.sort(key=lambda item: item[0])
    starts = list(scored_seeds[:4])
    multi_seed = next((s for s in scored_seeds[4:] if len(s[1]) >= 3), None)
    if multi_seed is not None:
        starts.append(multi_seed)

    for ck0, b0, d0 in starts:
        if shortcircuit and best_key[0] <= tol:
            break
        ck, cb, cd = _refine_system_partition(ck0, b0, d0, n, score, tol, shortcircuit)
        if _strictly_better(ck, best_key, tol):
            best_key = ck
            best_blocks = cb
            best_dirs = cd

    return _build_system_partition(ev.units, system.node_labels, best_blocks, best_dirs)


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
    """Return ``(min_reduced_sum, target_slots)`` at fixed Dinkelbach ``ratio``."""
    num = neg_logs[:, cols]
    den = weights[list(cols)]
    red = num if not math.isfinite(ratio) else num - ratio * den[None, :]
    n_targets = num.shape[0]
    targets = np.arange(n_targets, dtype=np.intp)
    slots = red.argmin(axis=1)
    if (
        direction == Direction.CAUSE
        and slots[0] != 0
        and bool(np.all(slots == slots[0]))
    ):
        order = np.argsort(red, axis=1)
        detour = red[targets, order[:, 1]] - red[targets, slots]
        fix_t = int(detour.argmin())
        slots = slots.copy()
        slots[fix_t] = order[fix_t, 1]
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
    """Run exact Dinkelbach target assignment for a fixed source partition."""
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
    """Return ``(R, 3)`` source-bipartition masks ``[0, m1, full ^ m1]``."""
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
    """Vectorized 2-block Dinkelbach search over source bipartitions."""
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
        terms = red[row]
        slots_arr = terms.argmin(axis=1)
        if (
            direction == Direction.CAUSE
            and slots_arr[0] != 0
            and bool(np.all(slots_arr == slots_arr[0]))
        ):
            order = np.argsort(terms, axis=1)
            detour = terms[targets, order[:, 1]] - terms[targets, slots_arr]
            fix_t = int(detour.argmin())
            slots_arr = slots_arr.copy()
            slots_arr[fix_t] = order[fix_t, 1]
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
    """Return 1-step unit-move, split, and block-merge neighbors of source blocks."""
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
    """Single-pass Dinkelbach-screened greedy multi-block refinement."""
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
    """Heuristic certified upper-bound mechanism MIP search.

    Returns a ``_Found`` tuple compatible with
    :func:`pyphi.formalism.iit4._mechanism_mip._select_pending` (with
    ``complete=False`` so no exact selection margin is claimed), or ``None`` if
    the factor values cannot be scored safely. Raises
    :exc:`pyphi.formalism.iit4._separable_mip.BelowCutoff` if a valid partition
    proves φ sits strictly below ``phi_cutoff``.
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
    offset = values.selectivity * math.log2(values.probability)
    positive = values.factors > 0.0
    safe_factors = np.where(positive, values.factors, 1.0)
    neg_logs = np.where(positive, -values.selectivity * np.log2(safe_factors), np.inf)
    if values.source_sizes is None:
        pop = np.array(
            [int(x).bit_count() for x in range(1 << n_sources)], dtype=np.float64
        )
        weights = float(n_sources) - pop
    else:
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
