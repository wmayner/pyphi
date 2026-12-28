# pyright: strict
"""Exact minimum partition of a large mechanism and purview by Lagrangian bounds.

:mod:`pyphi.formalism.iit4._mechanism_mip` uses this module for pairs with 11 to
16 sources and 4 to 16 targets when some unit is not binary, or when
:mod:`pyphi.formalism.iit4._mask_mip` exceeds its limits. *Sources* are the
units at the earlier end of the connections (the mechanism for effects, the
purview for causes) and *targets* those at the later end.

*The problem.* A disintegrating partition of a mechanism and purview (Albantakis
et al. 2023, Eq. 38) [1]_ gives each target i a set of sources A_i, and the
distinct nonempty sets, called blocks, are pairwise disjoint. Dinkelbach's
method [2]_ reduces the search for the least normalized φ to a sequence of
tests: for a value λ, does any partition have φ − λK < 0, where K is its maximum
possible φ? If one does, its normalized φ is the next λ. If none does, λ is the
minimum. The quantity φ − λK is the *reduced cost*. Relative to the complete cut
(A_i = ∅ for all i), giving target i the block B changes it by

.. math::
    Δ_i(B; λ) = a_i(B) − a_i(∅) + λ w(B),

where a_i(B) is the contribution of target i to φ if it keeps the sources in B,
and w(B) is the total weight of these sources. The task is to choose disjoint
blocks, and at most one block per target, with the least total.

*The bounds.* One of the two constraints is dropped, and a price is charged for
breaking it (a Lagrange multiplier). Dynamic programming over subsets then
solves the problem exactly, and for any nonnegative prices the result is a lower
bound on the reduced cost of every partition.

- With prices ``mu`` on the targets (``primal_s`` in the code), a target may be
  counted in several blocks. The program runs over subsets of the s sources, in
  O(3ˢ) steps, with block weights ψ_μ(B) = Σ_i min(0, Δ_i(B) + μ_i). For causes
  at most t − 1 of the t targets may keep the same block, because the mechanism
  must be split. The starting prices take O(t s 2ˢ) steps and already prevent a
  target from being counted twice in disjoint proper blocks.
- With prices ``nu`` on the sources (``primal_t`` in the code), a source may be
  used by several blocks. The program runs over subsets of the targets, in O(3ᵗ)
  steps. It is used for at most 7 targets and at least 14 sources, when many
  blocks could be used.

*Why the result is exact.* The prices are improved step by step. Once the lower
bound reaches zero, no partition has a normalized φ below λ. If the bound stays
negative although no better partition is found, the search lists the partitions
within the remaining gap, or else splits the problem on whether one target keeps
a given source (Ryan-Foster branching). If its work limit is reached it raises
:exc:`~pyphi.formalism.iit4._separable_mip.TooManyPartitions` instead of
reporting an unproved minimum.

The bounds discard only partitions that provably cannot be selected. The others
are evaluated from the factor tables and put in the order of
:func:`pyphi.partition.all_joint_partitions`. Where the general search would
stop at the first partition over which φ is zero, the set partitions of the
mechanism are built one unit at a time in that order, and those whose bound is
positive are skipped.

References
----------
.. [1] Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023).
   Integrated information theory (IIT) 4.0: formulating the properties of
   phenomenal existence in physical terms. PLOS Computational Biology.
.. [2] Dinkelbach W. (1967). On nonlinear fractional programming.
   Management Science.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.cache.policy import (
    _FunctoolsCacheAdapter,  # pyright: ignore[reportPrivateUsage]
)
from pyphi.cache.registry import register as _register_cache
from pyphi.direction import Direction

from . import _few_targets_mip
from . import _kernels
from . import _mask_mip
from . import _partition_scores
from . import _product_bounds
from . import _separable_mip
from . import _system_dp

MAX_SOURCES = _few_targets_mip.MAX_SOURCES
"""Largest number of sources this search supports."""

MAX_TARGETS = _separable_mip.MAX_TARGETS
"""Largest number of targets this search supports."""

_MAX_BASE_SPLIT_BITS = 12
"""Largest set of sources whose full table of splits is cached.

The table for k sources has about 3ᵏ / 2 entries, or 2 MiB for twelve.
"""

_WINDOW = 1e-9
_MAX_DINKELBACH_ITERS = 32
_MAX_DUAL_ITERS = 24
_MAX_BNB_NODES = 64
_MAX_PACKINGS_BT = 16_384
_MAX_PREFIX_NODES = 4_096

type _Row = tuple[int, ...]
type _Costs = NDArray[np.float64]
type _PrefixHit = tuple[
    NDArray[np.int64], tuple[_separable_mip.PositionalPartition, ...]
]


def supports(sources: int, targets: int) -> bool:
    """Whether a pair of these sizes is within the limits of this search."""
    return 2 <= sources <= MAX_SOURCES and 4 <= targets <= MAX_TARGETS


# ---- Cached low-width split tables (<= 2 MiB total) ----


@functools.lru_cache(maxsize=16)
def _base_splits(
    size: int,
) -> tuple[tuple[int, NDArray[np.int32], NDArray[np.int32]], ...]:
    """Return every split of each set into a block with its lowest unit and the rest."""
    return tuple(_system_dp._lsb_splits(size))  # pyright: ignore[reportPrivateUsage]


@functools.lru_cache(maxsize=16)
def _high_pairs(
    extra: int, shift: int
) -> tuple[tuple[NDArray[np.int32], NDArray[np.int32]], ...]:
    """Return the subsets of each set of high bits, with their complements."""
    raw = _system_dp._high_bit_pairs(extra, shift)  # pyright: ignore[reportPrivateUsage]
    out: list[tuple[NDArray[np.int32], NDArray[np.int32]]] = [
        (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
    ]
    for pairs in raw[1:]:
        sub = np.array([p[0] for p in pairs], dtype=np.int32)[:, None]
        comp = np.array([p[1] for p in pairs], dtype=np.int32)[:, None]
        out.append((sub, comp))
    return tuple(out)


@functools.lru_cache(maxsize=16)
def _masks_by_popcount(s: int) -> tuple[NDArray[np.int32], ...]:
    """Group all ``2**s`` masks by their number of sources."""
    all_masks = np.arange(1 << s, dtype=np.int32)
    pop = np.bitwise_count(all_masks)
    layers: list[NDArray[np.int32]] = []
    for k in range(s + 1):
        arr = np.ascontiguousarray(all_masks[pop == k])
        arr.setflags(write=False)
        layers.append(arr)
    return tuple(layers)


_register_cache(_FunctoolsCacheAdapter("kernel.lagrangian_base_splits", _base_splits))
_register_cache(_FunctoolsCacheAdapter("kernel.lagrangian_high_pairs", _high_pairs))
_register_cache(
    _FunctoolsCacheAdapter("kernel.lagrangian_popcount_masks", _masks_by_popcount)
)


# ---- Small typed LP helper (lazy SciPy import) ----


def _solve_dual_lp(
    cuts_alpha: Sequence[float],
    cuts_g: Sequence[_Costs],
    bounds: Sequence[tuple[float | None, float | None]],
) -> tuple[float, _Costs] | None:
    """Solve the linear program that proposes the next prices."""
    from scipy import optimize  # pyright: ignore[reportMissingTypeStubs]

    dim = len(bounds) - 1
    c_lp = np.zeros(dim + 1, dtype=np.float64)
    c_lp[0] = -1.0
    a_ub = np.empty((len(cuts_alpha), dim + 1), dtype=np.float64)
    a_ub[:, 0] = 1.0
    a_ub[:, 1:] = -np.array(cuts_g, dtype=np.float64)
    b_ub = np.array(cuts_alpha, dtype=np.float64)
    opt: Any = optimize
    res: Any = opt.linprog(c_lp, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return None
    x = np.asarray(res.x, dtype=np.float64)
    return float(x[0]), np.maximum(0.0, x[1:])


# ---- Core block-weight, dual initialization, and subset-packing DP ----


def _compute_psi(
    delta: _Costs,
    mu: _Costs,
    cause: bool,
    forbidden: frozenset[int] = frozenset(),
) -> tuple[_Costs, float]:
    """Compute the weight ψ_μ(B) ≤ 0 of every proper block, and of the full set.

    For causes no valid partition assigns every target to the same nonempty block,
    so each block keeps at most ``t - 1`` targets.
    """
    shifted = delta + mu[:, None]
    psi = np.minimum(0.0, shifted).sum(axis=0)
    psi[0] = 0.0
    if cause:
        all_neg = np.all(shifted < 0.0, axis=0)
        if np.any(all_neg):
            psi[all_neg] -= shifted[:, all_neg].max(axis=0)
    np.minimum(psi, 0.0, out=psi)
    full = len(psi) - 1
    psi_full = 0.0 if (not cause or full in forbidden) else float(psi[full])
    psi[full] = 0.0
    for b in forbidden:
        if 0 < b < full:
            psi[b] = 0.0
    return psi, psi_full


def _mu_nodup(delta: _Costs, forbidden: frozenset[int] = frozenset()) -> _Costs:
    """Return the least prices that prevent a target from being counted twice.

    For each target ``i`` this is
    ``max(0, -min_{B1 & B2 == 0} max(delta[i, B1], delta[i, B2]))`` over proper
    blocks, computed in ``O(t s 2**s)`` time via
    :func:`~pyphi.formalism.iit4._kernels.subset_minima`.
    """
    if delta.shape[1] <= 2:
        return np.zeros(len(delta), dtype=np.float64)
    d = delta.copy()
    d[:, 0] = np.inf
    d[:, -1] = np.inf
    for b in forbidden:
        if 0 < b < d.shape[1] - 1:
            d[:, b] = np.inf
    comp_min = _kernels.subset_minima(d)[:, ::-1]
    worst_pair = np.maximum(d[:, 1:-1], comp_min[:, 1:-1])
    return np.maximum(0.0, -worst_pair.min(axis=1))


def _nondominated_negative_masks(psi: _Costs, s: int) -> NDArray[np.intp]:
    """Return the proper blocks that weigh strictly less than all their subsets."""
    n_sub = 1 << s
    sub_min = _kernels.subset_minima(psi[None, :])[0]
    strict_sub = np.zeros(n_sub, dtype=np.float64)
    for bit in range(s):
        b = 1 << bit
        view = strict_sub.reshape(-1, 2, b)
        src = sub_min.reshape(-1, 2, b)
        np.minimum(view[:, 1, :], src[:, 0, :], out=view[:, 1, :])
    active = np.flatnonzero(psi[:-1] < strict_sub[:-1] - 1e-15)
    return active[active > 0]


def _subset_dp_dense(psi: _Costs, s: int) -> tuple[float, _Costs]:
    """Find the least total weight of disjoint blocks in ``O(3**s)`` steps.

    Since ``psi[B] <= 0`` for every ``B`` (including single sources), the least
    weight is attained by a set partition in which unused sources are blocks of
    their own with zero weight. The table of splits is used in slices to limit
    memory.
    """
    n_sub = 1 << s
    dp = np.zeros(n_sub, dtype=np.float64)
    base_bits = min(s, _MAX_BASE_SPLIT_BITS)
    base_splits = _base_splits(base_bits)

    for u, b_arr, rem_arr in base_splits:
        if len(b_arr) == 1:
            dp[u] = psi[u]
        else:
            dp[u] = float((psi[b_arr] + dp[rem_arr]).min())

    if s > base_bits:
        extra = s - base_bits
        hi_splits = _base_splits(extra)
        high_pairs = _high_pairs(extra, base_bits)
        for hi in range(1, 1 << extra):
            hi_sh = hi << base_bits
            _, b_hi, rem_hi = hi_splits[hi - 1]
            dp[hi_sh] = float((psi[b_hi << base_bits] + dp[rem_hi << base_bits]).min())
            sub_hi, comp_hi = high_pairs[hi]
            for lo, b_lo, rem_lo in base_splits:
                vals = psi[sub_hi | b_lo[None, :]] + dp[comp_hi | rem_lo[None, :]]
                dp[hi_sh | lo] = float(vals.min())
    return float(dp[n_sub - 1]), dp


def _subset_dp_sparse_lsb(
    psi: _Costs, active: NDArray[np.intp], s: int
) -> tuple[float, _Costs]:
    """Find the least total weight of disjoint blocks when few blocks are useful."""
    n_sub = 1 << s
    full = n_sub - 1
    dp = np.zeros(n_sub, dtype=np.float64)
    by_lsb: list[list[int]] = [[] for _ in range(s)]
    for b_raw in active.tolist():
        b_int = int(b_raw)
        lsb = (b_int & -b_int).bit_length() - 1
        by_lsb[lsb].append(b_int)
    for bit in range(s - 1, -1, -1):
        step = 1 << (bit + 1)
        bit_mask = 1 << bit
        dp[bit_mask::step] = dp[0::step]
        blocks = by_lsb[bit]
        if not blocks:
            continue
        high_bits_mask = full ^ ((1 << (bit + 1)) - 1)
        for b in blocks:
            wb = float(psi[b])
            free = high_bits_mask & ~b
            if free == 0:
                dp[b] = min(float(dp[b]), wb)
                continue
            r_arr = np.array([0], dtype=np.int32)
            rem = free
            while rem:
                f_lsb = rem & -rem
                r_arr = np.concatenate((r_arr, r_arr | f_lsb))
                rem ^= f_lsb
            u_arr = r_arr | b
            dp[u_arr] = np.minimum(dp[u_arr], wb + dp[r_arr])
    return float(dp[full]), dp


def _subset_dp_primitive(psi: _Costs, s: int) -> tuple[float, _Costs] | None:
    """Find the least total weight of disjoint blocks, skipping those that decompose.

    A block decomposes if disjoint smaller blocks inside it weigh no more. Sets are
    processed in order of size, and only blocks of at most ``s // 2`` sources are
    combined with others. Returns ``None`` if there are so many of them that
    :func:`_subset_dp_dense` is preferable.
    """
    n_sub = 1 << s
    dp = np.zeros(n_sub, dtype=np.float64)
    by_pop = _masks_by_popcount(s)
    half = s // 2
    prims_by_size: list[list[int]] = [[] for _ in range(half + 1)]
    prim_budget = 2500 if s >= 15 else 800
    total_pushed = 0

    for m in range(1, s + 1):
        u_layer = by_pop[m]
        for bit in range(s):
            bit_mask = 1 << bit
            u_sub = u_layer[(u_layer & bit_mask) != 0]
            dp[u_sub] = np.minimum(dp[u_sub], dp[u_sub ^ bit_mask])

        for k in range(1, m // 2 + 1):
            prims = prims_by_size[k]
            if not prims:
                continue
            r_layer = by_pop[m - k]
            for b in prims:
                r_valid = r_layer[(r_layer & b) == 0]
                if r_valid.size:
                    u_upd = r_valid | b
                    dp[u_upd] = np.minimum(dp[u_upd], float(psi[b]) + dp[r_valid])

        if m < s:
            psi_m = psi[u_layer]
            prev_dp = dp[u_layer]
            is_prim = psi_m < prev_dp - 1e-15
            dp[u_layer] = np.minimum(prev_dp, psi_m)
            if np.any(is_prim) and m <= half:
                p_masks = u_layer[is_prim]
                total_pushed += len(p_masks)
                if total_pushed > prim_budget:
                    return None
                prims_by_size[m] = p_masks.tolist()
    return float(dp[n_sub - 1]), dp


def _subset_dp(psi: _Costs, s: int) -> tuple[float, _Costs]:
    """Return the least total weight of disjoint blocks, overall and in every set."""
    active = _nondominated_negative_masks(psi, s)
    if not active.size:
        return 0.0, np.zeros(1 << s, dtype=np.float64)
    if len(active) <= 256 or (s >= 13 and len(active) <= 1024):
        return _subset_dp_sparse_lsb(psi, active, s)
    if s >= 13:
        prim_res = _subset_dp_primitive(psi, s)
        if prim_res is not None:
            return prim_res
    return _subset_dp_dense(psi, s)


def _reconstruct_packing_from(psi: _Costs, dp: _Costs, mask: int) -> tuple[int, ...]:
    """Return disjoint blocks of least total weight inside ``mask``."""
    blocks: list[int] = []
    u = mask
    while u:
        lsb = u & -u
        rest = u ^ lsb
        sub_arr = np.array([0], dtype=np.int32)
        rem = rest
        while rem:
            bit = rem & -rem
            sub_arr = np.concatenate((sub_arr, sub_arr | bit))
            rem ^= bit
        b_arr = lsb | sub_arr
        rem_arr = u ^ b_arr
        cands = psi[b_arr] + dp[rem_arr]
        b = int(b_arr[int(np.argmin(cands))])
        if float(psi[b]) < -1e-15:
            blocks.append(b)
        u ^= b
    return tuple(blocks)


def _reconstruct_packing(psi: _Costs, dp: _Costs, s: int) -> tuple[int, ...]:
    """Return disjoint blocks of least total weight."""
    return _reconstruct_packing_from(psi, dp, (1 << s) - 1)


def _evaluate_packing_primal(
    delta: _Costs,
    blocks: tuple[int, ...],
    cause: bool,
    *,
    forbidden: frozenset[int] = frozenset(),
) -> tuple[float, _Row]:
    """Find the cheapest valid assignment of each target to one block or to none."""
    t = delta.shape[0]
    legal_blocks = tuple(b for b in blocks if b not in forbidden)
    if not legal_blocks:
        return 0.0, (0,) * t
    cand_masks = np.array([0, *legal_blocks], dtype=np.intp)
    sub = delta[:, cand_masks]
    slots = sub.argmin(axis=1)
    if cause and int(slots[0]) != 0 and bool(np.all(slots == slots[0])):
        if t == 1:
            slots[0] = 0
        else:
            rows = np.arange(t, dtype=np.intp)
            extra = sub - sub[rows, slots, None]
            extra[rows, slots] = np.inf
            ti, si = divmod(int(extra.argmin()), sub.shape[1])
            slots[ti] = si
    chosen = cand_masks[slots]
    val = math.fsum(float(delta[i, int(chosen[i])]) for i in range(t))
    return val, tuple(int(x) for x in chosen.tolist())


def _evaluate_r1_exact(
    delta: _Costs,
    cause: bool,
    forbidden: frozenset[int] = frozenset(),
    *,
    require_nonempty_target: bool = False,
) -> tuple[float, _Row]:
    """Find the cheapest partition in which every kept source belongs to one block."""
    t, n_sub = delta.shape
    full = n_sub - 1
    zeros_mu = np.zeros(t, dtype=np.float64)
    psi0, psi0_full = _compute_psi(delta, zeros_mu, cause, forbidden)
    scores = psi0.copy()
    scores[0] = np.inf
    scores[full] = psi0_full if (cause and full not in forbidden) else np.inf
    for b in forbidden:
        if 0 < b < n_sub:
            scores[b] = np.inf
    if require_nonempty_target:
        # Blocks with no strictly negative target must still attract at least one.
        no_neg = np.all(delta >= 0.0, axis=0)
        if np.any(no_neg):
            min_pos = delta[:, no_neg].min(axis=0)
            scores[no_neg] = np.where(np.isfinite(scores[no_neg]), min_pos, np.inf)
            scores[0] = np.inf
            if not cause:
                scores[full] = np.inf
            for b in forbidden:
                if 0 < b < n_sub:
                    scores[b] = np.inf
    b_best = int(np.argmin(scores))
    val = float(scores[b_best])
    if not math.isfinite(val):
        return math.inf, (0,) * t
    col = delta[:, b_best]
    picked = col < 0.0
    if not np.any(picked) and require_nonempty_target:
        picked[int(np.argmin(col))] = True
    if cause and np.all(picked):
        picked[int(np.argmax(col))] = False
    row: _Row = tuple(b_best if picked[i] else 0 for i in range(t))
    return math.fsum(float(delta[i, row[i]]) for i in range(t)), row


# ---- Exact backtracking & target-assignment enumeration ----


def _legal_assignment(slots: Sequence[int], cause: bool) -> bool:
    """Whether an assignment of targets to blocks splits the mechanism.

    Some of the blocks offered may go unused. For causes, assigning all targets to
    the same nonempty block leaves the entire mechanism in one part. The all-empty
    assignment is the complete cut. Effect blocks already exclude the full source
    set.
    """
    return not cause or slots[0] == 0 or any(slot != slots[0] for slot in slots)


def _enumerate_assignments_for_packing(
    delta: _Costs,
    blocks: tuple[int, ...],
    budget_delta: float,
    cause: bool,
    *,
    require_all_used: bool = True,
    max_rows: int,
) -> list[_Row]:
    """List the valid assignments of targets to ``blocks`` within ``budget_delta``."""
    t = delta.shape[0]
    if not blocks:
        return [(0,) * t] if budget_delta >= 0.0 else []
    cand_masks: list[int] = [0, *blocks]
    k = len(cand_masks)
    sub = delta[:, cand_masks]
    order = np.argsort(sub, axis=1)
    asc = np.take_along_axis(sub, order, axis=1)
    rem_min = np.concatenate([np.cumsum(asc[::-1, 0])[::-1], [0.0]])
    if float(rem_min[0]) > budget_delta:
        return []
    choices: list[list[tuple[float, int]]] = [
        [
            (float(cost), int(sl))
            for cost, sl in zip(asc[i].tolist(), order[i].tolist(), strict=True)
        ]
        for i in range(t)
    ]
    rem_list: list[float] = [float(x) for x in rem_min.tolist()]
    out: list[_Row] = []
    slots: list[int] = [0] * t
    full_blocks_mask = (1 << (k - 1)) - 1

    def dfs(i: int, acc: float, used: int) -> None:
        if i == t:
            if require_all_used and used != full_blocks_mask:
                return
            if not _legal_assignment(slots, cause):
                return
            out.append(tuple(int(cand_masks[s]) for s in slots))
            if len(out) > max_rows:
                raise _separable_mip.TooManyPartitions
            return
        if require_all_used and (t - i) < (full_blocks_mask ^ used).bit_count():
            return
        after = rem_list[i + 1]
        for cost, sl in choices[i]:
            if acc + cost + after > budget_delta:
                break
            slots[i] = sl
            new_used = used | (1 << (sl - 1)) if sl > 0 else used
            dfs(i + 1, acc + cost, new_used)

    dfs(0, 0.0, 0)
    return out


def _backtrack_exact_rows(
    delta: _Costs,
    mu: _Costs,
    psi: _Costs,
    dp: _Costs,
    c0: float,
    s: int,
    budget_total: float,
    *,
    cause: bool,
    forbidden: frozenset[int] = frozenset(),
    allow_r0: bool = True,
    max_rows: int | None = None,
    max_packings: int = _MAX_PACKINGS_BT,
) -> set[_Row]:
    """List every valid partition with reduced cost at most ``budget_total``.

    Partitions with a single block are examined directly. Those with several are
    found by following the table of the dynamic program backwards, which leaves out
    only choices whose lower bound exceeds the budget.
    """
    cap = _separable_mip.MAX_COLLECTED if max_rows is None else max_rows
    t, n_sub = delta.shape
    full = n_sub - 1
    budget_delta = budget_total - c0
    rows_found: set[_Row] = set()
    packings_visited = 0

    def process_packing(blocks: tuple[int, ...]) -> None:
        nonlocal packings_visited
        packings_visited += 1
        if packings_visited > max_packings:
            raise _separable_mip.TooManyPartitions
        new_rows = _enumerate_assignments_for_packing(
            delta,
            blocks,
            budget_delta,
            cause,
            require_all_used=True,
            max_rows=cap - len(rows_found) + 1,
        )
        rows_found.update(new_rows)
        if len(rows_found) > cap:
            raise _separable_mip.TooManyPartitions

    if allow_r0 and c0 <= budget_total:
        process_packing(())

    # Single-block packings (r = 1) scanned directly at mu = 0 with zero gap.
    zeros_mu = np.zeros(t, dtype=np.float64)
    psi0, psi0_full = _compute_psi(delta, zeros_mu, cause, forbidden)
    r1_limit = budget_delta + 1e-12 * max(1.0, abs(budget_total))
    min_delta = delta.min(axis=0)
    psi0_plus = psi0 + np.maximum(0.0, min_delta)
    r1_proper = np.flatnonzero(psi0_plus[1:full] <= r1_limit) + 1
    for b in r1_proper.tolist():
        if b not in forbidden:
            process_packing((b,))
    if (
        cause
        and full not in forbidden
        and psi0_full + max(0.0, float(min_delta[full])) <= r1_limit
    ):
        process_packing((full,))

    # Multi-block packings (r >= 2) via Lagrangian DP at mu >= 0.
    target_psi = budget_total - (c0 - math.fsum(mu.tolist()))
    dp_pad = 1e-12 * max(1.0, abs(c0), abs(target_psi))
    if float(dp[full]) > target_psi + dp_pad:
        return rows_found

    shifted = delta + mu[:, None]
    min_shifted = shifted.min(axis=0)
    rem_dp = dp[full - np.arange(1, full, dtype=np.int32)]
    slack_p = target_psi + dp_pad - (psi[1:full] + rem_dp)
    # Any block used by >= 1 target incurs excess >= max(0, min_i(delta[i, B] + mu[i])).
    cond = (slack_p >= 0.0) & (min_shifted[1:full] <= slack_p)
    cand_blocks = np.flatnonzero(cond) + 1

    by_lsb: list[list[tuple[int, float, float]]] = [[] for _ in range(s)]
    for b in cand_blocks.tolist():
        if b in forbidden:
            continue
        lsb = (b & -b).bit_length() - 1
        by_lsb[lsb].append((b, float(psi[b]), max(0.0, float(min_shifted[b]))))
    for lst in by_lsb:
        lst.sort(key=lambda item: item[1])

    chosen: list[int] = []

    def dfs(u: int, acc: float) -> None:
        if u == 0:
            if len(chosen) >= 2:
                process_packing(tuple(chosen))
            return
        lsb_mask = u & -u
        bit = lsb_mask.bit_length() - 1
        for b, wb, min_exc in by_lsb[bit]:
            if (b & u) == b:
                rem = u ^ b
                if acc + wb + min_exc + float(dp[rem]) <= target_psi + dp_pad:
                    chosen.append(b)
                    dfs(rem, acc + wb)
                    chosen.pop()
        rem = u ^ lsb_mask
        if acc + float(dp[rem]) <= target_psi + dp_pad:
            dfs(rem, acc)

    dfs(full, 0.0)
    return rows_found


# ---- Target-side dual (Primal-T, O(3**t)) for small t and dense large s ----


def _nu_subset_sums(nu: _Costs, s: int) -> _Costs:
    """Compute ``sum_{u in B} nu[u]`` for every mask ``B`` in ``O(2**s)``."""
    w = np.empty(1 << s, dtype=np.float64)
    w[0] = 0.0
    for u in range(s):
        bit = 1 << u
        w[bit : 2 * bit] = w[:bit] + nu[u]
    return w


@dataclass(frozen=True)
class _PrimalTState:
    """A lower bound with prices on the sources, and the tables that give it."""

    nu: _Costs
    sum_delta: _Costs
    block_cost: _Costs
    dp: _Costs
    valid_s_end: int


def _build_sum_delta(delta: _Costs, forbidden: frozenset[int]) -> _Costs:
    """Build ``sum_delta[C, B] = sum_{i in C} delta[i, B]`` for target subsets ``C``."""
    t, n_sub_s = delta.shape
    n_sub_t = 1 << t
    sum_delta = np.zeros((n_sub_t, n_sub_s), dtype=np.float64)
    for c_mask in range(1, n_sub_t):
        lsb = c_mask & -c_mask
        bit = lsb.bit_length() - 1
        sum_delta[c_mask] = sum_delta[c_mask ^ lsb] + delta[bit]
    for b in forbidden:
        if 0 < b < n_sub_s:
            sum_delta[1:, b] = np.inf
    return sum_delta


def _eval_primal_t_step(
    sum_delta: _Costs,
    nu: _Costs,
    s: int,
    t: int,
    cause: bool,
    valid_s_end: int,
    splits_t: tuple[tuple[int, NDArray[np.int32], NDArray[np.int32]], ...],
) -> tuple[_Costs, _Costs, NDArray[np.int32], NDArray[np.int32]]:
    """Run the dynamic program over sets of targets for the prices ``nu``."""
    n_sub_t = 1 << t
    full_t = n_sub_t - 1
    nu_b = _nu_subset_sums(nu, s)
    scores = sum_delta[1:, 1:valid_s_end] + nu_b[None, 1:valid_s_end]
    best_b_idx = scores.argmin(axis=1)
    best_c_val = scores[np.arange(n_sub_t - 1, dtype=np.intp), best_b_idx]
    phi = np.zeros(n_sub_t, dtype=np.float64)
    best_b = np.zeros(n_sub_t, dtype=np.int32)
    neg_c = best_c_val < 0.0
    phi[1:] = np.where(neg_c, best_c_val, 0.0)
    best_b[1:] = np.where(neg_c, best_b_idx + 1, 0)
    if cause:
        phi[full_t] = 0.0
        best_b[full_t] = 0

    dp = np.zeros(n_sub_t, dtype=np.float64)
    choice = np.zeros(n_sub_t, dtype=np.int32)
    for u, b_arr, rem_arr in splits_t:
        cands = phi[b_arr] + dp[rem_arr]
        idx = int(np.argmin(cands))
        dp[u] = float(cands[idx])
        choice[u] = int(b_arr[idx])
    return phi, dp, best_b, choice


def _primal_t_state_at(
    delta: _Costs,
    nu: _Costs,
    s: int,
    cause: bool,
    forbidden: frozenset[int] = frozenset(),
) -> _PrimalTState:
    """Compute the lower bound and its tables for the prices ``nu``."""
    t, n_sub_s = delta.shape
    valid_s_end = n_sub_s if cause else n_sub_s - 1
    sum_delta = _build_sum_delta(delta, forbidden)
    phi, dp, _, _ = _eval_primal_t_step(
        sum_delta, nu, s, t, cause, valid_s_end, _base_splits(t)
    )
    return _PrimalTState(
        nu=nu, sum_delta=sum_delta, block_cost=phi, dp=dp, valid_s_end=valid_s_end
    )


def _primal_t_extract_and_subgrad(
    sum_delta: _Costs,
    delta: _Costs,
    c0: float,
    s: int,
    full_t: int,
    cause: bool,
    forbidden: frozenset[int],
    best_b: NDArray[np.int32],
    choice: NDArray[np.int32],
) -> tuple[float, _Row, float, _Costs]:
    """Return a valid partition and the subgradient of the bound from its tables."""
    c_blocks: list[int] = []
    b_blocks: list[int] = []
    u = full_t
    while u:
        cb = int(choice[u])
        if best_b[cb] > 0:
            c_blocks.append(cb)
            b_blocks.append(int(best_b[cb]))
        u ^= cb

    order = sorted(
        range(len(b_blocks)),
        key=lambda j: float(sum_delta[c_blocks[j], b_blocks[j]]),
    )
    occ = 0
    chosen_blocks: list[int] = []
    for j in order:
        b = b_blocks[j]
        if not (occ & b):
            occ |= b
            chosen_blocks.append(b)
    p_delta, row = _evaluate_packing_primal(
        delta, tuple(chosen_blocks), cause, forbidden=forbidden
    )

    counts = np.zeros(s, dtype=np.float64)
    raw_cost = c0
    for cb, b in zip(c_blocks, b_blocks, strict=True):
        raw_cost += float(sum_delta[cb, b])
        rem_b = b
        while rem_b:
            lsb = rem_b & -rem_b
            counts[lsb.bit_length() - 1] += 1.0
            rem_b ^= lsb
    return c0 + p_delta, row, raw_cost, counts - 1.0


def _solve_primal_t(
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    *,
    forbidden: frozenset[int] = frozenset(),
    tol: float,
) -> tuple[str, float, float, _Row, _PrimalTState | None]:
    """Find the best lower bound with prices on the sources, for at most 7 targets."""
    t, n_sub_s = delta.shape
    full_t = (1 << t) - 1
    valid_s_end = n_sub_s if cause else n_sub_s - 1

    best_ub = c0
    best_row: _Row = (0,) * t
    r1_delta, r1_row = _evaluate_r1_exact(delta, cause, forbidden)
    if c0 + r1_delta < best_ub:
        best_ub = c0 + r1_delta
        best_row = r1_row
    if best_ub < -tol:
        return "improving", best_ub, best_ub, best_row, None

    sum_delta = _build_sum_delta(delta, forbidden)
    splits_t = _base_splits(t)
    nu = np.zeros(s, dtype=np.float64)
    best_lb = -math.inf
    best_nu = nu.copy()
    best_state: _PrimalTState | None = None

    cuts_alpha: list[float] = []
    cuts_g: list[_Costs] = []
    finite_min = delta[:, 1:valid_s_end]
    finite_min = finite_min[np.isfinite(finite_min)]
    max_nu = float(max(1e-6, (-finite_min.min() if finite_min.size else 0.0) * t))
    radius = max_nu * 0.25

    for it in range(_MAX_DUAL_ITERS):
        phi, dp, best_b, choice = _eval_primal_t_step(
            sum_delta, nu, s, t, cause, valid_s_end, splits_t
        )
        lb = c0 - math.fsum(nu.tolist()) + float(dp[full_t])
        improved = lb > best_lb + 1e-12 * max(1.0, abs(c0))
        if lb > best_lb:
            best_lb = lb
            best_nu = nu.copy()
            best_state = _PrimalTState(
                nu=best_nu,
                sum_delta=sum_delta,
                block_cost=phi,
                dp=dp,
                valid_s_end=valid_s_end,
            )

        ub, row, raw_cost, g = _primal_t_extract_and_subgrad(
            sum_delta, delta, c0, s, full_t, cause, forbidden, best_b, choice
        )
        if ub < best_ub:
            best_ub = ub
            best_row = row
        if best_ub < -tol:
            return "improving", best_lb, best_ub, best_row, best_state
        if best_lb >= -tol or best_ub - best_lb <= tol * max(1.0, abs(c0)):
            return "certified", best_lb, best_ub, best_row, best_state

        cuts_alpha.append(raw_cost)
        cuts_g.append(g)
        if it > 0:
            radius = min(max_nu, radius * 1.5) if improved else radius * 0.5
            if radius < 1e-10 * max_nu:
                break

        bounds: list[tuple[float | None, float | None]] = [(None, best_ub)] + [
            (
                max(0.0, float(best_nu[u_bit]) - radius),
                min(max_nu, float(best_nu[u_bit]) + radius),
            )
            for u_bit in range(s)
        ]
        lp_out = _solve_dual_lp(cuts_alpha, cuts_g, bounds)
        if lp_out is None or lp_out[0] - best_lb <= tol * max(1.0, abs(c0)):
            break
        nu = lp_out[1]

    return "gap", best_lb, best_ub, best_row, best_state


def _backtrack_primal_t_rows(
    state: _PrimalTState,
    delta: _Costs,
    c0: float,
    s: int,
    budget_total: float,
    *,
    cause: bool,
    forbidden: frozenset[int] = frozenset(),
    allow_r0: bool = True,
    max_rows: int | None = None,
) -> set[_Row]:
    """List every valid partition within the budget from the tables over targets."""
    cap = _separable_mip.MAX_COLLECTED if max_rows is None else max_rows
    t = delta.shape[0]
    n_sub_t = 1 << t
    full_t = n_sub_t - 1
    nu_b = _nu_subset_sums(state.nu, s)
    target_phi = budget_total - (c0 - math.fsum(state.nu.tolist()))
    dp_pad = 1e-12 * max(1.0, abs(c0), abs(target_phi))
    rows_found: set[_Row] = set()

    if allow_r0 and c0 <= budget_total:
        rows_found.add((0,) * t)
    if float(state.dp[full_t]) > target_phi + dp_pad:
        return rows_found

    cand_b_for_c: dict[int, list[tuple[float, int]]] = {}
    end = state.valid_s_end
    for c_mask in range(1, n_sub_t):
        if cause and c_mask == full_t:
            continue
        slack_c = target_phi + dp_pad - float(state.dp[full_t ^ c_mask])
        if slack_c < float(state.block_cost[c_mask]) - 1e-12:
            continue
        scores = state.sum_delta[c_mask, 1:end] + nu_b[1:end]
        hits = np.flatnonzero(scores <= slack_c)
        if hits.size:
            order = hits[np.argsort(scores[hits], kind="stable")]
            lst = [
                (float(scores[idx]), int(idx) + 1)
                for idx in order.tolist()
                if (int(idx) + 1) not in forbidden
            ]
            if lst:
                cand_b_for_c[c_mask] = lst

    c_by_lsb: list[list[int]] = [[] for _ in range(t)]
    for c_mask in cand_b_for_c:
        c_by_lsb[(c_mask & -c_mask).bit_length() - 1].append(c_mask)

    row = [0] * t
    budget_delta = budget_total - c0

    def dfs(u: int, acc_phi: float, occupied_s: int, used_blocks: int) -> None:
        if u == 0:
            if not allow_r0 and used_blocks == 0:
                return
            actual = math.fsum(float(delta[i, row[i]]) for i in range(t))
            if actual <= budget_delta + dp_pad:
                rows_found.add(tuple(row))
                if len(rows_found) > cap:
                    raise _separable_mip.TooManyPartitions
            return
        lsb_mask = u & -u
        bit = lsb_mask.bit_length() - 1
        rem_skip = u ^ lsb_mask
        if acc_phi + float(state.dp[rem_skip]) <= target_phi + dp_pad:
            row[bit] = 0
            dfs(rem_skip, acc_phi, occupied_s, used_blocks)
        for c_mask in c_by_lsb[bit]:
            if (c_mask & u) != c_mask:
                continue
            rem = u ^ c_mask
            rem_dp = float(state.dp[rem])
            for score_cb, b in cand_b_for_c[c_mask]:
                if acc_phi + score_cb + rem_dp > target_phi + dp_pad:
                    break
                if occupied_s & b:
                    continue
                tmp = c_mask
                while tmp:
                    lb = tmp & -tmp
                    row[lb.bit_length() - 1] = b
                    tmp ^= lb
                dfs(rem, acc_phi + score_cb, occupied_s | b, used_blocks + 1)

    dfs(full_t, 0.0, 0, 0)
    return rows_found


# ---- Main Lagrangian dual + Ryan-Foster B&B solver for a fixed lambda ----


@dataclass(frozen=True)
class _LambdaResult:
    """Whether some partition has a negative reduced cost at one value of λ.

    ``status`` is ``"improving"`` if one was found, which is then ``row``. It is
    ``"certified"``, ``"certified_bt"`` or ``"certified_bnb"`` if none exists, as
    proved by the bound, by listing the partitions within the gap, or by branching.
    It is ``"gap"`` if neither was shown.
    """

    status: str  # "improving" | "certified" | "certified_bt" | "certified_bnb" | "gap"
    lb: float
    ub: float
    row: _Row
    mu: _Costs
    psi: _Costs | None
    dp: _Costs | None
    primal_t: _PrimalTState | None = None


def _pick_ryan_foster_branch(
    cur_delta: _Costs, best_mu: _Costs, best_blocks: tuple[int, ...]
) -> tuple[int, int]:
    """Choose a target and a source to branch on.

    The target is one that is counted in several blocks, or in none although its
    price is positive.
    """
    t = cur_delta.shape[0]
    shifted = cur_delta + best_mu[:, None]
    for i in range(t):
        claiming = [b for b in best_blocks if shifted[i, b] < -1e-12]
        if len(claiming) >= 2:
            return i, (claiming[0] & -claiming[0]).bit_length() - 1
    unclaimed = [
        (float(best_mu[i]), i)
        for i in range(t)
        if best_mu[i] > 1e-12 and not any(shifted[i, b] < -1e-12 for b in best_blocks)
    ]
    if unclaimed:
        _, target = max(unclaimed)
        finite_proper = np.where(
            np.isfinite(cur_delta[target, 1:-1]), cur_delta[target, 1:-1], np.inf
        )
        b_pref = int(np.argmin(finite_proper)) + 1
        if math.isfinite(float(finite_proper[b_pref - 1])):
            return target, (b_pref & -b_pref).bit_length() - 1
    return -1, -1


def _node_dual_relaxation(
    cur_delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    forbidden: frozenset[int],
    *,
    allow_r0: bool,
) -> tuple[float, float, _Row, tuple[int, ...], _Costs, _Costs, _Costs]:
    """Return the better of two lower bounds for one branch of the search.

    One uses the prices of :func:`_mu_nodup`, the other zero prices.
    """
    t = cur_delta.shape[0]
    zeros_mu = np.zeros(t, dtype=np.float64)
    mu_nd = _mu_nodup(cur_delta, forbidden)
    mu_list = (zeros_mu,) if not np.any(mu_nd > 0) else (mu_nd, zeros_mu)

    best_lb = -math.inf
    best_ub = math.inf
    best_row: _Row = (0,) * t
    best_blocks: tuple[int, ...] = ()
    best_mu = zeros_mu
    best_psi: _Costs | None = None
    best_dp: _Costs | None = None

    for mu_cand in mu_list:
        psi_m, psi_full = _compute_psi(cur_delta, mu_cand, cause, forbidden)
        dp_val, dp_arr = _subset_dp(psi_m, s)
        # The DP packs proper subsets. A cause can also retain every
        # source in one block with at least one target detached. Pruning
        # must preserve every such assignment within the collection budget.
        lb = c0 - math.fsum(mu_cand.tolist()) + min(dp_val, psi_full)
        blocks = _reconstruct_packing(psi_m, dp_arr, s)
        if blocks:
            p_d, p_row = _evaluate_packing_primal(
                cur_delta, blocks, cause, forbidden=forbidden
            )
            if (allow_r0 or any(p_row)) and c0 + p_d < best_ub:
                best_ub = c0 + p_d
                best_row = p_row
        if lb > best_lb:
            best_lb = lb
            best_blocks = blocks
            best_mu = mu_cand
            best_psi = psi_m
            best_dp = dp_arr

    assert best_psi is not None and best_dp is not None
    return best_lb, best_ub, best_row, best_blocks, best_mu, best_psi, best_dp


def _ryan_foster_close(
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    *,
    forbidden: frozenset[int],
    tol: float,
    collect_budget: float | None = None,
    allow_r0: bool = True,
    max_rows: int | None = None,
) -> tuple[bool, float, _Row, set[_Row]]:
    """Decide by branching if a better partition exists, or list all in a budget.

    If a target is counted in two disjoint blocks, take a source of one of them.
    Either the target keeps that source or keeps nothing, or it does not keep the
    source. Every valid assignment belongs to one of these branches, and in both the
    bound is computed by the same ``O(3**s)`` program.
    """
    t = delta.shape[0]
    cap = _separable_mip.MAX_COLLECTED if max_rows is None else max_rows
    best_ub = c0 if allow_r0 else math.inf
    best_row: _Row = (0,) * t
    collected: set[_Row] = set()
    if collect_budget is not None and allow_r0 and c0 <= collect_budget:
        collected.add((0,) * t)

    masks_arr = np.arange(1 << s, dtype=np.int32)
    nodes = 0
    aborted = False
    prune_limit = (-tol) if collect_budget is None else collect_budget

    def try_local_collect(
        cur_delta: _Costs,
        mu: _Costs,
        psi: _Costs,
        dp: _Costs,
        budget: float,
        max_packings: int,
    ) -> bool:
        nonlocal best_ub, best_row
        try:
            found = _backtrack_exact_rows(
                cur_delta,
                mu,
                psi,
                dp,
                c0,
                s,
                budget,
                cause=cause,
                forbidden=forbidden,
                allow_r0=allow_r0,
                max_rows=cap - len(collected) + 1 if collect_budget is not None else cap,
                max_packings=max_packings,
            )
        except _separable_mip.TooManyPartitions:
            if len(collected) > cap:
                raise
            return False
        for r in found:
            val = c0 + math.fsum(float(cur_delta[i, r[i]]) for i in range(t))
            if val < best_ub:
                best_ub = val
                best_row = r
        if collect_budget is not None:
            collected.update(found)
            if len(collected) > cap:
                raise _separable_mip.TooManyPartitions
        return True

    def recurse(cur_delta: _Costs) -> None:
        nonlocal best_ub, best_row, nodes, aborted
        if aborted or (collect_budget is None and best_ub < -tol):
            return
        nodes += 1
        if nodes > _MAX_BNB_NODES:
            aborted = True
            return

        r1_d, r1_row = _evaluate_r1_exact(
            cur_delta, cause, forbidden, require_nonempty_target=not allow_r0
        )
        if c0 + r1_d < best_ub:
            best_ub = c0 + r1_d
            best_row = r1_row
        if collect_budget is None and best_ub < -tol:
            return

        best_lb, node_ub, node_row, best_blocks, best_mu, best_psi, best_dp = (
            _node_dual_relaxation(cur_delta, c0, s, cause, forbidden, allow_r0=allow_r0)
        )
        if node_ub < best_ub:
            best_ub = node_ub
            best_row = node_row
        if (
            collect_budget is None and best_ub < -tol
        ) or best_lb > prune_limit + 1e-12 * max(1.0, abs(c0)):
            return

        if (
            collect_budget is not None
            and collect_budget - best_lb <= 1e-6 * max(1.0, abs(c0))
            and try_local_collect(
                cur_delta, best_mu, best_psi, best_dp, collect_budget, 512
            )
        ):
            return

        b_target, b_bit = _pick_ryan_foster_branch(cur_delta, best_mu, best_blocks)
        if b_target < 0 or b_bit < 0:
            leaf_budget = collect_budget if collect_budget is not None else 0.0
            if not try_local_collect(
                cur_delta, best_mu, best_psi, best_dp, leaf_budget, _MAX_PACKINGS_BT
            ):
                aborted = True
            return

        has_bit = (masks_arr & (1 << b_bit)) != 0
        d1 = cur_delta.copy()
        d1[b_target, (~has_bit) & (masks_arr != 0)] = np.inf
        recurse(d1)
        if not aborted and not (collect_budget is None and best_ub < -tol):
            d2 = cur_delta.copy()
            d2[b_target, has_bit] = np.inf
            recurse(d2)

    recurse(delta)
    return not aborted, best_ub, best_row, collected


def _primal_s_subgradient(
    delta: _Costs, mu: _Costs, blocks: tuple[int, ...], c0: float, cause: bool
) -> tuple[float, _Costs]:
    """Return the subgradient of the bound: each target's number of blocks minus one.

    For causes at most ``t - 1`` targets count for a block.
    """
    t = delta.shape[0]
    shifted = delta + mu[:, None]
    counts = np.zeros(t, dtype=np.float64)
    raw_cost = c0
    for b in blocks:
        col = shifted[:, b]
        picked = col < 0.0
        if cause and np.all(picked):
            picked[int(np.argmax(col))] = False
        counts += picked
        raw_cost += math.fsum(float(delta[i, b]) for i in range(t) if picked[i])
    return raw_cost, counts - 1.0


def _bundle_step_primal_s(
    cuts_alpha: Sequence[float],
    cuts_g: Sequence[_Costs],
    best_mu: _Costs,
    max_gain: _Costs,
    best_ub: float,
    best_lb: float,
    radius: float,
    c0: float,
    tol: float,
) -> tuple[_Costs, float] | None:
    """Propose the next prices on the targets, or ``None`` if none raise the bound."""
    t = len(best_mu)
    bounds: Sequence[tuple[float | None, float | None]] = [
        (None, best_ub),
        *(
            (
                max(0.0, float(best_mu[i]) - radius),
                min(float(max_gain[i]) + 1e-9, float(best_mu[i]) + radius),
            )
            for i in range(t)
        ),
    ]
    lp_out = _solve_dual_lp(cuts_alpha, cuts_g, bounds)
    if lp_out is None:
        return None
    val, next_mu = lp_out
    if val - best_lb > tol * max(1.0, abs(c0)):
        return next_mu, radius
    bounds_full: Sequence[tuple[float | None, float | None]] = [
        (None, best_ub),
        *((0.0, float(mg) + 1e-9) for mg in max_gain),
    ]
    lp_full = _solve_dual_lp(cuts_alpha, cuts_g, bounds_full)
    if lp_full is None or lp_full[0] - best_lb <= tol * max(1.0, abs(c0)):
        return None
    return np.maximum(0.0, 0.5 * best_mu + 0.5 * lp_full[1]), radius * 2.0


def _close_primal_s_gap(
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    forbidden: frozenset[int],
    tol: float,
    best_lb: float,
    best_ub: float,
    best_row: _Row,
    best_mu: _Costs,
    best_psi: _Costs,
    best_dp: _Costs,
) -> _LambdaResult:
    """Settle the test of λ by listing or branching when the bound does not."""
    t = delta.shape[0]
    try:
        rows = _backtrack_exact_rows(
            delta,
            best_mu,
            best_psi,
            best_dp,
            c0,
            s,
            min(0.0, best_ub) + tol,
            cause=cause,
            forbidden=forbidden,
            max_packings=4096,
        )
        for r in rows:
            val = c0 + math.fsum(float(delta[i, r[i]]) for i in range(t))
            if val < best_ub:
                best_ub = val
                best_row = r
        st = "improving" if best_ub < -tol else "certified_bt"
        return _LambdaResult(st, best_lb, best_ub, best_row, best_mu, best_psi, best_dp)
    except _separable_mip.TooManyPartitions:
        pass

    closed, bnb_ub, bnb_row, _ = _ryan_foster_close(
        delta, c0, s, cause, forbidden=forbidden, tol=tol
    )
    if bnb_ub < best_ub:
        best_ub = bnb_ub
        best_row = bnb_row
    if best_ub < -tol:
        status = "improving"
    elif closed:
        status = "certified_bnb"
    else:
        status = "gap"
    return _LambdaResult(status, best_lb, best_ub, best_row, best_mu, best_psi, best_dp)


def _solve_for_lambda(
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    *,
    forbidden: frozenset[int] = frozenset(),
    tol: float,
    close_gap: bool = True,
) -> _LambdaResult:
    """Test whether any valid partition has reduced cost strictly below ``-tol``."""
    t = delta.shape[0]
    zeros_mu = np.zeros(t, dtype=np.float64)
    best_ub = c0
    best_row: _Row = (0,) * t

    r1_delta, r1_row = _evaluate_r1_exact(delta, cause, forbidden)
    if c0 + r1_delta < best_ub:
        best_ub = c0 + r1_delta
        best_row = r1_row
    if best_ub < -tol:
        return _LambdaResult(
            "improving", best_ub, best_ub, best_row, zeros_mu, None, None
        )

    mu_nodup = _mu_nodup(delta, forbidden)
    if s >= 14 and t <= 7:
        psi_probe, _ = _compute_psi(delta, mu_nodup, cause, forbidden)
        if len(_nondominated_negative_masks(psi_probe, s)) > 2048:
            st, lb_t, ub_t, row_t, pt_state = _solve_primal_t(
                delta, c0, s, cause, forbidden=forbidden, tol=tol
            )
            if st in ("improving", "certified"):
                return _LambdaResult(
                    st, lb_t, ub_t, row_t, zeros_mu, None, None, primal_t=pt_state
                )

    mu = mu_nodup.copy()
    best_lb = -math.inf
    best_mu = mu.copy()
    best_psi: _Costs | None = None
    best_dp: _Costs | None = None
    cuts_alpha: list[float] = []
    cuts_g: list[_Costs] = []
    finite_proper = np.where(np.isfinite(delta[:, 1:-1]), delta[:, 1:-1], 0.0)
    max_gain = np.maximum(0.0, -finite_proper.min(axis=1))
    radius = max(1e-6, float(max_gain.max()) * 0.5)

    for it in range(_MAX_DUAL_ITERS):
        psi, _ = _compute_psi(delta, mu, cause, forbidden)
        dp_val, dp = _subset_dp(psi, s)
        lb = c0 - math.fsum(mu.tolist()) + dp_val
        improved = lb > best_lb + 1e-12 * max(1.0, abs(c0))
        if lb > best_lb:
            best_lb, best_mu, best_psi, best_dp = lb, mu.copy(), psi, dp

        blocks = _reconstruct_packing(psi, dp, s)
        p_delta, row = _evaluate_packing_primal(
            delta, blocks, cause, forbidden=forbidden
        )
        if c0 + p_delta < best_ub:
            best_ub, best_row = c0 + p_delta, row

        if best_ub < -tol:
            return _LambdaResult(
                "improving", best_lb, best_ub, best_row, best_mu, best_psi, best_dp
            )
        if best_lb >= -tol or best_ub - best_lb <= tol * max(1.0, abs(c0)):
            return _LambdaResult(
                "certified", best_lb, best_ub, best_row, best_mu, best_psi, best_dp
            )

        raw_cost, g = _primal_s_subgradient(delta, mu, blocks, c0, cause)
        cuts_alpha.append(raw_cost)
        cuts_g.append(g)
        if it == 0 and np.any(mu_nodup > 0) and np.all(g <= 0):
            mu = np.where(g < 0, 0.0, mu)
            continue
        if it > 0:
            radius = (
                min(float(max_gain.max()) + 1e-6, radius * 1.5)
                if improved
                else radius * 0.5
            )
            if radius < 1e-10 * max(1.0, float(max_gain.max())):
                break

        step = _bundle_step_primal_s(
            cuts_alpha, cuts_g, best_mu, max_gain, best_ub, best_lb, radius, c0, tol
        )
        if step is None:
            break
        mu, radius = step

    if close_gap and best_dp is not None and best_psi is not None:
        return _close_primal_s_gap(
            delta,
            c0,
            s,
            cause,
            forbidden,
            tol,
            best_lb,
            best_ub,
            best_row,
            best_mu,
            best_psi,
            best_dp,
        )
    return _LambdaResult("gap", best_lb, best_ub, best_row, best_mu, best_psi, best_dp)


# ---- Exact runner-up search (|B*| + 2 exclusion decomposition) ----


def _seed_runner_up_trials(
    terms: _Costs,
    weights: _Costs,
    direction: Direction,
    winner: _Row,
    lam_star: float,
) -> list[_Row]:
    """List valid partitions near ``winner``, to bound the second-least normalized φ."""
    cause = direction == Direction.CAUSE
    t, n_sub = terms.shape
    full = n_sub - 1
    winner_blocks = tuple(sorted(set(winner) - {0}))
    reduced = terms - lam_star * weights
    # A single effect target cannot keep every source. In particular, if
    # every other target is detached, the full mask looks compatible but
    # would put the entire mechanism in one nonempty part (Eq. 38).
    if not cause:
        reduced[:, -1] = np.inf
    cands: set[_Row] = set()
    cands.update(_mask_mip._neighbors(winner, reduced, cause))  # pyright: ignore[reportPrivateUsage]
    cands.update(_mask_mip._block_changes(winner, full, cause))  # pyright: ignore[reportPrivateUsage]
    unused = full ^ sum(winner_blocks)
    rem = unused
    while rem:
        bit = rem & -rem
        rem ^= bit
        for b in winner_blocks:
            nb = b | bit
            if nb == full and not cause:
                continue
            trial = tuple(nb if x == b else x for x in winner)
            if _mask_mip._compatible(trial, cause):  # pyright: ignore[reportPrivateUsage]
                cands.add(trial)
        for ti in range(t):
            trial = (*winner[:ti], bit, *winner[ti + 1 :])
            if _mask_mip._compatible(trial, cause):  # pyright: ignore[reportPrivateUsage]
                cands.add(trial)
    for ti in range(t):
        for b in (0, *winner_blocks):
            if b != winner[ti]:
                trial = (*winner[:ti], b, *winner[ti + 1 :])
                if _mask_mip._compatible(trial, cause):  # pyright: ignore[reportPrivateUsage]
                    cands.add(trial)
    cands.add((0,) * t)
    cands.discard(winner)
    return sorted(cands)


def _best_other_assignment_on_blocks(
    delta: _Costs,
    winner_blocks: tuple[int, ...],
    winner: _Row,
    cause: bool,
) -> _Row | None:
    """Find the cheapest assignment to the winner's blocks other than the winner."""
    masks = (0, *winner_blocks)
    best = tuple(masks[int(i)] for i in delta[:, masks].argmin(axis=1))
    if best != winner and _legal_assignment(best, cause):
        return best

    # Each change from the independent optimum costs at least zero.
    # If all targets chose one nonempty cause block, any single change
    # splits them. If the optimum is the legal winner, at most one target
    # can collapse the split by changing alone (there are >= 4 targets).
    # Thus every multi-target alternative contains a legal single change
    # that differs from the winner and costs no more.
    best_inc = math.inf
    other: _Row | None = None
    for i, original in enumerate(best):
        for mask in masks:
            if mask == original:
                continue
            inc = float(delta[i, mask]) - float(delta[i, original])
            if inc >= best_inc:
                continue
            candidate = (*best[:i], mask, *best[i + 1 :])
            if candidate != winner and _legal_assignment(candidate, cause):
                best_inc, other = inc, candidate
    return other


def _solve_strict_nonempty_packing(
    delta_r: _Costs,
    c0_r: float,
    r_s: int,
    *,
    allow_full_block: bool,
    cause_r: bool,
    tol: float,
) -> tuple[str, float, _Row]:
    """Find the cheapest choice of blocks in which at least one block is used.

    It serves the runner-up search for partitions that keep the winner's blocks and
    use at least one block of the remaining sources ``R``. For causes a block keeps
    at most ``t - 1`` targets. ``allow_full_block`` permits the block ``R`` itself,
    for effects when ``R`` is a proper subset of the sources.
    """
    t, n_sub = delta_r.shape
    full = n_sub - 1
    r1_d, r1_row = _evaluate_r1_exact(
        delta_r, cause=cause_r, require_nonempty_target=True
    )
    if allow_full_block:
        col = delta_r[:, full]
        picked = col < 0.0
        if not np.any(picked):
            picked[int(np.argmin(col))] = True
        full_d = math.fsum(float(col[i]) for i in range(t) if picked[i])
        if full_d < r1_d:
            r1_d = full_d
            r1_row = tuple(full if picked[i] else 0 for i in range(t))

    best_ub = c0_r + r1_d
    best_row = r1_row
    if best_ub < -tol or r_s <= 1:
        return ("improving" if best_ub < -tol else "certified"), best_ub, best_row

    # Fast lower bound for r >= 2 inside R via psi_mu^+(B_1) + dp_mu[R \ B_1].
    mu = _mu_nodup(delta_r)
    psi, _ = _compute_psi(delta_r, mu, cause_r)
    _, dp = _subset_dp(psi, r_s)
    shifted = delta_r + mu[:, None]
    psi_plus = np.where(np.any(shifted < 0.0, axis=0), psi, shifted.min(axis=0))
    rem_dp = dp[full - np.arange(1, full, dtype=np.int32)]
    cand_lb = psi_plus[1:full] + rem_dp
    best_b1_idx = int(np.argmin(cand_lb))
    lb = c0_r - math.fsum(mu.tolist()) + float(cand_lb[best_b1_idx])
    if lb >= -tol:
        return "certified", lb, best_row

    b1 = best_b1_idx + 1
    rem_blocks = (b1, *_reconstruct_packing_from(psi, dp, full ^ b1))
    p_d, p_row = _evaluate_packing_primal(delta_r, rem_blocks, cause_r)
    if any(p_row) and c0_r + p_d < best_ub:
        best_ub, best_row = c0_r + p_d, p_row
        if best_ub < -tol:
            return "improving", best_ub, best_row

    res = _solve_for_lambda(delta_r, c0_r, r_s, cause_r, tol=tol)
    if res.status == "improving" and any(res.row):
        return "improving", res.lb, res.row
    closed, bnb_ub, bnb_row, _ = _ryan_foster_close(
        delta_r, c0_r, r_s, cause_r, forbidden=frozenset(), tol=tol, allow_r0=False
    )
    if bnb_ub < best_ub and any(bnb_row):
        best_ub, best_row = bnb_ub, bnb_row
    if best_ub < -tol:
        status = "improving"
    elif closed:
        status = "certified_bt"
    else:
        status = "gap"
    return status, best_ub, best_row


def _global_masks_for_bits(bits: Sequence[int]) -> NDArray[np.intp]:
    """Map masks over the sources ``bits`` to masks over all sources."""
    r_s = len(bits)
    gmask = np.zeros(1 << r_s, dtype=np.intp)
    if r_s:
        local = np.arange(1 << r_s, dtype=np.intp)
        for pos, bit in enumerate(bits):
            gmask |= ((local >> pos) & 1) << bit
    return gmask


def _collect_forbidden_rivals(
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    b_forbid: int,
    cert: _LambdaResult | None,
    pad: float,
) -> set[_Row]:
    """List the partitions within ``pad`` that do not use the block ``b_forbid``."""
    forb = frozenset({b_forbid})
    if cert is not None and cert.primal_t is not None:
        pt_s = _primal_t_state_at(delta, cert.primal_t.nu, s, cause, forb)
        try:
            return _backtrack_primal_t_rows(
                pt_s, delta, c0, s, pad, cause=cause, forbidden=forb
            )
        except _separable_mip.TooManyPartitions:
            pass
    mu_f = cert.mu if cert is not None else _mu_nodup(delta, forb)
    psi_f, _ = _compute_psi(delta, mu_f, cause, forb)
    _, dp_f = _subset_dp(psi_f, s)
    try:
        return _backtrack_exact_rows(
            delta, mu_f, psi_f, dp_f, c0, s, pad, cause=cause, forbidden=forb
        )
    except _separable_mip.TooManyPartitions:
        closed, _, _, bnb_rows = _ryan_foster_close(
            delta, c0, s, cause, forbidden=forb, tol=pad, collect_budget=pad
        )
        if not closed:
            raise
        return bnb_rows


def _collect_unused_block_rivals(
    reduced: _Costs,
    delta: _Costs,
    c0: float,
    winner_blocks: tuple[int, ...],
    gmask: NDArray[np.intp],
    r_s: int,
    cause: bool,
    pad: float,
) -> set[_Row]:
    """List the partitions that keep the winner's blocks and use at least one more."""
    base_masks = np.array([0, *winner_blocks], dtype=np.intp)
    base_costs = reduced[:, base_masks].min(axis=1)
    c0_r = math.fsum(base_costs.tolist())
    delta_r = reduced[:, gmask] - base_costs[:, None]
    delta_r[:, 0] = 0.0
    r_full = (1 << r_s) - 1

    mu_r = _mu_nodup(delta_r)
    psi_r, _ = _compute_psi(delta_r, mu_r, cause)
    _, dp_r = _subset_dp(psi_r, r_s)
    try:
        r_rows = _backtrack_exact_rows(
            delta_r, mu_r, psi_r, dp_r, c0_r, r_s, pad, cause=cause, allow_r0=False
        )
    except _separable_mip.TooManyPartitions:
        closed, _, _, r_rows = _ryan_foster_close(
            delta_r,
            c0_r,
            r_s,
            cause,
            forbidden=frozenset(),
            tol=pad,
            collect_budget=pad,
            allow_r0=False,
        )
        if not closed:
            raise

    # For EFFECT with nonempty winner_blocks, R is a proper subset of S so B = R fits.
    if not cause and winner_blocks:
        r_limit = pad - c0_r + 1e-12 * max(1.0, abs(c0_r))
        psi_r_full = float(np.minimum(0.0, delta_r[:, r_full]).sum())
        if psi_r_full + max(0.0, float(delta_r[:, r_full].min())) <= r_limit:
            r_rows.update(
                _enumerate_assignments_for_packing(
                    delta_r,
                    (r_full,),
                    r_limit,
                    cause=False,
                    require_all_used=True,
                    max_rows=_separable_mip.MAX_COLLECTED,
                )
            )

    rivals: set[_Row] = set()
    seen_r_sets: set[tuple[int, ...]] = set()
    for rr in r_rows:
        if not any(rr):
            continue
        r_blocks_used = tuple(sorted({int(gmask[x]) for x in rr if x}))
        if r_blocks_used in seen_r_sets:
            continue
        seen_r_sets.add(r_blocks_used)
        all_blocks = (*winner_blocks, *r_blocks_used)
        rivals.update(
            _enumerate_assignments_for_packing(
                delta,
                all_blocks,
                pad - c0,
                cause,
                require_all_used=True,
                max_rows=_separable_mip.MAX_COLLECTED,
            )
        )
        if len(rivals) > _separable_mip.MAX_COLLECTED:
            raise _separable_mip.TooManyPartitions
    return rivals


def _find_runner_up_rows(
    values: _kernels.MechanismFactors,
    direction: Direction,
    terms: _Costs,
    weights: _Costs,
    winner: _Row,
    lam_star: float,
    pad: float,
) -> set[_Row] | None:
    """Return every partition within rounding of the second-best normalized φ.

    Every partition other than the winner belongs to at least one of these cases,
    which are searched separately:

    - it has the same blocks as the winner, assigned to other targets;
    - it lacks one of the winner's blocks (one case per block);
    - it has all the winner's blocks and at least one more.

    Returns ``None`` if the second-best value cannot be proved.
    """
    cause = direction == Direction.CAUSE
    s, t = values.n_sources, values.n_targets
    full = (1 << s) - 1
    winner_blocks = tuple(sorted(set(winner) - {0}))
    seed_rows = _seed_runner_up_trials(terms, weights, direction, winner, lam_star)
    if not seed_rows:
        return None
    seed_arr = np.array(seed_rows, dtype=np.intp)
    phi_s = values.signed_phi(seed_arr)
    if phi_s is None:
        return None
    lam2 = float(np.maximum(values.signed_normalized_phi(phi_s, seed_arr), 0.0).min())

    def tighten_with(row: _Row) -> bool:
        nonlocal lam2
        if row == winner:
            return False
        arr = np.array([row], dtype=np.intp)
        phi_n = values.signed_phi(arr)
        if phi_n is None:
            return False
        # numerics: exact — bound-tightening trial upper bound; final comparison replays.
        norm_n = max(0.0, float(values.signed_normalized_phi(phi_n, arr)[0]))
        # numerics: exact — strict improvement of the Dinkelbach trial ratio.
        if norm_n < lam2 - 1e-13 * max(1.0, abs(lam2)):
            lam2 = norm_n
            return True
        return False

    # Phase 1: Certify exact lam2 across all |B*| + 2 exclusion cases.
    if winner_blocks:
        for _ in range(_MAX_DINKELBACH_ITERS):
            reduced = terms - lam2 * weights
            delta = reduced - reduced[:, :1]
            cand = _best_other_assignment_on_blocks(delta, winner_blocks, winner, cause)
            if cand is None or not tighten_with(cand):
                break

    forb_certs: dict[int, _LambdaResult] = {}
    for b_forbid in winner_blocks:
        forb = frozenset({b_forbid})
        for _ in range(_MAX_DINKELBACH_ITERS):
            reduced = terms - lam2 * weights
            c0 = math.fsum(reduced[:, 0].tolist())
            delta = reduced - reduced[:, :1]
            res = _solve_for_lambda(delta, c0, s, cause, forbidden=forb, tol=pad)
            if res.status == "improving" and tighten_with(res.row):
                continue
            if res.status == "gap":
                return None
            forb_certs[b_forbid] = res
            break

    unused_bits = full ^ sum(winner_blocks)
    r_bits = [bit for bit in range(s) if unused_bits & (1 << bit)]
    r_s = len(r_bits)
    gmask = _global_masks_for_bits(r_bits)
    if r_s:
        base_masks = np.array([0, *winner_blocks], dtype=np.intp)
        for _ in range(_MAX_DINKELBACH_ITERS):
            reduced = terms - lam2 * weights
            base_costs = reduced[:, base_masks].min(axis=1)
            base_best = base_masks[reduced[:, base_masks].argmin(axis=1)]
            c0_r = math.fsum(base_costs.tolist())
            delta_r = reduced[:, gmask] - base_costs[:, None]
            delta_r[:, 0] = 0.0
            st_r, _, row_r = _solve_strict_nonempty_packing(
                delta_r,
                c0_r,
                r_s,
                allow_full_block=(not cause) and bool(winner_blocks),
                cause_r=cause,
                tol=pad,
            )
            if st_r == "improving" and any(row_r):
                full_row = tuple(
                    int(gmask[row_r[i]]) if row_r[i] else int(base_best[i])
                    for i in range(t)
                )
                if _mask_mip._compatible(full_row, cause) and tighten_with(full_row):  # pyright: ignore[reportPrivateUsage]
                    continue
            if st_r == "gap":
                return None
            break

    # Phase 2: Collect all rivals at threshold thr2 = lam2 * (1 + _WINDOW) + pad.
    thr2 = lam2 * (1.0 + _WINDOW) + pad
    reduced = terms - thr2 * weights
    c0 = math.fsum(reduced[:, 0].tolist())
    delta = reduced - reduced[:, :1]
    rivals: set[_Row] = set()

    def add_rivals(rows: Iterable[_Row]) -> None:
        rivals.update(rows)
        rivals.discard(winner)
        if len(rivals) > _separable_mip.MAX_COLLECTED:
            raise _separable_mip.TooManyPartitions

    if winner_blocks:
        add_rivals(
            _enumerate_assignments_for_packing(
                delta,
                winner_blocks,
                pad - c0,
                cause,
                require_all_used=False,
                # This case also enumerates the winner itself.
                max_rows=_separable_mip.MAX_COLLECTED + 1,
            )
        )
    for b_forbid in winner_blocks:
        add_rivals(
            _collect_forbidden_rivals(
                delta, c0, s, cause, b_forbid, forb_certs.get(b_forbid), pad
            )
        )
    if r_s:
        add_rivals(
            _collect_unused_block_rivals(
                reduced, delta, c0, winner_blocks, gmask, r_s, cause, pad
            )
        )
    return rivals


# ---- Exact prefix-ordered first-zero search (shortcircuit=True, general reducible) ----


def _check_prefix_leaf(
    rows: set[_Row],
    direction: Direction,
    sources: int,
    values: _kernels.MechanismFactors,
    review_stop: _separable_mip.StopReview | None,
) -> _PrefixHit | None:
    """Return the partitions up to the first that stops the search, if one does."""
    if not rows:
        return None
    shared, parts, _ = _mask_mip._locate(rows, direction, sources, True)  # pyright: ignore[reportPrivateUsage]
    phi = values.signed_phi(shared)
    if phi is None:
        return None
    if review_stop is not None:
        review_stop(phi, shared)
    stop = _kernels.first_reducible(np.maximum(phi, 0.0))
    return None if stop is None else (shared[: stop + 1], parts[: stop + 1])


def _effect_leaf_rows(terms: _Costs, blocks: list[int], pad: float) -> set[_Row]:
    """List the assignments to these mechanism blocks with φ at most ``pad``."""
    t = terms.shape[0]
    cand_masks: list[int] = [0, *blocks]
    sub = terms[:, cand_masks]
    order = np.argsort(sub, axis=1)
    asc = np.take_along_axis(sub, order, axis=1)
    rem_min = np.concatenate([np.cumsum(asc[::-1, 0])[::-1], [0.0]])
    if float(rem_min[0]) > pad:
        return set()
    choices: list[list[tuple[float, int]]] = [
        [
            (float(cost), int(sl))
            for cost, sl in zip(asc[i].tolist(), order[i].tolist(), strict=True)
        ]
        for i in range(t)
    ]
    rem_list: list[float] = [float(x) for x in rem_min.tolist()]
    k_blks = len(blocks)
    found: set[_Row] = set()
    slots: list[int] = [0] * t

    def dfs_t(i: int, acc: float, used_mask: int) -> None:
        if i == t:
            if k_blks - used_mask.bit_count() <= 1:
                found.add(tuple(int(cand_masks[sl]) for sl in slots))
                if len(found) > _separable_mip.MAX_COLLECTED:
                    raise _separable_mip.TooManyPartitions
            return
        if k_blks - used_mask.bit_count() - 1 > t - i:
            return
        after = rem_list[i + 1]
        for cost, sl in choices[i]:
            if acc + cost + after > pad:
                break
            slots[i] = sl
            nu = used_mask | (1 << (sl - 1)) if sl > 0 else used_mask
            dfs_t(i + 1, acc + cost, nu)

    dfs_t(0, 0.0, 0)
    return found


def _first_zero_effect_prefix(
    terms: _Costs,
    values: _kernels.MechanismFactors,
    pad: float,
    review_stop: _separable_mip.StopReview | None,
) -> _PrefixHit | None:
    """Find the first partition over which the φ of an effect is zero or negative."""
    t, n_sub = terms.shape
    m = values.n_sources
    full = n_sub - 1
    max_b = min(m, t + 1)
    all_masks = np.arange(n_sub, dtype=np.int32)
    nodes = 0

    def prefix_lower_bound(blocks: list[int], unassigned_mask: int) -> float:
        best = np.full(t, np.inf, dtype=np.float64)
        in_un = (all_masks & ~unassigned_mask) == 0
        in_un[full] = False
        if np.any(in_un):
            np.minimum(best, terms[:, in_un].min(axis=1), out=best)
        for bmask in blocks:
            allowed_union = bmask | unassigned_mask
            ok = ((all_masks & bmask) == bmask) & ((all_masks & ~allowed_union) == 0)
            ok[full] = False
            if np.any(ok):
                np.minimum(best, terms[:, ok].min(axis=1), out=best)
        return math.fsum(best.tolist())

    def find_first_leaf(pos: int, blocks: list[int], un_mask: int) -> _PrefixHit | None:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_PREFIX_NODES:
            raise _separable_mip.TooManyPartitions
        if prefix_lower_bound(blocks, un_mask) > pad:
            return None
        if pos < 0:
            if len(blocks) < 2:
                return None
            return _check_prefix_leaf(
                _effect_leaf_rows(terms, blocks, pad),
                Direction.EFFECT,
                m,
                values,
                review_stop,
            )

        bit = 1 << pos
        next_un = un_mask ^ bit
        for j in range(len(blocks)):
            old = blocks[j]
            blocks[j] = old | bit
            res = find_first_leaf(pos - 1, blocks, next_un)
            blocks[j] = old
            if res is not None:
                return res
        if len(blocks) < max_b:
            return find_first_leaf(pos - 1, [bit, *blocks], next_un)
        return None

    init_bit = 1 << (m - 1)
    return find_first_leaf(m - 2, [init_bit], full ^ init_bit)


def _cause_leaf_rows(
    terms: _Costs, blocks: list[list[int]], s: int, pad: float
) -> set[_Row]:
    """List the partitions with φ at most ``pad`` for one division of the mechanism."""
    t = terms.shape[0]
    w_blk = np.stack([terms[blk].sum(axis=0) for blk in blocks], axis=0)
    c0 = math.fsum(w_blk[:, 0].tolist())
    delta = w_blk - w_blk[:, :1]
    mu = _mu_nodup(delta)
    psi, _ = _compute_psi(delta, mu, cause=True)
    _, dp = _subset_dp(psi, s)
    blk_rows = _backtrack_exact_rows(delta, mu, psi, dp, c0, s, pad, cause=True)
    valid: set[_Row] = set()
    for brow in blk_rows:
        if brow.count(0) > 1:
            continue
        nonzeros = [mask for mask in brow if mask != 0]
        if len(nonzeros) != len(set(nonzeros)):
            continue
        full_row = [0] * t
        for blk, mask in zip(blocks, brow, strict=True):
            for ti in blk:
                full_row[ti] = mask
        valid.add(tuple(full_row))
    return valid


def _first_zero_cause_prefix(
    terms: _Costs,
    values: _kernels.MechanismFactors,
    pad: float,
    review_stop: _separable_mip.StopReview | None,
) -> _PrefixHit | None:
    """Find the first partition over which the φ of a cause is zero or negative."""
    t = terms.shape[0]
    s = values.n_sources
    max_b = min(t, s + 1)
    nodes = 0

    def prefix_lower_bound(blocks: list[list[int]], unassigned: list[int]) -> float:
        rows_list = [terms[blk].sum(axis=0) for blk in blocks]
        rows_list.extend(terms[u_t] for u_t in unassigned)
        sub_terms = np.stack(rows_list, axis=0)
        c0 = math.fsum(sub_terms[:, 0].tolist())
        delta = sub_terms - sub_terms[:, :1]
        r1_d, _ = _evaluate_r1_exact(delta, cause=True)
        if c0 + r1_d <= pad:
            return c0 + r1_d
        mu = _mu_nodup(delta)
        psi, _ = _compute_psi(delta, mu, cause=True)
        dp_val, _ = _subset_dp(psi, s)
        return c0 - math.fsum(mu.tolist()) + dp_val

    def find_first_leaf(pos: int, blocks: list[list[int]]) -> _PrefixHit | None:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_PREFIX_NODES:
            raise _separable_mip.TooManyPartitions
        if prefix_lower_bound(blocks, list(range(pos + 1))) > pad:
            return None
        if pos < 0:
            if len(blocks) < 2:
                return None
            return _check_prefix_leaf(
                _cause_leaf_rows(terms, blocks, s, pad),
                Direction.CAUSE,
                s,
                values,
                review_stop,
            )

        for j in range(len(blocks)):
            blocks[j].insert(0, pos)
            res = find_first_leaf(pos - 1, blocks)
            blocks[j].pop(0)
            if res is not None:
                return res
        if len(blocks) < max_b:
            return find_first_leaf(pos - 1, [[pos], *blocks])
        return None

    return find_first_leaf(t - 2, [[t - 1]])


# ---- Main entry point & phase helpers for _mechanism_mip ----


@dataclass(frozen=True)
class Result:
    """Partitions found by the Lagrangian search, in enumeration order.

    Attributes
    ----------
    shared : numpy.ndarray
        Shape ``(rows, targets)``: per partition and target, the sources in
        the target's part, as a bitmask.
    partitions : tuple[PositionalPartition, ...]
        The partitions.
    complete : bool
        ``False`` if the general search would stop before its last partition.
    beyond : callable
        Returns the partitions nearest above a unique minimum, an empty
        sequence if none are needed, or ``None`` if they cannot be found.
    """

    shared: NDArray[np.int64]
    partitions: tuple[_separable_mip.PositionalPartition, ...]
    complete: bool
    beyond: Callable[[], Sequence[_separable_mip.PositionalPartition] | None]


def _row_is_nonpositive(
    row: NDArray[np.integer],
    phi_val: float,
    pad: float,
    replay: _partition_scores.Replay | None,
) -> bool:
    """Whether φ over a partition is zero or negative, decided exactly near zero."""
    if phi_val < -pad:
        return True
    if phi_val > pad:
        return False
    if replay is not None:
        return replay.laws[0].retained(row).ratio <= 1
    return phi_val <= 0.0


def _make_beyond(
    values: _kernels.MechanismFactors,
    direction: Direction,
    terms: _Costs,
    weights: _Costs,
    winner_row: _Row,
    winner_lam: float,
    pad: float,
) -> Callable[[], Sequence[_separable_mip.PositionalPartition] | None]:
    """Return a function that finds the partitions nearest above a unique minimum."""
    s = values.n_sources

    def beyond() -> Sequence[_separable_mip.PositionalPartition] | None:
        try:
            rival_rows = _find_runner_up_rows(
                values, direction, terms, weights, winner_row, winner_lam, pad
            )
        except _separable_mip.TooManyPartitions:
            return None
        # Every supported pair has at least two legal cuts. No rival
        # means the margin could not be certified. Defer to the caller.
        if not rival_rows:
            return None
        _, rival_parts, _ = _mask_mip._locate(rival_rows, direction, s, False)  # pyright: ignore[reportPrivateUsage]
        return rival_parts

    return beyond


def _search_reducible(
    values: _kernels.MechanismFactors,
    direction: Direction,
    terms: _Costs,
    weights: _Costs,
    pad: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    *,
    review_stop: _separable_mip.StopReview | None,
    replay: _partition_scores.Replay | None,
) -> Result | None:
    """Find the partitions over which φ is zero, given that at least one exists.

    With ``shortcircuit`` this is the first one, where the general search stops.
    Otherwise it is all of them.
    """
    if cutoff_ratio is not None and cutoff_ratio > 0.0:
        raise _separable_mip.BelowCutoff
    s, t = values.n_sources, values.n_targets
    cause = direction == Direction.CAUSE

    def zero_result(
        shared: NDArray[np.int64],
        parts: tuple[_separable_mip.PositionalPartition, ...],
        *,
        complete: bool,
    ) -> Result:
        if complete and len(parts) == 1:
            winner = tuple(int(x) for x in shared[0])
            beyond = _make_beyond(values, direction, terms, weights, winner, 0.0, pad)
            return Result(shared, parts, complete, beyond)
        return Result(shared, parts, complete, lambda: ())

    if shortcircuit:
        # The prefix trees visit mechanism splits with two or more
        # blocks. The one-block split has exactly one legal assignment,
        # the complete cut, and comes first in all_joint_partitions.
        hit = _check_prefix_leaf({(0,) * t}, direction, s, values, review_stop)
        if hit is None:
            hit = (
                _first_zero_cause_prefix(terms, values, pad, review_stop)
                if cause
                else _first_zero_effect_prefix(terms, values, pad, review_stop)
            )
        if hit is None:
            raise _separable_mip.TooManyPartitions
        shared, parts = hit
        n_mech, n_purv = (t, s) if cause else (s, t)
        complete = parts[-1] == _separable_mip.last_partition(n_mech, n_purv)
        # If the first zero came last, earlier prefix leaves rule out
        # other zeros but may still contain the nearest positive cut.
        return zero_result(shared[-1:], parts[-1:], complete=complete)

    c0_z = math.fsum(terms[:, 0].tolist())
    delta_z = terms - terms[:, :1]
    mu_z = _mu_nodup(delta_z)
    psi_z, _ = _compute_psi(delta_z, mu_z, cause)
    _, dp_z = _subset_dp(psi_z, s)
    try:
        rows_z = _backtrack_exact_rows(
            delta_z, mu_z, psi_z, dp_z, c0_z, s, pad, cause=cause
        )
    except _separable_mip.TooManyPartitions:
        closed, _, _, rows_z = _ryan_foster_close(
            delta_z, c0_z, s, cause, forbidden=frozenset(), tol=pad, collect_budget=pad
        )
        if not closed:
            raise
    if not rows_z:
        return None
    all_shared, all_parts, _ = _mask_mip._locate(rows_z, direction, s, False)  # pyright: ignore[reportPrivateUsage]
    phi_z = values.signed_phi(all_shared)
    if phi_z is None:
        return None

    # Keep only verified nonpositive rows so no positive cut hides a better rival.
    zero_idx = [
        i
        for i in range(len(phi_z))
        if _row_is_nonpositive(all_shared[i], float(phi_z[i]), pad, replay)
    ]
    if not zero_idx:
        return None
    keep = np.array(zero_idx, dtype=np.intp)
    shared = all_shared[keep]
    parts = tuple(all_parts[i] for i in zero_idx)
    return zero_result(shared, parts, complete=True)


def _collect_positive_candidates(
    values: _kernels.MechanismFactors,
    delta: _Costs,
    c0: float,
    s: int,
    cause: bool,
    last_res: _LambdaResult,
    pad: float,
    *,
    replay: _partition_scores.Replay | None,
    strategy: tuple[str, ...],
) -> set[_Row]:
    """List every valid partition with normalized φ at or below the threshold."""
    t = values.n_targets
    try:
        if last_res.primal_t is not None:
            pt_thr = _primal_t_state_at(delta, last_res.primal_t.nu, s, cause)
            try:
                return _backtrack_primal_t_rows(pt_thr, delta, c0, s, pad, cause=cause)
            except _separable_mip.TooManyPartitions:
                pass
        if last_res.status == "certified_bnb":
            closed, _, _, bnb_rows = _ryan_foster_close(
                delta, c0, s, cause, forbidden=frozenset(), tol=pad, collect_budget=pad
            )
            if not closed:
                raise _separable_mip.TooManyPartitions
            return bnb_rows
        mu_c = last_res.mu if last_res.primal_t is None else _mu_nodup(delta)
        psi_c, _ = _compute_psi(delta, mu_c, cause)
        _, dp_c = _subset_dp(psi_c, s)
        try:
            return _backtrack_exact_rows(
                delta, mu_c, psi_c, dp_c, c0, s, pad, cause=cause
            )
        except _separable_mip.TooManyPartitions:
            closed, _, _, bnb_rows = _ryan_foster_close(
                delta, c0, s, cause, forbidden=frozenset(), tol=pad, collect_budget=pad
            )
            if not closed:
                raise
            return bnb_rows
    except _separable_mip.TooManyPartitions:
        if values.source_sizes is None and strategy[:2] == (
            "NORMALIZED_PHI",
            "NEGATIVE_PHI",
        ):
            counts = (
                _product_bounds.factor_counts(values)
                if replay is None
                else replay.laws[0].binary_counts
            )
            centered = _product_bounds.centered_costs(counts)
            if centered is not None and not np.any(centered):
                empty: _Row = (0,) * t
                return {empty, (1, *empty[1:])}
        raise


def _dinkelbach_loop(
    values: _kernels.MechanismFactors,
    terms: _Costs,
    weights: _Costs,
    lam: float,
    best_row: _Row,
    cause: bool,
    pad: float,
    cutoff_ratio: float | None,
) -> tuple[bool, float, _Row, _LambdaResult | None] | None:
    """Lower λ until no partition has a smaller normalized φ.

    Returns whether φ is zero, the least λ, a partition that attains it, and the
    last test, or ``None`` if a product of probabilities may underflow.
    """
    s = values.n_sources
    last_res: _LambdaResult | None = None
    for _ in range(_MAX_DINKELBACH_ITERS):
        reduced = terms - lam * weights
        c0 = math.fsum(reduced[:, 0].tolist())
        delta = reduced - reduced[:, :1]
        res = _solve_for_lambda(delta, c0, s, cause, tol=pad)
        last_res = res
        if res.status == "improving":
            arr = np.array([res.row], dtype=np.intp)
            phi_n = values.signed_phi(arr)
            if phi_n is None:
                return None
            norm_n = float(values.signed_normalized_phi(phi_n, arr)[0])
            if cutoff_ratio is not None and norm_n < cutoff_ratio:
                raise _separable_mip.BelowCutoff
            if norm_n <= 0.0:
                return True, 0.0, res.row, last_res
            if norm_n < lam - 1e-13 * max(1.0, abs(lam)):
                lam = norm_n
                best_row = res.row
                continue
        if res.status == "gap":
            raise _separable_mip.TooManyPartitions
        break
    return False, lam, best_row, last_res


def search(
    values: _kernels.MechanismFactors,
    direction: Direction,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    *,
    review_stop: _separable_mip.StopReview | None = None,
    replay: _partition_scores.Replay | None = None,
    strategy: tuple[str, ...] = ("NORMALIZED_PHI", "NEGATIVE_PHI"),
) -> Result | None:
    """Find the minimum partition of a pair, its ties and its nearest rivals.

    Parameters
    ----------
    values : MechanismFactors
        The factors, selectivity and probability of the pair.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    tolerance : float
        Allowance for rounding when partitions that may be minimal are collected.
    shortcircuit : bool
        Whether the general search stops at the first partition over which φ is
        zero or negative.
    cutoff_ratio : float or None
        If a valid partition has a smaller normalized φ, the search stops.
    review_stop : callable, optional
        Recomputes φ over the partitions that might stop the search, where rounding
        could change its sign.
    replay : Replay, optional
        Computes the exact φ of a partition.
    strategy : tuple[str, ...], optional
        The configured rules for ties between partitions.

    Returns
    -------
    Result or None
        ``None`` if the pair is too large or too small, a probability is zero, or a
        product of probabilities may underflow.

    Raises
    ------
    pyphi.formalism.iit4._separable_mip.BelowCutoff
        If a valid partition has normalized φ strictly below ``cutoff_ratio``.
    pyphi.formalism.iit4._separable_mip.TooManyPartitions
        If too many partitions tie or the search exceeds its work limit.
    """
    s, t = values.n_sources, values.n_targets
    if not supports(s, t):
        return None
    cause = direction == Direction.CAUSE
    offset, terms = values.log_costs()
    terms[0] += offset
    if not np.all(np.isfinite(terms)):
        return None
    weights = values.source_weights()
    max_term_sum = math.fsum(np.max(np.abs(terms), axis=1).tolist())
    pad = max(1e-12, 4.0 * tolerance, 128.0 * math.ulp(1.0) * (1.0 + max_term_sum))

    trials = _mask_mip._trials(terms, weights, direction)  # pyright: ignore[reportPrivateUsage]
    phi_tr = values.signed_phi(trials)
    if phi_tr is None:
        return None
    norm_tr = values.signed_normalized_phi(phi_tr, trials)
    if cutoff_ratio is not None and float(norm_tr.min()) < cutoff_ratio:
        raise _separable_mip.BelowCutoff
    best_idx = int(np.argmin(norm_tr))
    lam = float(norm_tr[best_idx])
    best_row: _Row = tuple(int(x) for x in trials[best_idx].tolist())
    reducible = lam <= 0.0

    last_res: _LambdaResult | None = None
    if not reducible:
        dink = _dinkelbach_loop(
            values, terms, weights, lam, best_row, cause, pad, cutoff_ratio
        )
        if dink is None:
            return None
        reducible, lam, best_row, last_res = dink

    if (
        not reducible
        and lam <= pad
        and replay is not None
        and replay.laws[0].retained(np.array(best_row, dtype=np.intp)).ratio <= 1
    ):
        reducible = True

    if reducible:
        return _search_reducible(
            values,
            direction,
            terms,
            weights,
            pad,
            shortcircuit,
            cutoff_ratio,
            review_stop=review_stop,
            replay=replay,
        )

    assert last_res is not None
    return _finalize_positive_result(
        values,
        direction,
        terms,
        weights,
        lam,
        best_row,
        last_res,
        tolerance,
        pad,
        replay=replay,
        strategy=strategy,
    )


def _finalize_positive_result(
    values: _kernels.MechanismFactors,
    direction: Direction,
    terms: _Costs,
    weights: _Costs,
    lam: float,
    best_row: _Row,
    last_res: _LambdaResult,
    tolerance: float,
    pad: float,
    *,
    replay: _partition_scores.Replay | None,
    strategy: tuple[str, ...],
) -> Result | None:
    """Return the tied minimum partitions, and how to find those nearest to them."""
    s = values.n_sources
    cause = direction == Direction.CAUSE
    guard = max(4.0 * tolerance, 1e-11)
    thr = lam * (1.0 + _WINDOW) + max(pad, 4.0 * guard * max(1.0, abs(lam)))
    reduced = terms - thr * weights
    c0 = math.fsum(reduced[:, 0].tolist())
    delta = reduced - reduced[:, :1]
    cand_rows = _collect_positive_candidates(
        values, delta, c0, s, cause, last_res, pad, replay=replay, strategy=strategy
    )
    cand_rows.add(best_row)

    all_shared, all_parts, _ = _mask_mip._locate(cand_rows, direction, s, False)  # pyright: ignore[reportPrivateUsage]
    phi_all = values.signed_phi(all_shared)
    if phi_all is None:
        return None
    norm_all = values.signed_normalized_phi(phi_all, all_shared)
    min_norm = float(norm_all.min())

    # Retain only rows strictly inside the certified window so any second
    # surviving row precedes every uncollected cut (including roundoff band).
    safe_inner = thr - guard * max(1.0, abs(thr))
    inner_idx = np.flatnonzero(norm_all <= safe_inner)
    tie_cut = min_norm + guard * max(1.0, abs(min_norm))
    if len(inner_idx) >= 2:
        second_norm = float(np.partition(norm_all[inner_idx], 1)[1])
        if second_norm <= safe_inner - guard * max(1.0, abs(second_norm)):
            keep = inner_idx
            has_inner_rival = True
        else:
            keep = np.flatnonzero(norm_all <= tie_cut)
            has_inner_rival = len(keep) >= 2
    else:
        keep = np.flatnonzero(norm_all <= tie_cut)
        if not keep.size:
            keep = np.array([int(np.argmin(norm_all))], dtype=np.intp)
        has_inner_rival = len(keep) >= 2

    shared = all_shared[keep]
    parts = tuple(all_parts[int(i)] for i in keep.tolist())
    win_idx = int(np.argmin(norm_all))
    winner_row: _Row = tuple(int(x) for x in all_shared[win_idx].tolist())
    beyond_fn = (
        (lambda: ())
        if has_inner_rival
        else _make_beyond(
            values, direction, terms, weights, winner_row, max(0.0, min_norm), pad
        )
    )
    return Result(shared=shared, partitions=parts, complete=True, beyond=beyond_fn)
