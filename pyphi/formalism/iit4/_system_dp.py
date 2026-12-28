"""Exact search for the minimum partition of a system of 9 to 20 units.

The number of directed set partitions grows faster than exponentially with the
number of units: about 40 million at 10 units, 3.8 billion at 12 and 420
billion at 14. This module finds the minimum partition, its ties, the runner-up
and the partition margin without evaluating all of them. Each step takes at
most on the order of 4ⁿ operations, and a handful of steps is typical.
:mod:`pyphi.formalism.iit4._system_mip` calls :func:`search_rows`, and
evaluates every partition in blocks if it declines.

*φ is a sum over units.* By Albantakis et al. (2023), Eqs. 16-21, each unit's
factor under a directed set partition depends only on the set ``X_j`` of units
whose connections to unit j are severed. Signed integrated information in
direction ``d`` (cause or effect) is therefore a sum over units,

.. math::
    φ_d(θ) = c_d + \\sum_{j=0}^{n-1} a_{d,j}(X_j), \\qquad
    a_{d,j}(X) = -π_d \\log_2 f_{d,j}(X), \\qquad c_d = π_d \\log_2 p_d,

and so is the maximum possible φ that normalizes it (Eq. 23),
:math:`K(θ) = \\sum_j b(X_j)`.

*A ratio becomes a sequence of sums.* The minimum partition minimizes
min(φ_c, φ_e) / K. For a trial ratio λ, Dinkelbach's method [1]_ finds the
partition with the least φ_d − λK in either direction. If that is negative,
the partition has a smaller ratio, which becomes the next λ; otherwise λ is
the minimum. The directions can be treated separately because
min(φ_c, φ_e) ≤ λK exactly when φ_c ≤ λK or φ_e ≤ λK.

*The sum splits over parts.* Let ``E`` be the union of the parts whose outgoing
connections are severed (the *emitting* set). Once ``E`` is fixed, the cost of
a part ``B`` depends only on its own units:

- If ``E`` is empty, every part has its inputs severed (``X_j = S \\ B``). Any
  set partition of the system ``S`` with at least two parts is allowed.
- Otherwise ``E`` is a proper subset of ``S``. The units outside ``E`` form
  parts with severed inputs. The units in ``E`` form parts that sever either
  their outputs only (``X_j = E \\ B``) or both directions (``X_j = S \\ B``),
  and at least one of them severs its outputs only.

If ``E`` is the whole system, or no part severs its outputs only, every
connection between parts is severed, and the partition is one of those with
``E`` empty. Each distinct partition is thus counted once.

The cheapest division of a set of units into parts follows from the cheapest
divisions of its subsets, so dynamic programming over subsets gives the exact
minimum. It needs one table for the units outside ``E`` and one table for each
``E``. Most sets ``E`` are skipped without loss of exactness, because the least
possible costs of their units, added to the cost of the rest, already exceed
the best value found.

*Collecting the candidates.* The same tables then list every partition below a
threshold just above the runner-up, following only divisions that lead to one.
These partitions are evaluated from the factor tables, in the order of
:func:`pyphi.partition.directed_set_partitions`. The sums of logarithms decide
only which partitions are evaluated, with thresholds widened for rounding.

*Cuts of whole units.* When many partitions nearly tie, a test of order n 2ⁿ
can prove that every partition that matters either severs all or none of each
unit's external inputs, or severs every connection between units but one. Only
these partitions, and the total cut if it is included, are then evaluated.

References
----------
.. [1] Dinkelbach W. (1967). On nonlinear fractional programming.
   Management Science.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra

from . import _kernels
from . import _partition_scores

if TYPE_CHECKING:
    from ._system_mip import _Evaluator
    from ._system_mip import _Rows

MAX_COLLECTED = 4096
"""Largest number of partitions that an ordinary probe for the runner-up gathers.

The first probe, a probe that must succeed, and a probe after a nearly full
one can gather up to :data:`MAX_COLLECTED_HARD` (unless ``MAX_COLLECTED`` is
set below its default). A search that needs more declines, and the partitions
are evaluated in blocks instead.
"""

_DEFAULT_MAX_COLLECTED = MAX_COLLECTED

MAX_COLLECTED_HARD = 16384
"""Largest number of partitions gathered below any one threshold."""

_MAX_RECEIVER_UNITS = 16
"""Largest system for which the cuts of whole units are tabulated.

Sixteen units need 65,776 rows of 16 ``uint32`` masks, just over 4 MiB.
"""

_WINDOW = 1e-9
"""Relative amount by which a threshold is raised to allow for rounding.

The search adds logarithms, while the evaluation takes the logarithm of a
product.
"""

_E_BATCH_FLOATS = 262_144
"""Number of table entries computed together for a batch of sets ``E``.

A single set ``E`` can need more.
"""

_MAX_CACHED_SPLIT_BITS = 16
"""Largest number of units whose divisions into two subsets are all stored.

They take about 172 MB. For more units, the divisions of the remaining units
are combined with this table, so its size does not grow with the system.
"""

_CAUSE, _EFFECT, _BOTH = 0, 1, 2


class TooManyPartitions(Exception):
    """More partitions lie below a threshold than the search gathers."""


@dataclass(frozen=True)
class _Candidate:
    """One directed set partition collected by the search."""

    order_key: tuple[tuple[int, ...], tuple[int, ...]]
    blocks: tuple[tuple[int, ...], ...]
    severed: NDArray[np.uint32]


@dataclass(frozen=True)
class _Witness:
    """The data needed to rebuild the partition that attains the minimum."""

    direction_index: int
    e_mask: int
    wc: NDArray[np.float64]
    dp_c: NDArray[np.float64]
    r: int = 0
    gmask: NDArray[np.int32] | None = None
    w_both: NDArray[np.float64] | None = None
    w_eff: NDArray[np.float64] | None = None
    dp_e: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class _EHit:
    """One set ``E`` for which some partition lies below the threshold."""

    direction_index: int
    r: int
    e_mask: int
    gmask: NDArray[np.int32]
    w_both: NDArray[np.float64]
    w_eff: NDArray[np.float64]
    dp_e: NDArray[np.float64]


# ---- exact PyPhi enumeration order ----


def _canonical_partition(
    block_masks: Sequence[int], n_units: int
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Order the blocks and compute the set partition key in linear time."""
    mask_of = [0] * n_units
    for mask in block_masks:
        rem = mask
        while rem:
            lsb = rem & -rem
            mask_of[lsb.bit_length() - 1] = mask
            rem ^= lsb

    return combinatorics._set_partition_order(mask_of)


def _decode_blocks(key: bytes, n_units: int) -> tuple[tuple[int, ...], ...]:
    """Invert :func:`_canonical_partition`'s choice prefix into ordered blocks."""
    blocks: list[list[int]] = [[n_units - 1]]
    for unit, choice in zip(range(n_units - 2, -1, -1), key[: n_units - 1], strict=True):
        if choice == len(blocks):
            blocks.insert(0, [unit])
        else:
            blocks[choice].insert(0, unit)
    return tuple(tuple(block) for block in blocks)


class _PackedCandidates(Sequence[_Candidate]):
    """The collected partitions in enumeration order, with blocks decoded on request."""

    __slots__ = ("keys", "n_units", "severed")

    def __init__(self, seen: dict[bytes, bytes], n_units: int) -> None:
        order = sorted(seen, key=seen.__getitem__)
        self.keys: tuple[bytes, ...] = tuple(seen[row] for row in order)
        self.n_units = n_units
        self.severed: NDArray[np.uint32] = (
            np.frombuffer(b"".join(order), dtype=np.uint32).reshape(-1, n_units)
            if order
            else np.empty((0, n_units), dtype=np.uint32)
        )

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        key = self.keys[index]
        n = self.n_units
        return _Candidate(
            order_key=(tuple(key[: n - 1]), tuple(key[n - 1 :])),
            blocks=_decode_blocks(key, n),
            severed=self.severed[index],
        )


def _is_last_directed_partition(
    order_key: tuple[tuple[int, ...], tuple[int, ...]], n_units: int
) -> bool:
    """Whether ``order_key`` is the final entry of ``directed_set_partitions``."""
    part_key, dir_key = order_key
    return part_key == tuple(range(1, n_units)) and dir_key == (
        *(_BOTH,) * (n_units - 2),
        _EFFECT,
        _CAUSE,
    )


def _make_candidate(
    cause_masks: Sequence[int],
    eff_items: Sequence[tuple[int, int]],
    e_mask: int,
    n_units: int,
) -> _Candidate:
    """Build a canonical :class:`_Candidate` from block masks and directions."""
    full = (1 << n_units) - 1
    dir_of_mask: dict[int, int] = dict.fromkeys(cause_masks, _CAUSE)
    dir_of_mask.update(eff_items)
    part_key, ordered_blocks = _canonical_partition(list(dir_of_mask), n_units)
    severed = np.empty(n_units, dtype=np.uint32)
    directions: list[int] = []
    for block in ordered_blocks:
        mask = 0
        for unit in block:
            mask |= 1 << unit
        direction = dir_of_mask[mask]
        directions.append(direction)
        cut = (e_mask ^ mask) if direction == _EFFECT else (full ^ mask)
        for unit in block:
            severed[unit] = cut
    return _Candidate(
        order_key=(part_key, tuple(directions)),
        blocks=ordered_blocks,
        severed=severed,
    )


# ---- subset-partition DP helpers ----


def _lsb_splits(size: int) -> list[tuple[int, NDArray[np.int32], NDArray[np.int32]]]:
    """Return ``(u, b_arr, rem_arr)`` for every nonempty ``size``-bit mask ``u``.

    Each entry enumerates every submask ``b`` of ``u`` containing ``lsb(u)``
    together with its complement ``rem = u ^ b``, with ``b == u`` at index 0.
    """
    splits: list[tuple[int, NDArray[np.int32], NDArray[np.int32]]] = []
    for u in range(1, 1 << size):
        if u == (u & -u):
            splits.append(
                (u, np.array([u], dtype=np.int32), np.array([0], dtype=np.int32))
            )
            continue
        # Splitting off the highest set bit preserves lsb(u) and doubles the
        # split list of ``u ^ hi`` in two vectorized NumPy concatenations.
        hi = 1 << (u.bit_length() - 1)
        _, b_lo, rem_lo = splits[(u ^ hi) - 1]
        splits.append(
            (
                u,
                np.concatenate((b_lo | hi, b_lo)),
                np.concatenate((rem_lo, rem_lo | hi)),
            )
        )
    return splits


def _high_bit_pairs(extra_bits: int, shift: int) -> list[list[tuple[int, int]]]:
    """Return shifted ``(sub_hi, hi ^ sub_hi)`` split pairs for high-bit masks."""
    high_limit = 1 << extra_bits
    all_pairs: list[list[tuple[int, int]]] = [[] for _ in range(high_limit)]
    for hi in range(1, high_limit):
        pairs: list[tuple[int, int]] = []
        sub = hi
        while True:
            pairs.append((sub << shift, (hi ^ sub) << shift))
            if sub == 0:
                break
            sub = (sub - 1) & hi
        all_pairs[hi] = pairs
    return all_pairs


def _build_e_geometry(
    e_masks: NDArray[np.int32], r: int
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Map local ``r``-bit submasks to global unit bitmasks for a batch of ``E``."""
    batch_len = len(e_masks)
    bits = np.empty((batch_len, r), dtype=np.int32)
    for idx, mask in enumerate(e_masks.tolist()):
        pos = 0
        rem = mask
        while rem:
            lsb = rem & -rem
            bits[idx, pos] = lsb.bit_length() - 1
            pos += 1
            rem ^= lsb
    n_sub = 1 << r
    sub = np.arange(n_sub, dtype=np.int32)
    gmask = np.zeros((batch_len, n_sub), dtype=np.int32)
    for pos in range(r):
        gmask |= (1 << bits[:, pos])[:, None] * ((sub >> pos) & 1)[None, :]
    return bits, gmask


def _stream_cause(
    wc: NDArray[np.float64],
    dp_c: NDArray[np.float64],
    mask: int,
    budget: float,
    full: int,
    forbid_whole: bool,
    visit: Callable[[list[int], float], None],
    chosen: list[int],
    acc: float,
) -> None:
    """Call ``visit`` on every division of ``mask`` that costs at most ``budget``.

    Every part of the division has its inputs severed. With ``forbid_whole``,
    ``full`` must be divided into at least two parts.
    """
    if mask == 0:
        visit(chosen, acc)
        return
    lsb = mask & -mask
    rest = mask ^ lsb
    sub = rest
    while True:
        b = lsb | sub
        if not (forbid_whole and mask == full and b == full):
            rem = mask ^ b
            cost = acc + float(wc[b])
            if cost + float(dp_c[rem]) <= budget:
                chosen.append(b)
                _stream_cause(
                    wc, dp_c, rem, budget, full, forbid_whole, visit, chosen, cost
                )
                chosen.pop()
        if sub == 0:
            break
        sub = (sub - 1) & rest


def _backtrack_effect(
    hit: _EHit,
    mask: int,
    budget: float,
    has_effect: bool,
    chosen: list[tuple[int, int]],
    acc: float,
    cause_blocks: list[int],
    n_units: int,
    record: Callable[[_Candidate], None],
) -> None:
    """Record every division of ``E`` within ``budget`` as a directed partition.

    A part severs its outputs or both directions, and at least one part severs its
    outputs only. ``cause_blocks`` holds the parts outside ``E``.
    """
    if mask == 0:
        if has_effect:
            record(_make_candidate(cause_blocks, chosen, hit.e_mask, n_units))
        return
    lsb = mask & -mask
    rest = mask ^ lsb
    sub = rest
    while True:
        b = lsb | sub
        rem = mask ^ b
        rem_min = float(hit.dp_e[rem])
        gb = int(hit.gmask[b])
        cost_e = acc + float(hit.w_eff[b])
        if cost_e + rem_min <= budget:
            chosen.append((gb, _EFFECT))
            _backtrack_effect(
                hit, rem, budget, True, chosen, cost_e, cause_blocks, n_units, record
            )
            chosen.pop()
        cost_b = acc + float(hit.w_both[b])
        if cost_b + rem_min <= budget:
            chosen.append((gb, _BOTH))
            _backtrack_effect(
                hit,
                rem,
                budget,
                has_effect,
                chosen,
                cost_b,
                cause_blocks,
                n_units,
                record,
            )
            chosen.pop()
        if sub == 0:
            break
        sub = (sub - 1) & rest


# ---- the search ----


class Search:
    """Search over the directed set partitions of one system.

    Parameters
    ----------
    evaluator : _Evaluator
        Evaluates partitions of the system for its specified states.
    n_units : int
        The number of units, from 2 to ``MAX_STREAMED_UNITS``.
    tolerance : float
        The amount within which two scores are treated as possibly tied.
    max_collected : int, optional
        The number of partitions that an ordinary probe may gather.
        :data:`MAX_COLLECTED` by default.
    hard_limit : int, optional
        The number of partitions that any probe may gather. By default it is
        :data:`MAX_COLLECTED_HARD`, or ``max_collected`` if that is larger or is
        below the default :data:`MAX_COLLECTED`.
    """

    def __init__(
        self,
        evaluator: _Evaluator,
        n_units: int,
        tolerance: float,
        *,
        max_collected: int | None = None,
        hard_limit: int | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.n_units = n_units
        self.full = (1 << n_units) - 1
        self.tolerance = tolerance
        self.binary = evaluator._alphabet_sizes is None

        self._offsets: list[float] = []
        self._a: list[NDArray[np.float64]] = []
        self._a_scale: list[float] = []
        for selectivity, probability, factors in evaluator._directions:
            self._offsets.append(selectivity * math.log2(probability))
            a_table = -selectivity * np.log2(factors)
            self._a.append(a_table)
            self._a_scale.append(float(np.abs(a_table).max()) * n_units)

        all_masks = np.arange(1 << n_units, dtype=np.int32)
        pop = np.bitwise_count(all_masks).astype(np.int64)
        self._all_masks = all_masks
        if self.binary:
            self._bit_weights = pop.astype(np.float64)
            self._k_cause = (pop * (n_units - pop)).astype(np.float64)
        else:
            assert evaluator._alphabet_sizes is not None
            bw = _kernels.subset_weights(evaluator._alphabet_sizes)
            self._bit_weights = bw
            kc = np.zeros(1 << n_units, dtype=np.float64)
            for unit in range(n_units):
                has_unit = ((all_masks >> unit) & 1).astype(bool)
                kc[has_unit] += bw[self.full ^ all_masks[has_unit]]
            self._k_cause = kc

        self.total_weight = float(self._bit_weights[self.full]) * n_units

        self._w_cause_num: list[NDArray[np.float64]] = [
            np.zeros(1 << n_units, dtype=np.float64) for _ in self._a
        ]
        for unit in range(n_units):
            has_unit = ((all_masks >> unit) & 1).astype(bool)
            comp = self.full ^ all_masks[has_unit]
            for di, a_table in enumerate(self._a):
                self._w_cause_num[di][has_unit] += a_table[unit, comp]

        by_r: list[list[int]] = [[] for _ in range(n_units)]
        for mask in range(1, self.full):
            by_r[int(pop[mask])].append(mask)
        self._e_by_r = [np.array(group, dtype=np.int32) for group in by_r]

        self._k_eff_binary: list[NDArray[np.float64] | None] = [None] * n_units
        for r in range(1, n_units):
            sub_pop = pop[: 1 << r]
            self._k_eff_binary[r] = (sub_pop * (r - sub_pop)).astype(np.float64)

        self._splits_cache: dict[
            int, list[tuple[int, NDArray[np.int32], NDArray[np.int32]]]
        ] = {}
        if max_collected is not None and max_collected < 0:
            raise ValueError("max_collected must be non-negative")
        if hard_limit is not None and hard_limit < 0:
            raise ValueError("hard_limit must be non-negative")
        if (
            max_collected is not None
            and hard_limit is not None
            and hard_limit < max_collected
        ):
            raise ValueError("hard_limit must be >= max_collected")
        if hard_limit is not None:
            soft = (
                min(MAX_COLLECTED, hard_limit)
                if max_collected is None
                else max_collected
            )
            hard = 0 if soft == 0 else hard_limit
        else:
            soft = MAX_COLLECTED if max_collected is None else max_collected
            hard = (
                soft if soft < _DEFAULT_MAX_COLLECTED else max(soft, MAX_COLLECTED_HARD)
            )
        self._limit = soft
        self._hard_limit = hard
        self._probes = 0
        self._last_count = 0
        self._soft_overflows = 0

    def _get_splits(
        self, size: int
    ) -> list[tuple[int, NDArray[np.int32], NDArray[np.int32]]]:
        splits = self._splits_cache.get(size)
        if splits is None:
            splits = _lsb_splits(size)
            self._splits_cache[size] = splits
        return splits

    def _lb_tol(self, di: int, ratio: float) -> float:
        """Return the rounding allowance for a bound that rules partitions out."""
        scale = (
            abs(self._offsets[di]) + self._a_scale[di] + self.total_weight * abs(ratio)
        )
        return 1e-11 * max(1.0, scale)

    def covered_by_receiver_cuts(self, ratio: float) -> bool:
        """Prove that the partitions below a ratio are all of two simple kinds.

        Returns ``False`` if the proof fails. Call a unit partly cut if it loses some
        but not all of its external inputs. The two kinds are the partitions with no
        partly cut unit, and those that sever every connection between units but one.
        Every other partition has at least one of these properties:

        * a partly cut unit keeps at least two external inputs;
        * two or more units are partly cut;
        * one unit is partly cut and another keeps every input.

        The test lets each unit choose which of its external inputs are severed,
        whether or not the choices form a partition. Any choice costs at least the
        sum of the units' least costs. The least excess over that sum in each of the
        three cases bounds the cost of every other partition from below, even if two
        minima come from the same unit. The bound must be positive in both directions,
        beyond the rounding allowance.
        """
        masks = self._all_masks
        counts = np.bitwise_count(masks)
        for di, a in enumerate(self._a):
            lower = self._offsets[di]
            intact = partial = several = math.inf
            for unit, row in enumerate(a):
                valid = (masks & (1 << unit)) == 0
                costs = row[valid] - ratio * self._bit_weights[valid]
                least = float(costs.min())
                lower += least
                # The first and last valid masks cut no inputs and all
                # external inputs respectively.
                intact = min(intact, float(costs[0]) - least)
                partial = min(partial, float(costs[1:-1].min()) - least)
                if self.n_units >= 4:
                    sparse = counts[valid][1:-1] < self.n_units - 2
                    several = min(several, float(costs[1:-1][sparse].min()) - least)
            extra = min(several, 2 * partial, partial + intact)
            if lower + extra <= self._lb_tol(di, ratio):
                return False
        return True

    def _e_lower_bounds(self, di: int, ratio: float) -> NDArray[np.float64]:
        """Return a lower bound on the least cost of dividing each set ``E`` into parts.

        Every unit j in ``E`` has severed inputs ``X_j`` that do not contain j, so its
        cost is at least ``min_{j not in X} (a[j, X] - ratio*b[X])``. The sum over the
        units of ``E`` is available without building any table for ``E``, and it rules
        out most sets ``E``.
        """
        all_masks = self._all_masks
        reduced = self._a[di] - ratio * self._bit_weights[None, :]
        e_lb = np.zeros(1 << self.n_units, dtype=np.float64)
        for unit in range(self.n_units):
            has_unit = ((all_masks >> unit) & 1).astype(bool)
            e_lb[has_unit] += float(reduced[unit, ~has_unit].min())
        return e_lb

    def _prepare_e_slice(
        self, di: int, e_slice: NDArray[np.int32], r: int
    ) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
        """Tabulate the subsets of each ``E`` as parts that sever their outputs only.

        Returns the unit mask of each subset, its contribution to K, and its
        contribution to φ in one direction.
        """
        bits, gmask = _build_e_geometry(e_slice, r)
        n_sub = 1 << r
        sub = np.arange(n_sub, dtype=np.int32)
        if self.binary:
            k_eff_1d = self._k_eff_binary[r]
            assert k_eff_1d is not None
            k_eff = k_eff_1d[None, :]
        else:
            k_eff = np.zeros((len(e_slice), n_sub), dtype=np.float64)
            for pos in range(r):
                has_p = ((sub >> pos) & 1).astype(bool)
                comp_e = gmask[:, (n_sub - 1) ^ sub[has_p]]
                k_eff[:, has_p] += self._bit_weights[comp_e]
        a_table = self._a[di]
        w_eff_num = np.zeros((len(e_slice), n_sub), dtype=np.float64)
        for pos in range(r):
            has_p = ((sub >> pos) & 1).astype(bool)
            unit_col = bits[:, pos][:, None]
            comp_e = gmask[:, (n_sub - 1) ^ sub[has_p]]
            w_eff_num[:, has_p] += a_table[unit_col, comp_e]
        return gmask, k_eff, w_eff_num

    # -- subset-partition DP --

    def _solve_cause_dp(
        self, di: int, ratio: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute the least cost of dividing each subset into parts with severed inputs.

        The whole system must be divided into at least two parts.
        """
        wc = self._w_cause_num[di] - ratio * self._k_cause
        dp_c = np.full(1 << self.n_units, np.inf, dtype=np.float64)
        dp_c[0] = 0.0
        base_bits = min(self.n_units, _MAX_CACHED_SPLIT_BITS)
        base_splits = self._get_splits(base_bits)
        full = self.full
        for u, b_arr, rem_arr in base_splits:
            if len(b_arr) == 1:
                dp_c[u] = wc[u]
            elif u == full:
                dp_c[u] = float((wc[b_arr[1:]] + dp_c[rem_arr[1:]]).min())
            else:
                dp_c[u] = float((wc[b_arr] + dp_c[rem_arr]).min())
        if self.n_units > base_bits:
            base_size = 1 << base_bits
            extra_bits = self.n_units - base_bits
            high_limit = 1 << extra_bits
            hi_splits = (
                base_splits if extra_bits <= base_bits else self._get_splits(extra_bits)
            )
            high_pairs = _high_bit_pairs(extra_bits, base_bits)
            for hi in range(1, high_limit):
                hi_shifted = hi << base_bits
                _, b_hi, rem_hi = hi_splits[hi - 1]
                if len(b_hi) == 1:
                    dp_c[hi_shifted] = wc[hi_shifted]
                else:
                    dp_c[hi_shifted] = float(
                        (wc[b_hi << base_bits] + dp_c[rem_hi << base_bits]).min()
                    )
                sliced = [
                    (tb, wc[tb : tb + base_size], dp_c[tr : tr + base_size])
                    for tb, tr in high_pairs[hi]
                ]
                is_top_hi = hi == high_limit - 1
                for lo, b_lo, rem_lo in base_splits:
                    u = hi_shifted | lo
                    best = math.inf
                    for tb, wc_tb, dp_tr in sliced:
                        if is_top_hi and u == full and tb == hi_shifted:
                            if len(b_lo) == 1:
                                continue
                            val = float((wc_tb[b_lo[1:]] + dp_tr[rem_lo[1:]]).min())
                        else:
                            val = float((wc_tb[b_lo] + dp_tr[rem_lo]).min())
                        best = min(best, val)
                    dp_c[u] = best
        return wc, dp_c

    def _solve_e_batch(
        self,
        r: int,
        ratio: float,
        wc: NDArray[np.float64],
        gmask: NDArray[np.int32],
        k_eff: NDArray[np.float64],
        w_eff_num: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute the least cost of dividing the subsets of each ``E`` in a batch.

        A part severs its outputs only or both directions, whichever costs less. If
        every part of ``E`` severs both, the partition is one of those with ``E``
        empty, so the minimum over all partitions is still exact.
        """
        w_both = wc[gmask]
        w_eff = w_eff_num - ratio * k_eff
        w_star = np.minimum(w_both, w_eff)
        dp_e = np.empty((len(gmask), 1 << r), dtype=np.float64)
        dp_e[:, 0] = 0.0
        base_bits = min(r, _MAX_CACHED_SPLIT_BITS)
        base_splits = self._get_splits(base_bits)
        for u, b_arr, rem_arr in base_splits:
            if len(b_arr) == 1:
                dp_e[:, u] = w_star[:, u]
            else:
                dp_e[:, u] = (w_star[:, b_arr] + dp_e[:, rem_arr]).min(axis=1)
        if r > base_bits:
            base_size = 1 << base_bits
            extra_bits = r - base_bits
            high_limit = 1 << extra_bits
            hi_splits = (
                base_splits if extra_bits <= base_bits else self._get_splits(extra_bits)
            )
            high_pairs = _high_bit_pairs(extra_bits, base_bits)
            for hi in range(1, high_limit):
                hi_shifted = hi << base_bits
                _, b_hi, rem_hi = hi_splits[hi - 1]
                if len(b_hi) == 1:
                    dp_e[:, hi_shifted] = w_star[:, hi_shifted]
                else:
                    dp_e[:, hi_shifted] = (
                        w_star[:, b_hi << base_bits] + dp_e[:, rem_hi << base_bits]
                    ).min(axis=1)
                sliced = [
                    (w_star[:, tb : tb + base_size], dp_e[:, tr : tr + base_size])
                    for tb, tr in high_pairs[hi]
                ]
                for lo, b_lo, rem_lo in base_splits:
                    u = hi_shifted | lo
                    best: NDArray[np.float64] | None = None
                    for w_tb, dp_tr in sliced:
                        cand = (w_tb[:, b_lo] + dp_tr[:, rem_lo]).min(axis=1)
                        best = cand if best is None else np.minimum(best, cand)
                    assert best is not None
                    dp_e[:, u] = best
        return w_both, w_eff, dp_e

    def _dp_min(self, ratio: float) -> tuple[float, _Witness]:
        """Return the least ``φ_d(θ) - ratio * K(θ)`` over partitions and directions.

        Also returns the data to rebuild a partition that attains it. Sets ``E`` whose
        lower bound exceeds ``min(best_val, 0.0)`` are skipped. The value is therefore
        the exact minimum whenever it is ``<= 0``, and otherwise proves that no
        partition improves ``ratio``.
        """
        cause_tables = [self._solve_cause_dp(di, ratio) for di in range(len(self._a))]
        e_lbs = [self._e_lower_bounds(di, ratio) for di in range(len(self._a))]
        best_val = math.inf
        best_witness: _Witness | None = None
        for di, (wc, dp_c) in enumerate(cause_tables):
            val = self._offsets[di] + float(dp_c[self.full])
            if val < best_val:
                best_val = val
                best_witness = _Witness(direction_index=di, e_mask=0, wc=wc, dp_c=dp_c)

        for r in range(1, self.n_units):
            e_all = self._e_by_r[r]
            batch_size = max(1, _E_BATCH_FLOATS // (1 << r))
            for di, (wc, dp_c) in enumerate(cause_tables):
                cutoff = min(best_val, 0.0) + self._lb_tol(di, ratio)
                lb_totals = (
                    self._offsets[di] + dp_c[self.full ^ e_all] + e_lbs[di][e_all]
                )
                survivors = e_all[lb_totals <= cutoff]
                for start in range(0, len(survivors), batch_size):
                    e_slice = survivors[start : start + batch_size]
                    gmask, k_eff, w_eff_num = self._prepare_e_slice(di, e_slice, r)
                    w_both, w_eff, dp_e = self._solve_e_batch(
                        r, ratio, wc, gmask, k_eff, w_eff_num
                    )
                    totals = self._offsets[di] + dp_c[self.full ^ e_slice] + dp_e[:, -1]
                    idx = int(totals.argmin())
                    val = float(totals[idx])
                    if val < best_val:
                        best_val = val
                        best_witness = _Witness(
                            direction_index=di,
                            e_mask=int(e_slice[idx]),
                            wc=wc,
                            dp_c=dp_c,
                            r=r,
                            gmask=gmask[idx],
                            w_both=w_both[idx],
                            w_eff=w_eff[idx],
                            dp_e=dp_e[idx],
                        )
        assert best_witness is not None
        return best_val, best_witness

    def _reconstruct_witness(self, witness: _Witness) -> NDArray[np.uint32]:
        """Return the severed inputs of the partition that attains the minimum."""
        full = self.full
        severed = np.empty(self.n_units, dtype=np.uint32)

        def trace_cause(mask: int, forbid_whole: bool) -> None:
            cur = mask
            while cur:
                lsb = cur & -cur
                rest = cur ^ lsb
                best_b, best_v = -1, math.inf
                sub = rest
                while True:
                    b = lsb | sub
                    if not (forbid_whole and cur == full and b == full):
                        v = float(witness.wc[b] + witness.dp_c[cur ^ b])
                        if v < best_v:
                            best_v, best_b = v, b
                    if sub == 0:
                        break
                    sub = (sub - 1) & rest
                cut = full ^ best_b
                rem = best_b
                while rem:
                    u_lsb = rem & -rem
                    severed[u_lsb.bit_length() - 1] = cut
                    rem ^= u_lsb
                cur ^= best_b

        if witness.e_mask == 0:
            trace_cause(full, forbid_whole=True)
            return severed

        trace_cause(full ^ witness.e_mask, forbid_whole=False)
        assert (
            witness.gmask is not None
            and witness.w_both is not None
            and witness.w_eff is not None
            and witness.dp_e is not None
        )
        cur = (1 << witness.r) - 1
        while cur:
            lsb = cur & -cur
            rest = cur ^ lsb
            best_b, best_v, best_mode = -1, math.inf, _BOTH
            sub = rest
            while True:
                b = lsb | sub
                rem_val = float(witness.dp_e[cur ^ b])
                vb = float(witness.w_both[b]) + rem_val
                ve = float(witness.w_eff[b]) + rem_val
                if vb < best_v:
                    best_v, best_b, best_mode = vb, b, _BOTH
                if ve < best_v:
                    best_v, best_b, best_mode = ve, b, _EFFECT
                if sub == 0:
                    break
                sub = (sub - 1) & rest
            gb = int(witness.gmask[best_b])
            cut = (full ^ gb) if best_mode == _BOTH else (witness.e_mask ^ gb)
            rem = gb
            while rem:
                u_lsb = rem & -rem
                severed[u_lsb.bit_length() - 1] = cut
                rem ^= u_lsb
            cur ^= best_b
        return severed

    # -- Dinkelbach phase --

    def _initial_ratio(self) -> tuple[float, float]:
        """Evaluate the simplest partitions, to start the search.

        These are every division into two parts, severed in either direction or both,
        and the partition into single units. Returns the least normalized φ among them,
        which is an upper bound on the minimum, and the largest.
        """
        n = self.n_units
        full = self.full
        half = 1 << (n - 1)
        a_masks = np.arange(1, full, 2, dtype=np.uint32)
        comp_masks = np.uint32(full) ^ a_masks
        rows = np.empty((half, n), dtype=np.uint32)
        in_a_cols = [((a_masks >> unit) & 1).astype(bool) for unit in range(n)]

        def score(buf: NDArray[np.uint32]) -> tuple[float, float]:
            signed_phi = self.evaluator.signed_phi(buf)
            ratios = self.evaluator.signed_normalized_phi(signed_phi, buf)
            return float(ratios.min()), float(ratios.max())

        # Pass 1: two-way bipartitions plus all-singletons.
        for unit in range(n):
            rows[: half - 1, unit] = np.where(in_a_cols[unit], comp_masks, a_masks)
            rows[-1, unit] = full ^ (1 << unit)
        lo, hi = score(rows)

        # Pass 2 & 3: one-way bipartitions (A -> B and B -> A).
        one_way = rows[: half - 1]
        zero = np.uint32(0)
        for cut_in_a, cut_in_b in ((zero, a_masks), (comp_masks, zero)):
            for unit in range(n):
                one_way[:, unit] = np.where(in_a_cols[unit], cut_in_a, cut_in_b)
            pass_lo, pass_hi = score(one_way)
            lo = min(lo, pass_lo)
            hi = max(hi, pass_hi)
        return lo, hi

    def minimum_ratio(self) -> tuple[float, float] | None:
        """Return the least signed normalized φ over all directed set partitions.

        Returns
        -------
        tuple[float, float] or None
            The minimum, and the largest value among the partitions that start the
            search. ``None`` if the iteration does not settle within 64 steps.
        """
        ratio, upper_ratio = self._initial_ratio()
        for _ in range(64):
            val, witness = self._dp_min(ratio)
            if not val < -1e-13:
                return ratio, upper_ratio
            severed = self._reconstruct_witness(witness)[None, :]
            improved = float(
                self.evaluator.signed_normalized_phi(
                    self.evaluator.signed_phi(severed), severed
                )[0]
            )
            if not improved < ratio - 1e-15 * max(1.0, abs(ratio)):
                return min(ratio, improved), upper_ratio
            ratio = improved
        return None

    # -- zero-dead-end DP backtracking collection --

    def _collect_with_gap(
        self, ratio: float, slack: float = 0.0, *, mandatory: bool = False
    ) -> tuple[_PackedCandidates, float]:
        """Collect the partitions below a threshold and estimate the gap to the next."""
        n = self.n_units
        assert n <= 255
        full = self.full
        # Keep exploratory probes under the soft cap while letting initial,
        # mandatory, crowded, or repeatedly-overflowing windows grow locally
        # up to ``self._hard_limit``.
        grow = (
            mandatory
            or self._probes == 0
            or 4 * self._last_count >= 3 * self._limit
            or self._soft_overflows >= 2
        )
        if not mandatory:
            self._probes += 1

        cushion = 1e-12 * max(1.0, self.total_weight * abs(ratio))
        seen: dict[bytes, bytes] = {}
        min_excess = math.inf

        def check_room(count: int) -> None:
            if count < self._limit:
                return
            if grow and 0 < self._limit < self._hard_limit:
                self._limit = min(2 * self._limit, self._hard_limit)
                return
            self._soft_overflows += 1
            raise TooManyPartitions

        def record(cand: _Candidate) -> None:
            key = cand.severed.tobytes()
            if key not in seen:
                check_room(len(seen))
                seen[key] = bytes(cand.order_key[0]) + bytes(cand.order_key[1])

        def visit_all_cut(blocks_c: list[int], _cost: float) -> None:
            record(_make_candidate(blocks_c, (), 0, n))

        cause_tables = [self._solve_cause_dp(di, ratio) for di in range(len(self._a))]
        e_lbs = [self._e_lower_bounds(di, ratio) for di in range(len(self._a))]

        for di, (wc, dp_c) in enumerate(cause_tables):
            limit = slack + cushion - self._offsets[di]
            val = float(dp_c[full])
            if val <= limit:
                _stream_cause(wc, dp_c, full, limit, full, True, visit_all_cut, [], 0.0)
            elif val - limit < min_excess:
                min_excess = val - limit

        for r in range(1, n):
            e_full = (1 << r) - 1
            e_all = self._e_by_r[r]
            batch_size = max(1, _E_BATCH_FLOATS // (1 << r))
            for di, (wc, dp_c) in enumerate(cause_tables):
                limit = slack + cushion - self._offsets[di]
                lb_totals = dp_c[full ^ e_all] + e_lbs[di][e_all]
                keep = lb_totals <= limit + self._lb_tol(di, ratio)
                if not keep.all():
                    min_excess = min(min_excess, float(lb_totals[~keep].min()) - limit)
                survivors = e_all[keep]
                for start in range(0, len(survivors), batch_size):
                    e_slice = survivors[start : start + batch_size]
                    gmask, k_eff, w_eff_num = self._prepare_e_slice(di, e_slice, r)
                    w_both, w_eff, dp_e = self._solve_e_batch(
                        r, ratio, wc, gmask, k_eff, w_eff_num
                    )
                    totals = dp_c[full ^ e_slice] + dp_e[:, -1]
                    qualifies = totals <= limit
                    misses = totals[~qualifies]
                    if misses.size:
                        min_excess = min(min_excess, float(misses.min()) - limit)
                    for idx in np.flatnonzero(qualifies).tolist():
                        hit = _EHit(
                            direction_index=di,
                            r=r,
                            e_mask=int(e_slice[idx]),
                            gmask=gmask[idx],
                            w_both=w_both[idx],
                            w_eff=w_eff[idx],
                            dp_e=dp_e[idx],
                        )
                        comp_mask = full ^ hit.e_mask
                        min_e = float(hit.dp_e[-1])
                        paths = 0

                        def visit_effect(
                            blocks_c: list[int],
                            cost_c: float,
                            *,
                            _hit: _EHit = hit,
                            _e_full: int = e_full,
                            _limit: float = limit,
                        ) -> None:
                            nonlocal paths
                            check_room(paths)
                            paths += 1
                            _backtrack_effect(
                                _hit,
                                _e_full,
                                _limit - cost_c,
                                False,
                                [],
                                0.0,
                                blocks_c,
                                n,
                                record,
                            )

                        _stream_cause(
                            wc,
                            dp_c,
                            comp_mask,
                            limit - min_e,
                            full,
                            False,
                            visit_effect,
                            [],
                            0.0,
                        )

        self._last_count = len(seen)
        self._soft_overflows = 0
        gap_hint = (
            2.0 * min_excess / self.total_weight
            if math.isfinite(min_excess) and min_excess > 0.0
            else 0.0
        )
        return _PackedCandidates(seen, n), gap_hint

    def collect(self, ratio: float, slack: float = 0.0) -> _PackedCandidates:
        """Return every directed partition with ``min_d(φ_d - ratio * K) <= slack``.

        They are in the order of :func:`pyphi.partition.directed_set_partitions`.

        Raises
        ------
        TooManyPartitions
            If more partitions qualify than the search may gather.
        """
        return self._collect_with_gap(ratio, slack, mandatory=True)[0]


# ---- top-level orchestration ----


def _assemble_rows(
    evaluator: _Evaluator,
    candidates: Sequence[_Candidate],
    n_units: int,
    *,
    include_total: bool,
    complete: bool,
) -> tuple[_Rows, NDArray[np.float64]]:
    """Evaluate the collected partitions from the factor tables."""
    from ._system_mip import _Rows

    if isinstance(candidates, _PackedCandidates):
        severed = candidates.severed
        keys = candidates.keys
        if include_total:
            total = np.full((1, n_units), (1 << n_units) - 1, dtype=np.uint32)
            severed = np.concatenate((total, severed), axis=0)
        offset = int(include_total)

        def blocks(index: int) -> tuple[tuple[int, ...], ...] | None:
            if include_total and index == 0:
                return None
            return _decode_blocks(keys[index - offset], n_units)
    else:
        n_total = len(candidates) + int(include_total)
        severed = np.empty((n_total, n_units), dtype=np.uint32)
        blocks_list: list[tuple[tuple[int, ...], ...] | None] = []
        offset = 0
        if include_total:
            severed[0] = (1 << n_units) - 1
            blocks_list.append(None)
            offset = 1
        for idx, cand in enumerate(candidates):
            severed[offset + idx] = cand.severed
            blocks_list.append(cand.blocks)

        def blocks(index: int) -> tuple[tuple[int, ...], ...] | None:
            return blocks_list[index]

    signed_phi = evaluator.signed_phi(severed)
    normalized = np.maximum(evaluator.signed_normalized_phi(signed_phi, severed), 0.0)
    return (
        _Rows(
            severed=severed,
            signed_phi=signed_phi,
            blocks=blocks,
            complete=complete,
        ),
        normalized,
    )


def _shortcircuit_near_zero(
    search: Search,
    evaluator: _Evaluator,
    n_units: int,
    tolerance: float,
    include_total: bool,
    bar: Any,
) -> _Rows | None:
    """Return the partitions up to the first over which φ is zero or negative.

    Returns ``None`` if there is none, or if it is the last partition of all, since
    the search is then complete.
    """
    from ._system_mip import _Rows

    reach = 4.0 * tolerance * search.total_weight
    near_zero = search.collect(0.0, reach)
    bar.update(1)
    if not near_zero:
        return None
    rows, _ = _assemble_rows(
        evaluator, near_zero, n_units, include_total=include_total, complete=False
    )
    stop = evaluator.stop(rows.severed, rows.signed_phi)
    if stop is None:
        return None
    cand_idx = stop - int(include_total)
    if cand_idx >= 0 and _is_last_directed_partition(
        near_zero[cand_idx].order_key, n_units
    ):
        return None
    blocks_slice = [rows.blocks(i) for i in range(stop + 1)]
    return _Rows(
        severed=rows.severed[: stop + 1],
        signed_phi=rows.signed_phi[: stop + 1],
        blocks=blocks_slice.__getitem__,
        complete=False,
    )


def runner_up_ceiling(above: float, tolerance: float) -> float:
    """Return a threshold that admits every score tied with the runner-up.

    ``above`` is at least the runner-up's score. A larger score y that ties with
    the runner-up satisfies y − above ≤ tolerance · max(1, y), which is at most
    2 · tolerance · (1 + above) for a tolerance up to 1/2. A separate allowance
    covers rounding between the two ways of evaluating a partition.
    """
    if tolerance >= 1.0:
        return math.inf
    return above + max(2e-6 * above, 2 * tolerance * (1.0 + above)) + 1e-12


def _receiver_cut_rows(evaluator: _Evaluator, n: int, include_total: bool) -> _Rows:
    """Tabulate the cuts of whole units and the cuts that spare one connection.

    In a cut of whole units, each unit loses all its external inputs or none. The
    units that keep their inputs form one part, and every other unit is a part by
    itself. A cut that spares one connection has only single units as parts. Both
    families are generated together, in the order of
    :func:`pyphi.partition.directed_set_partitions`.
    """
    from ._system_mip import _Rows

    full = (1 << n) - 1
    bits = np.uint32(1) << np.arange(n, dtype=np.uint32)
    incoming = full ^ bits
    offset = int(include_total)
    severed = np.empty((offset + full + n * (n - 1), n), dtype=np.uint32)
    if include_total:
        severed[0] = full

    # In set_partitions order the first join, reading units backwards,
    # puts i with j > i. Each earlier unit either joins that block or
    # starts a singleton, in that order. Thus their cut bits count up
    # from zero. Skip the trivial partition where every receiver is intact.
    for i in range(n - 2, -1, -1):
        for j in range(i + 1, n):
            base = full ^ ((1 << (i + 1)) - 1) ^ (1 << j)
            cut = np.arange(max(base, 1), base + (1 << i), dtype=np.uint32)
            end = offset + len(cut)
            severed[offset:end] = np.where(cut[:, None] & bits, incoming, 0)
            offset = end

    # The singleton partition comes last. Compare its assignments by
    # direction, including the n choices of one intact receiver.
    tail = [((_CAUSE,) * n, incoming)]
    for j in range(n):
        directions = [_CAUSE] * n
        directions[j] = _EFFECT
        row = incoming.copy()
        row[j] = 0
        tail.append((tuple(directions), row))
        for i in range(n):
            if i == j:
                continue
            directions = [_BOTH] * n
            directions[i], directions[j] = _CAUSE, _EFFECT
            row = incoming.copy()
            row[j] ^= bits[i]
            tail.append((tuple(directions), row))
    severed[offset:] = [row for _, row in sorted(tail, key=lambda item: item[0])]

    def blocks(index: int) -> tuple[tuple[int, ...], ...] | None:
        if include_total and index == 0:
            return None
        labels = [u if cut else -1 for u, cut in enumerate(severed[index])]
        return combinatorics._set_partition_order(labels)[1]

    return _Rows(severed, evaluator.signed_phi(severed), blocks, complete=True)


def _try_receiver_cuts(
    search: Search, include_total: bool, shortcircuit: bool
) -> _Rows | None:
    """Evaluate only the cuts of whole units, if every other partition is ruled out."""
    n = search.n_units
    # Preserve a deliberately reduced collection budget.
    if not 3 <= n <= _MAX_RECEIVER_UNITS or search._hard_limit < MAX_COLLECTED_HARD:
        return None
    # A feasible minimum gives an upper bound on the true minimum.
    # A second score clearly above it bounds the runner-up as well.
    bracket = _feasible_runner_up_bound(search.evaluator, n, search.tolerance)
    if bracket is None or not search.covered_by_receiver_cuts(bracket[1]):
        return None
    rows = _receiver_cut_rows(search.evaluator, n, include_total)
    if shortcircuit:
        reducible = search.evaluator.stop(rows.severed, rows.signed_phi)
        if reducible is not None:
            return None
    return rows


def _minimum_window(floor: float, tolerance: float) -> tuple[float, float]:
    """Return the tie allowance and the widened collection threshold."""
    clear = floor + 4.0 * tolerance * (1.0 + floor)
    return clear, clear * (1.0 + _WINDOW) + 1e-12


def _feasible_runner_up_bound(
    evaluator: _Evaluator,
    n_units: int,
    tolerance: float,
    floor: float | None = None,
) -> tuple[float, float] | None:
    """Bound the runner-up from above by cuts that spare one connection.

    Applies when the partition into single units and the cuts of all the external
    inputs of one unit tie. Returns the least score above the tie, and a threshold
    that admits every partition tied with the runner-up; or ``None``.
    """
    if n_units < 3 or tolerance >= 1.0:
        return None
    full = np.uint32((1 << n_units) - 1)
    row = full ^ (np.uint32(1) << np.arange(n_units, dtype=np.uint32))

    def score(sev: NDArray[np.uint32]) -> NDArray[np.float64]:
        return np.maximum(
            0.0, evaluator.signed_normalized_phi(evaluator.signed_phi(sev), sev)
        )

    probe_rows = np.concatenate((row[None, :], np.diag(row)), axis=0)
    scores = score(probe_rows)
    if floor is None:
        floor = float(scores.min())
    if floor <= 4.0 * tolerance:
        return None
    clear, threshold = _minimum_window(floor, tolerance)
    if not np.all(scores <= threshold):
        return None

    sources, receivers = np.nonzero(~np.eye(n_units, dtype=bool))
    spared = np.tile(row, (len(sources), 1))
    spared[np.arange(len(sources)), receivers] ^= np.uint32(1) << sources.astype(
        np.uint32
    )
    values = score(spared)
    above = values[values > clear]
    if above.size == 0:
        return None
    u = float(above.min())
    target = max(threshold, runner_up_ceiling(u, tolerance))
    if not (math.isfinite(target) and target <= 1.25 * floor + 16.0 * tolerance):
        return None
    return u, target


def _try_feasible_runner_up(
    search: Search,
    floor: float,
    clear: float,
    include_total: bool,
    bar: Any,
) -> _Rows | None:
    """Collect up to the runner-up in one step, if its score can be bounded first.

    When :func:`_feasible_runner_up_bound` gives a score ``u`` above the tie, some
    valid partition has that score, so the runner-up's score is at most ``u``.
    Collecting once up to ``runner_up_ceiling(u, tolerance)`` then covers the
    minimum partition, its ties, the runner-up and the runner-up's ties.
    """
    evaluator = search.evaluator
    n_units = search.n_units
    bracket = _feasible_runner_up_bound(evaluator, n_units, search.tolerance, floor)
    if bracket is None:
        return None
    u, target = bracket
    try:
        candidates = search.collect(target)
    except TooManyPartitions:
        return None
    bar.update(1)
    rows, normalized = _assemble_rows(
        evaluator, candidates, n_units, include_total=include_total, complete=True
    )
    return rows if np.any((normalized > clear) & (normalized <= u)) else None


def _collect_with_runner_up(
    search: Search,
    evaluator: _Evaluator,
    n_units: int,
    floor: float,
    upper_hint: float,
    tolerance: float,
    include_total: bool,
    bar: Any,
) -> _Rows | None:
    """Collect the minimum partition, its ties, and the runner-up with its ties."""
    clear, threshold = _minimum_window(floor, tolerance)
    hinted = _try_feasible_runner_up(search, floor, clear, include_total, bar)
    if hinted is not None:
        return hinted
    candidates, gap_hint = search._collect_with_gap(threshold)
    bar.update(1)
    rows, normalized = _assemble_rows(
        evaluator, candidates, n_units, include_total=include_total, complete=True
    )

    def certified_above_min(
        norm_vals: NDArray[np.float64], swept_to: float
    ) -> float | None:
        above = norm_vals[norm_vals > clear]
        if above.size == 0:
            return None
        smallest = float(above.min())
        return smallest if smallest <= swept_to else None

    above_min = certified_above_min(normalized, threshold)
    if above_min is None:
        lower = threshold
        step = max(max(upper_hint - lower, floor, 1e-9) * 1e-4, gap_hint, 1e-9)
        upper: float | None = None
        for _ in range(120):
            if upper is not None and upper - lower <= 1e-15 * max(1.0, abs(lower)):
                return None
            probe = lower + step if upper is None else (lower + upper) / 2.0
            if not math.isfinite(probe):
                return None
            try:
                candidates, probe_gap = search._collect_with_gap(probe)
            except TooManyPartitions:
                upper = probe
                continue
            bar.update(1)
            rows, normalized = _assemble_rows(
                evaluator,
                candidates,
                n_units,
                include_total=include_total,
                complete=True,
            )
            threshold = probe
            above_min = certified_above_min(normalized, threshold)
            if above_min is not None:
                break
            lower = probe
            if upper is None:
                step = max(step * 4.0, probe_gap)
        else:
            return None

    target = runner_up_ceiling(above_min, tolerance)
    if threshold < target:
        candidates = search.collect(target)
        bar.update(1)
        rows, _ = _assemble_rows(
            evaluator, candidates, n_units, include_total=include_total, complete=True
        )
    return rows


def search_rows(evaluator: _Evaluator, n_units: int) -> _Rows | None:
    """Find the directed set partitions that could be selected for a system.

    Parameters
    ----------
    evaluator : _Evaluator
        Evaluates partitions of the system for its specified states.
    n_units : int
        The number of units in the system.

    Returns
    -------
    _Rows or None
        The minimum partition, its ties, the runner-up and the partitions nearest
        to them, in the order of :func:`pyphi.partition.directed_set_partitions`.
        ``None`` if the search declines, and the caller then evaluates the
        partitions in blocks. That happens when

        - a factor is zero, or a product of factors may be subnormal;
        - with ``shortcircuit_sia``, φ is zero or negative over the total cut (if
          included) or over the first set partition, which the evaluation in
          blocks finds at once;
        - the iteration, or the search for the runner-up, does not settle;
        - more than :data:`MAX_COLLECTED_HARD` partitions lie below a threshold.
    """
    for selectivity, probability, factors in evaluator._directions:
        if not (
            np.all(factors > 0)
            and math.isfinite(selectivity)
            and selectivity > 0
            and math.isfinite(probability)
            and probability > 0
            and float(np.prod(factors.min(axis=1))) >= ra._SMALLEST_NORMAL
        ):
            return None

    tolerance = _partition_scores.GUARD
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    include_total = bool(config.formalism.iit.system_partition_include_total)

    if shortcircuit:
        # Fast probe on the first directed bipartition (plus TotalCut if
        # included): if the system short-circuits immediately, delegate to
        # streaming without building DP tables.
        full_mask = (1 << n_units) - 1
        probe = np.empty((3 + int(include_total), n_units), dtype=np.uint32)
        row = 0
        if include_total:
            probe[row] = full_mask
            row += 1
        # First nontrivial set partition is ({0}, {1..n-1}) with directions
        # (CAUSE, CAUSE), (CAUSE, EFFECT), (EFFECT, CAUSE).
        probe[row, 0] = full_mask ^ 1
        probe[row, 1:] = 1
        probe[row + 1, 0] = full_mask ^ 1
        probe[row + 1, 1:] = 0
        probe[row + 2, 0] = 0
        probe[row + 2, 1:] = 1
        if evaluator.stop(probe, evaluator.signed_phi(probe)) is not None:
            return None

    search = Search(evaluator, n_units, tolerance)
    direct = _try_receiver_cuts(search, include_total, shortcircuit)
    if direct is not None:
        return direct
    return _search_dp(search, include_total, shortcircuit)


def _search_dp(search: Search, include_total: bool, shortcircuit: bool) -> _Rows | None:
    """Find the partitions that could be selected by dynamic programming over subsets."""
    evaluator = search.evaluator
    n_units = search.n_units
    tolerance = search.tolerance
    show_bar = bool(config.progress_bars) and n_units >= 12
    bar = tqdm(total=None, desc="Searching partitions (DP)", disable=not show_bar)
    try:
        min_res = search.minimum_ratio()
        bar.update(1)
        if min_res is None:
            return None
        min_signed_norm, upper_hint = min_res

        if shortcircuit and min_signed_norm <= 4.0 * tolerance:
            early = _shortcircuit_near_zero(
                search, evaluator, n_units, tolerance, include_total, bar
            )
            if early is not None:
                return early

        floor = max(min_signed_norm, 0.0)
        if include_total:
            total_row = np.full((1, n_units), search.full, dtype=np.uint32)
            # numerics: exact — clamp signed normalized φ at 0.0 for DP bound.
            total_norm = max(
                0.0,
                float(
                    evaluator.signed_normalized_phi(
                        evaluator.signed_phi(total_row), total_row
                    )[0]
                ),
            )
            # numerics: exact — lower-bound envelope for DP collection.
            floor = min(floor, total_norm)
            # numerics: exact — upper-bound hint for runner-up collection.
            upper_hint = max(upper_hint, total_norm)

        return _collect_with_runner_up(
            search,
            evaluator,
            n_units,
            floor,
            upper_hint,
            tolerance,
            include_total,
            bar,
        )
    except TooManyPartitions:
        return None
    finally:
        bar.close()


__all__ = [
    "MAX_COLLECTED",
    "MAX_COLLECTED_HARD",
    "Search",
    "TooManyPartitions",
    "search_rows",
]
