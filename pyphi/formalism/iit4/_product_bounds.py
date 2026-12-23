# pyright: strict
"""Certify a unique complete-cut MIP with zero margin via binary64 product bounds.

When the binary mask search (:mod:`._mask_mip`) exceeds its candidate budget on
near-uniform or equal-rate factor tables, millions of partitions can tie on
normalized φ within numerical tolerance while the complete cut uniquely
maximizes raw φ.

For each severed-link count ``k``, this module computes exact rational upper
and lower bounds on the product of ``t`` target factors chosen independently
(ignoring part compatibility, which only widens the interval), encloses every
possible binary64 multiplication order across ``t - 1`` nontrivial products,
and evaluates integrated information over the bounded set of representable
binary64 values in that interval. Three checks then certify that the complete
cut ``C`` is the unique winner under ``("NORMALIZED_PHI", "NEGATIVE_PHI", ...)``
for both stopping modes:

1. Every partition has raw φ strictly above tolerance (no early stop).
2. ``C``'s normalized φ lies within absolute tolerance of the global lower bound
   across all other partitions (so ``C`` survives the primary tier).
3. Every non-complete partition has raw φ strictly below ``C``'s raw φ outside
   tolerance (so ``C`` uniquely wins the secondary ``NEGATIVE_PHI`` tier).

Finally, any legal non-complete partition whose normalized φ is at or below
``C``'s normalized φ certifies ``partition_margin == 0.0`` under the
:func:`pyphi.formalism.iit4._kernels.partition_margin` contract (which stops
at any exact witness of zero without requiring the true nearest rival).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyphi.direction import Direction
from pyphi.measures.distribution import (
    _scalar_log2_ratio,  # pyright: ignore[reportPrivateUsage]
)
from pyphi.models._lazy_ties import AllJointPartitionsFamily
from pyphi.models._lazy_ties import ComponentPreservingFamily

from . import _few_targets_mip
from . import _kernels
from . import _separable_mip

_MAX_INTERVAL_SAMPLES = 4_000_000
_CHUNK_SIZE = 262_144
# Conservative ULP margin between vectorized SIMD log1p/log2 and scalar libm
# log1p/log2; when this padding affects a borderline decision (precision >= 15),
# the interval is re-evaluated with exact scalar _scalar_log2_ratio.
_VEC_SCALAR_ULP_PAD = 8.0
# Tie-resolution criteria that leave all exact-zero partitions identically tied.
_ZERO_TIE_STRATEGIES = frozenset(
    {"NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "PHI", "NEGATIVE_PHI"}
)

type _Row = tuple[int, ...]


@dataclass(frozen=True)
class CompleteCutCertificate:
    """Certified unique complete-cut winner paired with a zero-margin witness."""

    complete: _Row
    rival: _Row
    phi: float
    normalized: float
    rival_normalized: float
    samples: int
    lower_normalized: float
    raw_lower: float
    raw_upper: float


@dataclass(frozen=True)
class ZeroTieCertificate:
    """Certified exact-zero symbolic tie family (or unique prefix-zero stop).

    ``components is None`` denotes :class:`AllJointPartitionsFamily` (flat table);
    otherwise ``components`` names the dependency components of a
    :class:`ComponentPreservingFamily`. When ``single_prefix_stop`` is ``True``,
    every partition strictly preceding ``family.unrank(0)`` is certified strictly
    above tolerance on both raw φ and normalized φ, so ``shortcircuit_sia=True``
    stops uniquely at ``family.unrank(0)`` with ``partition_margin=None``.
    """

    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] | None
    single_prefix_stop: bool


def _extrema(
    cells: NDArray[np.float64], take: Callable[[Iterable[int]], int]
) -> tuple[list[int], int]:
    """Exact rational product extrema indexed by total severed links."""
    kmax = int(cells.shape[1]) - 1
    scale = 1
    current = [1]
    for row in cells.tolist():
        fractions = [float(x).as_integer_ratio() for x in row]
        denominator = max(d for _, d in fractions)
        scale *= denominator
        steps = [n * (denominator // d) for n, d in fractions]
        current = [
            take(
                current[k - x] * steps[x]
                for x in range(max(0, k + 1 - len(current)), min(k, kmax) + 1)
            )
            for k in range(len(current) + kmax)
        ]
    return current, scale


def _outward(num: int, den: int, *, up: bool) -> int | None:
    """Round ``num / den`` outward to an IEEE-754 binary64 uint64 bit pattern."""
    v = num / den
    if not math.isfinite(v) or v <= 0.0:
        return None
    n, d = v.as_integer_ratio()
    direction = 1 if up else -1
    if direction * (n * den - num * d) < 0:
        v = math.nextafter(v, math.inf if up else 0.0)
        if not math.isfinite(v) or v <= 0.0:
            return None
        n, d = v.as_integer_ratio()
    if direction * (n * den - num * d) < 0:
        return None
    return int(np.float64(v).view(np.uint64))


def _endpoints(f: NDArray[np.float64]) -> tuple[tuple[int, int], ...] | None:
    """Return inclusive binary64 bit-order limits for every cut count ``k``."""
    t, width = f.shape
    s = width.bit_length() - 1
    k = s - np.bitwise_count(np.arange(width, dtype=np.intp))
    sort = np.argsort(k, kind="stable")
    start = np.searchsorted(k[sort], np.arange(s + 1, dtype=np.intp))
    factors = f[:, sort]
    lower, a = _extrema(np.minimum.reduceat(factors, start, axis=1), min)
    upper, b = _extrema(np.maximum.reduceat(factors, start, axis=1), max)
    if len(lower) != s * t + 1 or len(upper) != s * t + 1:
        return None
    # Guard that every partial product stays safely inside normal binary64.
    if min(lower) * (1 << 401) < a:
        return None
    # At most t - 1 nontrivial multiplications; any parenthesization is
    # enclosed by [(1 - 2^-53)^(t-1), (1 + 2^-53)^(t-1)].
    z = 1 << 53
    lo_mul = (z - 1) ** (t - 1)
    hi_mul = (z + 1) ** (t - 1)
    base = z ** (t - 1)
    bounds: list[tuple[int, int]] = []
    for lo_num, hi_num in zip(lower, upper, strict=True):
        lo_bits = _outward(lo_num * lo_mul, a * base, up=False)
        hi_bits = _outward(hi_num * hi_mul, b * base, up=True)
        if lo_bits is None or hi_bits is None or lo_bits > hi_bits:
            return None
        bounds.append((lo_bits, hi_bits))
    return tuple(bounds)


def _interval_raw_bounds(
    pi: float, p: float, lo: int, hi: int, *, exact_scalar: bool
) -> tuple[float, float] | None:
    """Return ``(min_raw, max_raw)`` over every binary64 float in ``[lo, hi]``.

    When ``exact_scalar=False``, evaluates the vectorized kernel across every
    float in bounded chunks plus exact scalar endpoints and pads outward by
    ``_VEC_SCALAR_ULP_PAD`` ULPs to enclose scalar ``_scalar_log2_ratio``.
    When ``exact_scalar=True``, evaluates both vectorized and scalar paths on
    every float in ``[lo, hi]`` with zero ULP-gap assumption.
    """
    vmin = math.inf
    vmax = -math.inf
    for start in range(lo, hi + 1, _CHUNK_SIZE):
        end = min(hi + 1, start + _CHUNK_SIZE)
        q = np.arange(start, end, dtype=np.uint64).view(np.float64)
        vec = _kernels.integrated_information(pi, p, q)
        if not bool(np.all(np.isfinite(vec))):
            return None
        vmin = min(vmin, float(vec.min()))
        vmax = max(vmax, float(vec.max()))
        if exact_scalar:
            sca = np.fromiter(
                (pi * _scalar_log2_ratio(p, float(y)) for y in q),
                np.float64,
                len(q),
            )
            if not bool(np.all(np.isfinite(sca))):
                return None
            vmin = min(vmin, float(sca.min()))
            vmax = max(vmax, float(sca.max()))
    if not exact_scalar:
        for bits in (lo, hi):
            y = float(np.uint64(bits).view(np.float64))
            sv = float(pi * _scalar_log2_ratio(p, y))
            if not math.isfinite(sv):
                return None
            vmin = min(vmin, sv)
            vmax = max(vmax, sv)
        vmin -= _VEC_SCALAR_ULP_PAD * math.ulp(abs(vmin))
        vmax += _VEC_SCALAR_ULP_PAD * math.ulp(abs(vmax))
    return vmin, vmax


def _part_ordered_score(
    values: _kernels.MechanismFactors,
    direction: Direction,
    pos: _separable_mip.PositionalPartition,
) -> float:
    """Evaluate raw φ in part-product order with ``_scalar_log2_ratio``."""
    parts: list[float] = []
    for m, z in pos:
        sources, targets = (z, m) if direction == Direction.CAUSE else (m, z)
        mask = sum(1 << x for x in sources)
        parts.append(
            math.prod((float(values.factors[i, mask]) for i in targets), start=1.0)
        )
    q = math.prod(parts)
    return float(values.selectivity * _scalar_log2_ratio(float(values.probability), q))


def _alternatives(s: int, t: int, cause: bool) -> Iterator[_Row]:
    """Yield legal non-complete cuts to witness a zero partition margin."""
    for b in range(1, s + 1):
        for h in range(0, s - b + 1):
            mask = ((1 << b) - 1) << h
            if not cause and b == s:
                continue
            for i in range(t):
                yield (0,) * i + (mask,) + (0,) * (t - i - 1)
            for c in range(2, t + int(not cause)):
                yield (mask,) * c + (0,) * (t - c)


def _passes_bounds(
    a: float,
    b: float,
    inv_k: float,
    eps: float,
    complete_lo: float,
    complete_best_hi: float,
) -> bool:
    """Whether an interval's raw ``[a, b]`` satisfies all three uniqueness tests."""
    if a <= eps:
        return False
    if complete_best_hi - a * inv_k > eps:
        return False
    return not (
        b >= complete_lo or math.isclose(b, complete_lo, rel_tol=eps, abs_tol=eps)
    )


def _in_domain(
    values: _kernels.MechanismFactors, direction: Direction, precision: int
) -> bool:
    """Whether ``values`` lies in the normal binary64 domain of the certifier."""
    t, s = values.n_targets, values.n_sources
    f = values.factors
    return (
        2 <= t <= 16
        and 2 <= s <= 16
        and 1 <= precision <= 16
        and values.source_sizes is None
        and direction in Direction.both()
        and f.dtype == np.float64
        and f.shape == (t, 1 << s)
        and 2.0**-400 <= values.probability <= 1.0
        and 2.0**-400 <= values.selectivity <= 1.0
        and bool(np.all(f > 0.0))
        and bool(np.all(f <= 1.0))
        and math.prod(f.min(axis=1).tolist()) >= 2.0**-400
    )


def _verify_intervals(
    pi: float,
    p: float,
    interval: tuple[tuple[int, int], ...],
    first: int,
    total: int,
    eps: float,
) -> tuple[float, float, float] | None:
    """Check all non-complete cut intervals against the complete cut's range.

    Returns ``(lower_normalized, raw_lower, raw_upper)`` when every interval
    certifies uniqueness and no early stop, else ``None``.
    """
    c_bounds = _interval_raw_bounds(pi, p, *interval[total], exact_scalar=True)
    if c_bounds is None or c_bounds[0] <= eps:
        return None
    complete_lo, complete_hi = c_bounds
    complete_best_hi = complete_hi * (1.0 / total)

    lower = math.inf
    raw_upper = -math.inf
    raw_lower = math.inf
    for k in range(first, total):
        lo, hi = interval[k]
        inv_k = 1.0 / k
        bounds = _interval_raw_bounds(pi, p, lo, hi, exact_scalar=False)
        if bounds is None:
            return None
        a, b = bounds
        if not _passes_bounds(a, b, inv_k, eps, complete_lo, complete_best_hi):
            # Re-check with exact scalar evaluation ONLY if the unpadded
            # vectorized range could plausibly pass (avoids Python loops on
            # clear rejections while recovering precision >= 15 borderline hits).
            pad_a = a + _VEC_SCALAR_ULP_PAD * math.ulp(abs(a))
            pad_b = b - _VEC_SCALAR_ULP_PAD * math.ulp(abs(b))
            if not _passes_bounds(
                pad_a, pad_b, inv_k, eps, complete_lo, complete_best_hi
            ):
                return None
            exact = _interval_raw_bounds(pi, p, lo, hi, exact_scalar=True)
            if exact is None or not _passes_bounds(
                exact[0], exact[1], inv_k, eps, complete_lo, complete_best_hi
            ):
                return None
            a, b = exact
        raw_lower = min(raw_lower, a)
        raw_upper = max(raw_upper, b)
        lower = min(lower, a * inv_k)
    return lower, raw_lower, raw_upper


def _find_zero_margin_witness(
    values: _kernels.MechanismFactors,
    direction: Direction,
    best_scalar: float,
    best_vector: float,
) -> tuple[_Row, float] | None:
    """Return ``(rival_row, rival_normalized)`` witnessing a zero margin."""
    t, s = values.n_targets, values.n_sources
    total = s * t
    cause = direction == Direction.CAUSE
    first = s if cause else t
    for row in _alternatives(s, t, cause):
        pos = _few_targets_mip._locate(  # pyright: ignore[reportPrivateUsage]
            direction, s, row
        )[1]
        k_row = total - sum(x.bit_count() for x in row)
        if not (first <= k_row < total):
            continue
        other_scalar = _part_ordered_score(values, direction, pos) * (1.0 / k_row)
        if other_scalar > best_scalar:
            continue
        row_arr = np.array([row], dtype=np.int64)
        row_vec_phi = values.signed_phi(row_arr)
        if row_vec_phi is None:
            continue
        other_vector = float(values.signed_normalized_phi(row_vec_phi, row_arr)[0])
        if other_vector <= best_vector:
            return row, other_scalar
    return None


def certify_complete_cut(
    values: _kernels.MechanismFactors,
    direction: Direction,
    precision: int,
    *,
    limit: int = _MAX_INTERVAL_SAMPLES,
) -> CompleteCutCertificate | None:
    """Attempt to certify the complete cut as the unique MIP with zero margin.

    Valid only when the active tie strategy begins with
    ``("NORMALIZED_PHI", "NEGATIVE_PHI")``. Returns ``None`` if the inputs are
    outside the normal binary domain, the product intervals exceed ``limit``
    binary64 values, any non-complete cut could stop early or beat/tie the
    complete cut, or no legal zero-margin witness is found.
    """
    if not _in_domain(values, direction, precision):
        return None

    t, s = values.n_targets, values.n_sources
    total = s * t
    first = s if direction == Direction.CAUSE else t
    eps = 10.0 ** (-precision)

    complete: _Row = (0,) * t
    complete_pos = _few_targets_mip._locate(  # pyright: ignore[reportPrivateUsage]
        direction, s, complete
    )[1]
    base_scalar = _part_ordered_score(values, direction, complete_pos)
    complete_arr = np.zeros((1, t), dtype=np.int64)
    vec_phi_arr = values.signed_phi(complete_arr)
    if base_scalar <= eps or vec_phi_arr is None or float(vec_phi_arr[0]) <= eps:
        return None
    best_scalar = base_scalar * (1.0 / total)
    best_vector = float(values.signed_normalized_phi(vec_phi_arr, complete_arr)[0])

    interval = _endpoints(values.factors)
    samples = (
        sum(hi - lo + 1 for lo, hi in interval[first : total + 1])
        if interval is not None
        else limit + 1
    )
    if interval is None or samples > limit:
        return None

    verified = _verify_intervals(
        float(values.selectivity), float(values.probability), interval, first, total, eps
    )
    if verified is None:
        return None
    lower, raw_lower, raw_upper = verified

    witness = _find_zero_margin_witness(values, direction, best_scalar, best_vector)
    if witness is None:
        return None
    rival, rival_normalized = witness
    return CompleteCutCertificate(
        complete=complete,
        rival=rival,
        phi=base_scalar,
        normalized=best_scalar,
        rival_normalized=rival_normalized,
        samples=samples,
        lower_normalized=lower,
        raw_lower=raw_lower,
        raw_upper=raw_upper,
    )


def _exact_intact_product(intact: NDArray[np.float64], probability: float) -> bool:
    """Whether every parenthesization of ``intact`` equals ``probability`` bit-for-bit.

    A binary64 float has exact rational form ``odd * 2**e``. If the product of
    all odd parts fits in 53 bits (and normal range is already guarded by
    ``_in_domain``), every intermediate subset product in every multiplication
    order is exact in binary64 with zero rounding error.
    """
    odd_prod = 1
    for value in intact.tolist():
        num, _ = float(value).as_integer_ratio()
        if num <= 0:
            return False
        odd = num >> ((num & -num).bit_length() - 1)
        odd_prod *= odd
        if odd_prod.bit_length() > 53:
            return False
    return math.prod(float(v) for v in intact.tolist()) == probability


def _minimal_supports(f: NDArray[np.float64]) -> tuple[int, ...] | None:
    """Return each target's minimal sufficient source support mask, or ``None``.

    Target ``i`` has support ``M_i`` iff ``f[i, mask] == f[i, full]`` holds
    bit-for-bit for precisely those masks with ``(mask & M_i) == M_i``.
    """
    t, width = f.shape
    idx = np.arange(width, dtype=np.intp)
    supports: list[int] = []
    for i in range(t):
        same = f[i] == f[i, -1]
        if bool(np.all(same)):
            supports.append(0)
            continue
        same_masks = idx[same]
        support = int(np.bitwise_and.reduce(same_masks))
        if not bool(np.array_equal(same, (idx & support) == support)):
            return None
        supports.append(support)
    return tuple(supports)


def _dependency_components(
    supports: tuple[int, ...],
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple[tuple[tuple[tuple[int, ...], tuple[int, ...]], ...], bool, bool]:
    """Build connected dependency components and report ``(has_free_m, has_free_p)``."""
    t = len(supports)
    s = len(purview) if direction == Direction.CAUSE else len(mechanism)
    parent = list(range(t + s))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    active_targets: list[int] = []
    active_sources: set[int] = set()
    for i, mask in enumerate(supports):
        if mask == 0:
            continue
        active_targets.append(i)
        bits = mask
        while bits:
            lsb = bits & -bits
            b = lsb.bit_length() - 1
            active_sources.add(b)
            union(i, t + b)
            bits ^= lsb

    groups_t: dict[int, list[int]] = {}
    groups_s: dict[int, list[int]] = {}
    for i in active_targets:
        groups_t.setdefault(find(i), []).append(i)
    for b in sorted(active_sources):
        groups_s.setdefault(find(t + b), []).append(b)

    components: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for root in sorted(groups_t):
        ts = tuple(groups_t[root])
        ss = tuple(groups_s[root])
        if direction == Direction.CAUSE:
            mc = tuple(mechanism[i] for i in ts)
            pc = tuple(purview[b] for b in ss)
        else:
            mc = tuple(mechanism[b] for b in ss)
            pc = tuple(purview[i] for i in ts)
        components.append((mc, pc))
    components.sort()

    has_free_t = len(active_targets) < t
    has_free_s = len(active_sources) < s
    if direction == Direction.CAUSE:
        return tuple(components), has_free_t, has_free_s
    return tuple(components), has_free_s, has_free_t


def _exterior_upper_bounds(
    f: NDArray[np.float64], supports: tuple[int, ...]
) -> tuple[float | None, ...] | None:
    """Outward-rounded binary64 upper product bound ``hi_broken[k]`` per cut count ``k``.

    For each severed-link count ``k``, computes the exact rational maximum product
    over all target mask choices where at least one target breaks its minimal
    support ``(mask & M_i) != M_i``, then rounds ``hi_broken[k] * (1 + 2^-53)^(t-1)``
    upward to binary64. Entries with no reachable broken combination are ``None``.
    """
    t, width = f.shape
    s = width.bit_length() - 1
    idx = np.arange(width, dtype=np.intp)
    cut_counts = s - np.bitwise_count(idx)

    scale = 1
    intact_dp: list[int | None] = [1]
    broken_dp: list[int | None] = [None]

    for i in range(t):
        row = f[i]
        mask_i = supports[i]
        is_intact = (idx & mask_i) == mask_i
        intact_val = float(row[-1])
        intact_n, intact_d = intact_val.as_integer_ratio()
        broken_max_f: list[float | None] = [None] * (s + 1)
        all_max_f: list[float | None] = [None] * (s + 1)
        intact_ok: list[bool] = [False] * (s + 1)
        for x in range(s + 1):
            at_x = cut_counts == x
            if bool(np.any(at_x & is_intact)):
                intact_ok[x] = True
            broken_at_x = at_x & ~is_intact
            if bool(np.any(broken_at_x)):
                bmax = float(row[broken_at_x].max())
                broken_max_f[x] = bmax
                all_max_f[x] = max(bmax, intact_val) if intact_ok[x] else bmax
            elif intact_ok[x]:
                all_max_f[x] = intact_val

        ratios_b: list[tuple[int, int] | None] = [
            None if v is None else v.as_integer_ratio() for v in broken_max_f
        ]
        ratios_a: list[tuple[int, int] | None] = [
            None if v is None else v.as_integer_ratio() for v in all_max_f
        ]
        den = intact_d
        for pair in (*ratios_b, *ratios_a):
            if pair is not None and pair[1] > den:
                den = pair[1]
        scale *= den
        intact_step = intact_n * (den // intact_d)
        step_b: list[int | None] = [
            None if p is None else p[0] * (den // p[1]) for p in ratios_b
        ]
        step_a: list[int | None] = [
            None if p is None else p[0] * (den // p[1]) for p in ratios_a
        ]

        prev_len = len(intact_dp)
        new_len = prev_len + s
        next_intact: list[int | None] = [None] * new_len
        next_broken: list[int | None] = [None] * new_len
        for k in range(new_len):
            lo_x = max(0, k + 1 - prev_len)
            hi_x = min(k, s)
            best_b: int | None = None
            has_i = False
            i_val = 0
            for x in range(lo_x, hi_x + 1):
                prev_k = k - x
                pi_val = intact_dp[prev_k]
                pb_val = broken_dp[prev_k]
                if pi_val is not None:
                    if intact_ok[x]:
                        has_i = True
                        i_val = pi_val * intact_step
                    sb = step_b[x]
                    if sb is not None:
                        cand = pi_val * sb
                        if best_b is None or cand > best_b:
                            best_b = cand
                if pb_val is not None:
                    sa = step_a[x]
                    if sa is not None:
                        cand = pb_val * sa
                        if best_b is None or cand > best_b:
                            best_b = cand
            if has_i:
                next_intact[k] = i_val
            next_broken[k] = best_b
        intact_dp = next_intact
        broken_dp = next_broken

    z = 1 << 53
    hi_mul = (z + 1) ** (t - 1)
    base = z ** (t - 1)
    bounds: list[float | None] = []
    for num in broken_dp:
        if num is None:
            bounds.append(None)
            continue
        hi_bits = _outward(num * hi_mul, scale * base, up=True)
        if hi_bits is None:
            return None
        bounds.append(float(np.uint64(hi_bits).view(np.float64)))
    return tuple(bounds)


def _exterior_is_separated(
    values: _kernels.MechanismFactors,
    supports: tuple[int, ...],
    first: int,
    eps: float,
) -> bool:
    """Certify that every broken-component cut stays strictly above ``eps``
    in both raw φ and normalized φ."""
    upper = _exterior_upper_bounds(values.factors, supports)
    if upper is None:
        return False
    pi = float(values.selectivity)
    p = float(values.probability)
    total = values.n_sources * values.n_targets
    for k in range(first, total + 1):
        hi_q = upper[k]
        if hi_q is None:
            continue
        if hi_q >= p:
            return False
        edge_scalar = float(pi * _scalar_log2_ratio(p, hi_q))
        edge_vec = float(
            _kernels.integrated_information(pi, p, np.array([hi_q], dtype=np.float64))[0]
        )
        if not (math.isfinite(edge_scalar) and math.isfinite(edge_vec)):
            return False
        edge = min(edge_scalar, edge_vec)
        guard = max(1e-12 * abs(edge), 64.0 * math.ulp(abs(edge)))
        raw_lo = edge - guard
        if raw_lo <= eps or raw_lo * (1.0 / k) <= eps:
            return False
    return True


def _zero_tie_eligible(
    values: _kernels.MechanismFactors,
    direction: Direction,
    precision: int,
    strategy: Sequence[str],
    shortcircuit: bool,
) -> bool:
    return (
        bool(strategy)
        and strategy[0] in ("NORMALIZED_PHI", "PHI")
        and (shortcircuit or set(strategy) <= _ZERO_TIE_STRATEGIES)
        and _in_domain(values, direction, precision)
        and _exact_intact_product(values.factors[:, -1], float(values.probability))
    )


def _certify_component_family(
    values: _kernels.MechanismFactors,
    supports: tuple[int, ...],
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    precision: int,
    shortcircuit: bool,
) -> ZeroTieCertificate | None:
    components, has_free_m, has_free_p = _dependency_components(
        supports, direction, mechanism, purview
    )
    if has_free_m and has_free_p:
        return None
    family = ComponentPreservingFamily(mechanism, purview, components)
    if family.size < 1 or (not shortcircuit and family.size < 2):
        return None
    first = values.n_sources if direction == Direction.CAUSE else values.n_targets
    if not _exterior_is_separated(values, supports, first, 10.0**-precision):
        return None
    return ZeroTieCertificate(components=components, single_prefix_stop=shortcircuit)


def certify_zero_tie_family(
    values: _kernels.MechanismFactors,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    precision: int,
    strategy: Sequence[str],
    *,
    shortcircuit: bool,
) -> ZeroTieCertificate | None:
    """Certify an exact-zero symbolic tie family or unique prefix-zero stop.

    Handles both flat tables (:class:`AllJointPartitionsFamily`) and decoupled
    or driver tables (:class:`ComponentPreservingFamily`) without altering any
    selection semantics:

    - Under ``shortcircuit=False``, certifies the full symbolic tie family only
      when every strategy tier leaves exact-zero cuts tied, every intact factor
      product is exact in binary64 across all multiplication orders, and every
      exterior (component-breaking) cut is strictly separated above tolerance.
    - Under ``shortcircuit=True``, certifies that ``family.unrank(0)`` is the
      unique winner when every earlier (exterior) cut stays strictly above
      tolerance on both raw φ (no earlier stop) and normalized φ (no tie).
    """
    if not _zero_tie_eligible(values, direction, precision, strategy, shortcircuit):
        return None
    supports = _minimal_supports(values.factors)
    if supports is None:
        return None
    if all(m == 0 for m in supports):
        family_all = AllJointPartitionsFamily(mechanism, purview)
        if not shortcircuit and family_all.size < 2:
            return None
        return ZeroTieCertificate(components=None, single_prefix_stop=shortcircuit)
    return _certify_component_family(
        values, supports, direction, mechanism, purview, precision, shortcircuit
    )
