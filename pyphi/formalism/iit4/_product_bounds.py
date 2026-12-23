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
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyphi.direction import Direction
from pyphi.measures.distribution import (
    _scalar_log2_ratio,  # pyright: ignore[reportPrivateUsage]
)

from . import _few_targets_mip
from . import _kernels
from . import _separable_mip

_MAX_INTERVAL_SAMPLES = 4_000_000
_CHUNK_SIZE = 262_144
# Conservative ULP margin between vectorized SIMD log1p/log2 and scalar libm
# log1p/log2; when this padding affects a borderline decision (precision >= 15),
# the interval is re-evaluated with exact scalar _scalar_log2_ratio.
_VEC_SCALAR_ULP_PAD = 8.0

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
