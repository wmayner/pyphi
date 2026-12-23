# pyright: strict
"""Certify complete cuts and exact-zero families using binary64 product bounds.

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

For an exact-zero family the exterior search retains distinct rational
products and their largest cut counts. Both certificates evaluate the
scalar and vector scores throughout every retained rounding interval.
No monotonicity or error bound for a platform logarithm is required.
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
# Bound the sparse product table even when every mask has a different value.
_MAX_EXTERIOR_PRODUCTS = 4096
_MAX_EXTERIOR_TRANSITIONS = 65_536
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


def _rounded_interval(
    lo: int, lo_den: int, hi: int, hi_den: int, terms: int
) -> tuple[int, int] | None:
    """Enclose all normal binary64 products, in any multiplication order."""
    if lo * (1 << 401) < lo_den:
        return None
    # Each of at most terms - 1 multiplications introduces a relative
    # error at most 2⁻⁵³. All factors are in (0, 1], so every intermediate
    # product is normal if the smallest final product clears the guard.
    z = 1 << 53
    base = z ** (terms - 1)
    low = _outward(lo * (z - 1) ** (terms - 1), lo_den * base, up=False)
    high = _outward(hi * (z + 1) ** (terms - 1), hi_den * base, up=True)
    if low is None or high is None or low > high:
        return None
    return low, high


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
    bounds: list[tuple[int, int]] = []
    for lo_num, hi_num in zip(lower, upper, strict=True):
        interval = _rounded_interval(lo_num, a, hi_num, b, t)
        if interval is None:
            return None
        bounds.append(interval)
    return tuple(bounds)


def _interval_raw_bounds(
    pi: float, p: float, lo: int, hi: int
) -> tuple[float, float] | None:
    """Bound both scoring paths over every binary64 value in the interval."""
    vmin = math.inf
    vmax = -math.inf
    for start in range(lo, hi + 1, _CHUNK_SIZE):
        end = min(hi + 1, start + _CHUNK_SIZE)
        q = np.arange(start, end, dtype=np.uint64).view(np.float64)
        vector = _kernels.integrated_information(pi, p, q)
        scalar = np.fromiter(
            (pi * _scalar_log2_ratio(p, y) for y in q.tolist()), np.float64, len(q)
        )
        for scores in (vector, scalar):
            if not bool(np.all(np.isfinite(scores))):
                return None
            vmin = min(vmin, float(scores.min()))
            vmax = max(vmax, float(scores.max()))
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
    c_bounds = _interval_raw_bounds(pi, p, *interval[total])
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
        bounds = _interval_raw_bounds(pi, p, lo, hi)
        if bounds is None:
            return None
        a, b = bounds
        if not _passes_bounds(a, b, inv_k, eps, complete_lo, complete_best_hi):
            return None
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


def _exterior_products(
    f: NDArray[np.float64],
) -> tuple[dict[int, int], int] | None:
    """Map each broken-support product numerator to its largest cut count.

    All denominators divide one power of two. Choosing masks independently
    includes every legal partition. At a fixed product the greatest number
    of severed links gives the smallest positive normalized score. Keep the
    intact path separate even if a broken product happens to equal it.
    """
    width = f.shape[1]
    cuts = width.bit_length() - 1 - np.bitwise_count(np.arange(width, dtype=np.intp))
    scale = 1
    intact = 1
    intact_cuts = 0
    broken: dict[int, int] = {}
    budget = _MAX_EXTERIOR_TRANSITIONS
    for row in f:
        values, inverse = np.unique(row, return_inverse=True)
        budget -= (len(broken) + 1) * len(values)
        if budget < 0:
            return None
        largest = np.zeros(len(values), dtype=np.intp)
        np.maximum.at(largest, inverse, cuts)
        fractions = [float(x).as_integer_ratio() for x in values]
        den = max(d for _, d in fractions)
        scale *= den
        steps = [num * (den // d) for num, d in fractions]
        keep = int(inverse[-1])
        next_broken: dict[int, int] = {}
        for i, factor in enumerate(steps):
            count = int(largest[i])
            # _minimal_supports proved that exactly the masks retaining
            # every required source produce the intact value.
            if i != keep:
                product = intact * factor
                next_broken[product] = max(
                    next_broken.get(product, 0), intact_cuts + count
                )
            for num, prev in broken.items():
                product = num * factor
                next_broken[product] = max(next_broken.get(product, 0), prev + count)
            if len(next_broken) > _MAX_EXTERIOR_PRODUCTS:
                return None
        intact *= steps[keep]
        intact_cuts += int(largest[keep])
        broken = next_broken
    return broken, scale


def _exterior_is_separated(
    values: _kernels.MechanismFactors, first: int, eps: float
) -> bool:
    """Prove raw and normalized separation for every broken-support cut."""
    products = _exterior_products(values.factors)
    if products is None:
        return False
    numerators, scale = products
    p = float(values.probability)
    pi = float(values.selectivity)
    for num, k in numerators.items():
        if k < first:
            continue
        interval = _rounded_interval(num, scale, num, scale, values.n_targets)
        if interval is None:
            return False
        bounds = _interval_raw_bounds(pi, p, *interval)
        if bounds is None or bounds[0] <= eps or bounds[0] * (1.0 / k) <= eps:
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
    if not _exterior_is_separated(values, first, 10.0**-precision):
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
