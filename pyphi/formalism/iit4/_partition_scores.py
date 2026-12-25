"""Refine ambiguous IIT 4.0 partition comparisons at the likelihoods.

The inputs are the system's directional conditional tables, including any
background conditioning or causal marginalization. Their stored cells are
exact dyadic numbers. A uniform mean, a product and the ratio of two such
products are all rational. In particular the sign of the log ratio requires
no logarithm. Rounding a mean or a product before comparing it can lose
even that sign.

Only candidates near a decision boundary need this arithmetic. Keep the
means on the system's factor tables so tied states can share them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from decimal import localcontext
from fractions import Fraction
from functools import cached_property
from sys import float_info
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.core.tpm import _dyadic
from pyphi.direction import Direction

# Rounding in the likelihood reductions, products, logarithms and division
# by the cut weight can affect both ends of a comparison. This window only
# adds comparisons. It never declares two values equal.
GUARD = 1e-13
_DIGITS = (40, 100, 250, 625, 1600)
_AVERAGE = slice(None)
_MAX_SHARED_MEANS = 512

# When p/q is within sqrt(machine epsilon) of one, rounding p and q
# first can lose half the significand of the reported log ratio.
REPORT_GUARD = math.sqrt(math.ulp(1.0))


def _canonical_dyadic(num: int, shift: int) -> tuple[int, int]:
    """Return canonical ``(odd_num, shift)`` for ``num / 2**shift``, or ``(0, 0)``."""
    if num == 0:
        return 0, 0
    tz = (num & -num).bit_length() - 1
    return num >> tz, shift - tz


def _dyadic_from_float(value: float) -> tuple[int, int]:
    """Express a binary64 float as canonical ``(odd_num, shift)``."""
    if value == 0.0:
        return 0, 0
    n, d = value.as_integer_ratio()
    return _canonical_dyadic(n, d.bit_length() - 1)


def _float_list_to_ints(values: list[float]) -> list[int]:
    """Scale binary64 floats to exact Python integers with a common binary divisor."""
    ratios = [v.as_integer_ratio() for v in values]
    max_shift = max(d.bit_length() for _, d in ratios) - 1
    return [n << (max_shift - (d.bit_length() - 1)) for n, d in ratios]


def _log_bounds(value: Fraction, digits: int) -> tuple[Fraction, Fraction]:
    """Enclose ln(value) between adjacent decimals around rounded operations."""
    with localcontext() as ctx:
        ctx.prec = digits
        x = Decimal(value.numerator) / Decimal(value.denominator)
        return Fraction(x.next_minus().ln().next_minus()), Fraction(
            x.next_plus().ln().next_plus()
        )


@dataclass(frozen=True, slots=True)
class Loss:
    """A signed score s log(p/q) / log(base), with exact inputs.

    The base is 2 for raw φ and the product of the severed source
    cardinalities for normalized φ. For a fixed mechanism and direction
    the positive selectivity cancels from all comparisons.
    """

    ratio: Fraction
    selectivity: Fraction
    base: int = 2

    def raw_value(self) -> float:
        """Evaluate signed φ before normalizing by the partition capacity."""
        raw = Loss(self.ratio, self.selectivity)
        value = raw.value()
        if abs(value) < float_info.min and self.ratio != 1 and self.selectivity:
            # Rounding the ratio change first can lose the entire loss.
            return raw.difference(ZERO)
        return value

    def value(self) -> float:
        """Evaluate a raw loss without first rounding the probability ratio.

        Notes
        -----
        The logarithm of a ratio near one is taken from the exact change,
        log1p(p/q - 1). Below one half the change is close to -1, where its
        rounding would be magnified by up to q/p, and the logarithm of the
        ratio itself is accurate. A ratio outside the normal range is split.
        """
        p, q = self.ratio.numerator, self.ratio.denominator
        if p == q or not self.selectivity:
            return 0.0
        if q <= 2 * p < 4 * q:
            change = (p - q) / q
            return float(self.selectivity) * math.log1p(change) / math.log(self.base)
        try:
            ratio = p / q
        except OverflowError:
            ratio = 0.0
        log_ratio = (
            math.log2(ratio) if ratio >= float_info.min else math.log2(p) - math.log2(q)
        )
        return float(self.selectivity) * log_ratio / math.log2(self.base)

    def key(self, name: str) -> Loss:
        """Return the signed, clamped or negated comparison key for this rule."""
        p, q = self.ratio.numerator, self.ratio.denominator
        if not self.selectivity or p == q or (p < q and name != "SIGNED_NORMALIZED_PHI"):
            return ZERO
        if name in ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI"):
            return self
        base = self.base if "NORMALIZED" in name else 2
        ratio = 1 / self.ratio if name.startswith("NEGATIVE") else self.ratio
        return Loss(ratio, self.selectivity, base)

    def bounds(self, digits: int) -> tuple[Fraction, Fraction]:
        """Enclose the signed score, accounting for both logarithms."""
        if self.ratio == 1:
            return Fraction(0), Fraction(0)
        a, b = _log_bounds(self.ratio, digits)
        c, d = _log_bounds(Fraction(self.base), digits)
        return self.selectivity * a / (d if a > 0 else c), self.selectivity * b / (
            c if b > 0 else d
        )

    def compare(self, other: Loss) -> int:
        """Compare scores, proving common ties by rational identities."""
        if self is other:
            return 0
        a, b = self.ratio.numerator, self.ratio.denominator
        c, d = other.ratio.numerator, other.ratio.denominator
        same_scale = (
            self.selectivity is other.selectivity
            or self.selectivity == other.selectivity
        )
        # With equal normalization and selectivity the logarithm is monotone.
        if not self.selectivity:
            a = b
        if not other.selectivity:
            c = d
        if (
            a == b
            or c == d
            or (a < b) != (c < d)
            or (self.base == other.base and same_scale)
        ):
            left, right = a * d, b * c
            return (left > right) - (left < right)
        if self.base == other.base and a == c and b == d:
            return (1 if a > b else -1) * (
                (self.selectivity > other.selectivity)
                - (self.selectivity < other.selectivity)
            )
        # Compare (a/b)**m with (c/d)**n. Equal selectivities cancel
        # exactly, and binary cut capacities are integer logarithms.
        if self.base == other.base:
            m = n = 1
        elif self.base.bit_count() == other.base.bit_count() == 1:
            m, n = other.base.bit_length() - 1, self.base.bit_length() - 1
        else:
            return self._compare_bounds(other)
        if not same_scale:
            m *= self.selectivity.numerator * other.selectivity.denominator
            n *= other.selectivity.numerator * self.selectivity.denominator
        return self._compare_powers(other, a, b, c, d, m, n)

    def _compare_powers(
        self, other: Loss, a: int, b: int, c: int, d: int, m: int, n: int
    ) -> int:
        """Compare (a/b)ᵐ and (c/d)ⁿ after cancelling common logarithms."""
        # For positive a != b, integrate 1/x between the endpoints:
        # (a - b)/a < ln(a/b) < (a - b)/b, including when a < b.
        # Near one these cheap rational bounds usually separate the losses
        # before either cross power is formed. Overlap proves nothing.
        x, y = m * (a - b), n * (c - d)
        if x * c <= y * b:
            return -1
        if x * d >= y * a:
            return 1
        common = math.gcd(m, n)
        m //= common
        n //= common
        if max(m, n) <= 512:
            left = a**m * d**n
            right = c**n * b**m
            return (left > right) - (left < right)
        return self._compare_bounds(other)

    def _compare_bounds(self, other: Loss) -> int:
        """Separate general weighted logarithms with increasing precision."""
        for digits in _DIGITS:
            low, high = self.bounds(digits)
            other_low, other_high = other.bounds(digits)
            if high < other_low:
                return -1
            if low > other_high:
                return 1
            if digits == 40 and self._same_powers(other):
                return 0
        raise ArithmeticError("Could not separate two IIT 4.0 partition scores")

    def difference(self, other: Loss) -> float:
        """Compute a gap even when both scores round to the same float."""
        if self.compare(other) == 0:
            return 0.0
        for digits in _DIGITS:
            low, high = self.bounds(digits)
            a, b = other.bounds(digits)
            result = float(low - b)
            if result == float(high - a):
                if not result:
                    raise FloatingPointError(
                        "A nonzero IIT 4.0 partition score difference rounded to zero"
                    )
                return result
        raise ArithmeticError("Could not resolve an IIT 4.0 partition margin")

    def _same_powers(self, other: Loss) -> bool:
        """Recognize proportional powers, including mixed alphabet capacities."""
        # The two likelihood ratios may be rational powers of their
        # respective capacities. Guess one exponent, then prove both
        # identities using only integers. The multipliers can differ.
        power = Fraction(
            Loss(self.ratio, Fraction(1), self.base).value()
        ).limit_denominator(1024)
        other_power = power * self.selectivity / other.selectivity
        if all(
            max(abs(p.numerator), p.denominator) <= 1024
            and x.ratio**p.denominator == Fraction(x.base) ** p.numerator
            for x, p in ((self, power), (other, other_power))
        ):
            return True
        scale = Fraction(math.log(self.base) / math.log(other.base)).limit_denominator(
            1024
        )
        if (
            scale.numerator > 1024
            or self.base**scale.denominator != other.base**scale.numerator
        ):
            return False
        relative = self.selectivity / (other.selectivity * scale)

        # Equal rational powers in lowest terms require at least this many
        # bits in a nontrivial numerator or denominator.
        def bits(x: Fraction) -> int:
            return max(x.numerator.bit_length(), x.denominator.bit_length())

        if relative.numerator > bits(other.ratio) or relative.denominator > bits(
            self.ratio
        ):
            return False
        return self.ratio**relative.numerator == other.ratio**relative.denominator


ZERO = Loss(Fraction(1), Fraction(1))


def background_counts(
    system: Any, unit: int, inputs: tuple[int, ...]
) -> tuple[NDArray[np.object_], int] | None:
    """Reconstruct a causally marginalized factor before rounding Eq. 4.

    Observations in disconnected components cancel. The contraction keeps
    only the receiver's exterior inputs, even on a large sparse substrate.
    """
    from pyphi.core import repertoire_algebra as ra

    if (
        not system.external_indices
        or ra._background_conditioning(system) != "CAUSAL_MARGINALIZATION"
    ):
        return None
    tpm = system.substrate.factored_tpm
    parents = tpm.parents(unit)
    keep = tuple(i for i in parents if i not in system.unit_indices)
    if not keep or tuple(i for i in parents if i not in keep) != inputs:
        return None
    outputs = _dyadic.connected_outputs(
        (tpm.parents(i) for i in range(tpm.n_units)), keep
    )
    factors = [
        (tpm.parents(i), tpm.compact_factor(i)[..., system.state[i]]) for i in outputs
    ]
    labels = sorted({i for axes, _ in factors for i in axes})
    sizes = tuple(tpm.alphabet_sizes[i] for i in labels)
    if all(k == 2 for k in sizes):
        result = _dyadic.sum_product(factors, keep)
        if result is None:
            return None
        weights = result[0]
    elif _dyadic.fits(sizes, 1):
        weights = np.ones(sizes, dtype=object)
        for axes, factor in factors:
            shape = tuple(
                k if i in axes else 1 for i, k in zip(labels, sizes, strict=True)
            )
            weights *= _dyadic.integers(factor)[0].reshape(shape)
        weights = weights.sum(
            axis=tuple(j for j, i in enumerate(labels) if i not in keep)
        )
    else:
        return None
    forward, scale = _dyadic.integers(tpm.compact_factor(unit)[..., system.state[unit]])
    shape = tuple(tpm.alphabet_sizes[i] if i in keep else 1 for i in parents)
    axes = tuple(j for j, i in enumerate(parents) if i in keep)
    counts = np.asarray((forward * weights.reshape(shape)).sum(axis=axes), dtype=object)
    return counts, scale * int(weights.sum())


class DirectionLaw:
    """Exact per-target likelihoods for one specified cause or effect."""

    def __init__(
        self,
        system: Any,
        direction: Direction,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        state: tuple[int, ...],
        selectivity: float | None,
    ) -> None:
        from . import _kernels

        tables = _kernels.factor_tables(system)
        self.tables = tables
        cause = direction == Direction.CAUSE
        self.cause = cause
        self.sources, self.targets = (
            (purview, mechanism) if cause else (mechanism, purview)
        )
        specified = dict(zip(purview, state, strict=True))
        self.fixed = specified if cause else tables._state_map
        laws: dict[int, tuple[NDArray[np.float64], tuple[int, ...]]] = {}
        if cause:
            c_inputs = tables.cause_inputs
            c_counts = tables.cause_counts
            full_sys = tables._full_system
            for unit in self.targets:
                inputs = c_inputs[unit]
                laws[unit] = (tables.cause_likelihood(unit), inputs)
                if not full_sys and unit not in c_counts:
                    c_counts[unit] = background_counts(system, unit, inputs)
        else:
            e_inputs = tables.effect_inputs
            e_tables = tables._effect
            for unit in self.targets:
                laws[unit] = (e_tables[unit][..., specified[unit]], e_inputs[unit])
        self.laws = laws
        self.given = selectivity
        self.specified = specified
        self.means: dict[tuple[int, int | None, tuple[int | slice, ...]], Fraction] = {}
        self._dyadic_local: dict[
            tuple[int, int | None, tuple[int | slice, ...]], tuple[int, int]
        ] = {}

    def _mean_dyadic(
        self, unit: int, kept: tuple[int, ...] | frozenset[int]
    ) -> tuple[int, int] | None:
        """Exact canonical dyadic ``(odd_num, shift)`` mean, or ``None``."""
        raw, inputs = self.laws[unit]
        fixed = self.fixed
        index = tuple(fixed[i] if i in kept else _AVERAGE for i in inputs)
        key = (unit, None if self.cause else self.specified[unit], index)
        shared = self.tables._dyadic_means
        cached = shared.get(key)
        if cached is not None:
            return cached
        local = self._dyadic_local
        cached = local.get(key)
        if cached is not None:
            return cached
        if self.cause and (
            self.tables.cause_counts.get(unit) is not None
            or unit in self.tables.cause_tails
        ):
            return None
        cells = raw[index]
        if not isinstance(cells, np.ndarray) or cells.ndim == 0:
            val = _dyadic_from_float(float(cells))
        else:
            sz = cells.size
            if sz == 1:
                val = _dyadic_from_float(float(cells.item()))
            elif sz & (sz - 1) != 0:
                return None
            else:
                total = 0
                max_shift = 0
                for f in cells.ravel().tolist():
                    if f == 0.0:
                        continue
                    n, d = f.as_integer_ratio()
                    sh = d.bit_length() - 1
                    if sh > max_shift:
                        total <<= sh - max_shift
                        max_shift = sh
                    elif sh < max_shift:
                        n <<= max_shift - sh
                    total += n
                val = _canonical_dyadic(total, max_shift + (sz.bit_length() - 1))
        if len(shared) < _MAX_SHARED_MEANS:
            shared[key] = val
        else:
            local[key] = val
        return val

    @cached_property
    def _intact_dyadic(self) -> tuple[int, int] | None:
        """Return the exact product of intact means if they are all dyadic."""
        num, shift = 1, 0
        for target in self.targets:
            mean = self._mean_dyadic(target, self.sources)
            if mean is None:
                return None
            num *= mean[0]
            shift += mean[1]
        return num, shift

    def mean(self, unit: int, kept: tuple[int, ...]) -> Fraction:
        """Average each omitted input independently, before any rounding."""
        raw, inputs = self.laws[unit]
        index = tuple(self.fixed[i] if i in kept else _AVERAGE for i in inputs)
        key = unit, None if self.cause else self.specified[unit], index
        shared = self.tables.exact_means
        if key in shared:
            return shared[key]
        # Bound storage across states. Further means live only as long as
        # this comparison and can still be reused across its partitions.
        means = shared if len(shared) < _MAX_SHARED_MEANS else self.means
        if key not in means:
            cells = np.asarray(raw[index])
            exact = self.tables.cause_counts.get(unit) if self.cause else None
            if exact is not None:
                counts, scale = exact
                value = Fraction(int(np.sum(counts[index])), scale * cells.size)
            elif self.cause and unit in self.tables.cause_tails:
                m, e = self.tables.cause_tails[unit]
                total = sum(
                    Fraction(float(x)) * Fraction(2) ** int(y)
                    for x, y in zip(np.ravel(m[index]), np.ravel(e[index]), strict=True)
                )
                value = Fraction(total) / cells.size
            elif cells.size == 1:
                value = Fraction(float(cells.item()))
            else:
                counts, scale = _dyadic.integers(cells)
                value = Fraction(int(counts.sum()), scale * cells.size)
            means[key] = value
        return means[key]

    @cached_property
    def intact(self) -> Fraction:
        """Forward probability with all source connections intact."""
        return math.prod(
            (self.mean(i, self.sources) for i in self.targets), start=Fraction(1)
        )

    @cached_property
    def selectivity(self) -> Fraction:
        """Common mechanism multiplier, or exact system selectivity."""
        if self.given is not None:
            return Fraction(float(self.given))
        if not self.cause:
            return self.intact
        if not self.intact:
            return Fraction(0)
        # The cause posterior normalizes over every previous system state.
        # Limit the memory of the integer product to one slice at a time.
        sizes = tuple(self.tables.alphabet_sizes[i] for i in self.sources)
        factors = []
        scale = 1
        for unit, (raw, inputs) in self.laws.items():
            exact = self.tables.cause_counts.get(unit)
            if exact is not None:
                counts, den = exact
            elif unit in self.tables.cause_tails:
                m, e = self.tables.cause_tails[unit]
                counts, den = _dyadic.integers(m)
                shift = min(0, int(e.min()))
                counts = counts << (e.astype(object) - shift)
                den <<= -shift
            else:
                counts, den = _dyadic.integers(raw)
            shape = tuple(
                k if i in inputs else 1 for k, i in zip(sizes, self.sources, strict=True)
            )
            factors.append(counts.reshape(shape))
            scale *= den
        total = 0
        iterator = np.nditer(
            [np.broadcast_to(f, sizes) for f in factors],
            flags=["refs_ok", "external_loop", "buffered"],
            buffersize=4096,
        )
        for block in iterator:
            cells = (block,) if len(factors) == 1 else block
            total += int(np.sum(math.prod(cells)))
        return self.intact * scale / total

    def _binary_count_rows(self) -> list[list[int]]:
        """Return integer likelihood rows indexed by retained mask."""
        n_src = len(self.sources)
        src_pos = {u: idx for idx, u in enumerate(self.sources)}
        n_masks = 1 << n_src
        masks = np.arange(n_masks, dtype=np.intp)
        rows: list[list[int]] = []
        for target, (raw, inputs) in self.laws.items():
            exact = self.tables.cause_counts.get(target) if self.cause else None
            omitted = tuple(i for i, u in enumerate(inputs) if u not in src_pos)
            kept_inputs = [u for u in inputs if u in src_pos]
            if exact is not None:
                counts = exact[0]
                row_arr = (
                    np.asarray(counts.sum(axis=omitted), dtype=object)
                    if omitted
                    else counts
                )
                vals = [int(x) for x in row_arr.ravel(order="C")]
            elif omitted:
                counts, _ = _dyadic.integers(raw)
                row_arr = np.asarray(counts.sum(axis=omitted), dtype=object)
                vals = [int(x) for x in row_arr.ravel(order="C")]
            else:
                vals = _float_list_to_ints(raw.ravel(order="C").tolist())
            d = len(kept_inputs)
            fixed = self.fixed
            for ax in range(d - 1, -1, -1):
                fixed_bit = fixed[kept_inputs[ax]]
                step = 1 << (d - 1 - ax)
                new_vals: list[int] = []
                append = new_vals.append
                for base in range(0, len(vals), step << 1):
                    for off in range(step):
                        append(vals[base + off] + vals[base + step + off])
                    kbase = base + (step if fixed_bit else 0)
                    for off in range(step):
                        append(vals[kbase + off] << 1)
                vals = new_vals
            if d == 0:
                rows.append([vals[0]] * n_masks)
            else:
                index = np.zeros(n_masks, dtype=np.intp)
                for ax, u in enumerate(kept_inputs):
                    index |= ((masks >> src_pos[u]) & 1) << (d - 1 - ax)
                rows.append([vals[i] for i in index.tolist()])
        return rows

    @cached_property
    def binary_counts(self) -> NDArray[np.object_]:
        """Integer likelihoods by retained mask, with one divisor per target.

        Each uniform binary mean doubles a common denominator, including
        the cells where the source was retained. Sum unconstrained inputs
        first. Their common divisor cancels in every likelihood ratio.
        """
        return np.asarray(self._binary_count_rows(), dtype=object)

    def _dyadic_loss_for_kept(
        self,
        kept_per_target: list[tuple[int, ...]],
        base: int,
    ) -> Loss | None:
        """Evaluate a partition loss in canonical dyadic arithmetic, or ``None``."""
        intact = self._intact_dyadic
        if intact is None:
            return None
        p_num, p_shift = intact
        if p_num == 0:
            return ZERO
        q_num = 1
        q_shift = 0
        for target, kept in zip(self.targets, kept_per_target, strict=True):
            dm = self._mean_dyadic(target, kept)
            if dm is None:
                return None
            dn, ds = dm
            if dn == 0:
                q_num = 0
                break
            q_num *= dn
            q_shift += ds
        if q_num == p_num and q_shift == p_shift:
            return ZERO
        dshift = q_shift - p_shift
        ratio = (
            Fraction(p_num << dshift, q_num)
            if dshift >= 0
            else Fraction(p_num, q_num << (-dshift))
        )
        return Loss(ratio, self.selectivity, max(2, base))

    def _score(self, inputs: Iterable[tuple[int, ...]]) -> Loss:
        """Evaluate the same cut law for retained masks and removed edges.

        Every severed source contributes its alphabet size to the capacity.
        A target with no severed inputs has the same intact and cut means.
        """
        if self.given == 0:
            return ZERO
        kept_per_target = list(inputs)
        base = 1
        active = False
        sizes = self.tables.alphabet_sizes
        for target, kept in zip(self.targets, kept_per_target, strict=True):
            if len(kept) == len(self.sources):
                continue
            parents = self.laws[target][1]
            for source in self.sources:
                if source not in kept:
                    base *= sizes[source]
                    if source in parents:
                        active = True
        if not active:
            return ZERO
        fast = self._dyadic_loss_for_kept(kept_per_target, base)
        if fast is not None:
            return fast
        if not self.intact:
            return ZERO
        # Background conditioning and nonbinary alphabets may need general
        # rational means. Reduce the product only once.
        p, q = self.intact.as_integer_ratio()
        for target, kept in zip(self.targets, kept_per_target, strict=True):
            mean = self.mean(target, kept)
            p *= mean.denominator
            q *= mean.numerator
        if p == q:
            return ZERO
        return Loss(Fraction(p, q), self.selectivity, max(2, base))

    def retained(self, masks: NDArray[np.integer]) -> Loss:
        """Score a mechanism cut directly from the retained source masks."""
        return self._score(
            tuple(s for bit, s in enumerate(self.sources) if mask & (1 << bit))
            for mask in masks.tolist()
        )

    def loss(
        self, removed: frozenset[tuple[int, int]], *, reverse: bool = False
    ) -> Loss:
        """Compute a signed loss from the actual connections removed."""
        return self._score(
            tuple(
                source
                for source in self.sources
                if ((target, source) if reverse else (source, target)) not in removed
            )
            for target in self.targets
        )


def _binary_ratios(
    counts: list[list[int]], retained: NDArray[np.integer]
) -> tuple[list[Fraction | None], NDArray[np.intp]]:
    """Compute each ratio once per multiset of exact target likelihoods.

    The intact and cut products have the same denominator. A missing
    ratio represents zero loss, including an impossible intact event.
    """
    n_targets = len(counts)
    ids: dict[int, int] = {}
    table = np.array(
        [[ids.setdefault(c, len(ids)) for c in row] for row in counts],
        dtype=np.intp,
    )
    radix = n_targets + 1
    if len(ids) < 64 and radix ** len(ids) <= 1 << 64:
        # The multiplicity of each count is one digit. The bound
        # keeps the representation injective in unsigned 64 bits.
        codes = np.array([radix**i for i in range(len(ids))], dtype=np.uint64)
        tags = codes[table[0, retained[:, 0]]]
        for t in range(1, n_targets):
            tags += codes[table[t, retained[:, t]]]
    else:
        indices = np.ascontiguousarray(table[np.arange(n_targets), retained])
        indices.sort(axis=1)
        tags = indices.view(np.dtype((np.void, indices.strides[0]))).ravel()
    _, first, inverse = np.unique(tags, return_index=True, return_inverse=True)
    p = math.prod(row[-1] for row in counts)
    values: list[Fraction | None] = []
    for masks in retained[first].tolist():
        q = math.prod(row[mask] for row, mask in zip(counts, masks, strict=True))
        values.append(None if not p or p == q else Fraction(p, q))
    return values, inverse


class Replay:
    """Recompute a fixed-state partition from its unaveraged unit tables."""

    def __init__(
        self,
        system: Any,
        states: dict[Direction, tuple[int, ...]],
        *,
        pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        selectivity: float | None = None,
    ) -> None:
        self.system = system
        self.states = states
        self.pair = pair
        self.selectivity = selectivity

    @cached_property
    def laws(self) -> tuple[DirectionLaw, ...]:
        """Build likelihood caches only when a comparison needs refinement."""
        m, z = self.pair or (self.system.unit_indices, self.system.unit_indices)
        return tuple(
            DirectionLaw(self.system, d, m, z, state, self.selectivity)
            for d, state in self.states.items()
        )

    def __call__(self, partition: Any) -> Loss:
        return self.edges(partition.removed_edges())

    def edges(self, removed: frozenset[tuple[int, int]]) -> Loss:
        """Take the lesser signed loss across requested directions."""
        best = None
        for law in self.laws:
            loss = law.loss(removed, reverse=self.pair is not None and law.cause)
            if best is None:
                best = loss
                continue
            if loss.compare(best) < 0:
                best = loss
        assert best is not None
        return best

    def binary_losses(
        self, severed: NDArray[np.integer]
    ) -> tuple[list[Loss], NDArray[np.intp]]:
        """Share the comparison across equal integer products and cut weights.

        For a crowded binary system each direction has a single common
        denominator. Deduplicate rows by the commutative multiset of target
        counts before computing big-integer products or rational reductions,
        preserving the original row order.
        """
        n_targets = severed.shape[1]
        retained = ((1 << n_targets) - 1) ^ severed
        weights = np.bitwise_count(severed).sum(axis=1, dtype=np.intp)
        # Each direction adds a digit to the group index. At most two
        # directions, 4096 rows and 14**2 severed links fit in int64.
        groups = weights.astype(np.int64)
        previous = None
        ratios: list[tuple[list[Fraction | None], NDArray[np.intp]]] = []
        for law in self.laws:
            counts = law._binary_count_rows()
            if counts == previous:
                # Equal count tables give the same likelihood ratio for
                # every cut, even if the two selectivities differ.
                ratios.append(ratios[-1])
                continue
            previous = counts
            values, inverse = _binary_ratios(counts, retained)
            groups *= len(values)
            groups += inverse
            ratios.append((values, inverse))

        _, rows, inverse = np.unique(groups, return_index=True, return_inverse=True)
        bases = [1 << w for w in weights[rows].tolist()]
        losses: list[Loss] = []
        for law, (values, indices) in zip(self.laws, ratios, strict=True):
            scale = law.selectivity
            for i, j in enumerate(indices[rows].tolist()):
                ratio = values[j]
                loss = ZERO if ratio is None else Loss(ratio, scale, bases[i])
                if i == len(losses):
                    losses.append(loss)
                elif loss.compare(losses[i]) < 0:
                    losses[i] = loss
        return losses, inverse

    def gap(self, winner: Any, rival: Any, name: str, a: float, b: float) -> float:
        """Refine a close difference after both candidate signs are known."""
        if (a == b == 0.0) or abs(b - a) > GUARD * max(1, abs(a)):
            return b - a
        return (
            self(rival.partition).key(name).difference(self(winner.partition).key(name))
        )

    def margin(self, winner: Any, others: Iterable[Any]) -> float | None:
        """Measure the distance to the nearest normalized loss, including ties."""
        from . import _kernels

        return _kernels.partition_margin(
            0.0,
            (
                self.gap(
                    winner,
                    other,
                    "NORMALIZED_PHI",
                    float(winner.normalized_phi),
                    float(other.normalized_phi),
                )
                for other in others
            ),
        )


@dataclass(slots=True)
class GroupedReplay:
    """Exact losses indexed by a sorted subset of system partition rows."""

    rows: NDArray[np.intp]
    losses: list[Loss]
    inverse: NDArray[np.intp]
    fallback: Callable[[int], Loss]

    def __call__(self, row: int) -> Loss:
        index = int(self.rows.searchsorted(row))
        if index < len(self.rows) and self.rows[index] == row:
            return self.losses[self.inverse[index]]
        return self.fallback(row)

    def peer(self, row: int) -> int | None:
        """Find another cut with the same exact products and cut weight."""
        i = int(self.rows.searchsorted(row))
        if i == len(self.rows) or self.rows[i] != row:
            return None
        peers = np.flatnonzero(self.inverse == self.inverse[i])
        if len(peers) < 2:
            return None
        return int(self.rows[peers[1] if peers[0] == i else peers[0]])


def _groups(
    rows: NDArray[np.intp], replay: Callable[[int], Loss]
) -> tuple[list[Loss], NDArray[np.intp]]:
    """Group repeated score objects without hashing their large fractions."""
    if isinstance(replay, GroupedReplay):
        if np.array_equal(rows, replay.rows):
            return replay.losses, replay.inverse
        positions = np.searchsorted(replay.rows, rows)
        if np.all(positions < len(replay.rows)) and np.array_equal(
            replay.rows[positions], rows
        ):
            # The runner-up and secondary rules see subsets of the same
            # rows. Remap groups, retaining the original candidate order.
            groups, inverse = np.unique(replay.inverse[positions], return_inverse=True)
            return [replay.losses[i] for i in groups], inverse
    indices = {}
    unique = []
    inverse = []
    for row in rows:
        loss = replay(int(row))
        k = indices.setdefault(id(loss), len(unique))
        if k == len(unique):
            unique.append(loss)
        inverse.append(k)
    return unique, np.asarray(inverse, dtype=np.intp)


def refine_minimum(
    rows: NDArray[np.intp],
    keys: NDArray[np.float64],
    name: str,
    replay: Callable[[int], Loss],
    *,
    guard: float = GUARD,
) -> NDArray[np.intp]:
    """Compare close rows by their underlying losses, preserving sweep order."""
    least = float(keys.min())
    window = max(guard, GUARD) * max(1.0, abs(least))
    possible = np.flatnonzero(keys <= least + window)
    if len(possible) <= 1:
        return rows[possible]
    candidates = rows[possible]
    losses, inverse = _groups(candidates, replay)
    best = None
    ties = []
    for i, loss in enumerate(losses):
        score = loss.key(name)
        order = -1 if best is None else score.compare(best)
        if order < 0:
            best = score
            ties = [i]
        elif order == 0:
            ties.append(i)
    if len(losses) == len(candidates) and not isinstance(replay, GroupedReplay):
        return candidates[ties]
    selected = np.zeros(len(losses), dtype=bool)
    selected[ties] = True
    return candidates[selected[inverse]]


def runner_row(
    values: NDArray[np.float64],
    winner: int,
    name: str,
    replay: Callable[[int], Loss],
    lex_key: Callable[[int], bytes],
) -> int | None:
    """Find the smallest strictly higher score, then break ties lexically."""
    value = float(values[winner])
    guard = GUARD * max(1, abs(value))
    eligible = values > value + guard
    close = np.flatnonzero(np.abs(values - value) <= guard)
    if len(close) > 1:
        selected = replay(winner).key(name)
        losses, inverse = _groups(close, replay)
        greater = np.array([loss.key(name).compare(selected) > 0 for loss in losses])
        eligible[close] = greater[inverse]
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return None
    tied = refine_minimum(rows, values[rows], name, replay)
    return min(map(int, tied), key=lex_key) if len(tied) > 1 else int(tied[0])


def runner_up(winner: Any, candidates: list[Any], strategy: Any, replay: Replay) -> Any:
    """Return the strict runner-up of a scalar or sharded system sweep."""
    from pyphi.models.explanation import RunnerUp
    from pyphi.models.explanation import sia_runner_up_key
    from pyphi.models.explanation import sia_runner_up_strategy

    name = sia_runner_up_strategy(strategy)
    key, normalized = sia_runner_up_key(strategy)
    rows = [winner, *(c for c in candidates if c is not winner)]
    values = np.asarray([key(c) for c in rows], dtype=float)
    i = runner_row(
        values,
        0,
        name,
        lambda j: replay(rows[j].partition),
        lambda j: rows[j].partition.lex_key(),
    )
    if i is None:
        return None
    rival = rows[i]
    return RunnerUp(
        partition=rival.partition,
        phi=rival.phi,
        normalized_phi=rival.normalized_phi if normalized else None,
        gap=replay.gap(winner, rival, name, float(values[0]), float(values[i])),
    )
