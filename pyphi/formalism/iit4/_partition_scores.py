"""Exact comparison of partitions whose φ values are too close for floating point.

The partition searches compare floating-point values of φ. When two values
nearly agree, or one is near zero, rounding could decide which partition wins,
whether there is a tie, or whether φ is zero. This module recomputes such
values from the stored transition probabilities as rational numbers.

A stored probability is an exact fraction whose denominator is a power of two
(a *dyadic* number). A uniform mean of such numbers, a product of means, and
the ratio of an intact to a partitioned probability are therefore rational too.
The sign of the logarithm of that ratio needs no logarithm. Two values of φ with the same
normalization and selectivity are compared through their ratios, and many
others through integer powers of the ratios. In the remaining cases the
logarithms are bounded at increasing precision until the values separate or
are proved equal; an :exc:`ArithmeticError` is raised if neither happens.

With causal marginalization, the average over the background (Albantakis et
al. 2023, Eq. 4) is also recomputed exactly, unless its sums would be too
large. The stored average is then used.

Only partitions near a decision boundary need this arithmetic. The means are
kept with the system's factor tables, so tied states can share them.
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
# Fixed partition tie tolerances for nonzero IIT 4.0 partition scores.
# Absorbs IEEE-754 binary64 decimal representation differences in both
# strong connections (relative to the score) and weak connections (where
# probability storage noise shifts log2(p/q) additively by ~eps_mach/ln2,
# scaling with selectivity, capped at WEAK_REL_CAP of |min| so tiny
# genuinely distinct losses like 1e-13 couplings stay separated), while
# staying well inside GUARD and keeping exact zero strictly separated from
# every positive or negative loss.
REL_TIE_TOL = 1e-14
_REL_TIE_FRAC = Fraction(1, 10**14)
LOG_TIE_TOL = 5e-16
_LOG_TIE_FRAC = Fraction(5, 10**16)
WEAK_REL_CAP = 1e-6
_WEAK_REL_CAP_FRAC = Fraction(1, 10**6)
_DIGITS = (40, 100, 250, 625, 1600)
_AVERAGE = slice(None)
_MAX_SHARED_MEANS = 512

# When p/q is within sqrt(machine epsilon) of one, rounding p and q
# first can lose half the significand of the reported log ratio.
REPORT_GUARD = math.sqrt(math.ulp(1.0))


def float_ties_minimum(
    value: float, minimum: float, *, selectivity: float = 0.0
) -> bool:
    """Whether ``value`` ties exact ``minimum`` under partition tolerances.

    Exact zero never ties any nonzero value, and opposite signs never tie.
    """
    if value == minimum:
        return True
    if minimum == 0.0 or value == 0.0 or (minimum < 0.0) != (value < 0.0):
        return False
    if not (math.isfinite(value) and math.isfinite(minimum)):
        return False
    abm = abs(minimum)
    tol = max(REL_TIE_TOL * abm, min(LOG_TIE_TOL * selectivity, WEAK_REL_CAP * abm))
    return value - minimum <= tol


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
    """The signed φ of a partition, normalized or not, held as exact numbers.

    Its value is ``selectivity · log(ratio) / log(base)``.

    Attributes
    ----------
    ratio : fractions.Fraction
        The intact probability divided by the partitioned probability.
    selectivity : fractions.Fraction
        The factor that multiplies the logarithm. It cancels from a comparison
        when it is the same for both partitions, as for one mechanism and
        direction.
    base : int
        2 for φ itself. For normalized φ, the product over severed connections of
        the number of states of the unit at the earlier end.
    """

    ratio: Fraction
    selectivity: Fraction
    base: int = 2

    def raw_value(self) -> float:
        """Return signed φ without the normalization, as a float."""
        raw = Loss(self.ratio, self.selectivity)
        value = raw.value()
        if abs(value) < float_info.min and self.ratio != 1 and self.selectivity:
            # Rounding the ratio change first can lose the entire loss.
            return raw.difference(ZERO)
        return value

    def value(self) -> float:
        """Return the signed value as a float, without first rounding the ratio.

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
        """Return the value that the tie-resolution criterion ``name`` compares.

        A negative value counts as zero, except under ``"SIGNED_NORMALIZED_PHI"``. The
        criteria that begin with ``NEGATIVE`` change the sign.
        """
        p, q = self.ratio.numerator, self.ratio.denominator
        if not self.selectivity or p == q or (p < q and name != "SIGNED_NORMALIZED_PHI"):
            return ZERO
        if name in ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI"):
            return self
        base = self.base if "NORMALIZED" in name else 2
        ratio = 1 / self.ratio if name.startswith("NEGATIVE") else self.ratio
        return Loss(ratio, self.selectivity, base)

    def bounds(self, digits: int) -> tuple[Fraction, Fraction]:
        """Return lower and upper bounds, from logarithms of ``digits`` digits."""
        if self.ratio == 1:
            return Fraction(0), Fraction(0)
        a, b = _log_bounds(self.ratio, digits)
        c, d = _log_bounds(Fraction(self.base), digits)
        return self.selectivity * a / (d if a > 0 else c), self.selectivity * b / (
            c if b > 0 else d
        )

    def compare(self, other: Loss) -> int:
        """Return −1, 0 or 1 as this value is below, equal to or above ``other``.

        Zero is returned only for values proved equal.

        Raises
        ------
        ArithmeticError
            If the values can be neither separated nor proved equal.
        """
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
        """Compare two values by bounds on their logarithms, at increasing precision."""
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
        """Return this value minus ``other``, even when both round to the same float.

        Raises
        ------
        ArithmeticError
            If the difference cannot be determined to the precision of a float.
        FloatingPointError
            If a nonzero difference rounds to zero.
        """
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
        """Whether two values are proved equal by integer powers of their ratios.

        ``False`` means only that no such proof was found.
        """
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

    def _scaled_ceiling(self, frac: Fraction) -> Loss:
        if not self.selectivity or self.ratio == 1:
            return ZERO
        scale = 1 + frac if self.ratio.numerator > self.ratio.denominator else 1 - frac
        return Loss(self.ratio, self.selectivity * scale, self.base)

    def tie_ceiling(self) -> Loss:
        """Upper bound of the relative tie band above this minimum score."""
        return self._scaled_ceiling(_REL_TIE_FRAC)

    def _within_log_floor(self, minimum: Loss, floor: Fraction) -> bool:
        """Whether ``self - minimum <= floor`` using enclosed logarithms."""
        for digits in _DIGITS:
            lo1, hi1 = self.bounds(digits)
            lo0, hi0 = minimum.bounds(digits)
            if hi1 - lo0 <= floor:
                return True
            if lo1 - hi0 > floor:
                return False
        # Indistinguishable from the exact boundary to 1,600 decimal digits.
        return True

    def ties_minimum(
        self,
        minimum: Loss,
        *,
        ceiling: Loss | None = None,
        selectivity_floor: Fraction | None = None,
    ) -> bool:
        """Whether this score ties exact ``minimum`` under partition tolerances.

        Two nonzero same-sign scores tie when ``self - minimum`` lies within
        ``max(REL_TIE_TOL * |min|, min(LOG_TIE_TOL * s, WEAK_REL_CAP * |min|))``.
        Exact zero never ties a nonzero score, and opposite signs never tie.
        """
        if self is minimum:
            return True
        a, b = self.ratio.numerator, self.ratio.denominator
        c, d = minimum.ratio.numerator, minimum.ratio.denominator
        self_zero = not self.selectivity or a == b
        min_zero = not minimum.selectivity or c == d
        if min_zero or self_zero or (a < b) != (c < d):
            return min_zero and self_zero
        if self.compare(minimum) <= 0:
            return True
        sel = minimum.selectivity if selectivity_floor is None else selectivity_floor
        # Fast float screen well away from the tie boundary.
        bv = minimum.value()
        cv = self.value()
        abv = abs(bv)
        tol_f = max(REL_TIE_TOL * abv, min(LOG_TIE_TOL * float(sel), WEAK_REL_CAP * abv))
        if (
            1e-290 <= tol_f <= 1e290
            and 1e-290 <= abv <= 1e290
            and 1e-290 <= abs(cv) <= 1e290
        ):
            diff = cv - bv
            if diff <= 0.25 * tol_f:
                return True
            if diff >= 1.75 * tol_f:
                return False
        bound = minimum.tie_ceiling() if ceiling is None else ceiling
        return self.compare(bound) <= 0 or (
            self.compare(minimum._scaled_ceiling(_WEAK_REL_CAP_FRAC)) <= 0
            and self._within_log_floor(minimum, _LOG_TIE_FRAC * sel)
        )


ZERO = Loss(Fraction(1), Fraction(1))


def background_counts(
    system: Any, unit: int, inputs: tuple[int, ...]
) -> tuple[NDArray[np.object_], int] | None:
    """Recompute a unit's cause probabilities, averaged over the background, exactly.

    Units that are not connected to the background inputs of ``unit`` cancel, so
    the sums stay small on a large sparse substrate.

    Returns
    -------
    tuple or None
        The probability of the unit's current state given each state of
        ``inputs`` (Albantakis et al. 2023, Eq. 4), as integers, and their common
        denominator. ``None`` if the unit has no inputs from a causally
        marginalized background, or if the sums would be too large.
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
    """The exact probabilities of each target for one specified cause or effect state.

    The *targets* are the units at the later end of the connections: the purview
    for effects, the mechanism for causes. The *sources* are the units at the
    earlier end.
    """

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
        """Return a target's exact probability when only the inputs ``kept`` are fixed.

        Its other inputs are averaged uniformly.
        """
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
        """The forward probability with every connection intact."""
        return math.prod(
            (self.mean(i, self.sources) for i in self.targets), start=Fraction(1)
        )

    @cached_property
    def selectivity(self) -> Fraction:
        """The factor that multiplies the logarithm in φ.

        It is given for a mechanism. For a system it is computed exactly: the intact
        probability for effects, and the posterior probability of the specified cause
        state for causes.
        """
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
        """Return :attr:`binary_counts` as one list of integers per target."""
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
        """Each target's probability for every set of retained sources, as integers.

        All inputs must be binary. Entry ``[t, mask]`` is the probability of target
        t's state when it keeps the sources in ``mask`` and the others are averaged,
        times a divisor common to the row. The divisor cancels from every ratio of
        intact to partitioned probability.
        """
        return np.asarray(self._binary_count_rows(), dtype=object)

    def _dyadic_loss_for_kept(
        self,
        kept_per_target: list[tuple[int, ...]],
        base: int,
    ) -> Loss | None:
        """Return the exact φ from dyadic means, or ``None`` if a mean is not dyadic."""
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
        """Return the exact φ when each target keeps only the given sources.

        Every severed source multiplies the base by its number of states. φ is zero
        when no severed source is an input of its target.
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
        """Return the exact φ when each target keeps the sources in its mask."""
        return self._score(
            tuple(s for bit, s in enumerate(self.sources) if mask & (1 << bit))
            for mask in masks.tolist()
        )

    def loss(
        self, removed: frozenset[tuple[int, int]], *, reverse: bool = False
    ) -> Loss:
        """Return the exact φ when the connections ``removed`` are severed.

        The connections are ``(source, target)`` pairs, or ``(target, source)`` pairs
        with ``reverse``.
        """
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
    """Compute each ratio of intact to partitioned probability once per product.

    Both products have the same denominator. ``None`` stands for a φ of zero,
    including when the intact probability is zero.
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
    """Recomputes the φ of any partition exactly, for given specified states.

    Calling it with a partition returns a :class:`Loss`.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    states : dict[Direction, tuple[int, ...]]
        The specified state in each direction that is evaluated.
    pair : tuple, optional
        The mechanism and purview. The whole system when omitted.
    selectivity : float, optional
        The factor that multiplies the logarithm in φ. Computed exactly when
        omitted, which is correct only for a system.
    """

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
        """The exact probabilities in each direction, built on first use."""
        m, z = self.pair or (self.system.unit_indices, self.system.unit_indices)
        return tuple(
            DirectionLaw(self.system, d, m, z, state, self.selectivity)
            for d, state in self.states.items()
        )

    def __call__(self, partition: Any) -> Loss:
        return self.edges(partition.removed_edges())

    def edges(self, removed: frozenset[tuple[int, int]]) -> Loss:
        """Return the exact φ when the connections ``removed`` are severed.

        The smaller value, if both directions are evaluated.
        """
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
        """Compute the exact φ of many partitions of a system of binary units.

        Rows with the same product and the same number of severed connections share one
        result. Returns the distinct results and, for each row, the index of its own.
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
        """Return ``b − a``, computed exactly when the two values are close.

        ``a`` and ``b`` are the values of ``winner`` and ``rival`` under the
        tie-resolution criterion ``name``.
        """
        if (a == b == 0.0) or abs(b - a) > GUARD * max(1, abs(a)):
            return b - a
        return (
            self(rival.partition).key(name).difference(self(winner.partition).key(name))
        )

    def margin(self, winner: Any, others: Iterable[Any]) -> float | None:
        """Return the distance from the winner's normalized φ to the nearest other.

        Zero if another analysis ties with the winner, and ``None`` if there is no
        other.
        """
        w = float(winner.normalized_phi)
        # numerics: exact — Replay guard screen, not a tolerant selection.
        guard = GUARD * max(1.0, abs(w))
        winner_loss: Loss | None = None
        winner_ceiling: Loss | None = None
        nearest: float | None = None
        for other in others:
            o = float(other.normalized_phi)
            if o <= w + guard:  # numerics: exact — Replay guard screen.
                if winner_loss is None:
                    winner_loss = self(winner.partition).key("NORMALIZED_PHI")
                    winner_ceiling = winner_loss.tie_ceiling()
                other_loss = self(other.partition).key("NORMALIZED_PHI")
                if other_loss.compare(winner_loss) <= 0 or other_loss.ties_minimum(
                    winner_loss, ceiling=winner_ceiling
                ):
                    return 0.0
                gap = other_loss.difference(winner_loss)
            else:
                gap = o - w
            if nearest is None or gap < nearest:
                nearest = gap
        return nearest


@dataclass(slots=True)
class GroupedReplay:
    """The exact φ of some rows, where rows with equal products share one result.

    Calling it with a row returns its :class:`Loss`. A row that is not among
    ``rows`` is passed to ``fallback``.
    """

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
        """Return another row with the same product and as many severed connections.

        ``None`` if there is no such row.
        """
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
    """Group rows that share a result, without comparing the large fractions."""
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
    """Return the rows that attain the minimum, comparing close values exactly.

    ``keys`` holds each row's value under the tie-resolution criterion ``name``. Rows
    that differ from the minimum by no more than :meth:`Loss.ties_minimum` allows are
    included. The rows keep their order.
    """
    least = float(keys.min())
    window = max(guard, GUARD) * max(1.0, abs(least))
    possible = np.flatnonzero(keys <= least + window)
    if len(possible) <= 1:
        return rows[possible]
    candidates = rows[possible]
    losses, inverse = _groups(candidates, replay)
    keyed = [loss.key(name) for loss in losses]
    best = keyed[0]
    for score in keyed[1:]:
        if score.compare(best) < 0:
            best = score
    ceiling = best.tie_ceiling()
    ties = [
        i for i, score in enumerate(keyed) if score.ties_minimum(best, ceiling=ceiling)
    ]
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
    """Return the row with the least value above the winner's, or ``None``.

    Rows that tie with the winner are left out. Values close to each other are compared
    exactly, and rows that tie are ordered by ``lex_key``.
    """
    value = float(values[winner])
    least = float(values.min())
    guard = GUARD * max(1.0, abs(value), abs(least))
    eligible = values > value + guard
    close = np.flatnonzero(
        (np.abs(values - value) <= guard)
        | ((value - least <= guard) & (values <= least + guard))
    )
    if len(close) > 1:
        selected = replay(winner).key(name)
        losses, inverse = _groups(close, replay)
        keyed = [loss.key(name) for loss in losses]
        min_loss = keyed[0]
        for score in keyed[1:]:
            if score.compare(min_loss) < 0:
                min_loss = score
        floor_loss = min_loss if selected.ties_minimum(min_loss) else selected
        ceiling = floor_loss.tie_ceiling()
        greater = np.array(
            [
                score.compare(selected) > 0
                and not score.ties_minimum(floor_loss, ceiling=ceiling)
                for score in keyed
            ],
            dtype=bool,
        )
        eligible[close] = greater[inverse]
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return None
    tied = refine_minimum(rows, values[rows], name, replay)
    return min(map(int, tied), key=lex_key) if len(tied) > 1 else int(tied[0])


def runner_up(winner: Any, candidates: list[Any], strategy: Any, replay: Replay) -> Any:
    """Return the partition with the next larger value than the winner, or ``None``.

    Used when the partitions of a system were evaluated one at a time or in
    separate shards.

    Parameters
    ----------
    winner : SystemIrreducibilityAnalysis
        The selected analysis.
    candidates : list
        The analyses of the other partitions, or records that hold their
        ``partition``, ``phi`` and ``normalized_phi``.
    strategy : str or Sequence[str]
        The tie-resolution rule, ``sia_tie_resolution``.
    replay : Replay
        Recomputes a partition's φ exactly.
    """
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
