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
        # With equal normalization and selectivity the logarithm is monotone.
        if not self.selectivity:
            a = b
        if not other.selectivity:
            c = d
        if (
            a == b
            or c == d
            or (self.base == other.base and self.selectivity == other.selectivity)
        ):
            left, right = a * d, b * c
            return (left > right) - (left < right)
        if (a < b) != (c < d):
            return -1 if a < b else 1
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
        if self.selectivity != other.selectivity:
            m *= self.selectivity.numerator * other.selectivity.denominator
            n *= other.selectivity.numerator * self.selectivity.denominator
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

        self.tables = _kernels.factor_tables(system)
        self.cause = direction == Direction.CAUSE
        self.sources, self.targets = (
            (purview, mechanism) if self.cause else (mechanism, purview)
        )
        specified = dict(zip(purview, state, strict=True))
        self.fixed = specified if self.cause else dict(enumerate(self.tables.state))
        self.laws = {}
        for unit in self.targets:
            raw, inputs, _ = (
                self.tables.system_likelihood(unit, direction, specified)
                if not self.cause
                else (
                    self.tables.cause_likelihood(unit),
                    self.tables.cause_inputs[unit],
                    (),
                )
            )
            self.laws[unit] = (raw, inputs)
            if self.cause and unit not in self.tables.cause_counts:
                self.tables.cause_counts[unit] = background_counts(system, unit, inputs)
        self.given = selectivity
        self.specified = specified
        self.means: dict[tuple[int, int | None, tuple[int | slice, ...]], Fraction] = {}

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

    @cached_property
    def binary_counts(self) -> NDArray[np.object_]:
        """Integer likelihoods by retained mask, with one divisor per target.

        Each uniform binary mean doubles a common denominator, including
        the cells where the source was retained. Sum unconstrained inputs
        first. Their common divisor cancels in every likelihood ratio.
        """
        masks = np.arange(1 << len(self.sources), dtype=np.intp)
        rows = []
        for target, (raw, inputs) in self.laws.items():
            exact = self.tables.cause_counts.get(target) if self.cause else None
            counts, _ = exact if exact is not None else _dyadic.integers(raw)
            omitted = tuple(i for i, u in enumerate(inputs) if u not in self.sources)
            row = np.asarray(counts.sum(axis=omitted), dtype=object)
            index = np.zeros_like(masks)
            for axis, source in enumerate(u for u in inputs if u in self.sources):
                kept = np.take(row, self.fixed[source], axis=axis)
                row = np.stack([row.sum(axis=axis), kept * 2], axis=axis, dtype=object)
                index |= ((masks >> self.sources.index(source)) & 1) << axis
            rows.append(row.ravel(order="F")[index])
        return np.asarray(rows, dtype=object)

    def retained(self, masks: NDArray[np.integer]) -> Loss:
        """Score a mechanism cut directly from the retained source masks."""
        if not self.intact or self.given == 0:
            return ZERO
        product = Fraction(1)
        base = 1
        for target, mask in zip(self.targets, masks.tolist(), strict=True):
            kept = []
            for bit, source in enumerate(self.sources):
                if mask & (1 << bit):
                    kept.append(source)
                else:
                    base *= self.tables.alphabet_sizes[source]
            product *= self.mean(target, tuple(kept))
        if product == self.intact:
            return ZERO
        return Loss(self.intact / product, self.selectivity, max(2, base))

    def loss(
        self, removed: frozenset[tuple[int, int]], *, reverse: bool = False
    ) -> Loss:
        """Compute a signed loss from the actual connections removed."""
        if not self.intact or self.given == 0:
            return ZERO
        q = Fraction(1)
        base = 1
        for target in self.targets:
            kept = []
            for source in self.sources:
                edge = (target, source) if reverse else (source, target)
                if edge in removed:
                    base *= self.tables.alphabet_sizes[source]
                else:
                    kept.append(source)
            q *= self.mean(target, tuple(kept))
        if q == self.intact:
            return ZERO
        return Loss(self.intact / q, self.selectivity, max(2, base))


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
        denominator. Gather retained masks in batches and compare only one
        representative of each exact score, preserving the original order.
        """
        full = (1 << severed.shape[1]) - 1
        retained = full ^ severed
        intact = []
        products = []
        for law in self.laws:
            counts = law.binary_counts
            intact.append(math.prod(counts[:, -1]))
            products.append(np.prod(counts[np.arange(len(counts)), retained], axis=1))
        weights = np.bitwise_count(severed).sum(axis=1).tolist()
        groups: dict[tuple[int, ...], int] = {}
        losses = []
        inverse = np.empty(len(weights), dtype=np.intp)
        for i, row in enumerate(zip(weights, *products, strict=True)):
            group = groups.setdefault(row, len(losses))
            inverse[i] = group
            if group == len(losses):
                best = None
                for law, p, q in zip(self.laws, intact, row[1:], strict=True):
                    score = (
                        Loss(Fraction(p, q), law.selectivity, 1 << row[0])
                        if p and p != q
                        else ZERO
                    )
                    if best is None or score.compare(best) < 0:
                        best = score
                assert best is not None
                losses.append(best)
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
