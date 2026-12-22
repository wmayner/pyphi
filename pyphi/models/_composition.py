"""Bounded exact maximization of the analytical relation sum over tied readings.

At one unit-state atom, a subset contributes its minimum density. Split that
minimum at each positive density threshold. If k readings reach a threshold,
the increment since the preceding threshold contributes once to each of
h(k) = 2**k − k − 1 subsets of size at least two. Self-relations are separate.

The convexity of h gives an upper bound for branch and bound and permits
identical free rows to move together. Both reductions preserve a maximum.
Recovering the canonical reading within tolerance requires a separate pass
that can split those rows and reconsider even weakly dominated readings.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyphi import _work
from pyphi import numerics
from pyphi.combinatorics import _SCALED_SUM_GUARD_BITS

type _Reading = tuple[frozenset[Any], float, float]
type _Option = tuple[frozenset[Any], int, int]
type _Table = list[list[_Option]]
type _Choice = tuple[int, ...]
type _Mask = tuple[tuple[int, tuple[int, ...]], ...]
type _Terms = list[tuple[int, int, _Mask]]

# Shared across the maximum and every prefix query. Bound the width of
# the threshold expansion and the work per node as well as the node count.
_MAX_NODES = 4096
_MAX_INCIDENCES = 65_536
_MAX_EXPANSION = 250_000
_MAX_WORK = 4_000_000
_FREE = -1


@dataclass
class SearchStats:
    """Local effort and a finite ceiling on the native analytical relation sum."""

    nodes: int = 0
    work: int = 0
    upper: float | None = None

    def tighten(self, numerator: int, denominator: int) -> None:
        """Retain a proven maximum even if canonical selection later stops."""
        try:
            self.upper = numerator / denominator
        except OverflowError:
            # An unrepresentable ceiling must never interrupt scaled selection.
            return

    def gap(self, feasible: float) -> float | None:
        """Round an upper bound on the difference of two native scores outward."""
        if self.upper is None or not 0 <= feasible <= self.upper:
            return None
        if self.upper == feasible:
            return 0.0
        bound = math.nextafter(self.upper - feasible, math.inf)
        return bound if math.isfinite(bound) else None


class _Uncertified(Exception):
    """The search budget or the rounding guarantee is insufficient."""


def _integers(rows: Sequence[Sequence[_Reading]]) -> tuple[_Table, int, int]:
    """Clear the common binary denominator and bound ScaledSum's truncation."""
    if not rows or len(rows) > 1024:
        raise _Uncertified
    size = 0
    denominator = 1
    for row in rows:
        if not row:
            raise _Uncertified
        for atoms, density, self_phi in row:
            size += 1 + len(atoms)
            if size > _MAX_INCIDENCES:
                raise _Uncertified
            for value in (density, self_phi):
                if not math.isfinite(value) or value < 0:
                    raise _Uncertified
                denominator = max(denominator, value.as_integer_ratio()[1])

    def integer(value: float) -> int:
        n, d = value.as_integer_ratio()
        return n * (denominator // d)

    table = [[(atoms, integer(d), integer(s)) for atoms, d, s in row] for row in rows]
    # Each rank contributes d * 2**rank and -d, each self-relation one
    # term. In these integer units, any term discarded or shifted right
    # loses strictly less than one unit of the coarsest possible grid.
    # The highest possible rank of a density is limited by the rows
    # that can hit its atom. A whole-system rank spuriously exhausts the
    # rounding budget on large sparse systems (e.g. a noisy copy ring).
    incidence: defaultdict[Any, int] = defaultdict(int)
    for row in table:
        for atom in set().union(*(atoms for atoms, _, _ in row)):
            incidence[atom] += 1
    peak = max(
        max(
            s.bit_length(),
            d.bit_length() + max((incidence[a] for a in atoms), default=1) - 1,
        )
        for row in table
        for atoms, d, s in row
    )
    terms = sum(1 + 2 * max(len(a) for a, _, _ in row) for row in table)
    error = terms * ((1 << max(0, peak - _SCALED_SUM_GUARD_BITS)) - 1)
    return table, denominator, error


def _rank_sum(values: Iterable[int]) -> int:
    """Sum the minimum of every subset of size at least two."""
    return sum(
        ((1 << rank) - 1) * value
        for rank, value in enumerate(sorted(values, reverse=True))
    )


def _score(table: _Table, choice: _Choice) -> int:
    """Sum self-relations and subset minima by descending density rank."""
    by_atom: defaultdict[Any, list[int]] = defaultdict(list)
    total = 0
    for row, j in zip(table, choice, strict=True):
        atoms, d, s = row[j]
        total += s
        for atom in atoms:
            by_atom[atom].append(d)
    for values in by_atom.values():
        total += _rank_sum(values)
    return total


def _dominant(row: list[_Option]) -> int:
    """Find one option attaining all three monotone maxima simultaneously."""
    union = frozenset().union(*(a for a, _, _ in row))
    strongest = union, max(d for _, d, _ in row), max(s for _, _, s in row)
    return row.index(strongest) if strongest in row else _FREE


def _thresholds(table: _Table) -> dict[tuple[int, _Mask], int]:
    """Group density increments by constant hits and variable hit masks."""
    by_atom: defaultdict[Any, list[tuple[int, int, int]]] = defaultdict(list)
    for i, row in enumerate(table):
        for j, (atoms, d, _) in enumerate(row):
            if d:
                for atom in atoms:
                    by_atom[atom].append((i, j, d))
    terms: defaultdict[tuple[int, _Mask], int] = defaultdict(int)
    work = 0
    for items in by_atom.values():
        levels = sorted({d for _, _, d in items})
        # A singleton row contributes one hit through its own level.
        # Count it once and remove it after processing that level.
        expires: defaultdict[int, int] = defaultdict(int)
        variable = []
        for i, j, d in items:
            if len(table[i]) == 1:
                expires[d] += 1
            else:
                variable.append((i, j, d))
        fixed = len(items) - len(variable)
        work += fixed + len(variable) * len(levels)
        if work > _MAX_EXPANSION:
            raise _Uncertified
        previous = 0
        for level in levels:
            hits: defaultdict[int, list[int]] = defaultdict(list)
            for i, j, d in variable:
                if d >= level:
                    hits[i].append(j)
            masks = tuple(
                (i, tuple(js)) for i, js in hits.items() if len(js) < len(table[i])
            )
            terms[fixed + len(hits) - len(masks), masks] += level - previous
            fixed -= expires.get(level, 0)
            previous = level
    return terms


def _subsets(k: int) -> int:
    """Count subsets of size at least two."""
    return (1 << k) - k - 1


def _dominant_in_context(
    table: _Table, fixed: _Choice, terms: dict[tuple[int, _Mask], int]
) -> _Choice:
    """Fix an option if it wins against every peer for every possible context."""
    # An extra hit on top of k others adds 2**k - 1 subsets. Bound that
    # marginal for each threshold where two options differ. Fixed prefixes
    # may choose any reading, so these bounds use the full original rows.
    columns: defaultdict[int, list[tuple[frozenset[int], int, int]]] = defaultdict(list)
    for (f, masks), delta in terms.items():
        if not masks:
            continue
        least = delta * ((1 << f) - 1)
        most = delta * ((1 << (f + len(masks) - 1)) - 1)
        for i, js in masks:
            if fixed[i] == _FREE:
                columns[i].append((frozenset(js), least, most))

    def gain(i: int, a: int, b: int) -> int:
        return (
            table[i][a][2]
            - table[i][b][2]
            + sum(
                lo if a in js else -hi
                for js, lo, hi in columns[i]
                if (a in js) != (b in js)
            )
        )

    result = list(fixed)
    work = 0
    for i in sorted(columns):
        work += len(table[i]) * len(columns[i])
        if work > _MAX_EXPANSION:
            break
        # Nominate one candidate in a linear pass, then verify it explicitly.
        candidate = 0
        for j in range(1, len(table[i])):
            if gain(i, j, candidate) > 0:
                candidate = j
        if all(gain(i, candidate, j) >= 0 for j in range(len(table[i]))):
            result[i] = candidate
    return tuple(result)


class _Search:
    """Maximize the integer score with an arbitrary canonical prefix fixed."""

    def __init__(self, table: _Table, stats: SearchStats | None = None):
        self.stats = stats if stats is not None else SearchStats()
        self.table = table
        self.dominant = tuple(map(_dominant, table))
        self.groups = [frozenset(row) for row in table]
        self.positions = [{option: j for j, option in enumerate(row)} for row in table]
        self.remaining = _MAX_NODES
        self.work = _MAX_WORK
        self.cost = sum(1 + len(a) for row in table for a, _, _ in row)
        terms = {} if _FREE not in self.dominant else _thresholds(table)
        self.dominant = _dominant_in_context(table, self.dominant, terms)
        width = max((len(masks) for _, masks in terms), default=0)
        self.scale = math.lcm(*range(1, width + 1))
        self.weights = [[s * self.scale for _, _, s in row] for row in table]
        self.terms = [
            (delta * self.scale, fixed, masks) for (fixed, masks), delta in terms.items()
        ]
        self.cost += sum(
            1 + sum(len(js) for _, js in masks) for _, _, masks in self.terms
        )

    def debit(self, cost: int) -> None:
        """Respect both the per-search solver cap and any request-wide allowance."""
        self.work -= cost
        if self.work < 0:
            raise _Uncertified
        _work.charge("Composition work units", cost)
        self.stats.work += cost

    def enter_node(self, cost: int = 0) -> None:
        """Count an admitted branch once across both search strategies."""
        if self.remaining <= 0:
            raise _Uncertified
        if cost:
            self.debit(cost)
        self.remaining -= 1
        self.stats.nodes += 1

    def _project(self) -> tuple[_Terms, int]:
        """Count dominant hits once throughout the initial maximum search."""
        terms = []
        seen = set()
        cost = self.cost
        for d, initial, masks in self.terms:
            f = initial
            active = []
            for i, js in masks:
                j = self.dominant[i]
                if j != _FREE:
                    cost -= len(js)
                    f += j in js
                else:
                    active.append((i, js))
                    if (i, js) in seen:
                        # This mask needs one addition. Only its first
                        # occurrence pays for the loop over the options.
                        cost -= len(js) - 1
                    seen.add((i, js))
            terms.append((d, f, tuple(active)))
        return terms, cost

    def _bound(
        self, fixed: _Choice, terms: _Terms
    ) -> tuple[int, _Choice, list[list[int]], list[int]]:
        """Majorize each convex count by its secant over attainable counts."""
        weights = [row.copy() for row in self.weights]
        upper = 0
        lines = []
        slopes: defaultdict[tuple[int, tuple[int, ...]], int] = defaultdict(int)
        for delta, initial, masks in terms:
            f = initial
            active = []
            for i, js in masks:
                if fixed[i] == _FREE:
                    active.append((i, js))
                elif fixed[i] in js:
                    f += 1
            upper += delta * _subsets(f)
            m = len(active)
            if m:
                # scale is a multiple of every possible m, so division is exact.
                slope = delta * (_subsets(f + m) - _subsets(f)) // m
                for key in active:
                    slopes[key] += slope
                lines.append((delta, f, slope, active))
        for (i, js), slope in slopes.items():
            for j in js:
                weights[i][j] += slope
        candidate = tuple(
            j if j != _FREE else row.index(max(row))
            for j, row in zip(fixed, weights, strict=True)
        )
        upper += sum(row[j] for row, j in zip(weights, candidate, strict=True))
        # Prefer a split that tightens the loosest secants at this candidate.
        slack = [0] * len(fixed)
        for delta, f, slope, active in lines:
            k = sum(candidate[i] in js for i, js in active)
            if 0 < k < len(active):
                gap = k * slope - delta * (_subsets(f + k) - _subsets(f))
                for i, _ in active:
                    slack[i] += gap
        return upper, candidate, weights, slack

    def maximize(
        self, prefix: _Choice = (), minimum: int | None = None
    ) -> tuple[int, _Choice] | None:
        """Find a maximum, or any witness reaching a requested integer score."""
        floor = -1 if minimum is None else (minimum - 1) * self.scale
        result = None
        stack = [prefix + self.dominant[len(prefix) :]]
        # A prefix can override the dominant choices. Project them only
        # for the global maximum. Give it every node affordable before
        # projection, then use any savings to try a different split.
        terms, cost = (self.terms, self.cost) if prefix else self._project()
        allowance = self.work // self.cost
        while stack:
            if not allowance:
                raise _Uncertified
            allowance -= 1
            self.enter_node(cost)
            fixed = stack.pop()
            if _FREE not in fixed:
                value = _score(self.table, fixed)
                if value * self.scale > floor:
                    result = value, fixed
                    floor = value * self.scale
            else:
                upper, candidate, weights, slack = self._bound(fixed, terms)
                if upper <= floor:
                    continue
                value = _score(self.table, candidate)
                if value * self.scale > floor:
                    result = value, candidate
                    floor = value * self.scale
                if upper > floor and (minimum is None or result is None):
                    stack.extend(
                        self._split(fixed, upper - floor, candidate, weights, slack)
                    )
            if minimum is not None and result is not None:
                break
        return result

    def _split(
        self,
        fixed: _Choice,
        gap: int,
        candidate: _Choice,
        weights: list[list[int]],
        slack: list[int],
    ) -> list[_Choice]:
        """Discard branches whose linear upper bound cannot improve the score."""
        forced = list(fixed)
        viable = {}
        for i, index in enumerate(fixed):
            if index == _FREE:
                row = weights[i]
                options = [j for j, w in enumerate(row) if row[candidate[i]] - w < gap]
                if len(options) == 1:
                    forced[i] = options[0]
                else:
                    viable[i] = options
        if tuple(forced) != fixed:
            return [tuple(forced)]
        i = max(viable, key=lambda k: slack[k] // len(viable[k]))
        # With the rest fixed, threshold counts are affine in the option
        # multiplicities of identical rows. A convex sum over this simplex
        # attains a maximum at a vertex, where all free copies agree.
        group = [k for k in viable if self.groups[k] == self.groups[i]]
        self.debit(len(fixed) * len(viable[i]))
        children = []
        for j in sorted(viable[i], key=weights[i].__getitem__):
            for k in group:
                forced[k] = self.positions[k][self.table[i][j]]
            children.append(tuple(forced))
        return children


def _least_member(
    table: _Table, denominator: int, error: int, stats: SearchStats | None = None
) -> _Choice | None:
    """Certify a canonical maximum by bounding each subset by its weakest member.

    The overlap fits in each member's union. Bound each member by the
    largest product of union size and density over its options. A subset
    of two or more contributes at most the least such bound. Ranking
    these bounds as in _score sums them without enumerating subsets.
    """
    limits = [max(len(a) * d for a, d, _ in row) for row in table]
    upper = _rank_sum(limits)
    # Every lexicographically earlier choice than this witness for the
    # self terms loses at least the smallest earlier self-term deficit.
    winner = []
    deficit = None
    for row in table:
        j = max(range(len(row)), key=lambda k: row[k][2])
        winner.append(j)
        upper += row[j][2]
        if j:
            loss = row[j][2] - max(s for _, _, s in row[:j])
            deficit = loss if deficit is None else min(deficit, loss)

    first = (0,) * len(table)
    try:
        high = (upper + error) / denominator
    except OverflowError:
        # A loose ceiling can overflow even when the actual maximum fits.
        return None
    if stats is not None:
        stats.upper = high
    initial = _score(table, first)
    choice = tuple(winner)
    best = initial if deficit is None else max(initial, _score(table, choice))
    low = max(0, best - error) / denominator
    # The native maximum lies between low and high. When they are equal
    # or adjacent, we can check every possible maximum separately.
    if math.nextafter(low, math.inf) < high:
        return None
    start = max(0, initial - error) / denominator
    if numerics.eq(start, low) and numerics.eq(start, high):
        return first
    if deficit is not None and numerics.eq(low, high):
        earlier = (upper + error - deficit) / denominator
        if numerics.lt(earlier, low) and numerics.lt(earlier, high):
            return choice
    return None


# A term consists of a density increment, a fixed count, an upper limit
# on the count, and the variable rows with their masks of hitting options.
type _Hits = tuple[tuple[int, int], ...]
type _Term = tuple[int, int, int, _Hits]
type _Branch = tuple[tuple[int, ...], int, list[_Term]]


def _indices(mask: int) -> Iterable[int]:
    """Yield the set bits in ascending order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _first(masks: tuple[int, ...]) -> _Choice:
    """Take the first available reading in each row."""
    return tuple((v & -v).bit_length() - 1 for v in masks)


def _first_tied(best: int, denominator: int, error: int) -> int:
    """Find the first integer whose rounded score ties a certified maximum."""
    # Shift all ratios together if their common maximum could overflow.
    # It stays well above one, so the tolerance remains purely relative.
    denominator <<= max(0, (best + error).bit_length() - denominator.bit_length() - 1022)
    maximum = (best + error) / denominator
    if maximum != max(0, best - error) / denominator:
        raise _Uncertified
    low, high = 0, best
    while low < high:
        mid = (low + high) // 2
        if numerics.eq(mid / denominator, maximum):
            high = mid
        else:
            low = mid + 1
    return low


class _CountSearch:
    """Branch on whether a density threshold reaches every possible row.

    The search uses integer scores only when the native sum loses no bits.
    A node restricts both the options per row and the counts per threshold.
    The second pass seeks the first choice tied with the fixed maximum.
    Both passes draw on the remaining work and nodes of the row search.
    """

    def __init__(self, search: _Search):
        self.search = search
        self.own = [[s for _, _, s in row] for row in search.table]
        self.size = sum(map(len, self.own))
        # Bound the space per option mask as well as the number of masks.
        if max(map(len, self.own)) > 256:
            raise _Uncertified
        self.terms: list[_Term] = [
            (
                d // search.scale,
                f,
                f + len(masks),
                tuple((i, sum(1 << j for j in js)) for i, js in masks),
            )
            for d, f, masks in search.terms
        ]
        self.best = -1
        self.choice: _Choice = ()
        self.target: int | None = None
        self.stack: list[_Branch] = []

    def _debit(self, cost: int) -> None:
        self.search.debit(cost)

    def _eligible(self, gap: int) -> tuple[int, ...]:
        """Keep every option that can come within gap of the maximum."""
        # Swap one option for the maximizing row's choice. Charge only
        # thresholds where their hits differ. Each hit gains at least
        # 2**f - 1 subsets, each miss loses at most 2**(k - 1) - 1.
        gains = [
            [r[w] - s for s in r] for r, w in zip(self.own, self.choice, strict=True)
        ]
        common = [0] * len(gains)
        for d, f, k, masks in self.terms:
            for i, js in masks:
                if js & (1 << self.choice[i]):
                    amount = d * ((1 << f) - 1)
                    common[i] += amount
                else:
                    amount = d * ((1 << (k - 1)) - 1)
                for j in _indices(js):
                    gains[i][j] -= amount
        return tuple(
            sum(1 << j for j, v in enumerate(r) if v + common[i] <= gap)
            for i, r in enumerate(gains)
        )

    @staticmethod
    def _miss(terms: list[_Term], hits: _Hits) -> list[_Term]:
        """Propagate one forced miss to every threshold it also misses."""
        required = dict(hits)
        out = []
        for d, f, previous, masks in terms:
            limit = previous
            # A miss suffices if each required row also occurs here
            # and every hitting option here hits the chosen threshold.
            if (
                limit == f + len(masks)
                and len(masks) >= len(hits)
                and sum(i in required and not js & ~required[i] for i, js in masks)
                == len(hits)
            ):
                limit -= 1
            out.append((d, f, limit, masks))
        return out

    def _candidate(self, chosen: _Choice, base: int, terms: list[_Term]) -> bool:
        """Update the global incumbent from an actual reading."""
        # It may exceed a local count limit. It is still a legal full
        # choice, scored using the actual count without applying the limit.
        score = base + sum(row[j] for row, j in zip(self.own, chosen, strict=True))
        for d, f, _, masks in terms:
            score += d * _subsets(f + sum((js >> chosen[i]) & 1 for i, js in masks))
        if self.target is None:
            if score > self.best:
                self.best, self.choice = score, chosen
        elif score >= self.target and chosen < self.choice:
            self.choice = chosen
            return True
        return False

    def _visit(self, options: tuple[int, ...], base: int, terms: list[_Term]) -> None:
        self._debit(self.size)
        if self.target is not None and _first(options) >= self.choice:
            return
        weights = [row.copy() for row in self.own]
        projected: list[_Term] = []
        slopes: defaultdict[tuple[int, int], int] = defaultdict(int)
        upper = base
        price = -1
        branch: _Hits = ()
        restricted = list(options)
        for d, initial, limit, masks in terms:
            f = initial
            self._debit(1 + len(masks))
            active = []
            for i, mask in masks:
                hits = options[i] & mask
                if hits == options[i]:
                    f += 1
                elif hits:
                    active.append((i, hits))
            if f > limit:
                return
            possible = f + len(active)
            u = min(possible, limit)
            top = d * _subsets(u)
            upper += top
            if u == f:
                for i, js in active:
                    restricted[i] &= ~js
                base += top
                continue
            # The secant majorizes the convex count on [f,u]. Anchoring
            # at u means flooring its slope only raises the line to the left.
            slope = (top - d * _subsets(f)) // (u - f)
            upper -= slope * (u - f)
            for key in active:
                slopes[key] += slope
            term = tuple(active)
            if u == possible and (gain := d * ((1 << (u - 1)) - 1)) > price:
                price, branch = gain, term
            projected.append((d, f, u, term))
        if tuple(restricted) != options:
            if all(restricted):
                self.stack.append((tuple(restricted), base, projected))
            return
        for (i, js), slope in slopes.items():
            self._debit(js.bit_count() - 1)
            for j in _indices(js):
                weights[i][j] += slope
        pairs = list(zip(options, weights, strict=True))
        chosen = tuple(max(_indices(a), key=w.__getitem__) for a, w in pairs)
        scores = [row[j] for row, j in zip(weights, chosen, strict=True)]
        upper += sum(scores)
        if self.target is None:
            if upper <= self.best:
                return
            self._candidate(chosen, base, projected)
            floor = self.best + 1
        else:
            floor = self.target
            if upper < floor or self._candidate(_first(options), base, projected):
                return
            if chosen < self.choice:
                self._candidate(chosen, base, projected)
        if upper < floor:
            return
        # A loss from one row of the linear bound cannot be made up
        # elsewhere. Equality with the floor remains eligible.
        gap = upper - floor
        keep = tuple(
            sum(1 << j for j in _indices(a) if scores[i] - w[j] <= gap)
            for i, (a, w) in enumerate(pairs)
        )
        if keep != options:
            self.stack.append((keep, base, projected))
        elif branch:
            self.stack.append((options, base, self._miss(projected, branch)))
            restricted = list(options)
            for i, js in branch:
                restricted[i] = js
            self.stack.append((tuple(restricted), base, projected))
        else:
            # All variable thresholds already have a limit. Split a row.
            i = next(i for i, a in enumerate(options) if a.bit_count() > 1)
            bit = options[i] & -options[i]
            for a in (options[i] ^ bit, bit):
                restricted[i] = a
                self.stack.append((tuple(restricted), base, projected))

    def select(self, denominator: int) -> _Choice:
        """Find a maximum and then the canonical reading at that precision."""
        self._debit(self.search.cost)
        rows = tuple(
            (1 << len(row)) - 1 if j == _FREE else 1 << j
            for row, j in zip(self.own, self.search.dominant, strict=True)
        )
        for phase in range(2):
            if phase:
                self.search.stats.tighten(self.best, denominator)
                self.target = _first_tied(self.best, denominator, 0)
                self._debit(self.search.cost)
                rows = self._eligible(self.best - self.target)
            self.stack.append((rows, 0, self.terms))
            while self.stack:
                self.search.enter_node()
                self._visit(*self.stack.pop())
            score = _score(self.search.table, self.choice)
            if score > self.best or score < (
                self.best if self.target is None else self.target
            ):
                raise _Uncertified
        return self.choice


def _canonical(rows: Sequence[Sequence[_Reading]], stats: SearchStats) -> _Choice:
    """Find the least prefix that extends to a tie with the global maximum."""
    table, denominator, error = _integers(rows)
    if any(len(row) > 1 for row in table):
        choice = _least_member(table, denominator, error, stats)
        if choice is not None:
            return choice
    search = _Search(table, stats)
    # Keep simple maxima on the row search. If it stalls, use the rest
    # of the same budget to split counts. For lossy sums only the row
    # search has the prefix-by-prefix error checks.
    try:
        optimum = search.maximize()
    except _Uncertified:
        if error or search.remaining <= 0 or search.work < search.cost:
            raise
        return _CountSearch(search).select(denominator)
    if optimum is None:
        raise _Uncertified
    best, winner = optimum
    stats.tighten(best + error, denominator)

    low = _first_tied(best, denominator, error)
    first = (0,) * len(table)
    if low == 0 or _score(table, first) >= low + error:
        return first

    for i in range(len(table)):
        for j in range(winner[i]):
            # Reject a prefix only if even rounding in its favor cannot
            # suffice. Accept only a witness that survives the opposite error.
            result = search.maximize((*winner[:i], j), low - error)
            if result is not None:
                value, winner = result
                if value < low + error:
                    raise _Uncertified
                break
    return winner


def select(
    rows: Sequence[Sequence[_Reading]], *, stats: SearchStats | None = None
) -> _Choice | None:
    """Select canonical indices in sorted, merged rows, or decline certification."""
    try:
        return _canonical(rows, stats if stats is not None else SearchStats())
    except (_Uncertified, OverflowError):
        return None
