"""Choice among tied causes and effects, so that Φ is as large as possible.

If several causes or effects of a mechanism tie, each choice of one cause and
one effect is called a *reading* of the mechanism. The relations of a distinction
depend on the readings of the others, so a reading is chosen for all mechanisms
together, such that the sum of φ over the relations is as large as possible.
There are three ways to do this:

- :func:`maximizers` compares all combinations of readings.
- :func:`select` finds the first of the best combinations without comparing them
  all. The search has limits on its size and work, beyond which it does not give
  an answer.
- :func:`one_at_a_time` goes through the mechanisms once. The result need not be
  the best.

All of them calculate with integers, so no sum is rounded before it is compared.

Notes
-----
The density of a reading is φ_d divided by the number of unit states in its
cause and effect purviews together. The sum of φ_r can be divided among unit
states: each set of distinctions whose readings all contain a given unit state
contributes the smallest density in the set. If k readings that contain it have
at least a certain density, the difference from the next smaller density counts
once for each of the 2ᵏ − k − 1 sets of two or more of them. Relations of a
distinction with itself are added separately.

That number is a convex function of k. This gives an upper bound for a branch
and bound search, and means that mechanisms with identical readings can be given
the same one without losing a maximum. Several choices can reach the maximum, at
the precision of the comparison. A separate pass finds the first of them in a
fixed order, and also considers different readings for such mechanisms.
"""

import itertools
import math
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyphi import _work
from pyphi import numerics

type Reading = tuple[frozenset[Any], float, float]
type _Option = tuple[frozenset[Any], int, int]
type _Table = list[list[_Option]]
type Choice = tuple[int, ...]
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
    """How much a search did, and an upper limit on the sum that it maximized.

    Attributes
    ----------
    nodes : int
        How many partial choices were examined.
    work : int
        How many units of its work limit were used.
    upper : float or None
        A value that the sum of φ over the relations cannot exceed, or ``None`` if
        none was found.
    """

    nodes: int = 0
    work: int = 0
    upper: float | None = None

    def tighten(self, numerator: int, denominator: int) -> None:
        """Record a proved maximum as the upper limit.

        Parameters
        ----------
        numerator : int
            The maximum, as an exact fraction.
        denominator : int
            The denominator of the fraction.
        """
        try:
            self.upper = numerator / denominator
        except OverflowError:
            # An unrepresentable ceiling must never interrupt scaled selection.
            return

    def gap(self, feasible: float) -> float | None:
        """Return how far a sum can be from the maximum at most.

        Parameters
        ----------
        feasible : float
            The sum of φ over the relations for some choice of readings.

        Returns
        -------
        float or None
            An upper bound on the difference, rounded up. ``None`` if no upper limit
            is known.
        """
        if self.upper is None or not 0 <= feasible <= self.upper:
            return None
        if self.upper == feasible:
            return 0.0
        bound = math.nextafter(self.upper - feasible, math.inf)
        return bound if math.isfinite(bound) else None


class _Uncertified(Exception):
    """Raised when the search cannot prove an answer within its limits."""


def _integers(rows: Sequence[Sequence[Reading]]) -> tuple[_Table, int]:
    """Return all densities and self-relation terms as multiples of a common fraction.

    The second value is the denominator of the fraction. Dividing a sum of the
    integers by it rounds once, as the sum over the relations of a structure does.
    """
    values = (value for row in rows for _, *terms in row for value in terms)
    # The denominators are powers of two, so the largest is a multiple of the others.
    denominator = max((v.as_integer_ratio()[1] for v in values), default=1)

    def integer(value: float) -> int:
        n, d = value.as_integer_ratio()
        return n * (denominator // d)

    table = [[(atoms, integer(d), integer(s)) for atoms, d, s in row] for row in rows]
    return table, denominator


def _rank_sum(values: Iterable[int]) -> int:
    """Sum the minimum of every subset of size at least two."""
    return sum(
        ((1 << rank) - 1) * value
        for rank, value in enumerate(sorted(values, reverse=True))
    )


def _score(table: _Table, choice: Sequence[int]) -> int:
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


def _first_tied(best: int, denominator: int) -> int:
    """Find the first integer whose rounded score ties a certified maximum."""
    # Shift all ratios together if their common maximum could overflow.
    # It stays well above one, so the tolerance remains purely relative.
    denominator <<= max(0, best.bit_length() - denominator.bit_length() - 1022)
    maximum = best / denominator
    low, high = 0, best
    while low < high:
        mid = (low + high) // 2
        if numerics.eq(mid / denominator, maximum):
            high = mid
        else:
            low = mid + 1
    return low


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
    table: _Table, fixed: Choice, terms: dict[tuple[int, _Mask], int]
) -> Choice:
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
        self, fixed: Choice, terms: _Terms
    ) -> tuple[int, Choice, list[list[int]], list[int]]:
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
        self, prefix: Choice = (), minimum: int | None = None
    ) -> tuple[int, Choice] | None:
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
        fixed: Choice,
        gap: int,
        candidate: Choice,
        weights: list[list[int]],
        slack: list[int],
    ) -> list[Choice]:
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
    table: _Table, denominator: int, stats: SearchStats | None = None
) -> Choice | None:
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
        high = upper / denominator
    except OverflowError:
        # A loose ceiling can overflow even when the actual maximum fits.
        return None
    if stats is not None:
        stats.upper = high
    initial = _score(table, first)
    choice = tuple(winner)
    best = initial if deficit is None else max(initial, _score(table, choice))
    low = best / denominator
    # The native maximum lies between low and high. When they are equal
    # or adjacent, we can check every possible maximum separately.
    if math.nextafter(low, math.inf) < high:
        return None
    start = initial / denominator
    if numerics.eq(start, low) and numerics.eq(start, high):
        return first
    if deficit is not None and numerics.eq(low, high):
        earlier = (upper - deficit) / denominator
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


def _first(masks: tuple[int, ...]) -> Choice:
    """Take the first available reading in each row."""
    return tuple((v & -v).bit_length() - 1 for v in masks)


class _CountSearch:
    """Branch on whether a density threshold reaches every possible row.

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
        self.choice: Choice = ()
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

    def _candidate(self, chosen: Choice, base: int, terms: list[_Term]) -> bool:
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

    def select(self, denominator: int) -> Choice:
        """Find a maximum and then the canonical reading at that precision."""
        self._debit(self.search.cost)
        rows = tuple(
            (1 << len(row)) - 1 if j == _FREE else 1 << j
            for row, j in zip(self.own, self.search.dominant, strict=True)
        )
        for phase in range(2):
            if phase:
                self.search.stats.tighten(self.best, denominator)
                self.target = _first_tied(self.best, denominator)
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


def _canonical(rows: Sequence[Sequence[Reading]], stats: SearchStats) -> Choice:
    """Find the least prefix that extends to a tie with the global maximum."""
    if (
        len(rows) > 1024
        or sum(1 + len(a) for r in rows for a, _, _ in r) > _MAX_INCIDENCES
    ):
        raise _Uncertified
    table, denominator = _integers(rows)
    if any(len(row) > 1 for row in table):
        choice = _least_member(table, denominator, stats)
        if choice is not None:
            return choice
    search = _Search(table, stats)
    # Keep simple maxima on the row search. If it stalls, use the rest
    # of the same budget to split counts.
    try:
        optimum = search.maximize()
    except _Uncertified:
        if search.remaining <= 0 or search.work < search.cost:
            raise
        return _CountSearch(search).select(denominator)
    if optimum is None:
        raise _Uncertified
    best, winner = optimum
    stats.tighten(best, denominator)

    low = _first_tied(best, denominator)
    first = (0,) * len(table)
    if low == 0 or _score(table, first) >= low:
        return first

    for i in range(len(table)):
        for j in range(winner[i]):
            result = search.maximize((*winner[:i], j), low)
            if result is not None:
                _, winner = result
                break
    return winner


def select(
    rows: Sequence[Sequence[Reading]], *, stats: SearchStats | None = None
) -> Choice | None:
    """Return the choice of readings that gives the largest sum over the relations.

    Parameters
    ----------
    rows : Sequence[Sequence[tuple[frozenset, float, float]]]
        For each mechanism, its readings in order. A reading is given as the unit
        states in its cause and effect purviews, its density, and the φ of its
        relation with itself.
    stats : SearchStats, optional
        An object in which to record how much the search did.

    Returns
    -------
    tuple[int, ...] or None
        The position of the chosen reading of each mechanism. If several choices
        tie, this is the first in order. ``None`` if no choice could be proved to be
        the best within the limits of the search.
    """
    try:
        return _canonical(rows, stats if stats is not None else SearchStats())
    except (_Uncertified, OverflowError):
        return None


def maximizers(rows: Sequence[Sequence[Reading]]) -> list[Choice]:
    """Return all choices of readings that give the largest sum over the relations.

    Parameters
    ----------
    rows : Sequence[Sequence[tuple[frozenset, float, float]]]
        The readings of each mechanism, as for :func:`select`.

    Returns
    -------
    list of tuple[int, ...]
        The choices, in order, whose sum ties with the largest at the configured
        precision.
    """
    table, denominator = _integers(rows)
    choices = list(itertools.product(*(range(len(row)) for row in table)))
    _work.charge("Composition work units", len(choices) * len(table))
    scores = [_score(table, choice) for choice in choices]
    low = _first_tied(max(scores), denominator)
    return [c for c, score in zip(choices, scores, strict=True) if score >= low]


def one_at_a_time(rows: Sequence[Sequence[Reading]]) -> tuple[Choice, float]:
    """Choose a reading for one mechanism after another.

    Each mechanism gets the first of the readings that give the largest sum over the
    relations, while the later mechanisms still have their first readings.

    Parameters
    ----------
    rows : Sequence[Sequence[tuple[frozenset, float, float]]]
        The readings of each mechanism, as for :func:`select`.

    Returns
    -------
    tuple[int, ...]
        The position of the chosen reading of each mechanism.
    float
        The sum, which need not be the largest. It is ``inf`` if it is too large for a
        float.
    """
    table, denominator = _integers(rows)
    choice = [0] * len(table)
    for i, row in enumerate(table):
        if len(row) > 1:
            scores = []
            for choice[i] in range(len(row)):
                scores.append(_score(table, choice))
            low = _first_tied(max(scores), denominator)
            choice[i] = next(j for j, score in enumerate(scores) if score >= low)
    try:
        total = _score(table, choice) / denominator
    except OverflowError:
        total = math.inf
    return tuple(choice), total
