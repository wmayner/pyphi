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
from typing import Any

from pyphi import numerics
from pyphi.combinatorics import _SCALED_SUM_GUARD_BITS

type _Reading = tuple[frozenset[Any], float, float]
type _Option = tuple[frozenset[Any], int, int]
type _Table = list[list[_Option]]
type _Choice = tuple[int, ...]
type _Mask = tuple[tuple[int, tuple[int, ...]], ...]

# Shared across the maximum and every prefix query. Bound the width of
# the threshold expansion and the work per node as well as the node count.
_MAX_NODES = 4096
_MAX_INCIDENCES = 65_536
_MAX_EXPANSION = 250_000
_MAX_WORK = 4_000_000
_FREE = -1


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
    peak = max(
        max(d.bit_length() + len(rows) - 1, s.bit_length())
        for row in table
        for _, d, s in row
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
        work += len(items) * len(levels)
        if work > _MAX_EXPANSION:
            raise _Uncertified
        previous = 0
        for level in levels:
            hits: defaultdict[int, list[int]] = defaultdict(list)
            for i, j, d in items:
                if d >= level:
                    hits[i].append(j)
            masks = tuple(
                (i, tuple(js)) for i, js in hits.items() if len(js) < len(table[i])
            )
            terms[len(hits) - len(masks), masks] += level - previous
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

    def __init__(self, table: _Table):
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

    def _bound(self, fixed: _Choice) -> tuple[int, _Choice, list[list[int]], list[int]]:
        """Majorize each convex count by its secant over attainable counts."""
        weights = [row.copy() for row in self.weights]
        upper = 0
        lines = []
        for delta, initial, masks in self.terms:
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
                for i, js in active:
                    for j in js:
                        weights[i][j] += slope
                lines.append((delta, f, slope, active))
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
        while stack:
            self.remaining -= 1
            self.work -= self.cost
            if self.remaining < 0 or self.work < 0:
                raise _Uncertified
            fixed = stack.pop()
            if _FREE not in fixed:
                value = _score(self.table, fixed)
                if value * self.scale > floor:
                    result = value, fixed
                    floor = value * self.scale
            else:
                upper, candidate, weights, slack = self._bound(fixed)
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
        self.work -= len(fixed) * len(viable[i])
        if self.work < 0:
            raise _Uncertified
        children = []
        for j in sorted(viable[i], key=weights[i].__getitem__):
            for k in group:
                forced[k] = self.positions[k][self.table[i][j]]
            children.append(tuple(forced))
        return children


def _least_member(table: _Table, denominator: int, error: int) -> _Choice | None:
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


def _canonical(rows: Sequence[Sequence[_Reading]]) -> _Choice:
    """Find the least prefix that extends to a tie with the global maximum."""
    table, denominator, error = _integers(rows)
    if any(len(row) > 1 for row in table):
        choice = _least_member(table, denominator, error)
        if choice is not None:
            return choice
    search = _Search(table)
    optimum = search.maximize()
    if optimum is None:
        raise _Uncertified
    best, winner = optimum

    # ScaledSum drops only low bits before rounding once. Require the
    # largest possible and smallest guaranteed native maxima to round
    # identically. Integer division by the binary denominator rounds once.
    maximum = (best + error) / denominator
    if maximum != max(0, best - error) / denominator:
        raise _Uncertified
    # Find the least integer whose rounded score ties this fixed maximum.
    # This comparison is monotone on [0, maximum] for nonnegative scores.
    low, high = 0, best
    while low < high:
        mid = (low + high) // 2
        if numerics.eq(mid / denominator, maximum):
            high = mid
        else:
            low = mid + 1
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


def select(rows: Sequence[Sequence[_Reading]]) -> _Choice | None:
    """Select canonical indices in sorted, merged rows, or decline certification."""
    try:
        return _canonical(rows)
    except (_Uncertified, OverflowError):
        return None
