"""Choice among tied causes and effects, so that Φ is as large as possible.

If several causes or effects of a mechanism tie, each choice of one cause and
one effect is called a *reading* of the mechanism. The relations of a distinction
depend on the readings of the others, so :func:`choose` chooses a reading for all
mechanisms together, such that the sum of φ over the relations is as large as
possible. A few thousand combinations of readings are compared one by one. For more
than that, a search finds the best combination without comparing them all.

The calculations use integers, so no sum is rounded before it is compared.

Notes
-----
The density of a reading is φ_d divided by the number of unit states in its
cause and effect purviews together. The relations of a distinction with itself
add a term that depends on its own reading only. The rest of the sum can be divided
among unit states: each set of two or more distinctions whose readings all contain
a unit state contributes the smallest density in the set. If k readings that
contain it have at least a certain density, the difference from the next smaller
density counts once for each of the 2ᵏ − k − 1 sets of two or more of them. A unit
state with one of its densities is called a *level* here, and k is the number of
mechanisms that *reach* the level.
"""

import itertools
import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from pyphi import _work
from pyphi import numerics

type Reading = tuple[frozenset[Any], float, float]
type Choice = tuple[int, ...]
type _Table = list[list[tuple[frozenset[Any], int, int]]]

# Up to this many combinations of readings are compared one by one.
_MAX_COMBINATIONS = 4096

# The search gives up after this much work. A unit of work is one mechanism at one
# level, or one reading, in a step of the search. All of it takes about half a minute.
_MAX_WORK = 1 << 24


@dataclass(frozen=True)
class Selection:
    """The readings that were chosen.

    Attributes
    ----------
    method : str
        How they were chosen, as in :attr:`ResolvedDistinctions.resolution_method
        <pyphi.models.distinctions.ResolvedDistinctions.resolution_method>`.
    choice : tuple[int, ...]
        The position of the chosen reading of each mechanism.
    maximizers : list of tuple[int, ...]
        The choices that are proved to give the largest sum. These are all of them if
        every combination was compared, and otherwise at most one.
    nodes : int or None
        The number of steps of the search. None if there was no search.
    work : int or None
        The work that the search did.
    gap : float or None
        The most by which another choice could increase the sum, if the search gave up.
    """

    method: str
    choice: Choice
    maximizers: list[Choice]
    nodes: int | None = None
    work: int | None = None
    gap: float | None = None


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

    table = [[(units, integer(d), integer(s)) for units, d, s in row] for row in rows]
    return table, denominator


def _subsets(k: int) -> int:
    """Return how many sets of two or more can be made from ``k`` elements."""
    return (1 << k) - k - 1


def _sum_of_minima(values: Iterable[int]) -> int:
    """Return the sum of the smallest value over all sets of two or more values."""
    return sum(
        ((1 << rank) - 1) * value
        for rank, value in enumerate(sorted(values, reverse=True))
    )


def _score(table: _Table, choice: Sequence[int]) -> int:
    """Return the sum of φ over the relations for a choice of readings."""
    densities: defaultdict[Any, list[int]] = defaultdict(list)
    total = 0
    for row, j in zip(table, choice, strict=True):
        units, density, self_relation = row[j]
        total += self_relation
        for unit in units:
            densities[unit].append(density)
    return total + sum(map(_sum_of_minima, densities.values()))


def _limits(best: int, denominator: int) -> tuple[int, int]:
    """Return which sums tie with the largest one, and which are larger.

    The first value is the least integer that ties with ``best`` at the configured
    precision. The second is the least integer that can be larger than ``best`` once
    both are rounded to a float.
    """
    # If the quotient is too large for a float, divide it by a power of two. It stays
    # far above one, where the tolerance is relative.
    denominator <<= max(0, best.bit_length() - denominator.bit_length() - 1022)
    largest = best / denominator
    low, high = 0, best
    while low < high:
        middle = (low + high) // 2
        if numerics.eq(middle / denominator, largest):
            high = middle
        else:
            low = middle + 1
    halfway = (Fraction(largest) + Fraction(math.nextafter(largest, math.inf))) / 2
    return low, max(best + 1, math.ceil(halfway * denominator))


def choose(rows: Sequence[Sequence[Reading]]) -> Selection:
    """Choose the readings that give the largest sum of φ over the relations.

    Parameters
    ----------
    rows : Sequence[Sequence[tuple[frozenset, float, float]]]
        For each mechanism, its readings in order, without duplicates. A reading is
        given as the unit states in its cause and effect purviews, its density, and
        the φ of its relation with itself.

    Returns
    -------
    Selection
        The first in order of the choices whose sum ties with the largest at the
        configured precision. If the search gives up, it is the best choice found,
        and the method is ``"greedy"``.
    """
    table, denominator = _integers(rows)
    combinations = math.prod(map(len, table))
    if combinations <= _MAX_COMBINATIONS:
        _work.charge("Composition work units", combinations * len(table))
        choices = list(itertools.product(*(range(len(row)) for row in table)))
        scores = [_score(table, choice) for choice in choices]
        tied, _ = _limits(max(scores), denominator)
        maximizers = [c for c, s in zip(choices, scores, strict=True) if s >= tied]
        method = "exhaustive" if combinations > 1 else "equivalent"
        return Selection(method, maximizers[0], maximizers)

    search = _Search(table, denominator)
    try:
        search.run()
    except _OutOfWork:
        choice = search.choice or _one_at_a_time(table, denominator)
        gap = search.gap(_score(table, choice))
        return Selection("greedy", choice, [], search.nodes, search.work, gap)
    return Selection("exact", search.choice, [search.choice], search.nodes, search.work)


def _one_at_a_time(table: _Table, denominator: int) -> Choice:
    """Choose a reading for one mechanism after another.

    Each mechanism gets the first of the readings that give the largest sum, while the
    later mechanisms still have their first readings.
    """
    choice = [0] * len(table)
    for i, row in enumerate(table):
        if len(row) > 1:
            scores = []
            for choice[i] in range(len(row)):
                scores.append(_score(table, choice))
            tied, _ = _limits(max(scores), denominator)
            choice[i] = next(j for j, score in enumerate(scores) if score >= tied)
    return tuple(choice)


class _OutOfWork(Exception):
    """Raised when the search has done as much work as it may."""


# The mechanisms that may or may not reach a level, each with the readings that do. A
# set of readings is a bit mask.
type _Open = tuple[tuple[int, int], ...]
# The difference in density, how many mechanisms reach the level in any case, how many
# may reach it at most, and those that are open.
type _Level = tuple[int, int, int, _Open]
# An upper bound on the sums, the readings that each mechanism may have, the part of the
# sum that is the same for all choices, and the other levels.
type _Node = tuple[int, tuple[int, ...], int, list[_Level]]


def _positions(mask: int) -> Iterator[int]:
    """Yield the positions of the bits that are set, in ascending order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class _Search:
    """A branch and bound search for the first choice with the largest sum.

    A *node* is a group of choices, given by the readings that each mechanism may have
    and by how many mechanisms may reach each level. The first node has all choices.
    Each step drops a node, if an upper bound on its sums shows that the answer is not in
    it, or divides it into two: in one of them all open mechanisms reach a certain level,
    and in the other at least one does not.

    Attributes
    ----------
    choice : tuple[int, ...]
        The best choice found so far. This is the answer once :meth:`run` has returned.
    tied : int
        The least sum that ties with the largest one found so far.
    larger : int
        The least sum that is larger than that.
    bound : int
        An upper bound on all sums.
    nodes, work : int
        How many steps and how much work were done.
    """

    def __init__(self, table: _Table, denominator: int):
        self.table = table
        self.denominator = denominator
        self.size = sum(map(len, table))
        self.self_relations = [[s for _, _, s in row] for row in table]
        # In any set of distinctions, the smallest density times the number of shared
        # unit states is at most this value of any member.
        self.strengths = [[len(units) * d for units, d, _ in row] for row in table]
        self.bound = _sum_of_minima(map(max, self.strengths))
        self.bound += sum(map(max, self.self_relations))
        self.choice: Choice = ()
        self.largest = -1
        self.tied = self.larger = 0
        self.nodes = self.work = 0
        self.start_over = False
        self.stack: list[_Node] = []

    def gap(self, score: int) -> float | None:
        """Return the most by which a sum can exceed ``score``.

        This is None if it is too large for a float.
        """
        bound = max((bound for bound, *_ in self.stack), default=self.bound)
        if bound <= score:
            return 0.0
        try:
            return math.nextafter((bound - score) / self.denominator, math.inf)
        except OverflowError:
            return None

    def run(self) -> None:
        """Find the answer and store it in ``choice``."""
        levels = self._levels()
        options = tuple((1 << len(row)) - 1 for row in self.table)
        self.stack.append((self.bound, options, 0, levels))
        self._step()
        if not self.stack:
            return
        # The first step finds a much better bound. With it, some readings can be ruled
        # out before the rest of the search.
        self.bound = max(bound for bound, *_ in self.stack)
        options = self._useful(levels)
        self.start_over = True
        while self.stack or self.start_over:
            if self.start_over:
                self.start_over = False
                self.stack = [(self.bound, options, 0, levels)]
            self._step()

    def _spend(self, work: int) -> None:
        """Count work that is about to be done."""
        if self.work + work > _MAX_WORK:
            raise _OutOfWork
        _work.charge("Composition work units", work)
        self.work += work

    def _levels(self) -> list[_Level]:
        """Divide the sum over the relations into levels."""
        by_unit: defaultdict[Any, defaultdict[int, list[tuple[int, int]]]]
        by_unit = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(self.table):
            for j, (units, density, _) in enumerate(row):
                for unit in units:
                    by_unit[unit][i].append((density, j))
        levels: defaultdict[tuple[int, _Open], int] = defaultdict(int)
        for readings in by_unit.values():
            densities = sorted({d for row in readings.values() for d, _ in row})
            # The mechanisms with only one reading are simply counted.
            single = {i for i in readings if len(self.table[i]) == 1}
            fixed = sorted(readings[i][0][0] for i in single)
            others = [(i, row) for i, row in readings.items() if i not in single]
            self._spend(len(fixed) + len(densities) * len(others))
            previous = 0
            for density in densities:
                count = len(fixed) - bisect_left(fixed, density)
                may_reach = []
                for i, row in others:
                    mask = sum(1 << j for d, j in row if d >= density)
                    if mask.bit_count() == len(self.table[i]):
                        count += 1
                    elif mask:
                        may_reach.append((i, mask))
                levels[count, tuple(may_reach)] += density - previous
                previous = density
        return [
            (difference, count, count + len(may_reach), may_reach)
            for (count, may_reach), difference in levels.items()
        ]

    def _useful(self, levels: list[_Level]) -> tuple[int, ...]:
        """Return the readings of each mechanism that can be part of the answer.

        A mechanism that reaches a level together with k others adds 2ᵏ − 1 sets. The
        numbers that k can have give a lower bound on the advantage of one reading over
        another, whatever the readings of the other mechanisms are. The worse of the two
        is not useful if this bound is larger than the tolerance for ties, or if it is
        not negative and the better one comes first.
        """
        # This is an upper bound on the tolerance. Twice the value allows for rounding.
        tolerance = 2 * (self.bound - _limits(self.bound, self.denominator)[0])
        levels_of: defaultdict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for difference, count, limit, may_reach in levels:
            least = difference * ((1 << count) - 1)
            most = difference * ((1 << (limit - 1)) - 1)
            for i, mask in may_reach:
                levels_of[i].append((mask, least, most))

        def advantage(i: int, a: int, b: int) -> int:
            """Return by how much the sum is larger, at least, with a than with b."""
            values = self.self_relations[i]
            return (
                values[a]
                - values[b]
                + sum(
                    least if mask >> a & 1 else -most
                    for mask, least, most in levels_of[i]
                    if (mask >> a ^ mask >> b) & 1
                )
            )

        useful = []
        for i, row in enumerate(self.table):
            best = 0
            for j in range(1, len(row)):
                if advantage(i, j, best) > 0:
                    best = j
            mask = 0
            for j in range(len(row)):
                lead = advantage(i, best, j)
                if lead < 0 or (j <= best and lead <= tolerance):
                    mask |= 1 << j
            useful.append(mask)
        return tuple(useful)

    def _offer(self, choice: Choice) -> None:
        """Compare a choice with the best one found so far."""
        score = _score(self.table, choice)
        if score < self.tied:
            return
        if score >= self.larger:
            previous, self.largest = self.largest, score
            self.tied, self.larger = _limits(score, self.denominator)
            if not self.choice or _score(self.table, self.choice) < self.tied:
                self.choice = choice
                # Nodes may have been dropped because all their choices come after the
                # previous one. If their sums can still tie, they have to be searched.
                self.start_over = previous >= self.tied
        self.choice = min(self.choice, choice)

    def _step(self) -> None:
        """Drop the last node of the stack, or replace it with what is left of it."""
        bound, options, constant, levels = self.stack[-1]
        self._spend(self.size + sum(1 + len(may_reach) for *_, may_reach in levels))
        self.stack.pop()
        self.nodes += 1
        counted = self._count(options, constant, levels)
        if counted is None:
            return
        left, constant, levels = counted
        if left == options:
            bound, left = self._compare(bound, options, constant, levels)
            if left == options:
                self._divide(bound, options, constant, levels)
                return
        if all(left):
            self.stack.append((bound, left, constant, levels))

    @staticmethod
    def _count(
        options: tuple[int, ...], constant: int, levels: list[_Level]
    ) -> tuple[tuple[int, ...], int, list[_Level]] | None:
        """Count the mechanisms that reach each level with every reading they may have.

        If no more may reach a level, the level is added to the constant part, and the
        readings that would reach it are left out. The result is None if more mechanisms
        reach a level than may do so.
        """
        left = list(options)
        remaining: list[_Level] = []
        for difference, certain, limit, may_reach in levels:
            count = certain
            undecided = []
            for i, mask in may_reach:
                reaching = options[i] & mask
                if reaching == options[i]:
                    count += 1
                elif reaching:
                    undecided.append((i, reaching))
            if count > limit:
                return None
            most = min(limit, count + len(undecided))
            if count < most:
                remaining.append((difference, count, most, tuple(undecided)))
            else:
                constant += difference * _subsets(count)
                for i, mask in undecided:
                    left[i] &= ~mask
        return tuple(left), constant, remaining

    def _compare(
        self, bound: int, options: tuple[int, ...], constant: int, levels: list[_Level]
    ) -> tuple[int, tuple[int, ...]]:
        """Compare the sums of a node with the best one found so far.

        Returns an upper bound on the sums, and the readings that can still be part of
        the answer. There are none if the node can be dropped.
        """
        # Each of two upper bounds is a constant and one value for each reading.
        values = [list(row) for row in self.self_relations]
        slopes: defaultdict[tuple[int, int], int] = defaultdict(int)
        for difference, count, limit, may_reach in levels:
            # The number of sets is convex in the number of mechanisms, so it is at most
            # the value on the line through both ends. The line starts at the limit, so
            # rounding its slope down can only raise it.
            most = difference * _subsets(limit)
            slope = (most - difference * _subsets(count)) // (limit - count)
            constant += most - slope * (limit - count)
            for key in may_reach:
                slopes[key] += slope
        for (i, mask), slope in slopes.items():
            for j in _positions(mask):
                values[i][j] += slope
        weakest = _sum_of_minima(
            max(row[j] for j in _positions(mask))
            for mask, row in zip(options, self.strengths, strict=True)
        )
        bounds = []
        for start, rows in ((constant, values), (weakest, self.self_relations)):
            best = tuple(
                max(_positions(mask), key=row.__getitem__)
                for mask, row in zip(options, rows, strict=True)
            )
            total = start + sum(row[j] for row, j in zip(rows, best, strict=True))
            bounds.append((total, rows, best))
        bound = min(bound, *(total for total, _, _ in bounds))
        if bound < self.tied:
            return bound, (0,)
        earliest = tuple((mask & -mask).bit_length() - 1 for mask in options)
        for choice in dict.fromkeys((*(best for _, _, best in bounds), earliest)):
            self._offer(choice)
        if bound < self.tied or (bound < self.larger and earliest >= self.choice):
            return bound, (0,)
        left = list(options)
        for total, rows, best in bounds:
            for i, row in enumerate(rows):
                least = row[best[i]] - (total - self.tied)
                for j in _positions(left[i]):
                    if row[j] < least:
                        left[i] ^= 1 << j
        return bound, tuple(left)

    def _divide(
        self, bound: int, options: tuple[int, ...], constant: int, levels: list[_Level]
    ) -> None:
        """Put the two parts of a node on the stack."""
        parts = list(options)
        free = [level for level in levels if level[2] == level[1] + len(level[3])]
        if free:
            # Take the level at which the last mechanism to reach it adds most.
            *_, branch = max(
                free, key=lambda level: level[0] * ((1 << level[2] - 1) - 1)
            )
            # If one of these mechanisms misses the level, then one misses each other
            # level that takes the same readings of these mechanisms, or fewer.
            readings = dict(branch)
            missed: list[_Level] = []
            for difference, count, limit, may_reach in levels:
                implied = limit == count + len(may_reach) and len(branch) == sum(
                    i in readings and not mask & ~readings[i] for i, mask in may_reach
                )
                missed.append((difference, count, limit - implied, may_reach))
            self.stack.append((bound, options, constant, missed))
            for i, mask in branch:
                parts[i] = mask
        else:
            # Every level has a limit already. Divide the readings of one mechanism.
            i = next(i for i, mask in enumerate(options) if mask.bit_count() > 1)
            one = options[i] & -options[i]
            parts[i] = options[i] ^ one
            self.stack.append((bound, tuple(parts), constant, levels))
            parts[i] = one
        self.stack.append((bound, tuple(parts), constant, levels))
