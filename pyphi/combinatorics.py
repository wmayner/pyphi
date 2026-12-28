# combinatorics.py
"""Counts of subsets and partitions, and sums over subsets.

The sums over subsets give the total φ of the relations among many distinctions without
listing the relations (:mod:`pyphi.relations`). The numbers of partitions help to
predict how long an analysis will take.

The number of subsets grows as a power of two, and soon becomes too large for a float.
The sums are therefore computed with exact integers (:func:`to_integer`) and rounded only
once, at the end. A sum that is itself too large for a float is given as a *mantissa*
``m`` and an *exponent* ``e``, which stand for ``m × 2**e``, or as ``inf``.
"""

from __future__ import annotations

import itertools
import math
import operator
import sys
from collections import Counter
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi.cache import cache


def pair_indices(n: int, m: int | None = None, k: int = 0) -> Generator[tuple[int, int]]:
    """Yield the pairs of indices in the upper triangle of a matrix.

    These are the pairs ``(i, j)`` with ``j >= i + k``. ``i`` is below the smaller of the
    two dimensions and ``j`` is below the larger.

    Parameters
    ----------
    n : int
        One dimension of the matrix.
    m : int, optional
        The other dimension. By default the matrix is square.
    k : int, optional
        How far above the diagonal to start. The default, 0, includes the pairs
        ``(i, i)``, and 1 leaves them out.

    Yields
    ------
    tuple of int
        A pair of indices.
    """
    if m is None:
        m = n
    n, m = sorted([n, m])
    for i in range(n):
        for j in range(i + k, m):
            yield i, j


def pairs(seq: Sequence, k: int = 0) -> Generator[tuple[Any, Any]]:
    """Yield the pairs of elements of a sequence, each pair in one order only.

    Parameters
    ----------
    seq : sequence
        The elements.
    k : int, optional
        The smallest distance between the positions of the two elements. The default, 0,
        includes the pairs of an element with itself, and 1 leaves them out.

    Yields
    ------
    tuple
        Two elements, in the order of the sequence.
    """
    for i, j in pair_indices(len(seq), k=k):
        yield seq[i], seq[j]


def _encode_set_bitmasks(sets: Sequence[frozenset]) -> list[int]:
    """Return each set as an integer with one bit for each element of their union."""
    elem_to_bit: dict[Any, int] = {}
    masks: list[int] = []
    for s in sets:
        mask = 0
        for elem in s:
            bit = elem_to_bit.get(elem)
            if bit is None:
                bit = 1 << len(elem_to_bit)
                elem_to_bit[elem] = bit
            mask |= bit
        masks.append(mask)
    return masks


def combinations_with_nonempty_intersection(
    sets: Sequence[frozenset],
    min_size: int = 0,
    max_size: int | None = None,
) -> Generator[frozenset[int]]:
    """Yield the combinations of two or more sets that have an element in common.

    Parameters
    ----------
    sets : sequence of frozenset
        The sets.
    min_size : int, optional
        The smallest number of sets in a combination. It is never less than 2.
    max_size : int, optional
        The largest number of sets in a combination. By default there is no limit.

    Yields
    ------
    frozenset of int
        The indices in ``sets`` of the sets in one combination.

    Notes
    -----
    A set can only make an intersection smaller, so once the sets of a combination have
    nothing in common, the combinations that contain it are skipped.
    """
    n = len(sets)
    effective_min = max(2, min_size)
    upper = n if max_size is None else min(n, max_size)
    if upper < effective_min:
        return

    masks = _encode_set_bitmasks(sets)

    def _extend(
        start: int, chosen: list[int], running: int
    ) -> Generator[frozenset[int]]:
        size = len(chosen)
        if size >= effective_min:
            yield frozenset(chosen)
        if size >= upper:
            return
        for i in range(start, n):
            new_running = running & masks[i]
            if new_running:
                chosen.append(i)
                yield from _extend(i + 1, chosen, new_running)
                chosen.pop()

    for i in range(n):
        if masks[i]:
            yield from _extend(i + 1, [i], masks[i])


def num_subsets_larger_than_one_element(n: int) -> int:
    """Return the number of subsets of ``n`` elements that have more than one element.

    It is ``2**n − n − 1``: all subsets except the ``n`` single elements and the empty
    set.

    Parameters
    ----------
    n : int
        The number of elements.

    Returns
    -------
    int
        The number of subsets.

    Raises
    ------
    ValueError
        If ``n`` is negative.
    """
    if n < 0:
        raise ValueError(f"n must be nonnegative; got {n}")
    return (1 << n) - n - 1


# Every finite float is an integer multiple of 2**-1074, the smallest positive float.
_BINARY_SCALE = sys.float_info.mant_dig - sys.float_info.min_exp


def to_integer(value: float) -> int:
    """Return a float as an integer multiple of 2⁻¹⁰⁷⁴, without rounding.

    Every finite float is such a multiple. Sums of these integers, also times numbers of
    subsets that are too large for a float, are therefore exact. :func:`to_float` rounds
    the result once.

    Examples
    --------
    >>> to_float(to_integer(0.1) + to_integer(0.2) + to_integer(0.3))
    0.6
    >>> 0.1 + 0.2 + 0.3
    0.6000000000000001
    """
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << _BINARY_SCALE + 1 - denominator.bit_length()


def to_float(total: int, divisor: int = 1) -> float:
    """Return the float nearest to a sum from :func:`to_integer`, divided by an integer.

    It is ``inf`` if the sum is too large for a float.
    """
    try:
        return total / (divisor << _BINARY_SCALE)
    except OverflowError:
        return math.inf


def to_scaled(total: int) -> tuple[float, int]:
    """Return a sum from :func:`to_integer` as a mantissa and an exponent.

    Parameters
    ----------
    total : int
        The sum, which must not be negative.

    Returns
    -------
    tuple of (float, int)
        ``(m, e)``, where ``m × 2**e`` is the sum rounded to 53 bits and
        ``0.5 ≤ m < 1``. It is ``(0.0, 0)`` if the sum is 0.
    """
    if not total:
        return 0.0, 0
    size = total.bit_length()
    mantissa, exponent = math.frexp(total / (1 << size))
    return mantissa, exponent + size - _BINARY_SCALE


type Score = float | tuple[float, int]


def comparable_scores(scores: Iterable[Score]) -> list[float]:
    """Return scores in a form in which the largest one can be found.

    Parameters
    ----------
    scores : iterable of float or tuple of (float, int)
        The scores, which must not be negative. Each is a number, or a mantissa and an
        exponent as :func:`to_scaled` returns them.

    Returns
    -------
    list of float
        The scores. If the largest is too large for a float, all are divided by the same
        power of two.

    Raises
    ------
    ValueError
        If a score is not finite.

    Notes
    -----
    After such a division the largest score is still above 1. A comparison then depends
    on its relative tolerance and not on its absolute one, so different scores do not
    count as equal just because they were made smaller.
    """
    parts = [s if isinstance(s, tuple) else math.frexp(s) for s in scores]
    if any(not math.isfinite(m) for m, _ in parts):
        raise ValueError(
            "A nonfinite score requires a finite scaled total for comparison"
        )
    top = max((e for _, e in parts), default=0)
    shift = max(0, top - 1023)
    return [math.ldexp(m, e - shift) for m, e in parts]


def sum_of_minima(values: Iterable[int]) -> int:
    """Return the sum of the smallest value of every subset with more than one element.

    Parameters
    ----------
    values : iterable of int
        The values. For floats, use :func:`to_integer`.

    Notes
    -----
    In ascending order v₁ ≤ … ≤ vₙ, the value vᵢ is the smallest in each subset that
    consists of it and at least one of the n − i values after it. The sum is therefore
    Σᵢ vᵢ · (2ⁿ⁻ⁱ − 1).
    """
    ordered = sorted(values)
    total = 0
    # Adding to a very large integer takes long, so do it once for every 1,000 values.
    for block in itertools.batched(ordered, 1000, strict=False):
        part = 0
        for value in block:
            part = 2 * part + value
        total = (total << len(block)) + part
    return total - sum(ordered)


def sums_of_minima_by_size(values: Iterable[int]) -> dict[int, int]:
    """Return the sum of the smallest value of every subset, for each subset size.

    Parameters
    ----------
    values : iterable of int
        The values. For floats, use :func:`to_integer`.

    Returns
    -------
    dict of int to int
        The sum for each number of elements from 2.

    Notes
    -----
    In the notation of :func:`sum_of_minima`, the value vᵢ is the smallest in C(n − i,
    size − 1) subsets of each size.
    """
    ordered = sorted(values, reverse=True)
    sums = dict.fromkeys(range(2, len(ordered) + 1), 0)
    for above, value in enumerate(ordered):
        term = value
        for others in range(1, above + 1):
            term = term * (above - others + 1) // others
            sums[others + 1] += term
    return sums


# For larger suffixes, the least nonzero increment times 2**(t-2)
# overflows even after division by sys.maxsize. All terms are nonnegative.
_MAX_SUFFIX = _BINARY_SCALE + sys.float_info.max_exp + sys.maxsize.bit_length() + 2


def _share_denominator(size: int) -> int:
    """Return an integer that every possible subset size divides."""
    return math.lcm(*range(2, min(size, _MAX_SUFFIX) + 1))


def _subset_totals(
    values: Sequence[int],
    marked: Sequence[bool] | None = None,
    *,
    denominator: int | None = None,
) -> Generator[tuple[int, int]]:
    """Yield each value's index and the sum of ``min(S)`` over subsets that contain it.

    Only subsets with more than one element count, and only those with at least one
    marked value if ``marked`` is given. If ``denominator`` is given, each minimum is
    divided by the number of elements in its subset. ``denominator`` must then be a
    multiple of every subset size (:func:`_share_denominator`), and the sums are
    multiplied by it.

    The values are integers from :func:`to_integer`, and so are the sums. Equal values
    have equal sums whatever their order.

    Notes
    -----
    Sort the values in ascending order. The increase from one value to the next
    contributes to every subset of the ``t`` values from there on. Each of these values
    belongs to ``2**(t − 1) − 1`` such subsets, and its equal shares of their minima add
    up to ``(2**t − 1 − t) / t`` times the increase.
    """
    n = len(values)
    remaining = 0 if marked is None else int(sum(marked))
    if marked is not None and not remaining:
        return
    previous = prefix = restricted = 0
    overflow = (denominator or 1) << (_BINARY_SCALE + sys.float_info.max_exp)
    order = sorted(range(n), key=values.__getitem__)
    for pos, i in enumerate(order):
        # Equal values are treated as one group.
        if pos == 0 or values[i] != previous:
            delta = values[i] - previous
            previous = values[i]
            t = min(n - pos, _MAX_SUFFIX)
            if denominator is not None:
                share = delta * (denominator // t)
                prefix += (share << t) - share * (t + 1)
            else:
                inclusive = delta << (t - 1)
                prefix += inclusive - delta
                if remaining:
                    restricted += inclusive - (delta << max(0, t - 1 - remaining))
            # Subsequent increments are nonnegative. Once every remaining
            # answer is infinite we need no more products for this group.
            if prefix >= overflow and (marked is None or restricted >= overflow):
                for j in order[pos:]:
                    yield j, overflow
                return
        if marked is None or marked[i]:
            yield i, prefix
            if marked is not None:
                remaining -= 1
        else:
            yield i, restricted


def _shared_with_later(
    sets: Iterable[frozenset], required_prefix: int | None
) -> Iterator[np.ndarray]:
    """Compare each of the first ``required_prefix`` sets with the sets after it.

    Yields a matrix that tells which elements of the set (columns) each later set (rows)
    contains.
    """
    sets = list(sets)
    columns = {element: i for i, element in enumerate(frozenset().union(*sets))}
    contains = np.zeros((len(sets), len(columns)), bool)
    for row, elements in zip(contains, sets, strict=True):
        row[[columns[element] for element in elements]] = True
    for i in range(len(sets))[:required_prefix]:
        yield contains[i + 1 :, np.flatnonzero(contains[i])]


def _list_intersections(shared: np.ndarray) -> np.ndarray:
    """Return how many elements the sets of each combination of rows have in common.

    The bits of an index tell which rows are in the combination. The first entry is for
    none of them and counts all elements.
    """
    common = np.ones((1, shared.shape[1]), bool)
    for row in shared:
        common = np.concatenate([common, common & row])
    return common.sum(axis=1)


def _count_subsets(shared: np.ndarray) -> Iterator[tuple[int, int, int]]:
    """Count the subsets of the elements by how many of the rows contain them.

    Yields ``(k, m, number)`` if ``number`` subsets with ``k`` elements are contained in
    exactly ``m`` rows.
    """
    rows, size = shared.shape
    # Each subset is an index whose bits tell which elements are in it.
    containing = np.bincount(shared @ (1 << np.arange(size)), minlength=1 << size)
    for bit in range(size):
        # A row with this element also contains the subsets without it.
        halves = containing.reshape(-1, 2, 1 << bit)
        halves[:, 0] += halves[:, 1]
    sizes = np.bitwise_count(np.arange(1 << size)).astype(np.int64)
    table = np.bincount(sizes * (rows + 1) + containing)
    cells = np.flatnonzero(table)
    for cell, number in zip(cells.tolist(), table[cells].tolist(), strict=True):
        k, m = divmod(cell, rows + 1)
        yield k, m, number


def intersection_sizes(
    sets: Iterable[frozenset], *, required_prefix: int | None = None
) -> Iterator[list[int]]:
    """Count the combinations of two or more sets by the size of their intersection.

    Each combination is counted at the first of its sets.

    Parameters
    ----------
    sets : iterable of frozenset
        The sets. Equal sets count as different members of a combination.
    required_prefix : int, optional
        If given, count only the combinations that include at least one of the first
        ``required_prefix`` sets.

    Yields
    ------
    list of int
        For each set, or each of the first ``required_prefix``, how many of its
        combinations with later sets have 0, 1, 2, … elements in common.

    Notes
    -----
    For each set, either all combinations of the later sets are listed, or all subsets of
    the set, whichever are fewer. If ``m`` later sets contain a subset ``P``, then
    ``2**m − 1`` combinations have an intersection that contains ``P``. For all subsets
    of ``k`` elements together, this is ``Σ_s C(s, k) N_s``, where ``N_s`` combinations
    have exactly ``s`` elements in common. Inclusion and exclusion gives each ``N_s``.
    """
    for shared in _shared_with_later(sets, required_prefix):
        num_later, size = shared.shape
        if num_later <= size:
            common = _list_intersections(shared)[1:]
            yield np.bincount(common, minlength=size + 1).tolist()
            continue
        containing = [0] * (size + 1)
        for k, m, number in _count_subsets(shared):
            containing[k] += number * ((1 << m) - 1)
        yield [
            sum(
                (-1) ** (k - s) * math.comb(k, s) * containing[k]
                for k in range(s, size + 1)
            )
            for s in range(size + 1)
        ]


def num_intersecting_combinations(
    sets: Iterable[frozenset], *, required_prefix: int | None = None
) -> int:
    """Return how many combinations of two or more sets have an element in common.

    Parameters
    ----------
    sets, required_prefix
        As for :func:`intersection_sizes`.
    """
    return sum(
        sum(numbers[1:])
        for numbers in intersection_sizes(sets, required_prefix=required_prefix)
    )


def num_intersecting_combinations_by_size(
    sets: Iterable[frozenset], *, required_prefix: int | None = None
) -> dict[int, int]:
    """Count the combinations that have an element in common by their number of sets.

    Parameters
    ----------
    sets, required_prefix
        As for :func:`intersection_sizes`.

    Returns
    -------
    dict of int to int
        For each number of sets, starting at two, how many combinations there are.
        Numbers without any are left out.
    """
    # {number of later sets: combinations with an element in common}
    counts: Counter[int] = Counter()
    # {m: Σ (−1)^(|P|−1) over the nonempty subsets P that m later sets contain}
    signed: Counter[int] = Counter()
    for shared in _shared_with_later(sets, required_prefix):
        num_later, size = shared.shape
        if num_later <= size:
            intersecting = np.flatnonzero(_list_intersections(shared))
            numbers = np.bincount(np.bitwise_count(intersecting)).tolist()
            counts.update(dict(enumerate(numbers)))
        else:
            for k, m, number in _count_subsets(shared):
                if k:
                    signed[m] += number if k % 2 else -number
    for n in range(1, max(signed, default=0) + 1):
        counts[n] += sum(number * math.comb(m, n) for m, number in signed.items())
    return {n + 1: counts[n] for n in sorted(counts) if n and counts[n]}


def _set_partition_order(
    labels: Sequence[int],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Return a partition's position in the :func:`set_partitions` order, and its parts.

    ``labels`` gives the part of each unit. The position is a tuple of integers, one for
    each unit from the second-last to the first, that says which part the unit is put in.
    Such tuples compare in the order in which :func:`set_partitions` yields the
    partitions.
    """
    indices: dict[int, int] = {}
    blocks: list[list[int]] = []
    choices = []
    for unit in range(len(labels) - 1, -1, -1):
        label = labels[unit]
        index = indices.get(label)
        if index is None:
            choices.append(len(blocks))
            indices[label] = len(blocks)
            blocks.append([unit])
        else:
            choices.append(len(blocks) - 1 - index)
            blocks[index].append(unit)
    return tuple(choices[1:]), tuple(tuple(reversed(b)) for b in reversed(blocks))


# From stackoverflow.com/questions/19368375/set-partitions-in-python
def _set_partitions(
    collection: Sequence[Any], max_blocks: int
) -> Generator[list[list[Any]]]:
    """Yield the partitions for :func:`set_partitions`."""
    collection = list(collection)

    if not collection or max_blocks < 1:
        return

    if len(collection) == 1:
        yield [collection]
        return

    first = collection[0]
    for smaller in _set_partitions(collection[1:], max_blocks):
        for n, subset in enumerate(smaller):
            yield [*smaller[:n], [first, *subset], *smaller[n + 1 :]]
        if len(smaller) < max_blocks:
            yield [[first], *smaller]


def set_partitions(
    collection: Sequence[Any], nontrivial: bool = False, *, max_blocks: int | None = None
) -> Generator[list[list[Any]]] | itertools.islice[list[list[Any]]]:
    """Return every way to divide a collection into nonempty parts.

    Parameters
    ----------
    collection : sequence
        The elements.
    nontrivial : bool, optional
        Whether to leave out the partition that has only one part. The default is to
        include it.
    max_blocks : int, optional
        The largest number of parts. By default there is no limit. A limit does not
        change the order of the partitions.

    Returns
    -------
    iterator of list of list
        The partitions. Each is a list of parts, and each part is a list of elements.

    Examples
    --------
    >>> list(set_partitions(range(3)))  # doctest: +NORMALIZE_WHITESPACE
    [[[0, 1, 2]],
     [[0], [1, 2]],
     [[0, 1], [2]],
     [[1], [0, 2]],
     [[0], [1], [2]]]
    """
    limit = sys.maxsize if max_blocks is None else operator.index(max_blocks)
    partitions = _set_partitions(collection, limit)
    if nontrivial:
        return itertools.islice(partitions, 1, None)
    return partitions


@cache(maxsize=256)
def stirling_second_row(n: int) -> tuple[int, ...]:
    """Return how many partitions of ``n`` elements have each possible number of parts.

    These are the Stirling numbers of the second kind. No part is empty.

    Parameters
    ----------
    n : int
        The number of elements.

    Returns
    -------
    tuple of int
        The number of partitions into ``k`` parts at index ``k``, for ``k`` from 0 to
        ``n``.

    Raises
    ------
    ValueError
        If ``n`` is negative.
    """
    if n < 0:
        raise ValueError(f"n must be nonnegative; got {n}")
    row = [0] * (n + 1)
    row[0] = 1
    for i in range(1, n + 1):
        for k in range(i, 0, -1):
            row[k] = k * row[k] + row[k - 1]
        row[0] = 0
    return tuple(row)


def stirling_second(n: int, k: int) -> int:
    """Return the number of ways to divide ``n`` elements into ``k`` nonempty parts.

    This is the Stirling number of the second kind, S(n, k).

    Parameters
    ----------
    n : int
        The number of elements.
    k : int
        The number of parts.

    Returns
    -------
    int
        The number of ways, which is 0 if ``n`` or ``k`` is negative.
    """
    if n < 0 or k < 0 or k > n:
        return 0
    return stirling_second_row(n)[k]


@cache(maxsize=512)
def joint_partition_count(m: int, p: int) -> int:
    """Return the number of partitions of a mechanism and its purview into any parts.

    This is how many :func:`pyphi.partition.all_joint_partitions` yields.

    Parameters
    ----------
    m : int
        The number of units in the mechanism.
    p : int
        The number of units in the purview.

    Returns
    -------
    int
        The number of partitions, which is 0 if ``m`` or ``p`` is 0.

    Raises
    ------
    ValueError
        If ``m`` or ``p`` is negative.
    """
    if m < 0 or p < 0:
        raise ValueError(f"m and p must be nonnegative; got ({m}, {p})")
    if not m or not p:
        return 0
    return sum(
        stirling_second(m + 1, b + 1) * stirling_second(p + 1, b + 1) * math.factorial(b)
        for b in range(min(m, p) + 1)
    ) - (2**p - 1)


def joint_bipartition_count(m: int, p: int) -> int:
    """Return the number of partitions of a mechanism and its purview into two parts.

    This is how many :func:`pyphi.partition.joint_bipartitions` yields.

    Parameters
    ----------
    m : int
        The number of units in the mechanism.
    p : int
        The number of units in the purview.

    Returns
    -------
    int
        The number of partitions, which is 0 if ``m`` or ``p`` is 0.

    Raises
    ------
    ValueError
        If ``m`` or ``p`` is negative.
    """
    if m < 0 or p < 0:
        raise ValueError(f"m and p must be nonnegative; got ({m}, {p})")
    return (1 << (m + p - 1)) - 1 if m and p else 0


def wedge_tripartition_count(m: int, p: int) -> int:
    """Return the number of wedge tripartitions of a mechanism and its purview.

    This is how many :func:`pyphi.partition.wedge_tripartitions` yields.

    Parameters
    ----------
    m : int
        The number of units in the mechanism.
    p : int
        The number of units in the purview.

    Returns
    -------
    int
        The number of partitions, which is 0 if ``m`` or ``p`` is 0.

    Raises
    ------
    ValueError
        If ``m`` or ``p`` is negative.
    """
    if m < 0 or p < 0:
        raise ValueError(f"m and p must be nonnegative; got ({m}, {p})")
    return ((1 << (m - 1)) - 1) * (3**p - 1) + 1 if m and p else 0


def directed_set_partition_count(n: int, *, include_total: bool = False) -> int:
    """Return the number of partitions of a system that IIT 4.0 considers.

    This is how many :func:`pyphi.partition.directed_set_partitions` yields.

    Parameters
    ----------
    n : int
        The number of units in the system.
    include_total : bool, optional
        Whether to count the partition that severs every connection, including those of
        units to themselves. The default is to count it only for a single unit. In an
        analysis, ``config.formalism.iit.system_partition_include_total`` has this role.

    Returns
    -------
    int
        The number of partitions.

    Raises
    ------
    ValueError
        If ``n`` is negative.
    """
    if n < 0:
        raise ValueError(f"n must be nonnegative; got {n}")
    return int(n == 1 or include_total) + sum(
        stirling_second(n, k) * (3**k - (1 << (k + 1)) + 2) for k in range(2, n + 1)
    )
