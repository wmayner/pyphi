# combinatorics.py
"""Counts of subsets and partitions, and sums over subsets.

The sums over subsets give the total φ of the relations among many distinctions without
listing the relations (:mod:`pyphi.relations`). The numbers of partitions help to
predict how long an analysis will take.

The number of subsets grows as a power of two, and soon becomes too large for a float.
The sums are therefore computed with exact integers and rounded only once, at the end
(:class:`ScaledSum`). A sum that is itself too large for a float is given as a
*mantissa* ``m`` and an *exponent* ``e``, which stand for ``m × 2**e``, or as ``inf``.
"""

from __future__ import annotations

import functools
import itertools
import math
import operator
import sys
from collections import Counter
from collections import defaultdict
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache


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
    *,
    required_prefix: int | None = None,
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
    required_prefix : int, optional
        If given, yield only the combinations that include at least one of the first
        ``required_prefix`` sets.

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
    start_limit = n if required_prefix is None else min(n, max(0, required_prefix))
    if start_limit == 0:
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

    for i in range(start_limit):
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


def saturating_pow2(exponents: Any) -> np.ndarray:
    """Return powers of two as floats, with ``inf`` for those that are too large.

    Parameters
    ----------
    exponents : array_like
        The exponents. The power is exact for an integer from −1074 to 1023.

    Returns
    -------
    numpy.ndarray
        ``2.0 ** exponents``.

    Notes
    -----
    Multiplying one of these powers by 0 gives ``nan`` if the power is ``inf``, and the
    product with a small number is ``inf`` even if the true product is not too large. Use
    :class:`ScaledSum` to add such products.
    """
    with np.errstate(over="ignore"):
        return 2.0 ** np.asarray(exponents, dtype=float)


#: Width of the first pass before checking whether tails can affect rounding.
_SCALED_SUM_GUARD_BITS = 256


def _round_scaled(total: int, low: int) -> tuple[float, int]:
    """Return ``total × 2**low`` as a mantissa and an exponent, rounded once."""
    if total == 0:
        return 0.0, 0
    magnitude = abs(total)
    excess = max(magnitude.bit_length() - 64, 0)
    if excess:
        sticky = (magnitude & ((1 << excess) - 1)) != 0
        magnitude = (magnitude >> excess) | sticky
    mantissa, exponent = math.frexp(float(magnitude))
    return (mantissa if total > 0 else -mantissa), exponent + excess + low


def _round_sparse(terms: Iterable[tuple[int, int]]) -> tuple[float, int]:
    """Return a sum of integers times powers of two, rounded once.

    Exponents that are far apart do not need a long integer, because the sum is computed
    in separate blocks of 128 bits.
    """
    width = 128
    half = 1 << (width - 1)
    blocks: dict[int, int] = defaultdict(int)
    for significand, exponent in terms:
        if significand:
            index, offset = divmod(exponent, width)
            blocks[index] += significand << offset

    # Balanced digits in [-half, half) let either sign carry across a
    # block boundary without sign-extending through a long empty gap.
    digits = {}
    for start in sorted(blocks):
        index = start
        value = blocks[index]
        while value:
            carry = (value + half) >> width
            digit = value - (carry << width)
            if digit:
                digits[index] = digit
            index += 1
            if index in blocks:
                blocks[index] += carry
                break
            value = carry
    if not digits:
        return 0.0, 0

    # Each nonzero digit dominates all lower ones combined. The leading
    # two blocks therefore retain at least 128 significant bits. The tail
    # is smaller than one low block unit, so only its sign can decide
    # which side of a 53-bit rounding midpoint the sum lies on.
    top = max(digits)
    head = (digits.pop(top) << width) + digits.pop(top - 1, 0)
    tail = digits[max(digits)] if digits else 0
    sticky = (tail > 0) - (tail < 0)
    return _round_scaled((head << 1) + sticky, (top - 1) * width - 1)


def _scaled_shifts(shifts: Any, size: int) -> np.ndarray:
    """Return exponents as an array of integers that can be added to without overflow."""
    if isinstance(shifts, int):
        if shifts == 0:
            return np.zeros(size, dtype=np.int64)
        dtype = np.int64 if -(2**62) <= shifts < 2**62 else object
        return np.full(size, shifts, dtype=dtype)
    array = np.asarray(shifts)
    if array.dtype.kind == "i" and (
        array.dtype.itemsize < 8 or (array.min() >= -(2**62) and array.max() < 2**62)
    ):
        array = array.astype(np.int64, copy=False)
        return array if array.shape == (size,) else np.broadcast_to(array, (size,))
    # Read the original input. NumPy can infer float64 for a mix of large
    # positive and negative integers, losing low bits before addition.
    exact = np.empty(size, dtype=object)
    exact[:] = shifts
    return np.fromiter(map(int, exact), dtype=object, count=size)


class ScaledSum:
    """A sum of terms ``value × coefficient × 2**shift`` that is rounded only once.

    A sum over subsets multiplies floats by numbers of subsets, such as ``2**k − 1`` or a
    binomial coefficient, which can be too large for a float even if the sum is not. This
    class keeps each term as an exact integer times a power of two and adds the integers.
    Its result is the float nearest to the true sum, with an exponent of any size.

    Notes
    -----
    The terms are first added to 256 bits, counted from the largest term. If the
    neglected bits could change the rounded result, the sum is computed again with all
    bits, so small terms are not lost when large ones cancel.

    Examples
    --------
    >>> total = ScaledSum()
    >>> total.add([0.75], shifts=2000)
    >>> total.add([-0.75])
    >>> total.result()
    (0.75, 2000)
    >>> total = ScaledSum()
    >>> total.add([0.5, 0.25], coefficients=[2**70, 3])
    >>> total.result()
    (0.5, 70)
    """

    def __init__(self) -> None:
        self._values: list[np.ndarray] = []
        self._shifts: list[np.ndarray] = []
        self._integer_terms: list[tuple[float, int, int]] = []

    def add(
        self,
        values: Any,
        shifts: Any = 0,
        coefficients: Iterable[int] | None = None,
    ) -> None:
        """Add the terms ``values[i] × coefficients[i] × 2**shifts[i]`` to the sum.

        Parameters
        ----------
        values : array_like of float
            The first factor of each term, which must be finite.
        shifts : int or array_like of int, optional
            The exponent of each term's power of two, either one for all terms or one for
            each. The default is 0.
        coefficients : iterable of int, optional
            An integer factor of any size for each term. By default they are all 1.

        Raises
        ------
        ValueError
            If ``coefficients`` is given and a value is not finite, or if there are more
            coefficients than values or fewer. No term is added then. Without
            ``coefficients``, :meth:`result` checks that the values are finite.
        """
        array = np.asarray(values, dtype=float)
        if array.ndim != 1:
            array = array.reshape(-1)
        if array.size == 0:
            return
        if coefficients is None:
            self._shifts.append(_scaled_shifts(shifts, array.size))
            self._values.append(array)
            return
        if not np.isfinite(array).all():
            raise ValueError("a scaled sum requires finite values")
        # Built in full first, so that a length mismatch adds nothing.
        powers = (
            itertools.repeat(shifts, array.size)
            if isinstance(shifts, int)
            else _scaled_shifts(shifts, array.size).tolist()
        )
        terms = list(zip(array.tolist(), map(int, coefficients), powers, strict=True))
        self._integer_terms.extend(terms)

    def result(self) -> tuple[float, int]:
        """Return the sum as a mantissa and an exponent.

        Returns
        -------
        tuple of (float, int)
            ``(m, e)``, where the sum is ``m × 2**e`` and ``0.5 ≤ |m| < 1``. It is
            ``(0.0, 0)`` if the sum is 0.

        Raises
        ------
        ValueError
            If a value is not finite.
        """
        top: int | None = None
        mantissas = exponents = nonzero = None
        if self._values:
            values = np.concatenate(self._values)
            if not np.isfinite(values).all():
                raise ValueError("a scaled sum requires finite values")
            exponents = np.concatenate(self._shifts)
            mantissas, binary_exponents = np.frexp(values)
            exponents += binary_exponents
            nonzero = mantissas != 0.0
            if nonzero.any():
                top = int(exponents[nonzero].max())
        integer_terms = []
        for value, coefficient, shift in self._integer_terms:
            if not value or not coefficient:
                continue
            mantissa, exponent = math.frexp(value)
            significand = int(math.ldexp(mantissa, 53)) * coefficient
            exponent += shift - 53
            integer_terms.append((significand, exponent))
            bound = exponent + significand.bit_length()
            top = bound if top is None else max(top, bound)
        if top is None:
            return 0.0, 0
        low = top - _SCALED_SUM_GUARD_BITS
        total = 0
        discarded = 0
        if mantissas is not None and exponents is not None and nonzero is not None:
            # A term below 2**low is discarded whole; the rest are truncated
            # there. Only the retained terms reach the Python-level loop.
            keep = np.flatnonzero(nonzero & (exponents > low))
            if keep.size != nonzero.size:
                discarded = int(np.count_nonzero(nonzero)) - keep.size
            significands = np.ldexp(mantissas[keep], 53).astype(np.int64).tolist()
            base = 53 + low
            for significand, exponent in zip(
                significands, exponents[keep].tolist(), strict=True
            ):
                offset = exponent - base
                if offset >= 0:
                    total += significand << offset
                else:
                    total += significand >> -offset
                    discarded += 1
        for significand, exponent in integer_terms:
            offset = exponent - low
            if offset >= 0:
                total += significand << offset
            else:
                discarded += 1
                if exponent + significand.bit_length() > low:
                    total += significand >> -offset
        if discarded:
            # Each omitted or truncated term contributes less than one
            # unit of 2**low in absolute error. Rounding is monotone.
            lower = _round_scaled(total - discarded, low)
            if lower == _round_scaled(total + discarded, low):
                return lower
            if mantissas is None or exponents is None:
                return _round_sparse(integer_terms)
            significands = np.ldexp(mantissas, 53).astype(np.int64).tolist()
            terms = zip(significands, (e - 53 for e in exponents.tolist()), strict=True)
            return _round_sparse(itertools.chain(terms, integer_terms))
        return _round_scaled(total, low)


def scaled_to_float(mantissa: float, exponent: int) -> float:
    """Return ``mantissa × 2**exponent`` as a float.

    Parameters
    ----------
    mantissa : float
        The mantissa.
    exponent : int
        The exponent.

    Returns
    -------
    float
        The product, or positive or negative infinity if it is too large for a float.
    """
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


type Score = float | tuple[float, int]


def comparable_scores(scores: Iterable[Score]) -> list[float]:
    """Return scores in a form in which the largest one can be found.

    Parameters
    ----------
    scores : iterable of float or tuple of (float, int)
        The scores, which must not be negative. Each is a number, or a mantissa and an
        exponent as :meth:`ScaledSum.result` returns them.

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


def scaled_log2(mantissa: float, exponent: int) -> float:
    """Return the base-2 logarithm of ``mantissa × 2**exponent``.

    Parameters
    ----------
    mantissa : float
        The mantissa, which must not be negative.
    exponent : int
        The exponent.

    Returns
    -------
    float
        The logarithm, which is ``-inf`` if the mantissa is 0.
    """
    if mantissa == 0.0:
        return -math.inf
    if -1000 < exponent < 1000:
        return math.log2(math.ldexp(mantissa, exponent))
    return exponent + math.log2(mantissa)


def _ascending(
    values: Any, marked: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Sort values in ascending order, and count the values after each one.

    Returns
    -------
    tuple
        ``(ordered, above, is_marked, marked_above, order)``: the sorted values, the
        number of values after each one, whether each one is marked, the number of marked
        values after it, and the permutation that sorts the values. The third and
        fourth are ``None`` if ``marked`` is. Equal values stay in their original order.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        array = array.reshape(-1)
    order = np.argsort(array, kind="stable")
    above = np.arange(array.size - 1, -1, -1, dtype=np.int64)
    if marked is None:
        return array[order], above, None, None, order
    is_marked = np.asarray(marked, dtype=bool).reshape(-1)[order]
    marked_above = np.cumsum(is_marked[::-1])[::-1] - is_marked
    return array[order], above, is_marked, marked_above, order


def accumulate_minimum_among_subsets(
    total: ScaledSum, values: Any, marked: Any = None, *, multiplicity: int = 1
) -> None:
    """Add the smallest value of every subset with more than one element to a sum.

    The added amount is the sum of ``min(S)`` over all subsets ``S`` of the values with
    ``|S| > 1``. If ``marked`` is given, only the subsets with at least one marked value
    count.

    Parameters
    ----------
    total : ScaledSum
        The sum to add to.
    values : array_like of float
        The values, which must not be negative.
    marked : array_like of bool, optional
        Whether each value is marked.
    multiplicity : int, optional
        A positive integer to multiply the added amount by. The default is 1.

    Raises
    ------
    ValueError
        If ``multiplicity`` is less than 1.

    Notes
    -----
    Sort the values in ascending order, ``v₁ ≤ … ≤ vₙ``, and let ``aᵢ = n − i`` be the
    number of values after position ``i``. The minimum of a subset is ``vᵢ`` if the
    subset consists of ``i`` and a nonempty set ``U`` of later positions, of which there
    are ``2^aᵢ − 1``. The sum over all subsets is therefore ``Σᵢ vᵢ · (2^aᵢ − 1)``.

    Let ``sᵢ`` be the number of marked values after position ``i``. The subset contains a
    marked value if ``i`` is marked or ``U`` contains one, which holds for
    ``2^aᵢ − 2^(aᵢ − sᵢ)`` of the sets ``U``. The sum over these subsets is therefore
    ``Σᵢ vᵢ · cᵢ``, where ``cᵢ = 2^aᵢ − 1`` if ``i`` is marked and
    ``cᵢ = 2^(aᵢ − sᵢ) · (2^sᵢ − 1)`` if not. No coefficient is negative, so the sum is
    not a difference between two larger ones.
    """
    if multiplicity < 1:
        raise ValueError(f"multiplicity must be >= 1; got {multiplicity}")
    ordered, above, is_marked, marked_above, _ = _ascending(values, marked)
    if ordered.size < 2:
        return
    if is_marked is None or marked_above is None:
        pos_vals = ordered[:-1]
        hi_shifts = above[:-1]
        lo_shifts: Any = 0
    else:
        active = (above > 0) & (is_marked | (marked_above > 0))
        pos_vals = ordered[active]
        if pos_vals.size == 0:
            return
        hi_shifts = above[active]
        lo_shifts = np.where(is_marked, 0, above - marked_above)[active]
    neg_vals = -pos_vals
    m = multiplicity
    while m:
        bit = (m & -m).bit_length() - 1
        total.add(pos_vals, shifts=hi_shifts + bit if bit else hi_shifts)
        total.add(neg_vals, shifts=lo_shifts + bit if bit else lo_shifts)
        m &= m - 1


def accumulate_minimum_of_size_among_subsets(
    total: ScaledSum, values: Any, size: int, marked: Any = None
) -> None:
    """Add the smallest value of every subset of a given size to a sum.

    If ``marked`` is given, only the subsets with at least one marked value count.

    Parameters
    ----------
    total : ScaledSum
        The sum to add to.
    values : array_like of float
        The values, which must not be negative.
    size : int
        The number of elements in each subset.
    marked : array_like of bool, optional
        Whether each value is marked.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, the value at position
    ``i`` is the minimum of ``C(aᵢ, size − 1)`` subsets of this size. If ``i`` is not
    marked, ``C(aᵢ − sᵢ, size − 1)`` of these contain no marked value.
    """
    ordered, above, is_marked, marked_above, _ = _ascending(values, marked)
    if size < 1 or size > ordered.size:
        return
    terms = []
    coefficients = []
    for position, value in enumerate(ordered.tolist()):
        count = math.comb(int(above[position]), size - 1)
        if (
            is_marked is not None
            and marked_above is not None
            and not is_marked[position]
        ):
            unmarked_above = int(above[position] - marked_above[position])
            count -= math.comb(unmarked_above, size - 1)
        if count and value:
            terms.append(value)
            coefficients.append(count)
    total.add(terms, coefficients=coefficients)


def accumulate_minimum_by_size_among_subsets(
    totals: Sequence[ScaledSum], values: Any, marked: Any = None
) -> None:
    """Add the smallest value of every subset to a separate sum for each subset size.

    This gives the same results as :func:`accumulate_minimum_of_size_among_subsets` for
    each size from 2, but sorts the values only once.

    Parameters
    ----------
    totals : sequence of ScaledSum
        The sums to add to. ``totals[size]`` receives the subsets of that size. Larger
        subsets are left out.
    values : array_like of float
        The values, which must not be negative.
    marked : array_like of bool, optional
        Whether each value is marked. If given, only the subsets with at least one marked
        value count.
    """
    ordered, above, is_marked, marked_above, _ = _ascending(values, marked)
    n_vals = ordered.size
    max_size = min(n_vals, len(totals) - 1)
    if max_size < 2:
        return
    terms_by_size: list[list[float]] = [[] for _ in range(max_size + 1)]
    coeffs_by_size: list[list[int]] = [[] for _ in range(max_size + 1)]
    for position, value in enumerate(ordered.tolist()):
        if not value:
            continue
        a = int(above[position])
        if a < 1:
            continue
        limit = min(a, max_size - 1)
        unmarked_a = (
            int(a - marked_above[position])
            if is_marked is not None
            and marked_above is not None
            and not is_marked[position]
            else -1
        )
        c_all = 1
        c_unmarked = 1
        for k in range(1, limit + 1):
            c_all = c_all * (a - k + 1) // k
            count = c_all
            if unmarked_a >= 0:
                if k <= unmarked_a:
                    c_unmarked = c_unmarked * (unmarked_a - k + 1) // k
                    count -= c_unmarked
                else:
                    c_unmarked = 0
            if count:
                size = k + 1
                terms_by_size[size].append(value)
                coeffs_by_size[size].append(count)
    for size in range(2, max_size + 1):
        if terms_by_size[size]:
            totals[size].add(terms_by_size[size], coefficients=coeffs_by_size[size])


def _accumulate_inverse_size_weights(
    total: ScaledSum, values: np.ndarray, above: np.ndarray, sign: int = 1
) -> None:
    """Add a weighted sum of ``values`` to a total, as part of a sum over subsets.

    It is ``sign × Σᵢ valuesᵢ · K(aboveᵢ)``, where ``K(a) = Σⱼ C(a, j) / (j + 1)`` and
    ``j`` goes from 1 to ``a``. This equals ``(2^(a+1) − a − 2) / (a + 1)``, because
    ``C(a, j) / (j + 1) = C(a + 1, j + 1) / (a + 1)``. The division is rounded, but the
    multiplication by the integer numerator is exact.
    """
    positive = above > 0
    if not positive.any():
        return
    count = above[positive]
    # Dividing a subnormal density before multiplying by the count can
    # erase a representable sum. Divide the mantissa and carry the scale.
    mantissas, exponents = np.frexp(values[positive])
    weights = sign * mantissas / (count + 1)
    total.add(weights, shifts=exponents + count + 1)
    total.add(weights, shifts=exponents, coefficients=(-(count + 2)).tolist())


def accumulate_minimum_over_size_among_subsets(
    total: ScaledSum, values: Any, marked: Any = None
) -> None:
    """Add ``min(S) / |S|`` for every subset ``S`` with more than one element to a sum.

    If ``marked`` is given, only the subsets with at least one marked value count.

    Parameters
    ----------
    total : ScaledSum
        The sum to add to.
    values : array_like of float
        The values, which must not be negative.
    marked : array_like of bool, optional
        Whether each value is marked.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, the sum of ``1 / |S|``
    over the subsets whose minimum is at position ``i`` is
    ``K(aᵢ) = (2^(aᵢ+1) − aᵢ − 2) / (aᵢ + 1)``. If only the subsets with a marked value
    count, the coefficient of ``vᵢ`` is ``K(aᵢ)`` if ``i`` is marked and
    ``K(aᵢ) − K(aᵢ − sᵢ)`` if not.
    """
    ordered, above, is_marked, marked_above, _ = _ascending(values, marked)
    if ordered.size < 2:
        return
    if is_marked is None or marked_above is None:
        _accumulate_inverse_size_weights(total, ordered, above)
        return
    active = is_marked | (marked_above > 0)
    _accumulate_inverse_size_weights(total, ordered[active], above[active])
    unmarked = active & ~is_marked
    _accumulate_inverse_size_weights(
        total, ordered[unmarked], (above - marked_above)[unmarked], sign=-1
    )


def accumulate_marked_share_of_minimum_among_subsets(
    total: ScaledSum, values: Any, marked: Any
) -> None:
    """Add each subset's minimum, times the marked fraction of the subset, to a sum.

    If each minimum is divided equally among the elements of its subset, the added amount
    is what the marked elements receive. Only subsets with more than one element count.

    Parameters
    ----------
    total : ScaledSum
        The sum to add to.
    values : array_like of float
        The values, which must not be negative.
    marked : array_like of bool
        Whether each value is marked.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, the coefficient of
    ``vᵢ`` is ``K(aᵢ)`` if ``i`` is marked, or else 0, plus ``sᵢ · L(aᵢ)``. ``K`` is
    given in :func:`accumulate_minimum_over_size_among_subsets`. ``L(a)`` is the sum of
    ``1 / |S|`` over the subsets that contain ``i`` and one given later position:
    ``L(a) = Σⱼ C(a − 1, j) / (j + 2) = ((a − 1) · 2^a + 1) / (a (a + 1))``, for ``j``
    from 0 to ``a − 1``.
    """
    ordered, above, is_marked, marked_above, _ = _ascending(values, marked)
    if ordered.size < 2 or is_marked is None or marked_above is None:
        return
    _accumulate_inverse_size_weights(total, ordered[is_marked], above[is_marked])
    shared = marked_above > 0
    if not shared.any():
        return
    count = above[shared]
    mantissas, exponents = np.frexp(ordered[shared])
    weights = mantissas / (count * (count + 1))
    multiplicity = marked_above[shared]
    total.add(
        weights,
        shifts=exponents + count,
        coefficients=(multiplicity * (count - 1)).tolist(),
    )
    total.add(weights, shifts=exponents, coefficients=multiplicity.tolist())


def accumulate_minimum_among_subsets_containing(
    total: ScaledSum, values: Any, index: int, marked: Any = None
) -> None:
    """Add the smallest value of every subset that contains a given element to a sum.

    Only subsets with more than one element count. If ``marked`` is given, they must also
    contain at least one marked value.

    Parameters
    ----------
    total : ScaledSum
        The sum to add to.
    values : array_like of float
        The values, which must not be negative.
    index : int
        The position in ``values`` of the element that every subset contains.
    marked : array_like of bool, optional
        Whether each value is marked.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, let ``p`` be the
    position of the given element after sorting. The minimum is at ``p`` or at an earlier
    position ``i``. In the second case the subset consists of ``i``, ``p`` and any of the
    other ``aᵢ − 1`` later positions. The coefficients are therefore ``2^(aᵢ − 1)`` for
    ``i < p`` and ``2^aₚ − 1`` for ``p``.

    If a marked value is required and the given element is not marked, they are
    ``2^(aᵢ − 1) − 2^(aᵢ − 1 − sᵢ)`` for an unmarked ``i < p`` and ``2^aₚ − 2^(aₚ − sₚ)``
    for ``p``. For a marked ``i < p`` nothing changes.
    """
    ordered, above, is_marked, marked_above, order = _ascending(values, marked)
    if ordered.size < 2:
        return
    position = int(np.flatnonzero(order == index)[0])
    below = slice(0, position)
    own = slice(position, position + 1)
    if is_marked is None or marked_above is None or is_marked[position]:
        total.add(ordered[below], shifts=above[below] - 1)
        if above[position] > 0:
            total.add(ordered[own], shifts=above[own])
            total.add(-ordered[own])
        return
    reaches_mark = is_marked[below] | (marked_above[below] > 0)
    total.add(ordered[below][reaches_mark], shifts=(above[below] - 1)[reaches_mark])
    needs_mark = ~is_marked[below] & (marked_above[below] > 0)
    total.add(
        -ordered[below][needs_mark],
        shifts=(above[below] - 1 - marked_above[below])[needs_mark],
    )
    if marked_above[position] > 0:
        total.add(ordered[own], shifts=above[own])
        total.add(-ordered[own], shifts=(above - marked_above)[own])


# Every finite binary64 density is an integer multiple of 2**-1074.
_BINARY_SCALE = sys.float_info.mant_dig - sys.float_info.min_exp
# For larger suffixes, the least nonzero increment times 2**(t-2)
# overflows even after division by sys.maxsize. All terms are nonnegative.
_MAX_SUFFIX = _BINARY_SCALE + sys.float_info.max_exp + sys.maxsize.bit_length() + 2


def _share_denominator(size: int) -> int:
    """Return an integer that every possible subset size divides."""
    return math.lcm(*range(2, min(size, _MAX_SUFFIX) + 1))


def _density_units(value: float) -> int:
    """Return a float as an exact integer multiple of 2⁻¹⁰⁷⁴.

    This is the smallest positive float.
    """
    if not math.isfinite(value):
        raise ValueError("a scaled sum requires finite values")
    mantissa, exponent = math.frexp(value)
    # Shift the significand in integer arithmetic. A subnormal needs
    # fewer than 53 bits to reach the same binary scale.
    shift = exponent - sys.float_info.min_exp
    if shift < 0:
        return int(math.ldexp(value, _BINARY_SCALE))
    return int(math.ldexp(mantissa, sys.float_info.mant_dig)) << shift


def _rounded_total(units: int, divisor: int) -> float:
    """Return an exact total from :func:`_subset_totals`, divided and rounded once."""
    try:
        return units / (divisor << _BINARY_SCALE)
    except OverflowError:
        return math.inf


def _subset_totals(
    values: Sequence[float],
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

    The sums are exact integer multiples of 2⁻¹⁰⁷⁴, so equal values have equal sums
    whatever their order.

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
        # Group only identical binary64 densities.
        if pos == 0 or values[i] != values[order[pos - 1]]:
            current = _density_units(values[i])
            delta = current - previous
            previous = current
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


def sum_of_minimum_among_subsets(values: Sequence[float] | np.ndarray) -> float:
    """Return the sum of the smallest values of all subsets with more than one element.

    Parameters
    ----------
    values : sequence of float
        The values, which must not be negative.

    Returns
    -------
    float
        The sum of ``min(S)`` over all subsets ``S`` with ``|S| > 1``, or ``inf`` if it
        is too large for a float.
    """
    total = ScaledSum()
    accumulate_minimum_among_subsets(total, values)
    return scaled_to_float(*total.result())


def sum_of_minimum_over_size_among_subsets(
    values: Sequence[float] | np.ndarray,
) -> float:
    """Return the sum of ``min(S) / |S|`` over all subsets with more than one element.

    Parameters
    ----------
    values : sequence of float
        The values, which must not be negative.

    Returns
    -------
    float
        The sum, or ``inf`` if it is too large for a float.
    """
    total = ScaledSum()
    accumulate_minimum_over_size_among_subsets(total, values)
    return scaled_to_float(*total.result())


def sum_of_minimum_of_size_among_subsets(values: Sequence[float], size: int) -> float:
    """Return the sum of the smallest values of all subsets of a given size.

    Parameters
    ----------
    values : sequence of float
        The values, which must not be negative.
    size : int
        The number of elements in each subset.

    Returns
    -------
    float
        The sum, or ``inf`` if it is too large for a float.
    """
    total = ScaledSum()
    accumulate_minimum_of_size_among_subsets(total, values, size)
    return scaled_to_float(*total.result())


def intersection_closure(sets: Iterable[frozenset]) -> set[frozenset]:
    """Return all nonempty sets that are intersections of one or more of the given sets.

    Parameters
    ----------
    sets : iterable of frozenset
        The sets.

    Returns
    -------
    set of frozenset
        The given sets, except an empty one, and their intersections. If the sets have
        ``k`` different elements in all, there can be up to ``2**k − 1``.
    """
    base = [frozenset(s) for s in sets if s]
    closure: set[frozenset] = set()
    frontier = set(base)
    while frontier:
        closure |= frontier
        frontier = {
            intersection
            for p in frontier
            for s in base
            if (intersection := p & s) and intersection not in closure
        }
    return closure


def _update_bitmask_closure(closure: set[int], new_masks: Iterable[int]) -> None:
    """Add sets, given as bit masks, and all their intersections to a set of masks.

    ``closure`` must already contain every intersection of its own elements. It is
    changed in place.
    """
    added = [m for m in dict.fromkeys(new_masks) if m and m not in closure]
    if not added:
        return
    existing = list(closure)
    closure.update(added)
    frontier: set[int] = set()
    for idx, a in enumerate(added):
        for c in existing:
            if (inter := a & c) and inter not in closure:
                frontier.add(inter)
        for b in added[idx + 1 :]:
            if (inter := a & b) and inter not in closure:
                frontier.add(inter)
    while frontier:
        closure |= frontier
        frontier = {
            inter
            for p in frontier
            for a in added
            if (inter := p & a) and inter not in closure
        }


def _bitmask_mobius_counts(
    closure: Iterable[int], mask_counts: Counter[int]
) -> dict[int, int]:
    """Return :func:`exact_intersection_counts` for sets that are given as bit masks.

    The counts of all strict supersets are subtracted from each mask's count (Möbius
    inversion). Indices from each bit to the masks that contain it make the supersets
    quick to find.
    """
    items_by_bit: defaultdict[int, set[int]] = defaultdict(set)
    max_item_bits = 0
    for s in mask_counts:
        b = s.bit_count()
        max_item_bits = max(max_item_bits, b)
        mm = s
        while mm:
            lsb = mm & -mm
            items_by_bit[lsb].add(s)
            mm ^= lsb

    closure_by_bits: defaultdict[int, list[int]] = defaultdict(list)
    for p in closure:
        b = p.bit_count()
        if b <= max_item_bits:
            closure_by_bits[b].append(p)

    exact: dict[int, int] = {}
    exact_by_bit: defaultdict[int, set[int]] = defaultdict(set)
    exact_sum_by_bit: defaultdict[int, int] = defaultdict(int)
    for b in range(max_item_bits, 0, -1):
        p_list = closure_by_bits.get(b)
        if not p_list:
            continue
        newly_added: list[tuple[int, int]] = []
        for p in p_list:
            if b == 1:
                supersets = items_by_bit.get(p)
                if not supersets:
                    continue
                m = sum(mask_counts[s] for s in supersets)
                if m < 2:
                    continue
                sub = exact_sum_by_bit.get(p, 0)
            else:
                bits: list[int] = []
                bit_sets: list[set[int]] = []
                mm = p
                ok = True
                while mm:
                    lsb = mm & -mm
                    bs = items_by_bit.get(lsb)
                    if not bs:
                        ok = False
                        break
                    bits.append(lsb)
                    bit_sets.append(bs)
                    mm ^= lsb
                if not ok:
                    continue
                bit_sets.sort(key=len)
                m = sum(mask_counts[s] for s in bit_sets[0].intersection(*bit_sets[1:]))
                if m < 2:
                    continue
                e_sets = [exact_by_bit.get(lsb) for lsb in bits]
                if all(e_sets):
                    nonempty = [s for s in e_sets if s is not None]
                    nonempty.sort(key=len)
                    sub = sum(exact[q] for q in nonempty[0].intersection(*nonempty[1:]))
                else:
                    sub = 0
            count = ((1 << m) - m - 1) - sub
            if count:
                exact[p] = count
                newly_added.append((p, count))
        for p, count in newly_added:
            mm = p
            while mm:
                lsb = mm & -mm
                exact_by_bit[lsb].add(p)
                exact_sum_by_bit[lsb] += count
                mm ^= lsb
    return exact


def exact_intersection_counts(sets: Sequence[frozenset]) -> dict[frozenset, int]:
    """Return, for each possible intersection, how many combinations of sets have it.

    Parameters
    ----------
    sets : sequence of frozenset
        The sets. Equal sets count as different members of a combination.

    Returns
    -------
    dict of frozenset to int
        The number of combinations of two or more sets whose intersection is exactly this
        set. An intersection that no combination has is left out, as is the empty set.

    Notes
    -----
    If ``m`` of the sets contain ``P``, then ``2**m − m − 1`` combinations have an
    intersection that contains ``P``. Subtracting the counts for all larger intersections
    leaves the combinations whose intersection is exactly ``P`` (Möbius inversion).
    """
    elem_to_bit: dict[Any, int] = {}
    bit_to_elem: list[Any] = []
    mask_counts: Counter[int] = Counter()
    for s in sets:
        if not s:
            continue
        mask = 0
        for elem in s:
            bit = elem_to_bit.get(elem)
            if bit is None:
                bit = 1 << len(bit_to_elem)
                elem_to_bit[elem] = bit
                bit_to_elem.append(elem)
            mask |= bit
        mask_counts[mask] += 1
    if not mask_counts:
        return {}
    closure: set[int] = set()
    _update_bitmask_closure(closure, mask_counts)
    exact_masks = _bitmask_mobius_counts(closure, mask_counts)
    result: dict[frozenset, int] = {}
    for mask, count in exact_masks.items():
        elems = []
        m = mask
        while m:
            lsb = m & -m
            elems.append(bit_to_elem[lsb.bit_length() - 1])
            m ^= lsb
        result[frozenset(elems)] = count
    return result


def only_nonsubsets(sets: Iterable[set]) -> list[set]:
    """Return the sets that are not contained in any other of the given sets.

    Parameters
    ----------
    sets : iterable of set
        The sets.

    Returns
    -------
    list of set
        The sets that are left, from the largest to the smallest. Equal sets are listed
        once.
    """
    sets = sorted(map(set, sets), key=len, reverse=True)
    keep: list[set] = []
    for a in sets:
        if all(not a.issubset(b) for b in keep):
            keep.append(a)
    return keep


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


@functools.lru_cache(maxsize=256)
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


def bell_number(n: int) -> int:
    """Return the number of ways to divide ``n`` elements into nonempty parts.

    This is the Bell number of ``n``.

    Parameters
    ----------
    n : int
        The number of elements.

    Returns
    -------
    int
        The number of ways, which is 0 if ``n`` is negative.
    """
    if n < 0:
        return 0
    return sum(stirling_second_row(n))


@functools.lru_cache(maxsize=512)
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


_register_cache(
    _FunctoolsCacheAdapter("combinatorics.stirling_second_row", stirling_second_row)
)
_register_cache(
    _FunctoolsCacheAdapter("combinatorics.joint_partition_count", joint_partition_count)
)
