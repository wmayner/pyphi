# combinatorics.py
"""Combinatorial utilities."""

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
    """Yield index pairs ``(i, j)`` with ``0 <= i < min(n, m)`` and ``j >= i + k``.

    Parameters
    ----------
    n : int
        First dimension (or sole dimension when ``m`` is ``None``).
    m : int, optional
        Second dimension. Defaults to ``n``.
    k : int, optional
        Diagonal offset (default ``0``, which includes ``(i, i)``; pass ``1``
        for strictly upper-triangular pairs ``i < j``).

    Yields
    ------
    tuple[int, int]
        Index pairs ``(i, j)``.
    """
    if m is None:
        m = n
    n, m = sorted([n, m])
    for i in range(n):
        for j in range(i + k, m):
            yield i, j


def pairs(seq: Sequence, k: int = 0) -> Generator[tuple[Any, Any]]:
    """Yield unordered pairs ``(seq[i], seq[j])`` with ``j >= i + k``.

    Note that this is *not* the Cartesian product; pass ``k=1`` to omit
    self-pairs ``(seq[i], seq[i])``.

    Parameters
    ----------
    seq : Sequence
        Sequence of elements to pair.
    k : int, optional
        Minimum index separation ``j - i`` (default ``0``).

    Yields
    ------
    tuple[Any, Any]
        Pairs of elements from ``seq``.
    """
    for i, j in pair_indices(len(seq), k=k):
        yield seq[i], seq[j]


def _encode_set_bitmasks(sets: Sequence[frozenset]) -> list[int]:
    """Encode a sequence of sets as integer bitmasks over their element union."""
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
    """Yield index-combinations whose set-intersection is nonempty.

    Each yielded ``frozenset`` holds indices ``i`` into ``sets`` such that the
    intersection of the corresponding sets is nonempty. Combinations are
    enumerated by depth-first search over bitmask-encoded sets in increasing
    index order, pruning a whole subtree as soon as the running intersection
    becomes empty (sound because intersection is monotone non-increasing under
    adding elements). Singletons are never yielded; the effective minimum size
    is ``max(2, min_size)``.

    Parameters
    ----------
    sets : Sequence[frozenset]
        The sets to consider. They must be ``frozenset`` instances.
    min_size : int
        The minimum size of the combinations to yield (default 0).
    max_size : int or None
        The maximum size of the combinations to yield. If ``None`` (the
        default), there is no upper bound.
    required_prefix : int or None, optional
        If given, yield only combinations containing at least one index in
        ``range(required_prefix)`` without exploring combinations outside that
        prefix.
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
    """Return the number of subsets on N elements with size >1.

    ::

        |X| = |P(n)| - |{S ∈ P(n) | |S| = 1}| - |{S ∈ P(n) | |S| = 0}|
            = 2^n    - (n choose 1)             - |{ø}|
            = 2^n    - n                        - 1
    """
    if n < 0:
        raise ValueError(f"n must be nonnegative; got {n}")
    return (1 << n) - n - 1


def saturating_pow2(exponents: Any) -> np.ndarray:
    """Return ``2.0 ** exponents`` in float64, saturating to ``inf``.

    Powers are exact for integer exponents through 1023 (every power of two
    in float64's range is exactly representable) and saturate to ``inf``
    beyond — a valid, uninformative ceiling — without raising or warning.
    Callers must mask values that may not multiply an infinite count (a zero
    value contributes zero, not ``0 × inf = nan``). A count that saturates
    here makes any product with it infinite even when the product itself is
    representable; sums of such products are evaluated with
    :class:`ScaledSum` instead.
    """
    with np.errstate(over="ignore"):
        return 2.0 ** np.asarray(exponents, dtype=float)


#: Width of the first pass before checking whether tails can affect rounding.
_SCALED_SUM_GUARD_BITS = 256


def _round_scaled(total: int, low: int) -> tuple[float, int]:
    """Return ``total × 2**low`` as ``(mantissa, exponent)``, correctly rounded.

    The integer is reduced to 64 bits with a sticky bit recording whether any
    discarded bit was set, so that the conversion to float rounds the exact
    value to nearest, ties to even.
    """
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
    """Round a signed dyadic sum without allocating across exponent gaps."""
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
    """Leave room for frexp exponents when adding shifts in machine integers."""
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
    """An accumulator for ``Σ value × coefficient × 2**shift``, rounded once.

    Closed-form sums over subsets multiply floats by counts such as
    ``2**k − 1`` or binomial coefficients, which outgrow float64 long before
    the sums stop being meaningful. This accumulator keeps every term as an
    exact integer significand and binary exponent, adds the terms in integer
    arithmetic, and rounds the total once, returning it as a mantissa and a
    base-2 exponent of unbounded size.

    Notes
    -----
    A first pass keeps 256 bits starting at the largest term and bounds
    the discarded tails. If the ends of that interval round differently,
    the sum is recomputed in sparse signed blocks. This preserves small
    terms through cancellation and resolves rounding ties even across
    large gaps between exponents.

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
        """Add the terms ``values[i] × coefficients[i] × 2**shifts[i]``.

        Parameters
        ----------
        values : array_like of float
            The finite float factor of each term.
        shifts : int or array_like of int, optional
            The binary exponent of each term's power-of-two factor: one for
            all terms, or one per term.
        coefficients : Iterable[int], optional
            An integer factor of any size for each term. When omitted every
            coefficient is 1 and the terms are handled in vectorized form.

        Raises
        ------
        ValueError
            If ``coefficients`` is given and a value is not finite, or the
            number of coefficients differs from the number of values; no
            term is added in either case. Without ``coefficients``, values
            are checked for finiteness in :meth:`result`.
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
        """Return the total as ``(mantissa, exponent)``.

        Returns
        -------
        tuple[float, int]
            ``(m, e)`` with total = ``m × 2**e`` and ``0.5 ≤ |m| < 1``, or
            ``(0.0, 0)`` when the total is zero.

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

    A magnitude beyond float64 range saturates to ``±inf`` without raising
    or warning, the policy for every closed-form subset sum in this module:
    a total beyond float64 range is reported as ``inf``, and a total within
    range is reported exactly even when the counts it is built from are not
    representable.
    """
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


type Score = float | tuple[float, int]


def comparable_scores(scores: Iterable[Score]) -> list[float]:
    """Put nonnegative scores on a common scale for selecting the maximum.

    Retain absolute tolerance in original units for ordinary values. When
    the maximum could overflow, shift everything by a common power of two.
    The largest score stays at least one, so relative tolerance governs
    membership in the maximum tier on both scales.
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
    """Return ``log₂(mantissa × 2**exponent)`` for a non-negative scaled value.

    Zero maps to ``-inf``. A value inside float64 range is converted before
    the logarithm is taken, which keeps full relative accuracy near
    ``log₂ = 0``; a value outside it is evaluated as
    ``exponent + log₂(mantissa)``.
    """
    if mantissa == 0.0:
        return -math.inf
    if -1000 < exponent < 1000:
        return math.log2(math.ldexp(mantissa, exponent))
    return exponent + math.log2(mantissa)


def _ascending(
    values: Any, marked: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Sort ``values`` ascending and count, per position, what ranks above it.

    Returns
    -------
    tuple
        ``(ordered, above, is_marked, marked_above, order)``: the sorted
        values; the number of elements ranked above each position; the
        marks in sorted order and the number of marked elements ranked
        strictly above each position (both ``None`` when ``marked`` is
        ``None``); and the permutation that sorts ``values``. Ties are
        ranked in input order.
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
    """Add to ``total`` the sum of ``min(S)`` over subsets ``S`` with ``|S| > 1``.

    When ``marked`` is given, only the subsets containing at least one
    marked element are summed. ``multiplicity`` scales every added term by a
    positive integer in exact arithmetic (used for multinomial symmetry
    folding).

    Parameters
    ----------
    total : ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    marked : array_like of bool, optional
        Flags aligned with ``values``.
    multiplicity : int, optional
        Positive integer multiplier applied to every term (default ``1``).

    Notes
    -----
    Rank the values ascending, ``v₁ ≤ … ≤ vₙ``, and let ``aᵢ = n − i`` be the
    number of values ranked above position ``i``. A subset has minimum
    ``vᵢ`` exactly when its lowest-ranked member is ``i``, that is, when it
    consists of ``i`` and a non-empty set ``U`` drawn from the ``aᵢ`` higher
    ranks, so the unrestricted sum is ``Σᵢ vᵢ · (2^aᵢ − 1)``. With ``sᵢ`` marked
    values ranked above ``i``, the subset contains a marked element exactly
    when ``i`` is marked or ``U`` contains one; ``2^aᵢ − 2^(aᵢ − sᵢ)`` of
    the sets ``U`` do. The restricted sum is therefore ``Σᵢ vᵢ · cᵢ`` with
    ``cᵢ = 2^aᵢ − 1`` for a marked ``i`` and
    ``cᵢ = 2^(aᵢ − sᵢ) · (2^sᵢ − 1)`` otherwise. Every coefficient is
    non-negative, and a family with no marked element contributes nothing,
    so the restricted sum is never formed as a difference of two larger
    sums.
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
    """Add to ``total`` the sum of ``min(S)`` over subsets ``S`` with ``|S| == size``.

    When ``marked`` is given, only the subsets containing at least one
    marked element are summed.

    Parameters
    ----------
    total : ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    size : int
        The subset size.
    marked : array_like of bool, optional
        Flags aligned with ``values``.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, position
    ``i`` is the minimum of ``C(aᵢ, size − 1)`` subsets of the given size,
    of which ``C(aᵢ − sᵢ, size − 1)`` avoid every marked element when ``i``
    is itself unmarked. The counts are exact integers.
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
    """Add ``min(S)`` sums for every subset size ``2 <= |S| <= len(values)``.

    ``totals[size]`` receives the terms for subsets of size ``size``.
    Equivalent to calling :func:`accumulate_minimum_of_size_among_subsets`
    for each size, but sorts ``values`` once and advances binomial
    coefficients by exact integer recurrence.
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
    """Add ``sign × Σᵢ valuesᵢ · K(aboveᵢ)`` with ``K(a) = Σⱼ C(a, j) / (j + 1)``.

    The sum over ``j`` runs from 1 to ``a`` and equals
    ``(2^(a+1) − a − 2) / (a + 1)`` by the hockey-stick identity; ``K(0)``
    is zero. Each value is divided by ``a + 1`` in floating point (one
    rounding) and the integer numerator is applied exactly.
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
    """Add to ``total`` the sum of ``min(S) / |S|`` over subsets with ``|S| > 1``.

    When ``marked`` is given, only the subsets containing at least one
    marked element are summed.

    Parameters
    ----------
    total : ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    marked : array_like of bool, optional
        Flags aligned with ``values``.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, summing
    ``1 / |S|`` over the subsets whose minimum is at position ``i`` gives
    ``K(aᵢ) = (2^(aᵢ+1) − aᵢ − 2) / (aᵢ + 1)``. Restricted to subsets with
    a marked element, the coefficient is ``K(aᵢ)`` for a marked ``i`` and
    ``K(aᵢ) − K(aᵢ − sᵢ)`` otherwise, which is non-negative because ``K``
    is increasing.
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
    """Add to ``total`` the sum of ``min(S) · |S ∩ M| / |S|`` over subsets
    with ``|S| > 1``, where ``M`` is the set of marked elements.

    Parameters
    ----------
    total : ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    marked : array_like of bool
        Flags aligned with ``values``.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, a subset
    made of ``i`` and ``U`` holds ``[i ∈ M] + |U ∩ M|`` marked elements. Summing
    ``1 / |S|`` over the sets ``U`` gives ``K(aᵢ)`` (see
    :func:`accumulate_minimum_over_size_among_subsets`), and summing it over
    the sets ``U`` that contain one given higher-ranked element gives
    ``L(a) = Σⱼ C(a − 1, j) / (j + 2) = ((a − 1) · 2^a + 1) / (a (a + 1))``,
    with ``j`` from 0 to ``a − 1``. The coefficient of ``vᵢ`` is therefore
    ``[i ∈ M] · K(aᵢ) + sᵢ · L(aᵢ)``, every part of which is non-negative.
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
    """Add to ``total`` the sum of ``min(S)`` over the subsets ``S`` with
    ``|S| > 1`` that contain element ``index``.

    When ``marked`` is given, only the subsets that also contain at least
    one marked element are summed.

    Parameters
    ----------
    total : ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    index : int
        The position in ``values`` of the element every subset must contain.
    marked : array_like of bool, optional
        Flags aligned with ``values``.

    Notes
    -----
    In the notation of :func:`accumulate_minimum_among_subsets`, let ``p``
    be the rank of the required element. A subset containing it has its
    minimum at ``p`` or at a lower rank ``i``, in which case it consists of
    ``i``, ``p`` and a set ``U′`` drawn freely from the other ``aᵢ − 1``
    higher ranks. Without marks the coefficients are ``2^(aᵢ − 1)`` for
    ``i < p`` and ``2^aₚ − 1`` for ``p``. With marks, and the required
    element itself unmarked, a subset with an unmarked minimum must draw a
    marked element from the higher ranks: ``2^(aᵢ − 1) − 2^(aᵢ − 1 − sᵢ)``
    for ``i < p`` and ``2^aₚ − 2^(aₚ − sₚ)`` for ``p``. All coefficients
    are non-negative.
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
    """Return a common denominator for every possible suffix size."""
    return math.lcm(*range(2, min(size, _MAX_SUFFIX) + 1))


def _density_units(value: float) -> int:
    """Express a finite density in exact binary64 units."""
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
    """Round once after combining all contributions across atoms."""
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
    """Yield each member index and incident sum or share of all subset minima.

    Sort the densities in ascending order. The increment from the previous
    density contributes to every non-singleton subset of the remaining
    suffix of size ``t``. Each member belongs to ``2**(t-1) - 1`` such subsets.
    If a mark is required, an unmarked member must select at least one
    of the remaining marks.

    With a common denominator, split each minimum equally among its
    recipients. By symmetry each receives ``(2**t - 1 - t) / t`` times the
    increment. Accumulating exact multiples of these increments keeps ties
    independent of the order in which equally dense members were visited.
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
    """Return the sum of the minimum of all subsets with size >1 of the values.

    The count that multiplies each value is applied in exact arithmetic
    before the total is converted to a float (see :class:`ScaledSum`), so a
    total within float64 range is returned correctly rounded and a total
    beyond it saturates to ``inf`` (see :func:`scaled_to_float`).
    """
    total = ScaledSum()
    accumulate_minimum_among_subsets(total, values)
    return scaled_to_float(*total.result())


def sum_of_minimum_over_size_among_subsets(
    values: Sequence[float] | np.ndarray,
) -> float:
    """Return the sum of ``min(S) / |S|`` over all subsets ``S`` with size > 1.

    For values sorted ascending as ``v_0 <= ... <= v_{n-1}``, ``v_i`` is the
    minimum of exactly those subsets containing ``i`` whose other elements all
    come from the ``a = n - 1 - i`` larger positions. Summing ``1/|S|`` over
    those subsets gives the closed-form coefficient

        Σ_{k=2}^{a+1} C(a, k-1) / k  =  (2^{a+1} - 1 - (a+1)) / (a+1)

    via the hockey-stick identity, so the result is a sorted dot product.
    This is the apportioned (``φ_r / |r|``) analogue of
    :func:`sum_of_minimum_among_subsets`. Each value is divided by ``a + 1``
    before the exact integer numerator is applied, so a total within float64
    range is returned to within a few units in the last place and a total
    beyond it saturates to ``inf`` (see :func:`scaled_to_float`).
    """
    total = ScaledSum()
    accumulate_minimum_over_size_among_subsets(total, values)
    return scaled_to_float(*total.result())


def sum_of_minimum_of_size_among_subsets(values: Sequence[float], size: int) -> float:
    """Return the sum of ``min(S)`` over all subsets ``S`` with ``|S| == size``.

    For values sorted ascending, the ``i``-th smallest value is the minimum of
    exactly ``C(n − 1 − i, size − 1)`` subsets of size ``size`` (its
    companions must all come from the larger positions), so the result is a
    sorted dot product with binomial coefficients. This is the
    fixed-degree analogue of :func:`sum_of_minimum_among_subsets`. The
    binomial coefficients are exact integers applied before the total is
    converted to a float, so a total within float64 range is returned
    correctly rounded and a total beyond it saturates to ``inf`` (see
    :func:`scaled_to_float`).
    """
    total = ScaledSum()
    accumulate_minimum_of_size_among_subsets(total, values, size)
    return scaled_to_float(*total.result())


def intersection_closure(sets: Iterable[frozenset]) -> set[frozenset]:
    """Return every nonempty intersection of a nonempty subfamily of ``sets``.

    The closure is computed by repeatedly intersecting the frontier with the
    base family until no new element appears. Its size is bounded by ``2``
    raised to the size of the union of all sets, but is typically far smaller
    for structured families.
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
    """Extend an intersection-closed set of nonnegative bitmasks in place.

    Because ``closure`` is already closed under bitwise ``&``, every new
    element in ``cl(closure | added)`` is a nonempty intersection of one or
    more masks in ``added`` with at most one mask from ``closure``. One pass
    of ``added`` against ``closure`` and ``added`` seeds the frontier, and
    subsequent waves only need to intersect the frontier with ``added``.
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
    """Möbius inversion over bitmask intersection closure with multiplicities.

    Maintains inverted bit indices for both ``mask_counts`` and discovered
    strict supersets in ``exact`` so superset lookups run as C-level
    ``set.intersection`` calls (and O(1) lookups for 1-bit masks) rather than
    quadratic scans over the closure.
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
    """Map each intersection-closure element to the number of subfamilies
    whose intersection is exactly that element.

    Subfamilies are index-subsets of ``sets`` of size ≥ 2 (duplicates in
    ``sets`` are distinct members). For a closure element ``P`` with ``m``
    supersets among ``sets``, ``2**m − m − 1`` subfamilies intersect to at
    least ``P``; Möbius inversion down the closure (subtracting the exact
    counts of every strict superset of ``P``) leaves the exact count. Closure
    elements that are never the exact intersection of a size-≥2 subfamily have
    an exact count of zero and are omitted from the result. All counts are
    Python ints.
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
    """Find sets that are not proper subsets of any other set."""
    sets = sorted(map(set, sets), key=len, reverse=True)
    keep: list[set] = []
    for a in sets:
        if all(not a.issubset(b) for b in keep):
            keep.append(a)
    return keep


def _set_partition_order(
    labels: Sequence[int],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Return the order key and blocks for a partition given by unit labels.

    Equal labels put units in the same block. From the last unit back,
    :func:`set_partitions` tries existing blocks in order, then prepends
    a new one. Store the blocks in reverse so each keeps a fixed index.
    The first unit visited has only one choice, omitted from the key.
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
    """Generate set partitions of a collection.

    Parameters
    ----------
    collection : sequence
        Elements to partition.
    nontrivial : bool, optional
        Exclude the partition with a single block.
    max_blocks : int or None, optional
        Generate only partitions with at most this many blocks, in their
        usual order. By default the number of blocks is unrestricted.

    Returns
    -------
    iterator
        Each partition is a list of blocks, each a list of elements.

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
    """Row ``n`` of Stirling numbers of the second kind ``S(n, 0..n)``."""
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
    """Number of partitions of ``n`` labeled elements into ``k`` nonempty blocks."""
    if n < 0 or k < 0 or k > n:
        return 0
    return stirling_second_row(n)[k]


def bell_number(n: int) -> int:
    """Number of set partitions of ``n`` labeled elements (``B_n``)."""
    if n < 0:
        return 0
    return sum(stirling_second_row(n))


@functools.lru_cache(maxsize=512)
def joint_partition_count(m: int, p: int) -> int:
    """Count disintegrating joint partitions of ``m`` mechanism and ``p`` purview units.

    Matches :func:`pyphi.partition.all_joint_partitions` in closed form without
    enumerating partitions.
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
    """Number of joint bipartitions of ``m`` mechanism and ``p`` purview units."""
    if m < 0 or p < 0:
        raise ValueError(f"m and p must be nonnegative; got ({m}, {p})")
    return (1 << (m + p - 1)) - 1 if m and p else 0


def wedge_tripartition_count(m: int, p: int) -> int:
    """Number of wedge tripartitions of ``m`` mechanism and ``p`` purview units."""
    if m < 0 or p < 0:
        raise ValueError(f"m and p must be nonnegative; got ({m}, {p})")
    return ((1 << (m - 1)) - 1) * (3**p - 1) + 1 if m and p else 0


def directed_set_partition_count(n: int, *, include_total: bool = False) -> int:
    """Number of directed set partitions of ``n`` units (closed form)."""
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
