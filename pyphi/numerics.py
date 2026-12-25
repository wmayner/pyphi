# pyright: strict
# numerics.py
"""Scalar comparisons of φ, Φ, and α values.

Use tolerant comparisons for quantities such as competing positive
purview scores and sensitivity flags. In an exact IIT 4.0 partition
search, close losses are compared using the underlying likelihoods
in :mod:`pyphi.formalism.iit4._partition_scores`. Eligibility then
requires strict positivity.

The tolerance is ``10**-precision``. Comparisons use
``config.numerics.precision`` at call time (default 13) unless a result
supplies the precision recorded when it was computed.
"""

import math

import numpy as np

from .conf import config


def _epsilon(precision: int | None = None) -> float:
    if precision is None:
        precision = config.numerics.precision
    return 10 ** (-int(precision))


def probability_increase(p: float, q: float) -> bool:
    """Return whether p exceeds q beyond relative error, even for rare events."""
    return bool(p > q and not math.isclose(p, q, rel_tol=_epsilon(), abs_tol=0.0))


def eq(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether two values are equal at the given or configured precision."""
    epsilon = _epsilon(precision)
    return math.isclose(x, y, rel_tol=epsilon, abs_tol=epsilon)


def lt(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is less than ``y`` beyond the given or configured
    precision: strictly less and not within the tolerance of equal.

    For the reversed comparisons use ``lt(y, x)`` / ``le(y, x)``.
    """
    # Need ``bool`` to cast from numpy to native Boolean
    return not eq(x, y, precision=precision) and bool(x < y)


def le(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is at most ``y`` at the given or configured precision."""
    # Need ``bool`` to cast from numpy to native Boolean
    return eq(x, y, precision=precision) or bool(x < y)


def is_zero(x: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is zero at the given or configured precision."""
    return eq(x, 0.0, precision=precision)


def is_positive(x: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is positive at the given or configured precision."""
    # Need ``bool`` to cast from numpy to native Boolean
    return not eq(x, 0, precision=precision) and bool(x > 0)


def strictly_positive(x: float) -> bool:
    """Return whether a refined IIT 4.0 loss is strictly positive."""
    return bool(x > 0)


def is_nonpositive(x: float) -> bool:
    """Return whether ``x`` is nonpositive (exact)."""
    # Need ``bool`` to cast from numpy to native Boolean
    return bool(x <= 0)


def eq_mask(
    array: np.ndarray, value: float, *, precision: int | None = None
) -> np.ndarray:
    """Return a boolean mask of the elements equal to ``value`` at the given
    or configured precision.

    Elementwise-equivalent to :func:`eq`. The comparison replicates
    ``math.isclose`` — a symmetric relative tolerance with an absolute
    floor, and non-finite values equal only to themselves — which differs
    from ``np.isclose``'s asymmetric additive form.
    """
    epsilon = _epsilon(precision)
    a = np.asarray(array, dtype=float)
    value = float(value)
    if not math.isfinite(value) or epsilon == 0:
        return a == value
    abs_value = abs(value)
    if abs_value <= 1.0 - 2.0 * epsilon:
        # Any finite a with |a - value| <= epsilon * |a| has |a| <= 1, so the
        # effective tolerance is identically the scalar floor `epsilon`, and
        # non-finite entries fail the comparison automatically.
        return np.abs(a - value) <= epsilon
    base = max(epsilon * abs_value, epsilon)
    # A relative term that underflows is below the absolute floor. A
    # difference that overflows exceeds every finite tolerance.
    with np.errstate(under="ignore", over="ignore"):
        tol = np.maximum(epsilon * np.abs(a), base)
        return np.isfinite(a) & (np.abs(a - value) <= tol)


def positive_mask(array: np.ndarray, *, precision: int | None = None) -> np.ndarray:
    """Return a boolean mask of the elements positive at the given or
    configured precision.

    Equivalent to applying :func:`is_positive` elementwise. Values within
    the tolerance of zero (for example, the surprisal ``-log2(p)`` of a
    probability that is 1 up to floating-point noise) are masked out.
    """
    epsilon = _epsilon(precision)
    # NumPy would round a Python float threshold to a float32 array's dtype.
    a = np.asarray(array, dtype=float)
    if epsilon >= 1.0:
        return np.isposinf(a)
    # For any positive finite ``a`` with ``epsilon < 1``, ``max(epsilon * a,
    # epsilon) < a`` iff ``a > epsilon``; ``NaN`` and ``-inf`` yield ``False``
    # and ``+inf`` yields ``True``, matching ``is_positive`` elementwise.
    return np.asarray(a > epsilon, dtype=bool)


def relatively_close(x: np.ndarray, y: np.ndarray, rtol: float) -> np.ndarray:
    """Return a boolean mask of the elements of ``x`` within ``rtol`` of ``y``.

    The difference is measured relative to ``y`` alone, with no absolute
    floor, so a rare probability is compared at its own scale and zero is close
    only to zero. A non-finite reference is close to nothing.

    Notes
    -----
    For finite input this is ``np.isclose(x, y, rtol=rtol, atol=0)``, whose
    fixed overhead exceeds the comparison itself below a few thousand elements.
    """
    return np.isfinite(y) & (np.abs(x - y) <= rtol * np.abs(y))


def round_to_precision(x: float, *, precision: int | None = None) -> float:
    """Return ``x`` rounded to the given or configured decimal places."""
    if precision is None:
        precision = config.numerics.precision
    return round(x, int(precision))
