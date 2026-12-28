# pyright: strict
# numerics.py
"""Comparisons of φ, Φ and α that allow for rounding error.

Two values that should be equal often differ slightly after floating-point
arithmetic. These functions treat them as equal if they differ by at most 10⁻ᵖ, or
by 10⁻ᵖ times the larger one if that exceeds 1, where p is
``config.numerics.precision`` (13 by default). Use them in place of ``==``, ``<``
and ``>`` to compare values that were computed in different ways.

Notes
-----
When an IIT 4.0 search compares the partitions of a given state, it decides close
cases from the probabilities themselves, whatever the precision is.
"""

import math
import sys

import numpy as np

from .conf import config

SMALLEST_NORMAL = sys.float_info.min
"""The smallest positive float with full precision, about 2.2 × 10⁻³⁰⁸.

Smaller floats have fewer significant digits, so the logarithm of a product or a ratio
that falls below this value can be far off.
"""

GUARD = 1e-13
"""The difference up to which two IIT 4.0 scores are compared by their probabilities.

It is absolute, or relative to scores above 1, and exceeds the rounding error of a score.
Scores further apart are in the right order. Closer ones are not necessarily equal.
"""

REL_TIE_TOL = 1e-14
"""How far apart two nonzero IIT 4.0 scores can be, relative to the smaller, and tie.

Probabilities such as 0.1 have no exact float. This allows for the difference that it
makes to the scores of equivalent partitions.
"""


def tolerance(precision: int | None = None) -> float:
    """Return 10⁻ᵖ, the largest difference between values that count as equal.

    Parameters
    ----------
    precision : int, optional
        The number of decimal places p. Defaults to ``config.numerics.precision``.
    """
    if precision is None:
        precision = config.numerics.precision
    return 10.0 ** -int(precision)


def probability_increase(p: float, q: float) -> bool:
    """Return whether one probability exceeds another by more than rounding error.

    The tolerance is relative to the larger one, so that small probabilities are
    compared at their own scale.

    Parameters
    ----------
    p : float
        The probability that may be larger.
    q : float
        The probability to compare it with.
    """
    return bool(p > q and not math.isclose(p, q, rel_tol=tolerance(), abs_tol=0.0))


def eq(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether two values are equal up to rounding error.

    Parameters
    ----------
    x, y : float
        A value to compare.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.

    Examples
    --------
    >>> 0.1 + 0.2 == 0.3
    False
    >>> eq(0.1 + 0.2, 0.3)
    True
    """
    epsilon = tolerance(precision)
    return math.isclose(x, y, rel_tol=epsilon, abs_tol=epsilon)


def same(x: float | None, y: float | None) -> bool:
    """Return whether two values are equal up to rounding error, or both missing.

    A missing value is None or NaN.

    Parameters
    ----------
    x, y : float or None
        A value to compare.
    """
    if x is None or y is None:
        return x is y
    return eq(x, y) or (math.isnan(x) and math.isnan(y))


def lt(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is less than ``y`` by more than rounding error.

    Exchange the arguments to test whether ``x`` is greater.

    Parameters
    ----------
    x, y : float
        A value to compare.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.
    """
    # Need ``bool`` to cast from numpy to native Boolean
    return not eq(x, y, precision=precision) and bool(x < y)


def le(x: float, y: float, *, precision: int | None = None) -> bool:
    """Return whether ``x`` is less than ``y`` or equal to it up to rounding error.

    Exchange the arguments to test whether ``x`` is greater or equal.

    Parameters
    ----------
    x, y : float
        A value to compare.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.
    """
    # Need ``bool`` to cast from numpy to native Boolean
    return eq(x, y, precision=precision) or bool(x < y)


def is_zero(x: float, *, precision: int | None = None) -> bool:
    """Return whether a value is zero up to rounding error.

    Parameters
    ----------
    x : float
        The value.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.
    """
    return eq(x, 0.0, precision=precision)


def is_positive(x: float, *, precision: int | None = None) -> bool:
    """Return whether a value exceeds zero by more than rounding error.

    Parameters
    ----------
    x : float
        The value.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.
    """
    # Need ``bool`` to cast from numpy to native Boolean
    return not eq(x, 0, precision=precision) and bool(x > 0)


def strictly_positive(x: float) -> bool:
    """Return whether a value exceeds zero, with no tolerance.

    This is the test for φ under IIT 4.0, where the sign of φ is reliable even if its
    value is very small.

    Parameters
    ----------
    x : float
        The value.
    """
    return bool(x > 0)


def is_nonpositive(x: float) -> bool:
    """Return whether a value is zero or less, with no tolerance.

    Parameters
    ----------
    x : float
        The value.
    """
    # Need ``bool`` to cast from numpy to native Boolean
    return bool(x <= 0)


def eq_mask(
    array: np.ndarray, value: float, *, precision: int | None = None
) -> np.ndarray:
    """Return which elements of an array equal a value up to rounding error.

    Parameters
    ----------
    array : numpy.ndarray
        The array.
    value : float
        The value to compare each element with.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.

    Returns
    -------
    numpy.ndarray
        A Boolean array of the same shape.

    Notes
    -----
    Each element is compared as by :func:`eq`. The tolerance of
    :func:`numpy.isclose` is defined differently, so its result can differ.
    """
    epsilon = tolerance(precision)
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
    """Return which elements of an array exceed zero by more than rounding error.

    Parameters
    ----------
    array : numpy.ndarray
        The array.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.

    Returns
    -------
    numpy.ndarray
        A Boolean array of the same shape.
    """
    epsilon = tolerance(precision)
    # NumPy would round a Python float threshold to a float32 array's dtype.
    a = np.asarray(array, dtype=float)
    if epsilon >= 1.0:
        return np.isposinf(a)
    # For any positive finite ``a`` with ``epsilon < 1``, ``max(epsilon * a,
    # epsilon) < a`` iff ``a > epsilon``; ``NaN`` and ``-inf`` yield ``False``
    # and ``+inf`` yields ``True``, matching ``is_positive`` elementwise.
    return np.asarray(a > epsilon, dtype=bool)


def relatively_close(x: np.ndarray, y: np.ndarray, rtol: float) -> np.ndarray:
    """Return which elements of one array are close to those of another.

    The difference is compared with the element of ``y`` only, so that small
    probabilities are compared at their own scale. Only zero is close to zero, and
    nothing is close to an infinite value.

    Parameters
    ----------
    x : numpy.ndarray
        The values to test.
    y : numpy.ndarray
        The reference values.
    rtol : float
        The largest difference allowed, as a fraction of the reference value.

    Returns
    -------
    numpy.ndarray
        A Boolean array of the same shape.

    Notes
    -----
    For finite values this equals ``numpy.isclose(x, y, rtol=rtol, atol=0)``, and is
    faster for small arrays.
    """
    return np.isfinite(y) & (np.abs(x - y) <= rtol * np.abs(y))


def round_to_precision(x: float, *, precision: int | None = None) -> float:
    """Return a value rounded to a number of decimal places.

    Parameters
    ----------
    x : float
        The value.
    precision : int, optional
        The number of decimal places. Defaults to ``config.numerics.precision``.
    """
    if precision is None:
        precision = config.numerics.precision
    return round(x, int(precision))
