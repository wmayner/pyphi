# pyright: strict
"""How numbers are written in summaries of results."""

import math
from collections.abc import Iterable
from numbers import Integral
from numbers import Real
from typing import Any

SIG_FIGS = 6


def format_count(n: int) -> str:
    """Return a count as text, in scientific notation if it is very large.

    Parameters
    ----------
    n : int
        A non-negative integer of any size.

    Returns
    -------
    str
        All the digits, as in ``"1,061"``, if ``n`` is less than 10¹². Otherwise a
        rounded form, such as ``"~1.07e+301"``.
    """
    if n < 10**12:
        return f"{n:,}"
    # The logarithm takes no time for an integer with millions of digits. Its fraction
    # gives the leading digits, which can round up to 10.00.
    log = math.log10(n)
    digits, carry = f"{10 ** (log % 1):.2e}".split("e")
    return f"~{digits}e+{int(log) + int(carry)}"


def format_duration(seconds: float) -> str:
    """Return a duration in the largest unit that gives a number of at least 2.

    Parameters
    ----------
    seconds : float
        The duration, which can be infinite.

    Returns
    -------
    str
        For example ``"7 minutes"``, or ``"less than 2 seconds"``.
    """
    if math.isinf(seconds):
        return "more than 1e+300 years"
    for unit, length in (
        ("years", 365.25 * 86_400),
        ("days", 86_400),
        ("hours", 3_600),
        ("minutes", 60),
        ("seconds", 1),
    ):
        if seconds >= 2 * length:
            number = seconds / length
            return f"{number:,.0f} {unit}" if number < 10**6 else f"{number:.1e} {unit}"
    return "less than 2 seconds"


def format_value(value: Any, sig_figs: int = SIG_FIGS) -> str:
    """Return a value as text.

    Parameters
    ----------
    value : Any
        The value.
    sig_figs : int, optional
        The number of significant figures for a number that is not an integer.

    Returns
    -------
    str
        A number that is not an integer is rounded, and keeps its decimal point
        even if it is whole, as in ``"3.0"``. Anything else is written by
        ``str()``.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Real):
        # Adding 0 turns -0.0 into 0.0.
        fval = float(value) + 0.0
        formatted = f"{fval:.{sig_figs}g}"
        # Keep a decimal point on whole-valued finite floats (3.0 -> "3.0");
        # leave scientific notation, inf, and nan untouched.
        if math.isfinite(fval) and "." not in formatted and "e" not in formatted:
            formatted += ".0"
        return formatted
    return str(value)


def format_column(values: Iterable[Any], sig_figs: int = SIG_FIGS) -> list[str]:
    """Return the cells of a table column as text, with the decimal points aligned.

    Parameters
    ----------
    values : Iterable
        The values in the column.
    sig_figs : int, optional
        The number of significant figures for numbers that are not integers.

    Returns
    -------
    list[str]
        The cells. If all values are numbers, spaces are added so that all cells
        have the same length and their decimal points are in the same position.
    """
    strings: list[str] = []
    all_numeric = True
    for v in values:
        if all_numeric and (isinstance(v, bool) or not isinstance(v, Real)):
            all_numeric = False
        strings.append(format_value(v, sig_figs))
    if not all_numeric:
        return strings
    parts = [s.partition(".") for s in strings]
    int_w = max((len(whole) for whole, _, _ in parts), default=0)
    frac_w = max((len(dot + frac) for _, dot, frac in parts), default=0)
    return [
        whole.rjust(int_w) + (dot + frac).ljust(frac_w) for whole, dot, frac in parts
    ]
