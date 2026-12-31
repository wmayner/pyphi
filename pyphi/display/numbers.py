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
    # The number of possible relations can have millions of digits, and converting all of
    # them to text takes minutes.
    exponent, fraction = divmod(math.log10(n), 1)
    digits, carry = f"{10**fraction:.2e}".split("e")
    return f"~{digits}e+{int(exponent) + int(carry)}"


def format_duration(seconds: float) -> str:
    """Return an approximate duration as text, with two significant figures.

    Parameters
    ----------
    seconds : float
        The duration in seconds.

    Returns
    -------
    str
        The duration in the largest unit of which there are at least two, such as
        ``"0.35 seconds"``, ``"2.5 hours"``, or ``"12,000 years"``. One second
        uses the singular form.
    """
    unit, size = "seconds", 1
    for name, length in (
        ("minutes", 60),
        ("hours", 3_600),
        ("days", 86_400),
        ("years", 31_557_600),
    ):
        if seconds >= 2 * length:
            unit, size = name, length
    number = f"{float(f'{seconds / size:.1e}'):,g}"
    return "1 second" if number == "1" else f"{number} {unit}"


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
        Non-integer real numbers are rounded and retain a decimal point even
        when whole-valued, as in ``"3.0"``. All other values are formatted with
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
