"""How numbers are written in summaries of results."""

import math
from numbers import Integral
from numbers import Real

SIG_FIGS = 6
_EXACT_COUNT_LIMIT = 10**12


def format_count(n: int) -> str:
    """Return a count as text, in scientific notation if it is very large.

    Parameters
    ----------
    n : int
        A non-negative integer of any size.

    Returns
    -------
    str
        All the digits if ``n`` is less than 10¹², otherwise a rounded form such
        as ``"~1.07e+301"``.
    """
    if n < _EXACT_COUNT_LIMIT:
        return str(int(n))
    log10 = math.log10(n)
    exp = int(log10)
    mant = 10.0 ** (log10 - exp)
    return f"~{mant:.2f}e+{exp}"


def format_value(value, sig_figs: int = SIG_FIGS) -> str:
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
        fval = float(value)
        formatted = f"{fval:.{sig_figs}g}"
        # Keep a decimal point on whole-valued finite floats (3.0 -> "3.0");
        # leave scientific notation, inf, and nan untouched.
        if math.isfinite(fval) and "." not in formatted and "e" not in formatted:
            formatted += ".0"
        return formatted
    return str(value)


def format_column(values, sig_figs: int = SIG_FIGS) -> list[str]:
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
