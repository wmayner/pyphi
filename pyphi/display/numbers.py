"""Display-time formatting of numeric values."""

import math
from numbers import Integral
from numbers import Real

SIG_FIGS = 6
_EXACT_COUNT_LIMIT = 10**12


def format_count(n: int) -> str:
    """Format a nonnegative integer count; huge counts use scientific notation.

    Exact decimal below ``10**12``; at or above that, ``~m.mme+exp`` via
    :func:`math.log10` so counts like ``2**1000`` stay readable and never hit
    float overflow or Python's integer-to-string digit limit.
    """
    if n < _EXACT_COUNT_LIMIT:
        return str(int(n))
    log10 = math.log10(n)
    exp = int(log10)
    mant = 10.0 ** (log10 - exp)
    return f"~{mant:.2f}e+{exp}"


def format_value(value, sig_figs: int = SIG_FIGS) -> str:
    """Format a value for display.

    Real (non-integer) numbers are rounded to ``sig_figs`` significant figures
    and always keep a decimal point (so continuous quantities read
    consistently). Integers — counts, indices — render without one. Everything
    else is rendered with ``str``. The exact numeric value remains available on
    the source object's attribute.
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
    """Format one table column, aligning numbers on the decimal point.

    If every value is a real number, each formatted string is padded with
    spaces so that the decimal points (or the ends of integers) share a
    character position and all strings have equal length; in a monospace font
    the column then reads as decimal-aligned under any text alignment. A column
    containing any non-numeric value is formatted cell by cell, unpadded.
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
