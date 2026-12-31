# pyright: strict
"""Exact integer arithmetic for transition probabilities.

A float is an integer divided by a power of two, so sums and products of
probabilities can be computed exactly with Python integers and rounded once at
the end.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def integers(values: NDArray[np.float64]) -> tuple[NDArray[np.object_], int]:
    """Return floats as exact integers with a common divisor, which is a power of two.

    Raises
    ------
    ValueError
        If any value is not finite.
    """
    if not np.isfinite(values).all():
        raise ValueError("values must be finite floats")
    mantissas, exponents = np.frexp(values.reshape(-1))
    numerators = np.ldexp(mantissas, 53).astype(np.int64)
    # Divide each integer by its largest power of two, so that the divisor is the
    # smallest possible. That of 0 is taken to be 2**52.
    powers = np.frexp((numerators & -numerators).astype(np.float64))[1] - 1
    powers = np.where(numerators == 0, 52, powers)
    exponents = np.where(numerators == 0, 0, exponents + powers - 53)
    bits = -int(exponents.min(initial=0))
    shifts = (exponents + bits).astype(object)
    result = np.left_shift((numerators >> powers).astype(object), shifts, dtype=object)
    return result.reshape(values.shape), 1 << bits


def scaled(
    numerators: NDArray[np.object_], divisor: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return fractions with a common divisor as mantissas and binary exponents.

    Unlike floats, these can hold any fraction, however small, to full precision.
    """
    shifts = [int(x).bit_length() - divisor.bit_length() for x in numerators.flat]
    quotients = [
        (int(x) << max(-shift, 0)) / (divisor << max(shift, 0))
        for x, shift in zip(numerators.flat, shifts, strict=True)
    ]
    mantissas, exponents = np.frexp(np.reshape(quotients, numerators.shape))
    exponents = exponents + np.reshape(np.array(shifts, np.int64), numerators.shape)
    return np.asarray(mantissas), np.asarray(exponents)


def exact_sum(values: NDArray[np.float64]) -> tuple[int, int]:
    """Return the sum of numbers between -1 and 1 without rounding.

    Returns
    -------
    tuple[int, int]
        Integers a and k such that the sum is a / 2ᵏ.
    """
    if values.size < 32:
        ratios = [value.as_integer_ratio() for value in values.ravel().tolist()]
        bits = max(d.bit_length() for _, d in ratios)
        return sum(n << (bits - d.bit_length()) for n, d in ratios), bits - 1
    mantissas, exponents = np.frexp(values.ravel())
    # Each number is an integer below 2⁵³ times a power of two. The halves of these
    # integers can be added as floats without rounding, for up to 2²⁶ numbers.
    high, low = np.divmod(np.ldexp(mantissas, 53), 2.0**27)
    lowest = int(exponents.min())
    total = 0
    for halves, shift in (high, 27), (low, 0):
        sums = np.bincount(exponents - lowest, weights=halves)
        total += sum(int(part) << (i + shift) for i, part in enumerate(sums.tolist()))
    return total, 53 - lowest


def connected_outputs(
    parents: Iterable[tuple[int, ...]], keep: tuple[int, ...]
) -> list[int]:
    """Return which outputs are connected to any of the inputs in ``keep``.

    An output is connected if it depends on one of these inputs, or if it shares any
    input with a connected output. ``parents`` gives the inputs of each output.
    """
    uses: dict[int, list[int]] = {}
    scopes = list(parents)
    for i, scope in enumerate(scopes):
        for p in scope:
            uses.setdefault(p, []).append(i)
    pending = list(keep)
    relevant: set[int] = set()
    while pending:
        for i in uses.pop(pending.pop(), ()):
            if i not in relevant:
                relevant.add(i)
                pending.extend(scopes[i])
    return sorted(relevant)
