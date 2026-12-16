# pyright: strict
"""Bounded integer arithmetic for ambiguous background averages."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

# A product can cost 1,074 bits per factor. At 4,096 cells even a dense
# binary replay (at most 11 inputs plus one output) uses only a few MiB
# of integer payload per intermediate. Never expand a large sparse TPM.
_MAX_CELLS = 4096


def fits(alphabet: tuple[int, ...], output_size: int) -> bool:
    """Return whether the full input and output table fits the replay budget."""
    return len(alphabet) < _MAX_CELLS.bit_length() and (
        math.prod(alphabet) * output_size <= _MAX_CELLS
    )


def integers(values: NDArray[np.float64]) -> tuple[NDArray[np.object_], int]:
    """Express a binary64 array as integers with a common power-of-two divisor."""
    ratios = [float(value).as_integer_ratio() for value in values.flat]
    divisor = max(d for _, d in ratios)
    numerators = [n * (divisor // d) for n, d in ratios]
    return np.array(numerators, dtype=object).reshape(values.shape), divisor


def background_weights(
    likelihoods: Iterable[NDArray[np.float64]],
    alphabet: tuple[int, ...],
    system: tuple[int, ...],
) -> NDArray[np.object_]:
    """Sum joint integer likelihoods over system inputs, keeping all axes.

    The omitted divisor of each factor cancels in posterior normalization.
    Call only after :func:`fits` has bounded the full input space.
    """
    weights = np.ones(alphabet, dtype=object)
    for likelihood in likelihoods:
        weights *= integers(likelihood)[0]
    return weights.sum(axis=system, keepdims=True)


def replace(
    result: NDArray[np.float64],
    mask: NDArray[np.bool_],
    numerator: NDArray[np.object_],
    divisor: int,
) -> None:
    """Round selected ratios once, including ties to even at zero."""
    selected = numerator.reshape(result.shape)[mask]
    result[mask] = [int(n) / divisor for n in selected]
