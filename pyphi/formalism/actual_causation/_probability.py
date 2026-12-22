"""Observed probabilities for actual causation (Albantakis et al. 2019, Eqs. 3-10).

The public scalar API returns floats. A ratio can remain well conditioned
when either argument falls below the normal float range. Only those rare
arguments need a wider exponent range, including in the resulting analysis.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Context
from decimal import Decimal
from decimal import localcontext
from sys import float_info
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.exceptions import _reduce_exception

if TYPE_CHECKING:
    from pyphi.models import JointPartition
    from pyphi.system import System

type Probability = float | Decimal

# Keep arithmetic independent of the caller's decimal context.
_CONTEXT = Context(prec=34)


class _Underflow(FloatingPointError):
    """A positive observation below the normal binary64 range."""

    def __init__(self, probability: Decimal) -> None:
        super().__init__(
            f"The probability {probability} is positive but below the smallest "
            "normal float. Use a ratio or an irreducibility analysis to compare it."
        )
        self.probability = probability

    def __reduce__(self) -> tuple[object, ...]:
        """Return a reducer that keeps the stored message and probability."""
        return _reduce_exception(self)


def for_ratio(fn: Callable[..., float], *args: Any, **kwargs: Any) -> Probability:
    """Preserve the scale of a probability when a ratio still needs it."""
    try:
        return fn(*args, **kwargs)
    except _Underflow as exc:
        return exc.probability


def _checked(value: Decimal) -> float:
    if 0 < value < Decimal.from_float(float_info.min):
        raise _Underflow(value)
    return float(value)


def _scaled_effect(
    system: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
) -> Decimal:
    """Average each receiver's compatible inputs before multiplying.

    Start before marginalizing noisy and severed inputs. Even the mean of
    one positive entry and one zero can underflow in a single factor.
    The effect marginal already conditions the frozen background.
    """
    source = system.effect_marginal
    probability = Decimal(1)
    for unit in purview:
        row = tuple(
            system.state[u] if u in mechanism and system.cm[u, unit] else slice(None)
            for u in source.parents(unit)
        )
        entries = np.asarray(source.compact_factor(unit)[(*row, state[unit])])
        probability *= Decimal.from_float(math.fsum(entries.flat)) / entries.size
    return probability


def observed(
    system: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
) -> float:
    """Read one state, avoiding a joint effect array and checking tiny products."""
    if not purview:
        return 1.0
    with np.errstate(under="ignore"):
        if direction is Direction.EFFECT:
            value = ra.forward_effect_probability(
                system, mechanism, purview, tuple(state[u] for u in purview)
            )
            if value >= float_info.min:
                return value
            with localcontext(_CONTEXT):
                return _checked(_scaled_effect(system, mechanism, purview, state))

        repertoire = ra.cause_repertoire(system, mechanism, purview)
        index = tuple(
            state[u] if u in purview else 0 for u in system.substrate.unit_indices
        )
        value = float(repertoire[index])
        if value >= float_info.min:
            return value
        mantissa, exponent = ra._scaled_cause_probability(
            system, mechanism, purview, repertoire.shape, index
        )
        with localcontext(_CONTEXT):
            return _checked(Decimal.from_float(mantissa) * Decimal(2) ** exponent)


def partitioned(
    system: System,
    direction: Direction,
    partition: JointPartition,
    state: tuple[int, ...],
) -> float:
    """Multiply the observed cells of the disjoint parts (Eqs. 8 and 10).

    Generated parts already have canonical indices. Also accept manually
    constructed parts with the same labels as a full repertoire query.
    """
    factors = []
    seen: set[int] = set()
    for part in partition:
        mechanism, purview = system._coerce_pair(part.mechanism, part.purview)
        if purview:
            if not seen.isdisjoint(purview):
                raise ValueError("Partition purviews name a unit more than once")
            seen.update(purview)
            factors.append(
                for_ratio(observed, system, direction, mechanism, purview, state)
            )
    value = 1.0
    for factor in factors:
        if isinstance(factor, Decimal):
            break
        value *= factor
    else:
        if value >= float_info.min or 0 in factors:
            return value
    with localcontext(_CONTEXT):
        return _checked(math.prod((Decimal(p) for p in factors), start=Decimal(1)))


def log_ratio(p: Probability, q: Probability, *, weighted: bool) -> float:
    """Compare two positive probabilities before converting the score to float."""
    with localcontext(_CONTEXT):
        x = Decimal(p)
        score = (x / Decimal(q)).ln() / Decimal(2).ln()
        return float(x * score if weighted else score)
