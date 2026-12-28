"""Probabilities of the observed states in a transition.

These are the probabilities that actual causation compares (Albantakis et al.
2019, Eqs. 3-10). A positive probability can be too small for a normal float, while
its ratio to another is not. Such a probability is passed on as a
:class:`~decimal.Decimal` where only the ratio is needed, and is an error
otherwise.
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
    """Raised when a probability is positive but too small for a normal float."""

    def __init__(self, probability: Decimal) -> None:
        super().__init__(
            f"The probability {probability} is positive but below the smallest "
            "normal float. Use a ratio or an irreducibility analysis to compare it."
        )
        self.probability = probability

    def __reduce__(self) -> tuple[object, ...]:
        """Support pickling with the message and the probability."""
        return _reduce_exception(self)


def for_ratio(fn: Callable[..., float], *args: Any, **kwargs: Any) -> Probability:
    """Return a probability in a form that is accurate enough to compute a ratio.

    Parameters
    ----------
    fn : Callable
        The function that computes the probability.
    *args, **kwargs
        Its arguments.

    Returns
    -------
    float or decimal.Decimal
        The probability, as a Decimal if it is too small for a normal float.
    """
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
    """Return the probability of an effect state that is too small for a float.

    The inputs that the mechanism does not fix are averaged over for one purview unit
    at a time, before the probabilities of the units are multiplied. The mean for one
    unit can itself be too small for a float.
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
    """Return the probability of the observed state of a purview, given a mechanism.

    Parameters
    ----------
    system : System
        The system for this direction.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int, ...]
        The unit indices of the mechanism, in ascending order.
    purview : tuple[int, ...]
        The unit indices of the purview, in ascending order.
    state : tuple[int, ...]
        The observed state of the substrate at the time of the purview.

    Returns
    -------
    float
        The probability. It is 1 for an empty purview.

    Raises
    ------
    FloatingPointError
        If the probability is positive but too small for a normal float.
    """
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

        purview_state = tuple(state[u] for u in purview)
        sizes = system.substrate.factored_tpm.alphabet_sizes
        repertoire = ra.cause_repertoire(system, mechanism, purview)
        value = float(repertoire.reshape([sizes[u] for u in purview])[purview_state])
        if value >= float_info.min:
            return value
        mantissa, exponent = ra.scaled_cause_probability(
            system, mechanism, purview, purview_state
        )
        with localcontext(_CONTEXT):
            return _checked(Decimal.from_float(mantissa) * Decimal(2) ** exponent)


def partitioned(
    system: System,
    direction: Direction,
    partition: JointPartition,
    state: tuple[int, ...],
) -> float:
    """Return the probability of the observed state of a purview after a partition.

    This is the product of the probabilities for the parts (Albantakis et al. 2019,
    Eqs. 8 and 10).

    Parameters
    ----------
    system : System
        The system for this direction.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    partition : JointPartition
        The partition of the mechanism and the purview. Its parts can contain
        indices or labels.
    state : tuple[int, ...]
        The observed state of the substrate at the time of the purview.

    Returns
    -------
    float
        The probability.

    Raises
    ------
    ValueError
        If a purview unit is in more than one part.
    FloatingPointError
        If the probability is positive but too small for a normal float.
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
    """Return log₂(p / q) for probabilities that may be too small for a float.

    Parameters
    ----------
    p, q : float or decimal.Decimal
        A probability, which must be positive.
    weighted : bool
        Whether to multiply the result by ``p``.
    """
    with localcontext(_CONTEXT):
        x = Decimal(p)
        score = (x / Decimal(q)).ln() / Decimal(2).ln()
        return float(x * score if weighted else score)
