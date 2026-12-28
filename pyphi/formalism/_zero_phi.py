# pyright: strict
"""Systems that are reducible because of their units and connections alone.

The versions of IIT agree on these cases. In all others, the partitions of the
system have to be compared.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from pyphi import connectivity
from pyphi.conf import config
from pyphi.models import NullResultReason


def reason_for_zero_phi(
    cm: NDArray[Any], units: tuple[int, ...]
) -> NullResultReason | None:
    """Return why the integrated information of a system is 0, or None if it may not be.

    It is 0 if the system has no units or is not strongly connected, or if it is a
    single unit without a connection to itself. For a single unit that has one,
    ``config.formalism.iit.single_micro_units_with_selfloops_have_phi`` decides.

    Parameters
    ----------
    cm : numpy.ndarray
        The connections that have an effect on the transition probabilities.
    units : tuple of int
        The units of the system.
    """
    if not units:
        return NullResultReason.NO_SYSTEM
    if not connectivity.is_strong(cm, units):
        return NullResultReason.NO_STRONG_CONNECTIVITY
    if len(units) == 1:
        (unit,) = units
        if not cm[unit, unit]:
            return NullResultReason.MONAD_WITH_NO_SELFLOOP
        if not config.formalism.iit.single_micro_units_with_selfloops_have_phi:
            return NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI
    return None
