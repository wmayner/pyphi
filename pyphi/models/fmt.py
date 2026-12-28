# pyright: strict
# models/fmt.py
"""Functions that write sets of units and numbers as text."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi.conf import config

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels

# Unicode symbols
SMALL_PHI = "φ"
EMPTY_SET = "∅"

NICE_DENOMINATORS = [*list(range(16)), 16, 32, 64, 128]
_NICE_DENOMINATORS_SET: frozenset[int] = frozenset(NICE_DENOMINATORS)


def fmt_number(p: Any) -> str:
    """Return a number as text, rounded to the configured precision.

    Parameters
    ----------
    p : float
        The number.

    Returns
    -------
    str
        The decimal with ``config.numerics.precision`` places. If
        ``config.infrastructure.print_fractions`` is on and the number equals a
        fraction with a denominator up to 16, or 32, 64 or 128, that fraction.
        Anything that is not a number is returned as ``str(p)``.
    """
    try:
        formatted = format(p, f".{config.numerics.precision}f")
    except (ValueError, TypeError):
        return str(p)

    if not config.infrastructure.print_fractions or not math.isfinite(p):
        return formatted

    fraction = Fraction(p)
    nice = fraction.limit_denominator(128)
    return (
        str(nice)
        if (
            numerics.eq(float(fraction), float(nice))
            and nice.denominator in _NICE_DENOMINATORS_SET
        )
        else formatted
    )


def fmt_units(
    indices: Sequence[int],
    unit_labels: UnitLabels | None = None,
    state: Sequence[int] | None = None,
) -> str:
    """Return a set of units as text.

    Parameters
    ----------
    indices : Sequence[int]
        The indices of the units.
    unit_labels : UnitLabels, optional
        Their labels. By default the indices themselves are used.
    state : Sequence[int], optional
        The state of each of the units, which the text then shows too.

    Returns
    -------
    str
        For example ``"AB"``, ``"V1,MT"`` or ``"0,1"``; see
        :meth:`pyphi.labels.UnitLabels.label_string`. ``"∅"`` if there are none.
    """
    if unit_labels is None:
        # ``pyphi.labels`` imports this module.
        from pyphi.labels import UnitLabels

        unit_labels = UnitLabels([str(i) for i in indices], indices)
    return unit_labels.label_string(indices, state)


def fmt_groups(
    groups: Iterable[Sequence[int]], unit_labels: UnitLabels | None = None
) -> str:
    """Return several sets of units as text, such as ``"AB | C"``.

    This is how the parts of a partition and the units of a macro system are
    written.

    Parameters
    ----------
    groups : Iterable[Sequence[int]]
        The sets, each as unit indices.
    unit_labels : UnitLabels, optional
        The labels of the units. By default the indices themselves are used.
    """
    return " | ".join(fmt_units(group, unit_labels) for group in groups)
