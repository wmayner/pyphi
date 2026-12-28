# pyright: strict
# models/fmt.py
"""Functions that write units, states, numbers and partitions as text."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi.conf import config

if TYPE_CHECKING:
    from pyphi.actual import Transition
    from pyphi.direction import Direction
    from pyphi.labels import UnitLabels
    from pyphi.models.partitions import DirectedJointPartition
    from pyphi.models.partitions import Part

# Unicode symbols
SMALL_PHI = "φ"
HORIZONTAL_BAR = "─"
LINE = "━"
ARROW_RIGHT = LINE * 2 + "▶"
EMPTY_SET = "∅"

NICE_DENOMINATORS = [*list(range(16)), 16, 32, 64, 128]
_NICE_DENOMINATORS_SET: frozenset[int] = frozenset(NICE_DENOMINATORS)


def labels(
    indices: tuple[int, ...], unit_labels: UnitLabels | None = None
) -> tuple[str, ...]:
    """Return the labels of some units.

    Parameters
    ----------
    indices : tuple[int, ...]
        The indices of the units.
    unit_labels : UnitLabels, optional
        Their labels. By default the indices themselves are used.

    Returns
    -------
    tuple[str, ...]
        The labels, in the same order.
    """
    if unit_labels is None:
        return tuple(map(str, indices))
    return unit_labels.indices2labels(indices)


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


def fmt_units(nodes: tuple[int, ...], unit_labels: UnitLabels | None = None) -> str:
    """Return the labels of some units, separated by commas.

    Parameters
    ----------
    nodes : tuple[int, ...]
        The indices of the units.
    unit_labels : UnitLabels, optional
        Their labels. By default the indices themselves are used.

    Returns
    -------
    str
        For example ``"A,B"``, or ``"∅"`` if there are none.
    """
    return ",".join(labels(nodes, unit_labels)) if nodes else EMPTY_SET


def fmt_mechanism(
    indices: tuple[int, ...], unit_labels: UnitLabels | None = None
) -> str:
    """Return the labels of a mechanism or purview in square brackets.

    Parameters
    ----------
    indices : tuple[int, ...]
        The indices of the units.
    unit_labels : UnitLabels, optional
        Their labels. By default the indices themselves are used.

    Returns
    -------
    str
        For example ``"[A,B]"``, or ``"[∅]"`` if there are none.
    """
    return "[" + fmt_units(indices, unit_labels=unit_labels) + "]"


def fmt_part(part: Part, unit_labels: UnitLabels | None = None) -> str:
    """Return one part of a partition as a fraction, the mechanism over the purview.

    Parameters
    ----------
    part : Part
        The part.
    unit_labels : UnitLabels, optional
        The labels of the units. By default the indices themselves are used.

    Returns
    -------
    str
        Three lines of text, for example::

            0,1
            ───
             ∅
    """
    numer = fmt_units(part.mechanism, unit_labels=unit_labels)
    denom = fmt_units(part.purview, unit_labels=unit_labels)

    w = max(3, len(numer), len(denom))
    divider = HORIZONTAL_BAR * w
    return ("{numer:^{width}}\n{divider}\n{denom:^{width}}").format(
        numer=numer, divider=divider, denom=denom, width=w
    )


def fmt_partition_arrow(
    cut: Any, direction: Direction | None = None, name: bool = True
) -> str:
    """Return a partition as an arrow between two sets of units.

    Parameters
    ----------
    cut : DirectedBipartition
        The partition. The arrow points from ``from_units`` to ``to_units``, the
        way the connections that it cuts run.
    direction : Direction, optional
        A direction to show in parentheses. By default none is shown.
    name : bool, optional
        Whether to start with the name of the class.

    Returns
    -------
    str
        For example ``"DirectedBipartition [A] ━━▶ [B]"``. For any other kind of
        partition, ``str(cut)``.
    """
    try:
        if name:
            name_str = cut.__class__.__name__ + " "
        else:
            name_str = ""
        direction_str = "" if direction is None else f"({direction.name.lower()}) "
        from_units = fmt_mechanism(cut.from_units, cut.unit_labels)
        to_units = fmt_mechanism(cut.to_units, cut.unit_labels)
        symbol = ARROW_RIGHT if direction is None else LINE * 2 + "/ /" + ARROW_RIGHT
        return f"{name_str}{direction_str}{from_units} {symbol} {to_units}"
    except AttributeError:
        return str(cut)


def fmt_directed_joint_partition(cut: DirectedJointPartition) -> str:
    """Return a partition of actual causation as its direction and its parts."""
    return f"DirectedJointPartition {cut.direction}\n{cut.partition}"


def fmt_extended_purview(
    extended_purview: Any, unit_labels: UnitLabels | None = None
) -> str:
    """Return the purviews that tie for an actual cause or effect, joined by "or".

    Parameters
    ----------
    extended_purview : Iterable[tuple[int, ...]]
        The purviews, as unit indices.
    unit_labels : UnitLabels, optional
        The labels of the units. By default the indices themselves are used.

    Returns
    -------
    str
        For example ``"[A] or [B]"``.
    """
    return " or ".join(
        fmt_mechanism(purview, unit_labels=unit_labels) for purview in extended_purview
    )


def fmt_transition(t: Transition) -> str:
    """Return a transition as an arrow from its cause units to its effect units."""
    cause = fmt_mechanism(t.cause_indices, t.unit_labels)
    effect = fmt_mechanism(t.effect_indices, t.unit_labels)
    return f"Transition({cause} {ARROW_RIGHT} {effect})"


def state(state: tuple[int, ...]) -> str:
    """Return a state as text, such as ``"(1,0)"``."""
    return "(" + ",".join(map(str, state)) + ")"
