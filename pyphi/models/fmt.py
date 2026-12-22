# pyright: strict
# models/fmt.py
"""Helper functions for formatting pretty representations of PyPhi models."""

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
    """Get the labels for a tuple of mechanism indices."""
    if unit_labels is None:
        return tuple(map(str, indices))
    return unit_labels.indices2labels(indices)


def fmt_number(p: Any) -> str:
    """Format a number.

    It will be printed as a fraction if the denominator isn't too big and as a
    decimal otherwise.

    If formatting fails, return the input unmodified.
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
    """Format nodes, optionally with labels."""
    return ",".join(labels(nodes, unit_labels)) if nodes else EMPTY_SET


def fmt_mechanism(
    indices: tuple[int, ...], unit_labels: UnitLabels | None = None
) -> str:
    """Format a mechanism or purview."""
    return "[" + fmt_units(indices, unit_labels=unit_labels) + "]"


def fmt_part(part: Part, unit_labels: UnitLabels | None = None) -> str:
    """Format a :class:`~pyphi.models.partitions.Part`.

    The returned string looks like::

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
    """Format a :class:`~pyphi.models.partitions.DirectedBipartition` as an
    arrow expression.

    The arrow always points from ``from_units`` to ``to_units`` — the
    connections the cut severs (matching :meth:`removed_edges` and the
    severed-connections grid). The causal ``direction`` the cut is evaluated
    against is annotated textually.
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
    """Format a :class:`~pyphi.models.partitions.DirectedJointPartition`."""
    return f"DirectedJointPartition {cut.direction}\n{cut.partition}"


def fmt_extended_purview(
    extended_purview: Any, unit_labels: UnitLabels | None = None
) -> str:
    """Show each minimal purview as a separate alternative."""
    return " or ".join(
        fmt_mechanism(purview, unit_labels=unit_labels) for purview in extended_purview
    )


def fmt_transition(t: Transition) -> str:
    """Format a :class:`~pyphi.actual.Transition`."""
    cause = fmt_mechanism(t.cause_indices, t.unit_labels)
    effect = fmt_mechanism(t.effect_indices, t.unit_labels)
    return f"Transition({cause} {ARROW_RIGHT} {effect})"


def state(state: tuple[int, ...]) -> str:
    """Format a state."""
    return "(" + ",".join(map(str, state)) + ")"
