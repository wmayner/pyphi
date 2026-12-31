# pyright: strict
"""The description of one unit of a substrate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Unit:
    """One unit of a substrate: its index, its label, and its number of states.

    :attr:`Substrate.units <pyphi.substrate.Substrate.units>` returns one for each
    unit. A unit together with the state it is in is a
    :class:`~pyphi.models.state_specification.UnitState`.

    Attributes
    ----------
    index : int
        The unit's position in the substrate, counting from 0.
    label : str
        The unit's display label.
    alphabet_size : int
        The number of states the unit can take. The default is 2, a binary unit.
    """

    index: int
    label: str
    alphabet_size: int = 2
