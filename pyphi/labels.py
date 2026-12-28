# pyright: strict
# labels.py
"""Labels of units, and how they are written."""

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from functools import cached_property
from typing import overload

import numpy as np

from . import validate
from ._units import in_order
from ._units import is_sequence
from ._units import not_units
from .conf import config
from .models import cmp
from .models.fmt import EMPTY_SET

_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def subscript(n: int) -> str:
    """Return a non-negative integer in subscript digits, such as ``₁₂`` for 12."""
    return str(n).translate(_SUBSCRIPT_DIGITS)


def label_with_state(label: str | int, state: int) -> str:
    """Return the label of a unit in a form that shows its state.

    Parameters
    ----------
    label : str or int
        The label.
    state : int
        The state of the unit.

    Returns
    -------
    str
        The label in lower case for state 0 and in upper case for state 1. For
        higher states, the label in upper case followed by the state as a
        subscript. A label without letters that have a case, such as ``"7"``, is
        followed by the state in every case.

    Examples
    --------
    >>> [label_with_state("A", state) for state in (0, 1, 2)]
    ['a', 'A', 'A₂']
    >>> [label_with_state("7", state) for state in (0, 1, 2)]
    ['7₀', '7₁', '7₂']
    """
    text = str(label)
    if text.lower() == text.upper():
        return text + subscript(state)
    if state == 0:
        return text.lower()
    if state == 1:
        return text.upper()
    return text.upper() + subscript(state)


def default_label(index: int) -> str:
    """Return the label that a unit has if none is given, such as ``"u0"``."""
    return f"u{index}"


def default_labels(indices: Sequence[int]) -> tuple[str, ...]:
    """Return the labels that units have if none are given, such as ``"u0"``."""
    return tuple(default_label(i) for i in indices)


class UnitLabels(Sequence[str]):
    """The labels of the units of a substrate or a system.

    ``substrate.unit_labels`` has the labels of all units, and ``system.unit_labels``
    those of the system's units. It converts between labels and indices, and writes sets
    of units as text. Iterating over it gives the labels.

    Parameters
    ----------
    labels : str or Sequence[str] or None
        One label for each unit. They must differ in more than their case, which shows
        whether a unit is ON or OFF. A string gives one single-letter label for each
        character. ``None`` gives ``u0``, ``u1`` and so on.
    unit_indices : Sequence[int]
        The indices of the units, in the same order.

    Raises
    ------
    TypeError
        If the labels are a set, which has no order.
    ValueError
        If a label is not a string, if labels or indices repeat, if two labels
        differ only in case, or if there are more labels than indices or fewer.

    Examples
    --------
    >>> labels = UnitLabels(("A", "IN"), (0, 1))
    >>> labels
    UnitLabels(('A', 'IN'))
    >>> labels.coerce_to_indices(["IN"])
    (1,)
    >>> labels.coerce_to_labels((1, 0))
    ('IN', 'A')
    >>> UnitLabels("AB", (0, 1))
    UnitLabels(('A', 'B'))

    The indices are shown if they are not 0, 1, 2 and so on:

    >>> UnitLabels("BC", (1, 2))
    UnitLabels(('B', 'C'), (1, 2))
    """

    def __init__(
        self,
        labels: str | Sequence[str] | None,
        unit_indices: Sequence[int],
    ) -> None:
        if labels is None:
            labels = default_labels(unit_indices)

        labels = tuple(in_order("unit labels", labels))
        self._unit_indices = tuple(unit_indices)

        validate.unit_labels(labels, self._unit_indices)
        # The strings of a NumPy array are strings of another type, which prints
        # differently and cannot be saved.
        self._labels = tuple(map(str, labels))

    @cached_property
    def _l2i(self) -> dict[str, int]:
        return dict(zip(self.labels, self.unit_indices, strict=True))

    @cached_property
    def _i2l(self) -> dict[int, str]:
        return dict(zip(self.unit_indices, self.labels, strict=True))

    @property
    def labels(self) -> tuple[str, ...]:
        """The labels."""
        return self._labels

    @property
    def unit_indices(self) -> tuple[int, ...]:
        """The indices of the units."""
        return self._unit_indices

    def __len__(self) -> int:
        return len(self.labels)

    def __iter__(self) -> Iterator[str]:
        return iter(self.labels)

    def __contains__(self, x: object) -> bool:
        return isinstance(x, str) and x in self._l2i

    @overload
    def __getitem__(self, x: int) -> str: ...
    @overload
    def __getitem__(self, x: slice) -> tuple[str, ...]: ...
    def __getitem__(self, x: int | slice) -> str | tuple[str, ...]:
        return self.labels[x]

    def __repr__(self) -> str:
        if self.unit_indices == tuple(range(len(self))):
            return f"UnitLabels({self.labels})"
        return f"UnitLabels({self.labels}, {self.unit_indices})"

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitLabels):
            return NotImplemented
        return self.labels == other.labels and self.unit_indices == other.unit_indices

    def __hash__(self) -> int:
        return self._hash

    @cached_property
    def _hash(self) -> int:
        return hash((self.labels, self.unit_indices))

    def __reduce__(self) -> tuple[object, ...]:
        # Leaves out the hash, which is another number in another process.
        return UnitLabels, (self.labels, self.unit_indices)

    def _only(self, unit_indices: tuple[int, ...]) -> "UnitLabels":
        """Return the labels of only the units with these indices."""
        if unit_indices == self.unit_indices:
            return self
        # Every system needs its labels, so this is fast. They have been checked before.
        own = object.__new__(UnitLabels)
        own._labels = tuple([self._i2l[i] for i in unit_indices])
        own._unit_indices = unit_indices
        return own

    def index2label(self, index: int) -> str:
        """Return the label of the unit with this index.

        Raises
        ------
        ValueError
            If no unit has the index.
        """
        (label,) = self.coerce_to_labels((index,))
        return label

    def coerce_to_indices(
        self,
        units: Iterable[int | str | np.integer] | None,
    ) -> tuple[int, ...]:
        """Return the indices of units given by index or by label, in ascending order.

        Parameters
        ----------
        units : Iterable[int or str] or None
            The units, each given by its index or its label. ``None`` stands for
            all the units.

        Returns
        -------
        tuple[int, ...]
            Their indices, sorted.

        Raises
        ------
        TypeError
            If ``units`` is a single index, a string or an iterator, which can be read
            only once. Write one unit as ``("A",)`` or ``(0,)``.
        ValueError
            If an index or label is unknown, if a unit is given twice, or if an
            element is neither an integer nor a string.
        """
        return tuple(sorted(self._ordered_indices(units)))

    def _ordered_indices(self, units: Iterable[object] | None) -> tuple[int, ...]:
        """Return the indices of units given by index or label, in the order given."""
        if units is None:
            return self.unit_indices
        if not isinstance(units, Iterable) or isinstance(units, (str, Iterator)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise not_units(units)

        indices: list[int] = []
        for unit in units:
            if isinstance(unit, str):
                if unit not in self._l2i:
                    raise ValueError(
                        f"unknown unit labels {[unit]}; "
                        f"the labels are {list(self.labels)}"
                    )
                indices.append(self._l2i[unit])
            elif isinstance(unit, (bool, np.bool_)):
                raise ValueError("give unit indices or labels, not a boolean mask")
            elif isinstance(unit, (int, np.integer)):
                index = unit.__index__()
                if index not in self._i2l:
                    raise ValueError(
                        f"unit index {index} out of range for units {self.unit_indices}"
                    )
                indices.append(index)
            elif is_sequence(unit):
                raise ValueError(
                    f"nested sequence {unit!r}; give one flat sequence of units"
                )
            else:
                raise ValueError(
                    f"non-integer unit index {unit!r}; give an integer index or a label"
                )
        if len(set(indices)) != len(indices):
            raise ValueError(f"units {indices!r} name a unit more than once")
        return tuple(indices)

    def coerce_to_labels(
        self,
        units: Iterable[int | str | np.integer] | None,
    ) -> tuple[str, ...]:
        """Return the labels of units given by index or by label, in the same order.

        Parameters
        ----------
        units : Iterable[int or str] or None
            The units, each given by its index or its label. ``None`` stands for
            all the units.

        Returns
        -------
        tuple[str, ...]
            Their labels.

        Raises
        ------
        TypeError, ValueError
            As for :meth:`coerce_to_indices`.
        """
        return tuple(self._i2l[index] for index in self._ordered_indices(units))

    @cached_property
    def _are_single_letters(self) -> bool:
        return all(len(label) == 1 and label.isalpha() for label in self.labels)

    @property
    def separator(self) -> str:
        """The text between the labels of a set of units.

        This is ``config.infrastructure.label_separator``. If that is ``None``, as
        by default, it is empty if every label is a single letter, as in ``AB``,
        and otherwise a comma, as in ``V1,MT``.
        """
        configured = config.infrastructure.label_separator
        if configured is not None:
            return configured
        return "" if self._are_single_letters else ","

    def label_string(
        self,
        units: Iterable[int | str | np.integer] | None,
        state: Sequence[int] | None = None,
        sep: str | None = None,
    ) -> str:
        """Return the labels of several units as one string.

        If ``state`` is given, the string also shows the state of each unit. A
        label is in lower case if the unit's state is 0 (OFF) and in upper case if
        it is 1 (ON). For higher states, and for a label without letters, the
        state follows as a subscript.

        Parameters
        ----------
        units : Iterable[int or str] or None
            The units, each given by its index or its label. ``None`` stands for
            all the units.
        state : Sequence[int], optional
            The state of each of those units, in the same order. By default the
            labels are written as they are.
        sep : str, optional
            The text to put between labels. The default is :attr:`separator`.

        Returns
        -------
        str
            The labels, or ``"∅"`` if there are no units.

        Raises
        ------
        ValueError
            If ``units`` and ``state`` differ in length, or a unit is unknown.

        Examples
        --------
        >>> UnitLabels("ABC", (0, 1, 2)).label_string((0, 1), (1, 0))
        'Ab'
        >>> UnitLabels(["Ret", "V1"], (0, 1)).label_string((0, 1))
        'Ret,V1'
        """
        labels = self.coerce_to_labels(units)
        if state is not None:
            labels = [
                label_with_state(label, value)
                for label, value in zip(labels, state, strict=True)
            ]
        return (self.separator if sep is None else sep).join(labels) or EMPTY_SET
