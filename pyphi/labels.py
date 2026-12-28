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


def _is_sequence(x: object) -> bool:
    """Return whether ``x`` is a sequence of values, not one index or label."""
    return isinstance(x, Iterable) and not isinstance(x, str)


def default_label(index: int) -> str:
    """Return the label that a unit has if none is given, such as ``"u0"``."""
    return f"u{index}"


def default_labels(indices: Sequence[int]) -> tuple[str, ...]:
    """Return the labels that units have if none are given, such as ``"u0"``."""
    return tuple(default_label(i) for i in indices)


class UnitLabels(Sequence[str]):
    """The labels of the units of a substrate.

    ``substrate.unit_labels`` is one. It converts between labels and indices, and
    writes sets of units as text. Iterating over it gives the labels.

    Parameters
    ----------
    labels : str or Sequence[str] or None
        One label for each unit, all different. A string gives one single-letter
        label for each character. ``None`` gives ``u0``, ``u1`` and so on.
    unit_indices : Sequence[int]
        The indices of the units, in the same order.

    Attributes
    ----------
    labels : tuple[str, ...]
        The labels.
    unit_indices : tuple[int, ...]
        The indices.

    Raises
    ------
    ValueError
        If a label is not a string, if labels or indices repeat, or if their
        numbers differ.

    Examples
    --------
    >>> labels = UnitLabels(("A", "IN"), (0, 1))
    >>> labels
    UnitLabels(('A', 'IN'))
    >>> labels.labels2indices(["IN"])
    (1,)
    >>> UnitLabels("AB", (0, 1))
    UnitLabels(('A', 'B'))
    """

    def __init__(
        self,
        labels: str | Sequence[str] | None,
        unit_indices: Sequence[int],
    ) -> None:
        if labels is None:
            labels = default_labels(unit_indices)

        labels = tuple(labels)
        self.unit_indices: tuple[int, ...] = tuple(unit_indices)

        validate.unit_labels(labels, self.unit_indices)
        # The strings of a NumPy array are strings of another type, which prints
        # differently and cannot be saved.
        self.labels: tuple[str, ...] = tuple(map(str, labels))

        # Dicts mapping indices to labels and vice versa
        self._l2i = dict(zip(self.labels, self.unit_indices, strict=False))
        self._i2l = dict(zip(self.unit_indices, self.labels, strict=False))
        self._hash: int | None = None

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
        return f"UnitLabels({self.labels})"

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitLabels):
            return NotImplemented
        return self.labels == other.labels and self.unit_indices == other.unit_indices

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash((self.labels, self.unit_indices))
        return self._hash

    def index2label(self, index: int) -> str:
        """Return the label of the unit with this index.

        Raises
        ------
        KeyError
            If no unit has the index.
        """
        return self._i2l[index]

    def label2index(self, label: str) -> int:
        """Return the index of the unit with this label.

        Raises
        ------
        KeyError
            If no unit has the label.
        """
        return self._l2i[label]

    def labels2indices(self, labels: Sequence[str]) -> tuple[int, ...]:
        """Return the indices of the units with these labels, in the same order.

        Parameters
        ----------
        labels : Sequence[str]
            The labels.

        Returns
        -------
        tuple[int, ...]
            The indices.

        Raises
        ------
        ValueError
            If no unit has one of the labels.
        """
        unknown = [label for label in labels if label not in self._l2i]
        if unknown:
            raise ValueError(
                f"unknown unit labels {unknown}; the labels are {list(self.labels)}"
            )
        return tuple(self._l2i[label] for label in labels)

    def indices2labels(self, indices: Sequence[int]) -> tuple[str, ...]:
        """Return the labels of the units with these indices, in the same order.

        Parameters
        ----------
        indices : Sequence[int]
            The indices.

        Returns
        -------
        tuple[str, ...]
            The labels.

        Raises
        ------
        KeyError
            If no unit has one of the indices.
        """
        return tuple(self._i2l[index] for index in indices)

    def coerce_to_indices(
        self,
        nodes: Iterable[int | str | np.integer] | None,
    ) -> tuple[int, ...]:
        """Return the indices of units given by index or by label, in ascending order.

        Parameters
        ----------
        nodes : Iterable[int or str] or None
            The units, each given by its index or its label. ``None`` stands for
            all the units.

        Returns
        -------
        tuple[int, ...]
            Their indices, sorted.

        Raises
        ------
        TypeError
            If ``nodes`` is a single index or a string. Write one unit as
            ``("A",)`` or ``(0,)``.
        ValueError
            If an index or label is unknown, if a unit is given twice, or if an
            element is neither an integer nor a string.
        """
        return tuple(sorted(self._ordered_indices(nodes)))

    def _ordered_indices(self, nodes: Iterable[object] | None) -> tuple[int, ...]:
        """Return the indices of units given by index or label, in the order given."""
        if nodes is None:
            return self.unit_indices
        if not isinstance(nodes, Iterable) or isinstance(nodes, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(
                "expected a sequence of node indices or labels, such as (0, 1) "
                f"or ('A', 'B'); got {nodes!r}"
            )

        indices: list[int] = []
        for node in nodes:
            if isinstance(node, str):
                if node not in self._l2i:
                    raise ValueError(
                        f"unknown unit labels {[node]}; "
                        f"the labels are {list(self.labels)}"
                    )
                indices.append(self._l2i[node])
            elif isinstance(node, (bool, np.bool_)):
                raise ValueError("give unit indices or labels, not a boolean mask")
            elif isinstance(node, (int, np.integer)):
                index = node.__index__()
                if index not in self._i2l:
                    raise ValueError(
                        f"unit index {index} out of range for units {self.unit_indices}"
                    )
                indices.append(index)
            elif _is_sequence(node):
                raise ValueError(
                    f"nested sequence {node!r}; give one flat sequence of units"
                )
            else:
                raise ValueError(
                    f"non-integer unit index {node!r}; give an integer index or a label"
                )
        if len(set(indices)) != len(indices):
            raise ValueError(f"units {indices!r} name a unit more than once")
        return tuple(indices)

    def coerce_to_labels(
        self,
        nodes: Iterable[int | str | np.integer] | None,
    ) -> tuple[str, ...]:
        """Return the labels of units given by index or by label, in the same order.

        Parameters
        ----------
        nodes : Iterable[int or str] or None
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
        return self.indices2labels(self._ordered_indices(nodes))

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
        nodes: Iterable[int | str | np.integer] | None,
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
        nodes : Iterable[int or str] or None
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
            If ``nodes`` and ``state`` differ in length, or a unit is unknown.

        Examples
        --------
        >>> UnitLabels("ABC", (0, 1, 2)).label_string((0, 1), (1, 0))
        'Ab'
        >>> UnitLabels(["Ret", "V1"], (0, 1)).label_string((0, 1))
        'Ret,V1'
        """
        labels: Sequence[str] = self.coerce_to_labels(nodes)
        if state is not None:
            labels = self.set_case_by_state(labels, state)
        return (self.separator if sep is None else sep).join(labels) or EMPTY_SET

    def set_case_by_state(
        self,
        labels: Sequence[str | int],
        states: Sequence[int],
    ) -> list[str]:
        """Return labels in the form that shows each unit's state.

        Parameters
        ----------
        labels : Sequence[str or int]
            The labels.
        states : Sequence[int]
            The state of each unit, in the same order.

        Returns
        -------
        list[str]
            Each label as :func:`label_with_state` writes it.
        """
        return [
            label_with_state(label, state)
            for label, state in zip(labels, states, strict=True)
        ]
