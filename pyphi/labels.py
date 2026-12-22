# pyright: strict
# labels.py
"""Helper class representing labels of substrate nodes."""

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import overload

import numpy as np

from . import validate
from .conf import config
from .conf import fallback
from .models import cmp

_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def subscript(n: int) -> str:
    """Render a non-negative integer as Unicode subscript digits."""
    return str(n).translate(_SUBSCRIPT_DIGITS)


def label_with_state(label: str | int, state: int) -> str:
    """Render one node label together with its state.

    State ``0`` lowercases the label and state ``1`` uppercases it (the
    binary on/off convention). Any state ``≥ 2`` uppercases the label and
    appends the state value as a Unicode subscript, so the representation
    stays unambiguous for k-ary units: ``a`` (0), ``A`` (1), ``A₂`` (2),
    ``A₃`` (3).

    Notes
    -----
    Binary substrates render exactly as the plain upper/lower casing does;
    the subscript appears only where casing alone cannot distinguish the
    state.
    """
    text = str(label)
    if state == 0:
        return text.lower()
    if state == 1:
        return text.upper()
    return text.upper() + subscript(state)


def _is_sequence(x: object) -> bool:
    """Whether ``x`` is a sequence of values rather than one index or label."""
    return isinstance(x, Iterable) and not isinstance(x, str)


def default_label(index: int) -> str:
    """Default label for a unit."""
    return f"u{index}"


def default_labels(indices: Sequence[int]) -> tuple[str, ...]:
    """Default labels for several units."""
    return tuple(default_label(i) for i in indices)


class UnitLabels(Sequence[str]):
    """Text labels for nodes in a substrate.

    Labels can either be instantiated as a tuple of strings:

        >>> UnitLabels(('A', 'IN'), (0, 1))
        UnitLabels(('A', 'IN'))

    Or, if all labels are a single character, as a string:

        >>> UnitLabels('AB', (0, 1))
        UnitLabels(('A', 'B'))
    """

    def __init__(
        self,
        labels: str | Sequence[str] | None,
        unit_indices: Sequence[int],
    ) -> None:
        if labels is None:
            labels = default_labels(unit_indices)

        self.labels: tuple[str, ...] = tuple(labels)
        self.unit_indices: tuple[int, ...] = tuple(unit_indices)

        validate.unit_labels(self.labels, self.unit_indices)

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
        return self._i2l[index]

    def label2index(self, label: str) -> int:
        return self._l2i[label]

    def labels2indices(self, labels: Sequence[str]) -> tuple[int, ...]:
        """Convert a tuple of unit labels to unit indices."""
        unknown = [label for label in labels if label not in self._l2i]
        if unknown:
            raise ValueError(
                f"unknown unit labels {unknown}; the labels are {list(self.labels)}"
            )
        return tuple(self._l2i[label] for label in labels)

    def indices2labels(self, indices: Sequence[int]) -> tuple[str, ...]:
        """Convert a tuple of node indices to node labels."""
        return tuple(self._i2l[index] for index in indices)

    def coerce_to_indices(
        self,
        nodes: Iterable[int | str | np.integer] | None,
    ) -> tuple[int, ...]:
        """Return the sorted node indices for ``nodes``, which may be given
        either as integer indices or as node labels.

        Raises
        ------
        TypeError
            If ``nodes`` is not iterable, or is a string (a label must be
            given inside a tuple, such as ``("A",)``).
        ValueError
            If ``nodes`` contains booleans,
            non-integer numbers, or nested sequences, names an unknown label
            or an out-of-range index, or names a unit more than once.
        """
        return tuple(sorted(self._ordered_indices(nodes)))

    def _ordered_indices(self, nodes: Iterable[object] | None) -> tuple[int, ...]:
        """Resolve a sequence of units while preserving its order."""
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
        """Return the node labels for ``nodes``, which may be given either as
        labels or as integer indices.
        """
        return self.indices2labels(self._ordered_indices(nodes))

    def label_string(
        self,
        nodes: Iterable[int | str | np.integer] | None,
        state: Sequence[int],
        sep: str | None = None,
    ) -> str:
        """Return a single string labeling the nodes."""
        separator = fallback(
            sep,
            config.infrastructure.label_separator,
        )
        assert separator is not None, "LABEL_SEPARATOR must be set in config"
        return separator.join(
            self.set_case_by_state(self.coerce_to_labels(nodes), state)
        )

    def set_case_by_state(
        self,
        labels: Sequence[str | int],
        states: Sequence[int],
    ) -> list[str]:
        """Return a list of labels with case set by the corresponding state."""
        return [
            label_with_state(label, state)
            for label, state in zip(labels, states, strict=True)
        ]
