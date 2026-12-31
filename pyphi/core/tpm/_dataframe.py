"""Reading of transition probabilities from a pandas DataFrame by label names."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import pandas as pd


def is_dataframe(obj: object) -> TypeGuard[pd.DataFrame]:
    """Return whether an object is a ``pandas.DataFrame``, without importing pandas."""
    # While another thread imports pandas, it is there without its classes.
    dataframe = getattr(sys.modules.get("pandas"), "DataFrame", None)
    return dataframe is not None and isinstance(obj, dataframe)


def in_standard_order(
    table: pd.DataFrame, unit_labels: Sequence[str] | None
) -> tuple[pd.DataFrame, Sequence[str] | None]:
    """Return a table with the rows and columns in PyPhi's order, and the units' labels.

    The table has a row for each state of binary units, and a column for each unit or
    for each next state. A table that has neither shape is returned unchanged.

    Parameters
    ----------
    table : pandas.DataFrame
        The transition probabilities. States are given by an index with a level for each
        unit, or by their row number in PyPhi's order. The levels and columns can have
        the units' labels as names, in any order. If only the levels or only the columns
        have names, these apply to both.
    unit_labels : sequence of str, optional
        The labels of the units. By default, the names in the table.

    Raises
    ------
    ValueError
        If the names in the table and ``unit_labels`` are not the same, or if a state is
        missing or occurs twice.
    """
    n = table.index.nlevels
    if n == 1:
        n = max(len(table).bit_length() - 1, 1)
    by_state = table.columns.nlevels == n > 1 or table.shape[1] == 2**n
    if not by_state and table.shape[1] != n:
        return table, unit_labels

    levels = _names(_level_names(table.index, n), "levels of the index")
    side = "levels of the columns" if by_state else "columns"
    columns = _names(_level_names(table.columns, n) if by_state else table.columns, side)
    levels, columns = levels or columns, columns or levels
    if unit_labels is None:
        unit_labels = levels
    if levels is None or columns is None or unit_labels is None:
        level_order = column_order = list(range(n))
    else:
        level_order = _order(levels, unit_labels, "levels of the index")
        column_order = _order(columns, unit_labels, side)
    rows = _state_positions(table.index, level_order, "row")
    if by_state:
        column_order = _state_positions(table.columns, column_order, "column")
    return table.iloc[rows, column_order], unit_labels


def _level_names(index: pd.Index, n: int) -> Iterable[Any]:
    """Return the names of the levels, if the index has one for each of ``n`` units."""
    return index.names if index.nlevels == n else (None,) * n


def _names(names: Iterable[Any], what: str) -> tuple[str, ...] | None:
    """Return the names of the units in a table, or ``None`` if they have none."""
    names = tuple(names)
    if all(isinstance(name, str) for name in names):
        return names
    if all(name is None for name in names) or names == tuple(range(len(names))):
        return None
    raise ValueError(
        f"the {what} of the table must be named after the units; got {names}"
    )


def _order(names: Sequence[str], unit_labels: Sequence[str], what: str) -> list[int]:
    """Return the position of each unit among the names in a table."""
    if sorted(names) != sorted(unit_labels):
        raise ValueError(
            f"the {what} of the table are named {', '.join(map(repr, names))}, but the "
            f"units are {', '.join(map(repr, unit_labels))}. Give each one the name of "
            "its unit."
        )
    return [names.index(label) for label in unit_labels]


def _state_positions(
    index: pd.Index, order: Sequence[int], what: str
) -> NDArray[np.intp]:
    """Return the position of every state, in PyPhi's order, along one side of a table.

    ``order`` gives the level of the index that holds each unit's state.
    """
    n = len(order)
    if index.nlevels == n:
        states = [np.asarray(index.get_level_values(level)) for level in order]
        valid = all(np.isin(values, (0, 1)).all() for values in states)
    else:
        numbers = np.asarray(index)
        valid = bool(np.isin(numbers, np.arange(2**n)).all())
        states = [numbers.astype(int) >> level & 1 for level in order] if valid else []
    if not valid:
        raise ValueError(
            f"the {what}s of the table must be labeled with the states of binary units: "
            "use an index with one level for each unit, which contains 0 and 1"
        )
    numbers = sum(values.astype(int) << unit for unit, values in enumerate(states))
    counts = np.bincount(numbers, minlength=2**n)
    if (counts != 1).any():
        number = int(np.flatnonzero(counts != 1)[0])
        state = tuple(number >> unit & 1 for unit in range(n))
        found = "more than one" if counts[number] else "no"
        raise ValueError(f"the table has {found} {what} for the state {state}")
    return np.argsort(numbers)
