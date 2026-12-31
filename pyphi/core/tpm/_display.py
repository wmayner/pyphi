# pyright: strict
"""The tables that display and export TPMs and connectivity matrices.

:class:`~pyphi.substrate.Substrate` uses the same tables as the TPM classes.
This module also imports the optional ``xarray`` package for the TPMs'
``to_xarray`` methods.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

from pyphi.conf import config
from pyphi.display import Table
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.utils import all_states

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
    from numpy.typing import NDArray

    from pyphi.labels import UnitLabels

MAX_GRID_COLUMNS = 16


def require_xarray() -> Any:
    """Import the optional ``xarray`` package, or say how to install it.

    Returns
    -------
    module
        The ``xarray`` module.

    Raises
    ------
    MissingOptionalDependenciesError
        If ``xarray`` is not installed.
    """
    try:
        import xarray as xr
    except ModuleNotFoundError as error:
        raise MissingOptionalDependenciesError(
            "to_xarray() requires the xarray package; "
            'install it with `pip install "pyphi[xarray]"`.'
        ) from error
    return xr


def format_units(unit_labels: UnitLabels, indices: Sequence[int]) -> str:
    """Return a set of units as text, leaving out the middle if there are too many."""
    if len(indices) <= MAX_GRID_COLUMNS:
        return unit_labels.label_string(indices)
    head = unit_labels.label_string(indices[:8])
    tail = unit_labels.label_string(indices[-2:])
    return unit_labels.separator.join((head, "…", tail))


def next_state_frame(
    unit_labels: Sequence[str],
    alphabet_sizes: Sequence[int],
    state_axis_sizes: Sequence[int],
    distribution: Callable[[int, tuple[int, ...]], NDArray[np.float64]],
) -> pd.DataFrame:
    """Return the probabilities of each unit's next state as a data frame.

    For binary units it has one row per current state and one column per unit, which
    holds the probability that the unit is in state 1 next. The index has a level per
    unit, named after it. If a unit has more states, there is one row per current
    state, unit and next state instead.

    Parameters
    ----------
    unit_labels : sequence of str
        The names of the units.
    alphabet_sizes : sequence of int
        The number of states of each unit.
    state_axis_sizes : sequence of int
        The number of current states of each unit, which is 1 for a unit that is held
        in one state.
    distribution : callable
        A function that takes a unit's index and a current state, and returns the
        probabilities of the unit's next states.
    """
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs]

    states = list(all_states(state_axis_sizes))
    units = range(len(unit_labels))
    if all(size == 2 for size in alphabet_sizes):
        return pd.DataFrame(
            [[float(distribution(i, state)[1]) for i in units] for state in states],
            index=pd.MultiIndex.from_tuples(states, names=unit_labels)
            if len(units) > 1
            else pd.Index([state[0] for state in states], name=unit_labels[0]),
            columns=pd.Index(unit_labels),
        )
    return pd.DataFrame(
        [
            {
                "state": state,
                "unit": unit_labels[i],
                "next_state": next_state,
                "probability": float(distribution(i, state)[next_state]),
            }
            for state in states
            for i in units
            for next_state in range(alphabet_sizes[i])
        ]
    )


def format_state(state: Sequence[int]) -> str:
    """Return a state as text, leaving out the middle if it has too many units."""
    if len(state) <= MAX_GRID_COLUMNS:
        return str(tuple(map(int, state)))
    head = ", ".join(map(str, state[:8]))
    tail = ", ".join(map(str, state[-2:]))
    return f"({head}, …, {tail})"


def state_by_unit_grid(
    *,
    unit_labels: Sequence[str],
    state_axis_sizes: Sequence[int],
    prob_on_for_state: Callable[[tuple[int, ...]], Sequence[float]],
    max_cols: int = MAX_GRID_COLUMNS,
) -> Table:
    """Return a state-by-unit table: one row per current state, one column per unit.

    Rows are in little-endian order. Each cell is the probability that the unit is
    in state 1 next. At most ``config.infrastructure.repr_max_table_rows`` rows and
    ``max_cols`` unit columns are shown.
    """
    cap = config.infrastructure.repr_max_table_rows
    total = 1
    for size in state_axis_sizes:
        total *= size
    n_units = len(unit_labels)
    hidden_cols = max(0, n_units - max_cols)
    shown_cols = min(n_units, max_cols)
    if hidden_cols:
        headers: tuple[str, ...] = (
            "state",
            *unit_labels[:shown_cols],
            f"…+{hidden_cols}",
        )
    else:
        headers = ("state", *unit_labels)
    rows: list[tuple[Any, ...]] = []
    for i, state in enumerate(all_states(tuple(state_axis_sizes))):
        if i >= cap:
            break
        probs = [float(p) for p in prob_on_for_state(state)[:shown_cols]]
        if hidden_cols:
            rows.append((format_state(state), *probs, "…"))
        else:
            rows.append((format_state(state), *probs))
    overflow = max(0, total - len(rows))
    return Table(headers=headers, rows=tuple(rows), grid=True, overflow=overflow)


def distribution_grid(
    *,
    unit_labels: Sequence[str],
    alphabet_sizes: Sequence[int],
    dist_for_state: Callable[[tuple[int, ...]], Sequence[Sequence[float]]],
    state_axis_sizes: Sequence[int] | None = None,
    max_cols: int = MAX_GRID_COLUMNS,
) -> Table:
    """Return a table of next-state probabilities, one column per state of each unit.

    Used for TPMs with units that have more than two states. Rows are current
    states in little-endian order and columns are labeled ``"{unit_label}={state}"``.
    ``state_axis_sizes`` gives the number of current states of each unit where that
    differs from ``alphabet_sizes`` because some units are held in one state. At
    most ``config.infrastructure.repr_max_table_rows`` rows and ``max_cols``
    probability columns are shown.
    """
    cap = config.infrastructure.repr_max_table_rows
    n_units = len(alphabet_sizes)
    if state_axis_sizes is None:
        state_axis_sizes = alphabet_sizes
    total = 1
    for size in state_axis_sizes:
        total *= size
    total_cols = sum(alphabet_sizes)
    hidden_cols = max(0, total_cols - max_cols)
    shown_cols = min(total_cols, max_cols)
    all_headers = [
        f"{unit_labels[unit]}={state}"
        for unit in range(n_units)
        for state in range(alphabet_sizes[unit])
    ]
    if hidden_cols:
        headers: tuple[str, ...] = (
            "state",
            *all_headers[:shown_cols],
            f"…+{hidden_cols}",
        )
    else:
        headers = ("state", *all_headers)
    rows: list[tuple[Any, ...]] = []
    for i, state in enumerate(all_states(tuple(state_axis_sizes))):
        if i >= cap:
            break
        flat: list[float] = []
        for dist in dist_for_state(state):
            for p in dist:
                flat.append(float(p))
                if len(flat) >= shown_cols:
                    break
            if len(flat) >= shown_cols:
                break
        if hidden_cols:
            rows.append((format_state(state), *flat, "…"))
        else:
            rows.append((format_state(state), *flat))
    overflow = max(0, total - len(rows))
    return Table(headers=headers, rows=tuple(rows), grid=True, overflow=overflow)


def matrix_grid(
    row_labels: Sequence[str],
    cell: Callable[[int, int], str],
    *,
    column_labels: Sequence[str] | None = None,
    corner: str = "",
    max_size: int = MAX_GRID_COLUMNS,
) -> Table:
    """Return a matrix as a table with labeled rows and columns.

    The columns have the labels of the rows, unless ``column_labels`` are given.
    ``corner`` is the text above the row labels. At most ``max_size`` rows and columns
    are shown.
    """
    columns = row_labels if column_labels is None else column_labels
    more = len(columns) - max_size
    shown = range(min(len(columns), max_size))
    return Table(
        headers=(corner, *columns[:max_size], *([f"…+{more}"] if more > 0 else [])),
        rows=tuple(
            (label, *(cell(i, j) for j in shown), *(["…"] if more > 0 else []))
            for i, label in enumerate(row_labels[:max_size])
        ),
        grid=True,
        overflow=max(0, len(row_labels) - max_size),
    )


def connectivity_grid(unit_labels: Sequence[str], cm: Any) -> Table:
    """Return a connectivity matrix as a table of ``1`` (connection) and ``·`` (none).

    Connections go from the unit of the row to the unit of the column.
    """
    return matrix_grid(unit_labels, lambda i, j: "1" if cm[i][j] else "·")
