# pyright: strict
"""Matrix-grid builders for TPM and substrate display, plus the xarray export.

The grid :class:`~pyphi.display.Table` builders here are shared: a TPM renders
its own state-by-unit card from them, and a :class:`~pyphi.substrate.Substrate`
embeds the same grids (connectivity + TPM) in its card.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

from pyphi.conf import config
from pyphi.display import Table
from pyphi.utils import all_states

MAX_GRID_COLUMNS = 16


def require_xarray() -> Any:
    """Import and return the ``xarray`` module, or raise a helpful error."""
    try:
        import xarray as xr
    except ImportError as e:  # pragma: no cover - depends on optional install
        raise ImportError(
            "to_xarray() requires the optional 'xarray' dependency; "
            "install with `pip install pyphi[xarray]`."
        ) from e
    return xr


def format_items(
    items: Sequence[str],
    max_items: int = MAX_GRID_COLUMNS,
    *,
    head: int = 8,
    tail: int = 2,
) -> str:
    """Join ``items`` with commas, eliding the middle when longer than ``max_items``."""
    if len(items) <= max_items:
        return ", ".join(items)
    return f"{', '.join(items[:head])}, …, {', '.join(items[-tail:])}"


def _state_label(state: tuple[int, ...]) -> str:
    if len(state) <= MAX_GRID_COLUMNS:
        return "(" + ",".join(map(str, state)) + ")"
    head = ",".join(map(str, state[:8]))
    tail = ",".join(map(str, state[-2:]))
    return f"({head},…,{tail})"


def state_by_unit_grid(
    *,
    unit_labels: Sequence[str],
    state_axis_sizes: Sequence[int],
    prob_on_for_state: Callable[[tuple[int, ...]], Sequence[float]],
    max_cols: int = MAX_GRID_COLUMNS,
) -> Table:
    """A state-by-unit matrix grid: rows = current state (little-endian), columns
    = units (labeled by ``unit_labels``), cell = ``P(unit "on" | state)``.

    Capped at ``config.infrastructure.repr_max_table_rows`` rows and
    ``max_cols`` unit columns.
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
            rows.append((_state_label(state), *probs, "…"))
        else:
            rows.append((_state_label(state), *probs))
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
    """A full per-unit next-state distribution grid: rows = current state, columns
    = ``(unit, next-state)`` pairs labeled ``"{unit_label}={state}"``, cell =
    ``P(unit = next-state | state)``.

    Used for non-binary TPMs, where a single "on" probability per unit does not
    apply. ``state_axis_sizes`` gives the sizes of the current-state axes when
    they differ from the output alphabets (e.g. a conditioned view whose fixed
    input axes are singletons); when ``None``, the output alphabets are used.
    Capped at ``config.infrastructure.repr_max_table_rows`` rows and
    ``max_cols`` value columns.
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
            rows.append((_state_label(state), *flat, "…"))
        else:
            rows.append((_state_label(state), *flat))
    overflow = max(0, total - len(rows))
    return Table(headers=headers, rows=tuple(rows), grid=True, overflow=overflow)


def matrix_grid(
    labels: Sequence[str],
    cell: Callable[[int, int], str],
    *,
    max_size: int = MAX_GRID_COLUMNS,
) -> Table:
    """Labeled square-matrix grid, capped to ``max_size × max_size``."""
    str_labels = [str(label) for label in labels]
    n = len(str_labels)
    shown = min(n, max_size)
    hidden = max(0, n - shown)
    if hidden:
        headers: tuple[str, ...] = ("", *str_labels[:shown], f"…+{hidden}")
        rows = tuple(
            (str_labels[i], *(cell(i, j) for j in range(shown)), "…")
            for i in range(shown)
        )
    else:
        headers = ("", *str_labels)
        rows = tuple((str_labels[i], *(cell(i, j) for j in range(n))) for i in range(n))
    return Table(headers=headers, rows=rows, grid=True, overflow=hidden)


def connectivity_grid(unit_labels: Sequence[str], cm: Any) -> Table:
    """An adjacency-matrix grid: rows = from-unit, columns = to-unit, cell =
    ``1`` for a connection and ``·`` for none.
    """
    return matrix_grid(unit_labels, lambda i, j: "1" if cm[i][j] else "·")
