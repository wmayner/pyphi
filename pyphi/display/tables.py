# pyright: strict
"""Tables that show only the first rows of a large collection."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from itertools import islice
from typing import Any

from pyphi.conf import config
from pyphi.display.description import Table


def capped_table(
    headers: tuple[str, ...],
    items: Iterable[Any],
    row: Callable[[Any], tuple[Any, ...]],
    total: int,
    cap: int | None = None,
    header_tones: tuple[str | None, ...] = (),
    cell_tones: Callable[[Any], tuple[str | None, ...]] | None = None,
) -> Table:
    """Return a table of the first items of a collection.

    Only the items that are shown are read, so this is fast even for millions of
    relations.

    Parameters
    ----------
    headers : tuple[str, ...]
        The column headers.
    items : Iterable
        The collection.
    row : Callable[[Any], tuple[Any, ...]]
        A function that returns the cells for an item.
    total : int
        The number of items in the collection.
    cap : int, optional
        The largest number of rows. By default,
        ``config.infrastructure.repr_max_table_rows``.
    header_tones : tuple[str or None, ...], optional
        For each column, ``"cause"`` or ``"effect"`` to color its header in HTML.
    cell_tones : Callable[[Any], tuple[str or None, ...]], optional
        A function that returns the same for each cell of an item.

    Returns
    -------
    Table
        The table, with the number of items left out in ``overflow``.
    """
    if cap is None:
        cap = config.infrastructure.repr_max_table_rows
    materialized = list(islice(items, cap))
    rows = tuple(row(item) for item in materialized)
    overflow = max(0, total - len(rows))
    row_tones = tuple(cell_tones(item) for item in materialized) if cell_tones else ()
    return Table(
        headers=headers,
        rows=rows,
        overflow=overflow,
        header_tones=header_tones,
        row_tones=row_tones,
    )
