# pyright: strict
"""The parts of a result's display: rows, tables and sections.

A result class returns a :class:`Description` from its ``_describe()`` method.
It says what to show, and ``pyphi.display.render`` decides how.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from typing import Any

from pyphi.conf import config as _config


def system_phi_label(config: Any, sia: Any = None) -> str:
    """Return the symbol of the system-level φ under a formalism.

    Under IIT 4.0 that is φₛ, the system integrated information. It is a different
    quantity from Φ, the structure integrated information. Under IIT 3.0, Φ is the
    symbol of the system-level quantity.

    Parameters
    ----------
    config : ConfigSnapshot or None
        The settings recorded in the result.
    sia : SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis, optional
        The system analysis, which shows the formalism if ``config`` is ``None``.

    Returns
    -------
    str
        ``"Φ"`` under IIT 3.0 and ``"φ_s"`` otherwise.
    """
    version = getattr(
        getattr(getattr(config, "formalism", None), "iit", None), "version", None
    )
    if version is None:
        version = getattr(sia, "_formalism_family", None)
    return "Φ" if version == "IIT_3_0" else "φ_s"


@dataclass(frozen=True)
class Row:
    """A line with a label and a value.

    Attributes
    ----------
    label : str
        The label.
    value : Any
        The value.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the value in HTML.
    """

    label: str
    value: Any
    tone: str | None = None


@dataclass(frozen=True)
class Table:
    """A table, such as a list of distinctions.

    Attributes
    ----------
    headers : tuple[str, ...]
        The column headers.
    rows : tuple[tuple[Any, ...], ...]
        The rows that are shown.
    overflow : int
        How many more rows there are. The number is shown below the table.
    grid : bool
        Whether it is a matrix, such as a table of cut connections, which HTML
        shows in a more compact form.
    header_tones : tuple[str or None, ...]
        For each column, ``"cause"`` or ``"effect"`` to color its header in HTML.
    row_tones : tuple[tuple[str or None, ...], ...]
        For each row, the same for each of its cells.
    """

    headers: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    overflow: int = 0
    grid: bool = False  # matrix-style (e.g. a cut grid): tight, center-aligned
    # Optional per-column semantic tone for the header cells (HTML colors them).
    header_tones: tuple[str | None, ...] = ()
    # Optional per-cell semantic tone, aligned with ``rows`` (HTML colors them).
    row_tones: tuple[tuple[str | None, ...], ...] = ()


@dataclass(frozen=True)
class Inline:
    """Text that is shown as it is.

    Attributes
    ----------
    text : str
        The text.
    """

    text: str


@dataclass(frozen=True)
class Section:
    """A group of lines and tables under a heading.

    Attributes
    ----------
    label : str or None
        The heading.
    rows : tuple[Row, ...]
        The lines, which come first.
    body : tuple[Table or Inline, ...]
        What follows them.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the heading in HTML.
    """

    label: str | None = None
    rows: tuple[Row, ...] = ()
    body: tuple[Table | Inline, ...] = ()
    tone: str | None = None


@dataclass(frozen=True)
class Description:
    """Everything that is shown for a result.

    Attributes
    ----------
    title : str
        The title.
    compact : str
        The one-line form, used inside other results and at the lowest level of
        detail.
    subtitle : str or None
        A line below the title.
    sections : tuple[Section, ...]
        The sections. Without any, only the one-line form is shown.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the title in HTML.
    """

    title: str
    compact: str
    subtitle: str | None = None
    sections: tuple[Section, ...] = ()
    tone: str | None = None


def tone_of(label: object) -> str | None:
    """Return which color to use for a direction.

    Parameters
    ----------
    label : Direction or str
        The direction.

    Returns
    -------
    str or None
        ``"cause"`` or ``"effect"``, or ``None`` for anything else, such as
        ``Direction.BIDIRECTIONAL``.
    """
    name = str(label).lower()
    return name if name in ("cause", "effect") else None


def capped_table(
    headers: tuple[str, ...],
    items: Iterable[Any],
    row: Callable[[Any], tuple[Any, ...]],
    total: int,
    header_tones: tuple[str | None, ...] = (),
    cell_tones: Callable[[Any], tuple[str | None, ...]] | None = None,
) -> Table:
    """Return a table of the first items of a collection.

    It has at most ``config.infrastructure.repr_max_table_rows`` rows. Only the items
    that are shown are read, so this is fast even for millions of relations.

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
    header_tones : tuple[str or None, ...], optional
        For each column, ``"cause"`` or ``"effect"`` to color its header in HTML.
    cell_tones : Callable[[Any], tuple[str or None, ...]], optional
        A function that returns the same for each cell of an item.

    Returns
    -------
    Table
        The table, with the number of items left out in ``overflow``.
    """
    shown = list(islice(items, _config.infrastructure.repr_max_table_rows))
    return Table(
        headers=headers,
        rows=tuple(row(item) for item in shown),
        overflow=max(0, total - len(shown)),
        header_tones=header_tones,
        row_tones=tuple(cell_tones(item) for item in shown) if cell_tones else (),
    )
