# pyright: strict
"""The parts of a result's display: rows, tables and sections.

A result class returns a :class:`Description` from its ``_describe()`` method.
It says what to show, and ``pyphi.display.render`` decides how.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def system_label(result: Any) -> str | None:
    """Return the labels of a system's units, separated by commas.

    Parameters
    ----------
    result : SystemIrreducibilityAnalysis or other result
        A result with ``unit_indices`` and ``unit_labels``.

    Returns
    -------
    str or None
        The labels, or the indices if there are no labels. ``None`` if the result
        does not record its units.
    """
    indices = result.unit_indices
    if indices is None:
        return None
    labels = result.unit_labels
    return ",".join(
        map(str, indices if labels is None else labels.coerce_to_labels(indices))
    )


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
    extra : tuple[tuple[str, Any], ...]
        Further pairs of a name and a value, shown on the same line.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the value in HTML.
    """

    label: str
    value: Any
    extra: tuple[tuple[str, Any], ...] = ()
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
    html : str or None
        The HTML to use instead in a notebook.
    """

    text: str
    html: str | None = None


@dataclass(frozen=True)
class Nested:
    """Another result, shown on one line.

    Attributes
    ----------
    description : Description
        The description of the other result.
    """

    description: Description


Component = Row | Table | Inline | Nested


@dataclass(frozen=True)
class Section:
    """A group of lines and tables under a heading.

    Attributes
    ----------
    label : str or None
        The heading.
    rows : tuple[Row, ...]
        The lines, which come first.
    body : tuple[Row or Table or Inline or Nested, ...]
        What follows them.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the heading in HTML.
    """

    label: str | None = None
    rows: tuple[Row, ...] = ()
    body: tuple[Component, ...] = ()
    tone: str | None = None


@dataclass(frozen=True)
class Description:
    """Everything that is shown for a result.

    Attributes
    ----------
    title : str
        The title.
    subtitle : str or None
        A line below the title.
    sections : tuple[Section, ...]
        The sections. Without any, only one line is shown.
    compact : str or None
        The one-line form, used inside other results and at the lowest level of
        detail. The title is used if there is none.
    tone : str or None
        ``"cause"`` or ``"effect"`` to color the title in HTML.
    """

    title: str
    subtitle: str | None = None
    sections: tuple[Section, ...] = ()
    compact: str | None = None
    tone: str | None = None


def card_label_width(description: Description) -> int:
    """Return the length of the longest row label in a description.

    The values in all sections are aligned to it.
    """
    width = 0
    for section in description.sections:
        for row in section.rows:
            width = max(width, len(row.label))
        for comp in section.body:
            if isinstance(comp, Row):
                width = max(width, len(comp.label))
    return width
