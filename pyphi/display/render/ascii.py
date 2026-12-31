# pyright: strict
"""Summaries of results as text, in a box."""

from __future__ import annotations

from pyphi.display.description import Description
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.numbers import format_column
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_value
from pyphi.display.render import label_width
from pyphi.display.render import text_width


def _pad(text: str, width: int) -> str:
    """Add spaces to the end of ``text`` until it takes ``width`` columns."""
    return text + " " * (width - text_width(text))


def _edge(left: str, heading: str | None, right: str, width: int) -> str:
    """Return a horizontal line of the box, with a heading in it."""
    text = f"─ {heading} " if heading else ""
    return f"{left}{text}{'─' * (width + 2 - text_width(text))}{right}"


def _table_lines(table: Table) -> list[str]:
    """Return a table as lines of text, with its columns aligned."""
    columns = [
        [header, *format_column([row[i] for row in table.rows])]
        for i, header in enumerate(table.headers)
    ]
    widths = [max(map(text_width, column)) for column in columns]
    lines = [
        "   ".join(map(_pad, cells, widths)).rstrip()
        for cells in zip(*columns, strict=True)
    ]
    if table.overflow:
        lines.append(f"… {format_count(table.overflow)} more")
    return lines


def _section_lines(section: Section, labels: int) -> list[str]:
    """Return the content of a section, with ``labels`` columns for the row labels."""
    lines = [
        f"{_pad(row.label, labels)}   {format_value(row.value)}" for row in section.rows
    ]
    for part in section.body:
        if isinstance(part, Table):
            lines += _table_lines(part)
        else:
            lines += part.text.splitlines()
    return lines


def render(description: Description) -> str:
    """Return a description as text in a box.

    Parameters
    ----------
    description : Description
        What to show.

    Returns
    -------
    str
        Several lines of text, or only the one-line form if there are no sections.
    """
    if not description.sections:
        return description.compact

    labels = label_width(description)
    blocks = [(s.label, _section_lines(s, labels)) for s in description.sections]
    if description.subtitle:
        blocks.insert(0, (None, [description.subtitle]))
    headings = [description.title, *(label for label, _ in blocks if label)]
    lines = [line for _, block in blocks for line in block]
    width = max([text_width(h) + 2 for h in headings] + [text_width(x) for x in lines])

    card = [_edge("╭", description.title, "╮", width)]
    for i, (label, block) in enumerate(blocks):
        if i or label:
            card.append(_edge("├", label, "┤", width))
        card += [f"│ {_pad(line, width)} │" for line in block]
    card.append(_edge("╰", None, "╯", width))
    return "\n".join(card)
