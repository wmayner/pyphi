"""Summaries of results as text, in a box."""

from __future__ import annotations

from pyphi.display.description import Description
from pyphi.display.description import Inline
from pyphi.display.description import Nested
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.description import card_label_width
from pyphi.display.numbers import format_column
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_value

H = "─"
V = "│"
TL, TR, BL, BR = "╭", "╮", "╰", "╯"
ML, MR = "├", "┤"


def _vis_len(text: str) -> int:
    """Return how many characters wide a line of text is."""
    return len(text)


def _pad(text: str, width: int) -> str:
    """Add spaces to the end of ``text`` until it is ``width`` characters wide."""
    pad = width - _vis_len(text)
    return text + " " * pad if pad > 0 else text


def _framed(content: str, inner_width: int) -> str:
    """Return a line of content between the left and right edges of the box."""
    return f"{V} {_pad(content, inner_width)} {V}"


def _format_rows(rows: tuple[Row, ...], label_w: int | None = None) -> list[str]:
    """Return rows as lines of text, with their values aligned.

    ``label_w`` is the width to give the labels. By default it is that of the
    longest one.
    """
    if not rows:
        return []
    if label_w is None:
        label_w = max(_vis_len(row.label) for row in rows)
    lines = []
    for row in rows:
        parts = [f"{_pad(row.label, label_w)}   {format_value(row.value)}"]
        for name, val in row.extra:
            parts.append(f"{name} {format_value(val)}")
        lines.append("   ".join(parts))
    return lines


def _format_table(table: Table) -> list[str]:
    """Return a table as lines of text, with its columns aligned."""
    ncols = len(table.headers)
    columns = [format_column([row[c] for row in table.rows]) for c in range(ncols)]
    cells = [list(table.headers)] + [list(r) for r in zip(*columns, strict=True)]
    widths = [max(_vis_len(row[c]) for row in cells) for c in range(ncols)]
    lines = [
        "   ".join(_pad(row[c], widths[c]) for c in range(ncols)).rstrip()
        for row in cells
    ]
    if table.overflow:
        lines.append(f"… {format_count(table.overflow)} more")
    return lines


def _compact(description: Description) -> str:
    """Return the one-line form of a description."""
    if description.compact is not None:
        return description.compact
    if description.subtitle:
        return f"{description.title}  {description.subtitle}"
    return description.title


def _section_lines(section: Section, label_w: int | None = None) -> list[str]:
    """Return the content of a section as lines of text."""
    lines = list(_format_rows(section.rows, label_w))
    for comp in section.body:
        if isinstance(comp, Table):
            lines.extend(_format_table(comp))
        elif isinstance(comp, Inline):
            lines.extend(comp.text.splitlines())
        elif isinstance(comp, Row):
            lines.extend(_format_rows((comp,), label_w))
        elif isinstance(comp, Nested):
            lines.append(_compact(comp.description))
    return lines


def _top_border(title: str, inner_width: int) -> str:
    prefix = f"{TL}{H} {title} "
    fill = inner_width + 4 - _vis_len(prefix) - 1
    return f"{prefix}{H * max(fill, 0)}{TR}"


def _divider(label: str | None, inner_width: int) -> str:
    if label is None:
        return f"{ML}{H * (inner_width + 2)}{MR}"
    prefix = f"{ML}{H} {label} "
    fill = inner_width + 4 - _vis_len(prefix) - 1
    return f"{prefix}{H * max(fill, 0)}{MR}"


def render(description: Description, verbosity: int) -> str:  # noqa: ARG001
    """Return a description as text in a box.

    Parameters
    ----------
    description : Description
        What to show.
    verbosity : int
        Not used.

    Returns
    -------
    str
        Several lines of text, or a single line without a box if the description
        has no sections.
    """
    if not description.sections:
        return description.compact or description.title

    label_w = card_label_width(description)
    blocks: list[tuple[str | None, list[str]]] = []
    if description.subtitle:
        blocks.append((None, [description.subtitle]))
    for section in description.sections:
        if section.label is None and not blocks:
            blocks.append((None, _section_lines(section, label_w)))
        else:
            blocks.append((section.label, _section_lines(section, label_w)))

    content_lines = [line for _, block in blocks for line in block]
    # Card must be wide enough for the longest content line, the title, and every
    # section-divider label (a label longer than the body would otherwise overflow
    # the right border).
    label_widths = [_vis_len(label) + 2 for label, _ in blocks if label]
    inner = max(
        [_vis_len(line) for line in content_lines]
        + [_vis_len(description.title) + 2]
        + label_widths,
        default=0,
    )

    out = [_top_border(description.title, inner)]
    for idx, (label, block) in enumerate(blocks):
        if not (idx == 0 and label is None):
            out.append(_divider(label, inner))
        out.extend(_framed(line, inner) for line in block)
    out.append(f"{BL}{H * (inner + 2)}{BR}")
    return "\n".join(out)
