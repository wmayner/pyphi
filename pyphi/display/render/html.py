"""Summaries of results as HTML, for notebooks.

A summary has a header with the title, and its sections below. Rows and
collections are HTML tables, so that copying a summary as plain text keeps each
value next to its label.
"""

from __future__ import annotations

import re
from html import escape

from pyphi.display.description import Description
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.numbers import format_column
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_value
from pyphi.display.render import label_width

# The colors are CSS variables, so that a single set of rules serves both themes.
# Every color of text has a contrast of at least 4.5 with what is behind it. Orange
# for causes and green for effects can be told apart by colorblind readers. Light is
# the default; dark is applied by the theme selectors below.
_LIGHT = (
    "--pc-bg:#ffffff;--pc-fg:#1f2328;--pc-line:#d0d7de;--pc-soft:#eef0f2;"
    "--pc-head:#f6f8fa;--pc-muted:#57606a;--pc-cause:#b04b00;--pc-effect:#007a59;"
    "--pc-badge-bg:#eef2ff;--pc-badge-fg:#3538cd;--pc-shadow:rgba(0,0,0,.07)"
)
_DARK = (
    "--pc-bg:#1c2128;--pc-fg:#e6edf3;--pc-line:#30363d;--pc-soft:#262b31;"
    "--pc-head:#22272e;--pc-muted:#9da7b1;--pc-cause:#f28a3c;--pc-effect:#22b88c;"
    "--pc-badge-bg:#1f2544;--pc-badge-fg:#b3bbff;--pc-shadow:rgba(0,0,0,.4)"
)

# Ancestor markers that known front-ends stamp for their own theme. Matching one
# (specificity beats the media query) makes the app's local theme win over the OS
# setting; absent any match, the media query falls back to it. pydata-sphinx-theme
# (the docs) writes the resolved theme into html[data-theme], including auto→OS.
_DARK_HOSTS = (
    'body[data-jp-theme-light="false"] .pyphi-card,'  # JupyterLab / Notebook 7
    ".vscode-dark .pyphi-card,"  # VS Code notebooks
    'html[data-theme="dark"] .pyphi-card'  # pydata-sphinx-theme (docs)
)
_LIGHT_HOSTS = (
    'body[data-jp-theme-light="true"] .pyphi-card,'
    ".vscode-light .pyphi-card,"
    'html[data-theme="light"] .pyphi-card'
)

_STYLE = f"""\
<style>
.pyphi-card{{{_LIGHT};display:inline-block;background:var(--pc-bg);
 color:var(--pc-fg);border:1px solid var(--pc-line);border-radius:10px;
 overflow:hidden;box-shadow:0 1px 3px var(--pc-shadow);font-size:13px;
 font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
@media (prefers-color-scheme:dark){{.pyphi-card{{{_DARK}}}}}
{_DARK_HOSTS}{{{_DARK}}}
{_LIGHT_HOSTS}{{{_LIGHT}}}
.pyphi-leaf{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
 font-size:13px}}
.pyphi-head{{display:flex;align-items:baseline;justify-content:space-between;
 gap:18px;padding:7px 14px;background:var(--pc-head);
 border-bottom:1px solid var(--pc-soft)}}
.pyphi-title{{font-weight:600}}
.pyphi-badge{{background:var(--pc-badge-bg);color:var(--pc-badge-fg);
 border-radius:6px;padding:2px 8px;font-size:12px;white-space:nowrap;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
.pyphi-body{{display:block}}
.pyphi-section{{padding:8px 14px;border-top:1px solid var(--pc-soft)}}
.pyphi-label{{font-weight:600;color:var(--pc-muted);font-size:10px;
 text-transform:uppercase;letter-spacing:.05em;margin-bottom:5px}}
table.pyphi-kv{{border-collapse:collapse;border-spacing:0;margin:0;width:auto}}
table.pyphi-kv th,table.pyphi-kv td{{border:0;background:none;padding:1.5px 0;
 text-align:left;vertical-align:baseline;font-weight:400}}
table.pyphi-kv th.pyphi-k{{color:var(--pc-muted);padding-right:14px;
 white-space:nowrap}}
.pyphi-v{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
table.pyphi-table{{border-collapse:collapse;width:100%;font-size:12px}}
table.pyphi-table th{{text-align:left;color:var(--pc-muted);font-weight:600;
 border-bottom:1px solid var(--pc-line);padding:3px 12px 3px 0}}
table.pyphi-table td{{text-align:left;padding:3px 12px 3px 0;
 border-bottom:1px solid var(--pc-soft);white-space:pre;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
.pyphi-scroll{{max-height:26em;overflow:auto}}
.pyphi-more{{color:var(--pc-muted);font-size:12px;padding:3px 0}}
.pyphi-cause{{color:var(--pc-cause)}}
.pyphi-effect{{color:var(--pc-effect)}}
table.pyphi-grid{{width:auto}}
table.pyphi-grid th,table.pyphi-grid td{{text-align:center;padding:3px 9px}}
table.pyphi-grid th:first-child,table.pyphi-grid td:first-child{{
 text-align:right;color:var(--pc-muted);font-weight:600}}
</style>"""


# Grids with more rows than this scroll instead of rendering full height.
_GRID_SCROLL_ROWS = 16


def _tone_cls(tone: str | None) -> str:
    """Space-prefixed CSS class for a semantic tone, for appending to a class."""
    return f" pyphi-{tone}" if tone else ""


def _tone_style(tone: str | None) -> str:
    """Inline ``color`` style for a tone, or empty string for no tone.

    Used for table cells, where a class-based tone would lose to the more
    specific ``table.pyphi-table th``/``td`` rules (and to some notebook
    front-ends' own table CSS); an inline color wins regardless.
    """
    return f' style="color:var(--pc-{tone})"' if tone else ""


# The symbols that cards write with an underscore subscript: ``φ`` or ``Φ``,
# optionally summed (``Σ``) or differenced (``Δ``), with one of the subscripts
# below (``φ_s``, ``Σφ_r``, ``Φ_d``, ``φ_cause``), and the information terms
# ``i_spec`` and ``i_diff``. Only these, as whole tokens, are rendered as
# subscripts. Any other underscore is text that a card passes through, such as
# a node label (``n_1``, ``pre_synaptic``), and is rendered as written.
_PHI_SUBSCRIPTS = ("cause", "effect", "s", "d", "r", "c", "e")
_INFORMATION_SUBSCRIPTS = ("spec", "diff")
_SUBSCRIPT_RE = re.compile(
    r"(?<!\w)(?:"
    rf"(?P<phi>[ΣΔ]?[φΦ])_(?P<phi_sub>{'|'.join(_PHI_SUBSCRIPTS)})"
    rf"|(?P<info>i)_(?P<info_sub>{'|'.join(_INFORMATION_SUBSCRIPTS)})"
    r")(?!\w)"
)


def _subscript(match: re.Match[str]) -> str:
    symbol = match["phi"] or match["info"]
    subscript = match["phi_sub"] or match["info_sub"]
    return f"{symbol}<sub>{subscript}</sub>"


def subscripts(text: str) -> str:
    """Return text with the subscripts of its symbols as HTML.

    Parameters
    ----------
    text : str
        Text that is valid HTML, such as a label with ``<`` already escaped.

    Returns
    -------
    str
        The text. Only the symbols of IIT change. An underscore in the label of a unit,
        such as ``n_1``, stays as it is.

    Examples
    --------
    >>> subscripts("Σφ_r of n_1")
    'Σφ<sub>r</sub> of n_1'
    """
    return _SUBSCRIPT_RE.sub(_subscript, text)


def _sub_title(text: str) -> str:
    """``title`` attribute spelling out a subscripted symbol, else empty string.

    Converting the card to plain text discards ``<sub>`` structure, so the
    underscore spelling (e.g. ``φ_s``) travels with the element as a hint.
    """
    return f' title="{escape(text)}"' if _SUBSCRIPT_RE.search(text) else ""


def _kv_html(rows: tuple[Row, ...]) -> str:
    trs = []
    for row in rows:
        label = (
            f'<th scope="row" class="pyphi-k" style="width:var(--pc-kcol)"'
            f"{_sub_title(row.label)}>{subscripts(escape(row.label))}</th>"
        )
        val = f'<span class="pyphi-v">{escape(format_value(row.value))}</span>'
        trs.append(
            f'<tr>{label}<td class="pyphi-vcell{_tone_cls(row.tone)}">{val}</td></tr>'
        )
    return f'<table class="pyphi-kv">{"".join(trs)}</table>'


def _grid_cells(values: tuple[str, ...] | list[str], tag: str) -> str:
    # Inline text-align so a matrix grid aligns in every notebook front-end
    # (some, e.g. VS Code, override class-based table alignment); the first
    # column is the row label (right-aligned), the rest center.
    out = []
    for i, v in enumerate(values):
        align = "right" if i == 0 else "center"
        out.append(
            f'<{tag} style="text-align:{align};padding:3px 9px;white-space:pre">'
            f"{escape(v)}</{tag}>"
        )
    return "".join(out)


def _formatted_rows(table: Table) -> list[tuple[str, ...]]:
    """Cell strings row by row, with numeric columns aligned on the decimal."""
    columns = [
        format_column([row[c] for row in table.rows]) for c in range(len(table.headers))
    ]
    return list(zip(*columns, strict=True))


def _table_html(table: Table) -> str:
    rows = _formatted_rows(table)
    if table.grid:
        headers = [format_value(h) for h in table.headers]
        head = f"<tr>{_grid_cells(headers, 'th')}</tr>"
        body = "".join(f"<tr>{_grid_cells(row, 'td')}</tr>" for row in rows)
        grid_html = (
            '<table class="pyphi-table pyphi-grid" '
            'style="border-collapse:collapse;width:auto;margin:0">'
            f"{head}{body}</table>"
        )
        # Small grids (e.g. cut grids) render inline; tall grids (e.g. TPMs)
        # scroll and show an overflow indicator.
        if len(table.rows) > _GRID_SCROLL_ROWS or table.overflow:
            grid_html = f'<div class="pyphi-scroll">{grid_html}</div>'
        if table.overflow:
            grid_html += (
                f'<div class="pyphi-more">… {format_count(table.overflow)} more</div>'
            )
        return grid_html
    tones = table.header_tones
    head_cells = []
    for i, h in enumerate(table.headers):
        tone = tones[i] if i < len(tones) else None
        head_cells.append(f"<th{_tone_style(tone)}>{subscripts(escape(h))}</th>")
    head = "".join(head_cells)
    row_tones = table.row_tones
    body_rows = []
    for ri, row in enumerate(rows):
        cell_tones = row_tones[ri] if ri < len(row_tones) else ()
        cells = []
        for ci, c in enumerate(row):
            tone = cell_tones[ci] if ci < len(cell_tones) else None
            cells.append(f"<td{_tone_style(tone)}>{escape(c)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    body = "".join(body_rows)
    html = (
        f'<div class="pyphi-scroll">'
        f'<table class="pyphi-table"><tr>{head}</tr>{body}</table></div>'
    )
    if table.overflow:
        html += f'<div class="pyphi-more">… {format_count(table.overflow)} more</div>'
    return html


def _section_html(section: Section) -> str:
    parts = []
    if section.label:
        cls = f"pyphi-label{_tone_cls(section.tone)}"
        parts.append(f'<div class="{cls}">{subscripts(escape(section.label))}</div>')
    if section.rows:
        parts.append(_kv_html(section.rows))
    for part in section.body:
        if isinstance(part, Table):
            parts.append(_table_html(part))
        else:
            parts.append(f"<pre>{escape(part.text)}</pre>")
    return f'<div class="pyphi-section">{"".join(parts)}</div>'


def render(description: Description) -> str:
    """Return a description as HTML.

    Parameters
    ----------
    description : Description
        What to show.

    Returns
    -------
    str
        HTML with its style sheet. If there are no sections, it is only the
        one-line form.
    """
    if not description.sections:
        return f'{_STYLE}<span class="pyphi-leaf">{escape(description.compact)}</span>'

    title_cls = f"pyphi-title{_tone_cls(description.tone)}"
    head = [f'<span class="{title_cls}">{subscripts(escape(description.title))}</span>']
    if description.subtitle:
        subtitle = subscripts(escape(description.subtitle))
        head.append(f'<span class="pyphi-badge">{subtitle}</span>')
    sections = "".join(_section_html(section) for section in description.sections)
    return (
        _STYLE
        + f'<div class="pyphi-card" style="--pc-kcol:{label_width(description)}ch">'
        + f'<div class="pyphi-head">{"".join(head)}</div>'
        + f'<div class="pyphi-body">{sections}</div></div>'
    )
