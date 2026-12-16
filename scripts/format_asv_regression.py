#!/usr/bin/env python3
"""Parse ``asv continuous`` output and format a GitHub regression comment.

Extracts the final completion verdict and any worsened benchmark rows
(``+`` slower or ``!`` newly failed) so nightly regression alerts remain
readable after GitHub Actions logs expire.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Literal

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SEP_CELL = re.compile(r":?-{3,}:?")
_PLAIN_ROW = re.compile(r"^\s*([+!])\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S.*?)\s*$")
_SENTINEL_BY_LINE: dict[str, Literal["decreased", "improved", "unchanged"]] = {
    "PERFORMANCE DECREASED": "decreased",
    "PERFORMANCE INCREASED": "improved",
    "BENCHMARKS NOT SIGNIFICANTLY CHANGED": "unchanged",
}
_WORSE_MARKS = frozenset({"+", "!"})
_MAX_ROWS = 40
_MAX_EXCERPT = 2500

Verdict = Literal["decreased", "improved", "unchanged", "incomplete"]
WorsenedRow = tuple[str, str, str, str, str]  # (change, before, after, ratio, benchmark)


def _split_md_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return None
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _header_indices(cells: list[str]) -> dict[str, int] | None:
    cols: dict[str, int] = {}
    for idx, cell in enumerate(cells):
        key = cell.lower()
        if key.startswith("change"):
            cols["change"] = idx
        elif key.startswith("before"):
            cols["before"] = idx
        elif key.startswith("after"):
            cols["after"] = idx
        elif key.startswith("ratio"):
            cols["ratio"] = idx
        elif "benchmark" in key:
            cols["benchmark"] = idx
    required = ("change", "before", "after", "ratio", "benchmark")
    return cols if all(k in cols for k in required) else None


def parse_asv_log(log: str) -> tuple[Verdict, list[WorsenedRow]]:
    """Return ``(verdict, worsened_rows)`` from combined ``asv continuous`` output."""
    text = _ANSI.sub("", log).replace("\r\n", "\n").replace("\r", "\n")

    lines = text.splitlines()

    # Match standalone completion lines so error messages or stderr containing
    # the sentinel text as a substring cannot spoof a completed comparison.
    verdict: Verdict = "incomplete"
    for line in lines:
        if matched := _SENTINEL_BY_LINE.get(line.strip().rstrip(".")):
            verdict = matched

    rows: list[WorsenedRow] = []
    found_table = False
    i = 0
    while i < len(lines) - 1:
        header = _split_md_row(lines[i])
        sep = _split_md_row(lines[i + 1])
        cols = _header_indices(header) if header else None
        if (
            header
            and sep
            and cols is not None
            and all(_SEP_CELL.fullmatch(c.replace(" ", "")) for c in sep)
        ):
            found_table = True
            i += 2
            while i < len(lines) and (cells := _split_md_row(lines[i])) is not None:
                change = cells[cols["change"]][:1] if cols["change"] < len(cells) else ""
                if change in _WORSE_MARKS:
                    bench_idx = cols["benchmark"]
                    benchmark = (
                        " | ".join(cells[bench_idx:]) if bench_idx < len(cells) else ""
                    )
                    rows.append(
                        (
                            change,
                            cells[cols["before"]] if cols["before"] < len(cells) else "",
                            cells[cols["after"]] if cols["after"] < len(cells) else "",
                            cells[cols["ratio"]].replace(" ", "")
                            if cols["ratio"] < len(cells)
                            else "",
                            benchmark,
                        )
                    )
                i += 1
            continue
        i += 1

    if not found_table:
        for line in lines:
            if m := _PLAIN_ROW.match(line):
                change, before, after, ratio, benchmark = m.groups()
                rows.append((change, before, after, ratio, benchmark.strip()))

    return verdict, rows


def _md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def format_regression_comment(
    base_sha: str,
    head_sha: str,
    run_url: str,
    rows: list[WorsenedRow],
    log: str,
) -> str:
    """Format a durable Markdown comment for a ``PERFORMANCE DECREASED`` run."""
    lines = [
        f"ASV flagged a wall-time regression across `{base_sha}...{head_sha}`. "
        f"[Workflow run]({run_url})",
        "",
    ]
    if rows:
        lines.extend(
            [
                "| Change | Before | After | Ratio | Benchmark |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        lines.extend(
            "| " + " | ".join(_md_cell(c) for c in row) + " |"
            for row in rows[:_MAX_ROWS]
        )
        if len(rows) > _MAX_ROWS:
            lines.append("")
            lines.append(f"_{len(rows) - _MAX_ROWS} additional slowed row(s) omitted._")
    else:
        nonempty = [line for line in _ANSI.sub("", log).splitlines() if line.strip()]
        excerpt = "\n".join(nonempty[-30:])[-_MAX_EXCERPT:]
        lines.extend(
            [
                "No `+` or `!` rows were parsed from the ASV output; log tail:",
                "",
                "```",
                excerpt,
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Classify an ``asv continuous`` log and emit GitHub Actions outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--body-out", required=True)
    parser.add_argument("--github-output", default="")
    args = parser.parse_args(argv)

    log = Path(args.log).read_bytes().decode("utf-8", errors="replace")
    verdict, rows = parse_asv_log(log)
    if verdict == "incomplete":
        sys.stderr.write(
            "::error::asv continuous did not complete a comparison; "
            "benchmark build/run failure (not a regression)\n"
        )
        return 1

    regressed = verdict == "decreased"
    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as fh:
            fh.write(f"regressed={'true' if regressed else 'false'}\n")
    if regressed:
        body = format_regression_comment(args.base, args.head, args.run_url, rows, log)
        Path(args.body_out).write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
