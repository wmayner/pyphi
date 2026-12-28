"""The condensed migration guide agrees with the full one.

``docs/migration/migration-2.0.md`` is the guide for code written for PyPhi
1.x, and ``docs/migration/from-release-candidates.md`` is the one for the 2.0
release candidates. ``pyphi/mcp/content/migration.md`` is the shorter copy of
both that assistants read through the MCP server. All list the renames in
tables whose first column is the old name and whose second is its replacement.

These tests compare the names written as code in those tables, so a rename
that is changed in one document and not in the other fails here. They read
no prose: a row passes when its names agree, however it is worded.
"""

import fnmatch
import keyword
import re
from pathlib import Path

import pytest

from pyphi.mcp import content

MIGRATION = Path(__file__).resolve().parents[2] / "docs" / "migration"
GUIDES = (MIGRATION / "migration-2.0.md", MIGRATION / "from-release-candidates.md")

# Arguments the condensed copy abbreviates: ``System.from_substrate(s, st,
# nodes)`` where the guide writes ``substrate`` and ``state``.
PLACEHOLDERS = frozenset({"s", "st"})

_SEPARATOR = re.compile(r"^\|(\s*:?-{3,}:?\s*\|)+\s*$")
# A column boundary: a pipe that is not inside a code span.
_BOUNDARY = re.compile(r"\|(?=(?:[^`]*`[^`]*`)*[^`]*$)")
_CODE = re.compile(r"`([^`]+)`")
# An old name quoted in a replacement cell, as in "(`OLD` → `new`)".
_QUOTED_OLD = re.compile(r"`([^`]+)`\s*→")
_NAME = re.compile(r"[A-Za-z_*][A-Za-z0-9_*]*")


def _rows(text):
    """Return the first two cells of every row of every table in ``text``."""
    rows, in_table = [], False
    for line in text.splitlines():
        if _SEPARATOR.match(line):
            in_table = True
        elif in_table and line.startswith("|"):
            old, new, *_ = (cell.strip() for cell in _BOUNDARY.split(line)[1:-1])
            rows.append((old, new))
        else:
            in_table = False
    return rows


def _names_in(spans):
    """Return the names in some code spans.

    A name written with ``*``, such as ``PARALLEL_*_EVALUATION``, is kept
    whole and stands for every name it matches. Python keywords and the
    placeholders are dropped.
    """
    names = set()
    for span in spans:
        for run in _NAME.findall(span):
            # ``**kwargs`` is the name ``kwargs``, not a pattern.
            name = run.lstrip("*") if run.startswith("**") else run
            if name.strip("*") and not keyword.iskeyword(name):
                names.add(name)
    return names - PLACEHOLDERS


def _old_names(old, new):
    """Return the old names of a row, including any its replacement quotes."""
    return _names_in(_CODE.findall(old)) | _names_in(_QUOTED_OLD.findall(new))


def _replacement_names(new):
    """Return the names a replacement cell gives, without the old names it quotes."""
    return _names_in(_CODE.findall(_QUOTED_OLD.sub("", new)))


def _among(name, names):
    """Return whether ``name`` is one of ``names``, matching ``*`` on either side."""
    if "*" in name:
        return any(fnmatch.fnmatchcase(other, name) for other in names)
    return name in names or any(
        "*" in other and fnmatch.fnmatchcase(name, other) for other in names
    )


def _squash(cell):
    return " ".join(cell.split())


@pytest.fixture(scope="module")
def guide():
    if not MIGRATION.exists():
        pytest.skip("the documentation sources are not part of this installation")
    return [row for page in GUIDES for row in _rows(page.read_text(encoding="utf-8"))]


@pytest.fixture(scope="module")
def condensed():
    return _rows(content.load("migration"))


def test_both_documents_have_their_rename_tables(guide, condensed):
    """The tests below pass on an empty table, so require the tables."""
    assert len(guide) >= 100
    assert len(condensed) >= 60
    same_old_cell = {_squash(old) for old, _ in guide} & {
        _squash(old) for old, _ in condensed
    }
    assert len(same_old_cell) >= 25


def test_every_old_name_in_the_condensed_copy_is_an_old_name_in_the_guide(
    guide, condensed
):
    guide_old = set().union(*(_old_names(old, new) for old, new in guide))
    unknown = {
        old: names
        for old, new in condensed
        if (
            names := sorted(
                name for name in _old_names(old, new) if not _among(name, guide_old)
            )
        )
    }
    assert not unknown, (
        "pyphi/mcp/content/migration.md lists old names that no table of the "
        f"guides in docs/migration has in its first column: {unknown}"
    )


def test_rows_with_the_same_old_cell_give_the_same_replacement(guide, condensed):
    """The condensed copy may drop detail from a replacement, but may not
    name anything that the guide's row for the same old names does not."""
    guide_new = {}
    for old, new in guide:
        guide_new.setdefault(_squash(old), set()).update(_names_in(_CODE.findall(new)))
    added = {
        old: names
        for old, new in condensed
        if _squash(old) in guide_new
        and (
            names := sorted(
                name
                for name in _names_in(_CODE.findall(new))
                if not _among(name, guide_new[_squash(old)])
            )
        )
    }
    assert not added, (
        "For these old names the condensed copy's replacement uses names that "
        f"the guide's replacement does not: {added}"
    )


def test_every_replacement_in_the_condensed_copy_is_one_the_guide_gives(
    guide, condensed
):
    """Each replacement name in a row of the condensed copy is a replacement
    in a row of the guide that has one of the same old names.

    The rows are matched on the names that the guide lists only as old ones,
    which identify a rename; a row with no such name is matched on all of its
    old names. A row that names nothing as code in its first column is checked
    against every replacement in the guide.
    """
    guide_old = set().union(*(_old_names(old, new) for old, new in guide))
    guide_new = set().union(*(_replacement_names(new) for _, new in guide))
    removed = {
        name for name in guide_old if "*" not in name and not _among(name, guide_new)
    }
    unexplained = {}
    for old, new in condensed:
        old_names = _old_names(old, new)
        keys = {name for name in old_names if _among(name, removed)} or old_names
        related = [
            _replacement_names(guide_row_new)
            for guide_row_old, guide_row_new in guide
            if any(_among(key, _old_names(guide_row_old, guide_row_new)) for key in keys)
        ]
        offered = set().union(*related) if related else guide_new
        names = sorted(
            name for name in _replacement_names(new) if not _among(name, offered)
        )
        if names:
            unexplained[old] = names
    assert not unexplained, (
        "The condensed copy gives replacements that the guide does not give "
        f"for the same old names: {unexplained}"
    )
