"""Delete generated API stubs whose object no longer exists or is orphaned.

Sphinx's autosummary writes one ``.rst`` stub per documented name into
``docs/reference/_autosummary`` (gitignored) and regenerates the stubs of
names that still exist, but never removes the stub of a renamed, deleted, or
no-longer-referenced name (for example, a symbol moved to another module and
re-exported, or a module added to ``INTERNAL_MODULES`` in
``docs/_ext/api_reference.py``). A leftover stub is a page outside every toctree,
which fails the ``-W`` docs build. A module stub whose member tables still list a
removed name is deleted too, so Sphinx regenerates it instead of failing to import
the name. Run before ``sphinx-build``; stubs that still resolve and remain reachable from
``docs/reference/`` are left untouched, so incremental builds stay incremental.

Usage: uv run python scripts/prune_autosummary.py
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
DOCS_REFERENCE = DOCS / "reference"
STUBS = DOCS_REFERENCE / "_autosummary"

sys.path.insert(0, str(DOCS / "_ext"))
from api_reference import INTERNAL_MODULES  # noqa: E402

# autosummary_filename_map in docs/conf.py adds a suffix such as "-class" to
# names that would otherwise collide on a case-insensitive file system.
SUFFIX = re.compile(r"-(class|function|attribute)$")


def resolves(dotted: str) -> bool:
    """Whether ``dotted`` names an importable module or an attribute of one."""
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        try:
            for name in parts[split:]:
                obj = getattr(obj, name)
        except AttributeError:
            return False
        return True
    return False


def _autosummary_entries(text: str) -> list[str]:
    """Return every entry listed in ``.. autosummary::`` directives in ``text``."""
    entries: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith(".. autosummary::"):
            directive_indent = len(lines[i]) - len(stripped)
            i += 1
            while i < len(lines):
                line = lines[i]
                s = line.strip()
                if not s:
                    i += 1
                    continue
                indent = len(line) - len(line.lstrip())
                if indent <= directive_indent:
                    break
                if s.startswith("```"):
                    break
                if not s.startswith(":"):
                    entries.append(s)
                i += 1
            continue
        i += 1
    return entries


def _stub_module(lines: list[str]) -> str | None:
    """If ``lines`` belong to an automodule stub, return its module name."""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(".. automodule:: "):
            return stripped.removeprefix(".. automodule:: ").strip()
    return None


def lists_a_missing_member(stub: Path) -> bool:
    """Whether a module stub's autosummary tables list a name that no longer
    resolves, or an internal module. Sphinx reads the stale table before
    regenerating the stub, so it fails to import a removed name and generates
    the page of an internal module again."""
    text = stub.read_text(encoding="utf-8")
    module = _stub_module(text.splitlines())
    if module is None:
        return False
    members = [
        entry if "." in entry else f"{module}.{entry}"
        for entry in _autosummary_entries(text)
    ]
    return any(name in INTERNAL_MODULES or not resolves(name) for name in members)


def _reachable_dotted_names(stubs_by_name: dict[str, Path]) -> set[str]:
    """Return all dotted names reachable from ``docs/reference/`` autosummary tables."""
    roots: list[str] = []
    for doc in sorted(DOCS_REFERENCE.glob("*")):
        if doc.is_file() and doc.suffix in {".md", ".rst"}:
            roots.extend(_autosummary_entries(doc.read_text(encoding="utf-8")))

    visited: set[str] = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in visited:
            continue
        visited.add(name)
        stub = stubs_by_name.get(name)
        if stub is None:
            continue
        text = stub.read_text(encoding="utf-8")
        module = _stub_module(text.splitlines())
        if module is None:
            continue
        for entry in _autosummary_entries(text):
            child = entry if "." in entry else f"{module}.{entry}"
            if child not in visited and child not in INTERNAL_MODULES:
                stack.append(child)
    return visited


def main() -> int:
    if not STUBS.is_dir():
        return 0

    stubs = sorted(STUBS.glob("*.rst"))
    removed: set[Path] = set()

    # Pass 1: remove stubs that no longer resolve or reference missing members.
    for stub in stubs:
        dotted = SUFFIX.sub("", stub.stem)
        if not resolves(dotted) or lists_a_missing_member(stub):
            removed.add(stub)

    # Pass 2: remove orphan stubs not reachable from any docs/reference/ toctree.
    surviving = [s for s in stubs if s not in removed]
    stubs_by_name = {SUFFIX.sub("", s.stem): s for s in surviving}
    reachable = _reachable_dotted_names(stubs_by_name)
    for stub in surviving:
        dotted = SUFFIX.sub("", stub.stem)
        if dotted not in reachable:
            removed.add(stub)

    for stub in sorted(removed):
        stub.unlink()
        print(f"removed stale stub {stub.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
