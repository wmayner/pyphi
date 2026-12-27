"""Check the local links, anchors and rendered Python references of a Sphinx site."""

from __future__ import annotations

import argparse
import posixpath
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from urllib.parse import urlsplit


class Page(HTMLParser):
    """Collect link destinations and IDs, including pages outside the toctree."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self.anchors: set[str] = set()
        self.links: set[str] = set()
        self.scripts: set[str] = set()
        self.errors: list[str] = []
        self._in_link = False
        self._in_article = False
        self._unlinked: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        anchor = attributes.get("id")
        if anchor:
            if anchor in self.anchors:
                self.errors.append(f"{self.path}: duplicate id {anchor!r}")
            self.anchors.add(anchor)
        if tag == "a":
            self._in_link = True
        elif tag == "article":
            self._in_article = True
        elif tag == "code" and self._in_article and not self._in_link:
            # Generated type annotations include intentionally unindexed types.
            # Explicit Python roles in the guides should always become links.
            classes = attributes.get("class", "").split()
            if (
                "xref" in classes
                and "py" in classes
                and "_autosummary/" not in self.path
            ):
                self._unlinked = []
        url = attributes.get("href") or attributes.get("src")
        if url and not url.startswith("data:"):
            self.links.add(url)
            # Notebook renderers can inject a fresh runtime for each figure.
            if tag == "script":
                if url in self.scripts:
                    self.errors.append(f"{self.path}: repeated script {url}")
                self.scripts.add(url)

    def handle_data(self, data):
        if self._unlinked is not None:
            self._unlinked.append(data)

    def handle_endtag(self, tag):
        if tag == "a":
            self._in_link = False
        elif tag == "article":
            self._in_article = False
        elif tag == "code" and self._unlinked is not None:
            name = "".join(self._unlinked)
            self.errors.append(
                f"{self.path}:{self.getpos()[0]}: unlinked Python reference {name!r}"
            )
            self._unlinked = None


def check(root: Path) -> list[str]:
    """Resolve relative links only after collecting every page's anchors."""
    errors = []
    pages = {}
    for path in sorted(root.rglob("*.html")):
        relative = path.relative_to(root)
        if "_static" in relative.parts:
            continue
        page = Page(relative.as_posix())
        page.feed(path.read_text(encoding="utf-8"))
        page.close()
        pages[page.path] = page
        errors.extend(page.errors)
    if "index.html" not in pages:
        return [f"No Sphinx index found in {root}"]

    for page in pages.values():
        for url in sorted(page.links):
            parsed = urlsplit(url)
            if parsed.scheme or parsed.netloc:
                continue
            target = page.path
            if parsed.path:
                target = posixpath.normpath(
                    posixpath.join(posixpath.dirname(page.path), unquote(parsed.path))
                )
            if target not in pages:
                if not (root / target).exists():
                    errors.append(f"{page.path}: missing file {url}")
            elif (
                parsed.fragment and unquote(parsed.fragment) not in pages[target].anchors
            ):
                errors.append(f"{page.path}: missing anchor {url}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("docs/_build/html"))
    errors = check(parser.parse_args().root)
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
