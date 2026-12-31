"""Regression checks for the rendered site and notebook link scanners."""

import json

from scripts.check_docs_html import check
from scripts.check_docs_links import notebook_urls


def test_local_html_links_and_fragments(tmp_path):
    sources = tmp_path / "_modules"
    sources.mkdir()
    (sources / "source.html").write_text(
        '<a href="../index.html#pyphi.Result">docs</a>'
        '<a href="../index.html#pyphi.models.Result">docs</a>'
        '<img src="../missing.png">',
        encoding="utf-8",
    )
    (tmp_path / "index.html").write_text(
        '<article><div id="pyphi.models.Result"></div>'
        '<p id="version"></p><p id="version"></p>'
        '<code class="xref py py-func"><span>missing</span>()</code>'
        '<a href="#pyphi.models.Result"><code class="xref py">Result</code></a>'
        '<a href="https://example.org/page#external">external</a></article>',
        encoding="utf-8",
    )
    errors = check(tmp_path)
    assert sorted(errors) == [
        "_modules/source.html: missing anchor ../index.html#pyphi.Result",
        "_modules/source.html: missing file ../missing.png",
        "index.html: duplicate id 'version'",
        "index.html:1: unlinked Python reference 'missing()'",
    ]


def test_renderers_load_scripts_once_per_page(tmp_path):
    url = "https://example.org/plot.js"
    script = f'<script src="{url}"></script>'
    (tmp_path / "index.html").write_text(script, encoding="utf-8")
    (tmp_path / "plots.html").write_text(script * 2, encoding="utf-8")
    assert check(tmp_path) == [f"plots.html: repeated script {url}"]


def test_notebook_links_come_from_markdown(tmp_path):
    url = "https://pyphi.readthedocs.io/en/latest/howto/configure.html"
    path = tmp_path / "example.ipynb"
    cells = [
        {"cell_type": "markdown", "source": ["Try ", f"[configuration]({url})."]},
        {"cell_type": "code", "source": [], "outputs": [url + "/ignored"]},
    ]
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    assert notebook_urls(path) == {url}
