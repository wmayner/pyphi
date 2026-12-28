"""Keep contributor instructions and installation examples executable."""

import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

from pyphi.mcp import install
from scripts import graphify_bridge as bridge

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("folder", [".", "pyphi", "pyphi/conf", "test"])
def test_instructions_use_portable_imports_and_valid_links(folder, tmp_path):
    claude = ROOT / folder / "CLAUDE.md"
    agents = claude.with_name("AGENTS.md")
    assert not claude.is_symlink()
    assert claude.read_text(encoding="utf-8").strip() == "@AGENTS.md"
    content = agents.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)", content):
        if not link.startswith("https://"):
            assert (agents.parent / link.split("#")[0]).is_file(), link
    if folder == ".":
        assert install.block() in content
        for path, update in (
            (claude, install.ensure_claude_import),
            (agents, install.write_block),
        ):
            copy = tmp_path / path.name
            copy.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            assert not update(copy)
            assert not update(copy)
            assert copy.read_text(encoding="utf-8") == path.read_text(encoding="utf-8")


def test_notebook_installations_match_the_quick_start():
    docs = ROOT / "docs"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (requirement,) = re.findall(r'^uv add "([^"]+)"', readme, re.MULTILINE)
    assert re.fullmatch(
        r"pyphi(?: @ git\+https://github.com/wmayner/pyphi.git@main|==[\w.]+)",
        requirement,
    )
    for page in [docs / "index.md", docs / "getting-started/index.md"]:
        assert f'python -m pip install "{requirement}"' in page.read_text(
            encoding="utf-8"
        )
    container = (docs / "howto/chtc.md").read_text(encoding="utf-8")
    assert f'python -m pip install --no-cache-dir "{requirement}"' in container
    notebooks = [
        docs / "examples/IIT_4.0_demo.ipynb",
        docs / "getting-started/index.ipynb",
        *docs.glob("tutorials/*.ipynb"),
    ]
    for notebook in notebooks:
        cells = json.loads(notebook.read_bytes())["cells"]
        install_cell = next(
            "".join(c["source"]) for c in cells if c["cell_type"] == "code"
        )
        assert f'%pip install "{requirement}"' in install_cell, notebook


def test_documented_extras_exist():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(metadata["project"]["optional-dependencies"])
    sources = [
        ROOT / "README.md",
        *ROOT.glob("docs/**/*.md"),
        *ROOT.glob("pyphi/mcp/content/*.md"),
    ]
    for source in sources:
        if "_build" in source.parts:
            continue
        for selection in re.findall(
            r"pyphi\[([\w,-]+)\]", source.read_text(encoding="utf-8")
        ):
            assert set(selection.split(",")) <= extras, (source, selection)


def test_bridge_reads_current_definitions():
    bridge.check()


def test_bridge_detects_ambiguous_or_missing_names(tmp_path):
    source = tmp_path / "example.py"
    node = {
        "file_type": "code",
        "label": ".f()",
        "source_file": source.name,
        "id": "test",
        "symbol": "A.f",
    }
    data = {"nodes": [node], "edges": []}
    source.write_text("class A:\n    def f(self): pass\nclass B:\n    def f(self): pass")
    bridge.resolve(data, tmp_path)
    assert node["source_location"] == "L2"
    for text in (
        "class A: pass",
        "class A:\n    def f(self): pass\n    def f(self): pass",
    ):
        source.write_text(text)
        with pytest.raises(ValueError, match="Missing or ambiguous"):
            bridge.resolve(data, tmp_path)


def test_development_hooks_match_locked_versions():
    """The editor and CI must agree on formatting and notebook metadata."""
    hooks = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_bytes())["repos"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {
        pkg["name"]: pkg["version"] for pkg in lock["package"] if "version" in pkg
    }
    tools = {"jupytext": "jupytext", "ruff-pre-commit": "ruff"}
    revisions = {item["repo"].split("/")[-1]: item["rev"] for item in hooks}
    for repo, package in tools.items():
        assert revisions[repo].removeprefix("v") == versions[package], package


def test_every_changelog_note_has_a_known_type():
    """Towncrier leaves out a note of any other type without a warning."""
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    known = {t["directory"] for t in metadata["tool"]["towncrier"]["type"]}
    notes = {path.name for path in (ROOT / "changelog.d").glob("*.md")} - {"README.md"}
    assert not [name for name in notes if known.isdisjoint(name.split(".")[1:])]
