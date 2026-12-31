"""Exercise the published Python examples that are outside MyST notebooks."""

import ast
import pkgutil
import re
from pathlib import Path

import numpy as np
import pytest

import pyphi
from pyphi.conf._helpers import PARALLEL_LEVELS
from pyphi.conf.settings import OPTIONS
from pyphi.exceptions import ConfigurationError
from pyphi.models import IIT3SystemIrreducibilityAnalysis
from test.conftest import skip_if_no_emd_backend

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CAMPAIGNS = DOCS / "howto/campaigns.md"


def _examples(path: Path) -> list[str]:
    """Read ordinary Python fences. Sphinx executes the code-cell fences."""
    text = path.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)


def _example(path: Path, marker: str) -> str:
    (source,) = (block for block in _examples(path) if marker in block)
    return source


@pytest.mark.parametrize(
    "page", [DOCS / "index.md", ROOT / "README.md"], ids=["home-page", "readme"]
)
def test_first_example_and_figure_show_the_computed_values(page):
    source = _example(page, "pyphi.analyze(")
    env = {}
    with pyphi.config.override(pyphi.iit4_2026):
        exec(source, env)
        complexes = env["substrate"].complexes((0, 1, 1))
    # Both pages say that the network forms two wholes: C, and A with B.
    assert [complex_.unit_indices for complex_ in complexes] == [(2,), (0, 1)]
    analysis = env["analysis"]
    assert f"# φₛ ≈ {analysis.phi:.2f}" in source
    assert f"# Φ ≈ {analysis.big_phi:.2f}" in source
    figure = (DOCS / "_templates/home-figure.html").read_text(encoding="utf-8")
    assert f"≈ {analysis.phi:.2f}<" in figure
    assert f">Φ ≈ {analysis.big_phi:.2f}<" in figure
    distinctions = len(analysis.distinctions)
    relations = analysis.relations.num_relations()
    assert f">{distinctions} distinctions, {relations} relations<" in figure


@skip_if_no_emd_backend
@pytest.mark.parametrize(
    "guide",
    [
        DOCS / "migration/migration-2.0.md",
        ROOT / "pyphi/.agents/skills/pyphi/references/migration.md",
    ],
    ids=["site", "assistant"],
)
def test_1x_port_preserves_calculation(guide):
    substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    inputs = {
        "tpm": np.asarray(substrate.tpm),
        "cm": substrate.cm,
        "state": (0, 1, 1),
        "nodes": (0, 1),
    }
    # A port has to select IIT 3.0 even when the surrounding project uses 4.0.
    with pyphi.config.override(pyphi.iit4_2026):
        exec(_example(guide, "pyphi.Substrate(tpm, cm=cm)"), inputs)
    analysis = inputs["analysis"]
    assert analysis.config.iit_version == "IIT_3_0"
    assert analysis.system.unit_indices == (0, 1)
    assert analysis.system.proper_state == (0, 1)
    assert inputs["phi"] == pytest.approx(0.464772, abs=1e-6)
    assert inputs["concepts"] is analysis.ces.distinctions


def _new_names(page: str) -> str:
    """Return the right column of all the tables of old and new names in a page."""
    text = (DOCS / "migration" / page).read_text(encoding="utf-8")
    tables = re.findall(r"(?:^\|.*\|\n)+", text, re.MULTILINE)
    return "\n".join(
        row.split("|")[-2]
        for header, *rows in map(str.splitlines, tables)
        if not header.endswith("| Removed |")
        for row in rows
    )


MIGRATION_PAGES = pytest.mark.parametrize(
    "page", ["migration-2.0.md", "from-release-candidates.md"]
)


@MIGRATION_PAGES
def test_the_new_names_in_the_migration_tables_exist(page):
    name = r"(?<![\w.])pyphi(?:\.[A-Za-z_]\w*)+"
    names = set(re.findall(name, _new_names(page)))
    assert len(names) > 40
    missing = set()
    for name in names:
        try:
            pkgutil.resolve_name(name)
        except (AttributeError, ImportError):
            missing.add(name)
    assert not missing


@MIGRATION_PAGES
def test_the_new_attributes_in_the_migration_tables_exist(page):
    with pyphi.config.override(pyphi.iit4_2026):
        analysis = pyphi.analyze(pyphi.examples.iit4_2023_fig1a_substrate(), (0, 1, 1))
    objects = {
        "analysis": analysis,
        "ces": analysis.ces,
        "distinction": analysis.distinctions[0],
        "examples": pyphi.examples,
        "mice": analysis.distinctions[0].cause,
        "sia": analysis.sia,
        "substrate": analysis.system.substrate,
        "system": analysis.system,
        "transition": pyphi.examples.prevention_transition(),
    }
    attribute = rf"(?<![\w.])({'|'.join(objects)})\.(\w+)"
    names = set(re.findall(attribute, _new_names(page)))
    assert len(names) > 30
    # Some of them are those of IIT 3.0.
    names -= {("sia", field) for field in IIT3SystemIrreducibilityAnalysis.__annotations__}
    assert not [(obj, name) for obj, name in names if not hasattr(objects[obj], name)]


def _rows(page: str, start: str) -> list[list[str]]:
    """Return the old and the new names in the first table from some text on."""
    text = (DOCS / "migration" / page).read_text(encoding="utf-8")
    table = re.search(r"(?:^\|.*\|\n)+", text[text.index(start) :], re.MULTILINE)
    assert table is not None
    return [row.split("|")[1:3] for row in table[0].splitlines()[2:]]


OPTION_TABLES = pytest.mark.parametrize(
    ("page", "start"),
    [
        ("migration-2.0.md", "| PyPhi 1.2.x option |"),
        ("migration-2.0.md", "| 1.x setting |"),
        ("migration-2.0.md", "| Development option |"),
        ("from-release-candidates.md", "### Options\n"),
    ],
)


@OPTION_TABLES
def test_the_new_options_in_the_migration_tables_exist(page, start):
    new = "\n".join(new for _, new in _rows(page, start))
    names = set(re.findall(r"`([a-z0-9]+(?:_[a-z0-9]+)+)(?: ?= ?[^`]*)?`", new))
    assert names
    assert names <= {*OPTIONS, *PARALLEL_LEVELS}
    for name, value in re.findall(r"`(\w+) ?= ?([^`]+)`", new):
        with pyphi.config.override(pyphi.iit3, **{name: ast.literal_eval(value)}):
            pass


@OPTION_TABLES
def test_the_error_for_an_old_option_does_not_suggest_a_wrong_one(page, start):
    for old, new in _rows(page, start):
        for name in re.findall(r"`(?:[\w.]+\.)?(\w+)`", old):
            if name in OPTIONS:
                continue
            with pytest.raises(ConfigurationError) as raised:
                pyphi.config.update({name: None})
            for suggestion in re.findall(r"Did you mean '(\w+)'", str(raised.value)):
                assert suggestion in new, name


@skip_if_no_emd_backend
def test_substrate_modeler_port_preserves_the_tpm_and_formalism():
    guide = DOCS / "migration/from-substrate-modeler.md"
    env = {}
    with pyphi.config.override(pyphi.iit4_2026):
        exec(_example(guide, "substrate = create_substrate("), env)
    expected = pyphi.examples.basic_substrate()
    np.testing.assert_array_equal(
        np.asarray(env["substrate"].tpm), np.asarray(expected.tpm)
    )
    analysis = env["analysis"]
    assert analysis.config.iit_version == "IIT_3_0"
    assert analysis.phi == pytest.approx(2.3125, abs=1e-5)
    assert len(analysis.ces.distinctions) == 4


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            block,
            id=f"example-{index}",
            marks=[skip_if_no_emd_backend] if "IIT_3_0" in block else [],
        )
        for index, block in enumerate(_examples(DOCS / "whats-new-in-2.0.md"), start=1)
    ],
)
def test_release_examples_run_independently(source):
    with pyphi.config.override(pyphi.iit4_2026):
        exec(source, {})


def test_campaign_quick_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {}
    with pyphi.config.override(pyphi.iit4_2026):
        for marker in (
            'states="all",\n    jobs=3',
            "camp.run(task_ids=",
        ):
            exec(_example(CAMPAIGNS, marker), env)
    assert len(env["results"]) == 12
    assert env["camp"].n_tasks == 3


@pytest.mark.parametrize("backend", ["SlurmBackend", "HTCondorBackend"])
def test_campaign_staging(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    env = {}
    with pyphi.config.override(pyphi.iit4_2026):
        exec(_example(CAMPAIGNS, 'camp = plan.write("my-campaign")'), env)
        exec(_example(CAMPAIGNS, f"camp.stage({backend}("), env)
    assert (tmp_path / "my-campaign/remaining.txt").exists()
