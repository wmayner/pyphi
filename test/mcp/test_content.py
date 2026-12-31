"""The bundled IIT reference documents.

These exercise :mod:`pyphi.mcp.content`, which does not import the optional
``mcp`` dependency, so they run on a base install.
"""

import pydoc
import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.mcp import content


@pytest.mark.parametrize("name", [*content.topics(), "skill"])
def test_examples_run(name, tmp_path, monkeypatch):
    if name == "migration":
        pytest.skip("shows code of version 1")
    if name == "skill":
        text = (Path(content.__file__).parent / "skills/pyphi/SKILL.md").read_text()
    else:
        text = content.load(name)
    # What an example uses without defining it.
    tpm = np.array([[b | c, a & c, a ^ b] for a, b, c in pyphi.utils.all_states(3)])
    names = {
        "pyphi": pyphi,
        "np": np,
        "tpm": tpm,
        "cm": 1 - np.eye(3, dtype=int),
        "labels": ("A", "B", "C"),
        "substrate": pyphi.Substrate(tpm, unit_labels=("A", "B", "C")),
        "state": (1, 0, 0),
        "states": [(1, 0, 0), (0, 0, 1)],
        "seed": 0,
        "n_trials": 2,
        "results": {"phi": [0.5, 1.5]},
    }
    monkeypatch.chdir(tmp_path)
    with pyphi.config.override(progress_bars=False):
        for example in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
            exec(textwrap.dedent(example), names)


def test_reproducible_work_is_a_topic():
    assert "reproducible-work" in content.topics()


def test_reproducible_work_loads():
    text = content.load("reproducible-work")
    assert text.startswith("# ")
    assert "save_data" in text
    assert "default_rng" in text


def test_the_list_of_settings_is_a_file_with_the_defaults(tmp_path):
    settings = content.load("configuration").rpartition("```yaml\n")[2]
    path = tmp_path / "settings.yml"
    path.write_text(settings.removesuffix("```\n"), encoding="utf-8")
    defaults = ConfigSnapshot(
        FormalismConfig(), InfrastructureConfig(), NumericsConfig()
    )
    with pyphi.config.override(**pyphi.iit3, repr_verbosity=1):
        pyphi.config.load_yaml(path)
        assert pyphi.config.snapshot() == defaults


def test_gotchas_do_not_rule_out_the_earth_movers_distance_for_kary_units():
    """IIT 3.0, whose measure is the earth mover's distance, runs on units
    with more than two states (see the analysis test below)."""
    text = " ".join(content.load("gotchas").split())
    assert "unavailable for k-ary" not in text
    assert (
        "Both the earth mover's distance (IIT 3.0) and the intrinsic-difference "
        "measures (IIT 4.0) are defined for multi-valued units."
    ) in text


def test_an_iit3_analysis_of_a_three_state_unit_runs():
    """The statement the gotchas make, run: the p53-Mdm2 example has a
    three-state unit, and IIT 3.0 analyzes it with the earth mover's
    distance."""
    pytest.importorskip("ot")

    substrate = examples.gomez_p53_mdm2_substrate()
    assert max(substrate.tpm.alphabet_sizes) == 3
    with pyphi.config.override(progress_bars=False):
        analysis = pyphi.analyze(substrate, (0, 0, 1), formalism="IIT_3_0")
    assert analysis.sia.config.formalism.iit.mechanism_phi_measure == "EMD"
    assert float(analysis.phi) == pytest.approx(0.333333, abs=1e-6)
    assert len(analysis.ces.distinctions) == 3


def test_gotchas_describe_what_a_connectivity_matrix_can_get_wrong():
    text = content.load("gotchas")
    assert "A wrong connectivity matrix gives a wrong Φ" not in text
    assert "## 7. The connectivity matrix must include every real connection" in text
    assert "A matrix with extra connections is harmless." in text
    assert "`validate_connectivity=False`" in text
    building = " ".join(content.load("building-systems").split())
    assert "a wrong one gives a wrong" not in building
    assert "raises a `ValueError` naming the missing connections" in building


def test_a_connectivity_matrix_behaves_as_the_gotchas_say():
    """Extra connections change nothing; a missing connection is an error
    that names it, under the default configuration."""
    base = examples.basic_substrate()
    tpm = base.tpm
    cm = np.array(base.cm)
    assert cm.sum() < cm.size
    assert pyphi.config.infrastructure.validate_connectivity is True
    full = pyphi.Substrate(tpm, cm=np.ones_like(cm), unit_labels=base.unit_labels)
    state = (1, 0, 0)
    with pyphi.config.override(progress_bars=False, **pyphi.iit4_2026):
        exact = pyphi.analyze(base, state, compute="sia")
        padded = pyphi.analyze(full, state, compute="sia")
    assert float(padded.phi) == pytest.approx(float(exact.phi), abs=1e-12)
    missing = cm.copy()
    missing[2, 0] = 0
    with pytest.raises(ValueError, match="C -> A") as excinfo:
        pyphi.Substrate(tpm, cm=missing, unit_labels=base.unit_labels)
    assert "under-specified" in str(excinfo.value)


def test_gotchas_state_the_complexity_as_the_2018_paper_prints_it():
    text = content.load("gotchas")
    assert "O(n·53ⁿ)" in text
    assert "O(n⁵·3ⁿ)" not in text
    assert "Mayner et al. (2018)" in text


def test_gotchas_say_what_to_read_when_the_relation_sum_overflows():
    text = content.load("gotchas")
    assert "`relations.log2_sum_phi()`" in text
    assert "`log2_sum_phi_relations`" in text
    interpreting = content.load("interpreting-results")
    assert "`summary.log2_sum_phi_relations`" in interpreting
    assert '`ces["A", "B"]`' in interpreting


def test_a_structure_is_indexed_by_mechanism_labels_as_documented():
    with pyphi.config.override(progress_bars=False, **pyphi.iit4_2023):
        ces = pyphi.analyze(examples.basic_substrate(), (1, 1, 0)).ces
    assert tuple(ces["A", "B"].mechanism) == (0, 1)
    with pytest.raises(KeyError, match="specifies no distinction"):
        ces["B", "C"]


def test_documentation_topic_counts_the_files_it_lists():
    text = content.load("documentation")
    assert "three files" not in text
    listed = [line for line in text.splitlines() if line.startswith("- `")]
    assert len(listed) == 5
    assert "five kinds of file" in text.replace("\n", " ")


def test_the_pages_that_the_topics_mention_exist():
    docs = Path(__file__).parents[2] / "docs"
    sections = "getting-started|tutorials|howto|theory|reference|migration"
    for topic in ("workflows", "documentation"):
        pages = re.findall(rf"`((?:{sections})/[\w.-]+)`", content.load(topic))
        assert pages, topic
        for page in pages:
            assert (docs / f"{page}.md").is_file(), f"{topic} mentions {page}"


def test_the_migration_topic_and_the_guide_have_the_same_names():
    guide = Path(__file__).parents[2] / "docs/migration/migration-2.0.md"
    text = re.sub(r"```.*?```", "", content.load("migration"), flags=re.DOTALL)
    names = set(re.findall(r"\b\w*[A-Z_]\w*\b", " ".join(re.findall(r"`(.+?)`", text))))
    names -= {"get_iit_reference"}
    assert {"CauseEffectStructure", "irreducible_sias", "PSQ2"} <= names
    written = set(re.findall(r"\w+", guide.read_text(encoding="utf-8")))
    assert names <= written, sorted(names - written)


def test_the_functions_that_the_workflows_topic_mentions_exist():
    names = set(re.findall(r"`(pyphi(?:\.\w+)+)", content.load("workflows")))
    assert len(names) > 10
    for name in names:
        assert pydoc.locate(name) is not None, name


def test_the_estimate_is_not_said_to_count_in_seconds():
    from importlib import resources

    skill = (resources.files("pyphi.mcp") / "skills" / "pyphi" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    for text in (skill, content.load("primer"), content.load("gotchas")):
        assert "counts the work in seconds" not in text
    assert "takes a few seconds to count the work" in " ".join(skill.split())


def test_visualization_topic_says_which_view_the_relation_limit_applies_to():
    text = content.load("visualization")
    assert "caps only how many relation *edges* are drawn" not in text
    assert 'limits only the relations the `"hypergraph"` view draws' in text
    assert 'view="lattice", max_relations=8' not in text


def test_primer_lists_every_tool_the_server_registers():
    pytest.importorskip("mcp")
    from pyphi.mcp import server

    primer = content.load("primer")
    for tool in server.mcp._tool_manager.list_tools():
        assert f"`{tool.name}" in primer, tool.name
