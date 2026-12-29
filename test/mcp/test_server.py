"""Tests for the PyPhi MCP server tools.

Drive the tools in-process and assert against known Φ values from the IIT 4.0
paper's basic example, plus the structural behavior of the registry, guardrail,
and reference material.
"""

import asyncio
import importlib.util
import json
import re
from itertools import product

import numpy as np
import pytest

import pyphi

pytest.importorskip("mcp")

import anyio

from pyphi.mcp import _state
from pyphi.mcp import content
from pyphi.mcp import server as srv
from test.example_substrates import noisy_copy_ring

pytestmark = pytest.mark.usefixtures("fresh_server_state")

HAS_EMD = importlib.util.find_spec("ot") is not None
HAS_VIZ = importlib.util.find_spec("matplotlib") is not None and (
    importlib.util.find_spec("plotly") is not None
)

# Known values for basic_substrate in state (1, 1, 0) under IIT 4.0 (2023).
# Phi reflects the S1 state-tie resolution: among specified-state readings
# tied at phi_s, Composition selects the Phi-maximal reading.
BASIC_STATE = [1, 1, 0]
BASIC_PHI_S = 0.20751874963942188
BASIC_BIG_PHI = 2.0501249975961455


def test_list_examples_descriptions_are_whole_sentences():
    examples = srv.list_examples()
    assert examples["propagation_delay"] == (
        "The OR-AND-XOR network of the IIT 3.0 paper with a COPY gate on each "
        "connection. Every signal takes one step longer than in "
        "iit3_2014_fig4_substrate, so one step of that network takes two steps here."
    )
    assert all("``" not in text and "\n" not in text for text in examples.values())


def test_list_examples_includes_standard_networks():
    examples = srv.list_examples()
    assert "basic" in examples
    assert "xor" in examples
    assert all(isinstance(desc, str) for desc in examples.values())


def test_every_prompt_and_reference_topic_can_be_read():
    async def read():
        prompts = await srv.mcp.list_prompts()
        assert prompts
        for prompt in prompts:
            arguments = {a.name: "MY-INPUT" for a in prompt.arguments}
            answer = await srv.mcp.get_prompt(prompt.name, arguments)
            assert "MY-INPUT" in answer.messages[0].content.text
        resources = {str(r.uri) for r in await srv.mcp.list_resources()}
        assert resources == {f"pyphi://theory/{topic}" for topic in content.topics()}
        (listing,) = await srv.mcp.call_tool("get_iit_reference", {})
        for topic, description in content.topics().items():
            assert f"- {topic}: {description}" in listing.text
            text = content.load(topic)
            (resource,) = await srv.mcp.read_resource(f"pyphi://theory/{topic}")
            assert resource.content == text
            (answer,) = await srv.mcp.call_tool("get_iit_reference", {"topic": topic})
            assert answer.text == text

    asyncio.run(read())


def _call_tool(name, arguments):
    """Return the answer that an assistant receives."""
    (answer,) = anyio.run(srv.mcp.call_tool, name, arguments)
    return json.loads(answer.text)


def test_a_substrate_is_described_by_its_inputs_and_probabilities(basic_handle):
    info = srv.describe_substrate(basic_handle)
    assert info["num_units"] == 3
    assert info["unit_labels"] == ["A", "B", "C"]
    assert info["num_states"] == 8
    # A is the OR of B and C, B copies C, C is the XOR of A and B.
    assert info["inputs"] == {"A": ["B", "C"], "B": ["C"], "C": ["A", "B"]}
    assert info["tpm"] == {
        f"{a}{b}{c}": [b or c, c, a ^ b] for a, b, c in product((0, 1), repeat=3)
    }


def test_the_inputs_are_those_on_which_the_probabilities_depend():
    tpm = [[0.1, 0.5], [0.1, 0.5], [0.9, 0.5], [0.9, 0.5]]
    built = srv.build_substrate(tpm, cm=[[1, 1], [1, 1]], unit_labels=["A", "B"])
    assert built["inputs"] == {"A": ["B"], "B": []}


def test_a_unit_with_more_states_has_the_probability_of_each():
    rng = np.random.default_rng(123)
    tables = [rng.dirichlet([1.0] * k, size=(3, 2)) for k in (3, 2)]
    parents = [[0, 1], [0, 1]]
    built = srv.build_sparse_substrate([t.tolist() for t in tables], parents)
    assert built["alphabet"] == [3, 2]
    assert len(built["tpm"]) == built["num_states"] == 6
    for a, b in product(range(3), range(2)):
        first, second = built["tpm"][f"{a}{b}"]
        assert first == pytest.approx(tables[0][a, b], abs=1e-6)
        # The second unit has no third state.
        assert second == pytest.approx([*tables[1][a, b], 0], abs=1e-6)


@pytest.mark.parametrize("n", [7, 64, 1001])
def test_what_would_be_long_is_not_listed(n):
    factor = [[0.7, 0.3], [0.2, 0.8]]
    parents = [[(i - 1) % n] for i in range(n)]
    built = srv.build_sparse_substrate([factor] * n, parents)
    assert built["num_states"] == 2**n
    assert built["tpm"].startswith("not listed: there are ")
    if n <= 1000:
        assert built["inputs"]["u0"] == [f"u{n - 1}"]
    else:
        assert built["inputs"] == "not listed: there are 1,001 connections"


def test_analyze_basic_known_phi(basic_handle):
    result = srv.analyze(basic_handle, BASIC_STATE)
    summary = result["summary"]
    assert summary["system_phi"] == pytest.approx(BASIC_PHI_S)
    # φₛ and Φ are different quantities; the summary must not conflate them.
    assert "phi" not in summary
    assert summary["system_phi"] != summary["big_phi"]
    assert summary["big_phi"] == pytest.approx(BASIC_BIG_PHI)
    assert summary["num_distinctions"] == 3
    assert summary["num_relations"] == 4
    assert result["result_ref"].startswith("res")
    assert "Φ" in result["card"]


def test_analyze_sia_only(basic_handle):
    result = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)
    # A system irreducibility analysis has no cause-effect structure counts.
    assert "num_distinctions" not in result["summary"]


def test_analyze_ces_only(basic_handle):
    result = srv.analyze(basic_handle, BASIC_STATE, compute="ces")
    assert result["summary"]["big_phi"] == pytest.approx(BASIC_BIG_PHI)
    assert result["summary"]["num_distinctions"] == 3


def test_analyze_2026_differentiation_cap(basic_handle):
    # A deterministic system provides no repertoire of alternatives, so the
    # 2026 differentiation requirement drives its φₛ to zero.
    result = srv.analyze(
        basic_handle, BASIC_STATE, formalism="IIT_4_0_2026", compute="sia"
    )
    assert result["summary"]["system_phi"] == pytest.approx(0.0)


def test_build_substrate_from_tpm():
    # The basic 3-node system's state-by-unit TPM (A=OR, B=COPY, C=XOR of the
    # others), rows in little-endian state order.
    tpm = [
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 0],
    ]
    built = srv.build_substrate(tpm, unit_labels=["A", "B", "C"])
    assert built["num_units"] == 3
    result = srv.analyze(built["handle"], BASIC_STATE)
    assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)


def test_estimate_cost_tool(basic_handle):
    out = srv.estimate_cost(basic_handle)
    assert "AnalysisEstimate" in out["card"]
    est = out["estimate"]
    assert est["n_units"] == 3
    assert est["mechanisms"] == 7
    assert est["walk_capped"] is False


def test_estimate_cost_takes_equal_units_into_account():
    # Each unit is ON if both were in the same state.
    handle = srv.build_substrate([[1, 1], [0, 0], [0, 0], [1, 1]])["handle"]
    assert srv.estimate_cost(handle)["estimate"]["equivalent_mechanisms"] == 0
    for state, count in [([0, 0], 1), ([0, 1], 0)]:
        estimate = srv.estimate_cost(handle, state=state)["estimate"]
        assert estimate["equivalent_mechanisms"] == count


def test_estimate_cost_sia_scope(basic_handle):
    est = srv.estimate_cost(basic_handle, compute="sia")["estimate"]
    assert est["system_partitions"] == 22
    assert est["mechanism_partition_sweeps"] is None


def test_estimate_cost_unknown_formalism_is_a_clear_error(basic_handle):
    with pytest.raises(ValueError, match="unknown formalism"):
        srv.estimate_cost(basic_handle, formalism="IIT_5_0")


def test_unknown_handle_is_a_clear_error():
    with pytest.raises(KeyError, match="Unknown substrate handle"):
        srv.describe_substrate("nope")


def test_reference_topics_load():
    topics = content.topics()
    assert set(topics) == {
        "primer",
        "theory",
        "equations",
        "gotchas",
        "interpreting-results",
        "building-systems",
        "migration",
        "configuration",
        "performance",
        "parallelization",
        "campaigns",
        "visualization",
        "workflows",
        "documentation",
        "reproducible-work",
    }
    for topic in topics:
        assert len(content.load(topic)) > 100


def test_visualization_topic_covers_the_gotchas():
    doc = content.load("visualization")
    # The facts a fresh agent gets wrong without them, guarding against a stub.
    for name in ("plot_ces", "max_relations", "ANALYTICAL", "hypergraph", "write_html"):
        assert name in doc


def test_parallelization_topic_covers_the_gates():
    doc = content.load("parallelization")
    # The load-bearing facts: the two-gate rule, the per-level options, the
    # measured guidance, and the tool surface, guarding against a stub.
    for name in (
        "sequential_threshold",
        "parallel_distinction_evaluation",
        "parallel_system_partition_evaluation",
        "override",
        "loky",
        "configure_parallel",
    ):
        assert name in doc
    # The master switch engages the default levels; fine-grained levels stay off.
    assert "master switch" in doc
    assert "mechanism_partitions" in doc


def test_analyze_parallel_matches_sequential(basic_handle, forced_dispatch):
    # Force the small fixture through workers. The MCP argument must
    # enable parallelism inside the override and restore it on return.
    with forced_dispatch("parallel_distinction_evaluation", via_argument=True):
        result = srv.analyze(basic_handle, BASIC_STATE, parallel=True, workers=2)
        assert pyphi.config.parallel is False
    assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)
    assert result["summary"]["big_phi"] == pytest.approx(BASIC_BIG_PHI)


@pytest.mark.parametrize("reused", [False, True])
def test_analyze_checks_the_parallel_arguments(basic_handle, reused):
    if reused:
        srv.analyze(basic_handle, BASIC_STATE)
    with pytest.raises(ValueError, match="Unknown parallel level"):
        srv.analyze(basic_handle, BASIC_STATE, parallel=["bogus"])
    with pytest.raises(ValueError, match="parallel_workers must not be 0"):
        srv.analyze(basic_handle, BASIC_STATE, workers=0)


@pytest.mark.parametrize(
    ("tool", "arguments", "rejected"),
    [
        ("analyze", {"state": [1, 0, 0], "formalsim": "iit3"}, "formalsim"),
        ("analyze", {"state": [1, 0, 0], "subsets": [0, 1]}, "subsets"),
        ("describe_substrate", {"bogus": 1}, "bogus"),
        ("analyze", {"state": [1, 0, 0], "subset": []}, "subset"),
        ("estimate_cost", {"subset": [True, False, False]}, "subset"),
    ],
)
def test_tools_name_an_argument_that_they_reject(
    basic_handle, tool, arguments, rejected
):
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match=rejected):
        _call_tool(tool, {"handle": basic_handle, **arguments})


def test_prepare_campaign_rejects_a_seed(basic_handle, tmp_path):
    from mcp.server.fastmcp.exceptions import ToolError

    arguments = {
        "handles": [basic_handle],
        "states": [[1, 0, 0]],
        "directory": str(tmp_path / "campaign"),
        "jobs": 1,
        "seed": 3,
    }
    with pytest.raises(ToolError, match="seed"):
        _call_tool("prepare_campaign", arguments)


def test_tool_schemas_forbid_unknown_arguments():
    tools = anyio.run(srv.mcp.list_tools)
    assert tools
    assert all(tool.inputSchema.get("additionalProperties") is False for tool in tools)


def test_a_known_argument_still_reaches_the_tool(basic_handle):
    answer = _call_tool(
        "analyze", {"handle": basic_handle, "state": [1, 0, 0], "subset": [0, 1]}
    )
    assert answer["summary"]["subset"] == [0, 1]


@pytest.mark.parametrize("tool", ["analyze", "estimate_cost"])
def test_a_boolean_mask_subset_is_rejected(basic_handle, tool):
    # JSON true/false must not be read as the indices 1 and 0.
    from mcp.server.fastmcp.exceptions import ToolError

    arguments = {"handle": basic_handle, "subset": [False, True]}
    if tool == "analyze":
        arguments["state"] = [1, 0, 0]
    with pytest.raises(ToolError, match="subset"):
        _call_tool(tool, arguments)


@pytest.mark.parametrize("tool", ["analyze", "estimate_cost"])
def test_a_subset_of_integral_floats_is_accepted(basic_handle, tool):
    # Some JSON clients send every number as a float.
    from mcp.server.fastmcp.exceptions import ToolError

    arguments = {"handle": basic_handle, "subset": [0.0, 1.0]}
    if tool == "analyze":
        arguments["state"] = [1, 0, 0]
    answer = _call_tool(tool, arguments)
    if tool == "analyze":
        assert answer["summary"]["subset"] == [0, 1]
    with pytest.raises(ToolError, match="subset"):
        _call_tool(tool, {**arguments, "subset": [0.5, 1.0]})


def test_configure_parallel_rejects_zero_workers_and_changes_nothing():
    before = srv.configure_parallel()
    with pytest.raises(ValueError, match="parallel_workers"):
        srv.configure_parallel(enable=True, workers=0)
    assert srv.configure_parallel() == before


def test_configure_parallel_roundtrip():
    with pyphi.config.override(parallel_workers=-1):
        # A no-argument call reads without changing anything.
        state = srv.configure_parallel()
        assert state["parallel"] is False
        assert state["workers"] == -1

        state = srv.configure_parallel(
            enable=True, levels=["system_partitions"], workers=2
        )
        assert state["parallel"] is True
        assert state["workers"] == 2
        assert state["levels"]["system_partitions"]["parallel"] is True
        assert state["levels"]["purviews"]["parallel"] is False
        # A subsequent read agrees with what was set.
        assert srv.configure_parallel() == state

        state = srv.configure_parallel(reset=True)
        assert state["parallel"] is False
        assert state["workers"] == -1
        for name in (
            "system_partitions",
            "purviews",
            "distinctions",
            "complexes",
            "macro_systems",
        ):
            assert state["levels"][name]["parallel"] is True
        assert state["levels"]["mechanism_partitions"]["parallel"] is False


def test_analyze_parallel_false_overrides_server_config(basic_handle):
    srv.configure_parallel(enable=True)
    result = srv.analyze(basic_handle, BASIC_STATE, compute="sia", parallel=False)
    assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)
    # The per-call setting is scoped; the server configuration persists.
    assert pyphi.config.parallel is True


@pytest.mark.skipif(not HAS_EMD, reason="IIT 3.0 needs the emd extra")
def test_analyze_iit3_differs_from_iit4(basic_handle):
    v3 = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0", compute="sia")
    assert v3["summary"]["system_phi"] == pytest.approx(0.1875)


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_is_html_only(basic_handle):
    # The interactive Φ-structure returns an HTML path and never an inline
    # image: a static snapshot would be misleading and would suppress discovery
    # of the interactive file.
    ref = srv.analyze(basic_handle, BASIC_STATE, compute="ces")["result_ref"]
    out = srv.plot(ref, kind="ces")
    assert isinstance(out, str)
    assert ".html" in out
    assert "interactive" in out.lower()


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
@pytest.mark.parametrize("kind", ["connectivity", "tpm"])
def test_plot_substrate_figures(basic_handle, kind):
    out = srv.plot(basic_handle, kind=kind)
    assert isinstance(out, list)  # a message plus an inline PNG
    assert ".png" in out[0]


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_repertoires(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    out = srv.plot(ref, kind="repertoires")
    assert isinstance(out, list)
    assert ".png" in out[0]


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_unknown_kind_errors(basic_handle):
    with pytest.raises(ValueError, match="Unknown plot kind"):
        srv.plot(basic_handle, kind="bogus")


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_view(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE, compute="ces")["result_ref"]
    out = srv.plot(ref, kind="ces", view="hypergraph")
    assert isinstance(out, str)
    assert ".html" in out


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_unknown_view_errors(basic_handle):
    # "barycentric" is a layout, not a view — the common confusion.
    ref = srv.analyze(basic_handle, BASIC_STATE, compute="ces")["result_ref"]
    with pytest.raises(ValueError, match="unknown view"):
        srv.plot(ref, kind="ces", view="barycentric")


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_analytical_defaults_to_max_relations(basic_handle):
    with pyphi.config.override(relation_computation="ANALYTICAL"):
        ref = srv.analyze(basic_handle, BASIC_STATE, compute="ces")["result_ref"]
        # Analytical relations now default to rendering the strongest 1000.
        out_default = srv.plot(ref, kind="ces")
        assert isinstance(out_default, str)
        assert ".html" in out_default
        # Explicit cap still works.
        out_capped = srv.plot(ref, kind="ces", max_relations=8)
        assert isinstance(out_capped, str)
        assert ".html" in out_capped


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_view_rejected_for_non_ces(basic_handle):
    with pytest.raises(ValueError, match="only to kind='ces'"):
        srv.plot(basic_handle, kind="tpm", view="hypergraph")


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_sweep_is_html_only(basic_handle, tmp_path):
    directory = tmp_path / "sweep_plot_camp"
    srv.prepare_campaign(
        handles=[basic_handle],
        states=[BASIC_STATE, [0, 0, 1]],
        formalisms=["IIT_4_0_2026"],
        compute="sia",
        directory=str(directory),
    )
    from pyphi.campaign import Campaign

    Campaign.open(directory).run(mode="sequential", progress=False)
    ref = srv.collect_campaign(str(directory))["result_ref"]
    out = srv.plot(ref, kind="sweep")
    assert isinstance(out, str)
    assert ".html" in out
    assert "interactive" in out.lower()


def _kary_joint_tpm_lists():
    """An explicit-alphabet joint TPM for a two-unit ternary substrate,
    as nested lists (the MCP tool's wire format)."""
    rng = np.random.default_rng(7)

    def marginal():
        m = rng.random((3, 3, 3))
        return m / m.sum(axis=-1, keepdims=True)

    substrate = pyphi.Substrate(
        marginals=[marginal(), marginal()], state_space=(0, 1, 2)
    )
    return np.asarray(substrate.tpm.to_joint()).tolist()


def test_build_substrate_kary_alphabet_list():
    out = srv.build_substrate(_kary_joint_tpm_lists(), alphabet=[3, 3])
    assert out["num_units"] == 2
    assert srv.get_substrate(out["handle"]).num_states == 9


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_tpm_kary_substrate():
    out = srv.build_substrate(_kary_joint_tpm_lists(), alphabet=[3, 3])
    result = srv.plot(out["handle"], kind="tpm")
    assert isinstance(result, list)
    assert ".png" in result[0]


class TestCampaignTools:
    def test_prepare_status_collect_roundtrip(self, tmp_path):
        handle = srv.load_example("basic")["handle"]
        directory = tmp_path / "camp"
        prepared = srv.prepare_campaign(
            handles=[handle],
            states="all",
            formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
            directory=str(directory),
            jobs=2,
        )
        assert prepared["status"]["n_tasks"] == 2
        assert "card" in prepared

        # Execute the tasks locally (the runner, not condor).
        from pyphi.campaign.runner import run_task

        for task_file in sorted((directory / "tasks").glob("task-*.json.gz")):
            assert (
                run_task(
                    task_file,
                )
                == 0
            )

        st = srv.campaign_status(directory=str(directory))
        # dataclasses.asdict preserves tuples in-process; check emptiness,
        # not list equality.
        assert not st["status"]["failed"]
        assert not st["status"]["pending"]

        collected = srv.collect_campaign(directory=str(directory))
        table = _state.get_result(collected["result_ref"]).df
        assert len(table) == collected["rows"] >= 1
        assert set(table["formalism"]) == {"IIT_4_0_2023", "IIT_4_0_2026"}


class TestCESCampaignTools:
    def test_ces_campaign_roundtrip(self, tmp_path):
        handle = srv.load_example("basic")["handle"]
        directory = tmp_path / "ces-camp"
        prepared = srv.prepare_ces_campaign(
            handle=handle,
            state=[1, 0, 0],
            formalism="IIT_4_0_2026",
            directory=str(directory),
            seconds_per_job=0.0022,
            scope={"mechanisms": {"max_order": 2}},
        )
        assert prepared["status"]["n_tasks"] >= 1

        from pyphi.campaign.runner import run_task

        for task_file in sorted((directory / "tasks").glob("task-*.json.gz")):
            assert (
                run_task(
                    task_file,
                )
                == 0
            )
        collected = srv.collect_campaign(directory=str(directory))
        assert collected["type"] == "CauseEffectStructure"
        assert "scope_report" in collected

    def test_estimate_cost_scope(self):
        handle = srv.load_example("basic")["handle"]
        full = srv.estimate_cost(handle, compute="ces")["estimate"]
        scoped = srv.estimate_cost(
            handle, compute="ces", scope={"mechanisms": {"max_order": 1}}
        )["estimate"]
        assert scoped["mechanisms"] < full["mechanisms"]


def test_what_claude_code_keeps_of_the_instructions_has_every_common_mistake():
    """Claude Code cuts the instructions and descriptions of a server at 4,096
    characters."""
    instructions = srv.mcp.instructions
    assert len(instructions) < 4000
    mistakes = re.findall(r"^## (\d+\. .+)$", content.load("gotchas"), re.MULTILINE)
    assert len(mistakes) > 10
    text = " ".join(instructions.split())
    assert [mistake for mistake in mistakes if mistake not in text] == []
    for tool in srv.mcp._tool_manager.list_tools():
        assert len(tool.description) < 4000, tool.name


def test_analyze_distinctions_only(basic_handle):
    # (1, 0, 0) leaves the system's specified state untied, so the congruent
    # distinctions are exactly the cause-effect structure's.
    out = srv.analyze(basic_handle, [1, 0, 0], compute="distinctions")
    ces = srv.analyze(basic_handle, [1, 0, 0], compute="ces")["summary"]
    summary = out["summary"]
    assert summary["congruence"] == "resolved"
    assert summary["num_distinctions"] == ces["num_distinctions"]
    assert summary["sum_phi_distinctions"] == pytest.approx(ces["sum_phi_distinctions"])
    # No Φ is claimed: relations were never computed.
    assert "big_phi" not in summary
    assert "num_relations" not in summary


def test_analyze_distinctions_flags_an_unresolved_count_as_an_upper_bound(
    basic_handle,
):
    # (1, 1, 0) ties the specified state, so congruence stays undetermined.
    # The counts must not be reportable as the structure's: congruence
    # filtering can drop any number of distinctions, including all of them.
    summary = srv.analyze(basic_handle, [1, 1, 0], compute="distinctions")["summary"]
    assert summary["congruence"] == "unresolved"
    assert "num_distinctions" not in summary
    assert "sum_phi_distinctions" not in summary
    assert summary["num_distinctions_upper_bound"] >= 0
    assert "upper bounds" in summary["note"]


def test_analyze_all_distinctions(basic_handle):
    resolved = srv.analyze(basic_handle, [1, 0, 0], compute="distinctions")
    unfiltered = srv.analyze(basic_handle, [1, 0, 0], compute="all_distinctions")
    assert resolved["result_ref"] != unfiltered["result_ref"]
    summary = unfiltered["summary"]
    assert summary["congruence"] == "unresolved"
    assert "all were requested" in summary["note"]
    assert (
        summary["num_distinctions_upper_bound"]
        >= resolved["summary"]["num_distinctions"]
    )


def test_analyze_distinctions_under_iit3_reports_the_structure(basic_handle):
    # IIT 3.0 has no congruence filter, so the key would name a step that
    # formalism never takes.
    summary = srv.analyze(
        basic_handle, BASIC_STATE, formalism="IIT_3_0", compute="distinctions"
    )["summary"]
    assert "congruence" not in summary
    assert summary["num_distinctions"] > 0


def test_iit3_full_analysis_reports_its_distinction_counts(basic_handle):
    summary = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0")["summary"]
    assert summary["num_distinctions"] > 0
    assert summary["sum_phi_distinctions"] > 0
    # IIT 3.0 has no relations, so no structure integrated information.
    assert "big_phi" not in summary
    assert "num_relations" not in summary
    assert "sum_phi_relations" not in summary


def test_estimate_cost_distinctions_scope(basic_handle):
    est = srv.estimate_cost(basic_handle, compute="distinctions")["estimate"]
    assert est["specified_state_evaluations"] == 16
    assert est["system_partitions"] is None
    assert est["mechanism_partition_sweeps"] > 0


def test_all_distinctions_need_no_specified_state(basic_handle):
    scope = {"mechanisms": {"explicit": [[0]]}}
    request = {"compute": "all_distinctions", "scope": scope}
    estimate = srv.estimate_cost(basic_handle, **request)["estimate"]
    assert estimate["specified_state_evaluations"] is None
    assert estimate["mechanisms"] == 1
    result = srv.analyze(basic_handle, [1, 0, 0], **request)
    assert result["summary"]["congruence"] == "unresolved"


@pytest.mark.usefixtures("fresh_server_state")
def test_the_summary_says_if_the_partition_is_not_certain_to_be_the_minimum():
    substrate, state = noisy_copy_ring(13)
    handle = srv.substrates.add(substrate, "a test")
    request = {"compute": "sia", "mip_search": "UPPER_BOUND"}
    estimate = srv.estimate_cost(handle, **request)["estimate"]
    assert estimate["system_solver"] == "upper_bound"
    summary = srv.analyze(handle, list(state), **request)["summary"]
    assert summary["mip_search"] == "UPPER_BOUND"
    assert summary["partition_score"] >= 0
    assert "before the ii(s) requirement" in summary["bound_target"]
    # All states were compared, so nothing about them needs a certificate.
    assert "specified_state_certified" not in summary


def test_the_summary_says_if_a_part_of_the_structure_gives_no_lower_bound(basic_handle):
    scope = {"cause_purviews": {"max_order": 1}}
    summary = srv.analyze(basic_handle, BASIC_STATE, scope=scope)["summary"]
    assert summary["certified_lower_bound"] is False


def test_estimate_cost_validates_scope(basic_handle):
    with pytest.raises(ValueError, match="compute='sia'"):
        srv.estimate_cost(
            basic_handle, compute="sia", scope={"mechanisms": {"max_order": 1}}
        )
    assert srv.estimate_cost(basic_handle, compute="sia", scope={}) == srv.estimate_cost(
        basic_handle, compute="sia"
    )


def test_analyze_subset_analyzes_the_candidate_system():
    """The Fig 1A pair aB reproduces the paper's 0.17 under the 2023 formalism
    through the tool."""
    handle = srv.load_example("iit4_2023_fig1a")["handle"]
    out = srv.analyze(
        handle, [0, 1, 1], subset=["A", "B"], formalism="IIT_4_0_2023", compute="sia"
    )
    assert round(out["summary"]["system_phi"], 2) == 0.17
    assert out["summary"]["subset"] == ["A", "B"]


def test_analyze_summary_carries_mip_and_requirement_terms(basic_handle):
    out = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_4_0_2026")
    summary = out["summary"]
    assert summary["mip"]
    assert summary["cause_phi"] == pytest.approx(BASIC_PHI_S)
    assert summary["effect_phi"] == pytest.approx(2 * BASIC_PHI_S)
    assert summary["intrinsic_information"] == 0.0
    assert summary["requirement_binding"] == "differentiation (EFFECT)"
    assert "MIP" in out["card"] and "ii(s)" in out["card"]
    # The 2023 version does not use ii(s) in φₛ, so its summary, like its
    # card, carries neither ii(s) nor a binding term.
    out_2023 = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_4_0_2023")
    assert "intrinsic_information" not in out_2023["summary"]
    assert "requirement_binding" not in out_2023["summary"]
    assert "ii(s)" not in out_2023["card"]


def test_analyze_says_why_a_system_that_is_not_strongly_connected_has_zero_phi(
    basic_handle,
):
    out = srv.analyze(basic_handle, BASIC_STATE, subset=["A", "B"], compute="sia")
    assert out["summary"]["null_reason"] == "not strongly connected"
    assert "pre_specificity_phi" not in out["summary"]
    assert "not strongly connected" in out["card"]
    assert "None" not in out["card"]


def test_analyze_surfaces_pre_specificity_phi_on_nonunique_state():
    import math

    hex_digits = "6c28c6827d6cd7c6"
    tpm = [[float((int(ch, 16) >> j) & 1) for j in range(4)] for ch in hex_digits]
    handle = srv.build_substrate(tpm=tpm)["handle"]
    out = srv.analyze(handle, [0, 0, 1, 1], formalism="IIT_4_0_2023", compute="sia")
    summary = out["summary"]
    assert summary["system_phi"] == 0.0
    assert (
        summary["null_reason"] == "its tied specified states give different Φ-structures"
    )
    assert summary["pre_specificity_phi"] == pytest.approx(
        0.25 * math.log2(16 / 9), abs=1e-13
    )
    assert "Pre-specificity φ_s" in out["card"]


@pytest.mark.parametrize("compute", ["full", "sia", "distinctions"])
def test_estimate_cost_gives_the_time_of_the_whole_analysis(basic_handle, compute):
    out = srv.estimate_cost(basic_handle, compute=compute)
    estimate = pyphi.estimate_analysis(
        pyphi.examples.basic_substrate(), compute=None if compute == "full" else compute
    )
    assert out["estimated_seconds"] == estimate.estimated_seconds > 0
    assert [key for key in out if "seconds" in key] == ["estimated_seconds"]


def test_describe_substrate_reports_the_pyphi_version(basic_handle):
    from importlib.metadata import version

    assert srv.describe_substrate(basic_handle)["pyphi_version"] == version("pyphi")


def test_estimate_cost_prices_the_subset(basic_handle):
    whole = srv.estimate_cost(basic_handle)["estimate"]
    pair = srv.estimate_cost(basic_handle, subset=["A", "B"])["estimate"]
    assert (whole["n_units"], pair["n_units"]) == (3, 2)
    assert pair["mechanisms"] == 3


@pytest.mark.parametrize(
    ("scope", "named"),
    [
        ({"mechanisms": {"max_ordr": 1}}, "max_ordr"),
        ({"mechanism": {"max_order": 1}}, "mechanism"),
    ],
)
def test_an_unknown_scope_key_is_rejected(basic_handle, scope, named):
    with pytest.raises(ValueError, match=named):
        srv.estimate_cost(basic_handle, compute="distinctions", scope=scope)


def test_scope_bounds_purview_order_by_mechanism_order(basic_handle):
    full = srv.estimate_cost(basic_handle, compute="distinctions")["estimate"]
    table = [[1, 1], [2, 1], [3, 1]]
    capped = srv.estimate_cost(
        basic_handle,
        compute="distinctions",
        scope={"max_purview_order_by_mechanism_order": table},
    )["estimate"]
    assert capped["purview_evaluations"] < full["purview_evaluations"]


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_repertoires_of_a_sia_result_names_compute(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE, compute="sia")["result_ref"]
    with pytest.raises(ValueError, match="compute"):
        srv.plot(ref, kind="repertoires")


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_of_bare_distinctions_names_compute(basic_handle):
    ref = srv.analyze(basic_handle, [1, 0, 0], compute="distinctions")["result_ref"]
    with pytest.raises(ValueError, match="compute"):
        srv.plot(ref, kind="ces")


@pytest.mark.skipif(not (HAS_VIZ and HAS_EMD), reason="needs visualize and emd")
def test_plot_ces_draws_an_iit3_structure(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0")["result_ref"]
    assert ".html" in srv.plot(ref, kind="ces")


@pytest.mark.skipif(not HAS_EMD, reason="IIT 3.0 needs the emd extra")
def test_confirm_large_still_canonicalizes_the_formalism(basic_handle):
    out = srv.analyze(
        basic_handle,
        [1, 0, 0],
        formalism="iit3",
        compute="distinctions",
        confirm_large=True,
    )
    assert out["summary"]["formalism"] == "IIT_3_0"
    assert "congruence" not in out["summary"]


def test_an_unknown_compute_names_the_tools_vocabulary(basic_handle):
    with pytest.raises(ValueError, match="'full'"):
        srv.analyze(basic_handle, BASIC_STATE, compute="bogus")


def test_a_tpm_without_labels_is_read_with_the_first_unit_changing_fastest():
    built = srv.build_substrate(tpm=[[0, 0], [1, 0.5], [0, 0], [0, 0]])
    assert built["unit_labels"] == ["u0", "u1"]
    assert built["tpm"]["10"] == [1, 0.5]


def test_a_kary_alphabet_with_a_two_dimensional_tpm_names_the_joint_form():
    with pytest.raises(ValueError, match=r"n_units, max\(alphabet_sizes\)"):
        srv.build_substrate([[0.5, 0.5]] * 6, alphabet=[3, 2])


def test_campaign_tools_take_no_seed():
    import inspect

    for tool in (srv.prepare_campaign, srv.prepare_ces_campaign):
        assert "seed" not in inspect.signature(tool).parameters, tool


def test_prepare_campaign_accepts_the_full_analysis(tmp_path):
    handle = srv.load_example("basic")["handle"]
    prepared = srv.prepare_campaign(
        handles=[handle],
        states=[[1, 1, 0]],
        directory=str(tmp_path / "camp"),
        compute="full",
    )
    assert prepared["status"]["n_tasks"] == 1


def test_prepare_ces_campaign_without_a_formalism(tmp_path):
    handle = srv.load_example("basic")["handle"]
    prepared = srv.prepare_ces_campaign(
        handle=handle,
        state=[1, 0, 0],
        directory=str(tmp_path / "camp"),
        seconds_per_job=60,
    )
    assert prepared["status"]["n_tasks"] >= 1


def test_prepare_campaign_reads_a_flat_list_as_one_state_or_subset(tmp_path):
    handle = srv.load_example("basic")["handle"]
    prepared = srv.prepare_campaign(
        handles=[handle],
        states=[1, 0, 0],
        subsets=[0, 1],
        directory=str(tmp_path / "camp"),
    )
    assert prepared["status"]["n_cells"] == 1


def test_workflows_topic_covers_2_0_ecosystems():
    doc = content.load("workflows")
    for name in (
        "Substrate.from_factors",
        "substrate_generator",
        "automorphism",
        "matching",
        "estimate_substrate",
        "landscape_section",
        "optimize",
        "explain()",
        "diff(b)",
    ):
        assert name in doc


def test_analyze_reuses_cache_when_default_formalism_passed_explicitly(basic_handle):
    first = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    explicit = srv.analyze(
        basic_handle,
        BASIC_STATE,
        compute="sia",
        formalism=pyphi.config.iit_version,
    )
    assert explicit["reused"] is True
    assert explicit["result_ref"] == first["result_ref"]


def test_explain_tool_on_analysis_sia_and_distinction_paths(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    root = srv.explain(ref)
    assert root["path"] == "(root)"
    assert root["type"] == "Analysis"
    # A card with the same content would make the reply twice as long.
    assert root.keys() == {"path", "type", "subject", "level", "findings"}
    json.dumps(root, allow_nan=False)

    sia = srv.explain(ref, "sia")
    assert sia["type"] == "SystemIrreducibilityAnalysis"
    kinds = {f["kind"] for f in sia["findings"]}
    assert "winning_partition" in kinds
    assert "binding_direction" in kinds
    json.dumps(sia, allow_nan=False)

    dist = srv.explain(ref, "ces.distinctions[0]")
    assert dist["type"] == "Distinction"
    json.dumps(dist, allow_nan=False)

    with pytest.raises(ValueError, match="does not support explain"):
        srv.explain(ref, "sia.phi")


def test_diff_results_tool_reuses_inspects_and_plots(basic_handle):
    ref_a = srv.analyze(basic_handle, [1, 1, 0])["result_ref"]
    ref_b = srv.analyze(basic_handle, [1, 0, 0])["result_ref"]
    delta = srv.diff_results(ref_a, ref_b)
    assert delta["reused"] is False
    assert delta["result_ref"].startswith("res")
    assert delta["delta_phi_symbol"] == "Δφ_s"
    assert isinstance(delta["mip_changed"], bool)
    assert isinstance(delta["changes"], list)
    assert delta["card"]
    json.dumps(delta, allow_nan=False)

    # Repeated diff reuses the cached ResultDiff handle.
    again = srv.diff_results(ref_a, ref_b)
    assert again["reused"] is True
    assert again["result_ref"] == delta["result_ref"]

    # Sub-path diff and config_diff across formalisms.
    ref_2026 = srv.analyze(basic_handle, [1, 1, 0], formalism="IIT_4_0_2026")[
        "result_ref"
    ]
    cross = srv.diff_results(ref_a, ref_2026, path="sia")
    assert cross["path"] == "sia"
    assert cross["config_diff"]

    # list_results and inspect work on stored ResultDiff handles.
    listed = {r["result_ref"]: r for r in srv.list_results()["results"]}
    assert delta["result_ref"] in listed
    assert listed[delta["result_ref"]]["type"] == "ResultDiff"
    inspected = srv.inspect(delta["result_ref"])
    assert inspected["type"] == "ResultDiff"

    if HAS_VIZ:
        plotted = srv.plot(delta["result_ref"], kind="diff")
        assert isinstance(plotted, str)
        assert ".html" in plotted


def test_build_sparse_substrate_small_kary_and_validation():
    # Binary 2-unit ring built via sparse factors.
    factors = [[[0.9, 0.1], [0.2, 0.8]], [[0.8, 0.2], [0.1, 0.9]]]
    parents = [[1], [0]]
    built = srv.build_sparse_substrate(factors, parents, unit_labels=["A", "B"])
    assert built["reused"] is False
    assert built["num_units"] == 2
    assert built["unit_labels"] == ["A", "B"]
    assert built["inputs"] == {"A": ["B"], "B": ["A"]}

    # Identical call returns the same handle.
    again = srv.build_sparse_substrate(factors, parents, unit_labels=["A", "B"])
    assert again["reused"] is True
    assert again["handle"] == built["handle"]

    # Analyze runs cleanly on the sparse handle.
    res = srv.analyze(built["handle"], [0, 0], compute="sia")
    assert res["summary"]["system_phi"] > 0.0

    with pytest.raises(ValueError, match="parents has 1 entries"):
        srv.build_sparse_substrate(factors, [[1]])


def test_generate_substrate_ising_sparse_and_validation():
    # 3-unit Ising ring.
    weights = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    gen = srv.generate_substrate(
        "ising", weights, unit_labels=["X", "Y", "Z"], params={"temperature": 1.0}
    )
    assert gen["reused"] is False
    assert gen["num_units"] == 3
    assert gen["unit_labels"] == ["X", "Y", "Z"]
    assert gen["inputs"] == {"X": ["Z"], "Y": ["X"], "Z": ["Y"]}

    # Identical call is reused.
    again = srv.generate_substrate(
        "ising", weights, unit_labels=["X", "Y", "Z"], params={"temperature": 1.0}
    )
    assert again["reused"] is True
    assert again["handle"] == gen["handle"]

    # Analyze works on generated substrate.
    res = srv.analyze(gen["handle"], [0, 0, 0], compute="sia")
    assert res["summary"]["system_phi"] >= 0.0

    # 20-unit sparse Ising ring builds cleanly without dense 2^20 allocation.
    n = 20
    ring = [[1.0 if (j - i) % n == 1 else 0.0 for j in range(n)] for i in range(n)]
    gen20 = srv.generate_substrate("ising", ring, params={"temperature": 1.0})
    assert gen20["num_units"] == 20
    assert gen20["num_states"] == 1 << 20
    assert "not listed" in gen20["tpm"]

    with pytest.raises(ValueError, match=r"unknown unit function 'isng'.*'ising'"):
        srv.generate_substrate("isng", weights)
    with pytest.raises(ValueError, match="square matrix"):
        srv.generate_substrate("ising", [[1.0, 0.0]])


@pytest.mark.parametrize(("n_units", "allowed"), [(18, True), (19, False)])
def test_generate_substrate_limits_the_size_of_the_tables(monkeypatch, n_units, allowed):
    from pyphi import substrate_generator

    built = []

    def build(*args, **kwargs):
        built.append(args)
        return pyphi.examples.basic_substrate()

    monkeypatch.setattr(substrate_generator, "build_substrate", build)
    every_connection = np.ones((n_units, n_units)).tolist()
    if allowed:
        srv.generate_substrate("sigmoid", every_connection)
    else:
        with pytest.raises(ValueError, match="9,961,472 entries"):
            srv.generate_substrate("sigmoid", every_connection)
    assert bool(built) == allowed


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_closes_matplotlib_figures_on_errors(basic_handle, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    before = plt.get_fignums()

    def bad_save(self, *_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", bad_save)
    with pytest.raises(OSError, match="disk full"):
        srv.plot(basic_handle, kind="tpm")
    assert plt.get_fignums() == before
