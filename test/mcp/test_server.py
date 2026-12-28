"""Tests for the PyPhi MCP server tools.

Drive the tools in-process and assert against known Φ values from the IIT 4.0
paper's basic example, plus the structural behavior of the registry, guardrail,
and reference material.
"""

import asyncio
import importlib.util
import re

import numpy as np
import pytest

import pyphi

pytest.importorskip("mcp")

from pyphi.mcp import content
from pyphi.mcp import server as srv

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


def _dense_tpm(n):
    """Probabilities with which every unit depends on every unit."""
    return [[(1 + sum(s)) / (n + 2)] * n for s in pyphi.utils.all_states(n)]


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
        blocks, _ = await srv.mcp.call_tool("get_iit_reference", {})
        for topic, description in content.topics().items():
            assert f"- {topic}: {description}" in blocks[0].text
            text = content.load(topic)
            (resource,) = await srv.mcp.read_resource(f"pyphi://theory/{topic}")
            assert resource.content == text
            answer, _ = await srv.mcp.call_tool("get_iit_reference", {"topic": topic})
            assert answer[0].text == text

    asyncio.run(read())


def test_load_and_describe_substrate(basic_handle):
    info = srv.describe_substrate(basic_handle)
    assert info["num_units"] == 3
    assert info["unit_labels"] == ["A", "B", "C"]
    assert np.array(info["connectivity_matrix"]).shape == (3, 3)
    assert "little-endian" in info["state_convention"]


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


def test_inspect_distinction(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    detail = srv.inspect(ref, "ces.distinctions[0]")
    assert detail["type"] == "Distinction"
    assert detail["serialized"] is not None


def test_inspect_serializes_sia(basic_handle):
    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    detail = srv.inspect(ref, "sia")
    assert detail["type"] == "SystemIrreducibilityAnalysis"
    assert detail["serialized"] is not None


def test_detail_full_returns_the_complete_analysis(basic_handle):
    out = srv.analyze(basic_handle, BASIC_STATE, detail="full")
    loaded = pyphi.serialize.loads(out["serialized"].encode())
    expected = pyphi.analyze(pyphi.examples.basic_substrate(), BASIC_STATE)
    assert loaded == expected
    assert loaded.sia == expected.sia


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


def test_analyze_guardrail_refuses_large_without_confirmation():
    # An 8-node substrate exceeds the soft threshold for a full analysis; the
    # guard fires before any computation runs.
    handle = srv.build_substrate(_dense_tpm(8))["handle"]
    with pytest.raises(ValueError, match="confirm_large"):
        srv.analyze(handle, [0] * 8, compute="full")


def test_analyze_guard_reports_estimated_counts():
    handle = srv.build_substrate(_dense_tpm(8))["handle"]
    with pytest.raises(ValueError, match="mechanism-partition sweeps"):
        srv.analyze(handle, [0] * 8, compute="full")


def test_count_gate_admits_sparse_system_above_old_node_limit():
    # Eight disconnected units have no candidate purviews at all, so the
    # estimated workload is trivial and the guard admits the analysis
    # without confirmation, where a node-count guard refused at this size.
    tpm = np.zeros((2**8, 8))
    cm = np.zeros((8, 8))
    handle = srv.build_substrate(tpm.tolist(), cm=cm.tolist())["handle"]
    out = srv.analyze(handle, [0] * 8, compute="ces")
    assert "result_ref" in out


def test_estimate_cost_tool(basic_handle):
    out = srv.estimate_cost(basic_handle)
    assert "AnalysisEstimate" in out["card"]
    est = out["estimate"]
    assert est["n_units"] == 3
    assert est["mechanisms"] == 7
    assert est["capped"] is False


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


def test_migration_topic_covers_the_renames():
    doc = content.load("migration")
    # The load-bearing facts an agent needs, guarding against a stub file.
    assert "no deprecation shims" in doc
    for name in ("Substrate", "System", "analyze", "IIT_3_0"):
        assert name in doc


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
        "parallel_partition_evaluation",
        "override",
        "loky",
        "configure_parallel",
    ):
        assert name in doc
    # The master switch engages the default levels; fine-grained levels stay off.
    assert "master switch" in doc
    assert "mechanism_partitions" in doc
    assert "relations" in doc


def test_analyze_parallel_matches_sequential(basic_handle, forced_dispatch):
    # Force the small fixture through workers. The MCP argument must
    # enable parallelism inside the override and restore it on return.
    with forced_dispatch("parallel_distinction_evaluation", via_argument=True):
        result = srv.analyze(basic_handle, BASIC_STATE, parallel=True, workers=2)
        assert pyphi.config.infrastructure.parallel is False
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


def _call_tool(name, arguments):
    import anyio

    return anyio.run(srv.mcp.call_tool, name, arguments)


@pytest.mark.parametrize(
    ("tool", "arguments", "unknown"),
    [
        ("analyze", {"state": [1, 0, 0], "formalsim": "iit3"}, "formalsim"),
        ("analyze", {"state": [1, 0, 0], "subsets": [0, 1]}, "subsets"),
        ("describe_substrate", {"bogus": 1}, "bogus"),
    ],
)
def test_tools_reject_unknown_arguments(basic_handle, tool, arguments, unknown):
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match=unknown):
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
    import anyio

    tools = anyio.run(srv.mcp.list_tools)
    assert tools
    assert all(tool.inputSchema.get("additionalProperties") is False for tool in tools)


def test_a_known_argument_still_reaches_the_tool(basic_handle):
    _, structured = _call_tool(
        "analyze", {"handle": basic_handle, "state": [1, 0, 0], "subset": [0, 1]}
    )
    assert structured["summary"]["subset"] == [0, 1]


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
    _, structured = _call_tool(tool, arguments)
    if tool == "analyze":
        assert structured["summary"]["subset"] == [0, 1]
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

        state = srv.configure_parallel(enable=True, levels=["partitions"], workers=2)
        assert state["parallel"] is True
        assert state["workers"] == 2
        assert state["levels"]["partitions"]["parallel"] is True
        assert state["levels"]["relations"]["parallel"] is False
        # A subsequent read agrees with what was set.
        assert srv.configure_parallel() == state

        state = srv.configure_parallel(reset=True)
        assert state["parallel"] is False
        assert state["workers"] == -1
        for name in (
            "partitions",
            "purviews",
            "distinctions",
            "complexes",
            "macro_systems",
        ):
            assert state["levels"][name]["parallel"] is True
        assert state["levels"]["mechanism_partitions"]["parallel"] is False
        assert state["levels"]["relations"]["parallel"] is False


def test_analyze_parallel_false_overrides_server_config(basic_handle):
    srv.configure_parallel(enable=True)
    result = srv.analyze(basic_handle, BASIC_STATE, compute="sia", parallel=False)
    assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)
    # The per-call setting is scoped; the server configuration persists.
    assert pyphi.config.infrastructure.parallel is True


def test_analyze_guardrail_unchanged_with_parallel():
    # Parallelism divides constants, not exponents: the size guard still fires.
    handle = srv.build_substrate(_dense_tpm(8))["handle"]
    with pytest.raises(ValueError, match="confirm_large"):
        srv.analyze(handle, [0] * 8, compute="full", parallel=True)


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
    with pytest.raises(ValueError, match="Unknown view"):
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


@pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")
def test_plot_ces_does_not_require_matplotlib(basic_handle, monkeypatch):
    ref = srv.analyze(basic_handle, BASIC_STATE, compute="ces")["result_ref"]
    monkeypatch.setattr(
        srv,
        "_require_agg_pyplot",
        lambda: (_ for _ in ()).throw(AssertionError("matplotlib should not be loaded")),
    )
    out = srv.plot(ref, kind="ces")
    assert isinstance(out, str)
    assert ".html" in out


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
    assert srv._get_substrate(out["handle"]).num_states == 9


@pytest.mark.skipif(not HAS_VIZ, reason="the matrix is built by pyphi.visualize")
def test_state_by_state_binary_output_unchanged(basic_handle):
    from pyphi import convert

    substrate = srv._get_substrate(basic_handle)
    on = np.asarray(substrate.tpm.to_joint())[..., 1]
    expected = convert.state_by_unit2state_by_state(
        on.reshape(-1, substrate.size, order="F")
    )
    assert np.allclose(srv._state_by_state(substrate), expected)


@pytest.mark.skipif(not HAS_VIZ, reason="the matrix is built by pyphi.visualize")
def test_state_by_state_kary():
    out = srv.build_substrate(_kary_joint_tpm_lists(), alphabet=[3, 3])
    substrate = srv._get_substrate(out["handle"])
    sbs = srv._state_by_state(substrate)
    assert sbs.shape == (9, 9)
    assert np.allclose(sbs.sum(axis=1), 1.0)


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
            formalisms=["IIT_4_0_2026"],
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
                    substrates_dir=directory / "substrates",
                    outputs_dir=directory / "outputs",
                )
                == 0
            )

        st = srv.campaign_status(directory=str(directory))
        # dataclasses.asdict preserves tuples in-process; check emptiness,
        # not list equality.
        assert not st["status"]["failed"]
        assert not st["status"]["pending"]

        collected = srv.collect_campaign(directory=str(directory))
        assert "result_ref" in collected
        assert collected["rows"] >= 1


class TestCESCampaignTools:
    def test_ces_campaign_roundtrip(self, tmp_path):
        handle = srv.load_example("basic")["handle"]
        directory = tmp_path / "ces-camp"
        prepared = srv.prepare_ces_campaign(
            handle=handle,
            state=[1, 0, 0],
            formalism="IIT_4_0_2026",
            directory=str(directory),
            units_per_job=50.0,
            scope={"mechanisms": {"max_order": 2}},
        )
        assert prepared["status"]["n_tasks"] >= 1

        from pyphi.campaign.runner import run_task

        for task_file in sorted((directory / "tasks").glob("task-*.json.gz")):
            assert (
                run_task(
                    task_file,
                    substrates_dir=directory / "substrates",
                    outputs_dir=directory / "outputs",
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


def test_analyze_distinctions_congruent_false(basic_handle):
    # Explicit congruent=False skips system-level specified-state search,
    # caches separately from congruent=True, and explains why congruence
    # is unresolved rather than claiming the system state tied.
    resolved = srv.analyze(basic_handle, [1, 0, 0], compute="distinctions")
    unfiltered = srv.analyze(
        basic_handle, [1, 0, 0], compute="distinctions", congruent=False
    )
    assert resolved["result_ref"] != unfiltered["result_ref"]
    summary = unfiltered["summary"]
    assert summary["congruence"] == "unresolved"
    assert "congruent=False" in summary["note"]
    assert (
        summary["num_distinctions_upper_bound"]
        >= resolved["summary"]["num_distinctions"]
    )

    with pytest.raises(ValueError, match="congruent=False"):
        srv.analyze(basic_handle, [1, 0, 0], compute="full", congruent=False)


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


def test_guard_charges_a_ces_analysis_the_system_partition_axis(
    basic_handle, monkeypatch
):
    # Under IIT 4.0 a cause-effect structure computes a system irreducibility
    # analysis first, so the guard must weigh that axis for 'ces' too — a
    # sparse substrate can be trivial on the distinction axis and enormous on
    # this one.
    monkeypatch.setattr(srv, "_SIA_PARTITION_LIMIT", 1)
    with pytest.raises(ValueError, match="system partitions"):
        srv.analyze(basic_handle, BASIC_STATE, compute="ces")
    # The refusal points at the analysis that skips that axis.
    with pytest.raises(ValueError, match="compute='distinctions'"):
        srv.analyze(basic_handle, BASIC_STATE, compute="ces")
    # ...which is itself admitted, since it never sweeps a system partition.
    assert "result_ref" in srv.analyze(basic_handle, BASIC_STATE, compute="distinctions")


def test_guard_charges_an_iit3_ces_analysis_the_system_partition_axis(
    basic_handle, monkeypatch
):
    # The IIT 3.0 cause-effect structure embeds its system irreducibility
    # analysis too.
    monkeypatch.setattr(srv, "_SIA_PARTITION_LIMIT", 1)
    with pytest.raises(ValueError, match="system partitions"):
        srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0", compute="ces")


def test_estimate_cost_distinctions_scope(basic_handle):
    est = srv.estimate_cost(basic_handle, compute="distinctions")["estimate"]
    assert est["specified_state_evaluations"] == 16
    assert est["system_partitions"] is None
    assert est["mechanism_partition_sweeps"] > 0


def test_scoped_distinctions_guard_tracks_congruence(monkeypatch, basic_handle):
    request = {"compute": "distinctions", "scope": {"mechanisms": {"explicit": [[0]]}}}
    monkeypatch.setattr(srv, "_SPECIFIED_STATE_LIMIT", 15)
    with pytest.raises(
        ValueError, match=r"16 specified-state evaluations.*congruent=False"
    ):
        srv.analyze(basic_handle, [1, 0, 0], **request)

    estimate = srv.estimate_cost(basic_handle, **request, congruent=False)["estimate"]
    assert estimate["specified_state_evaluations"] is None
    assert estimate["mechanisms"] == 1
    result = srv.analyze(basic_handle, [1, 0, 0], **request, congruent=False)
    assert result["summary"]["congruence"] == "unresolved"


def test_estimate_cost_validates_scope_and_congruence(basic_handle):
    with pytest.raises(ValueError, match="congruent=False"):
        srv.estimate_cost(basic_handle, compute="ces", congruent=False)
    with pytest.raises(ValueError, match="compute='sia'"):
        srv.estimate_cost(
            basic_handle, compute="sia", scope={"mechanisms": {"max_order": 1}}
        )
    assert srv.estimate_cost(basic_handle, compute="sia", scope={}) == srv.estimate_cost(
        basic_handle, compute="sia"
    )


def _estimate(**overrides):
    """An AnalysisEstimate with every axis trivial except those overridden."""
    from pyphi.cost import AnalysisEstimate

    fields = {
        "n_units": 16,
        "state_space_size": 2**16,
        "compute": "ces",
        "system_partitions": 1,
        "specified_state_evaluations": 1,
        "mechanisms": 1,
        "purview_evaluations": 1,
        "mechanism_partition_sweeps": 1,
        "relations_closed_form": True,
        "possible_distinctions": 1,
        "possible_relations": 1,
        "capped": False,
    }
    return AnalysisEstimate(**{**fields, **overrides})


def test_guard_checks_the_specified_state_axis_on_its_own():
    """The axis that dominates a large system's cost is checked in isolation.

    Over sparse connectivity every mechanism-oriented axis can stay modest
    while the specified-state search still sweeps the whole state space, so an
    axis-blind guard admits a run that spends its time in a single call.
    """
    estimate = _estimate(specified_state_evaluations=2 * 2**19)
    with pytest.raises(ValueError, match="1,048,576 specified-state evaluations"):
        srv._refuse_if_large(estimate, "ces", 19)


def test_capped_counting_walk_still_reports_exact_dp_cost(monkeypatch):
    estimate = _estimate(system_solver="dp", capped=True, walk_capped=True)
    monkeypatch.setattr(srv, "_SIA_DP_UNIT_LIMIT", 1)
    with pytest.raises(ValueError, match="system DP work units") as error:
        srv._refuse_if_large(estimate, "sia", 16)
    assert "at least" not in str(error.value)


def test_guard_compares_large_state_spaces_without_float_overflow():
    estimate = _estimate(specified_state_evaluations=2**2049)
    with pytest.raises(
        ValueError, match=r"specified-state evaluations.*congruent=False"
    ):
        srv._refuse_if_large(estimate, "ces", 2048)


def test_guard_admits_a_specified_state_search_within_the_limit():
    # Eighteen units: 524,288 evaluations, at the limit.
    srv._refuse_if_large(_estimate(specified_state_evaluations=2 * 2**18), "ces", 18)


def test_the_specified_state_limit_is_within_those_of_the_repertoires():
    """A looser limit would admit a call that then fails partway through."""
    from pyphi.core._mean_product import MAX_COST
    from pyphi.core.repertoire_algebra import MAX_FORWARD_ARRAY_ENTRIES

    states = srv._SPECIFIED_STATE_LIMIT // 2
    assert states <= MAX_FORWARD_ARRAY_ENTRIES
    # Eq. 31 for the whole system, if every unit depends on every other.
    assert states**2 <= MAX_COST


def test_guard_ignores_the_axis_when_the_formalism_has_no_specified_state():
    srv._refuse_if_large(_estimate(specified_state_evaluations=None), "ces", 16)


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
    assert summary["intrinsic_information"] == 0.0
    assert summary["requirement_binding"] == {
        "term": "differentiation",
        "direction": "EFFECT",
    }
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


def test_substrate_summary_carries_the_tpm_as_rows(basic_handle):
    tpm = srv.describe_substrate(basic_handle)["tpm"]
    assert tpm["form"] == "state-by-unit"
    assert tpm["units"] == ["A", "B", "C"]
    rows = {tuple(r["state"]): r["p_on"] for r in tpm["rows"]}
    assert len(rows) == 8
    # A is the OR of B and C, B copies C, C is the XOR of A and B.
    for (a, b, c), p_on in rows.items():
        assert p_on == [float(b or c), float(c), float(a ^ b)]


def test_multivalued_summary_uses_per_unit_distributions():
    handle = srv.load_example("gomez_p53_mdm2")["handle"]
    tpm = srv.describe_substrate(handle)["tpm"]
    assert tpm["alphabet_sizes"] == [3, 2, 2]
    row = tpm["rows"][0]
    assert "p_next" in row
    assert [len(d) for d in row["p_next"]] == [3, 2, 2]
    assert all(abs(sum(d) - 1.0) < 1e-9 for d in row["p_next"])


def test_large_substrate_summary_omits_the_tpm():
    n = 9  # 512 states, above the limit
    handle = srv.build_substrate(tpm=[[0] * n for _ in range(2**n)])["handle"]
    tpm = srv.describe_substrate(handle)["tpm"]
    assert "rows" not in tpm
    assert "512 states" in tpm["omitted"]


def test_describe_substrate_reports_the_pyphi_version(basic_handle):
    from importlib.metadata import version

    assert srv.describe_substrate(basic_handle)["pyphi_version"] == version("pyphi")


def test_guard_refuses_a_fully_connected_10_unit_substrate_quickly():
    """Closed-form partition counting prices the 10-unit substrate without
    enumerating any partition, so the guard refuses immediately with the
    exact count for intractable axes, while admitting the DP-eligible SIA."""
    import time

    handle = srv.build_substrate(_dense_tpm(10))["handle"]
    start = time.perf_counter()
    # Full CES is still intractable on 10 dense units and refused immediately.
    with pytest.raises(
        ValueError, match="191,188,257,054,762 mechanism-partition sweeps"
    ):
        srv.analyze(handle, [0] * 10, compute="full")
    # Enumerated SIA (non-DP tie resolution) refuses immediately with exact count.
    with (
        pyphi.config.override(**pyphi.iit4_2026, sia_tie_resolution="PHI"),
        pytest.raises(ValueError, match="40,124,922 system partitions"),
    ):
        srv.analyze(handle, [0] * 10, compute="sia")
    # Default DP-eligible IIT 4.0 SIA is admitted and runs quickly.
    res = srv.analyze(handle, [0] * 10, compute="sia")
    assert "result_ref" in res
    assert time.perf_counter() - start < 10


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


def test_inspect_without_a_path_returns_the_summary_and_the_paths(basic_handle):
    import json

    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    out = srv.inspect(ref)
    assert len(json.dumps(out)) < 5000
    assert "serialized" not in out
    assert (
        out["summary"]["system_phi"]
        == srv.analyze(basic_handle, BASIC_STATE)["summary"]["system_phi"]
    )
    assert {"sia", "ces", "ces.relations"} <= set(out["paths"])
    for path in out["paths"]:
        srv.inspect(ref, path)
    for path, count in out["indexed"].items():
        assert count > 0
        srv.inspect(ref, f"{path}[{count - 1}]")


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


def test_an_unknown_detail_is_rejected(basic_handle):
    with pytest.raises(ValueError, match="detail"):
        srv.analyze(basic_handle, BASIC_STATE, detail="bogus")


def test_an_unknown_compute_names_the_tools_vocabulary(basic_handle):
    with pytest.raises(ValueError, match="'full'"):
        srv.analyze(basic_handle, BASIC_STATE, compute="bogus")


def test_default_labels_and_state_convention_follow_the_substrate():
    out = srv.build_substrate(tpm=[[0, 0], [1, 0], [0, 1], [1, 1]])
    assert out["unit_labels"] == ["u0", "u1"]
    convention = srv.describe_substrate(out["handle"])["state_convention"]
    assert "(1, 0) means u0 on, u1 off" in convention


def test_a_kary_alphabet_with_a_two_dimensional_tpm_names_the_joint_form():
    with pytest.raises(ValueError, match="n_units, max_alphabet") as error:
        srv.build_substrate(tpm=np.full((6, 2), 0.5).tolist(), alphabet=[3, 2])
    assert "marginals" not in str(error.value)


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
        units_per_job=1e6,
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


def test_guard_admits_dp_sia_up_to_16_and_refuses_17_while_enumerated_refuses_9():
    """DP-eligible IIT 4.0 SIAs are admitted up to 16 units (gated by DP work
    and specified-state evaluations) and refused at 17; enumerated schemes
    still admit 8 units (510,313 partitions) and refuse 9 (4,419,572)."""
    import pyphi

    # DP-eligible default IIT 4.0: 9 and 16 units are admitted; 17 is refused.
    for n, refused in ((9, False), (16, False), (17, True)):
        t = np.full((2, 2), 0.5)
        substrate = pyphi.Substrate.from_factors(
            [t] * n, [((i - 1) % n,) for i in range(n)]
        )
        with pyphi.config.override(**pyphi.iit4_2026):
            estimate = pyphi.estimate_analysis(substrate, (0,) * n, compute="sia")
        if refused:
            with pytest.raises(ValueError, match=r"DP work|specified-state"):
                srv._refuse_if_large(estimate, "sia", n)
        else:
            assert estimate.system_solver == "dp"
            srv._refuse_if_large(estimate, "sia", n)

    # Non-DP enumerated scheme (e.g. PHI tie strategy disables DP above 8 units):
    # 8 units admitted, 9 units refused on system partitions.
    for n, refused in ((8, False), (9, True)):
        substrate = pyphi.Substrate(np.full((2**n, n), 0.5), cm=np.ones((n, n)))
        with pyphi.config.override(**pyphi.iit4_2026, sia_tie_resolution="PHI"):
            estimate = pyphi.estimate_analysis(substrate, (0,) * n, compute="sia")
        if refused:
            assert estimate.system_solver == "enumerated"
            with pytest.raises(ValueError, match="system partitions"):
                srv._refuse_if_large(estimate, "sia", n)
        else:
            srv._refuse_if_large(estimate, "sia", n)


@pytest.mark.parametrize("route", ["stream", "overflow", "general"])
def test_guard_limits_dp_fallback_before_caching(basic_handle, monkeypatch, route):
    from pyphi.formalism import iit4
    from pyphi.formalism.iit4 import _system_dp
    from pyphi.formalism.iit4 import _system_mip

    # Exercise both fallback paths on a tiny system, even if the guard breaks.
    monkeypatch.setattr(_system_mip, "MAX_TABULATED_UNITS", 1)
    monkeypatch.setattr(_system_dp, "search_rows", lambda *_: None)
    monkeypatch.setattr(srv, "_SIA_PARTITION_LIMIT", 7)
    if route == "overflow":
        monkeypatch.setattr(_system_mip, "_MAX_ROWS_PER_BLOCK", 3)
        monkeypatch.setattr(_system_mip, "MAX_KEPT_ROWS", 0)
    elif route == "general":
        monkeypatch.setattr(iit4, "_make_fast_mip_finder", lambda *_a, **_kw: None)

    def analyze(**kwargs):
        return srv.analyze(basic_handle, BASIC_STATE, compute="sia", **kwargs)

    def no_partitions(*args, **kwargs):
        pytest.fail("materialized the general search before confirmation")
        yield

    with pyphi.config.override(shortcircuit_sia=False):
        with monkeypatch.context() as check:
            check.setattr(iit4, "system_partitions", no_partitions)
            with pytest.raises(ValueError, match=r"fallback.*confirm_large=true"):
                analyze()
        assert not list(srv._results.items())
        result = analyze(confirm_large=True)
        assert result["summary"]["system_phi"] == pytest.approx(BASIC_PHI_S)
        assert analyze()["result_ref"] == result["result_ref"]


def test_guard_admits_upper_bound_factored_and_scoped_past_63u():
    """UPPER_BOUND factored SIA and scoped >63u runs are admitted when tractable
    and refused when elimination or exact bounds exceed soft limits."""
    import pyphi
    from pyphi.scope import CESScope

    n = 70
    p_on = (1 + np.indices((2, 2, 2)).sum(axis=0)) / 5
    t = np.stack([1 - p_on, p_on], axis=-1)
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    ring70 = pyphi.Substrate.from_factors([t] * n, parents)

    # Exact SIA on 70u is refused; UPPER_BOUND factored SIA + scoped CES is admitted.
    with pyphi.config.override(**pyphi.iit4_2026):
        est_exact = pyphi.estimate_analysis(ring70, compute="sia")
    with pytest.raises(ValueError, match=r"specified-state|system partitions"):
        srv._refuse_if_large(est_exact, "sia", n)

    with pyphi.config.override(**pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est_ub = pyphi.estimate_analysis(
            ring70, compute="full", scope=CESScope.up_to_order(2)
        )
    assert est_ub.system_solver == "upper_bound_factored"
    assert est_ub.walk_capped is False
    assert est_ub.purview_evaluations > 0
    srv._refuse_if_large(est_ub, "full", n)

    # Tool-level mip_search parameter routes cleanly through estimate_cost & analyze.
    handle = srv.load_example("basic")["handle"]
    cost_ub = srv.estimate_cost(handle, compute="sia", mip_search="UPPER_BOUND")
    assert cost_ub["estimate"]["system_solver"] == "upper_bound"
    res_ub = srv.analyze(handle, [1, 0, 0], compute="sia", mip_search="UPPER_BOUND")
    assert res_ub["summary"]["system_phi"] >= 0.0
    summary = res_ub["summary"]
    assert summary["partition_score"] >= 0.0
    assert "before the ii(s) requirement" in summary["bound_target"]
    assert summary["specified_state_certified"] is None  # dense search

    partial = srv.analyze(handle, [1, 0, 0], scope={"cause_purviews": {"max_order": 1}})
    assert partial["summary"]["certified_lower_bound"] is False


def test_guard_upper_bound_distinction_axis():
    """UPPER_BOUND admits dense 7u CES (refused under EXACT) and refuses dense 9u."""
    import pyphi

    dense7 = pyphi.Substrate(_dense_tpm(7))
    dense9 = pyphi.Substrate(_dense_tpm(9))
    with pyphi.config.override(**pyphi.iit4_2026):
        est7_exact = pyphi.estimate_analysis(dense7, compute="full")
        with pytest.raises(ValueError, match="mechanism-partition sweeps"):
            srv._refuse_if_large(est7_exact, "full", 7)
    with pyphi.config.override(**pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        est7_ub = pyphi.estimate_analysis(dense7, compute="full")
        srv._refuse_if_large(est7_ub, "full", 7)
        est9_ub = pyphi.estimate_analysis(dense9, compute="full")
        with pytest.raises(ValueError, match="upper-bound distinction work units"):
            srv._refuse_if_large(est9_ub, "full", 9)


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


def test_substrate_summary_and_describe_do_not_overflow_past_63_units():
    """num_states uses arbitrary-precision math.prod so >=63u sparse substrates
    never overflow int64 to negative/zero and never attempt to list 2^N rows."""
    for n in (63, 64, 70):
        factor = [[0.7, 0.3], [0.2, 0.8]]
        parents = [[(i - 1) % n] for i in range(n)]
        built = srv.build_sparse_substrate([factor] * n, parents)
        assert built["num_units"] == n
        assert built["num_states"] == 1 << n
        assert "omitted" in built["tpm"]
        desc = srv.describe_substrate(built["handle"])
        assert desc["num_states"] == 1 << n
        assert "omitted" in desc["tpm"]


def test_vectorized_tpm_rows_matches_factor_at_on_asymmetric_kary():
    """Vectorized _tpm_rows matches per-state _factor_at on heterogeneous k-ary."""
    from pyphi.mcp import _summaries

    rng = np.random.default_rng(123)
    # Two units: alphabet sizes 3 and 2.
    f0 = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 2))
    f1 = rng.dirichlet([1.0, 1.0], size=(3, 2))
    sub = pyphi.Substrate.from_factors([f0, f1], [(0, 1), (0, 1)], alphabet=[3, 2])
    table = _summaries.tpm_rows(sub)
    assert len(table["rows"]) == 6
    for row in table["rows"]:
        state = tuple(row["state"])
        expected = [
            [round(float(x), 6) for x in sub.factored_tpm._factor_at(i, state)]
            for i in range(2)
        ]
        assert row["p_next"] == expected


def test_analyze_reuses_cache_when_default_formalism_passed_explicitly(basic_handle):
    first = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    explicit = srv.analyze(
        basic_handle,
        BASIC_STATE,
        compute="sia",
        formalism=pyphi.config.formalism.iit.version,
    )
    assert explicit["reused"] is True
    assert explicit["result_ref"] == first["result_ref"]


def test_boolean_state_is_rejected_in_analyze_and_prepare_ces_campaign(
    basic_handle, tmp_path
):
    from mcp.server.fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="boolean"):
        _call_tool(
            "analyze",
            {"handle": basic_handle, "state": [True, False, False], "compute": "sia"},
        )
    with pytest.raises(ValueError, match="boolean"):
        srv.analyze(basic_handle, [True, False, False], compute="sia")
    with pytest.raises(ValueError, match="boolean"):
        srv.prepare_ces_campaign(
            basic_handle, [True, False, False], str(tmp_path / "camp")
        )


def test_explain_tool_on_analysis_sia_and_distinction_paths(basic_handle):
    import json

    ref = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    root = srv.explain(ref)
    assert root["path"] == "(root)"
    assert root["type"] == "Analysis"
    assert root["findings"]
    assert root["card"]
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
    import json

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
    assert built["connectivity_matrix"] == [[0, 1], [1, 0]]

    # Identical call returns the same handle.
    again = srv.build_sparse_substrate(factors, parents, unit_labels=["A", "B"])
    assert again["reused"] is True
    assert again["handle"] == built["handle"]

    # Analyze runs cleanly on the sparse handle.
    res = srv.analyze(built["handle"], [0, 0], compute="sia")
    assert res["summary"]["system_phi"] > 0.0

    # Validation errors are clear.
    with pytest.raises(ValueError, match="at least one unit factor"):
        srv.build_sparse_substrate([], [])
    with pytest.raises(ValueError, match="one parent list per unit"):
        srv.build_sparse_substrate(factors, [[1]])
    with pytest.raises(ValueError, match="not booleans"):
        srv.build_sparse_substrate(factors, [[True], [0]])


def test_generate_substrate_ising_sparse_and_validation():
    # 3-unit Ising ring.
    weights = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    gen = srv.generate_substrate(
        "ising", weights, unit_labels=["X", "Y", "Z"], params={"temperature": 1.0}
    )
    assert gen["reused"] is False
    assert gen["num_units"] == 3
    assert gen["unit_labels"] == ["X", "Y", "Z"]
    assert gen["connectivity_matrix"] == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]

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
    assert "omitted" in gen20["tpm"]

    # Unknown mechanism suggests close match; non-square weights raise.
    with pytest.raises(ValueError, match="Did you mean 'ising'"):
        srv.generate_substrate("isng", weights)
    with pytest.raises(ValueError, match="square 2-D matrix"):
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
def test_ces_views_match_library_views():
    from pyphi import visualize
    from pyphi.mcp import _plot

    assert _plot.CES_VIEWS == visualize._VIEWS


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
