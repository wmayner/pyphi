"""The server's bounded memory, its guards, and its error messages.

Covers the registries as the tools use them (reuse of identical work,
eviction with a recovery message, ``list_results`` and ``forget``), the
``inspect`` path grammar, the plot tool's size guard and temporary files, and
the messages for the commonest bad arguments.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pyphi

pytest.importorskip("mcp")

import anyio

from pyphi import examples
from pyphi.analysis import AnalysisRequest
from pyphi.mcp import _inspect
from pyphi.mcp import _plot
from pyphi.mcp import _state
from pyphi.mcp import _summaries
from pyphi.mcp import server as srv
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import RunnerUp

pytestmark = pytest.mark.usefixtures("fresh_server_state")

HAS_EMD = importlib.util.find_spec("ot") is not None
HAS_VIZ = importlib.util.find_spec("matplotlib") is not None and (
    importlib.util.find_spec("plotly") is not None
)
needs_viz = pytest.mark.skipif(not HAS_VIZ, reason="plotting needs the visualize extra")

BASIC_STATE = [1, 1, 0]


@pytest.fixture
def count_analyses(monkeypatch):
    """Collect the analyses that the server runs."""
    requests = []
    run = AnalysisRequest.run

    def counted(request, **kwargs):
        requests.append(request)
        return run(request, **kwargs)

    monkeypatch.setattr(AnalysisRequest, "run", counted)
    return requests


# --- Identical work is done once ------------------------------------------


def test_loading_an_example_again_returns_the_same_handle():
    first = srv.load_example("basic")
    again = [srv.load_example("basic") for _ in range(50)]
    assert first["reused"] is False
    assert {out["handle"] for out in again} == {first["handle"]}
    assert all(out["reused"] for out in again)
    assert len(srv.substrates) == 1
    assert srv.load_example("xor")["handle"] != first["handle"]


def test_building_the_same_substrate_again_returns_the_same_handle():
    tpm = [[0, 0], [0, 1], [1, 0], [1, 1]]
    first = srv.build_substrate(tpm, unit_labels=["A", "B"])
    again = srv.build_substrate(tpm, unit_labels=["A", "B"])
    wired = srv.build_substrate(tpm, cm=[[0, 1], [1, 0]], unit_labels=["A", "B"])
    assert (first["reused"], again["reused"], wired["reused"]) == (False, True, True)
    assert again["handle"] == wired["handle"] == first["handle"]
    assert again["unit_labels"] == ["A", "B"]
    # Anything that changes the substrate is a different substrate.
    relabeled = srv.build_substrate(tpm, unit_labels=["X", "Y"])
    unlabeled = srv.build_substrate(tpm)
    changed = srv.build_substrate([[0, 0], [0, 1], [1, 0], [1, 0]], unit_labels="AB")
    handles = {out["handle"] for out in (first, relabeled, unlabeled, changed)}
    assert len(handles) == 4


def test_a_repeated_analysis_is_reused_without_recomputing(basic_handle, count_analyses):
    first = srv.analyze(basic_handle, BASIC_STATE)
    again = [srv.analyze(basic_handle, BASIC_STATE) for _ in range(40)]
    assert first["reused"] is False
    assert all(out["reused"] for out in again)
    assert {out["result_ref"] for out in again} == {first["result_ref"]}
    assert len(count_analyses) == 1
    assert len(srv.results) == 1
    assert again[0]["summary"] == first["summary"]
    assert again[0]["card"] == first["card"]


def test_a_different_analysis_is_not_reused(basic_handle, count_analyses):
    refs = {
        srv.analyze(basic_handle, BASIC_STATE)["result_ref"],
        srv.analyze(basic_handle, [1, 0, 0])["result_ref"],
        srv.analyze(basic_handle, BASIC_STATE, compute="sia")["result_ref"],
        srv.analyze(basic_handle, BASIC_STATE, subset=["B", "C"])["result_ref"],
        srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_4_0_2026")["result_ref"],
        srv.analyze(srv.load_example("xor")["handle"], [0, 0, 0])["result_ref"],
    }
    assert len(refs) == 6
    assert len(count_analyses) == 6
    # The subset is the same analysis however its units are named.
    by_index = srv.analyze(basic_handle, BASIC_STATE, subset=[1, 2])
    assert by_index["reused"] is True
    assert len(count_analyses) == 6


def test_an_analysis_under_another_configuration_is_not_reused(
    basic_handle, count_analyses
):
    """The settings in force are part of what identifies an analysis: a
    result computed under one precision does not answer for another."""
    first = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    with pyphi.config.override(precision=6):
        other = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    assert other["reused"] is False
    assert other["result_ref"] != first["result_ref"]
    # Parallelism never changes a result, so it does not split one.
    sequential = srv.analyze(basic_handle, BASIC_STATE, compute="sia", parallel=False)
    assert sequential["reused"] is True
    assert len(count_analyses) == 2


# --- The registries are bounded, and say how to recover -------------------


def _four_states():
    return [[0, 0], [1, 0], [0, 1], [1, 1]]


@pytest.fixture
def noisy_handle():
    """Two units whose every transition has nonzero probability, so that the
    substrate can be analyzed in each of its four states."""
    tpm = [[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.8, 0.9]]
    return srv.build_substrate(tpm, unit_labels=["A", "B"])["handle"]


def test_an_evicted_result_names_the_call_that_recomputes_it(noisy_handle, monkeypatch):
    monkeypatch.setattr(srv.results, "limit", 3)
    refs = [
        srv.analyze(noisy_handle, state, compute="sia")["result_ref"]
        for state in _four_states()
    ]
    assert len(srv.results) == 3
    with pytest.raises(KeyError) as excinfo:
        srv.inspect(refs[0])
    assert str(excinfo.value) == (
        f"The result {refs[0]} is no longer held: the server keeps the 3 most "
        "recently used results (set PYPHI_MCP_MAX_RESULTS to change that) and "
        "dropped this one to make room. Recompute it with "
        f"analyze(handle='{noisy_handle}', state=[0, 0], compute='sia')."
    )
    # The call it names gives the result back, under a new ref.
    back = srv.analyze(handle=noisy_handle, state=[0, 0], compute="sia")
    assert back["reused"] is False
    assert srv.inspect(back["result_ref"])["type"] == "SystemIrreducibilityAnalysis"
    # The other three are untouched by the lookup that failed.
    for ref in refs[2:]:
        srv.inspect(ref)


def test_the_recovery_call_carries_every_argument_that_was_given(
    basic_handle, monkeypatch
):
    monkeypatch.setattr(srv.results, "limit", 1)
    first = srv.analyze(
        basic_handle, BASIC_STATE, subset=["B", "C"], formalism="iit4_2023"
    )
    srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    with pytest.raises(KeyError) as excinfo:
        srv.plot(first["result_ref"])
    assert (
        f"analyze(handle='{basic_handle}', state=[1, 1, 0], subset=['B', 'C'], "
        "formalism='IIT_4_0_2023')."
    ) in str(excinfo.value)


def test_using_a_result_keeps_it(noisy_handle, monkeypatch):
    monkeypatch.setattr(srv.results, "limit", 2)
    states = _four_states()
    first = srv.analyze(noisy_handle, states[0], compute="sia")["result_ref"]
    second = srv.analyze(noisy_handle, states[1], compute="sia")["result_ref"]
    srv.inspect(first, "phi")  # first is now the more recently used
    srv.analyze(noisy_handle, states[2], compute="sia")
    srv.inspect(first)
    with pytest.raises(KeyError, match="no longer held"):
        srv.inspect(second)


def test_a_ref_that_never_existed_gets_a_short_list_of_recent_refs(noisy_handle):
    with pytest.raises(KeyError) as excinfo:
        srv.inspect("res99")
    assert str(excinfo.value) == (
        "Unknown result_ref 'res99'. Run analyze first. No results are held."
    )
    for compute in ("sia", "distinctions"):
        for state in _four_states():
            srv.analyze(noisy_handle, state, compute=compute)
    with pytest.raises(KeyError) as excinfo:
        srv.inspect("res99")
    message = str(excinfo.value)
    assert "of the 8 held: res8, res7, res6, res5, res4 (" in message
    assert "res3" not in message


def test_the_substrate_of_a_held_result_is_not_evicted(monkeypatch):
    monkeypatch.setattr(srv.substrates, "limit", 1)
    basic = srv.load_example("basic")["handle"]
    ref = srv.analyze(basic, BASIC_STATE, compute="sia")["result_ref"]
    xor = srv.load_example("xor")["handle"]
    # Over the limit, because the result still refers to the first substrate.
    assert srv.substrates.handles() == [xor, basic]
    srv.describe_substrate(basic)
    srv.forget(refs=[ref])
    grid = srv.load_example("grid3")["handle"]
    assert srv.substrates.handles() == [grid]
    with pytest.raises(KeyError) as excinfo:
        srv.describe_substrate(basic)
    assert str(excinfo.value) == (
        f"The substrate {basic} is no longer held: the server keeps the 1 "
        "most recently used substrates (set PYPHI_MCP_MAX_SUBSTRATES to "
        "change that) and dropped this one to make room. Get it back with "
        "load_example(name='basic') (3 units: A, B, C)."
    )
    assert srv.load_example(name="basic")["reused"] is False


def test_an_evicted_built_substrate_says_what_to_pass_again(monkeypatch):
    monkeypatch.setattr(srv.substrates, "limit", 1)
    built = srv.build_substrate([[0, 0], [0, 1], [1, 0], [1, 1]], unit_labels="PQ")
    srv.load_example("basic")
    with pytest.raises(KeyError) as excinfo:
        srv.describe_substrate(built["handle"])
    assert str(excinfo.value).endswith(
        "Get it back with build_substrate with the same arguments (2 units: P, Q)."
    )


def test_the_default_limits_and_their_environment_variables():
    assert _state.DEFAULT_MAX_RESULTS == 64
    assert _state.DEFAULT_MAX_SUBSTRATES == 128
    assert srv.results.variable == "PYPHI_MCP_MAX_RESULTS"
    assert srv.substrates.variable == "PYPHI_MCP_MAX_SUBSTRATES"
    code = "from pyphi.mcp import server as s;print(s.results.limit, s.substrates.limit)"
    env = {
        **os.environ,
        "PYPHI_MCP_MAX_RESULTS": "5",
        "PYPHI_MCP_MAX_SUBSTRATES": "7",
        "PYPHI_WELCOME_OFF": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.stdout.split() == ["5", "7"], done.stderr


def test_list_results_and_forget(basic_handle):
    listed = srv.list_results()
    assert listed["results"] == []
    assert listed["limits"] == {"results": 64, "substrates": 128}
    assert listed["substrates"] == [
        {
            "handle": basic_handle,
            "from": "load_example(name='basic') (3 units: A, B, C)",
        }
    ]
    full = srv.analyze(basic_handle, BASIC_STATE)["result_ref"]
    sia = srv.analyze(basic_handle, BASIC_STATE, compute="sia")["result_ref"]
    listed = srv.list_results()["results"]
    assert [entry["result_ref"] for entry in listed] == [sia, full]
    assert listed[1]["type"] == "Analysis"
    assert listed[1]["from"] == f"analyze(handle='{basic_handle}', state=[1, 1, 0])"
    assert listed[1]["summary"] == (
        "IIT_4_0_2023, φₛ = 0.207519, Φ = 2.05012, 3 distinctions, 4 relations"
    )
    assert listed[0]["summary"] == "IIT_4_0_2023, φₛ = 0.207519"
    # Listing is not use: the order is unchanged by it.
    assert [e["result_ref"] for e in srv.list_results()["results"]] == [sia, full]

    out = srv.forget(refs=[full, "res99"])
    assert out["forgotten"] == [full]
    assert out["not_held"] == ["res99"]
    assert out["remaining"] == {"results": [sia], "substrates": [basic_handle]}
    with pytest.raises(KeyError) as excinfo:
        srv.inspect(full)
    assert str(excinfo.value) == (
        f"The result {full} was dropped with forget. Recompute it with "
        f"analyze(handle='{basic_handle}', state=[1, 1, 0])."
    )
    # A forgotten analysis is computed afresh, not found.
    assert srv.analyze(basic_handle, BASIC_STATE)["reused"] is False

    out = srv.forget(all_results=True)
    assert out["remaining"] == {"results": [], "substrates": [basic_handle]}
    assert srv.forget(refs=[basic_handle])["remaining"]["substrates"] == []
    with pytest.raises(ValueError, match="name the handles to drop"):
        srv.forget()


# --- inspect reads data along a restricted path ---------------------------


@pytest.fixture
def full_ref(basic_handle):
    return srv.analyze(basic_handle, BASIC_STATE)["result_ref"]


@pytest.mark.parametrize(
    "path",
    [
        "__class__",
        "__dict__",
        "__class__.__init__.__globals__",
        "sia.__class__",
        "_compact_repr",
        "sia._applies_requirement",
        "ces._distinctions",
        "CES",
        "ces..distinctions",
        ".ces",
        "ces.",
        "ces.distinctions[0",
        "ces.distinctions[x]",
        "ces.distinctions[0]]",
        "ces.distinctions[1:2]",
        "ces.[0]",
        "ces distinctions",
        "ces.distinctions[0].__class__",
    ],
)
def test_inspect_rejects_paths_outside_the_grammar(full_ref, path):
    """No path reaches a private or special attribute, so none reaches the
    interpreter's own objects through one."""
    with pytest.raises(ValueError) as excinfo:
        srv.inspect(full_ref, path)
    message = str(excinfo.value)
    assert message.startswith(f"cannot read the path {path!r}.")
    assert "'ces.distinctions[0]'" in message


@pytest.mark.parametrize(
    "path",
    ["ces.relations.num_relations", "system.sia", "explain", "ces.distinctions.index"],
)
def test_inspect_does_not_return_methods(full_ref, path):
    with pytest.raises(ValueError) as excinfo:
        srv.inspect(full_ref, path)
    assert str(excinfo.value).startswith(f"'{path}' is a method or another callable")


def test_inspect_explains_an_index_out_of_range(full_ref):
    with pytest.raises(ValueError) as excinfo:
        srv.inspect(full_ref, "ces.distinctions[99]")
    assert str(excinfo.value) == (
        "index 99 is out of range; 'ces.distinctions' has 3 items"
    )
    with pytest.raises(ValueError, match=r"'sia' \(.*\) cannot be indexed by position"):
        srv.inspect(full_ref, "sia[0]")


def test_inspect_suggests_a_close_attribute_name(full_ref):
    with pytest.raises(ValueError) as excinfo:
        srv.inspect(full_ref, "ces.distinction")
    message = str(excinfo.value)
    assert message.startswith(
        "'ces' (CauseEffectStructure) has no attribute 'distinction'."
    )
    assert "'distinctions'" in message
    assert message.endswith("inspect with path='ces' lists its parts.")
    with pytest.raises(ValueError, match="the result has no attribute 'nothing'"):
        srv.inspect(full_ref, "nothing")


def test_inspect_follows_repeated_indices_and_nested_attributes(full_ref):
    first = srv.inspect(full_ref, "ces.distinctions[0]")
    assert first["type"] == "Distinction"
    distinction = _state.get_result(full_ref).ces.distinctions[0]
    mechanism = srv.inspect(full_ref, "ces.distinctions[0].mechanism")
    assert mechanism["value"] == list(distinction.mechanism)
    unit = srv.inspect(full_ref, "ces.distinctions[0].mechanism[0]")
    assert unit["value"] == distinction.mechanism[0]
    last = srv.inspect(full_ref, "ces.distinctions[-1]")
    third = srv.inspect(full_ref, "ces.distinctions[2]")
    assert last["parts"] == third["parts"]
    phi = _state.get_result(full_ref).sia.phi
    assert srv.inspect(full_ref, "sia.phi")["value"] == phi


def test_inspect_shows_the_system_as_the_analysis_treated_it(fresh_server_state):
    """For causes, the versions of IIT differ in how they treat the background."""
    handle = fresh_server_state.load_example("iit4_2023_fig1a")["handle"]
    ref = srv.analyze(handle, [0, 1, 1], subset=["A", "B"], formalism="IIT_3_0")[
        "result_ref"
    ]
    card = srv.inspect(ref, "system")["card"]
    system = _state.get_result(ref).system
    assert card != str(system)
    with pyphi.config.override(**pyphi.iit3):
        assert card == str(system)
    # With C held ON, as in the current state, B turns ON with this probability after
    # both A and B were OFF.
    assert "│ (0, 0)   0.119203   0.0054863" in card


def test_inspect_passes_on_what_an_attribute_says_about_itself(basic_handle):
    """An attribute that exists and declines to give a value explains why;
    that explanation is not replaced by "no attribute"."""
    pytest.importorskip("ot")
    ref = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0")["result_ref"]
    with pytest.raises(ValueError) as excinfo:
        srv.inspect(ref, "ces.big_phi")
    message = str(excinfo.value)
    assert message.startswith("cannot read 'ces.big_phi': ")
    assert "IIT 3.0" in message


@pytest.mark.parametrize(
    "path",
    [
        "system.null_distinction.purview_union",
        "system.effect_marginal[0]",
        "ces.distinctions[0].cause.repertoire[0][0][0][0]",
        f"ces.distinctions[{'9' * 5000}]",
    ],
)
def test_inspect_names_the_path_that_gives_an_error(full_ref, path):
    with pytest.raises(_inspect.PathError, match=r"^cannot read '\w+\."):
        srv.inspect(full_ref, path)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "sia",
        "sia.partition",
        "ces",
        "ces.distinctions",
        "ces.distinctions[0]",
        "ces.distinctions[0].cause",
        "ces.relations",
        "system",
    ],
)
def test_inspect_lists_the_parts_that_it_can_read(full_ref, path):
    reply = srv.inspect(full_ref, path)
    assert reply["card"]
    assert reply["parts"]
    assert len(json.dumps(reply["parts"])) < 5000
    for name, shown in reply["parts"].items():
        part = srv.inspect(full_ref, f"{path}.{name}" if path else name)
        if not isinstance(shown, str):
            assert part["value"] == shown


def test_inspect_names_a_long_part_by_its_type(full_ref):
    assert srv.inspect(full_ref, "sia")["parts"]["config"] == "ConfigSnapshot"
    config = srv.inspect(full_ref, "sia.config")["value"]
    assert config["formalism"]["iit"]["version"] == "IIT_4_0_2023"


def test_inspect_refuses_a_value_that_is_too_long(full_ref, monkeypatch):
    monkeypatch.setattr(_inspect, "_LONGEST_VALUE", 20)
    assert srv.inspect(full_ref, "ces.distinctions[0].mechanism")["value"]
    with pytest.raises(ValueError, match=r"'ces\.distinctions\.phis' is too long"):
        srv.inspect(full_ref, "ces.distinctions.phis")


def test_a_table_that_is_too_long_is_read_by_column(monkeypatch):
    sweep = pyphi.sweep([examples.basic_substrate()], states=[BASIC_STATE])
    ref = srv.results.add(sweep, "a test")
    monkeypatch.setattr(_inspect, "_LONGEST_VALUE", 100)
    with pytest.raises(ValueError, match=r"as in 'df\.substrate'"):
        srv.inspect(ref, "df")
    assert srv.inspect(ref, "df.phi")["value"] == sweep.df["phi"].tolist()


# --- Answers as JSON ------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(3), 3),
        (np.True_, True),
        (np.float64(0.5), 0.5),
        (math.inf, "inf"),
        (np.float64("nan"), "nan"),
        (10**15 - 1, 10**15 - 1),
        (10**15, "~1.00e+15"),
        (np.array([[0.5, 0.5]]), [[0.5, 0.5]]),
        (np.array(0.5), 0.5),
        ({(0, 1): (1, 2)}, {"(0, 1)": [1, 2]}),
        (frozenset({1}), [1]),
        (pyphi.Direction.CAUSE, "CAUSE"),
        (NullResultReason.NO_CAUSE, NullResultReason.NO_CAUSE.description),
        (RunnerUp("P", np.float64(1)), {"partition": "P", "phi": 1.0}),
        (
            pd.DataFrame({"a": [1], "b": [2.5]}),
            {"columns": ["a", "b"], "data": [[1, 2.5]]},
        ),
        (pd.DataFrame({"a": [1], "b": [math.nan]})["b"], ["nan"]),
        (examples.basic_substrate(), "Substrate(ABC, edges=5)"),
    ],
    ids=str,
)
def test_values_as_json(value, expected):
    plain = _summaries.json_value(value)
    if isinstance(value, RunnerUp):
        plain = {key: item for key, item in plain.items() if item is not None}
    assert plain == expected
    assert type(plain) is type(expected)
    assert json.loads(json.dumps(plain, allow_nan=False)) == expected


def test_an_estimate_with_huge_counts_is_short():
    """24 units have about 10^5050444 possible relations. In full, that is a number of
    five million digits."""
    n = 24
    ring = [[float((j - i) % n in (1, 2)) for j in range(n)] for i in range(n)]
    handle = srv.generate_substrate("ising", ring)["handle"]
    (answer,) = anyio.run(srv.mcp.call_tool, "estimate_cost", {"handle": handle})
    assert len(answer.text) < 3000
    estimate = json.loads(answer.text)["estimate"]
    assert estimate["possible_relations"] == "~9.09e+5050444"
    assert estimate["mechanisms"] == 2**24 - 1


# --- The plot tool --------------------------------------------------------


def _independent_substrate(n):
    """``n`` binary units with no inputs, each ON with probability one half."""
    marginals = [np.full((*((1,) * n), 2), 0.5) for _ in range(n)]
    return pyphi.Substrate(marginals=marginals, cm=np.zeros((n, n), dtype=int))


def _register(substrate):
    return srv.substrates.add(substrate, "a test")


@needs_viz
def test_plot_passes_on_the_librarys_limit_for_a_tpm():
    with pytest.raises(ValueError, match="8,192 states"):
        srv.plot(_register(_independent_substrate(13)), kind="tpm")


@needs_viz
def test_plot_tpm_labels_the_states_of_the_substrate(basic_handle, monkeypatch):
    """The substrate goes to ``plot_tpm`` itself, which labels each state
    with the units' own states."""
    from pyphi import visualize

    seen = {}
    real = visualize.plot_tpm

    def spy(tpm, **kwargs):
        seen["tpm"] = tpm
        fig, ax = real(tpm, **kwargs)
        seen["labels"] = [t.get_text() for t in ax.get_xticklabels()]
        return fig, ax

    monkeypatch.setattr(visualize, "plot_tpm", spy)
    srv.plot(basic_handle, kind="tpm")
    assert seen["tpm"] is srv.get_substrate(basic_handle)
    assert seen["labels"] == ["000", "100", "010", "110", "001", "101", "011", "111"]


@needs_viz
def test_plot_repertoires_draws_under_the_results_own_configuration(
    basic_handle, monkeypatch
):
    """The result goes to ``plot_repertoires`` itself, which uses the settings that
    are recorded in it, whatever is in force when the plot is asked for."""
    from pyphi import visualize

    seen = []
    real = visualize.plot_repertoires

    def spy(system, sia, **kwargs):
        seen.append(sia.config.formalism.iit.version)
        return real(system, sia, **kwargs)

    monkeypatch.setattr(visualize, "plot_repertoires", spy)
    ref = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_4_0_2026")["result_ref"]
    assert pyphi.config.formalism.iit.version == "IIT_4_0_2023"
    out = srv.plot(ref, kind="repertoires")
    assert ".png" in out[0]
    assert seen == ["IIT_4_0_2026"]
    assert pyphi.config.formalism.iit.version == "IIT_4_0_2023"


@needs_viz
@pytest.mark.skipif(not HAS_EMD, reason="IIT 3.0 needs the emd extra")
def test_plot_repertoires_refuses_an_iit3_result(basic_handle):
    """Drawn under the IIT 4.0 configuration in force, an IIT 3.0 result
    would show IIT 4.0 repertoires split by a partition found under IIT 3.0."""
    import matplotlib.pyplot as plt

    ref = srv.analyze(basic_handle, BASIC_STATE, formalism="IIT_3_0")["result_ref"]
    before = plt.get_fignums()
    with pytest.raises(NotImplementedError, match="repertoires of IIT 4"):
        srv.plot(ref, kind="repertoires")
    assert plt.get_fignums() == before


@needs_viz
def test_plot_rejects_a_negative_relation_limit(full_ref):
    with pytest.raises(ValueError, match="max_relations must be 0 or more"):
        srv.plot(full_ref, kind="ces", max_relations=-3)


@needs_viz
def test_ces_plots_share_one_copy_of_plotly(full_ref):
    """A self-contained figure carries plotly.js, several megabytes each."""
    paths = []
    for view in ("lattice", "matrix", "hypergraph"):
        out = srv.plot(full_ref, kind="ces", view=view)
        assert "The file is temporary" in out
        assert "copy both files" in out
        paths.append(Path(out.splitlines()[1]))
    folder = paths[0].parent
    assert {path.parent for path in paths} == {folder}
    assert folder.name.startswith(f"pyphi-mcp-{os.getpid()}-")
    assert sorted(p.name for p in folder.iterdir() if p.suffix == ".js") == [
        "plotly.min.js"
    ]
    for path in paths:
        assert path.stat().st_size < 200_000
        assert 'src="plotly.min.js"' in path.read_text()
    assert (folder / "plotly.min.js").stat().st_size > 1_000_000
    total = sum(p.stat().st_size for p in folder.iterdir())
    assert total < 2 * (folder / "plotly.min.js").stat().st_size


@needs_viz
def test_png_plots_go_to_the_same_temporary_folder(basic_handle, full_ref):
    html = Path(srv.plot(full_ref, kind="ces").splitlines()[1])
    message, _image = srv.plot(basic_handle, kind="connectivity")
    assert "a temporary file, removed when the PyPhi server exits" in message
    png = Path(message.split()[3])
    assert png.suffix == ".png"
    assert png.parent == html.parent
    assert png.is_file()


def test_the_plot_folder_is_private_and_removed_at_exit():
    script = """
import os, stat
from pyphi.mcp._plot import plot_folder

folder = plot_folder()
assert plot_folder() == folder
(folder / "plot.html").write_text("")
folder.rename(folder.with_suffix(".moved"))
again = plot_folder()
assert again != folder
print(again.exists(), oct(stat.S_IMODE(again.stat().st_mode)), again)
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "TMPDIR": tempfile.gettempdir()},
        capture_output=True,
        text=True,
        check=True,
    )
    existed, mode, folder = done.stdout.split()
    assert existed == "True"
    assert mode == "0o700" or os.name != "posix"
    assert Path(folder).parent == Path(tempfile.gettempdir())
    assert not Path(folder).exists()


def test_the_plot_folders_of_servers_that_were_killed_are_removed(tmp_path, monkeypatch):
    finished = subprocess.Popen([sys.executable, "-c", ""])
    finished.wait()
    dead, alive = finished.pid, os.getpid()
    now = time.time()
    old = now - 2 * 24 * 60 * 60
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def folder(name, mtime):
        path = tmp_path / name
        path.mkdir()
        (path / "ces-1234.html").write_text("<html>")
        os.utime(path, (mtime, mtime))
        return path

    stale = folder(f"pyphi-mcp-{dead}-abc", old)
    recent = folder(f"pyphi-mcp-{dead}-recent", now - 60)
    running = folder(f"pyphi-mcp-{alive}-abc", old)
    other_name = folder("pyphi-mcp", old)
    unrelated = folder(f"other-{dead}-abc", old)
    elsewhere = folder("elsewhere", old)
    link = tmp_path / f"pyphi-mcp-{dead}-link"
    link.symlink_to(elsewhere, target_is_directory=True)
    plain_file = tmp_path / f"pyphi-mcp-{dead}-file"
    plain_file.write_text("x")
    os.utime(plain_file, (old, old))

    assert _plot.plot_folder().parent == tmp_path
    assert not stale.exists()
    for kept in (recent, running, other_name, unrelated, elsewhere, link, plain_file):
        assert kept.exists(), kept
    assert (elsewhere / "ces-1234.html").is_file()


@pytest.mark.parametrize("method", ["exact", "greedy"])
def test_summary_records_joint_reading_selection(method, basic_handle, monkeypatch):
    out = srv.analyze(basic_handle, BASIC_STATE)
    result = _state.get_result(out["result_ref"])
    monkeypatch.setattr(result.distinctions, "_resolution_method", method)
    for value in (result, result.ces, result.distinctions):
        assert srv.result_summary(value)["reading_selection"] == method


# --- Σφ_r beyond float range ----------------------------------------------


def test_a_sum_beyond_the_largest_float_has_its_logarithm(basic_handle, monkeypatch):
    out = srv.analyze(basic_handle, BASIC_STATE)
    assert "log2_sum_phi_relations" not in out["summary"]
    result = _state.get_result(out["result_ref"])
    relations = type(result.ces.relations)
    monkeypatch.setattr(relations, "sum_phi", lambda _self: math.inf)
    monkeypatch.setattr(relations, "log2_sum_phi", lambda _self: 2048.25)
    assert math.isinf(result.ces.big_phi)
    summary = srv.result_summary(result)
    assert summary["log2_sum_phi_relations"] == 2048.25
    plain = _summaries.json_value(summary)
    assert plain["sum_phi_relations"] == plain["big_phi"] == "inf"
    assert srv.one_line(summary).startswith("IIT_4_0_2023, φₛ = 0.207519, Φ = inf")


def test_one_line_summary_counts_one_item_in_the_singular():
    summary = {"formalism": "IIT_4_0_2026", "num_distinctions": 1, "num_relations": 1}
    assert srv.one_line(summary) == "IIT_4_0_2026, 1 distinction, 1 relation"
    summary = {"num_distinctions_upper_bound": 1, "num_relations": 0}
    assert srv.one_line(summary) == "1 distinction at most, 0 relations"


@pytest.mark.skipif(not HAS_EMD, reason="IIT 3.0 needs the emd extra")
def test_the_one_line_summary_of_iit_3_calls_its_quantity_big_phi(basic_handle):
    summary = srv.analyze(basic_handle, [1, 0, 0], formalism="IIT_3_0")["summary"]
    assert srv.one_line(summary).startswith("IIT_3_0, Φ = 2.3125, ")


def test_log2_sum_phi_agrees_with_the_finite_sum(basic_handle):
    """The quantity the summary falls back on is the logarithm of the one
    it replaces."""
    out = srv.analyze(basic_handle, BASIC_STATE)
    relations = _state.get_result(out["result_ref"]).ces.relations
    assert relations.log2_sum_phi() == pytest.approx(
        math.log2(out["summary"]["sum_phi_relations"])
    )


# --- load_example gives a state to analyze in -----------------------------


def test_load_example_returns_the_examples_state():
    out = srv.load_example("basic")
    system = examples.basic_system()
    assert out["state"] == list(system.state)
    assert "subset" not in out
    analyzed = srv.analyze(out["handle"], out["state"], compute="sia")
    assert analyzed["summary"]["system_phi"] == pytest.approx(float(system.sia().phi))


def test_load_example_names_a_candidate_system_smaller_than_the_substrate():
    out = srv.load_example("iit4_2023_fig7_inactivated")
    system = examples.iit4_2023_fig7_inactivated_system()
    assert len(out["state"]) == out["num_units"] == 5
    assert out["subset"] == [out["unit_labels"][i] for i in system.unit_indices]
    assert len(out["subset"]) == 4
    analyzed = srv.analyze(
        out["handle"], out["state"], subset=out["subset"], compute="sia"
    )
    assert analyzed["summary"]["subset"] == out["subset"]


def test_every_example_state_fits_its_substrate():
    with_state = 0
    for name in srv.list_examples():
        out = srv.load_example(name)
        if out["state"] is None:
            assert name not in examples.EXAMPLES["system"]
            continue
        with_state += 1
        assert len(out["state"]) == out["num_units"], name
        sizes = srv.get_substrate(out["handle"]).factored_tpm.alphabet_sizes
        assert all(0 <= s < k for s, k in zip(out["state"], sizes, strict=True)), name
    assert with_state == len(
        set(examples.EXAMPLES["system"]) & set(examples.EXAMPLES["substrate"])
    )
    assert with_state >= 15


@pytest.mark.parametrize(
    ("given", "current"),
    [
        ("frog_example", "frog"),
        ("fig4", "iit3_2014_fig4"),
        ("fig16_substrate", "iit3_2014_fig16"),
        ("basic_substrate", "basic"),
        ("basic_network", "basic"),
        ("xor_subsystem", "xor"),
        ("actual_causation_substrate", "actual_causation"),
    ],
)
def test_load_example_points_an_earlier_name_to_the_current_one(given, current):
    with pytest.raises(KeyError) as excinfo:
        srv.load_example(given)
    message = str(excinfo.value)
    assert f"Unknown substrate example {given!r}. Known as {current!r}." in message
    assert srv.load_example(current)["num_units"] > 0


def test_load_example_suggests_a_close_name():
    with pytest.raises(KeyError) as excinfo:
        srv.load_example("xorr")
    message = str(excinfo.value)
    assert "Did you mean 'xor'?" in message
    assert "Available: " in message
    with pytest.raises(
        KeyError, match=r"Unknown substrate example 'zzzz'\. Available: "
    ):
        srv.load_example("zzzz")


# --- Messages for the commonest bad arguments -----------------------------


def test_a_ragged_or_empty_tpm_is_named():
    with pytest.raises(ValueError) as excinfo:
        srv.build_substrate([[0, 1], [1]])
    assert str(excinfo.value) == (
        "the TPM must be a rectangular array of numbers: every row needs the "
        "same length, and every entry must be a number"
    )
    with pytest.raises(ValueError, match="rectangular array of numbers"):
        srv.build_substrate([["a", "b"], ["c", "d"]])
    for empty in ([], [[]]):
        with pytest.raises(ValueError, match=r"^the TPM is empty$"):
            srv.build_substrate(empty)
    with pytest.raises(ValueError, match="the connectivity matrix must be a rect"):
        srv.build_substrate([[0, 0], [0, 1], [1, 0], [1, 1]], cm=[[1, 1], [1]])
    assert len(srv.substrates) == 0


def test_campaign_tools_need_an_absolute_directory(basic_handle, tmp_path, monkeypatch):
    """A relative path lands wherever the server was started."""
    monkeypatch.chdir(tmp_path)
    calls = [
        lambda: srv.prepare_campaign(handles=[basic_handle], directory="camp"),
        lambda: srv.prepare_ces_campaign(basic_handle, BASIC_STATE, "camp"),
        lambda: srv.campaign_status("camp"),
        lambda: srv.collect_campaign("camp"),
    ]
    for call in calls:
        with pytest.raises(ValueError) as excinfo:
            call()
        assert "directory must be an absolute path, but got 'camp'" in str(excinfo.value)
    assert list(tmp_path.iterdir()) == []


def test_a_directory_with_no_campaign_is_named(tmp_path):
    for tool in (srv.campaign_status, srv.collect_campaign):
        for directory in (tmp_path, tmp_path / "missing"):
            with pytest.raises(FileNotFoundError) as excinfo:
                tool(str(directory))
            assert f"no campaign manifest found at {directory}" in str(excinfo.value)


def test_a_collected_campaign_records_the_call_that_collects_it(basic_handle, tmp_path):
    directory = tmp_path / "camp"
    srv.prepare_campaign(
        handles=[basic_handle], states=[BASIC_STATE], directory=str(directory)
    )
    # No task has run; a partial collection gathers what there is.
    collected = srv.collect_campaign(str(directory), partial=True)
    listed = srv.list_results()["results"][0]
    assert listed["result_ref"] == collected["result_ref"]
    assert listed["from"] == (
        f"collect_campaign(directory={str(directory)!r}, partial=True)"
    )


def test_the_new_tools_are_registered_and_reject_unknown_arguments():
    tools = {tool.name: tool for tool in srv.mcp._tool_manager.list_tools()}
    assert {"list_results", "forget"} <= set(tools)
    assert tools["forget"].parameters["additionalProperties"] is False
    assert set(tools["forget"].parameters["properties"]) == {"refs", "all_results"}
