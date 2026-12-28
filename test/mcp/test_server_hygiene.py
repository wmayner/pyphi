"""The server's bounded memory, its guards, and its error messages.

Covers the registries as the tools use them (reuse of identical work,
eviction with a recovery message, ``list_results`` and ``forget``), the
``inspect`` path grammar, the plot tool's size guard and temporary files, and
the messages for the commonest bad arguments.
"""

import importlib.util
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import pyphi

pytest.importorskip("mcp")

from pyphi import examples
from pyphi.analysis import AnalysisRequest
from pyphi.mcp import _inspect
from pyphi.mcp import server as srv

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
    assert len(srv._substrates) == 1
    assert srv.load_example("xor")["handle"] != first["handle"]


def test_building_the_same_substrate_again_returns_the_same_handle():
    tpm = [[0, 0], [0, 1], [1, 0], [1, 1]]
    first = srv.build_substrate(tpm, unit_labels=["A", "B"])
    again = srv.build_substrate(tpm, unit_labels=["A", "B"])
    assert (first["reused"], again["reused"]) == (False, True)
    assert again["handle"] == first["handle"]
    assert again["unit_labels"] == ["A", "B"]
    # Anything that changes the substrate is a different substrate.
    relabeled = srv.build_substrate(tpm, unit_labels=["X", "Y"])
    unlabeled = srv.build_substrate(tpm)
    wired = srv.build_substrate(tpm, cm=[[1, 1], [1, 1]], unit_labels=["A", "B"])
    changed = srv.build_substrate([[0, 0], [0, 1], [1, 0], [1, 0]], unit_labels="AB")
    handles = {out["handle"] for out in (first, relabeled, unlabeled, wired, changed)}
    assert len(handles) == 5


def test_a_repeated_analysis_is_reused_without_recomputing(basic_handle, count_analyses):
    first = srv.analyze(basic_handle, BASIC_STATE)
    again = [srv.analyze(basic_handle, BASIC_STATE) for _ in range(40)]
    assert first["reused"] is False
    assert all(out["reused"] for out in again)
    assert {out["result_ref"] for out in again} == {first["result_ref"]}
    assert len(count_analyses) == 1
    assert len(srv._results) == 1
    assert again[0]["summary"] == first["summary"]
    assert again[0]["card"] == first["card"]


def test_a_reused_analysis_still_serializes_on_request(basic_handle):
    summary_only = srv.analyze(basic_handle, BASIC_STATE, compute="ces")
    full = srv.analyze(basic_handle, BASIC_STATE, compute="ces", detail="full")
    assert "serialized" not in summary_only
    assert full["reused"] is True
    assert len(full["serialized"]) > 1000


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


def test_a_summary_handed_out_cannot_corrupt_the_stored_one(basic_handle):
    out = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    out["summary"]["system_phi"] = "tampered"
    again = srv.analyze(basic_handle, BASIC_STATE, compute="sia")
    assert isinstance(again["summary"]["system_phi"], float)
    assert isinstance(srv.inspect(out["result_ref"])["summary"]["system_phi"], float)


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
    monkeypatch.setattr(srv._results, "limit", 3)
    refs = [
        srv.analyze(noisy_handle, state, compute="sia")["result_ref"]
        for state in _four_states()
    ]
    assert len(srv._results) == 3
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
    monkeypatch.setattr(srv._results, "limit", 1)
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
    monkeypatch.setattr(srv._results, "limit", 2)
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
    monkeypatch.setattr(srv._substrates, "limit", 1)
    basic = srv.load_example("basic")["handle"]
    ref = srv.analyze(basic, BASIC_STATE, compute="sia")["result_ref"]
    xor = srv.load_example("xor")["handle"]
    # Over the limit, because the result still refers to the first substrate.
    assert srv._substrates.handles() == [xor, basic]
    srv.describe_substrate(basic)
    srv.forget(refs=[ref])
    grid = srv.load_example("grid3")["handle"]
    assert srv._substrates.handles() == [grid]
    with pytest.raises(KeyError) as excinfo:
        srv.describe_substrate(basic)
    assert str(excinfo.value) == (
        f"The substrate {basic} is no longer held: the server keeps the 1 "
        "most recently used substrates (set PYPHI_MCP_MAX_SUBSTRATES to "
        "change that) and dropped this one to make room. Get it back with "
        "load_example(name='basic')."
    )
    assert srv.load_example(name="basic")["reused"] is False


def test_an_evicted_built_substrate_says_what_to_pass_again(monkeypatch):
    monkeypatch.setattr(srv._substrates, "limit", 1)
    built = srv.build_substrate([[0, 0], [0, 1], [1, 0], [1, 1]], unit_labels="PQ")
    srv.load_example("basic")
    with pytest.raises(KeyError, match="Get it back with build_substrate, passing"):
        srv.describe_substrate(built["handle"])
    with pytest.raises(KeyError, match=r"\(2 units: P, Q\)"):
        srv.describe_substrate(built["handle"])


def test_the_default_limits_and_their_environment_variables():
    assert srv.DEFAULT_MAX_RESULTS == 64
    assert srv.DEFAULT_MAX_SUBSTRATES == 128
    assert srv._results.variable == "PYPHI_MCP_MAX_RESULTS"
    assert srv._substrates.variable == "PYPHI_MCP_MAX_SUBSTRATES"
    code = (
        "from pyphi.mcp import server as s;print(s._results.limit, s._substrates.limit)"
    )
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
            "from": "load_example(name='basic')",
            "num_units": 3,
            "unit_labels": ["A", "B", "C"],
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
    assert "empty path" in message
    with pytest.raises(ValueError, match="the result has no attribute 'nothing'"):
        srv.inspect(full_ref, "nothing")


def test_inspect_follows_repeated_indices_and_nested_attributes(full_ref):
    first = srv.inspect(full_ref, "ces.distinctions[0]")
    assert first["type"] == "Distinction"
    distinction = srv._get_result(full_ref).ces.distinctions[0]
    mechanism = srv.inspect(full_ref, "ces.distinctions[0].mechanism")
    assert mechanism["repr"] == repr(distinction.mechanism)
    unit = srv.inspect(full_ref, "ces.distinctions[0].mechanism[0]")
    assert unit["repr"] == repr(distinction.mechanism[0])
    last = srv.inspect(full_ref, "ces.distinctions[-1]")
    assert last["repr"] == srv.inspect(full_ref, "ces.distinctions[2]")["repr"]
    assert srv.inspect(full_ref, "sia.phi")["repr"] == repr(
        srv._get_result(full_ref).sia.phi
    )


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


def test_inspect_caps_the_repr_as_it_caps_the_serialization(full_ref, monkeypatch):
    whole = srv.inspect(full_ref, "ces")
    assert "repr_truncated" not in whole
    assert "note" not in whole
    assert len(whole["repr"]) > 5
    monkeypatch.setattr(srv, "_INSPECT_MAX_CHARS", 5)
    cut = srv.inspect(full_ref, "ces")
    assert cut["repr"] == whole["repr"][:5]
    assert cut["repr_truncated"] is True
    assert cut["serialized"] is None
    assert f"The repr is {len(whole['repr']):,} characters" in cut["note"]
    assert "the first 5 are returned" in cut["note"]
    assert "The serialization is" in cut["note"]
    root = srv.inspect(full_ref)
    assert len(root["repr"]) == 5
    assert root["repr_truncated"] is True
    assert "paths" in root


def test_inspect_still_lists_and_reads_every_documented_path(full_ref):
    root = srv.inspect(full_ref)
    assert root["paths"] == [
        "sia",
        "sia.cause",
        "sia.effect",
        "sia.partition",
        "ces",
        "ces.relations",
        "relations",
    ]
    assert root["indexed"] == {"ces.distinctions": 3, "distinctions": 3}
    for path in root["paths"]:
        assert srv.inspect(full_ref, path)["path"] == path


# --- The plot tool --------------------------------------------------------


def _independent_substrate(n):
    """``n`` binary units with no inputs, each ON with probability one half."""
    marginals = [np.full((*((1,) * n), 2), 0.5) for _ in range(n)]
    return pyphi.Substrate(marginals=marginals, cm=np.zeros((n, n), dtype=int))


def _register(substrate):
    return srv._register_substrate(substrate, "a test")


@needs_viz
def test_plot_tpm_refuses_a_state_space_too_large_to_draw(monkeypatch):
    """Thirteen binary units are 8,192 states: a 67-million-cell matrix. The
    refusal comes before any of it is built."""
    from pyphi.visualize import connectivity

    def fail(*args, **kwargs):
        pytest.fail("the state-by-state matrix was built")

    monkeypatch.setattr(connectivity, "state_by_state", fail)
    handle = _register(_independent_substrate(13))
    with pytest.raises(ValueError) as excinfo:
        srv.plot(handle, kind="tpm")
    message = str(excinfo.value)
    assert "13-unit substrate has 8,192 states and 67,108,864 cells" in message
    assert "more than the 4,096 states plot(kind='tpm') draws" in message
    with pytest.raises(ValueError, match="8,192 states"):
        srv._state_by_state(srv._get_substrate(handle))


@needs_viz
def test_the_plot_limit_is_the_library_limit():
    from pyphi.visualize.connectivity import MAX_TPM_STATES

    assert srv.TPM_PLOT_MAX_STATES == MAX_TPM_STATES == 4096


def test_describe_substrate_does_not_send_a_large_substrate_to_the_plot():
    listed = srv.describe_substrate(srv.load_example("basic")["handle"])["tpm"]
    assert "rows" in listed
    drawable = srv.describe_substrate(_register(_independent_substrate(9)))["tpm"]
    assert drawable["omitted"].startswith("512 states exceeds the 256-state limit")
    assert "plot(kind='tpm') draws the state-by-state matrix" in drawable["omitted"]
    too_large = srv.describe_substrate(_register(_independent_substrate(13)))["tpm"]
    assert too_large["omitted"].startswith("8,192 states exceeds")
    assert "more than the 4,096 states plot(kind='tpm') draws" in too_large["omitted"]
    assert "plot(kind='tpm') draws the state" not in too_large["omitted"]


@needs_viz
def test_plot_tpm_labels_the_states_of_the_substrate(basic_handle, monkeypatch):
    """The substrate goes to ``plot_tpm`` itself, which labels each state
    with the units' own states."""
    from pyphi import visualize

    seen = {}
    real = visualize.plot_tpm

    def spy(tpm, **kwargs):
        seen["tpm"], seen["kwargs"] = tpm, kwargs
        fig, ax = real(tpm, **kwargs)
        seen["labels"] = [t.get_text() for t in ax.get_xticklabels()]
        return fig, ax

    monkeypatch.setattr(visualize, "plot_tpm", spy)
    srv.plot(basic_handle, kind="tpm")
    assert seen["tpm"] is srv._get_substrate(basic_handle)
    assert seen["kwargs"] == {"max_states": 4096}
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
    with pytest.raises(ValueError) as excinfo:
        srv.plot(ref, kind="repertoires")
    message = str(excinfo.value)
    assert f"{ref} was computed under IIT_3_0" in message
    assert "nothing to draw" in message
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


@needs_viz
def test_the_plot_folder_is_private_and_removed_at_exit(basic_handle):
    message, _ = srv.plot(basic_handle, kind="connectivity")
    folder = Path(message.split()[3]).parent
    if os.name == "posix":
        assert folder.stat().st_mode & 0o077 == 0
    # A forked worker that runs the exit handler leaves the folder alone.
    srv._remove_plot_directory(folder, os.getpid() + 1)
    assert folder.is_dir()
    srv._remove_plot_directory(folder, os.getpid())
    assert not folder.exists()
    # A folder that has gone is made again on the next plot.
    message, _ = srv.plot(basic_handle, kind="connectivity")
    again = Path(message.split()[3])
    assert again.is_file()
    assert again.parent != folder


def test_the_exit_handler_is_registered_with_the_folder(monkeypatch):
    registered = []
    monkeypatch.setattr(srv.atexit, "register", lambda *args: registered.append(args))
    folder = srv._plot_directory()
    assert registered == [(srv._remove_plot_directory, folder, os.getpid())]
    assert srv._plot_directory() == folder
    assert len(registered) == 1


@pytest.mark.skipif(os.name != "posix", reason="process ids are probed on POSIX only")
def test_stale_plot_folders_of_dead_servers_are_removed(tmp_path):
    finished = subprocess.Popen([sys.executable, "-c", ""])
    finished.wait()
    dead, alive = finished.pid, os.getpid()
    now = time.time()
    old = now - 2 * 24 * 60 * 60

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

    removed = srv._remove_stale_plot_directories(tmp_path, now=now)
    assert removed == [stale]
    assert not stale.exists()
    for kept in (recent, running, other_name, unrelated, elsewhere, link, plain_file):
        assert kept.exists(), kept
    assert (elsewhere / "ces-1234.html").is_file()


def test_making_the_plot_folder_clears_stale_ones(monkeypatch):
    seen = []
    monkeypatch.setattr(
        srv, "_remove_stale_plot_directories", lambda root: seen.append(root) or []
    )
    folder = srv._plot_directory()
    srv._plot_directory()
    assert seen == [folder.parent]


@pytest.mark.parametrize("method", ["exact", "greedy"])
def test_summary_records_joint_reading_selection(method, basic_handle, monkeypatch):
    out = srv.analyze(basic_handle, BASIC_STATE)
    result = srv._get_result(out["result_ref"])
    monkeypatch.setattr(result.distinctions, "_resolution_method", method)
    for value in (result, result.ces, result.distinctions):
        assert srv._result_summary(value)["reading_selection"] == method


# --- Σφ_r beyond float range ----------------------------------------------


def test_a_saturated_sum_is_reported_by_its_logarithm(basic_handle, monkeypatch):
    out = srv.analyze(basic_handle, BASIC_STATE)
    assert "log2_sum_phi_relations" not in out["summary"]
    assert "saturated" not in out["summary"]
    result = srv._get_result(out["result_ref"])
    relations = type(result.ces.relations)
    monkeypatch.setattr(relations, "sum_phi", lambda _self: math.inf)
    monkeypatch.setattr(relations, "log2_sum_phi", lambda _self: 2048.25)
    assert math.isinf(result.ces.big_phi)
    summary = srv._result_summary(result)
    assert summary["sum_phi_relations"] == "inf"
    assert summary["big_phi"] == "inf"
    assert summary["log2_sum_phi_relations"] == 2048.25
    assert "sum_phi_relations and big_phi are reported as 'inf'" in summary["saturated"]
    assert "relations.log2_sum_phi()" in summary["saturated"]
    # Nothing infinite is left for the JSON encoder.
    import json

    json.dumps(summary, allow_nan=False)
    assert srv._one_line(summary).startswith("IIT_4_0_2023, φₛ = 0.207519, Φ = inf")


def test_one_line_summary_counts_one_item_in_the_singular():
    summary = {"formalism": "IIT_4_0_2026", "num_distinctions": 1, "num_relations": 1}
    assert srv._one_line(summary) == "IIT_4_0_2026, 1 distinction, 1 relation"
    summary = {"num_distinctions_upper_bound": 1, "num_relations": 0}
    assert srv._one_line(summary) == "1 distinction at most, 0 relations"


def test_log2_sum_phi_agrees_with_the_finite_sum(basic_handle):
    """The quantity the summary falls back on is the logarithm of the one
    it replaces."""
    out = srv.analyze(basic_handle, BASIC_STATE)
    relations = srv._get_result(out["result_ref"]).ces.relations
    assert relations.log2_sum_phi() == pytest.approx(
        math.log2(out["summary"]["sum_phi_relations"])
    )


# --- load_example gives a state to analyze in -----------------------------


def test_load_example_returns_the_examples_state():
    out = srv.load_example("basic")
    system = examples.basic_system()
    assert out["state"] == list(system.state)
    assert "subset" not in out
    assert out["state_note"] == (
        "The state of pyphi.examples.basic_system(), in unit order. Pass it "
        "to analyze as 'state'."
    )
    analyzed = srv.analyze(out["handle"], out["state"], compute="sia")
    assert analyzed["summary"]["system_phi"] == pytest.approx(float(system.sia().phi))


def test_load_example_names_a_candidate_system_smaller_than_the_substrate():
    out = srv.load_example("iit4_2023_fig7_inactivated")
    system = examples.iit4_2023_fig7_inactivated_system()
    assert len(out["state"]) == out["num_units"] == 5
    assert out["subset"] == [out["unit_labels"][i] for i in system.unit_indices]
    assert len(out["subset"]) == 4
    assert "'subset' is its candidate system" in out["state_note"]
    analyzed = srv.analyze(
        out["handle"], out["state"], subset=out["subset"], compute="sia"
    )
    assert analyzed["summary"]["subset"] == out["subset"]


def test_load_example_says_when_an_example_defines_no_state():
    out = srv.load_example("frog")
    assert out["state"] is None
    assert "subset" not in out
    assert "defines no state" in out["state_note"]


def test_every_example_state_fits_its_substrate():
    with_state = 0
    for name in srv.list_examples():
        out = srv.load_example(name)
        if out["state"] is None:
            assert name not in examples.EXAMPLES["system"]
            continue
        with_state += 1
        assert len(out["state"]) == out["num_units"], name
        sizes = srv._get_substrate(out["handle"]).factored_tpm.alphabet_sizes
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
    assert f"Unknown example {given!r}. load_example knows it as {current!r}." in message
    assert srv.load_example(current)["num_units"] > 0


def test_load_example_suggests_a_close_name():
    with pytest.raises(KeyError) as excinfo:
        srv.load_example("xorr")
    message = str(excinfo.value)
    assert "Did you mean 'xor'?" in message
    assert "Available: " in message
    with pytest.raises(KeyError, match=r"Unknown example 'zzzz'\. Available: "):
        srv.load_example("zzzz")


# --- Messages for the commonest bad arguments -----------------------------


def test_an_empty_subset_is_named(basic_handle):
    for tool in (srv.analyze, srv.estimate_cost):
        args = (basic_handle, BASIC_STATE) if tool is srv.analyze else (basic_handle,)
        with pytest.raises(ValueError, match="subset must name at least one unit"):
            tool(*args, subset=[])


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
    assert len(srv._substrates) == 0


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
            assert str(excinfo.value) == (
                f"no campaign found in {directory}; create one with "
                "prepare_campaign or prepare_ces_campaign"
            )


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


def test_the_guard_points_to_the_campaign_tools():
    n = 17
    t = np.full((2, 2), 0.5)
    substrate = pyphi.Substrate.from_factors([t] * n, [((i - 1) % n,) for i in range(n)])
    with pyphi.config.override(**pyphi.iit4_2026):
        estimate = pyphi.estimate_analysis(substrate, (0,) * n, compute="sia")
    with pytest.raises(ValueError) as excinfo:
        srv._refuse_if_large(estimate, "sia", n)
    message = str(excinfo.value)
    assert "outlive the tool call" in message
    assert "confirm_large=true" in message
    assert "prepare_ces_campaign or prepare_campaign" in message


def test_the_new_tools_are_registered_and_reject_unknown_arguments():
    tools = {tool.name: tool for tool in srv.mcp._tool_manager.list_tools()}
    assert {"list_results", "forget"} <= set(tools)
    assert tools["forget"].parameters["additionalProperties"] is False
    assert set(tools["forget"].parameters["properties"]) == {"refs", "all_results"}


@pytest.mark.parametrize("formalism,n", [("iit4_2026", 5), ("iit3", 10)])
@pytest.mark.parametrize("scoped", [False, True])
def test_guard_charges_unrestricted_work_before_starting_it(
    monkeypatch, formalism, n, scoped
):
    from pyphi.formalism import _distinctions
    from pyphi.formalism import iit3

    bit = np.bitwise_count(np.arange(2**n)) % 2
    sub = pyphi.Substrate(np.broadcast_to((0.1 + 0.8 * bit)[:, None], (2**n, n)))
    handle = _register(sub)

    def stop(*args, **kwargs):
        pytest.fail("admitted an oversized unrestricted sweep")

    monkeypatch.setattr(_distinctions, "compute_distinctions", stop)
    monkeypatch.setattr(iit3, "_compute_distinctions", stop)
    # More than the mechanisms of one unit need, and less than all of them.
    monkeypatch.setattr(srv, "_CES_UNIT_LIMIT", 50_000)
    with pyphi.config.override(**getattr(pyphi, formalism), parallel=False):
        request = (
            {"compute": "ces", "scope": {"mechanisms": {"max_order": 1}}}
            if scoped
            else {"compute": "sia"}
        )
        expected = (
            "per-cut concept" if formalism == "iit3" else "unrestricted Composition"
        )
        with pytest.raises(ValueError, match=expected):
            srv.analyze(handle, [0] * n, parallel=False, **request)


def test_state_pair_limit_precedes_mip_and_does_not_cache_partial_results(monkeypatch):
    from pyphi.exceptions import WorkLimitExceeded
    from test.formalism.test_state_tie_escalation import _noisy_xor_substrate

    sub = _noisy_xor_substrate()
    handle = _register(sub)
    with pyphi.config.override(**pyphi.iit4_2026):
        est = pyphi.estimate_analysis(sub, compute="sia")
        monkeypatch.setattr(srv, "_SIA_UNIT_LIMIT", est.system_partition_units)
        with pytest.raises(WorkLimitExceeded, match="specified-state pairs") as failure:
            srv.analyze(handle, [0] * 3, compute="sia", parallel=False)
        assert (failure.value.required, failure.value.limit) == (2, 1)
        result = srv.analyze(
            handle, [0] * 3, compute="sia", parallel=False, confirm_large=True
        )
        assert not result["reused"]


def test_scoped_and_unrestricted_sweeps_share_the_allowance(monkeypatch):
    from test.formalism.test_state_tie_escalation import _noisy_xor_substrate

    sub = _noisy_xor_substrate()
    handle = _register(sub)
    with pyphi.config.override(**pyphi.iit4_2026):
        estimate = pyphi.estimate_analysis(sub, compute="ces")
        monkeypatch.setattr(srv, "_CES_UNIT_LIMIT", estimate.distinction_units)
        with pytest.raises(ValueError, match="unrestricted Composition"):
            srv.analyze(
                handle,
                [0] * 3,
                compute="ces",
                parallel=False,
                scope={"mechanisms": {"max_order": 1}},
            )
        # An unrestricted CES consumes the captured sweep, so it fits.
        assert not srv.analyze(handle, [0] * 3, compute="ces", parallel=False)["reused"]


def test_concrete_relation_limit_before_expansion(monkeypatch):
    from pyphi import relations
    from pyphi.exceptions import WorkLimitExceeded
    from pyphi.mcp import _guard

    def no_expansion(*args, **kwargs):
        pytest.fail("expanded an over-budget concrete relation set")

    monkeypatch.setattr(_guard, "RELATION_LIMIT", 0)
    monkeypatch.setattr(relations, "all_relations", no_expansion)
    handle = _register(pyphi.examples.iit4_2023_fig1a_substrate())
    with (
        pyphi.config.override(**pyphi.iit4_2026, relation_computation="CONCRETE"),
        pytest.raises(WorkLimitExceeded, match="concrete relations"),
    ):
        srv.analyze(handle, [0, 1, 1], compute="ces", parallel=False)
