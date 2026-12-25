"""Result inspection and one analysis per distinct trajectory state."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import analyze
from pyphi import analyze_trajectory
from pyphi import config
from pyphi import examples
from pyphi.exceptions import StateUnreachableError
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


def test_analysis_inspection_keeps_system_and_structure_phi_distinct():
    sub = examples.iit4_2023_fig1a_substrate()
    with IIT_4_CONFIG:
        a = analyze(sub, (1, 0, 0), parallel=False)
        b = analyze(sub, (0, 1, 1), parallel=False)
    assert a.distinctions is a.ces.distinctions
    assert a.relations is a.ces.relations
    findings = {f.kind: f.value for f in a.explain().findings}
    assert findings["big_phi"] == a.big_phi
    assert findings["big_phi"] == pytest.approx(
        findings["sum_phi_d"] + findings["sum_phi_r"]
    )
    diff = a.diff(b)
    assert diff.delta_phi == pytest.approx(b.phi - a.phi)
    structure = next(change for change in diff.changes if change.kind == "big_phi")
    assert (structure.a_value, structure.b_value) == (a.big_phi, b.big_phi)
    with pytest.raises(TypeError, match="another Analysis"):
        a.diff(b.sia)


def test_plot_uses_recorded_science_and_current_display_settings(monkeypatch):
    def capture(system, sia):
        assert sia is analysis.sia or sia is legacy_sia
        return config.snapshot()

    plots = SimpleNamespace(plot_repertoires=capture)
    monkeypatch.setitem(sys.modules, "pyphi.visualize", plots)
    with IIT_4_CONFIG, config.override(precision=10, print_fractions=False):
        analysis = analyze(examples.basic_substrate(), examples.basic_state())
    legacy_sia = replace(analysis.sia, config=None)
    legacy = replace(analysis, sia=legacy_sia, ces=replace(analysis.ces, sia=legacy_sia))
    with IIT_3_CONFIG, config.override(print_fractions=True):
        before = config.snapshot()
        for source in (analysis.sia, analysis, legacy):
            plotted = analysis.system.plot(sia=source)
            assert plotted.formalism == analysis.config.formalism
            assert plotted.numerics == analysis.config.numerics
            assert plotted.infrastructure == before.infrastructure
            assert config.snapshot() == before
        pinned = replace(
            analysis.system, background_conditioning="CONDITION_CURRENT_STATE"
        )
        with pytest.raises(ValueError, match="background_conditioning"):
            pinned.plot(sia=analysis.sia)


def test_plot_conveniences_forward_objects_and_options(monkeypatch):
    from pyphi import visualize as plots

    for name in ("plot_ces", "plot_repertoires", "plot_tpm"):
        monkeypatch.setattr(plots, name, Mock())
    with IIT_4_CONFIG:
        a = analyze(examples.iit4_2023_fig1a_substrate(), (1, 0, 0), parallel=False)
    assert a.plot(view="matrix") is plots.plot_ces.return_value
    plots.plot_ces.assert_called_once_with(a.ces, view="matrix")
    assert a.system.plot(sia=a.sia, width=3) is plots.plot_repertoires.return_value
    plots.plot_repertoires.assert_called_once_with(a.system, a.sia, width=3)
    sub = Substrate(
        marginals=[np.eye(3)[:, None, :], np.eye(2)[None, :, :]],
        state_space=(("lo", "mid", "hi"), (-1, 1)),
    )
    assert sub.plot(cmap="gray") is plots.plot_tpm.return_value
    args, kwargs = plots.plot_tpm.call_args
    np.testing.assert_array_equal(args[0], np.eye(6))
    assert kwargs["cmap"] == "gray"
    assert kwargs["states"][1] == str(("mid", -1))


def test_trajectory_evaluates_each_unique_indexed_state_once():
    sub = Substrate(
        np.full((4, 2), 0.5), state_space=((1, 0), (-1, 1)), unit_labels="AB"
    )
    visited = [(1, -1), (0, 1), (1, -1), (1, -1)] * 2500
    calls = []

    def observe(system):
        assert system.unit_indices == (0,)
        calls.append(system.state)
        return sum(system.state)

    result = analyze_trajectory(
        sub, iter(visited), compute=observe, subset=("A",), parallel=False
    )
    assert calls == [(0, 0), (1, 1)]
    assert dict(result.unique_results) == {(0, 0): 0, (1, 1): 2}
    frame = result.to_pandas()
    assert list(frame.time) == list(range(10_000))
    assert list(frame.state) == [(0, 0), (1, 1), (0, 0), (0, 0)] * 2500
    assert list(frame.value) == [0, 2, 0, 0] * 2500
    assert result.summary().loc["mean", "value"] == 0.5


@pytest.mark.parametrize("compute", ["sia", "ces", None])
def test_trajectory_matches_direct_analysis_for_every_visit(compute):
    sub = examples.iit4_2023_fig1a_substrate()
    path = [(1, 0, 0), (0, 1, 1), (0, 1, 1)]
    with IIT_4_CONFIG:
        result = analyze_trajectory(sub, path, compute=compute, parallel=False)
        direct = [analyze(sub, s, parallel=False) for s in path]
    frame = result.to_pandas()
    assert list(frame.phi) == [a.phi for a in direct]
    if compute != "sia":
        assert list(frame.big_phi) == [a.big_phi for a in direct]
    assert len(result.unique_results) == 2
    first, second, third = result.results
    assert first is result.unique_results[path[0]]
    assert second is third


def test_unreachable_steps_keep_their_time_positions():
    sub = examples.basic_substrate()
    bad, good = (0, 1, 0), (1, 0, 0)
    path = [bad, good, bad]
    with pytest.raises(StateUnreachableError):
        analyze_trajectory(sub, path, parallel=False)
    with IIT_4_CONFIG:
        result = analyze_trajectory(sub, path, on_unreachable="skip", parallel=False)
        frame = result.to_pandas()
        assert (
            result.summary().loc["mean", "phi"] == analyze(sub, good, compute="sia").phi
        )
    assert result.skipped == (bad,)
    assert list(frame.reachable) == [False, True, False]
    assert list(frame.phi.isna()) == [True, False, True]
    assert list(result.unique_results) == [good]
    with IIT_4_CONFIG:
        skipped = analyze_trajectory(
            sub, [bad, bad], on_unreachable="skip", compute="ces"
        )
    assert skipped.to_pandas()[["phi", "big_phi"]].isna().to_numpy().all()
    assert skipped.summary().loc["count", "phi"] == 0


def test_empty_trajectory():
    sub = examples.basic_substrate()
    assert analyze_trajectory(sub, []).to_pandas().empty


@pytest.mark.parametrize(
    "options",
    [{"on_unreachable": "omit"}, {"compute": "unknown"}, {"formalism": "unknown"}],
)
def test_invalid_trajectory_options(options):
    with pytest.raises(ValueError):
        analyze_trajectory(examples.basic_substrate(), [], **options)


def test_grain_analysis_converts_each_observed_state():
    from pyphi.macro import ComplexesResult
    from pyphi.macro import SearchBounds

    tpm = np.array([[0.2], [0.7]])
    labeled, indexed = Substrate(tpm, state_space=(1, 0)), Substrate(tpm)
    cases = [
        ((1,), (0,), SearchBounds(max_depth=0)),
        (labeled.state_from_indices((1,)), (1,), SearchBounds(max_depth=0)),
        (((1,), (0,)), ((0,), (1,)), SearchBounds(max_update_grain=2)),
    ]
    with IIT_4_CONFIG:
        for history, indices, bounds in cases:
            observed = analyze(labeled, history, grains=bounds, parallel=False)
            reference = analyze(indexed, indices, grains=bounds, parallel=False)
            assert isinstance(observed, ComplexesResult)
            assert isinstance(reference, ComplexesResult)
            assert observed.maximal_complex.phi == reference.maximal_complex.phi


def test_parallel_trajectory_preserves_reordered_integer_states():
    import pandas as pd

    sub = Substrate(np.array([[0.2], [0.7]]), state_space=(1, 0))
    path = [(1,), (0,), (1,)]
    with IIT_4_CONFIG:
        sequential = analyze_trajectory(sub, path, parallel=False)
        parallel = analyze_trajectory(sub, path, parallel=True)
    pd.testing.assert_frame_equal(parallel.to_pandas(), sequential.to_pandas())
    assert tuple(sia.current_state for sia in parallel.results) == ((0,), (1,), (0,))
