"""Platform integration, serialization, parallelism, scope, display, and edge-case
tests for the matching package (pyphi.matching)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi.conf import presets
from pyphi.matching import Differentiation
from pyphi.matching import ExactMatchingResult
from pyphi.matching import MatchingAnalysis
from pyphi.matching import MatchingResult
from pyphi.matching import Perception
from pyphi.matching import PerceptualSystem
from pyphi.matching import environment as env
from pyphi.matching import exact_matching
from pyphi.matching import matching
from pyphi.matching import triggering_coefficient
from pyphi.relations import AnalyticalRelations
from pyphi.substrate import Substrate


@pytest.fixture(scope="module")
def matching_bundle():
    """Shared real matching objects over grid3 for platform tests."""
    substrate = examples.grid3_substrate()
    ps = PerceptualSystem(substrate, system_indices=(1, 2), sensory_indices=(0,))
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    with pyphi.config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        perceptions = ps.perceptions(tau=2, tau_clamp=1)
        world = {(0,): 0.75, (1,): 0.25}
        analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)
        sampled = analysis.matching(seed=7, n_trials=6, k=3, subsequence_max=True)
        sampled_full = analysis.matching(seed=7, n_trials=1, k=2, subsequence_max=False)
        exact = analysis.exact_matching(k=3, subsequence_max=True)
        exact_full = analysis.exact_matching(k=3, subsequence_max=False)
        diff = Differentiation(tuple(perceptions.values()))
        tc = triggering_coefficient(ttpm, (1,), (0,), (1,))
    return {
        "ps": ps,
        "ttpm": ttpm,
        "perceptions": perceptions,
        "perception": perceptions[(1,)],
        "world": world,
        "analysis": analysis,
        "sampled": sampled,
        "sampled_full": sampled_full,
        "exact": exact,
        "exact_full": exact_full,
        "diff": diff,
        "tc": tc,
    }


# ---------------------------------------------------------------------------
# 1. Equality, immutability, Displayable cards, and ToPandasMixin
# ---------------------------------------------------------------------------


def test_triggered_tpm_equality_and_readonly_array(matching_bundle):
    ttpm = matching_bundle["ttpm"]
    ps = matching_bundle["ps"]
    again = ps.triggered_tpm(tau=2, tau_clamp=1)
    assert ttpm == again
    assert not ttpm.array.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        ttpm.array[0, 0, 0] = 0.0
    # Perception and Differentiation equality no longer crash on TriggeredTPM array.
    p = matching_bundle["perception"]
    assert p == Perception(ces=p.ces, triggered_tpm=again, stimulus=p.stimulus)
    assert matching_bundle["diff"] == Differentiation(
        tuple(matching_bundle["perceptions"].values())
    )


def test_all_matching_types_are_displayable_with_cards_and_to_pandas(matching_bundle):
    objs = (
        matching_bundle["tc"],
        matching_bundle["ttpm"],
        matching_bundle["perception"],
        matching_bundle["diff"],
        matching_bundle["sampled"],
        matching_bundle["exact"],
        matching_bundle["ps"],
        matching_bundle["analysis"],
    )
    for obj in objs:
        assert repr(obj) == str(obj)
        assert repr(obj).startswith("╭─ ")
        assert obj._repr_html_()
        df = obj.to_pandas()
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1

    # Differentiation supports both by="structure" and by="component".
    comp_df = matching_bundle["diff"].to_pandas(by="component")
    assert set(comp_df.columns) == {"kind", "phi", "max_perception", "n_structures"}
    with pytest.raises(ValueError, match="unknown by"):
        matching_bundle["diff"].to_pandas(by="bogus")

    # ExactMatchingResult full-sequence vs subsequence tables.
    df_full = matching_bundle["exact_full"].to_pandas()
    assert list(df_full.columns) == [
        "k",
        "world_differentiation",
        "noise_differentiation",
        "value",
    ]
    df_sub = matching_bundle["exact"].to_pandas()
    assert list(df_sub.columns) == ["window_length", "gap", "is_winning"]


def test_repr_of_analytical_perception_and_differentiation_does_not_materialize(
    matching_bundle, monkeypatch
):
    def fail(*args, **kwargs):
        raise AssertionError("repr forced analytical relation materialization")

    monkeypatch.setattr(AnalyticalRelations, "materialize", fail)
    p = matching_bundle["perception"]
    fresh_p = Perception(ces=p.ces, triggered_tpm=p.triggered_tpm, stimulus=p.stimulus)
    assert "Perception" in repr(fresh_p)
    assert len(fresh_p.to_pandas()) == len(p.ces.distinctions)

    fresh_d = Differentiation(
        tuple(
            Perception(ces=x.ces, triggered_tpm=x.triggered_tpm, stimulus=x.stimulus)
            for x in matching_bundle["perceptions"].values()
        )
    )
    assert "Differentiation" in repr(fresh_d)
    assert len(fresh_d.to_pandas()) == len(matching_bundle["perceptions"])


# ---------------------------------------------------------------------------
# 2. Provenance, ConfigSnapshot, and Format 3 serialization roundtrips
# ---------------------------------------------------------------------------


def test_results_carry_provenance_and_config_without_breaking_equality(matching_bundle):
    analysis = matching_bundle["analysis"]
    a = analysis.matching(seed=42, n_trials=4, k=3)
    b = analysis.matching(seed=42, n_trials=4, k=3)
    assert a.provenance is not None
    assert a.provenance.seed == 42
    assert a.config is not None
    assert a == b
    assert hash(a) == hash(b)

    e1 = analysis.exact_matching(k=3)
    e2 = analysis.exact_matching(k=3)
    assert e1.provenance is not None
    assert e1.config is not None
    assert e1 == e2
    assert hash(e1) == hash(e2)


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_all_matching_types_roundtrip_save_load(matching_bundle, tmp_path, fmt):
    ext = "json" if fmt == "json" else "msgpack"
    keys = (
        "tc",
        "ttpm",
        "perception",
        "diff",
        "sampled",
        "sampled_full",
        "exact",
        "exact_full",
        "ps",
        "analysis",
    )
    for name in keys:
        obj = matching_bundle[name]
        path = tmp_path / f"{name}.{ext}"
        pyphi.save(obj, path, format=fmt)
        loaded = pyphi.load(path)
        assert type(loaded) is type(obj)
        assert loaded == obj
        if isinstance(obj, (MatchingResult, ExactMatchingResult)):
            assert loaded.provenance == obj.provenance
            assert loaded.config == obj.config


# ---------------------------------------------------------------------------
# 3. Custom state_space, CESScope, parallel parity, convenience entry points
# ---------------------------------------------------------------------------


def test_perceptual_system_handles_custom_state_space_labels():
    """Substrates with non-0/1 state labels (e.g. (-1, 1) or strings) must not
    fail when PerceptualSystem.perceptions unfolds positional triggered states."""
    rng = np.random.default_rng(7)
    sbn = rng.uniform(0.1, 0.9, size=(2, 2, 2, 3))
    sbn[..., 0] = 0.5
    sub = Substrate(sbn, state_space=((-1, 1), ("lo", "hi"), ("off", "on")))
    ps = PerceptualSystem(sub, system_indices=(1, 2), sensory_indices=(0,))
    with pyphi.config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        perceptions = ps.perceptions(tau=1, tau_clamp=1)
        exact = ps.exact_matching({(0,): 0.7, (1,): 0.3}, tau=1, tau_clamp=1, k=2)
    assert set(perceptions) == {(0,), (1,)}
    assert isinstance(exact, ExactMatchingResult)


def test_scope_and_parallel_match_sequential_on_perceptual_system(matching_bundle):
    ps = matching_bundle["ps"]
    world = matching_bundle["world"]
    scope = pyphi.CESScope.up_to_order(1)
    with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
        p_seq = ps.perceptions(tau=2, tau_clamp=1, scope=scope, parallel=False)
        p_par = ps.perceptions(tau=2, tau_clamp=1, scope=scope, parallel=True)
        assert p_seq == p_par
        for p in p_seq.values():
            assert all(len(d.mechanism) <= 1 for d in p.ces.distinctions)

        m_seq = ps.matching(
            world, tau=2, tau_clamp=1, seed=5, n_trials=4, k=3, parallel=False
        )
        m_par = ps.matching(
            world, tau=2, tau_clamp=1, seed=5, n_trials=4, k=3, parallel=True
        )
        assert m_seq == m_par

        m_top = matching(matching_bundle["perceptions"], world, seed=5, n_trials=4, k=3)
        assert isinstance(m_top, MatchingResult)
        e_top = exact_matching(matching_bundle["perceptions"], world, k=3)
        assert isinstance(e_top, ExactMatchingResult)


def test_validate_tau_rejects_bool_and_accepts_numpy_int(matching_bundle):
    ps = matching_bundle["ps"]
    with pytest.raises(TypeError, match="tau must be an integer"):
        ps.triggered_tpm(tau=True, tau_clamp=1)
    ttpm = ps.triggered_tpm(tau=np.int64(2), tau_clamp=np.int32(1))
    assert ttpm == matching_bundle["ttpm"]


# ---------------------------------------------------------------------------
# 4. Numerical overflow & environment edge cases
# ---------------------------------------------------------------------------


def test_relation_class_sums_overflow_emits_no_warning():
    """Overflowing subset counts must fall back cleanly without RuntimeWarning."""
    from pyphi.matching._overlap import relation_class_sums

    n_dist = 1100
    present = np.ones((n_dist, 2), dtype=bool)
    density = np.ones((n_dist, 2), dtype=float)
    triggering = np.full((n_dist, 2), 0.5, dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        total, lower, upper = relation_class_sums(present, density, triggering)
    assert not caught
    assert not math.isfinite(total) or not math.isfinite(upper) or lower >= 0


def test_environment_rejects_empty_and_bad_arguments():
    with pytest.raises(ValueError, match="must not be empty"):
        env.superpose({}, {(0,): 1.0})
    with pytest.raises(ValueError, match="must not be empty"):
        env.mixture([{}])
    with pytest.raises(ValueError, match="must not be empty"):
        env.sample({}, 5, seed=0)
    with pytest.raises(ValueError, match="at least 1"):
        env.noise(0, 0.5)
    with pytest.raises(ValueError, match="at least 0"):
        env.sample({(0,): 1.0}, 5, seed=-1)


# ---------------------------------------------------------------------------
# 5. Visualization hooks (.plot()) across matching result types
# ---------------------------------------------------------------------------


def test_matching_plot_hooks(matching_bundle):
    go = pytest.importorskip("plotly.graph_objects")

    for key in ("perception", "diff", "sampled", "exact", "exact_full"):
        fig = matching_bundle[key].plot()
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    # Empty differentiation renders cleanly.
    empty_fig = Differentiation(()).plot()
    assert isinstance(empty_fig, go.Figure)
    assert empty_fig.layout.annotations
