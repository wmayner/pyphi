"""Tests for ergonomics, API consistency, and capability-matrix improvements."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import pyphi
from pyphi import actual
from pyphi import examples
from pyphi import macro
from pyphi.conf import config


def test_proper_marginals_preserve_state_space_and_cache_per_convention():
    sub = pyphi.Substrate(
        np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]),
        state_space=(("off", "on"), ("lo", "hi")),
    )
    sys = pyphi.System(sub, ("off", "hi"))
    assert sys.proper_effect_marginal.state_space == (("off", "on"), ("lo", "hi"))
    assert sys.proper_cause_marginal.state_space == (("off", "on"), ("lo", "hi"))
    with config.override(background_conditioning="CAUSAL_MARGINALIZATION"):
        cm_a = sys.proper_cause_marginal
        assert sys.proper_cause_marginal is cm_a
    with config.override(background_conditioning="CONDITION_CURRENT_STATE"):
        cm_b = sys.proper_cause_marginal
        assert cm_b.state_space == (("off", "on"), ("lo", "hi"))
        assert sys.proper_cause_marginal is cm_b


def test_compute_full_alias_across_entry_points():
    sub = examples.basic_substrate()
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        full = pyphi.analyze(sub, (1, 0, 0), compute="full")
        none = pyphi.analyze(sub, (1, 0, 0), compute=None)
        assert full == none
        sw_full = pyphi.sweep(sub, states=[(1, 0, 0)], compute="full")
        sw_none = pyphi.sweep(sub, states=[(1, 0, 0)], compute=None)
        assert sw_full == sw_none
        tr_full = pyphi.analyze_trajectory(sub, [(1, 0, 0)], compute="full")
        tr_none = pyphi.analyze_trajectory(sub, [(1, 0, 0)], compute=None)
        assert tr_full.to_pandas().equals(tr_none.to_pandas())


def test_to_pandas_returns_defensive_copies():
    sub = examples.basic_substrate()
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        sw = pyphi.sweep(sub, states=[(1, 0, 0)], compute="sia")
        df = sw.to_pandas()
        df["phi"] = -999.0
        assert float(sw.df["phi"].iloc[0]) != -999.0

        w = np.array([[0.0, 1.0], [1.0, 0.0]])
        axis = pyphi.weight_axis("ising", w, (0, 1), temperature=1.0)
        section = pyphi.landscape_section(axis, (0, 0), [0.5, 1.0], progress=False)
        sec_df = section.to_pandas()
        sec_df["phi"] = -999.0
        assert float(section.df["phi"].iloc[0]) != -999.0

        opt = pyphi.optimize(
            pyphi.weight_axes("ising", w, [(0, 1)], temperature=1.0),
            (0, 0),
            [(0.2, 1.0)],
            popsize=2,
            maxiter=1,
            seed=0,
            parallel=False,
            progress=False,
        )
        opt_df = opt.to_pandas()
        opt_df["objective"] = -999.0
        assert float(opt.trajectory["objective"].iloc[0]) != -999.0


def test_weight_axis_is_picklable():
    w = np.array([[0.0, 1.0], [1.0, 0.0]])
    axis = pyphi.weight_axis("ising", w, (0, 1), temperature=1.0)
    restored = pickle.loads(pickle.dumps(axis))
    assert restored(0.75) == axis(0.75)


def test_config_override_accepts_snapshot_directly():
    sub = examples.basic_substrate()
    with config.override(pyphi.iit3, precision=5):
        sia3 = pyphi.analyze(sub, (1, 0, 0), compute="sia")
    assert config.formalism.iit.version == "IIT_4_0_2026"
    with config.override(sia3.config):
        assert config.formalism.iit.version == "IIT_3_0"
        assert config.numerics.precision == 5
    with config.override(sia3.config, precision=7):
        assert config.formalism.iit.version == "IIT_3_0"
        assert config.numerics.precision == 7


def test_transition_coerces_custom_state_labels():
    sub = pyphi.Substrate(
        np.array([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]]),
        state_space=("off", "on"),
        unit_labels=("A", "B"),
    )
    t = actual.Transition(sub, ("on", "off"), ("off", "on"), ("A", "B"), ("A", "B"))
    assert t.before_state == (1, 0)
    assert t.after_state == (0, 1)


def test_macro_ergonomics_bounds_defaults_and_custom_labels(tmp_path):
    with pytest.raises(ValueError, match="apportionment"):
        macro.SearchBounds(max_background=2)
    with pytest.raises(ValueError, match="max_background"):
        macro.SearchBounds(max_background=-1)

    sub = pyphi.Substrate(
        np.array([[0.1, 0.1], [0.2, 0.8], [0.8, 0.2], [0.9, 0.9]]),
        state_space=("off", "on"),
        unit_labels=("A", "B"),
    )
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        # bounds defaults cleanly on intrinsic_units and valid_systems
        iu = macro.intrinsic_units(sub, ("off", "on"))
        assert len(iu.units) >= 2
        vs = macro.valid_systems(sub, ("off", "on"))
        assert len(vs) >= 1
        # Custom state labels work directly in macro.complexes and result.save()
        res = macro.complexes(sub, ("off", "on"))
        path = tmp_path / "macro_complexes.json"
        res.save(path)
        assert macro.ComplexesResult.load(path) == res


def test_serializable_explain_and_filter_on_models(tmp_path):
    sub = examples.basic_substrate()
    with config.override(
        **pyphi.iit4_2026, relation_computation="CONCRETE", progress_bars=False
    ):
        analysis = pyphi.analyze(sub, (1, 0, 0))
        ces_expl = analysis.ces.explain()
        assert ces_expl == analysis.explain()

        d0 = analysis.distinctions[0]
        p_d = tmp_path / "distinction.json"
        d0.save(p_d)
        assert pyphi.load(p_d) == d0

        filtered_rels = analysis.relations.filter(lambda r: len(r) == 1)
        assert all(len(r) == 1 for r in filtered_rels)

        cx = examples.grid3_substrate().maximal_complex((1, 0, 0))
        assert cx
        cx_expl = cx.explain()
        kinds = {f.kind for f in cx_expl.findings}
        assert {"is_maximal", "n_excluded"} <= kinds

    t = actual.Transition(
        examples.actual_causation_substrate(), (1, 0), (1, 0), (0, 1), (0, 1)
    )
    with config.override(**pyphi.iit3):
        acc = actual.account(t)
        causes_only = acc.filter(lambda link: link.direction is pyphi.Direction.CAUSE)
        assert len(causes_only) == len(acc.irreducible_causes)
        if len(acc):
            p_link = tmp_path / "link.json"
            acc[0].save(p_link)
            assert pyphi.load(p_link) == acc[0]
