"""Workflow drivers preserve provenance, output schemas and numerical results.

Exercise invalid inputs, skipped tasks, sequential and parallel execution, and
reuse of system analyses in posterior calculations.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import CoverageReport
from pyphi import PhiPosterior
from pyphi import SubstratePosterior
from pyphi import analyze
from pyphi import analyze_trajectory
from pyphi import config
from pyphi import dynamics
from pyphi import estimate_substrate
from pyphi import examples
from pyphi import exceptions
from pyphi import landscape_section
from pyphi import macro
from pyphi import optimize
from pyphi import perturb
from pyphi import phi_posterior
from pyphi import serialize
from pyphi import sweep
from pyphi import weight_axes
from pyphi import weight_axis
from pyphi.conf import presets
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.substrate_generator import ising

FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
STATE = (1, 0, 0)


def _axis_1d():
    return weight_axis([ising.probability] * 3, FIG1A_WEIGHTS, (0, 1), temperature=0.25)


def _axis_2d():
    return weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1), (1, 0)], temperature=0.25
    )


@pytest.fixture(scope="module")
def workflow_results():
    """One computed instance of every workflow driver result type."""
    sub = examples.iit4_2023_fig1a_substrate()
    axis = _axis_1d()
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        analysis = analyze(sub, STATE)
        sw = sweep(sub, states=[STATE, (0, 1, 1)])
        traj = analyze_trajectory(sub, [STATE, (0, 1, 1), STATE])
        sec = landscape_section(axis, STATE, [0.55, 0.7])
        pert = perturb(axis, STATE, 0.7)
        opt = optimize(
            _axis_2d(),
            STATE,
            [(0.2, 1.2), (0.2, 1.2)],
            seed=7,
            popsize=3,
            maxiter=1,
        )
        states = sub.simulate(STATE, timesteps=40, seed=3)
        sub_post = estimate_substrate(states, regime="observational")
        phi_post = phi_posterior(sub_post, STATE, n_samples=3, seed=5)
    return {
        "analysis": analysis,
        "sweep": sw,
        "trajectory": traj,
        "section": sec,
        "perturbation": pert,
        "optimization": opt,
        "coverage": sub_post.coverage,
        "substrate_posterior": sub_post,
        "phi_posterior": phi_post,
    }


# ---- Platform conventions: ToPandasMixin, Provenance, ConfigSnapshot --------


def test_top_level_estimation_exports():
    for name, cls in (
        ("CoverageReport", CoverageReport),
        ("SubstratePosterior", SubstratePosterior),
        ("PhiPosterior", PhiPosterior),
    ):
        assert name in pyphi.__all__
        assert getattr(pyphi, name) is cls


def test_all_workflow_results_inherit_to_pandas_mixin(workflow_results):
    for name, obj in workflow_results.items():
        assert isinstance(obj, ToPandasMixin), name
        df = obj.to_pandas()
        assert isinstance(df, pd.DataFrame), name


def test_all_workflow_results_stamp_provenance_and_render_at_level_4(workflow_results):
    provenance_keys = (
        "analysis",
        "sweep",
        "trajectory",
        "section",
        "perturbation",
        "optimization",
        "substrate_posterior",
        "phi_posterior",
    )
    for key in provenance_keys:
        obj = workflow_results[key]
        assert isinstance(obj.provenance, Provenance), key
        if key != "substrate_posterior":
            assert obj.provenance.wall_time is not None, key
            assert obj.provenance.wall_time >= 0.0, key
        if key != "analysis":
            assert isinstance(obj, HasProvenance), key
        with config.override(repr_verbosity=3):
            assert "Provenance" not in repr(obj), key
        with config.override(repr_verbosity=4):
            card = repr(obj)
            assert "Provenance" in card, key
            assert obj.provenance.pyphi_version in card, key


def test_with_provenance_updates_note_without_affecting_equality():
    sub = examples.iit4_2023_fig1a_substrate()
    axis = _axis_1d()
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        a_sw = sweep(sub, states=[STATE])
        b_sw = sweep(sub, states=[STATE])
        a_tr = analyze_trajectory(sub, [STATE])
        b_tr = analyze_trajectory(sub, [STATE])
        a_sec = landscape_section(axis, STATE, [0.7])
        b_sec = landscape_section(axis, STATE, [0.7])
        a_pert = perturb(axis, STATE, 0.7)
        b_pert = perturb(axis, STATE, 0.7)
        a_opt = optimize(
            _axis_2d(), STATE, [(0.2, 1.2), (0.2, 1.2)], seed=3, popsize=2, maxiter=0
        )
        b_opt = optimize(
            _axis_2d(), STATE, [(0.2, 1.2), (0.2, 1.2)], seed=3, popsize=2, maxiter=0
        )
        post = estimate_substrate(
            sub.simulate(STATE, timesteps=20, seed=1), regime="observational"
        )
        post2 = estimate_substrate(
            sub.simulate(STATE, timesteps=20, seed=1), regime="observational"
        )
        pp1 = phi_posterior(post, STATE, n_samples=2, seed=4)
        pp2 = phi_posterior(post, STATE, n_samples=2, seed=4)
        an1 = analyze(sub, STATE)
        an2 = analyze(sub, STATE)

    pairs = [
        (a_sw, b_sw),
        (a_tr, b_tr),
        (a_sec, b_sec),
        (a_pert, b_pert),
        (a_opt, b_opt),
        (post, post2),
        (pp1, pp2),
        (an1, an2),
    ]
    for first, second in pairs:
        returned = first.with_provenance(note="audit-tag")
        assert returned is first
        assert first.provenance is not None
        assert first.provenance.note == "audit-tag"
        assert first == second
        with config.override(repr_verbosity=4):
            assert "audit-tag" in repr(first)


def test_single_config_workflow_results_record_config_snapshot(workflow_results):
    for key in (
        "trajectory",
        "section",
        "perturbation",
        "optimization",
        "phi_posterior",
    ):
        obj = workflow_results[key]
        assert isinstance(obj.config, ConfigSnapshot), key
        assert obj.config.formalism.iit.version == "IIT_4_0_2026"
    assert workflow_results["optimization"].provenance.seed == 7


@pytest.mark.usefixtures("parquet")
@pytest.mark.parametrize("fmt", ["json", "msgpack"])
@pytest.mark.parametrize(
    "key", ["sweep", "trajectory", "section", "perturbation", "optimization"]
)
def test_workflow_results_round_trip_provenance_and_config(workflow_results, key, fmt):
    obj = workflow_results[key]
    data = serialize.dumps(obj, format=fmt)
    loaded = serialize.loads(data, format=fmt)
    assert loaded == obj
    assert loaded.provenance == obj.provenance
    if key != "sweep":
        assert loaded.config == obj.config


# ---- Precision-faithful Perturbation.switch_distances -----------------------


def test_perturbation_switch_distances_use_recorded_precision():
    """switch_distances uses the recorded computation precision, not the ambient one."""
    with config.override(**presets.iit4_2026, precision=13, progress_bars=False):
        pert = perturb(_axis_1d(), STATE, 0.7)
    ref_distances = pert.switch_distances
    # Under ambient precision=2, the margin 0.003492 would look "zero" (<= 1e-2)
    # if switch_distances read live config instead of pert.config.
    with config.override(precision=2):
        assert pert.switch_distances == ref_distances
        assert pert.switch_distances["cause_state"] > 0.0


# ---- Sweeps & trajectory analysis fixes -------------------------------------


@pytest.mark.usefixtures("parquet")
@pytest.mark.parametrize("compute", ["sia", "ces", None, "distinctions"])
def test_all_skipped_sweep_and_trajectory_preserve_quantity_columns(compute):
    sub = examples.basic_substrate()
    unreachable = (0, 1, 0)
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        sw = sweep(sub, states=[unreachable], compute=compute, on_unreachable="skip")
        tr = analyze_trajectory(
            sub, [unreachable, unreachable], compute=compute, on_unreachable="skip"
        )
    assert sw.df.empty
    assert len(sw.skipped) == 1
    assert len(tr.df) == 2
    assert tr.skipped == (unreachable,)
    if compute == "sia":
        expected = {"phi", "normalized_phi", "is_irreducible", "partition_margin"}
    elif compute in ("ces", None):
        expected = {
            "phi",
            "normalized_phi",
            "big_phi",
            "n_distinctions",
            "sum_phi_d",
            "sum_phi_r",
        }
    else:
        expected = {"n_distinctions", "sum_phi_d", "congruence"}
    assert expected <= set(sw.df.columns)
    assert expected <= set(tr.df.columns)
    # Round-trips cleanly even with empty/all-null frames.
    assert serialize.loads(serialize.dumps(sw)) == sw
    assert serialize.loads(serialize.dumps(tr)) == tr


def _probe_progress_flag(system):
    return config.infrastructure.progress_bars


def test_sweep_parallel_progress_false_silences_workers():
    sub = examples.iit4_2023_fig1a_substrate()
    with config.override(**presets.iit4_2026, progress_bars=True):
        res = sweep(
            sub,
            states=[(1, 0, 0), (0, 1, 1)],
            compute=_probe_progress_flag,
            parallel=True,
            progress=False,
        )
    assert res.results == [False, False]


# ---- Optimization hardening: on_unreachable, bounds/budget/x0, NaN ----------


def test_optimize_on_unreachable_raise_vs_skip():
    sub = examples.basic_substrate()
    with config.override(**presets.iit4_2026, progress_bars=False):
        skipped = optimize(
            lambda _t: sub,
            (0, 1, 1),
            [(0.0, 1.0)],
            seed=1,
            popsize=2,
            maxiter=0,
            on_unreachable="skip",
            parallel=False,
        )
        assert skipped.n_unreachable == skipped.n_evaluations
        with pytest.raises(exceptions.StateUnreachableError):
            optimize(
                lambda _t: sub,
                (0, 1, 1),
                [(0.0, 1.0)],
                seed=1,
                popsize=2,
                maxiter=0,
                on_unreachable="raise",
                parallel=False,
            )
        with pytest.raises(ValueError, match="on_unreachable"):
            optimize(
                lambda _t: sub,
                (0, 1, 1),
                [(0.0, 1.0)],
                seed=1,
                on_unreachable="ignore",
            )


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"bounds": []}, ValueError, "bounds must not be empty"),
        ({"bounds": [(1.0, 0.0)]}, ValueError, "low <= high"),
        ({"bounds": [(0.0, math.inf)]}, ValueError, "low <= high"),
        ({"bounds": [(math.nan, 1.0)]}, ValueError, "low <= high"),
        ({"popsize": 0}, ValueError, "popsize must be at least 1"),
        ({"maxiter": -1}, ValueError, "maxiter must be at least 0"),
        ({"tol": -0.1}, ValueError, "tol must be non-negative"),
        ({"tol": math.nan}, ValueError, "tol must be non-negative"),
        ({"x0": np.array([0.5, 0.5])}, ValueError, "x0 must be a finite 1-D vector"),
        ({"x0": np.array([math.nan])}, ValueError, "x0 must be a finite 1-D vector"),
        ({"seed": True}, TypeError, "seed must be an integer"),
        ({"quantity": 123}, ValueError, "unknown quantity 123"),
    ],
)
def test_optimize_validates_bounds_budgets_and_x0_eagerly(kwargs, error, match):
    axis = _axis_1d()
    bounds = kwargs.pop("bounds", [(0.2, 1.2)])
    base = {"seed": 1, "popsize": 2, "maxiter": 0, "parallel": False, "progress": False}
    base.update(kwargs)
    with pytest.raises(error, match=match):
        optimize(axis, STATE, bounds, **base)


def test_weight_axes_rejects_empty_indices():
    with pytest.raises(ValueError, match="indices must not be empty"):
        weight_axes([ising.probability] * 3, FIG1A_WEIGHTS, [], temperature=0.25)


def test_optimize_handles_nan_callable_objective_cleanly():
    """A callable returning NaN on some candidates must not poison DE selection."""
    axis = _axis_1d()
    counter = {"n": 0}

    def flaky(sia):
        counter["n"] += 1
        return math.nan if counter["n"] % 2 == 1 else float(sia.phi)

    with config.override(**presets.iit4_2026, progress_bars=False):
        res = optimize(
            axis,
            STATE,
            [(0.2, 1.2)],
            seed=2,
            quantity=flaky,
            popsize=3,
            maxiter=1,
            parallel=False,
        )
    assert math.isfinite(res.best_objective)
    assert res.trajectory["objective"].isna().any()
    assert res.best_objective == pytest.approx(res.trajectory["objective"].max())


# ---- States and units are read in the same way everywhere --------------------


@pytest.fixture(scope="module")
def analyses_of_a_state():
    """Functions that analyze a substrate of two units, given a state and the units."""
    substrate = pyphi.Substrate([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]])
    recording = substrate.simulate((1, 0), timesteps=20, seed=0)
    posterior = estimate_substrate(recording, regime="observational")

    def build(theta):
        return substrate

    return {
        "sweep": lambda state, units: sweep(substrate, states=[state], subsets=[units]),
        "landscape_section": lambda state, units: landscape_section(
            build, state, [0.5], subset=units
        ),
        "perturb": lambda state, units: perturb(build, state, 0.5, subset=units),
        "optimize": lambda state, units: optimize(
            build, state, [(0, 1)], seed=0, subset=units, popsize=2, maxiter=0
        ),
        "phi_posterior": lambda state, units: phi_posterior(
            posterior, state, n_samples=1, seed=0, subset=units
        ),
        "simulate": lambda state, _: substrate.simulate(state, timesteps=1, seed=0),
        "settle": lambda state, _: dynamics.settle(substrate, state),
        "most_probable_next_state": lambda state, _: dynamics.most_probable_next_state(
            substrate, state
        ),
    }


@pytest.mark.parametrize(
    "state", [{0: 1, 1: 0}, {0, 1}, iter((1, 0))], ids=["dict", "set", "iterator"]
)
def test_a_state_that_is_not_a_sequence_is_refused(state, analyses_of_a_state):
    """The entries of such a dict are its keys, which are units and not states."""
    for analyze_state in analyses_of_a_state.values():
        with pytest.raises(TypeError, match="a state is a sequence"):
            analyze_state(state, (0, 1))


def test_an_iterator_of_units_is_refused(analyses_of_a_state):
    for name in ("sweep", "landscape_section", "perturb", "optimize", "phi_posterior"):
        with pytest.raises(TypeError, match="expected a list or tuple of unit"):
            analyses_of_a_state[name]((1, 0), iter((0, 1)))


def test_landscape_section_and_perturb_reject_unknown_formalism_eagerly():
    calls = []

    def counting(theta):
        calls.append(theta)
        return _axis_1d()(theta)

    with pytest.raises(ValueError, match=r"formalism|unknown|preset"):
        landscape_section(counting, STATE, [0.5], formalism="NOT_A_FORMALISM")
    with pytest.raises(ValueError, match=r"formalism|unknown|preset"):
        perturb(counting, STATE, 0.5, formalism="NOT_A_FORMALISM")
    assert calls == []


# ---- Estimation optimizations: SIA reuse & binary edge_probability ----------


def test_phi_posterior_reuses_complex_sia_and_matches_direct(monkeypatch):
    """Unscreened phi_posterior reuses maximal_complex's SIA on irreducible
    targets and matches direct System.sia() bit-for-bit across full and
    proper-subset targets."""
    sub = examples.iit4_2023_fig1a_substrate()
    traj = sub.simulate(STATE, timesteps=400, seed=9)
    post = estimate_substrate(traj, regime="observational")

    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        # Count direct System.sia calls during unscreened phi_posterior vs
        # maximal_complex alone.
        from pyphi.system import System

        sia_calls = {"n": 0}
        orig_sia = System.sia

        def counting_sia(self, *args, **kwargs):
            sia_calls["n"] += 1
            return orig_sia(self, *args, **kwargs)

        monkeypatch.setattr(System, "sia", counting_sia)
        pp = phi_posterior(post, STATE, n_samples=4, seed=13)
        total_calls_with_reuse = sia_calls["n"]

        # Verify bit-for-bit parity against fresh direct evaluations of the
        # exact same RNG draw stream.
        rng = np.random.default_rng(13)
        expected_phis = []
        expected_complexes = []
        for _ in range(4):
            draw = post.sample(rng=rng)
            expected_phis.append(float(System(draw, STATE).sia().phi))
            cx = draw.maximal_complex(STATE)
            expected_complexes.append(tuple(int(i) for i in cx.unit_indices))
        np.testing.assert_array_equal(pp.samples, expected_phis)
        assert list(pp.complex_samples) == expected_complexes

        # On a 3-unit fully connected substrate, each draw has 7 subsets in
        # maximal_complex; without reuse each draw would run 1 extra SIA on
        # the whole substrate (so 1 mean + 4*8 = 33 vs 1 mean + 4*7 = 29).
        assert total_calls_with_reuse < 1 + 4 * 8


def test_phi_posterior_screen_reuses_reference_complex_and_matches_full():
    """Screening on a substrate with a proper subcomplex winner computes the
    exact same complex margin (including disjoint candidates) as full
    irreducible_sias."""
    # 4 units: two disconnected 2-unit interacting pairs so the maximal complex
    # is a 2-unit subset and its complement has a disjoint irreducible runner-up!
    w = np.array(
        [
            [0.0, 0.9, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.6],
            [0.0, 0.0, 0.6, 0.0],
        ]
    )
    sub = pyphi.substrate_generator.build_substrate(
        [ising.probability] * 4, w, temperature=0.3
    )
    state = (1, 1, 1, 1)
    # Build an exact-mean tight posterior from sub's TPM in little-endian order.
    pon_le = np.zeros((16, 4))
    for idx in range(16):
        s = tuple((idx >> i) & 1 for i in range(4))
        pon_le[idx] = sub.tpm.row(s)[:, 1]
    tight = 500.0
    post = SubstratePosterior(
        alpha_on=tight * pon_le,
        alpha_off=tight * (1.0 - pon_le),
        regime="perturbational",
        prior=0.5,
        coverage=CoverageReport(counts=np.full(16, 500, dtype=np.int64), n_units=4),
        unit_labels=None,
        provenance=Provenance.capture(),
    )
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        mean = post.mean_substrate()
        all_phis = sorted(
            (float(s.phi) for s in mean.irreducible_sias(state)), reverse=True
        )
        expected_margin = max(0.0, all_phis[0] - all_phis[1])
        pp = phi_posterior(post, state, n_samples=2, seed=0, screen_margin=0.0)
    assert pp.reference_complex in {(0, 1), (2, 3)}
    assert pp.reference_margins is not None
    assert pp.reference_margins["complex"] == pytest.approx(expected_margin, abs=1e-12)


def test_phi_posterior_validates_state_eagerly():
    post = estimate_substrate(
        (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int)),
        regime="perturbational",
    )
    with pytest.raises(ValueError, match="one entry per unit"):
        phi_posterior(post, (0, 1), n_samples=2, seed=0)
    with pytest.raises(ValueError, match="unit 1 has no state 2"):
        phi_posterior(post, (0, 2, 0), n_samples=2, seed=0)


def test_weight_axis_and_weight_axes_interoperate_in_1d():
    """A 1-D weight_axis works directly in optimize(), and a 1-entry
    weight_axes works directly in landscape_section() and perturb()."""
    a1 = _axis_1d()
    a1_vec = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        sec_scalar = landscape_section(a1, STATE, [0.55, 0.7])
        sec_vec = landscape_section(a1_vec, STATE, [0.55, 0.7])
        assert sec_scalar == sec_vec
        pert_scalar = perturb(a1, STATE, 0.7)
        pert_vec = perturb(a1_vec, STATE, 0.7)
        assert pert_scalar == pert_vec
        opt_scalar = optimize(a1, STATE, [(0.2, 1.2)], seed=4, popsize=2, maxiter=0)
        opt_vec = optimize(a1_vec, STATE, [(0.2, 1.2)], seed=4, popsize=2, maxiter=0)
        assert opt_scalar == opt_vec


def test_edge_probability_binary_fast_path_matches_general_tv():
    """The binary fast path matches the general (n_samples, n_states, 2)
    Dirichlet/TV computation bit-for-bit."""
    sub = examples.iit4_2023_fig1a_substrate()
    post = estimate_substrate(
        sub.simulate(STATE, timesteps=200, seed=4), regime="observational"
    )
    fast = post.edge_probability(n_samples=60, seed=19, threshold=0.2)
    # Reference using the exact same rng.beta draw and explicit [1-p, p] stack.
    rng = np.random.default_rng(19)
    n = post.n_units
    p_on = rng.beta(post.alpha_on, post.alpha_off, size=(60, post.n_states, n))
    ref = np.zeros((n, n))
    for b in range(n):
        dists = np.stack([1.0 - p_on[..., b], p_on[..., b]], axis=-1)
        grid = dists.reshape((60, 2, 2, 2, 2))
        for a in range(n):
            along = (slice(None),) * (n - a)
            tv = 0.5 * np.abs(grid[(*along, 0)] - grid[(*along, 1)]).sum(axis=-1)
            ref[a, b] = (tv.reshape(60, -1).max(axis=1) > 0.2).mean()
    np.testing.assert_array_equal(fast, ref)


# ---- Dynamics validation, fast sampling, streaming & parallel mean_dynamics -


def test_settle_and_most_probable_reject_dataframe_and_bad_args():
    labels = pd.Index([(0,), (1,)])
    df = pd.DataFrame([[0.5, 0.5], [0.5, 0.5]], index=labels, columns=labels)
    with pytest.raises(TypeError, match="DataFrame"):
        dynamics.settle(df, (0,))
    with pytest.raises(TypeError, match="DataFrame"):
        dynamics.most_probable_next_state(df, (0,))
    tpm = np.ones((2, 2, 2))
    with pytest.raises(ValueError, match="non-negative"):
        dynamics.settle(tpm, (1, 1), max_steps=-1)


def test_mean_dynamics_edge_cases_and_parallel_parity():
    sub = examples.iit4_2023_fig1a_substrate()
    with config.override(progress_bars=False):
        seq = dynamics.mean_dynamics(
            sub, repetitions=12, timesteps=15, seed=42, parallel=False
        )
        par = dynamics.mean_dynamics(
            sub, repetitions=12, timesteps=15, seed=42, parallel=True
        )
        np.testing.assert_array_equal(par, seq)

        empty = dynamics.mean_dynamics(sub, repetitions=4, timesteps=0, seed=0)
        assert empty.shape == (0, 3)

        with pytest.raises(ValueError, match="repetitions must be at least 1"):
            dynamics.mean_dynamics(sub, repetitions=0, timesteps=5, seed=0)
        with pytest.raises(ValueError, match="parallel=True"):
            dynamics.mean_dynamics(
                sub,
                repetitions=2,
                timesteps=5,
                rng=np.random.default_rng(0),
                parallel=True,
            )
        with pytest.raises(TypeError, match="initial_state"):
            dynamics.mean_dynamics(sub, repetitions=2, initial_state=(0, 0, 0))
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            dynamics.mean_dynamics(sub, repetitions=2, bogus=1)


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


def test_batch_results_are_sequences_of_their_items():
    sub = examples.basic_substrate()
    s0 = (1, 0, 0)
    s1 = sub.simulate(s0, 2, seed=0)[1]
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        traj = pyphi.analyze_trajectory(sub, [s0, s1], parallel=False)
        assert len(traj) == 2
        assert list(traj) == list(traj.results)
        assert traj[0] == traj.results[0]
        assert traj.df.equals(traj.to_pandas())

        sw = pyphi.sweep([sub], states=[s0, s1], parallel=False)
        assert len(sw) == 2
        assert list(sw) == sw.results
        assert sw[0] == sw.results[0]

        sec = pyphi.landscape_section(lambda _theta: sub, s0, [0.0, 0.5], parallel=False)
        assert len(sec) == 2
        assert sec.results is sec.sias
        assert list(sec) == sec.sias
        assert sec[0] == sec.sias[0]

        opt = pyphi.optimize(
            lambda _theta: sub,
            s0,
            [(0.0, 1.0)],
            seed=0,
            popsize=2,
            maxiter=1,
            parallel=False,
        )
        assert opt.df is opt.trajectory
        assert opt.df.equals(opt.to_pandas())

        fig1a = examples.iit4_2023_fig1a_substrate()
        macro_res = macro.complexes(fig1a, [s0, (0, 0, 0)], parallel=False)
        assert len(macro_res) == len(macro_res.complexes) == 3
        assert list(macro_res) == list(macro_res.complexes)
        assert macro_res[0] == macro_res.complexes[0]


def test_scope_forwarding_in_sweep_and_analyze_trajectory():
    sub = examples.basic_substrate()
    s0 = (1, 0, 0)
    scope = pyphi.CESScope.up_to_order(1)
    with config.override(**pyphi.iit4_2026, progress_bars=False):
        ref = pyphi.analyze(sub, s0, compute="ces", scope=scope)
        traj = pyphi.analyze_trajectory(
            sub, [s0], compute="ces", scope=scope, parallel=False
        )
        sw = pyphi.sweep([sub], states=[s0], compute="ces", scope=scope, parallel=False)
        assert traj[0] == ref
        assert sw[0] == ref

        with pytest.raises(ValueError, match="compute='sia'"):
            pyphi.analyze_trajectory(sub, [s0], compute="sia", scope=scope)
        with pytest.raises(ValueError, match="compute='sia'"):
            pyphi.sweep([sub], states=[s0], compute="sia", scope=scope)
        with pytest.raises(TypeError, match="CESScope"):
            pyphi.sweep([sub], states=[s0], compute="ces", scope="bad")


def test_iit3_sweep_with_a_scope():
    sub = examples.basic_substrate()
    s0 = (1, 0, 0)
    scope = pyphi.CESScope.up_to_order(1)
    with config.override(**pyphi.iit3, progress_bars=False):
        ref = pyphi.analyze(sub, s0, compute="ces", scope=scope)
        sw = pyphi.sweep([sub], states=[s0], compute="ces", scope=scope, parallel=False)
        assert sw[0] == ref
