"""Tests for substrate estimation from data and the epistemic-uncertainty layer."""

import math
import warnings

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.estimate import CoverageReport
from pyphi.estimate import PhiPosterior
from pyphi.estimate import SubstratePosterior
from pyphi.estimate import estimate_substrate
from pyphi.estimate import phi_posterior
from pyphi.warnings import PyPhiWarning
from test.conftest import IIT_4_CONFIG

FORMALISMS = ["IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026"]


@pytest.fixture(autouse=True)
def _quiet():
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        yield


def _ground_truth_pon(substrate):
    """State-by-node P(unit = ON | current state), little-endian row order."""
    import itertools

    ft = substrate.factored_tpm
    n = ft.n_nodes
    pon = np.zeros((2**n, n))
    for state in itertools.product((0, 1), repeat=n):
        row = sum(bit << i for i, bit in enumerate(state))
        for i in range(n):
            factor = ft.factor(i)
            idx = (
                *(state[j] if factor.shape[j] > 1 else 0 for j in range(n)),
                1,
            )
            pon[row, i] = factor[idx]
    return pon


def _exhaustive_transitions(substrate, repeats=1):
    """Deterministic (current, next) pairs covering every state ``repeats`` times."""
    import itertools

    pon = _ground_truth_pon(substrate)
    n = pon.shape[1]
    current = []
    for state in itertools.product((0, 1), repeat=n):
        row = sum(bit << i for i, bit in enumerate(state))
        current.extend(
            (state, tuple((pon[row] > 0.5).astype(int))) for _ in range(repeats)
        )
    cur, nxt = zip(*current, strict=True)
    return np.array(cur), np.array(nxt)


def test_regime_is_required():
    data = (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int))
    with pytest.raises(TypeError):
        estimate_substrate(data)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="regime"):
        estimate_substrate(data, regime="empirical")


def test_binary_only():
    data = (np.full((2, 3), 2), np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError, match="binary"):
        estimate_substrate(data, regime="perturbational")


def test_counts_model_only():
    data = (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int))
    with pytest.raises(NotImplementedError):
        estimate_substrate(data, regime="perturbational", model="glm")


def test_estimate_substrate_rejects_nan_prior():
    data = (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError, match="prior"):
        estimate_substrate(data, regime="perturbational", prior=float("nan"))


def test_posterior_mean_recovers_asymmetric_ground_truth():
    """With exact deterministic transitions and a vanishing prior, the
    posterior concentrates on the true asymmetric TPM (this is also the
    endianness/axis-order guard: OR/AND/XOR has no symmetry to hide a
    reversed axis)."""
    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate, repeats=50)
    posterior = estimate_substrate(data, regime="perturbational", prior=1e-6)
    mean = posterior.alpha_on / (posterior.alpha_on + posterior.alpha_off)
    np.testing.assert_allclose(mean, _ground_truth_pon(substrate), atol=1e-4)


def test_sample_returns_working_substrate_and_phi_converges():
    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate, repeats=200)
    posterior = estimate_substrate(data, regime="perturbational", prior=0.05)
    sampled = posterior.sample(seed=7)
    assert isinstance(sampled, type(substrate))
    sia = pyphi.analyze(sampled, (1, 0, 0), compute="sia")
    assert float(sia.phi) == pytest.approx(0.415037, abs=0.05)


def test_sample_seed_discipline():
    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate)
    posterior = estimate_substrate(data, regime="perturbational")
    with pytest.raises(TypeError, match="seed"):
        posterior.sample()
    with pytest.raises(TypeError, match="seed"):
        posterior.sample(seed=1, rng=np.random.default_rng(1))
    a = posterior.sample(seed=3)
    b = posterior.sample(seed=3)
    np.testing.assert_array_equal(
        np.asarray(a.factored_tpm.factor(0)), np.asarray(b.factored_tpm.factor(0))
    )
    rng = np.random.default_rng(3)
    c = posterior.sample(rng=rng)
    np.testing.assert_array_equal(
        np.asarray(a.factored_tpm.factor(0)), np.asarray(c.factored_tpm.factor(0))
    )


def test_trajectory_form_equals_pair_form():
    traj = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 0, 0]])
    from_traj = estimate_substrate(traj, regime="observational")
    from_pairs = estimate_substrate((traj[:-1], traj[1:]), regime="observational")
    np.testing.assert_array_equal(from_traj.alpha_on, from_pairs.alpha_on)
    np.testing.assert_array_equal(from_traj.coverage.counts, from_pairs.coverage.counts)


def test_jeffreys_is_default_prior():
    data = (np.zeros((1, 2), dtype=int), np.zeros((1, 2), dtype=int))
    posterior = estimate_substrate(data, regime="perturbational")
    assert isinstance(posterior, SubstratePosterior)
    assert posterior.prior == pytest.approx(0.5)
    # An unvisited row sits at the bare prior.
    assert posterior.alpha_on[3, 0] == pytest.approx(0.5)
    assert posterior.alpha_off[3, 0] == pytest.approx(0.5)


def test_coverage_report():
    traj = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]])
    posterior = estimate_substrate(traj, regime="observational")
    report = posterior.coverage
    assert isinstance(report, CoverageReport)
    assert report.n_states == 8
    assert report.counts[0] == 2  # (0,0,0) observed as a current state twice
    assert report.counts[1] == 1  # (1,0,0) once (the final row has no successor)
    assert not report.is_complete
    assert report.fraction_covered == pytest.approx(2 / 8)
    assert (0, 1, 0) in report.uncovered_states
    assert (0, 0, 0) not in report.uncovered_states
    df = report.to_pandas()
    assert set(df.columns) >= {"state", "count"}
    assert len(df) == 8


def test_full_coverage_report_is_complete():
    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate)
    posterior = estimate_substrate(data, regime="perturbational")
    assert posterior.coverage.is_complete
    assert posterior.coverage.uncovered_states == ()
    assert posterior.coverage.fraction_covered == pytest.approx(1.0)


def test_provenance_records_estimator():
    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate, repeats=2)
    posterior = estimate_substrate(data, regime="perturbational", prior=0.5)
    record = posterior.provenance.estimator
    assert record is not None
    assert record["regime"] == "perturbational"
    assert record["model"] == "counts"
    assert record["prior"] == pytest.approx(0.5)
    assert record["n_transitions"] == 16
    assert record["n_states_observed"] == 8
    assert record["n_states_total"] == 8
    assert record["uncovered_state_count"] == 0


def test_provenance_records_observational_assertion():
    traj = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    posterior = estimate_substrate(traj, regime="observational")
    record = posterior.provenance.estimator
    assert record["regime"] == "observational"
    assert record["uncovered_state_count"] == 6


@pytest.fixture(scope="module")
def grid3_posterior():
    """A seeded posterior over grid3 from sparse perturbational data."""
    substrate = examples.grid3_substrate()
    pon = _ground_truth_pon(substrate)
    rng = np.random.default_rng(20260708)
    current, nxt = [], []
    for row in range(8):
        state = tuple((row >> i) & 1 for i in range(3))
        for _ in range(5):
            current.append(state)
            nxt.append(tuple(rng.random(3) < pon[row]))
    data = (np.array(current), np.array(nxt, dtype=int))
    return estimate_substrate(data, regime="perturbational")


@pytest.fixture(scope="module")
def grid3_phi_posterior(grid3_posterior):
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        return phi_posterior(grid3_posterior, (0, 0, 0), n_samples=40, seed=99)


def test_phi_posterior_seed_required(grid3_posterior):
    with pytest.raises(TypeError):
        phi_posterior(grid3_posterior, (0, 0, 0), n_samples=2)  # pyright: ignore[reportCallIssue]


def test_phi_posterior_rejects_zero_samples(grid3_posterior):
    with pytest.raises(ValueError, match="n_samples"):
        phi_posterior(grid3_posterior, (0, 0, 0), n_samples=0, seed=1)


def test_phi_posterior_is_reproducible(grid3_posterior):
    a = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=5, seed=42)
    b = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=5, seed=42)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.complex_samples == b.complex_samples
    assert a.seed == 42
    assert a == b


def test_phi_posterior_has_value_equality_a_card_and_a_frame(grid3_phi_posterior):
    pp = grid3_phi_posterior
    with pytest.raises(TypeError):
        hash(pp)
    frame = pp.to_pandas()
    assert list(frame.columns) == ["draw", "phi", "complex", "complex_phi"]
    assert len(frame) == len(pp.samples)
    assert list(frame["complex"]) == list(pp.complex_samples)
    np.testing.assert_array_equal(frame["complex_phi"], pp.complex_phi_samples)
    text = repr(pp)
    assert "PhiPosterior" in text and "Provenance" not in text
    # The fraction of draws with φₛ > 0 is labelled as that, not as a
    # probability of integration.
    assert "Draws with φ_s > 0" in text
    assert "integrated" not in text
    assert "IIT_4_0_2023" in text


def test_saved_phi_posterior_keeps_the_fields_the_format_carries(grid3_phi_posterior):
    pp = grid3_phi_posterior
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(pp))
    np.testing.assert_array_equal(restored.samples, pp.samples)
    assert restored.complex_samples == pp.complex_samples
    assert restored.state == pp.state
    assert restored.subset == pp.subset
    assert restored.seed == pp.seed
    assert restored.regime == pp.regime
    assert restored.coverage == pp.coverage
    assert restored.complex_identity == pp.complex_identity
    assert restored.p_positive == pp.p_positive
    # The record of the estimate and the wall time travel in the provenance,
    # which equality leaves out.
    assert restored.provenance.estimator == pp.provenance.estimator
    assert restored.provenance.estimator is not None
    assert restored.provenance.wall_time == pp.provenance.wall_time
    assert restored.provenance.seed == pp.seed


def test_saved_phi_posterior_equals_the_original(grid3_phi_posterior):
    pp = grid3_phi_posterior
    assert pyphi.serialize.loads(pyphi.serialize.dumps(pp)) == pp


def test_phi_posterior_formalism_applies_to_every_draw(grid3_posterior):
    kwargs = {"n_samples": 3, "seed": 5}
    chosen = phi_posterior(grid3_posterior, (0, 0, 0), formalism="IIT_3_0", **kwargs)
    with pyphi.config.override(**pyphi.iit3):
        ambient = phi_posterior(grid3_posterior, (0, 0, 0), **kwargs)
    default = phi_posterior(grid3_posterior, (0, 0, 0), **kwargs)
    np.testing.assert_array_equal(chosen.samples, ambient.samples)
    assert chosen.complex_samples == ambient.complex_samples
    assert not np.array_equal(chosen.samples, default.samples)


def test_phi_posterior_is_a_mixture(grid3_phi_posterior):
    pp = grid3_phi_posterior
    assert isinstance(pp, PhiPosterior)
    assert pp.samples.shape == (40,)
    assert 0.0 < pp.p_positive < 1.0  # both mixture components present
    lo, hi = pp.quantiles([0.025, 0.975])
    assert lo == pytest.approx(0.0)
    assert hi > 0.0
    cond = pp.conditional_quantiles([0.5])
    assert cond is not None and cond[0] > 0.0


def test_phi_posterior_refuses_float_coercion(grid3_phi_posterior):
    with pytest.raises(TypeError, match="p_above"):
        float(grid3_phi_posterior)


def test_complex_identity_is_categorical(grid3_phi_posterior):
    identity = grid3_phi_posterior.complex_identity
    assert sum(identity.values()) == pytest.approx(1.0)
    # grid3's exact {0} vs {2} tie at the true TPM is broken randomly by
    # the data, so more than one identity appears.
    assert len(identity) > 1
    assert grid3_phi_posterior.complex_samples[0] in identity


def test_phi_posterior_carries_regime_and_coverage(grid3_phi_posterior):
    assert grid3_phi_posterior.regime == "perturbational"
    assert grid3_phi_posterior.coverage.is_complete


def test_observational_result_reports_partial_coverage():
    traj = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]] * 3)
    posterior = estimate_substrate(traj, regime="observational")
    pp = phi_posterior(posterior, (1, 0, 0), n_samples=3, seed=1)
    assert pp.regime == "observational"
    assert not pp.coverage.is_complete
    with pytest.raises(TypeError, match=r"unconstrained|uncovered"):
        float(pp)


def test_infer_cm_saturates_on_estimated_tpm(grid3_posterior):
    """The exact-equality connectivity oracle reports every edge present on
    any continuously-estimated TPM: sampling noise exceeds 10^-precision on
    every axis. This documents the defect edge_probability replaces."""
    sample = grid3_posterior.sample(seed=0)
    inferred = sample.factored_tpm.infer_cm()
    assert inferred.all()  # including the truly absent edges 0->2 and 2->0


def test_edge_probability_discriminates_where_infer_cm_cannot():
    # grid3's weakest true edges (1->0, 1->2) vary the target's P(ON) by only
    # ~0.072, so the discrimination threshold must sit below that signal and
    # above the estimation noise floor. At 0.05 with enough data per state the
    # separation is exact and seed-robust (present edges fire 1.0, absent 0.0);
    # a threshold above 0.072 would only let the weak edges fire via noise.
    substrate = examples.grid3_substrate()
    pon = _ground_truth_pon(substrate)
    rng = np.random.default_rng(20260708)
    current, nxt = [], []
    for row in range(8):
        state = tuple((row >> i) & 1 for i in range(3))
        for _ in range(2000):
            current.append(state)
            nxt.append(tuple(rng.random(3) < pon[row]))
    posterior = estimate_substrate(
        (np.array(current), np.array(nxt, dtype=int)), regime="perturbational"
    )
    prob = posterior.edge_probability(n_samples=200, seed=5, threshold=0.05)
    true_cm = substrate.cm
    # Truly absent edges get low probability; present edges get high.
    assert prob[0, 2] < 0.1 and prob[2, 0] < 0.1
    assert (prob[true_cm.astype(bool)] > 0.9).all()


def test_observational_twin_nonidentifiability():
    """Two substrates identical on the observed orbit but different on the
    unvisited rows produce identical observational data yet materially
    different Φ. Deterministic: basic_substrate's free-running dynamics are
    deterministic, so no sampling is involved."""
    from pyphi import Substrate
    from pyphi import convert
    from pyphi import dynamics

    substrate = examples.basic_substrate()
    pon = _ground_truth_pon(substrate)
    rng = np.random.default_rng(1)  # unused by deterministic dynamics
    # Simulate from the state-by-node multidimensional form (the form
    # dynamics.simulate documents); both substrates go through the same path.
    traj = np.array(
        dynamics.simulate(
            convert.to_multidimensional(pon), (1, 0, 0), timesteps=50, rng=rng
        )
    )
    visited = {sum(bit << i for i, bit in enumerate(row)) for row in map(tuple, traj)}
    assert len(visited) == 3  # the orbit covers 3 of 8 states

    twin_pon = pon.copy()
    for row in set(range(8)) - visited:
        twin_pon[row] = 1.0 - twin_pon[row]  # arbitrary but deterministic
    twin = Substrate(tpm=convert.to_multidimensional(twin_pon))

    twin_traj = np.array(
        dynamics.simulate(
            convert.to_multidimensional(twin_pon), (1, 0, 0), timesteps=50, rng=rng
        )
    )
    np.testing.assert_array_equal(traj, twin_traj)  # identical data...

    phi_true = float(pyphi.analyze(substrate, (1, 0, 0), compute="sia").phi)
    phi_twin = float(pyphi.analyze(twin, (1, 0, 0), compute="sia").phi)
    assert phi_true == pytest.approx(0.415037, abs=1e-5)
    assert abs(phi_true - phi_twin) > 0.05  # ...materially different Φ


def test_epsilon_boundary_sensitivity():
    """Pushing a deterministic TPM off the 0/1 boundary by epsilon lowers Φ
    monotonically: indeterminism (real or estimated) shrinks selectivity."""
    from pyphi import Substrate
    from pyphi import convert

    pon = _ground_truth_pon(examples.basic_substrate())
    phis = []
    for eps in (0.0, 0.001, 0.02):
        smoothed = np.clip(pon, eps, 1.0 - eps)
        substrate = Substrate(tpm=convert.to_multidimensional(smoothed))
        phis.append(float(pyphi.analyze(substrate, (1, 0, 0), compute="sia").phi))
    assert phis[0] == pytest.approx(0.415037, abs=1e-5)
    assert phis[0] > phis[1] > phis[2]
    assert phis[1] == pytest.approx(0.413, abs=0.005)
    assert phis[2] == pytest.approx(0.374, abs=0.01)


def test_top_level_exports():
    assert pyphi.estimate_substrate is estimate_substrate
    assert pyphi.phi_posterior is phi_posterior


@pytest.mark.slow
def test_grid3_mixture_acceptance(grid3_posterior):
    """From five perturbational samples per state, the Φ posterior over
    grid3 at (0,0,0) is a genuine mixture: substantial mass on
    reducibility, a conditional density that brackets the true Φ, and a
    contested complex identity concentrated on the symmetric pair."""
    with pyphi.config.override(progress_bars=False):
        pp = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=150, seed=2026)
    # The reference run (300 draws) gave P(phi > 0) = 0.20; a different
    # counting stream shifts this, so assert the band, not the point.
    # Observed here (seed=2026, 150 draws): p_positive = 0.24, conditional
    # 95% interval = [0.0012, 0.111], complex identity split
    # {0}: 0.39, {2}: 0.35, {1}: 0.25; wall time ~5 s.
    assert 0.05 < pp.p_positive < 0.5
    lo, hi = pp.conditional_quantiles([0.025, 0.975])
    assert lo < 0.024666 < hi  # brackets the true phi
    identity = pp.complex_identity
    assert identity[(0,)] + identity.get((2,), 0.0) > 0.5


# ---- selection-margin screening ----


def _exact_mean_posterior(substrate, tightness=200.0):
    """A posterior whose Beta means equal the substrate's true TPM exactly,
    with spread controlled by ``tightness`` (larger = tighter)."""
    from pyphi.provenance import Provenance

    pon = _ground_truth_pon(substrate)
    n = pon.shape[1]
    return SubstratePosterior(
        alpha_on=pon * tightness + 1e-9,
        alpha_off=(1.0 - pon) * tightness + 1e-9,
        regime="perturbational",
        prior=0.0,
        coverage=CoverageReport(
            counts=np.full(pon.shape[0], 1, dtype=np.int64), n_units=n
        ),
        node_labels=substrate.node_labels,
        provenance=Provenance.capture(estimator={"regime": "perturbational"}),
    )


def test_mean_substrate_matches_beta_means():
    posterior = _exact_mean_posterior(examples.grid3_substrate())
    mean = posterior.mean_substrate()
    expected = posterior.alpha_on / (posterior.alpha_on + posterior.alpha_off)
    np.testing.assert_allclose(_ground_truth_pon(mean), expected)
    assert list(mean.node_labels) == list(posterior.node_labels)


def test_screen_off_by_default(grid3_posterior):
    pp = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=3, seed=1)
    assert pp.screen_margin is None
    assert pp.screened is False
    assert pp.reference_margins is None


def test_screen_refuses_on_tied_grid3():
    # grid3's true TPM has an exactly tied partition selection, so the
    # screen must refuse for any positive threshold — and record why.
    substrate = examples.grid3_substrate()
    posterior = _exact_mean_posterior(substrate)
    screened = phi_posterior(
        posterior, (0, 0, 0), n_samples=5, seed=7, screen_margin=1e-6
    )
    unscreened = phi_posterior(posterior, (0, 0, 0), n_samples=5, seed=7)
    assert screened.screened is False
    assert screened.reference_margins is not None
    assert screened.reference_margins["complex"] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_array_equal(screened.samples, unscreened.samples)
    assert screened.complex_samples == unscreened.complex_samples


def test_screen_engages_and_matches_unscreened(monkeypatch):
    # basic_substrate's selections are clearly untied; under a tight
    # posterior the screen engages and reproduces the unscreened run.
    substrate = examples.basic_substrate()
    posterior = _exact_mean_posterior(substrate, tightness=500.0)
    calls = {"n": 0}
    from pyphi import estimate as estimate_mod

    true_maximal_complex = estimate_mod.maximal_complex

    def counting(*args, **kwargs):
        calls["n"] += 1
        return true_maximal_complex(*args, **kwargs)

    monkeypatch.setattr(estimate_mod, "maximal_complex", counting)

    screened = phi_posterior(
        posterior, (1, 0, 0), n_samples=8, seed=11, screen_margin=1e-3
    )
    screened_calls = calls["n"]
    calls["n"] = 0
    unscreened = phi_posterior(posterior, (1, 0, 0), n_samples=8, seed=11)
    unscreened_calls = calls["n"]

    assert screened.screened is True
    assert screened.screen_margin == 1e-3
    assert screened_calls == 1  # the reference only
    assert unscreened_calls == 8  # one per draw
    np.testing.assert_array_equal(screened.samples, unscreened.samples)
    assert screened.p_positive == pytest.approx(unscreened.p_positive)
    np.testing.assert_allclose(
        screened.quantiles([0.025, 0.5, 0.975]),
        unscreened.quantiles([0.025, 0.5, 0.975]),
    )
    # The screened run determined no draw's complex. It reports the
    # reference identity, which the unscreened run finds in every draw of
    # this tight posterior.
    assert screened.complex_identity is None
    assert screened.complex_samples == ()
    assert unscreened.complex_identity == {screened.reference_complex: 1.0}
    assert unscreened.reference_complex is None


def test_screened_posterior_round_trips():
    from pyphi import serialize

    substrate = examples.basic_substrate()
    posterior = _exact_mean_posterior(substrate, tightness=500.0)
    pp = phi_posterior(posterior, (1, 0, 0), n_samples=3, seed=5, screen_margin=1e-3)
    restored = serialize.loads(serialize.dumps(pp))
    assert restored.screen_margin == pp.screen_margin
    assert restored.screened == pp.screened
    assert restored.reference_margins == pp.reference_margins
    np.testing.assert_array_equal(restored.samples, pp.samples)


def test_edge_probability_directed_asymmetric_edge():
    """A single directed edge is reported in its true direction only: unit 1
    copies unit 0, unit 0 is an unbiased coin. A transposed probability
    matrix passes any symmetric-substrate test but fails this one."""
    rng = np.random.default_rng(7)
    current, nxt = [], []
    for state in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        for _ in range(1500):
            current.append(state)
            nxt.append((int(rng.random() < 0.5), state[0]))
    posterior = estimate_substrate(
        (np.array(current), np.array(nxt, dtype=int)), regime="perturbational"
    )
    prob = posterior.edge_probability(n_samples=200, seed=5, threshold=0.2)
    assert prob[0, 1] > 0.9
    assert prob[1, 0] < 0.1


@pytest.mark.parametrize("regime", ["perturbational", "observational"])
def test_posterior_round_trips_equal(tmp_path, regime):
    import pyphi

    substrate = examples.basic_substrate()
    data = _exhaustive_transitions(substrate)
    if regime == "observational":
        data = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 0, 0]])
    posterior = estimate_substrate(data, regime=regime)
    path = tmp_path / "posterior.json"
    pyphi.save(posterior, path)
    loaded = pyphi.load(path)
    assert loaded == posterior
    assert loaded.coverage == posterior.coverage
    assert loaded != estimate_substrate(data, regime=regime, prior=0.25)


# ---- helpers for the cases below ----


def _exhaustive(next_state, n_units, repeats):
    """(current, next) pairs: ``repeats`` copies of every current state."""
    states = np.array(
        [tuple((index >> i) & 1 for i in range(n_units)) for index in range(2**n_units)]
    )
    following = np.array([next_state(state) for state in states])
    return np.repeat(states, repeats, axis=0), np.repeat(following, repeats, axis=0)


def _posterior_with_mean(p_on, tightness):
    """A posterior whose Beta means are ``p_on``; larger ``tightness`` is tighter."""
    from pyphi.provenance import Provenance

    p_on = np.asarray(p_on, dtype=float)
    return SubstratePosterior(
        alpha_on=p_on * tightness,
        alpha_off=(1.0 - p_on) * tightness,
        regime="perturbational",
        prior=0.0,
        coverage=CoverageReport(
            counts=np.full(p_on.shape[0], 1, dtype=np.int64), n_units=p_on.shape[1]
        ),
        node_labels=None,
        provenance=Provenance.capture(estimator={"regime": "perturbational"}),
    )


def _noisy_copy(flip_a, flip_b):
    """Two units, each copying the other, flipping with the given probability."""
    states = [(0, 0), (1, 0), (0, 1), (1, 1)]
    return np.array(
        [[1 - flip_a if b else flip_a, 1 - flip_b if a else flip_b] for a, b in states]
    )


def _bare_phi_posterior(samples, **fields):
    """A ``PhiPosterior`` holding the given draws, for arithmetic checks."""
    from pyphi.provenance import Provenance

    samples = np.asarray(samples, dtype=float)
    defaults = {
        "complex_samples": ((),) * len(samples),
        "state": (0, 0),
        "subset": None,
        "seed": 0,
        "regime": "perturbational",
        "coverage": CoverageReport(counts=np.ones(4, dtype=np.int64), n_units=2),
        "provenance": Provenance.capture(seed=0),
    }
    return PhiPosterior(samples=samples, **{**defaults, **fields})


@pytest.fixture(scope="module")
def flipped_copy_posterior():
    """Two units from four trials: each copies itself, except that unit 1
    flips out of state (0, 0). The draws vary and the complex is contested."""
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    following = states.copy()
    following[0, 1] = 1
    return estimate_substrate((states, following), regime="perturbational")


# ---- draws in which the state is unreachable ----


@pytest.fixture(scope="module")
def small_prior_posterior():
    """Exhaustive deterministic data on basic_substrate with a prior small
    enough for Beta draws to round to exactly 0 or 1."""
    substrate = examples.basic_substrate()
    return estimate_substrate(
        _exhaustive_transitions(substrate, repeats=100),
        regime="perturbational",
        prior=0.001,
    )


@pytest.mark.parametrize("formalism", ["IIT_4_0_2023", "IIT_4_0_2026"])
def test_unreachable_draws_are_recorded_and_the_rest_kept(
    small_prior_posterior, formalism
):
    # (0, 1, 0) has no predecessor in the true substrate; with this prior
    # about 43% of draws reproduce that exactly.
    pp = phi_posterior(
        small_prior_posterior, (0, 1, 0), n_samples=40, seed=0, formalism=formalism
    )
    assert len(pp.samples) == 40
    assert len(pp.complex_samples) == 40
    n_unreachable = int(np.isnan(pp.samples).sum())
    assert 0 < n_unreachable < 40
    np.testing.assert_array_equal(pp.unreachable, np.isnan(pp.samples))
    assert pp.p_unreachable == n_unreachable / 40
    # No candidate system is reachable in such a draw, so it has no complex.
    for sample, units in zip(pp.samples, pp.complex_samples, strict=True):
        if math.isnan(sample):
            assert units == ()
    # Summaries are over the reachable draws.
    reachable = pp.samples[~np.isnan(pp.samples)]
    assert pp.p_positive == pytest.approx(np.mean(reachable > 1e-13))
    np.testing.assert_array_equal(
        pp.quantiles([0.1, 0.5, 0.9]), np.quantile(reachable, [0.1, 0.5, 0.9])
    )
    assert f"{n_unreachable} of 40" in repr(pp)
    assert pp == phi_posterior(
        small_prior_posterior, (0, 1, 0), n_samples=40, seed=0, formalism=formalism
    )


def test_unreachable_draw_can_still_end_the_call(small_prior_posterior):
    with pytest.raises(exceptions.StateUnreachableError):
        phi_posterior(
            small_prior_posterior,
            (0, 1, 0),
            n_samples=40,
            seed=0,
            on_unreachable="raise",
        )
    with pytest.raises(ValueError, match="on_unreachable"):
        phi_posterior(
            small_prior_posterior, (0, 1, 0), n_samples=2, seed=0, on_unreachable="skip"
        )


def test_reachable_draws_are_unchanged_by_recording(grid3_posterior):
    recorded = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=6, seed=3)
    raising = phi_posterior(
        grid3_posterior, (0, 0, 0), n_samples=6, seed=3, on_unreachable="raise"
    )
    assert recorded == raising
    assert recorded.p_unreachable == 0.0
    assert not recorded.unreachable.any()


def test_all_draws_unreachable_gives_nan_summaries():
    # Four trials, one per state, all leading to (0, 0): with a prior of
    # 1e-5 every drawn ON probability is exactly 0, and (1, 1) cannot occur.
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    posterior = estimate_substrate(
        (states, np.zeros_like(states)), regime="perturbational", prior=1e-5
    )
    assert posterior.sample(seed=2).factored_tpm.factor(0)[..., 1].max() == 0.0
    pp = phi_posterior(posterior, (1, 1), n_samples=3, seed=2)
    assert np.isnan(pp.samples).all()
    assert pp.p_unreachable == 1.0
    assert math.isnan(pp.p_positive)
    assert math.isnan(pp.p_above(0.1))
    assert np.isnan(pp.quantiles([0.25, 0.75])).all()
    assert pp.conditional_quantiles([0.5]) is None
    assert pp.complex_identity == {(): 1.0}
    assert "3 of 3" in repr(pp)


# ---- thresholded summaries ----


def test_p_above_counts_reachable_draws_above_the_threshold():
    pp = _bare_phi_posterior([0.0, 1e-9, 0.02, 0.5, math.nan, math.nan])
    assert pp.p_unreachable == pytest.approx(2 / 6)
    assert pp.p_positive == pytest.approx(3 / 4)
    assert pp.p_above(0.0) == pytest.approx(3 / 4)
    assert pp.p_above(1e-3) == pytest.approx(2 / 4)
    assert pp.p_above(0.02) == pytest.approx(1 / 4)  # strictly above
    assert pp.p_above(1.0) == 0.0
    np.testing.assert_allclose(pp.quantiles([0.0, 1.0]), [0.0, 0.5])
    np.testing.assert_allclose(pp.conditional_quantiles([0.0, 1.0]), [1e-9, 0.5])


@pytest.mark.parametrize("threshold", [-1e-9, -1.0, math.nan])
def test_thresholds_must_be_nonnegative_numbers(threshold):
    pp = _bare_phi_posterior(
        [0.0, 0.5], complex_phi_samples=np.array([0.0, 0.5]), complex_samples=((), (0,))
    )
    with pytest.raises(ValueError, match="threshold"):
        pp.p_above(threshold)
    with pytest.raises(ValueError, match="threshold"):
        pp.complex_identity_above(threshold)


def test_complex_identity_above_moves_weak_complexes_to_no_complex():
    pp = _bare_phi_posterior(
        [0.0, 0.0, 0.3, 0.0],
        complex_samples=((0,), (0, 1), (0, 1), ()),
        complex_phi_samples=np.array([1e-6, 0.2, 0.3, 0.0]),
    )
    assert pp.complex_identity == {(0,): 0.25, (0, 1): 0.5, (): 0.25}
    assert pp.complex_identity_above(0.0) == pp.complex_identity
    assert pp.complex_identity_above(1e-3) == {(0, 1): 0.5, (): 0.5}
    assert pp.complex_identity_above(0.25) == {(0, 1): 0.25, (): 0.75}
    assert pp.complex_identity_above(1.0) == {(): 1.0}


def test_complex_identity_above_needs_the_per_draw_values():
    pp = _bare_phi_posterior([0.0, 0.5], complex_samples=((), (0,)))
    with pytest.raises(ValueError, match="complex_phi_samples"):
        pp.complex_identity_above(0.1)


def test_complex_phi_samples_are_those_of_each_draws_complex(flipped_copy_posterior):
    from pyphi.substrate import maximal_complex

    with pyphi.config.override(**presets.iit4_2026):
        pp = phi_posterior(flipped_copy_posterior, (1, 0), n_samples=6, seed=11)
        rng = np.random.default_rng(11)
        for units, value in zip(pp.complex_samples, pp.complex_phi_samples, strict=True):
            found = maximal_complex(flipped_copy_posterior.sample(rng=rng), (1, 0))
            assert units == tuple(found.node_indices)
            assert value == (float(found.phi) if found else 0.0)


def test_summaries_use_the_precision_of_the_computation():
    """A summary does not change with the precision active when it is read."""
    with pyphi.config.override(precision=13):
        snapshot = pyphi.config.snapshot()
    pp = _bare_phi_posterior(
        [0.0, 1e-9, 0.3],
        config=snapshot,
        mean_margins={"partition": 1e-9, "cause_state": 0.2, "effect_state": None},
    )
    with pyphi.config.override(precision=6):
        assert pp.p_positive == pytest.approx(2 / 3)
        assert pp.effectively_tied is False
        np.testing.assert_allclose(pp.conditional_quantiles([0.0]), [1e-9])
        # Without a recorded configuration the active precision applies.
        unrecorded = _bare_phi_posterior(
            [0.0, 1e-9, 0.3],
            mean_margins={"partition": 1e-9, "cause_state": 0.2, "effect_state": None},
        )
        assert unrecorded.p_positive == pytest.approx(1 / 3)
        assert unrecorded.effectively_tied is True


# ---- the complex-identity screen ----


def test_screened_result_reports_one_reference_not_a_distribution(
    flipped_copy_posterior,
):
    """The draws of this posterior vary and disagree about the complex."""
    arguments = {"n_samples": 16, "seed": 11, "formalism": "IIT_4_0_2026"}
    screened = phi_posterior(
        flipped_copy_posterior, (1, 0), screen_margin=1e-3, **arguments
    )
    unscreened = phi_posterior(flipped_copy_posterior, (1, 0), **arguments)
    assert screened.screened is True
    assert screened.reference_margins["complex"] > 1e-3
    # The φₛ draws are those of the unscreened run, and they vary.
    np.testing.assert_array_equal(screened.samples, unscreened.samples)
    assert len(set(screened.samples)) > 4
    # The unscreened run finds several complexes across the draws...
    assert len(unscreened.complex_identity) > 1
    assert sum(unscreened.complex_identity.values()) == pytest.approx(1.0)
    # ...which the screened run does not claim to know: it holds no per-draw
    # identities and no identity distribution, only the reference.
    assert screened.complex_samples == ()
    assert screened.complex_phi_samples is None
    assert screened.complex_identity is None
    assert screened.complex_identity_above(0.01) is None
    assert screened.reference_complex == (0,)
    assert unscreened.complex_identity[screened.reference_complex] < 1.0
    frame = screened.to_pandas()
    assert frame["complex"].isna().all()
    assert frame["complex_phi"].isna().all()
    np.testing.assert_array_equal(frame["phi"], screened.samples)
    assert screened != unscreened


def test_reference_complex_is_recorded_when_the_screen_refuses():
    posterior = _exact_mean_posterior(examples.grid3_substrate())
    pp = phi_posterior(posterior, (0, 0, 0), n_samples=2, seed=7, screen_margin=1e-6)
    assert pp.screened is False
    assert pp.reference_complex is not None
    # The per-draw search ran, so there is a distribution.
    assert pp.complex_identity is not None
    assert len(pp.complex_samples) == 2


@pytest.mark.parametrize("formalism", ["IIT_4_0_2023", "IIT_4_0_2026"])
def test_lone_candidate_is_screened_against_its_own_phi(formalism):
    # Two units copying each other, one trial per state: at the posterior
    # mean the pair is the only irreducible candidate, with φₛ = 0.658.
    posterior = estimate_substrate(
        _exhaustive(lambda s: (s[1], s[0]), 2, 1), regime="perturbational"
    )
    arguments = {"n_samples": 2, "seed": 0, "formalism": formalism}
    above = phi_posterior(posterior, (1, 1), screen_margin=1.0, **arguments)
    assert above.reference_margins["complex"] == pytest.approx(0.658083, abs=1e-6)
    assert above.reference_complex == (0, 1)
    assert above.screened is False
    assert above.complex_identity is not None
    below = phi_posterior(posterior, (1, 1), screen_margin=0.5, **arguments)
    assert below.screened is True


def test_screen_margin_must_be_nonnegative(grid3_posterior):
    for margin in (-1.0, -1e-12, math.nan):
        with pytest.raises(ValueError, match="screen_margin"):
            phi_posterior(
                grid3_posterior, (0, 0, 0), n_samples=2, seed=1, screen_margin=margin
            )
    # Zero is a threshold like any other, and an exact tie does not clear
    # it: the two tied candidates of grid3 differ by one unit in the last
    # place here, which is rounding, not a margin.
    posterior = _exact_mean_posterior(examples.grid3_substrate())
    pp = phi_posterior(posterior, (0, 0, 0), n_samples=2, seed=7, screen_margin=0.0)
    assert 0.0 < pp.reference_margins["complex"] < 1e-15
    assert pp.screened is False


def test_screen_works_under_iit3():
    # Two units copying each other; IIT 3.0 results carry no state margins.
    posterior = estimate_substrate(
        _exhaustive(lambda s: (s[1], s[0]), 2, 50), regime="perturbational"
    )
    arguments = {"n_samples": 3, "seed": 0}
    unscreened = phi_posterior(posterior, (1, 1), formalism="IIT_3_0", **arguments)
    screened = phi_posterior(
        posterior, (1, 1), formalism="IIT_3_0", screen_margin=0.01, **arguments
    )
    assert screened.screened is True
    assert screened.reference_complex == (0, 1)
    assert screened.reference_margins["cause_state"] is None
    assert screened.reference_margins["effect_state"] is None
    assert screened.reference_margins["complex"] > 0.01
    np.testing.assert_array_equal(screened.samples, unscreened.samples)
    with pyphi.config.override(**presets.iit3):
        ambient = phi_posterior(posterior, (1, 1), screen_margin=0.01, **arguments)
    assert ambient == screened


# ---- selection margins at the posterior mean ----


@pytest.mark.parametrize("formalism", ["IIT_4_0_2023", "IIT_4_0_2026"])
def test_mean_margins_flag_a_tie_at_the_posterior_mean(formalism):
    # With equal flip probabilities the two units are exchangeable and the
    # partition selection is tied; a difference of 1e-9 removes the tie.
    arguments = {"n_samples": 3, "seed": 1, "formalism": formalism}
    tied = phi_posterior(
        _posterior_with_mean(_noisy_copy(0.1, 0.1), 400.0), (1, 1), **arguments
    )
    assert set(tied.mean_margins) == {"partition", "cause_state", "effect_state"}
    assert tied.mean_margins["partition"] == pytest.approx(0.0, abs=1e-13)
    assert tied.effectively_tied is True
    assert "(tied)" in repr(tied)
    untied = phi_posterior(
        _posterior_with_mean(_noisy_copy(0.1, 0.1 + 1e-9), 400.0), (1, 1), **arguments
    )
    assert untied.mean_margins["partition"] == pytest.approx(6.49e-10, rel=1e-2)
    assert untied.effectively_tied is False
    # The margin is far below the spread of the draws, which the card says.
    assert "smaller than the spread of the draws" in repr(untied)


def test_mean_margins_are_those_of_the_candidate_system(flipped_copy_posterior):
    with pyphi.config.override(**presets.iit4_2026):
        mean = flipped_copy_posterior.mean_substrate()
        for subset in [None, (0,), (1,)]:
            pp = phi_posterior(
                flipped_copy_posterior, (1, 0), n_samples=1, seed=0, subset=subset
            )
            sia = pyphi.analyze(mean, (1, 0), subset=subset, compute="sia")
            margins = sia.state_margins
            assert pp.mean_margins == {
                "partition": sia.partition_margin,
                "cause_state": margins[pyphi.Direction.CAUSE],
                "effect_state": margins[pyphi.Direction.EFFECT],
            }
            assert pp.effectively_tied == sia.effectively_tied


def test_mean_margins_do_not_change_the_draws(grid3_posterior):
    """Computing the reference analysis consumes no random numbers."""
    pp = phi_posterior(grid3_posterior, (0, 0, 0), n_samples=4, seed=42)
    rng = np.random.default_rng(42)
    expected = [
        float(
            pyphi.analyze(grid3_posterior.sample(rng=rng), (0, 0, 0), compute="sia").phi
        )
        for _ in range(4)
    ]
    np.testing.assert_array_equal(pp.samples, expected)


# ---- the formalism and the wall time are recorded ----


@pytest.mark.parametrize("formalism", FORMALISMS)
def test_result_records_the_formalism_it_was_computed_under(
    flipped_copy_posterior, formalism
):
    arguments = {"n_samples": 2, "seed": 5}
    chosen = phi_posterior(
        flipped_copy_posterior, (1, 0), formalism=formalism, **arguments
    )
    assert chosen.config.formalism.iit.version == formalism
    assert formalism in repr(chosen)
    with presets.use(formalism):
        ambient = phi_posterior(flipped_copy_posterior, (1, 0), **arguments)
        assert ambient.config.formalism == pyphi.config.snapshot().formalism
    assert ambient == chosen
    assert isinstance(chosen.provenance.wall_time, float)
    assert chosen.provenance.wall_time > 0


def test_results_under_different_formalisms_are_unequal(flipped_copy_posterior):
    results = [
        phi_posterior(flipped_copy_posterior, (1, 0), n_samples=2, seed=5, formalism=f)
        for f in FORMALISMS
    ]
    for i, first in enumerate(results):
        for second in results[i + 1 :]:
            assert first != second
    # The formalism is part of equality even where the draws coincide.
    base = _bare_phi_posterior([0.0, 0.0])
    with pyphi.config.override(**presets.iit4_2026):
        new = _bare_phi_posterior([0.0, 0.0], config=pyphi.config.snapshot())
    with pyphi.config.override(**presets.iit4_2023):
        old = _bare_phi_posterior([0.0, 0.0], config=pyphi.config.snapshot())
    assert new != old
    assert new != base
    # Infrastructure settings are not.
    with pyphi.config.override(**presets.iit4_2026, progress_bars=True):
        other = _bare_phi_posterior([0.0, 0.0], config=pyphi.config.snapshot())
    assert new == other


# ---- argument types ----


def test_numpy_arguments_become_builtin_values(flipped_copy_posterior):
    pp = phi_posterior(
        flipped_copy_posterior,
        np.array([1, 0]),
        n_samples=np.int64(2),
        seed=np.int64(5),
        subset=np.array([0, 1]),
    )
    assert type(pp.seed) is int
    assert pp.state == (1, 0)
    assert all(type(unit) is int for unit in pp.state)
    assert pp.subset == (0, 1)
    assert all(type(unit) is int for unit in pp.subset)
    assert all(type(i) is int for units in pp.complex_samples for i in units)
    assert pp == phi_posterior(
        flipped_copy_posterior, (1, 0), n_samples=2, seed=5, subset=(0, 1)
    )
    # A result built from numpy integers can be saved and loaded.
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(pp))
    assert restored.seed == 5
    assert restored.state == (1, 0)
    assert restored.subset == (0, 1)


def test_subset_given_by_label_is_recorded_as_indices():
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    following = states.copy()
    following[0, 1] = 1
    posterior = estimate_substrate(
        (states, following), regime="perturbational", node_labels=("A", "B")
    )
    by_label = phi_posterior(posterior, (1, 0), n_samples=2, seed=5, subset=("B",))
    by_index = phi_posterior(posterior, (1, 0), n_samples=2, seed=5, subset=(1,))
    assert by_label.subset == (1,)
    assert by_label == by_index
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(by_label))
    assert restored.subset == (1,)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"seed": None}, TypeError, "seed must be an integer"),
        ({"seed": 1.5}, TypeError, "seed must be an integer"),
        ({"seed": -1}, ValueError, "seed must be at least 0"),
        ({"n_samples": 2.0}, TypeError, "n_samples must be an integer"),
        ({"n_samples": 0}, ValueError, "n_samples must be at least 1"),
    ],
)
def test_phi_posterior_checks_seed_and_sample_count(
    grid3_posterior, arguments, error, message
):
    valid = {"n_samples": 2, "seed": 1}
    with pytest.raises(error, match=message):
        phi_posterior(grid3_posterior, (0, 0, 0), **{**valid, **arguments})


# ---- edge_probability ----


def test_edge_probability_warns_when_states_are_unobserved():
    """Unobserved rows are drawn from the prior, which fires every edge."""
    rng = np.random.default_rng(3)
    states = np.array([tuple((i >> j) & 1 for j in range(3)) for i in range(8)])
    current = np.repeat(states, 2000, axis=0)
    following = (rng.random(current.shape) < 0.5).astype(int)  # no true edge
    complete = estimate_substrate((current, following), regime="perturbational")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        covered = complete.edge_probability(n_samples=400, seed=5, threshold=0.2)
    assert covered.max() < 0.05

    keep = current @ (1 << np.arange(3)) != 7  # drop every trial from state 111
    partial = estimate_substrate(
        (current[keep], following[keep]), regime="perturbational"
    )
    assert partial.coverage.fraction_covered == pytest.approx(7 / 8)
    with pytest.warns(PyPhiWarning, match="1 of 8 current states were never observed"):
        uncovered = partial.edge_probability(n_samples=400, seed=5, threshold=0.2)
    # About 0.75 for every pair, though no unit depends on any other.
    assert uncovered.min() > 0.6


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"n_samples": 0}, ValueError, "n_samples must be at least 1"),
        ({"n_samples": 2.5}, TypeError, "n_samples must be an integer"),
        ({"seed": None}, TypeError, "seed must be an integer"),
        ({"seed": -3}, ValueError, "seed must be at least 0"),
        ({"threshold": -1.0}, ValueError, "threshold must be in"),
        ({"threshold": 2.0}, ValueError, "threshold must be in"),
        ({"threshold": math.nan}, ValueError, "threshold must be in"),
        ({"threshold": "0.2"}, ValueError, "threshold"),
    ],
)
def test_edge_probability_checks_its_arguments(arguments, error, message):
    substrate = examples.basic_substrate()
    posterior = estimate_substrate(
        _exhaustive_transitions(substrate), regime="perturbational"
    )
    valid = {"n_samples": 4, "seed": 1, "threshold": 0.2}
    if arguments.get("threshold") == "0.2":
        # A numeric string is a number to ``float``; only non-numbers fail.
        arguments = {"threshold": "high"}
        error, message = TypeError, "threshold must be a number"
    with pytest.raises(error, match=message):
        posterior.edge_probability(**{**valid, **arguments})


def test_edge_probability_accepts_numpy_integers_and_boundary_thresholds():
    substrate = examples.basic_substrate()
    posterior = estimate_substrate(
        _exhaustive_transitions(substrate, repeats=20), regime="perturbational"
    )
    a = posterior.edge_probability(
        n_samples=np.int64(8), seed=np.int64(2), threshold=0.2
    )
    b = posterior.edge_probability(n_samples=8, seed=2, threshold=0.2)
    np.testing.assert_array_equal(a, b)
    assert posterior.edge_probability(n_samples=8, seed=2, threshold=1.0).max() == 0.0
    assert posterior.edge_probability(n_samples=8, seed=2, threshold=0.0).min() == 1.0


# ---- estimate_substrate validation ----


@pytest.mark.parametrize("prior", [math.inf, -math.inf, 0.0, -0.5, math.nan, "half"])
def test_prior_must_be_positive_and_finite(prior):
    data = (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int))
    with pytest.raises(ValueError, match="prior"):
        estimate_substrate(data, regime="perturbational", prior=prior)


def test_prior_is_stored_as_a_float():
    data = (np.zeros((2, 3), dtype=int), np.zeros((2, 3), dtype=int))
    posterior = estimate_substrate(data, regime="perturbational", prior=np.float32(0.25))
    assert type(posterior.prior) is float
    assert posterior.prior == 0.25


def test_node_labels_must_match_the_number_of_units():
    data = (np.zeros((2, 2), dtype=int), np.zeros((2, 2), dtype=int))
    with pytest.raises(ValueError, match="1 labels for 2 units"):
        estimate_substrate(data, regime="perturbational", node_labels=("A",))
    posterior = estimate_substrate(data, regime="perturbational", node_labels=["A", "B"])
    assert posterior.node_labels == ("A", "B")
    assert tuple(posterior.sample(seed=0).node_labels) == ("A", "B")


def test_data_must_have_at_least_one_unit():
    empty = np.zeros((4, 0), dtype=int)
    with pytest.raises(ValueError, match="at least one unit"):
        estimate_substrate(empty, regime="observational")
    with pytest.raises(ValueError, match="at least one unit"):
        estimate_substrate((empty, empty), regime="perturbational")


# ---- the direction of the smoothing bias depends on the formalism ----


def test_smoothing_raises_phi_from_zero_under_the_2026_formalism():
    """The counterpart of ``test_epsilon_boundary_sensitivity``: under IIT
    4.0 (2026) the deterministic basic_substrate has φₛ = 0 at (1, 0, 0), and
    pushing its TPM off the 0/1 boundary raises φₛ."""
    from pyphi import Substrate
    from pyphi import convert

    pon = _ground_truth_pon(examples.basic_substrate())
    with pyphi.config.override(**presets.iit4_2026):
        phis = []
        for eps in (0.0, 0.001, 0.02, 0.1):
            smoothed = np.clip(pon, eps, 1.0 - eps)
            substrate = Substrate(tpm=convert.to_multidimensional(smoothed))
            phis.append(float(pyphi.analyze(substrate, (1, 0, 0), compute="sia").phi))
    assert phis[0] == 0.0
    assert phis[0] < phis[1] < phis[2] < phis[3]
    assert phis[1] == pytest.approx(0.00433, abs=1e-5)
    assert phis[2] == pytest.approx(0.087439, abs=1e-5)


@pytest.mark.parametrize(
    ("formalism", "truth", "direction"),
    [("IIT_4_0_2023", 2.0, -1), ("IIT_4_0_2026", 0.0, +1)],
)
def test_posterior_mean_and_draws_are_biased_in_the_formalisms_direction(
    formalism, truth, direction
):
    # A deterministic two-unit swap at (1, 1), ten trials per state.
    from pyphi import Substrate
    from pyphi import convert

    swap = Substrate(
        tpm=convert.to_multidimensional(np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]))
    )
    posterior = estimate_substrate(
        _exhaustive(lambda s: (s[1], s[0]), 2, 10), regime="perturbational"
    )
    with presets.use(formalism):
        assert float(pyphi.analyze(swap, (1, 1), compute="sia").phi) == pytest.approx(
            truth
        )
        mean_phi = float(
            pyphi.analyze(posterior.mean_substrate(), (1, 1), compute="sia").phi
        )
        pp = phi_posterior(posterior, (1, 1), n_samples=20, seed=4)
    assert direction * (mean_phi - truth) > 0.05
    assert (direction * (pp.samples - truth) > 0).all()


# ---- the default formalism ----


def test_phi_posterior_under_the_default_formalism(grid3_posterior):
    """The module's results under IIT 4.0 (2026), set explicitly and by name."""
    arguments = {"n_samples": 12, "seed": 99}
    with pyphi.config.override(**presets.iit4_2026):
        ambient = phi_posterior(grid3_posterior, (0, 0, 0), **arguments)
    named = phi_posterior(
        grid3_posterior, (0, 0, 0), formalism="IIT_4_0_2026", **arguments
    )
    assert ambient == named
    assert ambient.config.formalism.iit.version == "IIT_4_0_2026"
    assert ambient.samples.shape == (12,)
    assert (ambient.samples >= 0).all()
    assert sum(ambient.complex_identity.values()) == pytest.approx(1.0)
    older = phi_posterior(
        grid3_posterior, (0, 0, 0), formalism="IIT_4_0_2023", **arguments
    )
    assert older.config.formalism.iit.version == "IIT_4_0_2023"
    assert ambient != older


def test_saved_substrate_posterior_keeps_its_estimator_record():
    substrate = examples.basic_substrate()
    posterior = estimate_substrate(
        _exhaustive_transitions(substrate, repeats=2), regime="perturbational"
    )
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(posterior))
    assert restored == posterior
    # Equality leaves the provenance out, so the record is checked directly.
    assert restored.provenance.estimator == posterior.provenance.estimator
    assert restored.provenance.estimator["n_transitions"] == 16
