"""Cross-cutting scale, numerical, input, bound, and parity contract tests.

Codifies the recurring bug classes caught during the 2.0 hardening pass:

1. Large-N numerical accumulation and extreme-scale underflow (N = 14-16 at
   precision = 13), where strided summation or subnormal products fail past
   small-N unit tests.
2. Axis-count and bit-width boundary cliffs (N in {33, 63, 64, 100}), crossing
   uint32 partition masks (32 -> 33) and NumPy's 64-axis limit (63 -> 64).
3. Adversarial-but-valid inputs across public entry points: non-positional
   integer state labels, one-shot iterators, NumPy scalars, duplicate/unsorted
   explicit scopes, and serialization/campaign round-trips.
4. Zero-tolerance bound ordering and certificate soundness (outward rounding,
   pre-cap partition_score bounds, lower-bound qualification, certificate
   persistence, with both certified and uncertified fixtures).
5. Cost-estimator phase parity across congruent/non-congruent, scoped/unscoped,
   and exact/upper-bound modes (while base-install zero-skip coverage is
   enforced directly in CI via ``.github/workflows/test.yml``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import Transition
from pyphi import campaign
from pyphi import config
from pyphi import dynamics
from pyphi import examples
from pyphi import formalism
from pyphi.conf import presets
from pyphi.formalism.iit4 import bounds as iit4_bounds
from pyphi.macro import MacroUnit
from pyphi.macro import coarse_grain
from pyphi.macro import macro_tpms
from pyphi.macro.units import micro_unit
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from test.campaign.helpers import _run_all
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_ring
from test.golden.scale import one_step_tpms
from test.golden.scale import pair_units
from test.golden.scale import scale_case
from test.golden.scale import sparse_ring
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _asymmetric_3u_tpm() -> np.ndarray:
    """Asymmetric 3-unit state-by-unit TPM where states (0,0,0) and (1,1,1) differ."""
    return np.array(
        [
            [0.10, 0.20, 0.05],
            [0.85, 0.30, 0.15],
            [0.25, 0.75, 0.40],
            [0.90, 0.80, 0.70],
            [0.15, 0.35, 0.85],
            [0.60, 0.45, 0.90],
            [0.30, 0.85, 0.65],
            [0.95, 0.90, 0.95],
        ],
        dtype=np.float64,
    )


def _non_dyadic_large_substrate(n: int) -> Substrate:
    """N-unit sparse substrate with non-dyadic p0 and uniform 0.5 peers.

    Summing 2**(n-1) copies of p0 * 0.5**(n-1) via strided sequential
    accumulation drifts past 1e-13 starting at n = 14.
    """
    p0 = 0.026596993576865856
    factors = [np.array([[1.0 - p0, p0], [p0, 1.0 - p0]], dtype=np.float64)]
    parents_list: list[tuple[int, ...]] = [(0,)]
    for _i in range(1, n):
        factors.append(np.array([0.5, 0.5], dtype=np.float64))
        parents_list.append(())
    return Substrate.from_factors(factors, parents=parents_list)


# ---------------------------------------------------------------------------
# 1. Large-N numerical accumulation & extreme-scale stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [14, 16])
def test_large_n_marginalizers_and_macro_stay_normalized(n: int) -> None:
    """Core marginalizers and tau=1 macro TPMs stay well inside 1e-13 at N=14,16."""

    sub = _non_dyadic_large_substrate(n)
    state = (0,) * n
    with config.override(precision=13, progress_bars=False):
        sys1 = System(sub, state, subset=(0,))
        for tpm in (sys1.proper_cause_marginal, sys1.proper_effect_marginal):
            np.testing.assert_allclose(
                tpm.factor(0).sum(axis=-1), 1.0, rtol=0, atol=1e-14
            )

        tc1, te1 = one_step_tpms(sub, (micro_unit(0),), (state,))
        for tpm in (tc1, te1):
            np.testing.assert_allclose(
                tpm.factor(0).sum(axis=-1), 1.0, rtol=0, atol=1e-14
            )

        pairs = pair_units(n)
        tcp, tep = one_step_tpms(sub, pairs, (state,))
        for tpm in (tcp, tep):
            for k in range(n // 2):
                np.testing.assert_allclose(
                    tpm.factor(k).sum(axis=-1), 1.0, rtol=0, atol=1e-14
                )


def test_extreme_scale_dynamics_stays_finite() -> None:
    """Extreme finite transition probabilities stay sampleable without NaN/Inf."""
    eps = 1e-250
    sub = Substrate.from_factors(
        [np.array([[1.0 - eps, eps], [eps, 1.0 - eps]]), np.array([0.5, 0.5])],
        parents=[(0,), ()],
    )
    traj = dynamics.simulate(sub, (0, 0), timesteps=5, seed=0)
    assert len(traj) == 5
    assert all(len(s) == 2 for s in traj)


# ---------------------------------------------------------------------------
# 2. Axis-count and bit-width boundary cliffs (32->33, 63->64->100)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [33, 63, 64, 100])
def test_sparse_ring_boundary_sizes_across_32_and_63_unit_cliffs(n: int) -> None:
    """Sparse entry points behave cleanly across uint32 and 64-axis boundaries."""
    sub = sparse_ring(n)
    state = (0,) * n
    scope1 = CESScope.up_to_order(1)

    with config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        with config.override(mip_search="UPPER_BOUND"):
            est_sia = pyphi.estimate_analysis(sub, state, compute="sia")
            assert est_sia.system_solver is not None
            assert est_sia.system_solver.startswith("upper_bound")
            assert est_sia.system_partition_units > 0

        est_dist = pyphi.estimate_analysis(
            sub, state, compute="distinctions", scope=scope1, congruent=False
        )
        assert est_dist.mechanisms == n
        assert est_dist.specified_state_evaluations is None

        # Compact local repertoires handle N >= 64 without hitting NumPy's axis cap.
        dist_res = pyphi.analyze(
            sub, state, compute="distinctions", scope=scope1, congruent=False
        )
        total_dist_phi = sum(float(d.phi) for d in dist_res)
        assert np.isfinite(total_dist_phi)
        assert total_dist_phi > 0.0

        # Proper-subset SIA matches across <= 63 and >= 64 units.
        sub_res = pyphi.analyze(sub, state, subset=(0, 1, 2), compute="sia")
        assert np.isfinite(sub_res.phi)
        assert sub_res.phi >= 0.0

        if n == 33:
            # Crosses 32-bit partition masks cleanly.
            with config.override(mip_search="UPPER_BOUND"):
                ub_res = pyphi.analyze(sub, state, compute="sia")
                assert np.isfinite(ub_res.phi)
                assert len(ub_res.partition.indices) == 33
        elif n >= 64:
            # Whole-substrate exact SIA fails early with the 63-unit guard.
            with pytest.raises(ValueError, match=r"at most 63 substrate units.*subtpm"):
                System(sub, state).sia()


@pytest.mark.parametrize(("n", "search"), [(10, "EXACT"), (26, "UPPER_BOUND")])
def test_majority_ring_matches_its_closed_form(n: int, search: str) -> None:
    """φₛ of a ring in which all units are on and follow the majority of three.

    The minimum partition cuts the ring in two halves. Each of the four units at the
    cuts then has one of its inputs averaged over both states.
    """
    all_on = 1 / (1 + math.exp(-12))
    one_off = 1 / (1 + math.exp(-4))
    loss = 4 * math.log2(all_on / ((all_on + one_off) / 2))
    # The sum over all past states is the trace of a power of the transfer matrix.
    transfer = np.zeros((4, 4))
    for a, b, c in np.ndindex(2, 2, 2):
        spins = 2 * (a + b + c) - 3
        transfer[2 * a + b, 2 * b + c] = 1 / (1 + math.exp(-4 * spins))
    effect = all_on**n
    cause = effect / np.trace(np.linalg.matrix_power(transfer, n))
    differentiation = -n * math.log2(all_on)
    phi = min(cause * loss, effect * loss, differentiation)

    state = (1,) * n
    with config.override(**presets.iit4_2026, mip_search=search, parallel=False):
        sia = System(majority_ring_substrate(n), state).sia()
    assert sia.system_state.cause.state == sia.system_state.effect.state == state
    assert sia.partition.num_connections_cut() == 2 * (n // 2) ** 2
    assert sia.phi == pytest.approx(phi, rel=1e-9)
    assert sia.normalized_phi == pytest.approx(phi / (2 * (n // 2) ** 2), rel=1e-9)
    if search == "UPPER_BOUND":
        assert sia.specified_state_certified is True


def test_first_of_three_tied_combinations_is_chosen() -> None:
    """The best of 3,234,816 combinations of tied distinctions in a ring of five."""
    resolved, score = scale_case("composition")()
    assert resolved.resolution_method == "exact"
    assert score == pytest.approx(1796.7487222862676, rel=1e-13)
    whole = next(d for d in resolved if len(d.mechanism) == 5)
    assert (whole.cause.purview, whole.effect.purview) == ((0, 1, 3), (0, 1, 2, 4))


def test_subset_sia_past_63_units_matches_63_unit_ring() -> None:
    """Compact proper_cause_marginal past 63u gives the same phi as full-rank 63u."""
    with config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        res63 = pyphi.analyze(
            sparse_ring(63), (0,) * 63, subset=(0, 1, 2), compute="sia"
        )
        res64 = pyphi.analyze(
            sparse_ring(64), (0,) * 64, subset=(0, 1, 2), compute="sia"
        )
        assert res64.phi == pytest.approx(res63.phi, rel=0, abs=1e-13)


# ---------------------------------------------------------------------------
# 3. Adversarial-but-valid inputs across public entry points
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alphabet", [(1, 0), (-1, 1)])
def test_nonpositional_integer_labels_survive_full_pipeline(
    alphabet: tuple[int, int], tmp_path: Path
) -> None:
    """Custom integer state labels never get re-coerced as positional indices."""
    tpm = _asymmetric_3u_tpm()
    canonical = Substrate(tpm, unit_labels=("A", "B", "C"))
    labeled = Substrate(tpm, state_space=alphabet, unit_labels=("A", "B", "C"))

    pos_state = (1, 0, 1)
    lbl_state = tuple(alphabet[i] for i in pos_state)
    pos_next = (0, 1, 0)
    lbl_next = tuple(alphabet[i] for i in pos_next)

    with config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        ref = pyphi.analyze(canonical, pos_state)
        got = pyphi.analyze(labeled, lbl_state)
        assert got.phi == pytest.approx(ref.phi, rel=0, abs=1e-14)
        assert got.big_phi == pytest.approx(ref.big_phi, rel=0, abs=1e-14)

        # Save / load round-trip preserves exact values and state identity.
        saved = tmp_path / "labeled.json"
        pyphi.save(got, saved)
        reloaded = pyphi.load(saved)
        assert reloaded.phi == pytest.approx(ref.phi, rel=0, abs=1e-14)
        assert reloaded.big_phi == pytest.approx(ref.big_phi, rel=0, abs=1e-14)

        # Sweep over labeled states matches canonical sweep.
        sw_ref = pyphi.sweep(canonical, states=[pos_state, pos_next], compute="sia")
        sw_got = pyphi.sweep(labeled, states=[lbl_state, lbl_next], compute="sia")
        assert [r.phi for r in sw_got] == pytest.approx(
            [r.phi for r in sw_ref], rel=0, abs=1e-14
        )

        # Transition probability and trajectory simulation agree.
        t_ref = Transition(canonical, pos_state, pos_next, (0, 1, 2), (0, 1, 2))
        t_got = Transition(labeled, lbl_state, lbl_next, (0, 1, 2), (0, 1, 2))
        rep_ref = t_ref.effect_repertoire((0,), (1, 2))
        rep_got = t_got.effect_repertoire((0,), (1, 2))
        assert t_got.state_probability(Direction.EFFECT, rep_got, (1, 2)) == (
            pytest.approx(
                t_ref.state_probability(Direction.EFFECT, rep_ref, (1, 2)),
                rel=0,
                abs=1e-14,
            )
        )
        traj_ref = dynamics.simulate(canonical, pos_state, timesteps=4, seed=11)
        traj_got = dynamics.simulate(labeled, lbl_state, timesteps=4, seed=11)
        assert list(traj_got) == list(traj_ref)
        # Replaying simulated _StateIndices on a labeled substrate must not
        # re-interpret positional indices as labels.
        replay_ref = pyphi.sweep(canonical, states=traj_ref, compute="sia")
        replay_got = pyphi.sweep(labeled, states=traj_got, compute="sia")
        assert [r.phi for r in replay_got] == pytest.approx(
            [r.phi for r in replay_ref], rel=0, abs=1e-14
        )

        # Binary macro_tpms accepts reversed integer labels without flipping states.
        if set(alphabet) == {0, 1}:
            u = (MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),)
            tc_ref, te_ref = macro_tpms(canonical, u, (pos_state,))
            tc_got, te_got = macro_tpms(labeled, u, (lbl_state,))
            np.testing.assert_allclose(
                tc_got.factor(0), tc_ref.factor(0), rtol=0, atol=1e-14
            )
            np.testing.assert_allclose(
                te_got.factor(0), te_ref.factor(0), rtol=0, atol=1e-14
            )


@pytest.mark.parametrize(
    ("preset", "mech", "purv"),
    [
        (IIT_4_CONFIG, (1,), (0, 2)),
        (IIT_3_CONFIG, (2,), (0, 1)),
    ],
)
def test_one_shot_iterators_match_tuples_across_public_queries(
    preset, mech: tuple[int, ...], purv: tuple[int, ...]
) -> None:
    """One-shot iterators give bit-identical results to tuples everywhere."""
    labels = ("A", "B", "C")
    mech_lbls = tuple(labels[i] for i in mech)
    purv_lbls = tuple(labels[i] for i in reversed(purv))
    with preset, config.override(parallel=False, progress_bars=False):
        sys_basic = System(examples.basic_substrate(), (1, 1, 0))

        # Paired formalism queries and System methods.
        expected_phi = formalism.phi(sys_basic, mech, purv)
        assert expected_phi > 0
        assert formalism.phi(sys_basic, iter(mech), iter(purv)) == expected_phi
        assert sys_basic.phi(iter(mech_lbls), iter(purv_lbls)) == expected_phi

        expected_max = formalism.phi_max(sys_basic, mech)
        assert expected_max > 0
        assert formalism.phi_max(sys_basic, iter(mech)) == expected_max
        assert sys_basic.phi_max(iter(mech_lbls)) == expected_max

        # Shared iterator passed as both mechanism and purview.
        expected_shared = sys_basic.phi((0, 1, 2), (0, 1, 2))
        shared = iter((0, 1, 2))
        assert sys_basic.phi(shared, shared) == expected_shared

        # Direction iterator in IIT 4.0 sia() and purview iterator in distinction().
        if preset is IIT_4_CONFIG:
            expected_sia = sys_basic.sia(directions=(Direction.CAUSE, Direction.EFFECT))
            iter_sia = sys_basic.sia(
                directions=iter((Direction.CAUSE, Direction.EFFECT))
            )
            assert iter_sia.phi == expected_sia.phi

        purviews = ((0,), (1,), purv)
        expected_d = formalism.distinction(sys_basic, mech, purviews=purviews)
        iter_d = formalism.distinction(sys_basic, mech, purviews=iter(purviews))
        assert iter_d.phi == expected_d.phi


def test_numpy_scalars_and_duplicate_scopes_survive_analysis_and_campaign(
    tmp_path: Path,
) -> None:
    """NumPy scalar states/labels and duplicate scopes normalize and round-trip."""
    sub = examples.basic_substrate()
    np_state = tuple(np.int64(v) for v in (1, 1, 0))
    dedup_scope = CESScope(
        mechanisms=AxisScope(explicit=(("A",), ("B",), ("A", "B"))),
        cause_purviews=AxisScope(explicit=(("A",), ("B",), ("A", "C"))),
        effect_purviews=AxisScope(explicit=(("A",), ("B",), ("A", "C"))),
    )
    dup_scope = CESScope(
        mechanisms=AxisScope(
            explicit=(
                (np.str_("A"),),
                (np.str_("A"),),
                (np.str_("B"),),
                (np.str_("B"), np.str_("A")),
            )
        ),
        cause_purviews=AxisScope(
            explicit=((0,), ("A",), ("B",), ("C", "A"), ("A", "C"))
        ),
        effect_purviews=AxisScope(
            explicit=((0,), ("A",), ("B",), ("C", "A"), ("A", "C"))
        ),
    )

    with config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        a = pyphi.analyze(sub, (1, 1, 0), scope=dedup_scope)
        b = pyphi.analyze(sub, np_state, scope=dup_scope)
        assert b.big_phi == pytest.approx(a.big_phi, rel=0, abs=1e-14)
        assert len(b.ces.distinctions) == len(a.ces.distinctions)

        # Campaign prepare_ces -> run -> collect preserves labeled AxisScope.
        camp_dir = tmp_path / "camp"
        status = campaign.prepare_ces(
            sub,
            states=np_state,
            formalisms="IIT_4_0_2026",
            scope=dup_scope,
            directory=camp_dir,
            units_per_job=1e9,
        )
        assert status.n_tasks >= 1
        _run_all(camp_dir)
        collected = campaign.collect_one(camp_dir)
        assert collected.big_phi == pytest.approx(a.big_phi, rel=0, abs=1e-14)


# ---------------------------------------------------------------------------
# 4. Zero-tolerance bound ordering & certificate soundness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "substrate_fn", "state"),
    [
        ("basic", examples.basic_substrate, (1, 1, 0)),
        ("grid3", examples.grid3_substrate, (1, 0, 0)),
        ("xor", examples.xor_substrate, (0, 0, 0)),
        ("rule110", examples.rule110_substrate, (0, 1, 1)),
        ("reducible", lambda: _non_dyadic_large_substrate(3), (0, 0, 0)),
        ("ring4_tied", lambda: noisy_copy_ring(4, eps=0.05)[0], (0, 0, 0, 0)),
    ],
)
@pytest.mark.parametrize(
    "preset_name,preset",
    [("iit4_2023", pyphi.iit4_2023), ("iit4_2026", pyphi.iit4_2026)],
)
def test_zero_tolerance_bound_ordering_and_certificates(
    name: str, substrate_fn, state: tuple[int, ...], preset_name: str, preset, tmp_path
) -> None:
    """Every upper/lower bound holds with zero slack and certificates persist."""
    sia = _check_bound_ordering(substrate_fn(), state, preset)
    out_path = tmp_path / f"{name}_{preset_name}.json"
    pyphi.save(sia, out_path)
    reloaded = pyphi.load(out_path)
    assert reloaded.specified_state_certified == sia.specified_state_certified
    assert reloaded.partition_score == sia.partition_score


@settings(max_examples=example_budget(10), deadline=None)
@given(data=st.data(), dense=st.booleans(), use_cap=st.booleans())
def test_certificates_on_reachable_transitions(data, dense, use_cap):
    substrate, _, state = data.draw(binary_transition(fully_connected=dense))
    preset = pyphi.iit4_2026 if use_cap else pyphi.iit4_2023
    _check_bound_ordering(substrate, state, preset)


def _check_bound_ordering(sub, state, preset):
    with config.override(**preset, parallel=False, progress_bars=False):
        exact = pyphi.analyze(sub, state)

        # (a) UPPER_BOUND MIP partition_score bounds exact partition_score from above
        # whenever both evaluate the same specified state.
        with config.override(mip_search="UPPER_BOUND"):
            ub = pyphi.analyze(sub, state, compute="sia")
        if (
            ub.system_state == exact.sia.system_state
            and ub.partition_score is not None
            and exact.sia.partition_score is not None
        ):
            assert ub.partition_score >= exact.sia.partition_score

        # (b) Analytical and measured upper bounds satisfy exact <= bound with 0 slack.
        n = sub.size
        assert exact.ces.big_phi <= float(iit4_bounds.big_phi_upper_bound(n))
        assert exact.ces.relations.sum_phi() <= float(
            iit4_bounds.sum_phi_relations_upper_bound(n)
        )
        assert exact.ces.big_phi <= float(
            iit4_bounds.big_phi_measured_bound(exact.ces.distinctions)
        )
        assert exact.ces.relations.sum_phi() <= float(
            iit4_bounds.sum_phi_relations_measured_bound(exact.ces.distinctions)
        )

        # (c) Scoped CES lower-bound flag is honest: when True, scoped <= exact.
        scoped_ces = pyphi.analyze(
            sub,
            state,
            scope=CESScope.up_to_order(1),
            compute="ces",
        )
        assert scoped_ces.distinctions.resolution_method in (
            "unique",
            "exhaustive",
            "exact",
            "equivalent",
            "greedy",
            "none",
        )
        if scoped_ces.big_phi_is_lower_bound:
            assert scoped_ces.big_phi <= exact.ces.big_phi

        return exact.sia


def test_certificate_flags_separate_positive_and_negative_cases(
    tmp_path: Path,
) -> None:
    """Both True and False/None certificate states are exercised so a
    permanently false or permanently true flag cannot pass vacuously."""
    ring4, st4 = noisy_copy_ring(4, eps=0.05)
    ring26, st26 = noisy_copy_ring(26, eps=0.05)
    with config.override(**pyphi.iit4_2026, parallel=False, progress_bars=False):
        # Scoped exact CES certifies a strict lower bound; unscoped CES is exact.
        scoped4 = pyphi.analyze(ring4, st4, scope=CESScope.up_to_order(1), compute="ces")
        full4 = pyphi.analyze(ring4, st4, compute="ces")
        assert scoped4.big_phi_is_lower_bound is True
        assert full4.big_phi_is_lower_bound is False
        assert scoped4.big_phi <= full4.big_phi

        # Factored UPPER_BOUND on a 26u ring certifies specified_state_certified=True;
        # exact solver leaves specified_state_certified=None. Both survive save/load.
        exact_sia = pyphi.analyze(ring4, st4, compute="sia")
        with config.override(mip_search="UPPER_BOUND"):
            ub26 = pyphi.analyze(ring26, st26, compute="sia")
        assert exact_sia.specified_state_certified is None
        assert ub26.specified_state_certified is True

        path_ub = tmp_path / "ub26.json"
        pyphi.save(ub26, path_ub)
        reloaded_ub = pyphi.load(path_ub)
        assert reloaded_ub.specified_state_certified is True
        assert reloaded_ub.partition_score == ub26.partition_score


# ---------------------------------------------------------------------------
# 5. Cost-estimator phase parity
# ---------------------------------------------------------------------------


def test_estimate_analysis_covers_all_active_phases_and_modes() -> None:
    """Cost estimates reflect congruent specified-state search, scope, and solver."""
    sub = sparse_ring(10)
    state = (0,) * 10
    scope1 = CESScope.up_to_order(1)

    with config.override(**pyphi.iit4_2026, progress_bars=False):
        est_congruent = pyphi.estimate_analysis(
            sub, state, compute="distinctions", scope=scope1, congruent=True
        )
        est_noncongruent = pyphi.estimate_analysis(
            sub, state, compute="distinctions", scope=scope1, congruent=False
        )
        assert est_congruent.specified_state_evaluations is not None
        assert est_congruent.specified_state_evaluations > 0
        assert est_noncongruent.specified_state_evaluations is None
        assert est_congruent.mechanisms == 10
        assert est_noncongruent.mechanisms == 10

        est_unscoped = pyphi.estimate_analysis(
            sub, state, compute="distinctions", congruent=False
        )
        assert est_unscoped.mechanisms > est_noncongruent.mechanisms

        est_exact = pyphi.estimate_analysis(sub, state, compute="sia")
        with config.override(mip_search="UPPER_BOUND"):
            est_ub = pyphi.estimate_analysis(sub, state, compute="sia")
        assert est_ub.system_solver is not None
        assert est_ub.system_solver.startswith("upper_bound")
        assert est_ub.system_partition_units < est_exact.system_partition_units
