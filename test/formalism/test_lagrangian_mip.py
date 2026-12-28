"""Verify exactness, tie/margin parity, and hard-case scaling of Lagrangian MIP search."""

from __future__ import annotations

import math
import warnings
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import estimate_analysis
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4 import _lagrangian_mip as lag
from pyphi.formalism.iit4 import _mask_mip
from pyphi.formalism.iit4 import _mechanism_mip as mip
from pyphi.formalism.iit4 import _separable_mip
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.state_specification import StateSpecification
from pyphi.warnings import MechanismFallbackWarning
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import mip_summary

# ---- helpers ----


def _xor_ring_substrate(
    n: int, *, eps: float = 0.1, sparse_cm: bool = False
) -> Substrate:
    """Build the n-unit 3-input noisy XOR ring from GitHub issue #161."""
    states = np.arange(1 << n, dtype=np.intp)
    bits = (states[:, None] >> np.arange(n, dtype=np.intp)[None, :]) & 1
    tpm = np.empty((1 << n, n), dtype=np.float64)
    cm = np.zeros((n, n), dtype=int) if sparse_cm else np.ones((n, n), dtype=int)
    for i in range(n):
        prev_u, next_u = (i - 1) % n, (i + 1) % n
        parity = bits[:, prev_u] ^ bits[:, i] ^ bits[:, next_u]
        tpm[:, i] = np.where(parity == 1, 1.0 - eps, eps)
        if sparse_cm:
            cm[prev_u, i] = cm[i, i] = cm[next_u, i] = 1
    return Substrate(tpm, cm=cm)


def _ising_substrate(
    n: int, *, beta: float = 0.8, all_to_all: bool = False
) -> Substrate:
    """Build a binary ferromagnetic Ising ring or all-to-all network."""
    states = np.arange(1 << n, dtype=np.intp)
    spins = 2.0 * ((states[:, None] >> np.arange(n, dtype=np.intp)[None, :]) & 1) - 1.0
    tpm = np.empty((1 << n, n), dtype=np.float64)
    if all_to_all:
        total = spins.sum(axis=1)
        scale = beta / n
        for i in range(n):
            field = scale * (total - spins[:, i]) + 0.15 * spins[:, i]
            tpm[:, i] = 1.0 / (1.0 + np.exp(-2.0 * field))
        return Substrate(tpm)
    cm = np.zeros((n, n), dtype=int)
    for i in range(n):
        prev_u, next_u = (i - 1) % n, (i + 1) % n
        field = beta * (spins[:, prev_u] + spins[:, i] + spins[:, next_u])
        tpm[:, i] = 1.0 / (1.0 + np.exp(-2.0 * field))
        cm[prev_u, i] = cm[i, i] = cm[next_u, i] = 1
    return Substrate(tpm, cm=cm)


def _regular_xor_expander_substrate(
    n: int, *, degree: int = 4, eps: float = 0.1, seed: int = 161
) -> Substrate:
    """Build a random d-regular noisy XOR expander."""
    rng = np.random.default_rng(seed)
    states = np.arange(1 << n, dtype=np.intp)
    bits = (states[:, None] >> np.arange(n, dtype=np.intp)[None, :]) & 1
    tpm = np.empty((1 << n, n), dtype=np.float64)
    cm = np.zeros((n, n), dtype=int)
    for i in range(n):
        parents = rng.choice(n, size=degree, replace=False)
        parity = np.zeros(1 << n, dtype=np.intp)
        for p in parents:
            parity ^= bits[:, p]
            cm[p, i] = 1
        tpm[:, i] = np.where(parity == 1, 1.0 - eps, eps)
    return Substrate(tpm, cm=cm)


def _mixed_kary_substrate(n: int, *, seed: int = 77) -> Substrate:
    """Build an n-unit mixed substrate with one ternary and n - 1 binary units."""
    rng = np.random.default_rng(seed)
    alphabets = (3,) + (2,) * (n - 1)
    cm = np.zeros((n, n), dtype=int)
    marginals: list[np.ndarray] = []
    for i, k in enumerate(alphabets):
        parents = sorted({(i - 1) % n, i, (i + 1) % n})
        for p in parents:
            cm[p, i] = 1
        shape = [alphabets[j] if cm[j, i] else 1 for j in range(n)] + [k]
        raw = rng.uniform(0.1, 0.9, size=shape)
        raw /= raw.sum(axis=-1, keepdims=True)
        marginals.append(np.broadcast_to(raw, (*alphabets, k)).copy())
    space = tuple(tuple(range(k)) for k in alphabets)
    return Substrate(marginals=marginals, state_space=space, cm=cm)


def _compare_result_against_tabulated(
    values: _kernels.MechanismFactors,
    direction: Direction,
    m: int,
    z: int,
    shortcircuit: bool,
) -> None:
    """Assert exact parity of ``_lagrangian_mip.search`` against ``_tabulated``."""
    ref = mip._tabulated(values, direction, m, z, shortcircuit)
    assert ref is not None
    ref_shared, ref_phi, ref_part, ref_complete, _, ref_inv = ref
    ref_ties, ref_norm = mip._select(
        values, ref_shared, ref_phi, lambda r: str(ref_part(r)).encode(), ref_inv
    )
    ref_winner = int(ref_ties[0])
    ref_tie_parts = tuple(ref_part(int(r)) for r in ref_ties)
    ref_nearest = (
        _kernels.nearest_rows(ref_norm, ref_winner)
        if ref_complete
        else np.empty(0, dtype=np.intp)
    )
    ref_runner_norm = (
        float(np.maximum(ref_norm[ref_nearest], 0.0).min()) if ref_nearest.size else None
    )

    raw = lag.search(values, direction, 1e-13, shortcircuit, None)
    assert raw is not None
    scored = mip._score_rows(
        values,
        raw.shared,
        raw.partitions.__getitem__,
        shortcircuit,
        last=_separable_mip.last_partition(m, z),
    )
    assert scored is not None
    got_shared, got_phi, got_part, scored_complete, _, _ = scored
    got_complete = scored_complete and raw.complete
    got_beyond = raw.beyond
    got_ties, got_norm = mip._select(
        values, got_shared, got_phi, lambda r: str(got_part(r)).encode()
    )
    got_winner = int(got_ties[0])
    got_tie_parts = tuple(got_part(int(r)) for r in got_ties)

    assert got_complete == ref_complete
    assert got_tie_parts == ref_tie_parts
    assert max(0.0, float(got_norm[got_winner])) == pytest.approx(
        max(0.0, float(ref_norm[ref_winner])), rel=1e-12, abs=1e-12
    )

    if ref_complete and ref_runner_norm is not None:
        got_nearest = _kernels.nearest_rows(got_norm, got_winner)
        if got_nearest.size:
            got_runner_norm = float(np.maximum(got_norm[got_nearest], 0.0).min())
        else:
            extra = got_beyond()
            assert extra is not None and len(extra) > 0
            # Map positional partitions back to rows in the full table to score.
            table = mip.joint_partition_table(m, z)
            part_to_row = {table.partition(i): i for i in range(len(table))}
            rows_idx = np.array([part_to_row[p] for p in extra], dtype=np.intp)
            got_runner_norm = float(np.maximum(ref_norm[rows_idx], 0.0).min())
        assert got_runner_norm == pytest.approx(ref_runner_norm, rel=1e-12, abs=1e-12)


# ---- 1. DP backend agreement ----


@pytest.mark.parametrize("s", [4, 6, 8, 10, 13])
@pytest.mark.parametrize("density", [0.02, 0.25, 0.9])
def test_dp_backends_agree_across_all_subsets(s: int, density: float) -> None:
    """Dense, sparse LSB, and primitive-layered DPs match bit-for-bit on all 2**s masks."""
    rng = np.random.default_rng(1000 * s + int(density * 100))
    n_sub = 1 << s
    psi = np.zeros(n_sub, dtype=np.float64)
    chosen = rng.random(n_sub) < density
    chosen[0] = False
    chosen[-1] = False
    psi[chosen] = -rng.uniform(0.01, 2.0, size=int(chosen.sum()))

    val_dense, dp_dense = lag._subset_dp_dense(psi, s)
    active = lag._nondominated_negative_masks(psi, s)
    val_sparse, dp_sparse = lag._subset_dp_sparse_lsb(psi, active, s)
    assert val_sparse == pytest.approx(val_dense, rel=0, abs=1e-13)
    np.testing.assert_allclose(dp_sparse, dp_dense, rtol=0, atol=1e-13)

    prim = lag._subset_dp_primitive(psi, s)
    if prim is not None:
        val_prim, dp_prim = prim
        assert val_prim == pytest.approx(val_dense, rel=0, abs=1e-13)
        np.testing.assert_allclose(dp_prim, dp_dense, rtol=0, atol=1e-13)


# ---- 2. Exhaustive small-table parity (positive, ties, reducible, preventative, k-ary) ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("shortcircuit", [False, True])
@pytest.mark.parametrize(("m", "z"), [(4, 4), (4, 5), (5, 4)])
def test_small_table_random_and_tied_parity(
    direction: Direction, shortcircuit: bool, m: int, z: int
) -> None:
    """Exact parity of optimal λ*, complete ties, and runner-up margin on small tables."""
    s, t = (z, m) if direction == Direction.CAUSE else (m, z)
    rng = np.random.default_rng(
        2026 + 31 * m + 7 * z + int(direction == Direction.CAUSE)
    )
    with IIT_4_CONFIG, config.override(precision=13):
        # 1. Generic dense positive table.
        f = rng.uniform(0.15, 0.75, size=(t, 1 << s))
        f[:, -1] = 0.85
        p = math.prod(f[:, -1].tolist())
        values = _kernels.MechanismFactors(f, 0.5, p, None)
        _compare_result_against_tabulated(values, direction, m, z, shortcircuit)

        # 2. Rotational symmetric table with multiple exact ties.
        bits = (np.arange(1 << s)[:, None] >> np.arange(s)[None, :]) & 1
        sym = np.empty((t, 1 << s), dtype=np.float64)
        for i in range(t):
            u, v = i % s, (i + 1) % s
            sym[i] = 0.25 + 0.3 * bits[:, u] + 0.25 * bits[:, v]
        sym[:, -1] = 0.85
        values_sym = _kernels.MechanismFactors(
            sym, 0.5, math.prod(sym[:, -1].tolist()), None
        )
        _compare_result_against_tabulated(values_sym, direction, m, z, shortcircuit)

        # 3. Mixed k-ary source alphabet.
        sizes = tuple(3 if i % 2 == 0 else 2 for i in range(s))
        values_kary = _kernels.MechanismFactors(f, 0.5, p, sizes)
        _compare_result_against_tabulated(values_kary, direction, m, z, shortcircuit)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
@pytest.mark.parametrize("shortcircuit", [False, True])
def test_small_table_reducible_unique_zero_and_preventative_parity(
    direction: Direction, shortcircuit: bool
) -> None:
    """Reducible pairs match exact ties, first-zero order, and unique-zero margin."""
    m, z = 4, 4
    s, t = 4, 4
    full = (1 << s) - 1
    with IIT_4_CONFIG, config.override(precision=13):
        # Case A: Unique exact-zero cut (positive runner-up margin when shortcircuit=False).
        f = np.full((t, 1 << s), 0.25, dtype=np.float64)
        f[:, -1] = 0.75
        if direction == Direction.EFFECT:
            # All 4 targets depend on sources {1, 2, 3}, ignoring source 0.
            f[:, full ^ 1] = 0.75
        else:
            # Target 0 is constant 0.75; targets 1..3 depend on all 4 sources.
            f[0, :] = 0.75
        values_unique = _kernels.MechanismFactors(f, 0.5, 0.75**t, None)
        _compare_result_against_tabulated(values_unique, direction, m, z, shortcircuit)

        # Case B: Preventative negative-loss cut (f[i, mask] > f[i, full] on a non-complete cut).
        f_prev = np.full((t, 1 << s), 0.35, dtype=np.float64)
        f_prev[:, -1] = 0.65
        f_prev[0, 0b0101] = 0.95
        f_prev[1, 0b0101] = 0.90
        f_prev[2, 0b1010] = 0.85
        f_prev[3, 0b1010] = 0.85
        values_prev = _kernels.MechanismFactors(f_prev, 0.5, 0.65**t, None)
        _compare_result_against_tabulated(values_prev, direction, m, z, shortcircuit)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_complete_cut_precedes_every_other_nonpositive_cut(direction: Direction) -> None:
    """Even a direct DP call must include the one-block mechanism split."""
    # Every target has probability 1/2 at the current input and 3/4
    # elsewhere. Releasing any input therefore increases its probability.
    kept = np.bitwise_count(np.arange(16)).astype(float)
    likelihood = 0.75 - 0.25 * np.exp2(kept - 4)
    values = _kernels.MechanismFactors(np.tile(likelihood, (4, 1)), 0.5, 0.5**4, None)
    with IIT_4_CONFIG:
        _compare_result_against_tabulated(values, direction, 4, 4, shortcircuit=True)


# ---- 3. Ryan-Foster bit-branching gap closure ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_ryan_foster_closes_integrality_gap_exactly(direction: Direction) -> None:
    """Adversarial fractional-dual table is closed exactly by Ryan-Foster branching."""
    s, t = 4, 4
    # 3 targets compete symmetrically over 3 overlapping pairs of 4 sources,
    # creating a classic fractional set-packing dual gap when mu_nodup is weak.
    f = np.full((t, 1 << s), 0.2, dtype=np.float64)
    f[:, -1] = 0.8
    pairs = [0b0011, 0b0110, 0b1100, 0b1001, 0b0101, 0b1010]
    for i in range(t):
        for j in range(3):
            f[i, pairs[(i + j) % len(pairs)]] = 0.72
    values = _kernels.MechanismFactors(f, 0.5, 0.8**t, None)
    with IIT_4_CONFIG, config.override(precision=13):
        _compare_result_against_tabulated(values, direction, 4, 4, False)
        _compare_result_against_tabulated(values, direction, 4, 4, True)


# ---- 4. Target-side dual (Primal-T, O(3**t)) ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_primal_t_matches_tabulated_and_solves_dense_14x4(direction: Direction) -> None:
    """Primal-T matches exhaustive ground truth on 5x4 and solves dense 14x4 cleanly."""
    rng = np.random.default_rng(9001 + int(direction == Direction.CAUSE))
    with IIT_4_CONFIG, config.override(precision=13):
        # Small exact parity check directly exercising _solve_primal_t + _backtrack_primal_t_rows.
        s, t = 5, 4
        f = rng.uniform(0.2, 0.75, size=(t, 1 << s))
        f[:, -1] = 0.85
        values = _kernels.MechanismFactors(f, 0.5, 0.85**t, None)
        offset, terms = values.log_costs()
        terms[0] += offset
        weights = values.source_weights()
        res = lag.search(values, direction, 1e-13, False, None)
        assert res is not None
        phi = values.signed_phi(res.shared)
        assert phi is not None
        lam = float(values.signed_normalized_phi(phi, res.shared).min())
        reduced_lam = terms - lam * weights
        c0_lam = math.fsum(reduced_lam[:, 0].tolist())
        delta_lam = reduced_lam - reduced_lam[:, :1]
        st, _, _, _, pt_lam = lag._solve_primal_t(
            delta_lam, c0_lam, s, direction == Direction.CAUSE, tol=1e-11
        )
        assert st == "certified" and pt_lam is not None
        reduced = terms - (lam * (1.0 + 1e-9) + 1e-11) * weights
        c0 = math.fsum(reduced[:, 0].tolist())
        delta = reduced - reduced[:, :1]
        pt_thr = lag._primal_t_state_at(
            delta, pt_lam.nu, s, direction == Direction.CAUSE
        )
        pt_rows = lag._backtrack_primal_t_rows(
            pt_thr, delta, c0, s, 1e-11, cause=direction == Direction.CAUSE
        )
        assert {tuple(r) for r in res.shared.tolist()} <= pt_rows

        # Random 14x4 table.
        s_big, t_big = 14, 4
        f_big = rng.uniform(0.3, 0.75, size=(t_big, 1 << s_big))
        f_big[:, -1] = 0.85
        vals_big = _kernels.MechanismFactors(f_big, 0.5, 0.85**t_big, None)
        got = lag.search(vals_big, direction, 1e-13, False, None)
        assert got is not None and got.complete
        assert got.beyond() is not None


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_dense_runner_up_retains_every_eight_source_block(direction) -> None:
    """Exercise the target-side DP with more than 2,048 competing masks."""
    # Only target 0 benefits from a proper block. Every eight-source
    # block beats the complete cut, with the low eight bits best. The
    # remaining targets maximize the denominator by keeping no inputs.
    f = np.full((4, 1 << 14), 0.25)
    f[:, -1] = 0.5
    f[0, np.bitwise_count(np.arange(1 << 14)) == 8] = 7 / 16
    f[0, 255] = 29 / 64
    values = _kernels.MechanismFactors(f, 0.5, 0.5**4, None)
    with IIT_4_CONFIG:
        result = lag.search(values, direction, 1e-13, False, None)
        assert result is not None and result.complete
        np.testing.assert_array_equal(result.shared, [[255, 0, 0, 0]])
        rivals = result.beyond()
    expected = set(combinations(range(14), 8)) - {tuple(range(8))}
    assert rivals is not None and len(rivals) == len(expected)
    source = 0 if direction == Direction.EFFECT else 1
    for partition in rivals:
        retained = [part for part in partition if all(part)]
        assert len(retained) == 1 and retained[0][1 - source] == (0,)
        expected.remove(retained[0][source])
    assert not expected


# ---- 5. Cutoff pruning ----


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_lagrangian_cutoff_ratio(direction: Direction) -> None:
    """A strict cutoff above the true minimum raises BelowCutoff."""
    n = 11
    f = np.full((4, 1 << n), 0.25, dtype=np.float64)
    f[:, -1] = 0.75
    f[0, 0b111] = 0.65
    f[1, 0b111] = 0.65
    f[2, 0b111000] = 0.65
    f[3, 0b111000] = 0.65
    values = _kernels.MechanismFactors(f, 0.5, 0.75**4, None)
    with IIT_4_CONFIG, config.override(precision=13):
        res = lag.search(values, direction, 1e-13, False, None)
        assert res is not None
        phi = values.signed_phi(res.shared)
        assert phi is not None
        lam = float(values.signed_normalized_phi(phi, res.shared).min())
        with pytest.raises(_separable_mip.BelowCutoff):
            lag.search(values, direction, 1e-13, False, lam + 1e-4)
        res_ok = lag.search(values, direction, 1e-13, False, lam - 1e-4)
        assert res_ok is not None


# ---- 7. Issue #161: 12-unit 3-input XOR ring end-to-end regressions ----


@pytest.mark.parametrize("sparse_cm", [False, True])
@pytest.mark.parametrize("shortcircuit", [True, False])
def test_issue_161_xor_ring_12_whole_and_hard_orbits_no_fallback(
    sparse_cm: bool, shortcircuit: bool
) -> None:
    """Issue #161 12-unit XOR ring solves 12x12, 11x9, 9x11, and 12x6 without fallback."""
    sub = _xor_ring_substrate(12, eps=0.1, sparse_cm=sparse_cm)
    state = (0,) * 12
    all12 = tuple(range(12))

    with (
        IIT_4_CONFIG,
        warnings.catch_warnings(),
        config.override(
            precision=13,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=shortcircuit,
            mip_search="EXACT",
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, state, compute="ces")
        system = System(sub, state)

        # 12x12 CAUSE & EFFECT: exact 6-fold rotational ties, margin == 0.0.
        for direction in (Direction.CAUSE, Direction.EFFECT):
            ria = system.find_mip(direction, all12, all12)
            assert ria.phi > 0.0
            assert ria.normalized_phi is not None and ria.normalized_phi > 0.0
            assert len(ria.partition_ties) == 6
            assert ria.partition_margin == 0.0

        # 11x9 EFFECT and 9x11 CAUSE: contiguous 9-unit interior has all 11 parents.
        eff_11_9 = system.find_mip(
            Direction.EFFECT, tuple(range(11)), tuple(range(1, 10))
        )
        assert eff_11_9.phi > 0.0
        assert eff_11_9.partition_margin is not None

        cause_9_11 = system.find_mip(
            Direction.CAUSE, tuple(range(1, 10)), tuple(range(11))
        )
        assert cause_9_11.phi > 0.0
        assert cause_9_11.partition_margin is not None

        # 12x6 EFFECT: reducible non-dyadic single-component zero family
        # (4 free mechanism units -> 2^4 - 1 = 15 exact zero ties).
        eff_12_6 = system.find_mip(Direction.EFFECT, all12, tuple(range(6)))
        assert eff_12_6.phi == 0.0
        if not shortcircuit:
            assert len(eff_12_6.partition_ties) == 15
            assert eff_12_6.partition_margin == 0.0
        else:
            assert eff_12_6.partition_margin is None
            assert len(eff_12_6.partition_ties) == 1


def test_issue_161_xor_ring_12_find_mice_no_fallback() -> None:
    """find_mice over 12-unit purviews on #161 succeeds cleanly without fallback."""
    sub = _xor_ring_substrate(12, eps=0.1, sparse_cm=False)
    state = (0,) * 12
    all12 = tuple(range(12))
    purviews = [all12, tuple(range(11)), tuple(range(1, 12)), tuple(range(6))]
    with (
        IIT_4_CONFIG,
        warnings.catch_warnings(),
        config.override(
            precision=13,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=True,
            mip_search="EXACT",
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, state, compute="ces")
        system = System(sub, state)
        mice_c = system.find_mice(Direction.CAUSE, all12, purviews=purviews)
        mice_e = system.find_mice(Direction.EFFECT, all12, purviews=purviews)
        assert mice_c.phi > 0.0
        assert mice_e.phi > 0.0
        assert mice_c.purview == all12
        assert mice_e.purview == all12


# ---- 8. Hard 10-12u Ising, dense all-to-all, XOR expander, and mixed k-ary ----


def test_ising_10_agrees_between_lagrangian_and_separable() -> None:
    """At s = 10, Lagrangian DP agrees exactly with _separable_mip on 10x10 Ising."""
    sub = _ising_substrate(10, beta=0.8, all_to_all=False)
    state = (0,) * 10
    all10 = tuple(range(10))
    with (
        IIT_4_CONFIG,
        config.override(
            precision=13,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=False,
            mip_search="EXACT",
        ),
    ):
        system = System(sub, state)
        for direction in (Direction.CAUSE, Direction.EFFECT):
            spec = system.intrinsic_specification(
                direction,
                all10,
                all10,
                specification_measure=generalized_intrinsic_difference,
            )
            st = spec.ties[0]
            rep = system.repertoire(direction, all10, all10)
            vals = mip.mechanism_factors(
                system, direction, all10, all10, tuple(st.state), rep
            )

            got_lag = mip._score_lagrangian(
                vals, direction, 10, 10, 1e-13, False, None, None
            )
            sep = _separable_mip.Search(vals, direction, 10, 10, 1e-13)
            got_sep = mip._score_separable(sep, False, None, None)
            assert got_lag is not None and got_sep is not None

            lag_part = got_lag[2]
            sep_part = got_sep[2]
            lag_ties, lag_norm = mip._select(
                vals, got_lag[0], got_lag[1], lambda r, p=lag_part: str(p(r)).encode()
            )
            sep_ties, sep_norm = mip._select(
                vals, got_sep[0], got_sep[1], lambda r, p=sep_part: str(p(r)).encode()
            )
            assert tuple(got_lag[2](int(r)) for r in lag_ties) == tuple(
                got_sep[2](int(r)) for r in sep_ties
            )
            assert float(lag_norm[int(lag_ties[0])]) == pytest.approx(
                float(sep_norm[int(sep_ties[0])]), rel=1e-13, abs=1e-13
            )


@pytest.mark.parametrize(
    "kind", ["ising_ring_12", "ising_dense_12", "xor_expander_12", "mixed_kary_11"]
)
def test_hard_large_families_solve_without_fallback(kind: str) -> None:
    """Ising rings, dense all-to-all Ising, XOR expanders, and mixed k-ary examples resolve."""
    if kind == "ising_ring_12":
        sub = _ising_substrate(12, beta=0.8, all_to_all=False)
        n, m_len, z_len = 12, 12, 12
    elif kind == "ising_dense_12":
        sub = _ising_substrate(12, beta=0.8, all_to_all=True)
        n, m_len, z_len = 12, 12, 12
    elif kind == "xor_expander_12":
        sub = _regular_xor_expander_substrate(12, degree=4, eps=0.1, seed=161)
        n, m_len, z_len = 12, 12, 12
    else:
        sub = _mixed_kary_substrate(11, seed=77)
        n, m_len, z_len = 11, 11, 4

    state = (0,) * n
    m = tuple(range(m_len))
    z = tuple(range(z_len))
    with (
        IIT_4_CONFIG,
        warnings.catch_warnings(),
        config.override(
            precision=13,
            parallel=False,
            progress_bars=False,
            shortcircuit_sia=True,
            mip_search="EXACT",
        ),
    ):
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, state, compute="ces")
        system = System(sub, state)
        ria_e = system.find_mip(Direction.EFFECT, m, z)
        ria_c = system.find_mip(Direction.CAUSE, z, m)
        assert ria_e.phi >= 0.0
        assert ria_c.phi >= 0.0
        if kind != "mixed_kary_11":
            assert ria_e.phi > 0.0
            assert ria_c.phi > 0.0


def test_effect_rival_cannot_keep_the_entire_mechanism(monkeypatch) -> None:
    """An illegal trial retaining all sources would erase the margin."""
    n = 11
    states = np.arange(1 << n)
    full = (1 << n) - 1
    on = np.full((1 << n, n), 0.75)
    on[:, 2] = 0.25 + 0.5 * ((states >> 1) == (full >> 1)) + 0.125 * (states == full)
    sub = Substrate(on)
    state = (1,) * n

    def decline(*args, **kwargs):
        raise _separable_mip.TooManyPartitions

    monkeypatch.setattr(mip, "_score_masks", decline)
    with IIT_4_CONFIG, config.override(parallel=False), warnings.catch_warnings():
        warnings.simplefilter("error", MechanismFallbackWarning)
        estimate_analysis(sub, state, compute="ces")
        result = System(sub, state).find_mip(
            Direction.EFFECT, tuple(range(n)), tuple(range(4))
        )

    # Only target 2 depends on the inputs. Keeping all but source 0 gives
    # likelihood 13/16 instead of 14/16. Each nearest rival connects that
    # spare source to one other target, lowering the capacity by one.
    raw = 0.875 * 0.75**3 * math.log2(14 / 13)
    norm = raw / (3 * n + 1)
    assert result.normalized_phi == pytest.approx(norm, rel=0, abs=1e-15)
    assert result.partition_margin == pytest.approx(
        raw / (3 * n) - norm, rel=0, abs=1e-15
    )


def test_cause_rivals_must_split_the_mechanism_even_with_unused_blocks() -> None:
    """Check assignments to one or both of two complementary input blocks."""
    blocks = (0b1011, 0b0100)
    table = mip.joint_partition_table(4, 4)
    expected = {
        tuple(row) for row in table.purview_of.tolist() if set(row) <= {0, *blocks}
    }
    rows = lag._enumerate_assignments_for_packing(
        np.zeros((4, 16)),
        blocks,
        0.0,
        cause=True,
        require_all_used=False,
        max_rows=len(table),
    )
    assert (0, 0, 0, 0) in expected
    assert set(rows) == expected


def test_branch_bound_collects_every_full_source_cause_tie() -> None:
    """Retaining both sources saves one per target, with at most three retained."""
    delta = np.tile([0.0, 0.0, 0.0, -1.0], (4, 1))
    closed, best, witness, rows = lag._ryan_foster_close(
        delta, 3.0, 2, True, forbidden=frozenset(), tol=0.0, collect_budget=0.0
    )
    assert closed and best == 0
    assert rows == {tuple(0 if i == j else 3 for i in range(4)) for j in range(4)}
    assert witness in rows


def test_runner_up_budget_applies_across_exclusion_cases(monkeypatch) -> None:
    """Count the union of rivals on the winning and unused source blocks."""
    f = np.tile([0.25, 0.25, 0.25, 0.5], (4, 1))
    f[0, 1] = 0.5
    values = _kernels.MechanismFactors(f, 0.5, 0.5**4, None)
    with IIT_4_CONFIG:
        result = lag.search(values, Direction.EFFECT, 1e-13, False, None)
        assert result is not None
        np.testing.assert_array_equal(result.shared, [[1, 0, 0, 0]])
        # The complete cut and each way to attach one more target to
        # either source all have normalized loss 1/4.
        monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 7)
        rivals = result.beyond()
        assert rivals is not None and len(rivals) == 7
        monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 6)
        assert result.beyond() is None

        # A dual that cannot certify the bound supplies no margin.
        monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 7)
        monkeypatch.setattr(lag, "_MAX_DUAL_ITERS", 0)
        assert result.beyond() is None
        with pytest.raises(_separable_mip.TooManyPartitions):
            lag.search(values, Direction.EFFECT, 1e-13, False, None)


def test_complete_cut_rivals_need_a_second_ratio_iteration() -> None:
    """The best change at the winning ratio can lose at the runner-up ratio."""
    f = np.full((4, 16), 0.25)
    f[:, [1, 2, 4, 8]] = 3 / 16
    f[:, 7] = 77 / 256
    f[:, -1] = 0.5
    values = _kernels.MechanismFactors(f, 0.5, 0.5**4, None)
    # In units of selectivity, mask 7 adds 3/4 - log2(77/64) < 1/2
    # at the winning ratio 4/16. A pair adds 1/2 but retains one fewer
    # link, so 4/14 beats (4 - log2(77/64))/13 after renormalizing.
    with IIT_4_CONFIG:
        result = lag.search(values, Direction.EFFECT, 1e-13, False, None)
        assert result is not None
        np.testing.assert_array_equal(result.shared, [[0, 0, 0, 0]])
        table = mip.joint_partition_table(4, 4)
        sizes = np.bitwise_count(table.mechanism_of)
        pairs = np.flatnonzero((sizes.sum(axis=1) == 2) & (sizes.max(axis=1) == 2))
        assert len(pairs) == 24
        assert result.beyond() == tuple(table.partition(i) for i in pairs)


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_first_zero_on_last_partition_has_a_margin(direction) -> None:
    """Stopping on the last of 2,085 cuts still completes the sweep."""
    # At all ones, each target has likelihood 48/64 given all inputs or
    # its reverse-indexed input alone, and 47/64 for every other subset.
    # The only zero is the last partition, four reversed singleton pairs.
    odd = np.bitwise_count(np.arange(16)) % 2
    on = np.tile((48.0 - 2 * odd)[:, None], (1, 4))
    on[0] -= 8
    on[[8, 4, 2, 1], np.arange(4)] += 8
    units = tuple(range(4))
    state = (1,) * 4
    specified = StateSpecification(direction, units, state, 0.0, None, None)
    with IIT_4_CONFIG, config.override(parallel=False, shortcircuit_sia=True):
        substrate = Substrate(on / 64)

        def run():
            system = System(substrate, state)
            return system.find_mip(direction, units, units, state=specified)

        reference = run()
        assert reference.phi == 0
        assert reference.partition_margin > 0
        # Route this tabulatable pair through the large-pair fallback.
        with (
            patch.object(mip, "SEARCH_ABOVE_PARTITIONS", 0),
            patch.object(_mask_mip, "supports", return_value=True),
            patch.object(
                mip, "_score_masks", side_effect=_separable_mip.TooManyPartitions
            ),
            patch.object(lag, "search", wraps=lag.search) as search,
        ):
            result = run()
            search.assert_called_once()
            # Exhaust the prefix budget before the last cut. The caller
            # must restart with the complete table to recover the margin.
            with (
                patch.object(lag, "_MAX_PREFIX_NODES", 1),
                patch.object(mip, "_tabulated", wraps=mip._tabulated) as fallback,
            ):
                retried = run()
                fallback.assert_called_once()
        assert mip_summary(result) == mip_summary(reference)
        assert mip_summary(retried) == mip_summary(reference)


def test_partial_branch_collection_cannot_certify_ties(monkeypatch) -> None:
    """The complete cut fits the budget but is only one of many qualifying rows."""
    delta = np.tile([0.0, -1.0, -1.0, 0.0], (4, 1))
    monkeypatch.setattr(lag, "_MAX_BNB_NODES", 1)
    closed, _, _, partial = lag._ryan_foster_close(
        delta, 0.0, 2, True, forbidden=frozenset(), tol=0.0, collect_budget=0.0
    )
    expected = set(map(tuple, mip.joint_partition_table(4, 2).purview_of.tolist()))
    assert not closed
    assert (0, 0, 0, 0) in partial < expected


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_crowded_normalized_ties_require_an_exact_rate(direction, monkeypatch) -> None:
    """A second cut proves a zero margin only under the uniform-rate certificate."""
    f = np.tile([0.125, 0.25, 0.25, 0.5], (4, 1))
    values = _kernels.MechanismFactors(f, 0.5, 0.5**4, None)
    m, z = (4, 2) if direction == Direction.CAUSE else (2, 4)
    monkeypatch.setattr(_separable_mip, "MAX_COLLECTED", 2)
    with IIT_4_CONFIG:
        # Each severed link halves one likelihood. The raw score selects
        # the complete cut and every other cut ties its normalized score.
        _compare_result_against_tabulated(values, direction, m, z, False)
        with pytest.raises(_separable_mip.TooManyPartitions):
            lag.search(
                values, direction, 1e-13, False, None, strategy=("NORMALIZED_PHI",)
            )

        # A single ULP step stays within REL_TIE_TOL, so all cuts still tie
        # on normalized φ and the uniform-rate certificate matches tabulated.
        f[0, 1] = np.nextafter(0.25, 1.0)
        _compare_result_against_tabulated(values, direction, m, z, False)

        # A perturbation outside REL_TIE_TOL invalidates the common rate.
        f[0, 1] = 0.25 * (1.0 + 1e-13)
        with pytest.raises(_separable_mip.TooManyPartitions):
            lag.search(values, direction, 1e-13, False, None)

        # Every cut is now a raw zero. Only a truncated sweep may stop
        # at the complete cut without collecting the remaining ties.
        f.fill(0.5)
        with pytest.raises(_separable_mip.TooManyPartitions):
            lag.search(values, direction, 1e-13, False, None)
        _compare_result_against_tabulated(values, direction, m, z, True)
