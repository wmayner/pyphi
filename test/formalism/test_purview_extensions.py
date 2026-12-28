"""Tests of exact IIT 4.0 searches with unlinked purview units.

For a fixed state the larger purview has a bound from its linked subset.
The specified state can change. Compare complete searches against both
the zero filter alone and the original search, including every margin
and the serialized ties.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import serialize
from pyphi.conf import presets
from pyphi.core import repertoire_algebra as ra
from pyphi.formalism import queries
from pyphi.formalism.iit4 import _dependence
from pyphi.formalism.iit4 import _mechanism_mip
from pyphi.formalism.iit4 import _purview_extensions
from pyphi.macro import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.state_specification import StateSpecification
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG
from test.formalism.test_dependence import report
from test.formalism.test_dependence import rule_substrate
from test.formalism.test_dependence import xor_ring

CAUSE, EFFECT = Direction.CAUSE, Direction.EFFECT
QUIET = {"progress_bars": False, "parallel": False}

# These are averages over the mechanism's states or follow from them. Their last bits
# depend on the other purviews that are evaluated together with this one.
AVERAGED = {
    "unconstrained_repertoire",
    "intrinsic_specification",
    "runner_up_intrinsic_specification",
}


def _exact_fields(value):
    """Return everything that is saved of a result, without the averages."""
    if isinstance(value, dict):
        return {k: _exact_fields(v) for k, v in value.items() if k not in AVERAGED}
    return [_exact_fields(v) for v in value] if isinstance(value, list) else value


def _without_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable extension bounds, retaining the zero filter."""
    monkeypatch.setattr(_dependence, "purview_extensions", lambda *_a, **_kw: {})


def _unfiltered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable both reductions."""
    monkeypatch.setattr(_dependence, "applies", lambda _s: False)
    monkeypatch.setattr(_dependence, "purview_extensions", lambda *_a, **_kw: {})


def _unlinked_effect_factor(p0: float, delta: float) -> np.ndarray:
    """Two-parent binary factor (m0, aux) whose uniform average over ``aux``
    is ``[p0, 1 - p0]`` regardless of ``m0``, while ``m0 -> u`` is a genuine
    edge in ``tpm.infer_cm()``."""
    hi = [p0 + delta, 1.0 - (p0 + delta)]
    lo = [p0 - delta, 1.0 - (p0 - delta)]
    return np.array([[hi, lo], [lo, hi]], dtype=float)


def _xor_ring_6_with_cause_extension() -> tuple[
    Substrate, tuple[int, ...], tuple[int, ...]
]:
    """6-unit XOR ring inside a 7-unit substrate with a deterministic background
    copy unit 6: when u6=0 (current state), units 0..5 have exact ``xor_ring(6)``
    dynamics; when u6=1, unit 0 also depends on unit 4 so ``4 -> 0`` is a real
    edge in ``tpm.infer_cm()`` while unit 4 stays unlinked for ``CAUSE(M=(0,1,2))``."""
    base = xor_ring(6, dense=False)
    ftpm = base.factored_tpm
    factors = [ftpm.compact_factor(i).copy() for i in range(6)]
    parents = [ftpm.parents(i) for i in range(6)]
    # Add background copy unit 6 as parent of unit 0; flip p0 when u6=1 and u4=1.
    f0_base = factors[0]
    p0 = f0_base[..., 0]
    axis4 = parents[0].index(4)
    u4 = np.arange(2).reshape(tuple(2 if a == axis4 else 1 for a in range(p0.ndim)))
    p0_bg1 = np.where(u4 == 1, 1.0 - p0, p0)
    f0_bg1 = np.stack([p0_bg1, 1.0 - p0_bg1], axis=-1)
    factors[0] = np.stack([f0_base, f0_bg1], axis=-2)
    parents[0] = (*parents[0], 6)
    f_bg = np.array([[1.0, 0.0], [0.0, 1.0]])
    factors.append(f_bg)
    parents.append((6,))
    return Substrate.from_factors(factors, parents=parents), (0,) * 7, tuple(range(6))


def _assert_same_search(
    build,
    direction: Direction,
    mechanism: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
    *,
    purviews=None,
    expect_positive: bool = True,
):
    """Compare against the zero filter alone and the unrestricted search."""
    got = queries.find_mice(build(), direction, mechanism, purviews=purviews)
    with monkeypatch.context() as patch:
        _without_extensions(patch)
        ref_filtered = queries.find_mice(
            build(), direction, mechanism, purviews=purviews
        )
    with monkeypatch.context() as patch:
        _unfiltered(patch)
        ref_unfiltered = queries.find_mice(
            build(), direction, mechanism, purviews=purviews
        )
    assert report(got) == report(ref_filtered)
    if expect_positive:
        assert ref_unfiltered.phi > 0
        assert report(got) == report(ref_unfiltered)
    return got


# ---- 1. Theorem verification: fixed-state inequality & strictness ----


@pytest.mark.parametrize(
    "mip_tie",
    [("NORMALIZED_PHI", "NEGATIVE_PHI"), ("PHI", "PARTITION_LEX")],
    ids=["normalized", "raw-phi"],
)
def test_fixed_state_inequality_both_directions_and_alphabets(mip_tie):
    """φ(M, Z, (z_0, z_F)) ≤ p(z_F) · φ(M, Z_0, z_0) across random systems."""
    rng = np.random.default_rng(101)
    checked = 0
    for sizes, subset in [
        ((2, 2, 2, 2), None),
        ((2, 3, 2, 2), None),
        ((2, 2, 2, 2, 2), (0, 1, 2, 3)),
    ]:
        sub = rule_substrate(int(rng.integers(1000)), sizes, dense=True)
        state = tuple(int(rng.integers(k)) for k in sizes)
        with IIT_4_CONFIG, config.override(**QUIET, mip_tie_resolution=mip_tie):
            sys_obj = System(sub, state, subset=subset)
            all_p = tuple(powerset(sys_obj.unit_indices, nonempty=True))
            for direction in Direction.both():
                for m in all_p:
                    exts = _dependence.purview_extensions(sys_obj, direction, m, all_p)
                    for ext_idx, (core_idx, alpha) in exts.items():
                        z = all_p[ext_idx]
                        z0 = all_p[core_idx]
                        rz = sys_obj.find_mip(direction, m, z)
                        if rz.phi == 0.0:
                            continue
                        checked += 1
                        st_z = tuple(rz.specified_state.state)
                        pos_z = {u: i for i, u in enumerate(z)}
                        st_z0 = tuple(st_z[pos_z[u]] for u in z0)
                        spec0 = sys_obj.intrinsic_specification(
                            direction,
                            m,
                            z0,
                            specification_measure=generalized_intrinsic_difference,
                        )
                        r0_st = sys_obj.find_mip(
                            direction, m, z0, state=replace(spec0, state=st_z0)
                        )
                        assert rz.phi <= alpha * r0_st.phi + 1e-13
                        if mip_tie[0] == "PHI" and direction == CAUSE:
                            assert rz.phi == pytest.approx(
                                alpha * r0_st.phi, rel=1e-12, abs=1e-13
                            )
    assert checked > 50


def test_strict_inequality_under_normalized_mip_selection():
    """Adding Δ to all cut capacities can switch the MIP to a lower-φ cut."""
    rng = np.random.default_rng(7)
    strict_found = 0
    for _ in range(40):
        factors = [np.full((2, 2), 0.5) for _ in range(3)]
        parents = [(i,) for i in range(3)]
        for _ in range(2):
            p1 = rng.uniform(0.01, 0.99, size=(2, 2, 2))
            factors.append(np.stack([1.0 - p1, p1], axis=-1))
            parents.append((0, 1, 2))
        factors.append(np.full((2, 2, 2, 2), 0.5))
        parents.append((0, 1, 2))
        sys_obj = System(Substrate.from_factors(factors, parents=parents), (0,) * 6)
        with IIT_4_CONFIG, config.override(**QUIET):
            r0 = sys_obj.find_mip(EFFECT, (0, 1, 2), (3, 4))
            rz = sys_obj.find_mip(EFFECT, (0, 1, 2), (3, 4, 5))
            assert rz.phi <= 0.5 * r0.phi + 1e-13
            if r0.phi > 0 and rz.phi < 0.5 * r0.phi - 1e-6:
                strict_found += 1
    assert strict_found > 0


# ---- 2. Constructive counterexamples & guard verification ----


def test_tied_specified_states_under_normalized_phi_state_tie(monkeypatch):
    """under state_tie_resolution='NORMALIZED_PHI', φ(Z) > φ(Z_0) and Z wins."""
    u1 = (0.45 + 0.45 + 14 * 0.001) / 16.0
    ii1 = 0.45 * math.log2(0.45 / u1)
    b0 = 0.07

    def ii0(a: float) -> float:
        u0 = (a + b0 + 14 * 0.001) / 16.0
        return a * math.log2(a / u0)

    lo, hi = 0.10, 0.54
    for _ in range(100):
        mid = (lo + hi) / 2
        if ii0(mid) < ii1:
            lo = mid
        else:
            hi = mid
    a = lo

    f_idle = np.full((2, 2), 0.5)
    f_un = _unlinked_effect_factor(0.99, 0.01)
    f4 = np.zeros((2, 2, 2, 2, 3))
    for s in itertools.product((0, 1), repeat=4):
        p0 = a if s == (0, 0, 0, 0) else (b0 if s == (0, 0, 0, 1) else 0.001)
        p1 = 0.45 if s in ((0, 0, 0, 0), (0, 0, 1, 1)) else 0.001
        f4[s] = [p0, p1, 1.0 - p0 - p1]

    # Auxiliary unit 7 (outside M) averages out the genuine 0 -> {5, 6} edges,
    # leaving units 5 and 6 unlinked from M with p(F) = 0.99.
    sub = Substrate.from_factors(
        [f_idle] * 4 + [f4, f_un, f_un, f_idle],
        parents=[
            (0,),
            (1,),
            (2,),
            (3,),
            (0, 1, 2, 3),
            (0, 7),
            (0, 7),
            (7,),
        ],
    )

    def build():
        return System(sub, (0,) * 8)

    with (
        IIT_4_CONFIG,
        config.override(**QUIET, state_tie_resolution="NORMALIZED_PHI"),
    ):
        m = (0, 1, 2, 3)
        r0 = build().find_mip(EFFECT, m, (4,))
        rz = build().find_mip(EFFECT, m, (4, 5))
        assert rz.phi > r0.phi + 0.1  # Exact violation of φ(Z) ≤ p(F) φ(Z_0).
        got = _assert_same_search(
            build, EFFECT, m, monkeypatch, purviews=[(4,), (4, 5), (4, 6)]
        )
        assert got.purview == (4, 5)
        assert got.phi == pytest.approx(rz.phi, abs=1e-15)


def test_near_tied_specified_states_effect_default_config(monkeypatch):
    """near-tied states on Z_0 become tied on Z under default IIT 4.0."""
    ii00 = 0.2025 * math.log2(0.2025 / 0.0625)

    def ii11(p1: float) -> float:
        p11 = p1 * p1
        u11 = (p1 * p1 + 3 * 0.05 * 0.05) / 4.0
        return p11 * math.log2(p11 / u11)

    lo, hi = 0.1, 0.54
    for _ in range(100):
        mid = (lo + hi) / 2
        if ii11(mid) < ii00 - 1.5e-13:
            lo = mid
        else:
            hi = mid
    p1_val = lo

    f_idle = np.full((2, 2), 0.5)
    f_un = _unlinked_effect_factor(0.5, 0.25)
    f2 = np.zeros((2, 2, 3))
    f3 = np.zeros((2, 2, 3))
    for m0 in (0, 1):
        for m1 in (0, 1):
            p0_2 = 0.45 if m0 == 0 else 0.05
            p0_3 = 0.45 if m1 == 0 else 0.05
            p1 = p1_val if (m0 == 0 and m1 == 0) else 0.05
            f2[m0, m1] = [p0_2, p1, 1.0 - p0_2 - p1]
            f3[m0, m1] = [p0_3, p1, 1.0 - p0_3 - p1]
    # Units 4 and 5 depend on (0, 6) via XOR so 0 -> {4, 5} are real TPM edges,
    # while averaging over unit 6 (outside M) leaves them unlinked with p(F)=0.5.
    sub = Substrate.from_factors(
        [f_idle, f_idle, f2, f3, f_un, f_un, f_idle],
        parents=[(0,), (1,), (0, 1), (0, 1), (0, 6), (0, 6), (6,)],
    )

    def build():
        return System(sub, (0,) * 7)

    with IIT_4_CONFIG, config.override(**QUIET):
        m = (0, 1)
        assert build().find_mip(EFFECT, m, (2, 3)).phi == 0.0
        assert build().find_mip(EFFECT, m, (2, 3, 4)).phi > 0.1
        got = _assert_same_search(
            build,
            EFFECT,
            m,
            monkeypatch,
            purviews=[(2, 3), (2, 3, 4), (2, 3, 5), (2, 3, 4, 5)],
        )
        assert got.purview == (2, 3, 4)
        assert got.phi > 0.1


def test_near_tied_specified_states_cause_default_config(monkeypatch):
    """near-tied states on Z_0 become tied on Z under default IIT 4.0."""

    def ii_gap(p1_val: float) -> float:
        f0 = np.full((3, 3), 0.05)
        f0[0, :] = 0.45
        f0[1, 1] = p1_val
        f1 = np.full((3, 3), 0.05)
        f1[:, 0] = 0.45
        f1[1, 1] = p1_val
        fwd = f0 * f1
        sel = fwd / fwd.sum()
        ii = sel * np.log2(sel * 9.0)
        return float(ii[0, 0] - ii[1, 1])

    lo, hi = 0.449999999, 0.45
    for _ in range(100):
        mid = (lo + hi) / 2
        if ii_gap(mid) > 1.5e-13:
            lo = mid
        else:
            hi = mid
    p1_val = lo

    p0_t = np.full((3, 3), 0.05)
    p0_t[0, :] = 0.45
    p0_t[1, 1] = p1_val
    p1_t = np.full((3, 3), 0.05)
    p1_t[:, 0] = 0.45
    p1_t[1, 1] = p1_val

    # Perturb by exact dyadic ±1/32 on (u4 ^ u5 ^ u6) so 4, 5 -> {0, 1} are real
    # TPM edges, while averaging over unit 6 (outside Z) cancels the perturbation
    # bit-for-bit and leaves units 4 and 5 unlinked in CAUSE.
    u4, u5, u6 = np.indices((2, 2, 2))
    shift = np.where((u4 ^ u5 ^ u6) == 0, 0.03125, -0.03125)[None, None, ...]
    p0_full = p0_t[:, :, None, None, None] + shift
    p1_full = p1_t[:, :, None, None, None] + shift
    f0 = np.stack([p0_full, 1.0 - p0_full], axis=-1)
    f1 = np.stack([p1_full, 1.0 - p1_full], axis=-1)
    f_t = np.full((3, 3), 1.0 / 3.0)
    f_b = np.full((2, 2), 0.5)
    sub = Substrate.from_factors(
        [f0, f1, f_t, f_t, f_b, f_b, f_b],
        parents=[
            (2, 3, 4, 5, 6),
            (2, 3, 4, 5, 6),
            (2,),
            (3,),
            (4,),
            (5,),
            (6,),
        ],
    )

    def build():
        return System(sub, (0,) * 7)

    with IIT_4_CONFIG, config.override(**QUIET):
        m = (0, 1)
        assert build().find_mip(CAUSE, m, (2, 3)).phi == 0.0
        assert build().find_mip(CAUSE, m, (2, 3, 4)).phi > 0.1
        got = _assert_same_search(
            build,
            CAUSE,
            m,
            monkeypatch,
            purviews=[(2, 3), (2, 3, 4), (2, 3, 5), (2, 3, 4, 5)],
        )
        assert got.purview == (2, 3, 4)
        assert got.phi > 0.1


def test_intrinsic_information_specification_measure(monkeypatch):
    """INTRINSIC_INFORMATION does not scale linearly by p(F); Z beats Z_0."""
    f0 = np.full((2, 2), 0.5)
    f_un = _unlinked_effect_factor(0.5, 0.25)
    f2 = np.array(
        [
            [[0.90, 0.095, 0.005], [0.10, 0.001, 0.899]],
            [[0.10, 0.001, 0.899], [0.10, 0.001, 0.899]],
        ]
    )
    sub = Substrate.from_factors(
        [f0, f0, f2, f_un, f_un, f0],
        parents=[(0,), (1,), (0, 1), (0, 5), (0, 5), (5,)],
    )

    def build():
        return System(sub, (0,) * 6)

    with (
        IIT_4_CONFIG,
        config.override(**QUIET, specification_measure="INTRINSIC_INFORMATION"),
    ):
        m = (0, 1)
        assert (
            build().find_mip(EFFECT, m, (2, 3)).phi
            > build().find_mip(EFFECT, m, (2,)).phi
        )
        got = _assert_same_search(
            build, EFFECT, m, monkeypatch, purviews=[(2,), (2, 3), (2, 4), (2, 3, 4)]
        )
        assert got.purview == (2, 3)


def test_upper_bound_heuristic_overestimate_not_postponed(monkeypatch):
    """under mip_search='UPPER_BOUND', heuristic φ(Z) can exceed p(F)·φ(Z_0)."""

    def make_target(want, inh1, inh2):
        grid = np.indices((2,) * 9)
        pw = np.bitwise_xor.reduce(grid[list(want)], axis=0)
        p1 = np.bitwise_xor.reduce(grid[list(inh1)], axis=0)
        p2 = np.bitwise_xor.reduce(grid[list(inh2)], axis=0)
        p0 = np.where(
            pw == 1,
            0.001,
            np.where(
                (p1 == 0) & (p2 == 0),
                0.50,
                np.where((p1 == 1) & (p2 == 1), 0.65, 0.20),
            ),
        )
        return np.stack([p0, 1.0 - p0], axis=-1)

    f9 = make_target((0, 1, 2), (3, 4, 5), (6, 7, 8))
    f10 = make_target((3, 4, 5), (6, 7, 8), (0, 1, 2))
    f11 = make_target((6, 7, 8), (0, 1, 2), (3, 4, 5))
    f_idle = np.full((2, 2), 0.5)
    f_un = np.broadcast_to(np.array([0.99, 0.01]), (2,) * 10).copy()
    sub = Substrate.from_factors(
        [f_idle] * 9 + [f9, f10, f11, f_un],
        parents=[(i,) for i in range(9)] + [tuple(range(9))] * 4,
    )
    sys_obj = System(sub, (0,) * 13)
    m, z0, z = tuple(range(9)), (9, 10, 11), (9, 10, 11, 12)
    st0 = StateSpecification(EFFECT, z0, (0, 0, 0), 0.0, None, None)
    stz = StateSpecification(EFFECT, z, (0, 0, 0, 0), 0.0, None, None)

    with IIT_4_CONFIG, config.override(**QUIET, mip_search="EXACT"):
        r0_ex = sys_obj.find_mip(EFFECT, m, z0, state=st0)
        rz_ex = sys_obj.find_mip(EFFECT, m, z, state=stz)
        assert rz_ex.phi <= 0.99 * r0_ex.phi + 1e-13

    with IIT_4_CONFIG, config.override(**QUIET, mip_search="UPPER_BOUND"):
        r0_ub = sys_obj.find_mip(EFFECT, m, z0, state=st0)
        rz_ub = sys_obj.find_mip(EFFECT, m, z, state=stz)
        # Heuristic UPPER_BOUND strictly violates φ_UB(Z) ≤ p(F) · φ_UB(Z_0).
        assert rz_ub.phi > r0_ub.phi + 0.02
        # The heuristic can violate the bound, so the optimization must stay off.
        called = []
        orig = _dependence.purview_extensions
        monkeypatch.setattr(
            _dependence,
            "purview_extensions",
            lambda *a, **kw: called.append(a) or orig(*a, **kw),
        )
        got = queries.find_mice(sys_obj, EFFECT, m, purviews=[z0, z, (9, 10)])
        assert not called
        assert got.phi > 0


def test_tiny_phi_purview_tie_preserved(monkeypatch):
    """at tiny φ (~1.5e-13), Z with p(F)=0.5 still ties Z_0 within precision."""
    eps = 1.04e-13
    f0 = np.full((2, 2), 0.5)
    f1 = np.array([[0.5 + eps, 0.5 - eps], [0.5 - eps, 0.5 + eps]])
    f2 = _unlinked_effect_factor(0.5, 0.25)
    sub = Substrate.from_factors(
        [f0, f1, f2, f2, f0], parents=[(0,), (0,), (0, 4), (0, 4), (4,)]
    )

    def build():
        return System(sub, (0, 0, 0, 0, 0))

    with IIT_4_CONFIG, config.override(**QUIET):
        got = _assert_same_search(build, EFFECT, (0,), monkeypatch)
        assert (1, 2) in [t.purview for t in got.purview_ties]


@pytest.mark.parametrize(
    "purview_tie",
    ["PHI", ("PHI", "PURVIEW_SIZE"), ("PHI", "NEGATIVE_PURVIEW_SIZE")],
)
def test_deterministic_unlinked_effect_unit_ties_and_wins(purview_tie, monkeypatch):
    """Near-deterministic TPM-connected unlinked effect unit (p(F)=1-1e-14)
    ties or beats Z_0, whereas a strictly constant unit is excluded by
    effective connectivity."""
    f0 = np.full((2, 2), 0.5)
    f1 = np.array([[0.9, 0.1], [0.1, 0.9]])
    f_near_det = _unlinked_effect_factor(1.0 - 1e-14, 1e-14)
    f_half = _unlinked_effect_factor(0.5, 0.25)
    sub = Substrate.from_factors(
        [f0, f1, f_near_det, f_half, f0],
        parents=[(0,), (0,), (0, 4), (0, 4), (4,)],
    )

    def build():
        return System(sub, (0, 0, 0, 0, 0))

    with IIT_4_CONFIG, config.override(**QUIET, purview_tie_resolution=purview_tie):
        got = _assert_same_search(build, EFFECT, (0,), monkeypatch)
        if purview_tie == ("PHI", "PURVIEW_SIZE"):
            assert got.purview == (1, 2)
        else:
            assert got.purview == (1,)
            if purview_tie == "PHI":
                assert {t.purview for t in got.purview_ties} == {(1,), (1, 2)}
                assert got.purview_margin == pytest.approx(0.0, abs=1e-13)

    # A strictly constant unit has no effective edge from unit 0 and cannot
    # create a spurious (1, 2) purview tie (#164).
    f_const = np.array([[1.0, 0.0], [1.0, 0.0]])
    sub_const = Substrate.from_factors(
        [f0, f1, f_const, f0], parents=[(0,), (0,), (0,), (0,)]
    )
    with IIT_4_CONFIG, config.override(**QUIET, purview_tie_resolution=purview_tie):
        got_const = queries.find_mice(System(sub_const, (0, 0, 0, 0)), EFFECT, (0,))
        assert got_const.purview == (1,)
        assert {t.purview for t in got_const.purview_ties} == {(1,)}


# ---- 3. Edge cases: explicit purviews, precision, raw PHI, zero mechanisms ----


def test_explicit_purviews_without_core_and_with_duplicates(monkeypatch):
    """Extensions whose core is omitted from an explicit list are still evaluated."""
    sub = xor_ring(5, dense=True)

    def build():
        return System(sub, (0,) * 5)

    with IIT_4_CONFIG, config.override(**QUIET):
        # The explicit list omits the linked subset (1,).
        _assert_same_search(
            build,
            EFFECT,
            (0, 1, 2),
            monkeypatch,
            purviews=[(0, 1), (1, 2), (0, 1, 2)],
        )
        # Duplicate purviews including both core and extensions.
        _assert_same_search(
            build,
            EFFECT,
            (0, 1, 2),
            monkeypatch,
            purviews=[(1,), (1,), (0, 1), (0, 1), (0, 1, 2)],
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"mip_tie_resolution": ("PHI", "PARTITION_LEX")},
        {"shortcircuit_sia": False},
        {"precision": 6},
        {"state_tie_resolution": "PARTITION_LEX"},
        {"purview_tie_resolution": ("PHI", "PURVIEW_SIZE")},
        {"purview_tie_resolution": ("NORMALIZED_PHI",)},
    ],
    ids=[
        "raw-phi-mip",
        "no-shortcircuit",
        "precision-6",
        "state-lex",
        "purview-size",
        "purview-norm-phi",
    ],
)
def test_parity_across_configuration_variants(overrides, monkeypatch):
    """Extension pruning preserves winners, ties and margins across settings."""
    sub = rule_substrate(44, (2, 2, 2, 2), dense=True)

    def build():
        return System(sub, (0, 0, 0, 0))

    with IIT_4_CONFIG, config.override(**QUIET, **overrides):
        system = build()
        baseline = build()
        for direction, m in itertools.product(
            Direction.both(), powerset(system.unit_indices, nonempty=True)
        ):
            got = queries.find_mice(system, direction, m)
            with monkeypatch.context() as patch:
                _without_extensions(patch)
                expected = queries.find_mice(baseline, direction, m)
            assert report(got) == report(expected)


def test_zero_phi_mechanism_retains_its_extension_ties(monkeypatch):
    """At (0, 0) cutting one input to noisy AND leaves its output unchanged."""
    f_idle = np.full((2, 2), 0.5)
    f_and = np.array(
        [[[0.9, 0.1], [0.9, 0.1]], [[0.9, 0.1], [0.1, 0.9]]]
    )  # parents (0, 1)
    f_un = np.full((2, 2, 2), 0.5)  # parents (0, 1), unlinked
    sub = Substrate.from_factors(
        [f_idle, f_idle, f_and, f_un, f_un],
        parents=[(0,), (1,), (0, 1), (0, 1), (0, 1)],
    )

    def build():
        return System(sub, (0, 0, 0, 0, 0))

    with IIT_4_CONFIG, config.override(**QUIET):
        got = _assert_same_search(
            build, EFFECT, (0, 1), monkeypatch, expect_positive=False
        )
        assert got.phi == 0.0


# ---- 4. Broad parity sweep (binary, nonbinary, background, macro, rings) ----


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("binary", lambda: System(rule_substrate(44, (2,) * 4, True), (0,) * 4)),
        ("nonbinary", lambda: System(rule_substrate(55, (3, 2, 3), True), (0, 0, 0))),
        (
            "background-cm",
            lambda: System(
                rule_substrate(44, (2,) * 5, True), (0,) * 5, subset=(0, 1, 3, 4)
            ),
        ),
        (
            "xor-ring-6-dense",
            lambda: System(xor_ring(6, True), (0,) * 6),
        ),
        (
            "xor-ring-6-sparse",
            lambda: System(xor_ring(6, False), (0,) * 6),
        ),
        (
            "macro",
            lambda: MacroSystem.from_micro(
                xor_ring(5, True),
                (
                    micro_unit(0),
                    micro_unit(1),
                    micro_unit(2),
                    MacroUnit((3, 4), 1, coarse_grain(2, on_counts={2})),
                ),
                ((0,) * 5,),
            ),
        ),
    ],
)
def test_distinctions_match_without_extension_bounds(name, build, preset, monkeypatch):
    """Every distinction and margin matches the search with the zero filter alone."""
    with config.override(**getattr(presets, preset), **QUIET):
        system, baseline = build(), build()
        result = system.ces()
        with monkeypatch.context() as patch:
            _without_extensions(patch)
            reference = baseline.ces()
        assert len(result) == len(reference) > 0
        for db, da in zip(result, reference, strict=True):
            assert db == da
            for direction in Direction.both():
                one, other = db.mice(direction), da.mice(direction)
                assert one.specified_state == other.specified_state
            saved = (json.loads(serialize.dumps(d)) for d in (db, da))
            assert _exact_fields(next(saved)) == _exact_fields(next(saved))


@pytest.mark.parametrize("direction", [CAUSE, EFFECT])
def test_extension_bounds_cover_direct_scores(direction, monkeypatch):
    """Every finite bound must cover the actual result without a tolerance."""
    bounds = {}
    compute = _purview_extensions.Search._bound

    def track(search, index):
        value = compute(search, index)
        if math.isfinite(value):
            bounds[search.purviews[index]] = value
        return value

    monkeypatch.setattr(_purview_extensions.Search, "_bound", track)
    with IIT_4_CONFIG, config.override(**QUIET):
        if direction == CAUSE:
            sub, state, subset = _xor_ring_6_with_cause_extension()
            system = System(sub, state, subset=subset)
        else:
            system = System(xor_ring(6, dense=True), (0,) * 6)
        mechanism = (0, 1, 2)
        queries.find_mice(system, direction, mechanism)
        assert bounds
        for purview, bound in bounds.items():
            assert system.find_mip(direction, mechanism, purview).phi <= bound


def test_extension_with_possible_subnormal_cut_needs_a_search():
    """Normal intact products alone cannot establish a safe extension bound."""
    with IIT_4_CONFIG:
        search = _purview_extensions.Search(
            CAUSE,
            (0, 1),
            (2, 2, 2),
            [(0,), (0, 1), (0, 1, 2)],
            {1: (0, 0.5), 2: (0, 0.25)},
            state_leader="PHI",
            tolerance=1e-13,
            guard=0.0,
        )
        search.bounds[0] = 0.1
        search.floor = 0.08
        rep = np.array([0.75, 0.25])
        for exponent in (-1000, -1020):
            fwd = np.ldexp(rep, exponent)
            ue = np.full(2, fwd.mean())
            values = generalized_intrinsic_difference(fwd, ue, rep)
            search.record((0,), rep, fwd, ue, values, ra._state_maxima(values))
            assert np.all(fwd >= ra._SMALLEST_NORMAL)
            if exponent == -1000:
                assert list(search.batches()) == [[0]]
            else:
                assert list(search.batches()) == [[0], [1], [2]]


# ---- Work reduction ----


def test_xor_ring_does_not_prepare_higher_order_extensions(monkeypatch):
    """Only the linked unit and its effectively connected one-unit extensions need preparation."""
    sub = xor_ring(8, dense=True)
    prepared_purviews: list[tuple[int, ...]] = []
    orig_prepare = _mechanism_mip._prepare_purviews

    def spy_prepare(*args, **kwargs):
        prepared_purviews.extend(args[3])
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(_mechanism_mip, "_prepare_purviews", spy_prepare)
    with IIT_4_CONFIG, config.override(**QUIET):
        sys_obj = System(sub, (0,) * 8)
        # Effectively connected children of M=(0,1,2) on xor_ring(8) are
        # {0, 1, 2, 3, 7}: 16 supersets of the linked core (1,).
        kept, _ = _dependence.candidate_purviews(sys_obj, EFFECT, (0, 1, 2))
        assert len(kept) == 16
        got = queries.find_mice(sys_obj, EFFECT, (0, 1, 2))
        # Only (1,) and its four effectively connected two-unit extensions can
        # affect the margin; all 11 higher-order extensions (size 3..5) are skipped.
        assert len(prepared_purviews) == 5
        assert set(prepared_purviews) == {(1,)} | {
            tuple(sorted((1, u))) for u in (0, 2, 3, 7)
        }
        assert got.purview == (1,)
        assert got.purview_margin == pytest.approx(0.5 * got.phi, rel=1e-12)


# ---- 6. Additional edge cases for purview_extensions and staging ----


def test_zero_parent_unlinked_unit(monkeypatch):
    """A unit with no inputs (0-d effect likelihood) is handled cleanly."""
    f0 = np.full((2, 2), 0.5)
    f1 = np.array([[0.9, 0.1], [0.1, 0.9]])
    f2 = np.array([0.7, 0.3])  # 0 parents!
    f3 = np.array([0.6, 0.4])  # 0 parents!
    sub = Substrate.from_factors([f0, f1, f2, f3], parents=[(0,), (0,), (), ()])

    def build():
        return System(sub, (0, 0, 0, 0))

    with IIT_4_CONFIG, config.override(**QUIET):
        sys_obj = build()
        exts = _dependence.purview_extensions(
            sys_obj, EFFECT, (0,), [(1,), (1, 2), (1, 3), (1, 2, 3)]
        )
        assert exts[1] == (0, pytest.approx(0.7))
        assert exts[2] == (0, pytest.approx(0.6))
        assert exts[3] == (0, pytest.approx(0.42))
        _assert_same_search(
            build,
            EFFECT,
            (0,),
            monkeypatch,
            purviews=[(1,), (1, 2), (1, 3), (1, 2, 3)],
        )


def test_background_counts_prevent_false_unlinked_classification():
    """A dependence hidden by float rounding in cause_likelihood stays linked."""
    rows = [
        [0.75 if k else 0.25 + b * 2.0**-54, 0.9 if a else 0.1, 0.5]
        for k, b, a in itertools.product((0, 1), repeat=3)
    ]
    sub = Substrate(np.array(rows))
    with (
        IIT_4_CONFIG,
        config.override(**QUIET, background_conditioning="CAUSAL_MARGINALIZATION"),
    ):
        sys_obj = System(sub, (1, 0, 0), subset=(0, 1))
        # Unit 1 is genuinely linked via unrounded cause_counts; unit 0 is unlinked.
        exts = _dependence.purview_extensions(sys_obj, CAUSE, (0,), [(0,), (1,), (0, 1)])
        assert exts == {2: (1, 0.5)}


def test_max_cells_cap_is_conservative_for_extensions(monkeypatch):
    """Above MAX_CELLS, active inputs are conservatively kept linked."""
    sub = xor_ring(4, dense=True)
    with IIT_4_CONFIG, config.override(**QUIET):
        sys_exact = System(sub, (0,) * 4)
        purviews = tuple(powerset(range(4), nonempty=True))
        exact_exts = _dependence.purview_extensions(
            sys_exact, EFFECT, (0, 1, 2), purviews
        )
        monkeypatch.setattr(_dependence, "MAX_CELLS", 4)
        sys_capped = System(sub, (0,) * 4)
        capped_exts = _dependence.purview_extensions(
            sys_capped, EFFECT, (0, 1, 2), purviews
        )
        # Capped extensions must be a subset of the exact extensions.
        assert set(capped_exts) <= set(exact_exts)


def test_above_max_units_returns_empty_extensions():
    """Systems with more than MAX_UNITS units decline extension postponement."""
    from test.example_substrates import noisy_copy_ring

    sub, state = noisy_copy_ring(63)
    with IIT_4_CONFIG, config.override(**QUIET):
        sys_obj = System(sub, state)
        assert (
            _dependence.purview_extensions(
                sys_obj, EFFECT, (0,), [(1,), (1, 2), (1, 2, 3)]
            )
            == {}
        )


def test_total_cut_on_core_still_bounds_extensions(monkeypatch):
    """A complete cut that rules out the linked subset can rule out extensions too."""
    # Unit 0 strongly drives units 1 and 2, weakly drives unit 3, and leaves 4, 5 unlinked.
    f0 = np.full((2, 2), 0.5)
    f_strong = np.array([[0.95, 0.05], [0.05, 0.95]])
    f_weak = np.array([[0.55, 0.45], [0.45, 0.55]])
    f_un = np.full((2, 2), 0.5)
    sub = Substrate.from_factors(
        [f0, f_strong, f_strong, f_weak, f_un, f_un],
        parents=[(0,)] * 6,
    )

    def build():
        return System(sub, (0,) * 6)

    prepared_purviews: list[tuple[int, ...]] = []
    orig_prepare = _mechanism_mip._prepare_purviews

    def spy_prepare(*args, **kwargs):
        prepared_purviews.extend(args[3])
        return orig_prepare(*args, **kwargs)

    with IIT_4_CONFIG, config.override(**QUIET):
        monkeypatch.setattr(_mechanism_mip, "_prepare_purviews", spy_prepare)
        got = queries.find_mice(build(), EFFECT, (0,))
        # The weak core (3,) and its extensions cannot reach second place.
        assert (3, 4) not in prepared_purviews
        assert (3, 5) not in prepared_purviews
        assert (3, 4, 5) not in prepared_purviews
        monkeypatch.setattr(_mechanism_mip, "_prepare_purviews", orig_prepare)
        ref = _assert_same_search(build, EFFECT, (0,), monkeypatch)
        assert report(got) == report(ref)


def test_show_progress_with_postponed_extensions():
    """Progress reporting supports batches of postponed extensions."""
    sub = xor_ring(5, dense=True)
    with IIT_4_CONFIG, config.override(progress_bars=True, parallel=False):
        sys_obj = System(sub, (0,) * 5)
        got = queries.find_mice(sys_obj, EFFECT, (0, 1, 2))
        assert got.purview == (1,)
        assert got.phi > 0


def test_transitive_parent_tightening_prunes_size2_extensions(monkeypatch):
    """Strict inequality on |F|=1 tightens |F|>=2 supersets below top2_floor."""
    sub = xor_ring(10, dense=True)

    def build():
        return System(sub, (0,) * 10)

    prepared_purviews: list[tuple[int, ...]] = []
    orig_prepare = _mechanism_mip._prepare_purviews

    def spy_prepare(*args, **kwargs):
        prepared_purviews.extend(args[3])
        return orig_prepare(*args, **kwargs)

    with IIT_4_CONFIG, config.override(**QUIET):
        monkeypatch.setattr(_mechanism_mip, "_prepare_purviews", spy_prepare)
        got = queries.find_mice(build(), CAUSE, (0, 1, 2, 3, 4))
        # Core has 7 units; |F|=1 has 8 units; all |F|>=2 (size 9 and 10) must be pruned.
        assert all(len(z) <= 8 for z in prepared_purviews), prepared_purviews
        monkeypatch.setattr(_mechanism_mip, "_prepare_purviews", orig_prepare)
        monkeypatch.setattr(_dependence, "purview_extensions", lambda *_a, **_kw: {})
        ref = queries.find_mice(build(), CAUSE, (0, 1, 2, 3, 4))
        assert report(got) == report(ref)


def test_cause_core_state_dedup_halves_mip_searches_including_two_purviews(monkeypatch):
    """CAUSE extensions reuse one MIP search per distinct linked-core state."""
    # M=(0, 1, 2) has effectively connected core (0, 1, 2, 3, 5) and one
    # unlinked extension (0, 1, 2, 3, 4, 5), exercising the len(purviews) == 2 path.
    sub, state, subset = _xor_ring_6_with_cause_extension()

    def build():
        return System(sub, state, subset=subset)

    select_calls: list[tuple[int, ...]] = []
    orig_select = _mechanism_mip._select_pending

    def spy_select(system, direction, mechanism, purview, *args, **kwargs):
        select_calls.append(purview)
        return orig_select(system, direction, mechanism, purview, *args, **kwargs)

    with IIT_4_CONFIG, config.override(**QUIET):
        monkeypatch.setattr(_mechanism_mip, "_select_pending", spy_select)
        got = queries.find_mice(build(), CAUSE, (0, 1, 2))
        ext_purview = (0, 1, 2, 3, 4, 5)
        core_purview = (0, 1, 2, 3, 5)
        # Core has 4 tied states; extension has 8 tied states, but dedup keeps 4 calls.
        assert select_calls.count(core_purview) == 4
        assert select_calls.count(ext_purview) == 4
        monkeypatch.setattr(_mechanism_mip, "_select_pending", orig_select)
        ref = _assert_same_search(build, CAUSE, (0, 1, 2), monkeypatch)
        assert report(got) == report(ref)


def test_cause_core_state_dedup_nonbinary(monkeypatch):
    """CAUSE core-state dedup works on nonbinary unlinked units (factor 1/3)."""
    # Units 0, 1 are binary XOR/copy coupled; unit 2 is a ternary unit whose
    # connection to unit 1 is gated by background copy unit 3 (inactive at u3=0).
    f0 = np.array([[0.85, 0.15], [0.15, 0.85]])
    f1_base = np.array(
        [
            [[0.9, 0.1], [0.1, 0.9]],
            [[0.1, 0.9], [0.9, 0.1]],
        ]
    )
    f1 = np.zeros((2, 2, 3, 2, 2), dtype=float)
    f1[:, :, :, 0, :] = f1_base[:, :, None, :]
    for u2, bias in enumerate((-0.05, 0.0, 0.05)):
        p0 = f1_base[..., 0] + bias
        f1[:, :, u2, 1, 0] = p0
        f1[:, :, u2, 1, 1] = 1.0 - p0
    f2 = np.broadcast_to(np.array([0.2, 0.5, 0.3]), (2, 3)).copy()
    f_bg = np.array([[1.0, 0.0], [0.0, 1.0]])
    sub = Substrate.from_factors(
        [f0, f1, f2, f_bg],
        parents=[(1,), (0, 1, 2, 3), (0,), (3,)],
    )

    def build():
        return System(sub, (0, 0, 0, 0), subset=(0, 1, 2))

    select_calls: list[tuple[int, ...]] = []
    orig_select = _mechanism_mip._select_pending

    def spy_select(system, direction, mechanism, purview, *args, **kwargs):
        select_calls.append(purview)
        return orig_select(system, direction, mechanism, purview, *args, **kwargs)

    with IIT_4_CONFIG, config.override(**QUIET):
        monkeypatch.setattr(_mechanism_mip, "_select_pending", spy_select)
        got = queries.find_mice(build(), CAUSE, (1,))
        # On Z_0=(0, 1) there are 2 tied XOR states (0, 0) and (1, 1); on
        # Z=(0, 1, 2) there are 6 tied states, deduplicated to 2 calls.
        assert select_calls.count((0, 1)) == 2
        assert select_calls.count((0, 1, 2)) == 2
        monkeypatch.setattr(_mechanism_mip, "_select_pending", orig_select)
        ref = _assert_same_search(build, CAUSE, (1,), monkeypatch)
        assert report(got) == report(ref)
