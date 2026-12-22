"""State-tie resolution: the S1 ladder with the IIT 4.0 (2026) cap.

Per Albantakis et al. (2023) S1: specified-state ties resolve by the
subsequent postulates in order — Integration (φ_s, the capped value under
2026), then Composition (Φ). A Φ tie among readings whose structures are
intrinsically identical (isomorphic up to unit relabeling) is extrinsic and
not a violation; a Φ tie among genuinely distinct structures violates the
information postulate and the system does not qualify as a complex. Readings
that all fail integration (φ_s = 0) leave nothing for Φ to adjudicate: the
choice among them is presentational and never triggers a cause-effect
structure computation.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.models.explanation import NullResultReason
from pyphi.utils import all_states


def _noisy_xor_substrate(p: float = 0.85) -> Substrate:
    """Three-unit noisy XOR loop: each unit computes the XOR of the other two
    correctly with probability ``p``. At (0, 0, 0) the specified cause states
    (0, 0, 0) and (1, 1, 1) tie by symmetry, and the capped φ_s is positive
    (the effect-side i_diff binds at the same value for both readings)."""
    n = 3
    tpm = np.zeros((2**n, n))
    for i, s in enumerate(all_states((2,) * n)):
        for j in range(n):
            xor = (sum(s) - s[j]) % 2
            tpm[i, j] = p if xor == 1 else 1 - p
    return Substrate(tpm, cm=np.ones((n, n), dtype=int) - np.eye(n, dtype=int))


@pytest.fixture
def noisy_xor_system() -> System:
    return System(_noisy_xor_substrate(), (0, 0, 0))


def test_zero_capped_state_tie_skips_composition_escalation(monkeypatch):
    """When every tied reading caps to φ_s = 0, the system is not a complex
    under any of them; the choice is presentational and must not pay for a
    cause-effect structure."""
    from pyphi import examples
    from pyphi.formalism import _distinctions

    def explode(*args, **kwargs):
        raise AssertionError("Composition escalation must not run for φ_s = 0 ties")

    monkeypatch.setattr(_distinctions, "compute_distinctions", explode)
    with config.override(**presets.iit4_2026):
        sia = System(examples.xor_substrate(), (0, 0, 0)).sia()
    assert float(sia.phi) == pytest.approx(0.0)
    assert len(sia.ties) == 2


def test_positive_capped_tie_resolved_by_composition_naturally(noisy_xor_system):
    """The noisy XOR's two φ_s-tied readings support genuinely different
    structures (Φ = 5.55 vs 4.02); Composition selects the congruent
    reading."""
    with config.override(**presets.iit4_2026):
        sia = noisy_xor_system.sia()
    assert float(sia.phi) > 0
    assert sia.pre_specificity_phi is None
    assert len(sia.ties) == 2
    assert tuple(sia.system_state.cause.state) == (0, 0, 0)


def test_positive_phi_tie_extrinsic_keeps_canonical(noisy_xor_system, monkeypatch):
    """φ_s-tied readings whose Φ also ties with intrinsically identical
    structures are an extrinsic tie (S1): the system still qualifies, and a
    canonical representative is reported with the tie surfaced."""
    from pyphi import automorphism
    from pyphi.models.ces import CauseEffectStructure

    monkeypatch.setattr(CauseEffectStructure, "big_phi", property(lambda _self: 1.0))
    monkeypatch.setattr(automorphism, "are_structures_isomorphic", lambda _a, _b: True)
    with config.override(**presets.iit4_2026):
        sia = noisy_xor_system.sia()
    assert float(sia.phi) > 0
    assert sia.pre_specificity_phi is None
    assert len(sia.ties) == 2
    assert sia.state_tie.status == "extrinsic"
    assert len(sia.state_tie.maximizers) == 2
    assert sia.state_tie.selected in sia.state_tie.maximizers
    assert tuple(sia.system_state.cause.state) in {(0, 0, 0), (1, 1, 1)}


def test_positive_capped_tie_resolved_by_composition(noisy_xor_system, monkeypatch):
    """When Φ discriminates among φ_s-tied readings, the Φ-maximal reading
    wins (S1: maximal existence via the Composition postulate)."""
    from pyphi.models.ces import CauseEffectStructure

    def fake_big_phi(self):
        cause_state = tuple(self.sia.system_state.cause.state)
        return 5.0 if cause_state == (1, 1, 1) else 1.0

    monkeypatch.setattr(CauseEffectStructure, "big_phi", property(fake_big_phi))
    with config.override(**presets.iit4_2026):
        sia = noisy_xor_system.sia()
    assert float(sia.phi) > 0
    assert tuple(sia.system_state.cause.state) == (1, 1, 1)


def test_positive_phi_tie_nonisomorphic_is_information_violation(
    noisy_xor_system, monkeypatch
):
    """A Φ tie among genuinely distinct structures violates the information
    postulate: the system does not qualify as a complex (S1, strict).

    Forcing the Φ tie exposes the *real* isomorphism check to the two
    readings' genuinely non-isomorphic structures."""
    from pyphi.models.ces import CauseEffectStructure

    with config.override(**presets.iit4_2026):
        expected_tied_phi = float(noisy_xor_system.sia().phi)
    monkeypatch.setattr(CauseEffectStructure, "big_phi", property(lambda _self: 1.0))
    with config.override(**presets.iit4_2026):
        sia = noisy_xor_system.sia()
    assert float(sia.phi) == pytest.approx(0.0)
    assert NullResultReason.NONUNIQUE_SYSTEM_STATE in (sia.reasons or [])
    assert sia.pre_specificity_phi == pytest.approx(expected_tied_phi, abs=1e-13)
    from pyphi import serialize

    assert sia.state_tie.status == "nonunique"
    assert sia.state_tie.selected is None
    assert len(sia.state_tie.maximizers) == 2
    assert serialize.loads(serialize.dumps(sia)).state_tie == sia.state_tie
    by_kind = {f.kind: f for f in sia.explain().findings}
    assert by_kind["pre_specificity_phi"].value == pytest.approx(
        expected_tied_phi, abs=1e-13
    )


# Two systems from the randomized differential sweep of Arnaud's Lean 4
# formalization of IIT 4.0 (github.com/rndmx/Integ, v1.1, test/sweep.py), whose
# expected φ_s come from its exact-rational transcription.
EXTERNAL_TIE_CASES = [
    pytest.param(
        # Seed 20260904, system 70. Two tied specified-state pairs give
        # φ_s ∈ {0, 1}; S1 keeps the larger.
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]],
        (0, 1),
        (0, 1),
        1.0,
        id="deterministic-pair-tie",
    ),
    pytest.param(
        # Seed 20260905, system 131. The effect states (0, 0) and (1, 0) tie
        # exactly when the entries are read as the decimals 1e-9, 1/2 and
        # 1 - 1e-9. Exact arithmetic on the double-rounded entries separates
        # them by ~1e-17 and gives φ_s = 0; in floating point their intrinsic
        # information is identical, so they tie, and keeping the larger φ_s
        # gives the exact value for the decimal system.
        [
            [0.999999999, 1e-09, 0.999999999],
            [0.999999999, 0.999999999, 0.999999999],
            [0.5, 0.999999999, 0.5],
            [1e-09, 0.999999999, 0.5],
            [0.5, 0.5, 1e-09],
            [0.5, 1e-09, 1e-09],
            [0.999999999, 0.5, 0.5],
            [1e-09, 0.5, 0.999999999],
        ],
        (1, 0, 1),
        (0, 1),
        0.2029122545967967,
        id="tie-split-by-input-rounding",
    ),
]


@pytest.mark.parametrize("tpm, state, nodes, expected", EXTERNAL_TIE_CASES)
def test_state_tie_matches_external_exact_reference(tpm, state, nodes, expected):
    """A tied specified-state pair resolves to the maximal φ_s (S1), matching
    an independent exact-arithmetic implementation of IIT 4.0 (2023)."""
    with config.override(**presets.iit4_2023):
        sia = System(Substrate(np.array(tpm)), state, subset=nodes).sia()
    assert float(sia.phi) == pytest.approx(expected, rel=1e-9)


def test_eq23_flips_selected_cause_from_unequal_2023_scores():
    """The 2026 Eq. 23 cap can equalize unequal uncapped φₛ readings, letting
    Composition flip which specified cause state wins.

    At state (0, 0), causes (0, 0) and (1, 1) tie for maximal specification
    while effect (0, 0) is unique. Under 2023 they score log₂(4/3) vs
    (49/32)·log₂(4/3), so (1, 1) wins outright. Under 2026 the effect's
    intrinsic differentiation caps both to log₂(64/49), escalating to
    Composition which selects (0, 0).
    """
    from itertools import product
    from math import isclose
    from math import log2

    import pyphi

    off = [(7 / 8, 7 / 8), (7 / 16, 0.0), (0.0, 7 / 16), (7 / 8, 7 / 8)]
    factors = [np.empty((2, 2, 2)), np.empty((2, 2, 2))]
    for state, row in zip(product(range(2), repeat=2), off, strict=True):
        for i, p in enumerate(row):
            factors[i][state] = p, 1.0 - p
    substrate = Substrate.from_factors(factors, parents=[(0, 1)] * 2)
    for version, expected_cause, expected_phi in [
        ("IIT_4_0_2023", (1, 1), (49 / 32) * log2(4 / 3)),
        ("IIT_4_0_2026", (0, 0), log2(64 / 49)),
    ]:
        sia = pyphi.analyze(substrate, (0, 0), formalism=version, compute="sia")
        assert tuple(sia.system_state.cause.state) == expected_cause
        assert tuple(sia.system_state.effect.state) == (0, 0)
        assert isclose(float(sia.phi), expected_phi, rel_tol=0.0, abs_tol=1e-13)


def test_nonunique_system_state_surfaces_pre_specificity_phi_on_4u_witness():
    """A 4-unit deterministic substrate whose 4 tied causes share positive
    φₛ = (1/4)·log₂(16/9) but yield non-isomorphic Φ-structures nullifies φₛ
    to 0 while preserving pre_specificity_phi across SIA, explain, cards,
    to_pandas, and relabeling."""
    import math

    import pyphi
    from pyphi.relabel import relabel_sia

    hex_digits = "6c28c6827d6cd7c6"
    tpm = np.zeros((16, 4), dtype=float)
    for idx, ch in enumerate(hex_digits):
        nxt = int(ch, 16)
        for j in range(4):
            tpm[idx, j] = float((nxt >> j) & 1)
    substrate = Substrate(tpm)
    state = (0, 0, 1, 1)
    expected = 0.25 * math.log2(16 / 9)

    with config.override(
        **presets.iit4_2023, single_micro_units_with_selfloops_have_phi=True
    ):
        analysis = pyphi.analyze(substrate, state)
        sia = analysis.sia
        assert float(sia.phi) == 0.0
        assert not sia
        assert NullResultReason.NONUNIQUE_SYSTEM_STATE in (sia.reasons or [])
        assert sia.pre_specificity_phi == pytest.approx(expected, abs=1e-13)
        assert "Pre-specificity φ_s" in str(sia)
        assert "Pre-specificity φ_s" in str(analysis)

        for expl in (sia.explain(), analysis.explain()):
            by_kind = {f.kind: f for f in expl.findings}
            assert (
                by_kind["null_result"].value is NullResultReason.NONUNIQUE_SYSTEM_STATE
            )
            assert by_kind["pre_specificity_phi"].value == pytest.approx(
                expected, abs=1e-13
            )

        record = sia.to_pandas().iloc[0]
        assert record["pre_specificity_phi"] == pytest.approx(expected, abs=1e-13)

        renamed = relabel_sia(sia, {0: 2, 1: 0, 2: 3, 3: 1})
        assert renamed.pre_specificity_phi == sia.pre_specificity_phi

        # Unit-permutation invariance on the substrate itself.
        perm = (2, 0, 3, 1)
        row_map = [
            sum(((idx >> k) & 1) << old_u for k, old_u in enumerate(perm))
            for idx in range(16)
        ]
        ptpm = tpm[row_map][:, list(perm)]
        pstate = tuple(state[u] for u in perm)
        psia = System(Substrate(ptpm), pstate).sia()
        assert psia.pre_specificity_phi == pytest.approx(expected, abs=1e-13)
