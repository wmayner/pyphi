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

import itertools

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import _symmetry
from pyphi import serialize
from pyphi.automorphism import are_structures_isomorphic
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.models.explanation import NullResultReason
from pyphi.utils import all_states
from test import example_substrates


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
    Composition which selects (0, 0). Only the second is a tie in φₛ, so only
    there does the analysis record one.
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
    for version, expected_cause, expected_phi, expected_status in [
        ("IIT_4_0_2023", (1, 1), (49 / 32) * log2(4 / 3), None),
        ("IIT_4_0_2026", (0, 0), log2(64 / 49), "resolved"),
    ]:
        analysis = pyphi.analyze(substrate, (0, 0), formalism=version)
        sia = analysis.sia
        assert tuple(sia.system_state.cause.state) == expected_cause
        assert tuple(sia.system_state.effect.state) == (0, 0)
        assert isclose(float(sia.phi), expected_phi, rel_tol=0.0, abs_tol=1e-13)
        assert (sia.state_tie and sia.state_tie.status) == expected_status
        assert "tie at φₛ = 0" not in str(analysis.ces)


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


def _rename_binary_network(tpm: np.ndarray, state: tuple[int, ...], order, flips):
    """Apply unit permutation ``order`` and per-unit bit flips ``flips``."""
    n = len(state)
    states = list(all_states((2,) * n))
    renamed = np.empty_like(tpm)
    for idx, new in enumerate(states):
        old = [0] * n
        for j in range(n):
            old[order[j]] = new[j] ^ flips[j]
        row = tpm[states.index(tuple(old))]
        renamed[idx] = [
            1.0 - row[order[j]] if flips[j] else row[order[j]] for j in range(n)
        ]
    return renamed, tuple(state[order[j]] ^ flips[j] for j in range(n))


@pytest.mark.parametrize(
    ("eps", "preset"),
    [
        (0.0, "iit4_2023"),
        (0.05, "iit4_2023"),
        (1 / 16, "iit4_2026"),
        (0.05, "iit4_2026"),
    ],
)
def test_state_relabeling_preserves_extrinsic_tie_issue_162(eps: float, preset: str):
    """GitHub #162: swapping a unit's state labels (0 <-> 1) must not turn an
    extrinsic system-state tie (φₛ > 0) into NONUNIQUE_SYSTEM_STATE."""
    states = list(all_states((2, 2)))
    xor = np.array([[a ^ b, a ^ b] for a, b in states], dtype=float)
    xor = xor * (1.0 - eps) + (1.0 - xor) * eps
    with config.override(**getattr(presets, preset), progress_bars=False):
        ref = System(Substrate(xor), (1, 1)).sia()
        assert float(ref.phi) > 0
        assert ref.state_tie is not None
        assert ref.state_tie.status == "extrinsic"
        for order in itertools.permutations(range(2)):
            for flips in itertools.product((0, 1), repeat=2):
                rtpm, rstate = _rename_binary_network(xor, (1, 1), order, flips)
                sia = System(Substrate(rtpm), rstate).sia()
                assert float(sia.phi) == pytest.approx(float(ref.phi), abs=1e-13)
                assert not sia.reasons
                assert sia.pre_specificity_phi is None
                assert sia.state_tie is not None
                assert sia.state_tie.status == "extrinsic"


def _ring_of_three() -> np.ndarray:
    """Return the P(ON) of three units with one rule, which reads the unit's own state,
    that of the next unit and that of the next but one."""
    values = [0.1, 0.9, 0.9, 0.5, 0.9, 0.1, 0.5, 0.1]
    rule = dict(zip(itertools.product((0, 1), repeat=3), values, strict=True))
    return np.array(
        [
            [rule[s[i], s[(i + 1) % 3], s[(i + 2) % 3]] for i in range(3)]
            for s in all_states((2, 2, 2))
        ]
    )


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("flips", [(0, 0, 0), (0, 1, 0), (1, 1, 1)])
def test_mirror_images_with_several_best_structures_tie_extrinsically(preset, flips):
    """Three past states are rotations of each other. Causes of mechanisms tie too, so
    that each state has several structures with the largest Φ, and the ones that are
    shown for two states need not be mirror images. That doesn't make the states less
    alike, also if the states of some units have other names."""
    tpm, state = _rename_binary_network(_ring_of_three(), (1, 1, 1), range(3), flips)
    substrate = Substrate(tpm)
    with config.override(**getattr(presets, preset), progress_bars=False):
        system = System(substrate, state)
        sia = system.sia()
        structures = [system.ces(sia=tie) for tie in sia.ties]
        complexes = substrate.complexes(state)
    assert sia.phi == pytest.approx(0.3767117164538188, abs=1e-12)
    assert sia.state_tie.status == "extrinsic"
    assert len(sia.state_tie.maximizers) == len(structures) == 3
    assert [c.unit_indices for c in complexes] == [(0, 1, 2)]
    # What makes this case different from other mirror images.
    first, *others = structures
    assert not all(are_structures_isomorphic(first, other) for other in others)
    for structure in structures:
        assert structure.big_phi == pytest.approx(27.624904998, abs=1e-6)
        assert structure.reading_status == "indeterminate"


def test_equivalent_states_of_a_unit_tie_extrinsically():
    """The units treat their three states alike, so exchanging the two states that no
    unit is in now turns one tied state of the system into another."""
    weights = [3, 7, 4, 5, 4, 6, 3, 1]
    rule = dict(zip(itertools.product((False, True), repeat=3), weights, strict=True))
    states = list(itertools.product(range(3), repeat=3))
    marginals = []
    for unit in range(3):
        # A state is as probable as the weight of the set of units that are in it now.
        table = np.array(
            [
                [
                    rule[tuple(s[unit - k] == state for k in (0, 2, 1))]
                    for state in range(3)
                ]
                for s in states
            ],
            dtype=float,
        )
        table /= table.sum(axis=1, keepdims=True)
        marginals.append(table.reshape(3, 3, 3, 3))
    with config.override(**presets.iit4_2023, progress_bars=False):
        sia = System(Substrate(marginals=marginals), (0, 0, 0)).sia()
    assert sia.phi == pytest.approx(0.053073, abs=1e-6)
    assert sia.state_tie.status == "extrinsic"
    assert {cause for cause, _ in sia.state_tie.maximizers} == {(1, 1, 1), (2, 2, 2)}
    assert len(sia.state_tie.maximizers) == 6


def test_one_structure_is_enough_for_mirror_images(monkeypatch):
    """Their structures have the same Φ, so only one of them is computed."""
    resolve = UnresolvedDistinctions.resolve_congruence
    resolved = []

    def count(self, system_state, *args):
        resolved.append(system_state.cause.state)
        return resolve(self, system_state, *args)

    monkeypatch.setattr(UnresolvedDistinctions, "resolve_congruence", count)
    # The rotations of the ring turn the tied states into each other. With them, none of
    # the structures would be needed.
    with config.override(**presets.iit4_2023), _symmetry.disabled():
        sia = System(Substrate(_ring_of_three()), (1, 1, 1)).sia()
    assert len(sia.state_tie.maximizers) == 3
    assert len(resolved) == 1


def _nonunique_tpm() -> np.ndarray:
    """Return a network whose tied specified states in (1, 1, 1) give two structures."""

    def prob_on(a: int, b: int, c: int) -> list[float]:
        return [0.75 if on else 0.25 for on in (b == c, c or not a, a or not b)]

    return np.array([prob_on(*s) for s in all_states((2, 2, 2))], dtype=float)


def test_the_analyses_of_states_that_give_different_structures_are_kept():
    """A reader can compare the structures that make φₛ zero."""
    with config.override(**presets.iit4_2026):
        system = System(Substrate(_nonunique_tpm()), (1, 1, 1))
        sia = system.sia()
        structures = [system.ces(sia=tie) for tie in sia.ties]
        loaded = serialize.loads(serialize.dumps(sia))
    assert sia.phi == 0
    assert sia not in sia.ties
    assert [
        tuple(tie.system_state[direction].state for direction in Direction.both())
        for tie in sia.ties
    ] == list(sia.state_tie.maximizers)
    for tie in sia.ties:
        assert tie.phi == pytest.approx(sia.pre_specificity_phi, abs=1e-13)
        assert tie.ties == sia.ties
    first, second = structures
    assert first.big_phi == pytest.approx(second.big_phi, abs=1e-13)
    assert first.distinctions != second.distinctions
    assert loaded == sia
    assert loaded.ties == sia.ties
    assert "Tied MIPs" not in str(sia)


@pytest.mark.parametrize(
    ("p_on", "state", "reason", "states", "big_phi"),
    [
        pytest.param(
            # Three cause states tie. (1, 0, 0) has φₛ = 0, and the two others tie in φₛ
            # and Φ and give different structures.
            [
                [1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
            ],
            (0, 0, 1),
            NullResultReason.NONUNIQUE_SYSTEM_STATE,
            {(0, 1, 0), (0, 0, 1)},
            0.276692,
            id="no-unique-state",
        ),
        pytest.param(
            [
                [0.5, 0.5, 0.5],
                [0.5, 0.75, 0.5],
                [0.25, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.75],
                [0.5, 0.5, 0.25],
                [0.5, 0.25, 0.5],
                [0.75, 0.5, 0.5],
            ],
            (0, 0, 0),
            NullResultReason.NO_EFFECT,
            {(0, 1, 0)},
            0.134413,
            id="no-effect",
        ),
    ],
)
def test_the_state_of_a_reducible_system_does_not_depend_on_the_unit_order(
    p_on, state, reason, states, big_phi
):
    """The reported state is one that no criterion ruled out, and Φ belongs to it."""
    with config.override(**presets.iit4_2023):
        for order in itertools.permutations(range(3)):
            p, own = _rename_binary_network(np.array(p_on), state, order, (0, 0, 0))
            structure = System(Substrate(p), own).ces()
            sia = structure.sia
            assert sia.reasons == [reason]
            cause = sia.system_state.cause.state
            assert tuple(cause[order.index(unit)] for unit in range(3)) in states
            assert structure.big_phi == pytest.approx(big_phi, abs=1e-6)
            assert len(sia.system_state.cause.ties) == 3


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_genuinely_nonisomorphic_3u_tie_stays_nonunique_under_all_namings(preset: str):
    """A 3-unit network with genuinely non-isomorphic tied Φ-structures stays
    NONUNIQUE_SYSTEM_STATE across all 48 unit/state relabelings."""
    tpm = _nonunique_tpm()
    with config.override(**getattr(presets, preset), progress_bars=False):
        for order in itertools.permutations(range(3)):
            for flips in itertools.product((0, 1), repeat=3):
                rtpm, rstate = _rename_binary_network(tpm, (1, 1, 1), order, flips)
                sia = System(Substrate(rtpm), rstate).sia()
                assert float(sia.phi) == 0.0
                assert NullResultReason.NONUNIQUE_SYSTEM_STATE in (sia.reasons or [])
                assert sia.pre_specificity_phi == pytest.approx(0.147957, abs=1e-5)
                assert sia.state_tie is not None
                assert sia.state_tie.status == "nonunique"


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "loky"])
def test_tied_states_give_the_same_result_every_time(parallel, forced_dispatch):
    """Fifty searches agree with the same sequential reference."""
    substrate = example_substrates.and_xor_substrate()
    with config.override(**presets.iit4_2026, parallel=False):
        baseline = System(substrate, (0, 1)).sia()
        assert len(baseline.system_state.cause.ties) == 2
        with forced_dispatch() if parallel else config.override(parallel=False):
            for _ in range(50):
                result = System(substrate, (0, 1)).sia()
                assert result == baseline
                assert result.phi == baseline.phi
