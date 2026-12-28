"""Small reference calculations for binary IIT 4.0."""

import math
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import automorphism
from pyphi import config
from pyphi import examples
from pyphi import exceptions
from pyphi import validate
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.marginalization import cause_marginal
from pyphi.core.tpm.marginalization import cause_marginal_compact
from pyphi.formalism.iit4 import bounds
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import SearchBounds
from pyphi.macro import coarse_grain
from pyphi.macro.search import _decompositions
from pyphi.macro.search import complexes
from pyphi.macro.search import intrinsic_units
from pyphi.macro.tpm import _background_weights_cause
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import micro_unit
from pyphi.models.partitions import DirectedSetPartition
from pyphi.partition import mechanism_partitions
from pyphi.substrate import possible_complexes
from test.conftest import IIT_4_CONFIG


@pytest.mark.parametrize("exp", [12, 26, 27, 28, 30, 53, 54, 60])
@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_identity_grain_matches_micro_with_small_off_probabilities(exp, preset):
    q = 2.0 ** (-exp)
    p = np.array([[1 / 16, 0.0], [2 * q * q, 1 / 4], [1 / 4, 2 * q * q], [q, q]])
    factors = [np.stack((a, 1 - a), axis=-1).reshape((2, 2, 2), order="F") for a in p.T]
    sub = Substrate.from_factored(
        FactoredTPM.from_factors(factors, parents=[(0, 1)] * 2)
    )
    current = (0, 0)
    with config.override(**preset, parallel=False, progress_bars=False):
        identity_units = (
            MacroUnit((0,), 1, (0, 1)),
            MacroUnit((1,), 1, (0, 1)),
        )
        cause_tpm, effect_tpm = macro_tpms(sub, identity_units, (current,))
        for i in range(2):
            np.testing.assert_array_equal(
                cause_tpm.factor(i), sub.factored_tpm.factor(i)
            )
            np.testing.assert_array_equal(
                effect_tpm.factor(i), sub.factored_tpm.factor(i)
            )
        micro = list(sub.complexes(current))
        result = complexes(sub, (current,), bounds=SearchBounds(max_depth=0))
        expected = (
            (15 / 16) * math.log2(10 / 9)
            if preset is presets.iit4_2023
            else -math.log2(15 / 16)
        )
        for records in (micro, list(result)):
            assert len(records) == 1
            assert records[0].unit_indices == (0, 1)
            assert float(records[0].phi) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("cache", [True, False])
def test_temporal_unit_keeps_rare_off_branch(cache):
    q = 2.0**-60
    sub = Substrate.from_factored(
        FactoredTPM.from_factors([np.array([[q, 1.0], [0.0, 1.0]])], parents=[(0,)])
    )
    unit = MacroUnit((0,), 2, (0, 0, 1, 1))
    with IIT_4_CONFIG, config.override(cache_macro_construction=cache):
        cause, effect = macro_tpms(sub, (unit,), ((0,), (0,)))
    assert cause.factor(0)[0, 0] == effect.factor(0)[0, 0] == q * q


@pytest.mark.parametrize("delta", [2.0**-44, -(2.0**-44)])
def test_macro_tpms_normalizes_tolerance_accepted_non_unit_rows(delta):
    p = [0.25 + delta, 0.75]
    expected_on = (0.75 / (1.0 + delta)) ** 2
    with IIT_4_CONFIG:
        cause_t, effect_t = macro_tpms(
            Substrate(marginals=[np.full((2, 2), p)]),
            (MacroUnit((0,), 2, (0, 0, 0, 1)),),
            ((0,), (0,)),
        )
        cause_s, effect_s = macro_tpms(
            Substrate(marginals=[np.full((2, 2, 2), p)] * 2),
            (MacroUnit((0, 1), 1, (0, 0, 0, 1)),),
            ((0, 0),),
        )
    for tpm in (cause_t, effect_t, cause_s, effect_s):
        np.testing.assert_allclose(tpm.factor(0)[..., 1], expected_on, rtol=1e-14)


def test_macro_tpms_normalizes_perturbed_rows_without_erasing_rare_off_rows():
    q = 2.0**-60
    delta = 2.0**-44
    factor = np.array([[q, 1.0], [0.25 + delta, 0.75]])
    sub = Substrate.from_factored(FactoredTPM.from_factors([factor], parents=[(0,)]))
    unit = MacroUnit((0,), 1, (0, 1))
    with IIT_4_CONFIG:
        cause, effect = macro_tpms(sub, (unit,), ((0,),))
    assert cause.factor(0)[0, 0] == effect.factor(0)[0, 0] == q
    expected_on = 0.75 / (1.0 + delta)
    np.testing.assert_allclose(
        [cause.factor(0)[1, 1], effect.factor(0)[1, 1]],
        expected_on,
        rtol=1e-14,
        atol=0.0,
    )


def test_background_weights_cause_normalizes_asymmetric_perturbed_rows():
    delta = 2.0**-44
    f0 = np.array([[0.25 + delta, 0.75], [0.25 - delta, 0.75]])
    f1 = np.array([0.5, 0.5])
    sub = Substrate.from_factored(FactoredTPM.from_factors([f0, f1], parents=[(1,), ()]))
    a = (0.25 + delta) / (1.0 + delta)
    b = (0.25 - delta) / (1.0 - delta)
    expected = np.array([a / (a + b), b / (a + b)])
    with IIT_4_CONFIG:
        weights = _background_weights_cause(sub.factored_tpm, (0,), (0, 0))
    np.testing.assert_allclose(weights, expected, rtol=0.0, atol=1e-15)


def test_recursive_search_skips_incompatible_background_claims():
    """A unit that has a background unit apportioned to it cannot be combined with that
    background unit. The search skips such combinations."""
    # Each unit tends to keep its state, and to take on that of the other one.
    sub = Substrate(np.array([[0.1, 0.1], [0.5, 0.5], [0.5, 0.5], [0.9, 0.9]]))
    history = ((0, 0),) * 4
    scope = SearchBounds(
        max_constituents=2,
        max_update_grain=2,
        max_depth=2,
        apportionment="ENUMERATE",
        max_background=1,
    )
    with IIT_4_CONFIG:
        units = intrinsic_units(sub, history, bounds=scope).units
        result = complexes(sub, history, bounds=scope)
        estimate = scope.estimate(sub)
    assert {
        (unit.micro_constituents, unit.background_apportionment)
        for unit in units
        if unit.background_apportionment
    } == {((0,), (1,)), ((1,), (0,))}
    assert len(result.complexes) == 1
    assert len(result.records) <= estimate.distinct_systems_upper_bound


def test_nested_siblings_cannot_share_background():
    sub = Substrate(np.full((32, 5), 0.5))
    mapping = coarse_grain(2, {2})
    left = MacroUnit((0, 1), 1, mapping, (4,))
    right = MacroUnit((2, 3), 1, mapping, (4,))
    other = MacroUnit((2, 3), 1, mapping)
    hist = ((0,) * 5,)
    with IIT_4_CONFIG:
        assert _decompositions(
            (0, 1, 2, 3), (left, right, other), allow_singleton=False
        ) == [(left, other)]
        MacroSystem.from_micro(sub, (MacroUnit((left, other), 1, mapping, (4,)),), hist)
        with pytest.raises(ValueError, match="pairwise disjoint"):
            MacroSystem.from_micro(
                sub, (MacroUnit((left, right), 1, mapping, (4,)),), hist
            )


@pytest.mark.parametrize("mixed", [False, True])
def test_cross_substrate_canonicalization(mixed):
    s = (
        examples.gomez_p53_mdm2_substrate()
        if mixed
        else Substrate(
            np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
            cm=np.array([[1, 1], [1, 0]]),
        )
    )
    n = s.size
    state = (2, 0, 1) if mixed else (1, 0)
    expected = automorphism.canonical_state(s, state)
    for perm in permutations(range(n)):
        arr = s.tpm.to_joint().transpose((*perm, n, n + 1))[..., list(perm), :]
        t = Substrate(
            arr,
            cm=s.cm[np.ix_(perm, perm)],
            state_space=tuple(s.state_space[i] for i in perm),
        )
        assert automorphism.are_substrates_isomorphic(s, t)
        assert automorphism.canonical_state(t, tuple(state[i] for i in perm)) == expected


@pytest.mark.parametrize("variant", ["deterministic", "noisy", "degenerate"])
def test_figure_one_truth_table_and_specified_states(variant):
    images = [0, 14, 13, 3, 9, 10, 12, 4, 7, 5, 15, 1, 11, 6, 8, 2]
    with IIT_4_CONFIG:
        sub = examples.marshall_2023_fig1_substrate(variant)
        for i in range(4):
            bit = 0 if variant == "degenerate" and i == 3 else i
            expected = np.array([(x >> bit) & 1 for x in images])
            if i == 3 and variant == "noisy":
                expected = (2 + expected) / 5
            np.testing.assert_array_equal(
                sub.factored_tpm.factor(i)[..., 1].reshape(-1, order="F"), expected
            )
        s = sub.sia((1, 1, 0, 1))
        assert s.system_state.cause.state == (
            (1, 1, 0, 0) if variant == "degenerate" else (0, 0, 1, 1)
        )
        assert s.system_state.effect.state == (
            (1, 0, 0, 1) if variant == "degenerate" else (1, 0, 0, 0)
        )


@pytest.mark.parametrize("n", [3, 12, 48, 49, 50, 52, 53, 54, 55, 64, 256, 512, 1025])
def test_order_two_threshold_tail(n):
    with IIT_4_CONFIG:
        expected = -2 * math.log1p(-(2.0 ** (1 - n))) / math.log(2.0)
        assert math.isclose(
            bounds._phi_e_star(n, 2), expected, rel_tol=2e-15, abs_tol=0.0
        )


def test_order_four_threshold_tail_winner():
    with IIT_4_CONFIG:
        expected = -4 * math.log1p(-60 * 2.0**-59) / math.log(2.0)
        assert math.isclose(
            bounds._phi_e_star(61, 4), expected, rel_tol=2e-15, abs_tol=0.0
        )


def _bits(index: int, n_units: int) -> tuple[int, ...]:
    return tuple((index >> i) & 1 for i in range(n_units))


def _det_table(images: list[int], n_units: int) -> np.ndarray:
    return np.array([_bits(img, n_units) for img in images], dtype=float)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_monad_and_three_unit_complement_swap(preset):
    """Pin 2023 vs 2026 scalar rules on the monad COPY and 3-unit swap."""
    with config.override(**preset, parallel=False, progress_bars=False):
        for p in (1.0, 0.9):
            monad = examples.mayner_2026_monad_substrate(p=p)
            pre = p * math.log2(2.0 * p)
            expected = pre if preset is presets.iit4_2023 else min(pre, -math.log2(p))
            assert float(monad.sia((0,)).phi) == pytest.approx(expected, abs=1e-13)

        swap = Substrate(_det_table([7, 1, 2, 3, 4, 5, 6, 0], 3))
        expected_swap = 6.0 if preset is presets.iit4_2023 else 0.0
        assert float(swap.sia((0, 0, 0)).phi) == pytest.approx(expected_swap, abs=1e-13)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
@pytest.mark.parametrize("relation_computation", ["ANALYTICAL", "CONCRETE"])
def test_state_tie_cap_flips_winner_through_composition(preset, relation_computation):
    """The 2026 intrinsic-information cap creates a cause tie that Composition
    breaks in favor of (0, 0), flipping the 2023 winner (1, 1)."""
    tpm = np.array([(1 / 8, 1 / 8), (1.0, 9 / 16), (9 / 16, 1.0), (1 / 8, 1 / 8)])
    sub = Substrate(tpm)
    off = (0, 0)
    with config.override(
        **preset,
        relation_computation=relation_computation,
        parallel=False,
        progress_bars=False,
    ):
        sia = sub.sia(off)
        assert sia.system_state.effect.state == off
        assert sia.system_state.cause.state == (
            (1, 1) if preset is presets.iit4_2023 else off
        )
        assert len(sia.ties) == (1 if preset is presets.iit4_2023 else 2)
        for row in sia.ties:
            cause = row.system_state.cause.state
            raw = (49 / 32 if cause == (1, 1) else 1.0) * math.log2(4 / 3)
            expected_phi = raw if preset is presets.iit4_2023 else math.log2(64 / 49)
            assert float(row.partition_score) == pytest.approx(raw / 2, abs=1e-13)
            assert float(row.phi) == pytest.approx(expected_phi, abs=1e-13)
            ces = sub.ces(off, sia=row)
            expected_big_phi = (1 if cause == (1, 1) else 2) * math.log2(8 / 5)
            assert float(ces.big_phi) == pytest.approx(expected_big_phi, abs=1e-13)


def test_marginalized_background_reachability_positive_control():
    """AB is unreachable under current-background conditioning (C=0), but
    reachable and the sole 2026 complex under causal marginalization."""
    rows = []
    for x in range(8):
        a, b, c = _bits(x, 3)
        rows.append([(1 + 6 * b) / 8 if c else 7 * a * b / 8, 1 - a, 1 - c])
    sub = Substrate(np.array(rows))
    state = (1, 1, 0)

    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        candidates = [s.unit_indices for s in possible_complexes(sub, state)]
        assert (0, 1) in candidates
        found = list(sub.complexes(state))
        assert len(found) == 1
        assert found[0].unit_indices == (0, 1)
        assert float(found[0].phi) == pytest.approx(-math.log2(7 / 8), abs=1e-13)

    with config.override(
        **presets.iit4_2026,
        background_conditioning="CONDITION_CURRENT_STATE",
        parallel=False,
        progress_bars=False,
    ):
        with pytest.raises(exceptions.StateUnreachableForwardsError):
            System(sub, state, subset=(0, 1))
        conditioned_candidates = [s.unit_indices for s in possible_complexes(sub, state)]
        assert (0, 1) not in conditioned_candidates


def _pair_minima(system, direction, side):
    """Return the link counts of all normalized minima for AB."""
    pair = (0, 1)
    scores = {}
    for part in mechanism_partitions(pair, side.purview):
        ria = system.evaluate_partition(
            direction, pair, side.purview, part, state=side.ria.specified_state
        )
        scores[part.removed_edges()] = float(ria.normalized_phi)
    assert len(scores) == 3 ** len(side.purview)
    best = min(scores.values())
    assert float(side.ria.normalized_phi) == pytest.approx(best, abs=1e-13)
    return sorted(
        len(cut)
        for cut, score in scores.items()
        if math.isclose(score, best, rel_tol=0, abs_tol=1e-13)
    )


def _pair_off_table(q):
    return np.array(
        [
            [q if x & (1 << j) else float(x.bit_count() < 2) for j in range(3)]
            for x in range(8)
        ]
    )


@pytest.mark.parametrize(
    ("q", "prob", "posterior", "effect_counts", "cause_counts"),
    [
        (0.0, 9 / 16, 1.0, [2], [2]),
        (1 / 2, 25 / 64, 4 / 7, [4], [2, 2, 4]),
        (7 / 16, 361 / 1024, 256 / 417, [4], [2, 2, 4]),
        (3 / 8, 81 / 256, 64 / 97, [2, 3, 3, 4], [2, 2, 2, 3, 3, 4]),
    ],
)
@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_bound_iii_three_unit_pair_counterexamples(
    q, prob, posterior, effect_counts, cause_counts, preset
):
    """The raw effect and distinction can both beat the q = 0 construction."""
    sub = Substrate(1.0 - _pair_off_table(q))
    pair = (0, 1)
    with config.override(**preset, parallel=False, progress_bars=False):
        system = System(sub, (0, 0, 0))
        dist = system.distinction(pair)
        # At q = 3/8 each target gives 3/4 retaining itself and
        # (3/4)^2 retaining neither input. For cause the two cuts
        # dropping both inputs of just one receiver also tie.
        assert _pair_minima(system, Direction.EFFECT, dist.effect) == effect_counts
        assert _pair_minima(system, Direction.CAUSE, dist.cause) == cause_counts
        with config.override(mip_tie_resolution=["NORMALIZED_PHI", "PHI"]):
            other = System(sub, (0, 0, 0)).distinction(pair)

    expected_effect = -math.log2(prob)
    expected_cause = expected_effect * posterior
    for side, alt, counts, expected in (
        (dist.effect, other.effect, effect_counts, expected_effect),
        (dist.cause, other.cause, cause_counts, expected_cause),
    ):
        assert side.purview == alt.purview == pair
        assert len(side.ria.partition.removed_edges()) == max(counts)
        assert len(alt.ria.partition.removed_edges()) == min(counts)
        assert float(side.phi) == pytest.approx(expected, abs=1e-13)
        assert float(alt.phi) == pytest.approx(
            expected * min(counts) / max(counts), abs=1e-13
        )
    assert float(dist.phi) == pytest.approx(expected_cause, abs=1e-13)
    if q == 1 / 2:
        assert float(dist.effect.phi) > -math.log2(9 / 16)
    elif q in (7 / 16, 3 / 8):
        assert float(dist.phi) > -math.log2(9 / 16)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_bound_iii_strict_pair_winner(preset):
    """A unique minimum in each direction gives a larger distinction."""
    # The changes leave every pair's deterministic OFF effect intact.
    # Keeping only B -> B gives (5/8)(13/16) with selectivity one.
    off = _pair_off_table(0.0)
    off[[3, 7], 0] = 1.0
    off[5, 1] = 1 / 4
    with config.override(**preset, parallel=False, progress_bars=False):
        system = System(Substrate(1.0 - off), (0, 0, 0))
        dist = system.distinction((0, 1))
        for direction, side in (
            (Direction.EFFECT, dist.effect),
            (Direction.CAUSE, dist.cause),
        ):
            assert side.purview == (0, 1)
            assert _pair_minima(system, direction, side) == [3]
            assert side.ria.partition.removed_edges() == {(0, 0), (0, 1), (1, 0)}
            assert float(side.phi) == pytest.approx(-math.log2(65 / 128), abs=1e-13)
    assert float(dist.phi) > -math.log2(9 / 16)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_bound_iii_pair_with_external_cause(preset):
    """Allowing a singleton cause raises the attainable pair value."""
    off = _pair_off_table(0.0)
    off[:5, :2] = 1.0
    off[5:, :2] = 0.0
    with config.override(**preset, parallel=False, progress_bars=False):
        system = System(Substrate(1.0 - off), (0, 0, 0))
        dist = system.distinction((0, 1))
        # Observing AB OFF gives likelihoods 1 and (1/4)^2 for C.
        assert dist.cause.purview == (2,)
        assert dist.effect.purview == (0, 1)
        assert _pair_minima(system, Direction.CAUSE, dist.cause) == [1, 1, 2]
        assert _pair_minima(system, Direction.EFFECT, dist.effect) == [4]
    assert float(dist.effect.phi) == pytest.approx(2 * math.log2(8 / 5), abs=1e-13)
    assert float(dist.phi) == pytest.approx(32 / 17 * math.log2(8 / 5), abs=1e-13)


@pytest.mark.parametrize("relation_computation", ["ANALYTICAL", "CONCRETE"])
def test_all_off_detector_two_units(relation_computation):
    """Two-unit all-OFF detector attains S=5, R=7, Φ=12 in both relation modes."""
    sub = Substrate(_det_table([0, 3, 3, 3], 2))
    with config.override(
        **presets.iit4_2023,
        relation_computation=relation_computation,
        parallel=False,
        progress_bars=False,
    ):
        ces = sub.ces((0, 0))
    assert float(ces.sum_phi_distinctions) == pytest.approx(5.0, abs=1e-13)
    assert float(ces.sum_phi_relations) == pytest.approx(7.0, abs=1e-13)
    assert float(ces.big_phi) == pytest.approx(12.0, abs=1e-13)


def test_all_off_detector_four_units_exceeds_bound_ii():
    """Four-unit all-OFF detector is the sole 2023 complex and exceeds Bound II
    for R (1592) and Φ (1672) while staying below BY_ORDER and Bound I."""
    sub = Substrate(_det_table([0, *([15] * 15)], 4))
    state = (0, 0, 0, 0)
    with config.override(
        **presets.iit4_2023,
        relation_computation="ANALYTICAL",
        parallel=False,
        progress_bars=False,
    ):
        found = list(sub.complexes(state))
        assert [c.unit_indices for c in found] == [(0, 1, 2, 3)]
        ces = sub.ces(state)
        assert float(ces.sum_phi_distinctions) == pytest.approx(25.5, abs=1e-12)
        assert float(ces.sum_phi_relations) == pytest.approx(4903.375, abs=1e-12)
        assert float(ces.big_phi) == pytest.approx(4928.875, abs=1e-12)
        assert float(ces.sum_phi_relations) > float(
            bounds.sum_phi_relations_upper_bound(4, "II")
        )
        assert float(ces.big_phi) > float(bounds.big_phi_upper_bound(4, "II"))
        assert float(ces.big_phi) < float(bounds.big_phi_upper_bound(4, "BY_ORDER"))


def test_two_step_cross_copy_and_background_apportionment_controls():
    """Two-step cross-COPY rejects unreachable history and yields fair
    discounted marginals; apportioning an intermediate unit changes another
    unit's two-step dynamics without changing the owner's own row."""
    # Cross-COPY: A' = B, B' = A
    cross = Substrate(_det_table([0, 2, 1, 3], 2))
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        with pytest.raises(exceptions.TransitionUnreachableError):
            validate.transition_states(cross, (0, 0), (1, 0))
        units = (
            MacroUnit((0,), 2, (0, 0, 1, 1)),
            MacroUnit((1,), 2, (0, 0, 1, 1)),
        )
        cause_tpm, effect_tpm = macro_tpms(cross, units, ((0, 0), (0, 0)))
        for tpm in (cause_tpm, effect_tpm):
            for idx in (0, 1):
                np.testing.assert_allclose(tpm.factor(idx), 0.5, rtol=0.0, atol=1e-15)

    # Three-unit chain: A' = A, B' = C, C' = A
    chain_rows = []
    for x in range(8):
        a, _b, c = _bits(x, 3)
        chain_rows.append([a, c, a])
    chain = Substrate(np.array(chain_rows, dtype=float))
    history = ((0, 0, 0), (0, 0, 0))
    unit_b = MacroUnit((1,), 2, (0, 0, 1, 1))
    unit_a_plain = MacroUnit((0,), 1, (0, 1))
    unit_a_with_c = MacroUnit((0,), 1, (0, 1), (2,))
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        _, eff_plain = macro_tpms(chain, (unit_a_plain, unit_b), history)
        _, eff_apportioned = macro_tpms(chain, (unit_a_with_c, unit_b), history)
        # Unit A's own effect factor is unchanged: P(A'=1 | A=a) == a.
        np.testing.assert_allclose(
            eff_plain.factor(0)[..., 1],
            eff_apportioned.factor(0)[..., 1],
            rtol=0.0,
            atol=1e-15,
        )
        # Unit B's 2-step effect probability changes from 0.5 to A's state when
        # C is apportioned to A.
        np.testing.assert_allclose(
            eff_plain.factor(1)[..., 1], 0.5, rtol=0.0, atol=1e-15
        )
        expected_b = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(
            eff_apportioned.factor(1)[..., 1], expected_b, rtol=0.0, atol=1e-15
        )


def _six_unit_copy_cycle_substrate(variant: str) -> Substrate:
    rows = []
    for x in range(64):
        a, b, c, d, e, f = _bits(x, 6)
        if variant == "or_xor":
            rows.append([a | d, e, b, c, d ^ f, a | e])
        else:
            rows.append([c ^ d, d | e, d, b | f, c ^ f, a ^ e])
    return Substrate(np.array(rows, dtype=float))


@pytest.mark.parametrize(
    ("variant", "expected_masks", "expected_k"),
    [
        ("or_xor", (54, 57, 57, 54, 6, 6), 20),
        ("xor_or", (62, 1, 1, 1, 1, 31), 14),
    ],
)
def test_six_unit_copy_cycle_regressions(variant, expected_masks, expected_k):
    """Pin both 6-unit COPY-cycle exact optima and verify UPPER_BOUND returns a
    legal partition whose normalized score bounds the exact optimum above."""
    sub = _six_unit_copy_cycle_substrate(variant)
    state = (0,) * 6
    with config.override(
        **presets.iit4_2023,
        mip_search="EXACT",
        shortcircuit_sia=False,
        parallel=False,
        progress_bars=False,
    ):
        exact = sub.sia(state)
    assert exact.system_state.cause.state == state
    assert exact.system_state.effect.state == state
    assert len(exact.ties) == 1
    assert float(exact.phi) == pytest.approx(2.0, abs=1e-13)
    removed = exact.partition.removed_edges()
    assert len(removed) == expected_k
    masks = tuple(sum(1 << src for src, dst in removed if dst == j) for j in range(6))
    assert masks == expected_masks
    assert float(exact.partition_score) == pytest.approx(2.0 / expected_k, abs=1e-13)

    with config.override(
        **presets.iit4_2023,
        mip_search="UPPER_BOUND",
        shortcircuit_sia=False,
        parallel=False,
        progress_bars=False,
    ):
        upper = sub.sia(state)
    assert isinstance(upper.partition, DirectedSetPartition)
    assert set(upper.partition.removed_edges()) == set(removed)
    assert float(upper.partition_score) >= float(exact.partition_score)

    # Under 2026 the deterministic intrinsic-information cap sets phi to 0.
    with config.override(
        **presets.iit4_2026,
        mip_search="EXACT",
        parallel=False,
        progress_bars=False,
    ):
        capped = sub.sia(state)
    assert float(capped.phi) == pytest.approx(0.0, abs=1e-13)


def test_copy_cycle_with_a_hidden_and():
    """Cutting both extra inputs matters even though neither matters alone."""
    # A' = F or (C and D). The other five units copy their predecessor.
    # At all-OFF the single-edge sensitivities are identical to bare COPY.
    rows = []
    for x in range(64):
        a, b, c, d, e, f = _bits(x, 6)
        rows.append([f | (c & d), a, b, c, d, e])
    sub = Substrate(np.array(rows, dtype=float))
    with config.override(
        **presets.iit4_2023,
        mip_search="UPPER_BOUND",
        shortcircuit_sia=False,
        parallel=False,
        progress_bars=False,
    ):
        upper = sub.sia((0,) * 6)
    assert len(upper.partition.removed_edges()) == 20
    assert float(upper.partition_score) == pytest.approx(2 / 20, abs=1e-13)
    assert upper.partition_margin is None


def test_uniform_copy_cycle_uses_one_balanced_trial():
    from pyphi.direction import Direction
    from pyphi.formalism.iit4 import _upper_bound_mip as ub

    # The cycle follows connectivity, even when it differs from label order.
    n = 7
    parents = [((j - 3) % n,) for j in range(n)]
    sub = Substrate.from_factors([np.eye(2)] * n, parents=parents)
    state = (0,) * n
    with config.override(**presets.iit4_2023, mip_search="UPPER_BOUND", parallel=False):
        ev = ub._SparseSystemEvaluator(
            System(sub, state), dict.fromkeys(Direction.both(), state)
        )
        (blocks,) = ub._cycle_trials(ev, ev.sensitivity_matrix())
    cuts = ub._blocks_to_severed(blocks, ub._ALL_DIRS, n)
    assert sum(mask.bit_count() for mask in cuts) == 4 * n * n // 7
    assert sum(mask >> p & 1 for mask, (p,) in zip(cuts, parents, strict=True)) == 2


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_extreme_probability_reachability_and_marginalization(preset):
    """Bayesian elimination and macro reachability survive extreme probabilities
    that would underflow plain float64 joint products."""
    with config.override(
        **preset,
        parallel=False,
        progress_bars=False,
        cache_macro_construction=False,
    ):
        # 1. Opposing column peaks in compact cause marginalization (2^-500, 2^-600).
        for exp in (500, 600):
            q = 2.0**-exp
            rows = np.array([[q, 1.0], [q, 1.0], [1.0, q], [1.0, q]])
            tpm = FactoredTPM.from_factors(
                [np.stack((1.0 - r, r), axis=1) for r in rows],
                parents=[(0,)] * 4,
            )
            assert validate._state_in_image(tpm, (1, 1, 1, 1))
            tables, _ = cause_marginal_compact(tpm, (1, 1, 1, 1), (0, 1))
            np.testing.assert_array_equal(tables[0], tpm.compact_factor(0))

        # 2. Disconnected rare observations must not drop a reachable subsystem.
        base = np.array(
            [[(7 if j else 1) / 8, (7 if i else 1) / 8] for j in (0, 1) for i in (0, 1)]
        )
        expected_phi = float(Substrate(base).sia((0, 0)).phi)
        cm = np.zeros((4, 4), dtype=int)
        cm[0, 1] = cm[1, 0] = 1
        for exp in (500, 540, 600):
            arr = np.column_stack((np.tile(base, (4, 1)), np.full((16, 2), 2.0**-exp)))
            sub = Substrate(arr, cm=cm)
            state = (0, 0, 1, 1)
            assert validate._state_in_image(sub.factored_tpm, state)
            micro_sys = System(sub, state, subset=(0, 1))
            macro_sys = MacroSystem.from_micro(
                sub, (micro_unit(0), micro_unit(1)), (state,)
            )
            assert float(micro_sys.sia().phi) == pytest.approx(expected_phi, abs=1e-13)
            assert float(macro_sys.sia().phi) == pytest.approx(expected_phi, abs=1e-13)

        # 3. Representable factors whose float64 joint products all underflow to 0
        # remain reachable by Boolean support in MacroSystem.from_micro.
        a = Fraction(1, 1 << 538)
        b = Fraction(1, 1 << 537)
        c = 2 * a * b
        underflow_rows = np.array(
            [
                [float(a), float(b)],
                [0.25, float(c)],
                [float(c), 0.25],
                [1 / 16, 0.0],
            ],
            dtype=float,
        )
        assert all(float(r[0] * r[1]) == 0.0 for r in underflow_rows)
        sub_u = Substrate(underflow_rows)
        assert validate._state_in_image(sub_u.factored_tpm, (1, 1))
        mac_u = MacroSystem.from_micro(sub_u, (micro_unit(0), micro_unit(1)), ((1, 1),))
        assert mac_u.state == (1, 1)

        # 4. Common-predecessor vs disjoint-support controls at 2^-600:
        # distinguishes a true common predecessor from both a float64 product
        # check and independent per-unit .any() checks.
        q = 2.0**-600
        f_need_one = np.array([[1.0, 0.0], [1.0 - q, q]], dtype=float)
        f_need_zero = np.array([[1.0 - q, q], [1.0, 0.0]], dtype=float)
        reachable_tpm = FactoredTPM.from_factors(
            [f_need_one, f_need_one], parents=[(0,), (0,)]
        )
        disjoint_tpm = FactoredTPM.from_factors(
            [f_need_one, f_need_zero], parents=[(0,), (0,)]
        )
        sub_reach = Substrate.from_factored(reachable_tpm)
        sub_disjoint = Substrate.from_factored(disjoint_tpm)
        assert validate._state_in_image(reachable_tpm, (1, 1))
        assert not validate._state_in_image(disjoint_tpm, (1, 1))
        mac_reach = MacroSystem.from_micro(
            sub_reach, (micro_unit(0), micro_unit(1)), ((1, 1),)
        )
        assert mac_reach.state == (1, 1)
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            MacroSystem.from_micro(
                sub_disjoint, (micro_unit(0), micro_unit(1)), ((1, 1),)
            )
        with pytest.raises(exceptions.StateUnreachableForwardsError):
            MacroSystem(
                substrate=sub_disjoint,
                state=(1, 1),
                macro_units=(micro_unit(0), micro_unit(1)),
                micro_substrate=sub_disjoint,
                micro_history=((1, 1),),
                macro_cause_marginal=disjoint_tpm,
            )
        with pytest.raises(exceptions.StateUnreachableForwardsError):
            System(sub_disjoint, (1, 1))

        # Background-elimination controls: two rare background units agree on
        # x0=1 (reachable despite q*q == 0 in float64) vs disagree (x0=1 vs x0=0).
        f_sys = np.array([[0.25, 0.75], [0.75, 0.25]], dtype=float)
        bg_reach = FactoredTPM.from_factors(
            [f_sys, f_need_one, f_need_one], parents=[(0,), (0,), (0,)]
        )
        bg_disjoint = FactoredTPM.from_factors(
            [f_sys, f_need_one, f_need_zero], parents=[(0,), (0,), (0,)]
        )
        cm_reach = cause_marginal(bg_reach, (0, 1, 1), (0,))
        tables_reach, _ = cause_marginal_compact(bg_reach, (0, 1, 1), (0,))
        np.testing.assert_array_equal(tables_reach[0], bg_reach.compact_factor(0))
        np.testing.assert_allclose(
            cm_reach.factor(0)[1, 0, 0], f_sys[1], rtol=0.0, atol=0.0
        )
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            cause_marginal(bg_disjoint, (0, 1, 1), (0,))
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            cause_marginal_compact(bg_disjoint, (0, 1, 1), (0,))


def test_extreme_probability_elimination_and_delayed_normalization():
    """Sum-product elimination and Eq. 4 weighted sums preserve support and
    accuracy across extreme subnormal scales on both dense and compact paths."""

    def _binary_factor(on):
        p = np.asarray(on, dtype=float)
        return np.stack((1.0 - p, p), axis=-1)

    # 1. Late-masking underflow controls through public cause_marginal and
    # cause_marginal_compact: eliminating binary bg unit 2 leaves [1, 2*t^2]
    # on bg unit 1 before a later factor masks ([0, 1]) or weights ([t, 1]^2)
    # unit 1. Ternary system unit 0 has P(Y_0=0 | X_1) = [0.5, 0.5] so its own
    # observation is neutral and its Eq. 4 factor reads out [0.5, w_0/2, w_1/2].
    f_ternary = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5]], dtype=float)
    f_neutral = np.array([0.5, 0.5], dtype=float)
    for t in (2.0**-600, 1e-180):
        a_factor = _binary_factor([[1.0, t], [0.0, t]])
        b_factor = _binary_factor([0.0, 1.0])
        c_factor = _binary_factor([t, 1.0])

        tpm_mask = FactoredTPM.from_factors(
            [f_ternary, f_neutral, a_factor, a_factor, b_factor],
            parents=[(1,), (), (2, 1), (2, 1), (1,)],
        )
        st_mask = (0, 1, 1, 1, 1)
        assert validate._state_in_image(tpm_mask, st_mask)
        cm_mask = cause_marginal(tpm_mask, st_mask, (0,))
        tables_mask, _ = cause_marginal_compact(tpm_mask, st_mask, (0,))
        np.testing.assert_allclose(
            cm_mask.factor(0).reshape(-1, 3)[0], [0.5, 0.0, 0.5], rtol=0.0, atol=1e-15
        )
        np.testing.assert_allclose(tables_mask[0], [0.5, 0.0, 0.5], rtol=0.0, atol=1e-15)

        tpm_ratio = FactoredTPM.from_factors(
            [f_ternary, f_neutral, a_factor, a_factor, c_factor, c_factor],
            parents=[(1,), (), (2, 1), (2, 1), (1,), (1,)],
        )
        st_ratio = (0, 1, 1, 1, 1, 1)
        assert validate._state_in_image(tpm_ratio, st_ratio)
        cm_ratio = cause_marginal(tpm_ratio, st_ratio, (0,))
        tables_ratio, _ = cause_marginal_compact(tpm_ratio, st_ratio, (0,))
        np.testing.assert_allclose(
            cm_ratio.factor(0).reshape(-1, 3)[0],
            [0.5, 1.0 / 6.0, 1.0 / 3.0],
            rtol=0.0,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            tables_ratio[0], [0.5, 1.0 / 6.0, 1.0 / 3.0], rtol=0.0, atol=1e-15
        )

    # 2. Public-path intermediate underflow (both dense and compact, both
    # parent axis orders) and compact summed/peak division underflow at 2^-1074.
    for power in (300, 538, 600, 1073):
        q = 2.0 ** (-power)
        f_out = _binary_factor([0.25, 0.75])
        g_raw = np.array([[1.0, q], [0.5, q / 2.0]], dtype=float)
        for parents_pair, g_arr in (
            ((0, 1), _binary_factor(g_raw)),
            ((1, 0), _binary_factor(g_raw.T)),
        ):
            for mode, expected_on in (("weighted", 0.625), ("only", 0.75)):
                edges = (
                    [_binary_factor([q, 1.0])] * 2
                    if mode == "weighted"
                    else [_binary_factor([0.0, 1.0])]
                )
                tpm_int = FactoredTPM.from_factors(
                    [f_out, g_arr, g_arr, *edges],
                    parents=[(1,), parents_pair, parents_pair, *[(1,)] * len(edges)],
                )
                st = (1,) * tpm_int.n_units
                assert validate._state_in_image(tpm_int, st)
                cm_dense = cause_marginal(tpm_int, st, (0,))
                tables_cmp, _ = cause_marginal_compact(tpm_int, st, (0,))
                np.testing.assert_allclose(
                    [
                        float(cm_dense.factor(0).reshape(-1, 2)[0, -1]),
                        float(tables_cmp[0][-1]),
                    ],
                    expected_on,
                    rtol=0.0,
                    atol=1e-15,
                )

    for power in (1073, 1074):
        t_sub = 2.0 ** (-power)
        tpm_div = FactoredTPM.from_factors(
            [
                _binary_factor([0.25, 0.75]),
                _binary_factor([[1.0, t_sub], [1.0, 0.0]]),
                _binary_factor([0.0, 1.0]),
            ],
            parents=[(1,), (0, 1), (1,)],
        )
        assert validate._state_in_image(tpm_div, (1, 1, 1))
        cm_div = cause_marginal(tpm_div, (1, 1, 1), (0,))
        tables_div, _ = cause_marginal_compact(tpm_div, (1, 1, 1), (0,))
        np.testing.assert_allclose(
            cm_div.factor(0).reshape(-1, 2)[0], [0.25, 0.75], rtol=0.0, atol=1e-15
        )
        np.testing.assert_allclose(tables_div[0], [0.25, 0.75], rtol=0.0, atol=1e-15)

    # 3. Delayed normalization through the final weighted sum: subnormal
    # outputs [t, t] and [t, 5t] with equal posterior [0.5, 0.5] give exact t
    # and 3t, and unrepresentable posterior cells [1, t/2, t/2, t/2] summing to
    # (3t/4) / (1 + 3t/2) round to exact t at t = 2^-1074.
    t_min = 2.0**-1074
    for obs_state, pair_on, expected_val in (
        ((1, 1), [t_min, t_min], t_min),
        ((0, 1), [t_min, t_min], t_min),
        ((0, 1), [t_min, 5.0 * t_min], 3.0 * t_min),
    ):
        tpm_w = FactoredTPM.from_factors(
            [_binary_factor(pair_on), _binary_factor([0.5, 0.5])],
            parents=[(1,), (1,)],
        )
        cm_w = cause_marginal(tpm_w, obs_state, (0,))
        tables_w, _ = cause_marginal_compact(tpm_w, obs_state, (0,))
        assert float(cm_w.factor(0).reshape(-1, 2)[0, 1]) == expected_val
        assert float(tables_w[0][1]) == expected_val

    f_post = _binary_factor(np.array([0.0, 0.5, 0.5, 0.5]).reshape(2, 2))
    g_post = _binary_factor(np.array([1.0, t_min, t_min, t_min]).reshape(2, 2))
    h_post = _binary_factor(np.ones((2, 2)))
    tpm_post = FactoredTPM.from_factors([f_post, g_post, h_post], parents=[(1, 2)] * 3)
    cm_post = cause_marginal(tpm_post, (0, 1, 1), (0,))
    tables_post, _ = cause_marginal_compact(tpm_post, (0, 1, 1), (0,))
    assert float(cm_post.factor(0).reshape(-1, 2)[0, 1]) == t_min
    assert float(tables_post[0][1]) == t_min


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_background_average_straddles_last_binary64_midpoint(preset):
    """Unequal posterior masses round to opposite sides of the zero boundary."""
    t = math.ulp(0.0)
    a = math.nextafter(0.75, 0)
    b = 0.75
    state = (1, 1)
    units = (micro_unit(0),)
    on = t * np.eye(2)
    observed = np.stack((1.0 - on, on), axis=-1)

    with config.override(**preset, parallel=False, progress_bars=False):
        for pair in ((a, b), (b, a), (b, b), (0.5, b)):
            g = np.array(pair)
            tpm = FactoredTPM.from_factors(
                [observed, np.stack((1.0 - g, g), axis=-1)],
                parents=[(0, 1), (1,)],
            )
            # With an observed ON, the two predecessor bits must agree.
            # The denominator a+b rounds to 1.5, erasing the strict order.
            norm = sum(map(Fraction, pair))
            want = [float(Fraction(t) * x / norm) for x in map(Fraction, pair)]
            sub = Substrate.from_factored(tpm)
            macro, _ = macro_tpms(sub, units, (state,))
            dense = cause_marginal(tpm, state, (0,)).factor(0)
            compact = cause_marginal_compact(tpm, state, (0,))[0][0]
            for table in (dense, compact, macro.factor(0)):
                np.testing.assert_array_equal(table.reshape(-1, 2)[:, 1], want)
            if any(want):
                assert MacroSystem.from_micro(sub, units, (state,)).state == (1,)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_macro_midpoint_is_independent_of_unused_or_units(preset):
    """Averaging over three equally likely inputs preserves a constant factor."""
    t = math.ulp(0.0)
    a, b = math.nextafter(0.75, 0), 0.75
    # The larger posterior mass puts t * b / (a + b) just above t / 2.
    # Two unrelated averages using rounded thirds can push it below.
    assert float(Fraction(t) * Fraction(b) / (Fraction(a) + Fraction(b))) == t
    f = np.array([[1.0, 0.0], [1.0, t]])
    g = np.array([[1.0 - a, a], [1.0 - b, b]])
    neutral = np.array([0.5, 0.5])
    tpm = FactoredTPM.from_factors(
        [f] + [neutral] * 4 + [g], parents=[(5,)] + [()] * 4 + [(5,)]
    )
    units = (
        micro_unit(0),
        MacroUnit((1, 2), 1, (0, 1, 1, 1)),
        MacroUnit((3, 4), 1, (0, 1, 1, 1)),
    )
    with config.override(**preset, parallel=False, progress_bars=False):
        state = (0,) * 5 + (1,)
        cause, _ = macro_tpms(Substrate.from_factored(tpm), units, (state,))
        np.testing.assert_array_equal(cause.factor(0)[..., 1], t)


def test_zero_boundary_replay_is_bounded(monkeypatch):
    """The exact replay limit includes the output axis, even on sparse TPMs."""
    from pyphi.core.tpm import _dyadic

    assert _dyadic.fits((2,) * 11, 2)
    assert not _dyadic.fits((2,) * 12, 2)
    assert not _dyadic.fits((2,) * 11, 3)
    assert not _dyadic.fits((2,) * 100, 2)

    def fail(*args):
        pytest.fail("unexpected dense background replay")

    monkeypatch.setattr(_dyadic, "background_weights", fail)
    t = math.ulp(0.0)
    table = np.array([[1.0, t], [1.0, 0.0]])
    neutral = np.array([0.5, 0.5])
    for n in (12, 100):
        tpm = FactoredTPM.from_factors(
            [table] + [neutral] * (n - 1), parents=[(1,)] + [()] * (n - 1)
        )
        state = (0,) * n
        compact = cause_marginal_compact(tpm, state, (0,))[0][0]
        assert compact[1] == 0.0
        if n == 12:
            dense = cause_marginal(tpm, state, (0,)).factor(0)
            assert dense.reshape(-1, 2)[0, 1] == 0.0


def test_compact_cause_marginal_intermediate_cap_above_63_kept_vars():
    """Compact cause marginalization enforces the intermediate-size cap even
    when 64 binary kept variables would overflow int64 np.prod(shape) to 0."""
    n_sys = 64
    f_sys = np.array([[0.75, 0.25], [0.25, 0.75]], dtype=float)
    f_const = np.array([0.5, 0.5], dtype=float)
    f_zero_on = np.array([1.0, 0.0], dtype=float)
    f_need_one = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    f_need_zero = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    q = 2.0**-600
    f_underflow = np.array([[1.0 - q, q], [0.0, 1.0]], dtype=float)

    base_factors = [f_sys] * n_sys + [f_const] * n_sys
    base_parents = [(n_sys + i,) for i in range(n_sys)] + [()] * n_sys
    sys_nodes = tuple(range(n_sys))

    # 1. Non-empty active factors in _align_and_multiply_compact.
    tpm_active = FactoredTPM.from_factors(base_factors, parents=base_parents)
    with pytest.raises(exceptions.IntractableCauseInversionError):
        cause_marginal_compact(tpm_active, (1,) * (2 * n_sys), sys_nodes)

    # 2. Zero-factor early exit in _compact_sum_product.
    zero_factors = list(base_factors)
    zero_factors[n_sys] = f_zero_on
    tpm_zero = FactoredTPM.from_factors(zero_factors, parents=base_parents)
    with pytest.raises(exceptions.IntractableCauseInversionError):
        cause_marginal_compact(tpm_zero, (1,) * (2 * n_sys), sys_nodes)

    # 3. Zero-sum early exit during elimination in _compact_sum_product.
    tpm_elim_zero = FactoredTPM.from_factors(
        [*base_factors, f_need_one, f_need_zero],
        parents=[*base_parents, (2 * n_sys,), (2 * n_sys,)],
    )
    with pytest.raises(exceptions.IntractableCauseInversionError):
        cause_marginal_compact(tpm_elim_zero, (1,) * (2 * n_sys + 2), sys_nodes)

    # 4. Exponent-tracked fallback hitting _align_and_mul_frexp_compact.
    tpm_frexp_active = FactoredTPM.from_factors(
        [*base_factors, f_underflow, f_underflow],
        parents=[*base_parents, (2 * n_sys,), (2 * n_sys,)],
    )
    with pytest.raises(exceptions.IntractableCauseInversionError):
        cause_marginal_compact(tpm_frexp_active, (1,) * (2 * n_sys + 2), sys_nodes)

    # 5. Exponent-tracked fallback hitting zero-sum early exit in elimination.
    tpm_frexp_zero = FactoredTPM.from_factors(
        [*base_factors, f_underflow, f_underflow, f_need_one, f_need_zero],
        parents=[
            *base_parents,
            (2 * n_sys,),
            (2 * n_sys,),
            (2 * n_sys + 2,),
            (2 * n_sys + 2,),
        ],
    )
    with pytest.raises(exceptions.IntractableCauseInversionError):
        cause_marginal_compact(tpm_frexp_zero, (1,) * (2 * n_sys + 4), sys_nodes)
