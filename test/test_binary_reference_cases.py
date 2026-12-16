"""Small reference calculations for binary IIT 4.0."""

import math
from itertools import permutations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import automorphism
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.formalism.iit4 import bounds
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import SearchBounds
from pyphi.macro import coarse_grain
from pyphi.macro.search import _decompositions
from pyphi.macro.search import complexes
from pyphi.macro.search import intrinsic_units
from pyphi.macro.search import valid_systems
from pyphi.macro.tpm import _background_weights_cause
from pyphi.macro.tpm import macro_tpms
from test.conftest import IIT_4_CONFIG
from test.macro.test_macro_tpm import MIN_TPM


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
            assert records[0].node_indices == (0, 1)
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
    sub = Substrate(np.column_stack([np.tile(MIN_TPM, (2, 1)), np.full(8, 0.5)]))
    current = (0, 0, 0)
    scope = SearchBounds(
        max_constituents=3, max_depth=2, apportionment="ENUMERATE", max_background=1
    )
    with IIT_4_CONFIG:
        assert len(intrinsic_units(sub, current, bounds=scope).units) == 13
        assert len(valid_systems(sub, current, bounds=scope)) == 22
        assert len(complexes(sub, current, bounds=scope).complexes) == 1
        assert tuple(scope.estimate(sub).judgments_by_level) == (7, 15)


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
