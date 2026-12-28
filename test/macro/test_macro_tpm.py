"""Tests for pyphi.macro.tpm: the four-step macro TPM construction."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.convert import state_by_unit2state_by_state
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.examples import marshall_2026_fig4_substrate
from pyphi.macro.system import MacroSystem
from pyphi.macro.tpm import _background_weights_cause
from pyphi.macro.tpm import _discounted_probabilities
from pyphi.macro.tpm import _full_transition_matrix
from pyphi.macro.tpm import _unit_final_state_proportions
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate
from pyphi.system import System
from test.golden.scale import one_step_tpms
from test.golden.scale import pair_ring_substrate
from test.golden.scale import pair_units
from test.golden.scale import scale_case
from test.hypothesis_utils import POSITIVE_LEVELS
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import unit_subset
from test.macro.test_macro_sequence_distributions import _peak_bytes

CG_TPM = np.array(
    [
        [0.05, 0.05, 0.05, 0.05],
        [0.06, 0.15, 0.05, 0.05],
        [0.15, 0.06, 0.05, 0.05],
        [0.16, 0.16, 0.85, 0.85],
        [0.05, 0.05, 0.06, 0.15],
        [0.06, 0.15, 0.06, 0.15],
        [0.15, 0.06, 0.06, 0.15],
        [0.16, 0.16, 0.86, 0.95],
        [0.05, 0.05, 0.15, 0.06],
        [0.06, 0.15, 0.15, 0.06],
        [0.15, 0.06, 0.15, 0.06],
        [0.16, 0.16, 0.95, 0.86],
        [0.85, 0.85, 0.16, 0.16],
        [0.86, 0.95, 0.16, 0.16],
        [0.95, 0.86, 0.16, 0.16],
        [0.96, 0.96, 0.96, 0.96],
    ]
)


def _bbx_micro_tpm():
    n = 8
    states = [tuple((i >> k) & 1 for k in range(n)) for i in range(2**n)]
    tpm = np.zeros((2**n, n))
    for r, cs in enumerate(states):
        p = tpm[r]
        p[0] = 0.01 + 0.01 * cs[0] + 0.1 * cs[3] + 0.8 * cs[6] + 0.05 * cs[1]
        p[1] = 0.01 + 0.01 * cs[1] + 0.1 * cs[3] + 0.8 * cs[6] + 0.05 * cs[0]
        p[2] = (
            0.01
            + 0.01 * cs[2]
            + 0.85 * int(cs[0] + cs[1] > 0)
            + 0.1 * int(cs[0] + cs[1] == 2)
        )
        p[3] = 0.01 + 0.01 * cs[3] + 0.85 * cs[2] + 0.05 * (cs[0] + cs[1])
        p[4] = 0.01 + 0.01 * cs[4] + 0.1 * cs[7] + 0.8 * cs[2] + 0.05 * cs[5]
        p[5] = 0.01 + 0.01 * cs[5] + 0.1 * cs[7] + 0.8 * cs[2] + 0.05 * cs[4]
        p[6] = (
            0.01
            + 0.01 * cs[6]
            + 0.85 * int(cs[4] + cs[5] > 0)
            + 0.1 * int(cs[4] + cs[5] == 2)
        )
        p[7] = 0.01 + 0.01 * cs[7] + 0.85 * cs[6] + 0.05 * (cs[4] + cs[5])
    return tpm


def _asymmetric_substrate():
    """Asymmetric 4-unit substrate: every unit has a distinct rule, so axis
    or endianness errors cannot cancel."""
    n = 4
    states = [tuple((i >> k) & 1 for k in range(n)) for i in range(2**n)]
    tpm = np.zeros((2**n, n))
    for r, s in enumerate(states):
        tpm[r, 0] = 0.1 + 0.5 * s[1] + 0.3 * s[3]
        tpm[r, 1] = 0.2 + 0.7 * s[0]
        tpm[r, 2] = 0.05 + 0.6 * s[0] * s[1] + 0.3 * s[3]
        tpm[r, 3] = 0.9 - 0.8 * s[2]
    return Substrate(tpm, unit_labels=("A", "B", "C", "D"))


def _flat_on_probabilities(substrate):
    """(2**n, n) ON probabilities, little-endian rows, from the factors."""
    factored = substrate.factored_tpm
    n = factored.n_units
    return np.stack(
        [factored.factor(i)[..., 1].reshape(-1, order="F") for i in range(n)],
        axis=1,
    )


class TestDiscounting:
    def test_constituent_rows_untouched(self):
        substrate = _asymmetric_substrate()
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
            MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
        )
        original = _flat_on_probabilities(substrate)
        discounted = _discounted_probabilities(substrate.factored_tpm, units, 0)
        # Eq 27: units 0 and 1 keep all connections
        assert np.array_equal(discounted[:, 0], original[:, 0])
        assert np.array_equal(discounted[:, 1], original[:, 1])

    def test_other_system_units_fully_noised(self):
        substrate = _asymmetric_substrate()
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
            MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
        )
        original = _flat_on_probabilities(substrate)
        discounted = _discounted_probabilities(substrate.factored_tpm, units, 0)
        # Eq 28: units 2 and 3 become the uniform-average marginal
        for i in (2, 3):
            assert np.allclose(discounted[:, i], original[:, i].mean())

    def test_unapportioned_background_fully_noised(self):
        substrate = _asymmetric_substrate()
        units = (MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),)
        original = _flat_on_probabilities(substrate)
        discounted = _discounted_probabilities(substrate.factored_tpm, units, 0)
        for i in (2, 3):
            assert np.allclose(discounted[:, i], original[:, i].mean())

    def test_apportioned_background_keeps_patron_inputs_only(self):
        substrate = _asymmetric_substrate()
        # Unit over (0, 1) with background unit 2 apportioned to it;
        # unit 3 is unapportioned background. Unit 2's original rule is
        # 0.05 + 0.6*s0*s1 + 0.3*s3: after Eq 29 noising over unit 3
        # (outside U union W = {0, 1, 2}) the row keeps its dependence
        # on the patron constituents 0, 1 but averages s3 to 0.5.
        units = (
            MacroUnit(
                (0, 1),
                1,
                coarse_grain(2, on_counts={2}),
                background_apportionment=(2,),
            ),
        )
        discounted = _discounted_probabilities(substrate.factored_tpm, units, 0)
        n = 4
        idx = np.arange(2**n)
        s0 = (idx >> 0) & 1
        s1 = (idx >> 1) & 1
        expected = 0.05 + 0.6 * s0 * s1 + 0.3 * 0.5
        assert np.allclose(discounted[:, 2], expected, atol=1e-15)
        # Unit 3 is unapportioned: fully noised (Eq 28)
        original = _flat_on_probabilities(substrate)
        assert np.allclose(discounted[:, 3], original[:, 3].mean())

    def test_little_endian_row_order_pinned(self):
        substrate = _asymmetric_substrate()
        units = (MacroUnit((0, 1, 2, 3), 1, coarse_grain(4, on_counts={4})),)
        discounted = _discounted_probabilities(substrate.factored_tpm, units, 0)
        # row index 1 = state (1,0,0,0): unit 1's rule = 0.2 + 0.7*s[0]
        assert discounted[1, 1] == pytest.approx(0.9)
        # row index 2 = state (0,1,0,0): unit 0's rule = 0.1 + 0.5*s[1]
        assert discounted[2, 0] == pytest.approx(0.6)


class TestTransitionMatrix:
    def test_rows_stochastic(self):
        substrate = _asymmetric_substrate()
        on = _flat_on_probabilities(substrate)
        P = _full_transition_matrix(on, 1.0 - on)
        assert np.allclose(P.sum(axis=1), 1.0)

    def test_hand_checked_entry(self):
        substrate = _asymmetric_substrate()
        on = _flat_on_probabilities(substrate)
        P = _full_transition_matrix(on, 1.0 - on)
        # From state (1,0,0,0) (row 1) to state (1,1,0,0) (column 3):
        # at s = (1,0,0,0): pA = 0.1, pB = 0.9, pC = 0.05, pD = 0.9
        # p = pA * pB * (1 - pC) * (1 - pD)
        expected = 0.1 * 0.9 * 0.95 * 0.1
        assert P[1, 3] == pytest.approx(expected, abs=1e-15)


class TestFinalStateProportions:
    def test_tau1_uniform_over_preimage(self):
        unit = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))
        r0 = _unit_final_state_proportions(unit, 0)
        r1 = _unit_final_state_proportions(unit, 1)
        assert np.allclose(r0, [1 / 3, 1 / 3, 1 / 3, 0.0])
        assert np.allclose(r1, [0.0, 0.0, 0.0, 1.0])

    def test_blackbox_counts_prefix_multiplicity(self):
        # tau = 2 over 1 constituent, state = final update: preimages
        # {(a, j) : a free} -> uniform over the final state only.
        unit = MacroUnit((0,), 2, blackbox(1, 2, (0,)))
        assert np.allclose(_unit_final_state_proportions(unit, 1), [0.0, 1.0])
        assert np.allclose(_unit_final_state_proportions(unit, 0), [1.0, 0.0])

    def test_sums_to_one(self):
        unit = MacroUnit((0, 1), 2, blackbox(2, 2, (1,)))
        for j in (0, 1):
            assert _unit_final_state_proportions(unit, j).sum() == pytest.approx(1.0)


class TestBackgroundWeights:
    def test_cause_weights_hand_bayes(self):
        """q_c (Eq 34) on the asymmetric substrate, system = {0}.

        q_c(w) = sum_{uS} P(earliest | (w, uS)) / sum_u P(earliest | u),
        with earliest = the current state for tau = 1.
        """
        substrate = _asymmetric_substrate()
        earliest = (1, 0, 1, 0)
        q = _background_weights_cause(
            substrate.factored_tpm, system_indices=(0,), earliest=earliest
        )
        on = _flat_on_probabilities(substrate)
        # P(earliest | u) for all 16 prior states u
        likelihood = np.ones(16)
        for i in range(4):
            p = on[:, i]
            likelihood *= p if earliest[i] == 1 else 1 - p
        # background = units 1,2,3; sum over the system bit (unit 0)
        idx = np.arange(16)
        w_index = ((idx >> 1) & 1) | (((idx >> 2) & 1) << 1) | (((idx >> 3) & 1) << 2)
        expected = np.zeros(8)
        np.add.at(expected, w_index, likelihood)
        expected /= likelihood.sum()
        assert np.allclose(q, expected, atol=1e-15)
        assert q.sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("system", [(), (0,)])
    def test_unreachable_earliest_state_raises(self, system):
        # A deterministic substrate where state (0,) cannot be reached:
        tpm = np.array([[1.0], [1.0]])  # always ON
        substrate = Substrate(tpm, unit_labels=("A",))
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            _background_weights_cause(
                substrate.factored_tpm, system_indices=system, earliest=(0,)
            )


class TestHandComputedTinyCase:
    """Authors' 'minimal' example: 2 micro units, 1 macro unit, tau=1.

    alpha = coarse-grain of (A, B), ON iff both ON. Empty background.
    Hand computation (matches the authors' hand-derived min_macro TPM):
      T(alpha'=1 | alpha=0)
        = mean over preimage {00, 10, 01} of p(A'=1)p(B'=1)
        = (0.05*0.05 + 0.05*0.06 + 0.06*0.05) / 3
        = 0.05*0.05 + 2*0.01*0.05/3
      T(alpha'=1 | alpha=1) = 0.95*0.95
    """

    def test_min_macro_tpm(self):
        substrate = marshall_2026_fig4_substrate()
        units = (MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),)
        cause, effect = macro_tpms(substrate, units, ((0, 0),))
        expected_off = 0.05 * 0.05 + 2 * 0.01 * 0.05 / 3
        expected_on = 0.95 * 0.95
        for tpm in (cause, effect):
            factor = tpm.factor(0)
            assert factor.shape == (2, 2)
            assert factor[0, 1] == pytest.approx(expected_off, abs=1e-15)
            assert factor[1, 1] == pytest.approx(expected_on, abs=1e-15)
            assert np.allclose(factor.sum(axis=-1), 1.0)


class TestPaperExampleTPMs:
    def test_cg_construction_exact(self):
        """Example 2. The construction values are derived in closed form.

        The authors' committed macro TPM (their repo, results from a
        hand-entered matrix) contains a rounding (0.006833 for 0.0615/9)
        and a hand-entry error (0.9212 where the construction gives
        0.96**2 = 0.9216); rows (1,0)/(0,1) match exactly. The committed
        bbx TPM is computed rather than hand-entered and has no such
        discrepancy (see the next test).
        """
        substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
            MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
        )
        cause, effect = macro_tpms(substrate, units, ((0, 0, 0, 0),))
        expected = np.array(
            [
                [0.0615 / 9, 0.0615 / 9],
                [0.0256, 0.7855],
                [0.7855, 0.0256],
                [0.9216, 0.9216],
            ]
        )
        for tpm in (cause, effect):
            built = np.stack(
                [tpm.factor(i)[..., 1].reshape(-1, order="F") for i in range(2)],
                axis=1,
            )
            assert np.allclose(built, expected, atol=1e-14)

    def test_bbx_construction_matches_authors_computation(self):
        """Example 3: must equal the authors' computed TPM to ~1e-15.

        Their computation (repo, `_get_blackbox_example_macro_tpm`):
        square the state-by-state micro TPM, condition on the (C, G)
        preimage of the current macro state, and read out C / G at the
        final update. For this wiring that shortcut coincides with the
        full construction because external influence enters each half
        only via the conditioned units at the window start.
        """
        micro = _bbx_micro_tpm()
        substrate = Substrate(micro, unit_labels=tuple("ABCDEFGH"))
        units = (
            MacroUnit((0, 1, 2, 3), 2, blackbox(4, 2, (2,))),
            MacroUnit((4, 5, 6, 7), 2, blackbox(4, 2, (2,))),
        )
        ones = (1,) * 8
        cause, effect = macro_tpms(substrate, units, (ones, ones))

        sbs = state_by_unit2state_by_state(micro)
        tpm2 = sbs @ sbs
        idx = np.arange(2**8)
        c_bit = (idx >> 2) & 1
        g_bit = (idx >> 6) & 1
        expected = np.zeros((4, 2))
        for si, (a, b) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            rows = np.where((c_bit == a) & (g_bit == b))[0]
            expected[si, 0] = tpm2[rows][:, c_bit == 1].sum(axis=1).mean()
            expected[si, 1] = tpm2[rows][:, g_bit == 1].sum(axis=1).mean()

        for tpm in (cause, effect):
            built = np.stack(
                [tpm.factor(i)[..., 1].reshape(-1, order="F") for i in range(2)],
                axis=1,
            )
            assert np.allclose(built, expected, atol=1e-13)


class TestMicroReductionWithBackground:
    """Identity macroing of a proper subset must reproduce System's
    background-conditioned TPMs exactly (Eqs 33-34 reduce to IIT 4.0
    Eq 4 at tau = 1)."""

    @pytest.mark.parametrize("subset", [(0,), (0, 1), (1, 3)])
    def test_identity_subset_equals_proper_tpms(self, subset):
        self._assert_identity(_asymmetric_substrate(), (1, 0, 1, 0), subset)

    @staticmethod
    def _assert_identity(substrate, state, subset):
        units = tuple(micro_unit(i) for i in subset)
        cause, effect = macro_tpms(substrate, units, (state,))
        system = System(substrate, state, subset=subset)
        for built, reference in (
            (cause, system.proper_cause_marginal),
            (effect, system.proper_effect_marginal),
        ):
            for k in range(len(subset)):
                # An axis has length 1 if the unit doesn't depend on that input.
                actual, expected = np.broadcast_arrays(
                    built.factor(k), reference.factor(k)
                )
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)

    @settings(max_examples=example_budget(15), deadline=None)
    @given(data=st.data())
    def test_generated_micro_units_with_background(self, data):
        substrate, _, state = data.draw(
            binary_transition(2, 4, fully_connected=False, levels=POSITIVE_LEVELS)
        )
        excluded = data.draw(st.sampled_from(substrate.unit_indices))
        subset = data.draw(
            unit_subset(tuple(i for i in substrate.unit_indices if i != excluded))
        )
        with config.override(**presets.iit4_2026):
            self._assert_identity(substrate, state, subset)

    def test_cause_and_effect_differ_with_background(self):
        substrate = _asymmetric_substrate()
        state = (1, 0, 1, 0)
        units = (micro_unit(0), micro_unit(1))
        cause, effect = macro_tpms(substrate, units, (state,))
        assert not all(np.allclose(cause.factor(k), effect.factor(k)) for k in range(2))


class TestApportionedBackgroundPath:
    """Eq 29 path: no published anchor (all three paper examples have
    empty background) -- unit-level checks only until sub-project 3."""

    def test_apportionment_invisible_at_tau_1(self):
        substrate = _asymmetric_substrate()
        state = (1, 0, 1, 0)
        plain = (MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),)
        apportioned = (
            MacroUnit(
                (0, 1),
                1,
                coarse_grain(2, on_counts={2}),
                background_apportionment=(3,),
            ),
        )
        # tau = 1: Step 1 noising never feeds back into U^J
        _, effect_plain = macro_tpms(substrate, plain, (state,))
        _, effect_app = macro_tpms(substrate, apportioned, (state,))
        assert np.allclose(effect_plain.factor(0), effect_app.factor(0))

    def test_apportionment_bites_at_tau_2(self):
        # Apportioning only unit 3 would NOT change the TPM here: unit
        # 3's sole input (unit 2) lies outside U union W, so its Eq 29
        # row averages to the same constant as full Eq 28 noise.
        # Apportioning both 2 and 3 keeps unit 3's dependence on unit 2,
        # whose state then feeds back into unit 0 at the second update.
        substrate = _asymmetric_substrate()
        history = ((1, 0, 1, 0), (1, 1, 0, 0))
        plain = (MacroUnit((0, 1), 2, blackbox(2, 2, (0,))),)
        apportioned = (
            MacroUnit((0, 1), 2, blackbox(2, 2, (0,)), background_apportionment=(2, 3)),
        )
        _, effect_plain = macro_tpms(substrate, plain, history)
        _, effect_app = macro_tpms(substrate, apportioned, history)
        assert not np.allclose(effect_plain.factor(0), effect_app.factor(0))

    def test_outputs_are_stochastic(self):
        substrate = _asymmetric_substrate()
        history = ((1, 0, 1, 0), (1, 1, 0, 0))
        units = (
            MacroUnit((0, 1), 2, blackbox(2, 2, (0,)), background_apportionment=(3,)),
            MacroUnit((2,), 2, blackbox(1, 2, (0,))),
        )
        cause, effect = macro_tpms(substrate, units, history)
        for tpm in (cause, effect):
            for k in range(2):
                assert np.allclose(tpm.factor(k).sum(axis=-1), 1.0)


class TestSparseFactors:
    """Connectivity-sparse micro substrates (size-1 non-input factor axes)."""

    @staticmethod
    def _sparse_factors():
        # 0 <-> 1 copy each other; 2 has a self-loop. Non-input axes size 1.
        f0 = np.zeros((1, 2, 1, 2))
        f0[0, 0, 0] = [1, 0]
        f0[0, 1, 0] = [0, 1]
        f1 = np.zeros((2, 1, 1, 2))
        f1[0, 0, 0] = [1, 0]
        f1[1, 0, 0] = [0, 1]
        f2 = np.zeros((1, 1, 2, 2))
        f2[0, 0, 0] = [1, 0]
        f2[0, 0, 1] = [0, 1]
        return [f0, f1, f2]

    def test_discounted_probabilities_full_universe_shape(self):
        factored = FactoredTPM(factors=self._sparse_factors())
        unit = MacroUnit((0, 1), 1, coarse_grain(2, (1, 2)))
        on_probs = _discounted_probabilities(factored, (unit,), 0)
        assert on_probs.shape == (8, 3)

    @pytest.mark.parametrize(
        "units,state",
        [
            ((MacroUnit((0, 1), 1, coarse_grain(2, (1, 2))),), (0, 0, 0)),
            ((micro_unit(2), micro_unit(0), micro_unit(1)), (1, 0, 1)),
            ((MacroUnit((2, 0), 1, (0, 1, 0, 0)), micro_unit(1)), (1, 1, 0)),
        ],
    )
    @pytest.mark.parametrize("equal", [False, True])
    def test_macro_tpms_match_dense_control(self, units, state, equal):
        """The tables may have axes for units that are not inputs.

        With the same connectivity matrix, the two substrates are equal.
        """
        factors = self._sparse_factors()
        sparse_sub = Substrate.from_factored(FactoredTPM(factors=factors))
        dense_sub = Substrate(
            FactoredTPM(
                factors=[np.broadcast_to(f, (2, 2, 2, 2)).copy() for f in factors]
            ),
            cm=sparse_sub.cm if equal else None,
        )
        assert (dense_sub == sparse_sub) == equal
        cause_sparse, effect_sparse = macro_tpms(sparse_sub, units, (state,))
        cause_dense, effect_dense = macro_tpms(dense_sub, units, (state,))
        for got, expected in [
            (cause_sparse, cause_dense),
            (effect_sparse, effect_dense),
        ]:
            for i in range(got.n_units):
                np.testing.assert_array_equal(got.factor(i), expected.factor(i))

    def test_inputs_without_an_effect_leave_every_digit_as_it_is(self):
        """A table over all units gives the same numbers as tables over the inputs."""
        on = np.random.default_rng(0).random((4, 2, 2))
        few = FactoredTPM.from_factors(
            list(np.stack([1 - on, on], axis=-1)), [(0, 3), (0, 1), (1, 2), (2, 3)]
        )
        many = FactoredTPM([np.broadcast_to(few.factor(i), (2,) * 5) for i in range(4)])
        units = MacroUnit((0, 1), 1, coarse_grain(2, (2,))), micro_unit(2)
        for a, b in zip(
            macro_tpms(Substrate(few), units, ((0,) * 4,)),
            macro_tpms(Substrate(many), units, ((0,) * 4,)),
            strict=True,
        ):
            for i in range(len(units)):
                np.testing.assert_array_equal(a.factor(i), b.factor(i))


class TestPreconditionValidation:
    def test_short_history_rejected(self):
        substrate = _asymmetric_substrate()
        unit = MacroUnit((0, 1), 2, blackbox(2, 2, (0,)))
        with pytest.raises(ValueError, match="micro_history"):
            macro_tpms(substrate, (unit,), ((0, 0, 0, 0),))  # needs 2 entries

    def test_correct_history_accepted(self):
        substrate = _asymmetric_substrate()
        unit = MacroUnit((0, 1), 2, blackbox(2, 2, (0,)))
        cause, effect = macro_tpms(substrate, (unit,), ((0, 0, 0, 0), (0, 0, 0, 0)))
        assert cause.n_units == 1 and effect.n_units == 1

    def test_overlapping_units_rejected(self):
        substrate = _asymmetric_substrate()
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, (1, 2))),
            MacroUnit((1, 2), 1, coarse_grain(2, (1, 2))),
        )
        with pytest.raises(ValueError, match="disjoint"):
            macro_tpms(substrate, units, ((0, 0, 0, 0),))


def test_mixed_update_grain_anchor_uses_each_units_trailing_window():
    # C is the noisy background. J1 reads the trailing A;
    # J2 is on only when B is on at both of its two micro updates.
    a, b, c = np.indices((2, 2, 2))
    on_probabilities = (c | b, a & c, np.where(c, 0.9, 0.1))
    substrate = Substrate(
        marginals=[np.stack((1 - on, on), axis=-1) for on in on_probabilities]
    )
    units = (micro_unit(0), MacroUnit((1,), 2, (0, 0, 0, 1)))
    cause, effect = macro_tpms(substrate, units, [(0, 0, 1), (1, 0, 1)])

    np.testing.assert_allclose(effect.factor(0)[..., 1], [[1, 1], [1, 1]], atol=1e-12)
    np.testing.assert_allclose(
        effect.factor(1)[..., 1], [[0, 0], [0.375, 0.375]], atol=1e-12
    )
    np.testing.assert_allclose(
        cause.factor(0)[..., 1], [[14 / 15, 1], [14 / 15, 1]], atol=1e-12
    )
    np.testing.assert_allclose(cause.factor(1)[..., 1], [[0, 0], [0, 0]], atol=1e-12)


@pytest.mark.parametrize("n", [14, 16])
def test_large_universe_tau1_macro_tpms_stay_stochastic(n):
    """Regression: 14- and 16-unit pair rings must not drift past 1e-13
    (nor allocate a 2**n x 2**n transition matrix) at tau = 1."""

    substrate = pair_ring_substrate(n)
    state = (0,) * n

    # 1-unit micro candidate: previously crashed with
    # InvalidTPM("unit 0 at input state (0,): ... sum to 1, not 1").
    cause_1, effect_1 = one_step_tpms(substrate, (micro_unit(0),), (state,))
    for tpm in (cause_1, effect_1):
        np.testing.assert_allclose(tpm.factor(0).sum(axis=-1), 1.0, rtol=0, atol=1e-14)

    # Full n // 2 macro pairs covering all n micro units: exercises the
    # factored state-weight contraction without O(2**n) dot-product drift.
    pairs = pair_units(n)
    cause_p, effect_p = one_step_tpms(substrate, pairs, (state,))
    for tpm in (cause_p, effect_p):
        for k in range(n // 2):
            np.testing.assert_allclose(
                tpm.factor(k).sum(axis=-1), 1.0, rtol=0, atol=1e-14
            )

    if n == 16:
        # Even one binary macro outcome table over all starting states
        # would exceed this budget. Measure a fresh construction.
        with config.override(cache_macro_construction=False):
            peak = _peak_bytes(lambda: one_step_tpms(substrate, pairs, (state,)))
        assert peak < (1 << n) * 2 * np.dtype(np.float64).itemsize


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 1, 3), (2, 3, 0, 1)])
def test_background_weights_keep_both_rare_causes(order):
    # Each background value gives the same likelihood p². One can be
    # lost before the other becomes small, depending on the factor order.
    p = 1e-200
    on = [(p, 1.0), (p, 1.0), (1.0, p), (1.0, p)]
    factors = [np.array([[1.0 - x, x] for x in on[i]]) for i in order]
    tpm = FactoredTPM.from_factors(factors, parents=[(3,)] * 4)
    weights = _background_weights_cause(tpm, (0, 1, 2), (1,) * 4)
    np.testing.assert_array_equal(weights, [0.5, 0.5])


def test_background_weights_distinguish_underflow_from_impossibility():
    factors = [np.array([1.0 - p, p]) for p in (1e-90, 1e-250)]
    tpm = FactoredTPM.from_factors(factors, parents=[(), ()])
    np.testing.assert_array_equal(
        _background_weights_cause(tpm, (0,), (1, 1)), [0.5, 0.5]
    )


def test_background_weights_preserve_the_smallest_representable_tail():
    # Likelihoods 2**-1574 and 2**-500 give posterior odds of 2**-1074.
    factors = [np.array([[1.0, 2.0**-k], [0.0, 1.0]]) for k in (800, 274)]
    factors.append(np.array([1.0, 2.0**-500]))
    tpm = FactoredTPM.from_factors(factors, parents=[(2,), (2,), ()])
    weights = _background_weights_cause(tpm, (0, 1), (1,) * 3)
    np.testing.assert_array_equal(weights, [2.0**-1074, 1.0])


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_macro_background_average_preserves_representable_sums(preset):
    """Carry scale through both the posterior and the weighted average."""
    t = 2.0**-1074

    def factor(on):
        p = np.asarray(on, dtype=float)
        return np.stack((1 - p, p), axis=-1)

    def check(factors, state, expected):
        parents = tuple(range(1, len(state)))
        sub = Substrate.from_factors(factors, parents=[parents] * len(state))
        unit = micro_unit(0)
        macro = MacroSystem.from_micro(sub, (unit,), (state,))
        assert macro.state == (state[0],)
        np.testing.assert_array_equal(macro.cause_marginal.factor(0)[..., 1], expected)

    with config.override(**preset, parallel=False, progress_bars=False):
        # Equal posterior weights. Rounding the two products separately
        # gives zero or 2t and can make the observed ON state unreachable.
        check([factor([t, t]), factor([0.5, 0.5])], (1, 1), t)
        check([factor([t, 5 * t]), factor([0.625, 0.125])], (1, 1), 3 * t)
        # Three posterior cells round to zero individually. Their combined
        # contribution 3t / (4 + 6t) to the ON probability rounds to t.
        f = factor([[0.0, 0.5], [0.5, 0.5]])
        g = factor([[1.0, t], [t, t]])
        check([f, g, factor(np.ones((2, 2)))], (0, 1, 1), t)


def test_background_weights_cause_leading_system_axes_and_tiny_likelihood():
    """Leading system axes and near-subnormal likelihoods stay normalized."""
    n = 16
    p0 = 0.026596993576865856
    factors = [np.array([1.0 - p0, p0])] + [np.array([0.5, 0.5])] * (n - 1)
    ftpm = FactoredTPM.from_factors(factors, parents=[()] * n)
    weights = _background_weights_cause(ftpm, tuple(range(14)), (1,) + (0,) * (n - 1))
    assert abs(float(weights.sum()) - 1.0) < 1e-14

    # Product (1e-25)**16 = 1e-400 would underflow float64 without rescaling.
    tiny = [np.array([1.0 - 1e-25, 1e-25]) for _ in range(n)]
    ftpm_tiny = FactoredTPM.from_factors(tiny, parents=[()] * n)
    weights_tiny = _background_weights_cause(ftpm_tiny, (0, 1), (1,) * n)
    assert abs(float(weights_tiny.sum()) - 1.0) < 1e-14
    np.testing.assert_allclose(weights_tiny, 1.0 / (2 ** (n - 2)), rtol=0, atol=1e-15)


def test_eight_pairs_average_over_the_states_of_their_constituents():
    """Each pair is on when both of its units are, and reads itself and two others."""
    cause, effect = scale_case("macro_pairs")()
    assert cause == effect
    assert cause.n_units == 8
    # The probability that both units turn on, averaged over the three states in which
    # a pair is off and the one in which it is on.
    local = np.array(
        [
            [
                [0.1115200249115253, 0.1599099500083553],
                [0.875508049460558, 0.910799440040286],
            ],
            [
                [0.1599099500083553, 0.2249053957923929],
                [0.910799440040286, 0.9475134129135959],
            ],
        ]
    )
    for i in range(8):
        axes = ((i - 1) % 8, i, (i + 1) % 8)
        on = np.moveaxis(cause.factor(i)[..., 1], axes, (-3, -2, -1))
        np.testing.assert_allclose(
            on, np.broadcast_to(local, (2,) * 8), rtol=0, atol=1e-14
        )
