"""Tests for pyphi.macro.tpm: the cause and effect TPMs of a system of macro units."""

import tracemalloc
from fractions import Fraction
from itertools import pairwise
from itertools import product
from math import prod

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi.conf import presets
from pyphi.convert import state_by_unit2state_by_state
from pyphi.core.tpm import marginalization
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.examples import marshall_2026_fig4_substrate
from pyphi.macro.system import MacroSystem
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate
from pyphi.system import System
from test.golden.scale import pair_ring_substrate
from test.golden.scale import pair_units
from test.golden.scale import scale_case
from test.hypothesis_utils import POSITIVE_LEVELS
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import unit_subset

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


def _tpms_by_enumeration(substrate, units, history):
    """Compute the TPMs of macro units literally from Marshall et al. 2026, Eqs. 26-42.

    This adds up the probabilities of all sequences of micro states, as exact fractions.
    The arrays have one axis for the state of each micro unit.
    """
    n = substrate.size
    shape = (2,) * n
    micro = range(n)
    states = list(product((0, 1), repeat=n))
    system = [i for i in micro if any(i in unit.micro_constituents for unit in units)]
    background = tuple(i for i in micro if i not in system)

    @np.vectorize(otypes=[object])
    def probability(off, on):
        # The smaller one is exact. The larger one can have been rounded.
        return Fraction(on) if on <= off else 1 - Fraction(off)

    factors = [substrate.factored_tpm.factor(i) for i in micro]
    on = [np.broadcast_to(probability(f[..., 0], f[..., 1]), shape) for f in factors]

    def probability_of(state, on):
        return np.prod(
            [p if x else 1 - p for x, p in zip(state, on, strict=True)], axis=0
        )

    def state_of(unit, sequence, sites):
        axes = [sites.index(i) for i in unit.micro_constituents]
        return unit.state_from([[state[k] for k in axes] for state in sequence])

    # Eqs. 38-39: the sequences that lead to each state of the units, by their last state.
    counts = np.zeros((2,) * (len(units) + len(system)), dtype=object)
    longest = max(unit.micro_grain for unit in units)
    for sequence in product(product((0, 1), repeat=len(system)), repeat=longest):
        state = [state_of(unit, sequence[-unit.micro_grain :], system) for unit in units]
        counts[(*state, *sequence[-1])] += 1
    sites = tuple(range(len(units), counts.ndim))

    causes, effects = [], []
    for unit in units:
        # Eqs. 26-30: each micro unit responds to its inputs or to noise.
        inputs = {
            w: {*other.micro_constituents, *other.background_apportionment}
            for other in units
            for w in other.background_apportionment
        } | dict.fromkeys(unit.micro_constituents, micro)
        noise = [tuple(k for k in micro if k not in inputs.get(i, ())) for i in micro]
        modified = [
            np.broadcast_to(on[i].mean(axis=noise[i], keepdims=True), shape)
            for i in micro
        ]
        step = {state: probability_of(state, modified) for state in states}
        # Eqs. 31, 35-36: the probability that the next state of the unit is 1.
        reached = np.zeros(shape, dtype=object)
        for sequence in product(states, repeat=unit.micro_grain):
            if state_of(unit, sequence, micro):
                later = [step[after][before] for before, after in pairwise(sequence)]
                reached += step[sequence[0]] * prod(later)
        # Eqs. 32-34: the background in its current state, or averaged over its past.
        now = history[-1]
        effect = reached[tuple(slice(None) if i in system else now[i] for i in micro)]
        weights = probability_of(history[-unit.micro_grain], on)
        weights = weights.sum(axis=tuple(system), keepdims=True) / weights.sum()
        cause = (reached * weights).sum(axis=background)
        # Eq. 37: the average over the micro states that lead to each state of the units.
        for table, tpm in (cause, causes), (effect, effects):
            p = (counts * table).sum(axis=sites) / counts.sum(axis=sites)
            tpm.append(np.stack([1 - p, p], axis=-1).astype(float))
    return causes, effects


def _random_mapping(rng, digits):
    mapping = rng.integers(2, size=2**digits)
    mapping[rng.choice(2**digits, 2, replace=False)] = 0, 1
    return tuple(mapping.tolist())


def _random_system(seed, tiny):
    """Return a substrate, macro units in it, and states that can follow each other.

    With ``tiny``, some probabilities are close to 0 or 1.
    """
    rng = np.random.default_rng(seed)
    levels = [0.0, 0.05, 0.3, 0.7, 1.0]
    grains = [(1, 1), (1, 2), (2, 1)]
    if tiny:
        levels += [5 * 2.0**-1074, 1e-200, 1 - 2.0**-53]
    else:  # Fractions with such small numbers would take too long for these.
        grains += [(1, 3), (2, 2)]
    on = rng.choice(levels, size=(8, 3))
    order = rng.permutation(3).tolist()
    size = int(rng.integers(1, 4))
    system, background = order[:size], order[size:]
    first = int(rng.integers(1, size + 1))
    units = []
    for sites in filter(None, (system[:first], system[first:])):
        inner, outer = grains[rng.integers(len(grains))]
        if rng.random() < 0.5:
            constituents = [
                MacroUnit(group, inner, _random_mapping(rng, len(group) * inner))
                for group in filter(None, (sites[:2], sites[2:]))
            ]
        else:
            constituents, outer = sites, inner * outer
        apportioned = [
            background.pop() for _ in range(rng.integers(len(background) + 1))
        ]
        mapping = _random_mapping(rng, len(constituents) * outer)
        units.append(MacroUnit(constituents, outer, mapping, apportioned))
    state = rng.integers(2, size=3)
    history = []
    for _ in range(max(unit.micro_grain for unit in units)):
        state = (rng.random(3) < on[state @ (1, 2, 4)]).astype(int)
        history.append(tuple(state.tolist()))
    return Substrate(on), units, history


@pytest.mark.parametrize("seed", range(24))
def test_macro_tpms_match_their_definition(monkeypatch, seed):
    """Each probability is the exact one, rounded once, unless it needs large tables."""
    tiny = seed % 3 == 0
    system = _random_system(seed, tiny)
    expected = _tpms_by_enumeration(*system)
    for tpm, factors in zip(macro_tpms(*system), expected, strict=True):
        for i, factor in enumerate(factors):
            np.testing.assert_array_equal(tpm.factor(i), factor)
    if tiny:
        return
    # Without tables of integers, the calculation uses floats.
    monkeypatch.setattr(marginalization, "_MAX_INTEGER_ELEMENTS", 0)
    with config.override(cache_macro_construction=False):
        tpms = macro_tpms(*system)
    for tpm, factors in zip(tpms, expected, strict=True):
        for i, factor in enumerate(factors):
            np.testing.assert_allclose(tpm.factor(i), factor, rtol=0, atol=1e-14)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_phi_is_zero_if_a_macro_unit_has_no_effect_on_average(preset):
    """Equal averages must not differ by a rounding error.

    Each unit turns on with probability 0.5, 0.3 or 0.9 if none, one or both of the
    others are on. A macro unit is on if at least one of its two constituents is. When it
    is off, the third unit turns on with probability 0.5. When it is on, the probability
    is the average of 0.3, 0.3 and 0.9, which is also 0.5.
    """
    a, b, c = np.indices((2, 2, 2))
    level = np.array([0.5, 0.3, 0.9])
    on = [level[b + c], level[a + c], level[a + b]]
    substrate = Substrate(marginals=[np.stack([1 - p, p], axis=-1) for p in on])
    units = (MacroUnit((0, 1), 1, (0, 1, 1, 1)), micro_unit(2))
    with config.override(**preset, parallel=False, progress_bars=False):
        for state in product((0, 1), repeat=3):
            assert MacroSystem.from_micro(substrate, units, state).sia().phi == 0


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


class TestApportionedBackground:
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

    @pytest.mark.parametrize("update_grain", [1, 2, 3])
    def test_distant_units_do_not_matter(self, update_grain):
        """In a ring where each unit depends on the one before it, only two do.

        This also holds if the ring is given as an array, without its connections.
        """
        rng = np.random.default_rng(0)
        on = rng.random((100, 2))
        states = rng.integers(0, 2, size=(update_grain, 100))
        mapping = tuple(rng.integers(0, 2, size=4**update_grain).tolist())
        unit = MacroUnit((1, 2), update_grain, mapping)

        def ring(n):
            tables = np.stack([1 - on[:n], on[:n]], axis=-1)
            parents = [((i - 1) % n,) for i in range(n)]
            return Substrate.from_factors(tables, parents=parents)

        def tpms(substrate):
            history = [tuple(state[: substrate.size]) for state in states]
            return macro_tpms(substrate, (unit,), history)

        expected = tpms(ring(4))
        for substrate in (ring(100), Substrate(np.asarray(ring(10).tpm))):
            for got, small in zip(tpms(substrate), expected, strict=True):
                np.testing.assert_array_equal(got.factor(0), small.factor(0))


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
    substrate = pair_ring_substrate(n)
    state = (0,) * n

    cause_1, effect_1 = macro_tpms(substrate, (micro_unit(0),), (state,))
    for tpm in (cause_1, effect_1):
        np.testing.assert_allclose(tpm.factor(0).sum(axis=-1), 1.0, rtol=0, atol=1e-14)

    pairs = pair_units(n)
    cause_p, effect_p = macro_tpms(substrate, pairs, (state,))
    for tpm in (cause_p, effect_p):
        for k in range(n // 2):
            np.testing.assert_allclose(
                tpm.factor(k).sum(axis=-1), 1.0, rtol=0, atol=1e-14
            )

    if n == 16:
        # A single table over all states of the substrate would need more memory.
        with config.override(cache_macro_construction=False):
            tracemalloc.start()
            macro_tpms(substrate, pairs, (state,))
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert peak < (1 << n) * 2 * np.dtype(np.float64).itemsize


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (0, 2, 1, 3), (2, 3, 0, 1)])
def test_background_average_keeps_both_rare_causes(order):
    # The current state has probability p² after either state of the background unit.
    # One of the two could be lost before the other becomes small.
    p = 1e-200
    on = [(p, 1.0), (p, 1.0), (1.0, p), (1.0, p)]
    factors = [np.array([[1.0 - x, x] for x in on[i]]) for i in order]
    tpm = FactoredTPM.from_factors(factors, parents=[(3,)] * 4)
    units = [micro_unit(i) for i in range(3)]
    cause, _ = macro_tpms(Substrate.from_factored(tpm), units, (1,) * 4)
    for i in range(3):
        np.testing.assert_array_equal(cause.factor(i), np.full((2, 2, 2, 2), 0.5))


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
