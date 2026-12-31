"""Macro units with inputs from the background, also in large networks."""

import numpy as np
import pytest

from pyphi import config
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.core.tpm import marginalization
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate


def test_no_input_still_requires_a_common_predecessor():
    # B and C each copy B. Observing opposite outputs is impossible
    # even though each requested bit is individually reachable.
    sub = Substrate.from_factors(
        [np.array([0.5, 0.5]), np.eye(2), np.eye(2)], parents=[(), (1,), (1,)]
    )
    with config.override(**presets.iit4_2026):
        with pytest.raises(exceptions.StateUnreachableBackwardsError):
            macro_tpms(sub, (micro_unit(0),), ((0, 0, 1),))
        cause, effect = macro_tpms(sub, (micro_unit(0),), ((0, 1, 1),))
        for tpm in (cause, effect):
            np.testing.assert_array_equal(tpm.factors[0], 0.5)


@pytest.mark.parametrize("first", [0, 1])
def test_one_receiver_needs_the_shared_posterior(first):
    # A is fair and B copies C. Seeing B=1 fixes past C=1. The present
    # background C=0 is used by the effect direction alone.
    sub = Substrate.from_factors(
        [np.array([0.5, 0.5]), np.eye(2), np.array([[0.75, 0.25], [0.25, 0.75]])],
        parents=[(), (2,), (2,)],
    )
    units = (micro_unit(first), micro_unit(1 - first))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, units, ((1, 1, 0),))
        for tpm in (cause, effect):
            np.testing.assert_array_equal(tpm.factors[first], 0.5)
        np.testing.assert_array_equal(cause.factors[1 - first][..., 1], 1.0)
        np.testing.assert_array_equal(effect.factors[1 - first][..., 1], 0.0)


def test_correlated_background_with_distinct_receivers():
    # The endpoints of a 60-site parity chain must agree. Noisy copies
    # of them are all OFF, so the two pasts are in ratio 63:1. A
    # second receiver sees only the last endpoint, currently ON.
    n = 63
    xor = np.eye(2)[[[0, 1], [1, 0]]]
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    sub = Substrate.from_factors(
        [p, q, p, *([xor] * (n - 4)), np.array([0.5, 0.5])],
        parents=[(n - 1,), (3,), (n - 1,), *((i + 1, i) for i in range(3, n - 1)), ()],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    copy = micro_unit(2)
    history = ((0,) * (n - 1) + (1,),)
    with config.override(**presets.iit4_2026):
        for j in (0, 1):
            units = (gate, copy) if j == 0 else (copy, gate)
            cause, effect = macro_tpms(sub, units, history)
            # AND has probabilities 1/32 and 21/32 on those two pasts.
            for f, g, h in ((cause, 84 / 2048, 66 / 256), (effect, 3 / 32, 3 / 4)):
                np.testing.assert_allclose(f.factor(j)[..., 1], g, rtol=0, atol=1e-16)
                np.testing.assert_allclose(
                    f.factor(1 - j)[..., 1], h, rtol=0, atol=1e-16
                )


def test_disconnected_observations_still_need_support():
    # B and C copy D, a different input from the one A observes.
    # A's relevant component alone gives positive probability.
    n = 36
    sub = Substrate.from_factors(
        [np.eye(2)] * 3 + [np.array([0.5, 0.5])] * (n - 3),
        parents=[(4,), (3,), (3,), *([()] * (n - 3))],
    )
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(exceptions.StateUnreachableBackwardsError),
    ):
        macro_tpms(sub, (micro_unit(0),), ((0, 0, 1) + (0,) * (n - 3),))


@pytest.mark.parametrize("gain,ulps", [(-1, 0), (0, 0), (1, 1)])
def test_wide_background_midpoint(gain, ulps):
    # A's only input C has two equally likely past states, up to the last digit: the
    # likelihoods of B's state, summed over its twelve other inputs, are
    # 2048 + gain/2**52 and 2048. A turns on with probability d after one of them.
    n = 13
    d = 2.0**-1074
    gate = np.array([[1.0, d], [1.0, 0.0]])
    weights = np.full((2,) * n, 0.5)
    weights[(0,) * n] += gain / 2.0**52
    sub = Substrate.from_factors(
        [gate, np.stack((weights, 1 - weights), axis=-1)]
        + [np.array([0.5, 0.5])] * (n - 2),
        parents=[(2,), tuple(range(n)), *([()] * (n - 2))],
    )
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (micro_unit(0),), ((0,) * n,))
    np.testing.assert_array_equal(cause.factor(0)[..., 1], ulps * d)
    np.testing.assert_array_equal(effect.factor(0)[..., 1], d)


def test_a_background_too_improbable_for_floats_needs_integers(monkeypatch):
    monkeypatch.setattr(marginalization, "_MAX_INTEGER_ELEMENTS", 0)
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [np.array([[1.0, d], [1.0, 0.0]]), np.eye(2)],
        parents=[(1,), (1,)],
    )
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(exceptions.IntractableCauseInversionError, match="integers"),
    ):
        MacroSystem.from_micro(sub, (micro_unit(0),), (1, 0))


def test_ten_constituents_that_all_depend_on_each_other():
    # An AND of ten units is on in one state, which has even parity. It then stays on
    # with probability 5d * 0.1, just above d/2 because of how 0.1 is stored.
    n = 10
    d = 2.0**-1074
    parity = np.bitwise_count(np.arange(1 << n)).reshape((2,) * n) % 2

    def factor(even, odd):
        on = np.where(parity, odd, even)
        return np.stack((1 - on, on), axis=-1)

    sub = Substrate.from_factors(
        [factor(5 * d, 0.0), factor(0.1, 0.25)] + [factor(1.0, 0.5)] * (n - 2),
        parents=[tuple(range(n))] * n,
    )
    gate = MacroUnit(tuple(range(n)), 1, (0,) * (2**n - 1) + (1,))
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), ((0, 0) + (1,) * (n - 2),)):
            np.testing.assert_array_equal(tpm.factor(0)[..., 1], [0.0, d])


def test_background_that_only_receives_from_the_unit():
    """A pair drives twenty other units and receives nothing from them."""
    n = 22
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    sub = Substrate.from_factors(
        [p, q, *([p] * (n - 2))],
        parents=[(1,), (0,), *((i - 1,) for i in range(2, n))],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (gate,), ((0,) * n,))
    # The AND gate is off in three equally likely states. After them, it is on with
    # probability 1/32, 7/32 and 3/32. It is on in the state 11 alone.
    for tpm in (cause, effect):
        np.testing.assert_allclose(
            tpm.factors[0][:, 1], [11 / 96, 21 / 32], atol=5e-16, rtol=0
        )


def test_distant_inputs_that_observed_xors_make_equal():
    """Nineteen XORs that are off fix both ends of a chain to the same past state."""
    n = 22
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    q = np.array([[0.875, 0.125], [0.125, 0.875]])
    xor = np.eye(2)[[[0, 1], [1, 0]]]
    sub = Substrate.from_factors(
        [p, q, *([xor] * (n - 3)), np.array([0.5, 0.5])],
        parents=[(n - 1,), (2,), *((i + 1, i) for i in range(2, n - 1)), ()],
    )
    gate = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = macro_tpms(sub, (gate,), ((0,) * n,))
    # The past in which all are off is 21 times as likely as the one in which all are
    # on. The AND gate turns on after them with probability 1/32 and 21/32.
    np.testing.assert_allclose(cause.factor(0)[:, 1], 21 / 352, rtol=0, atol=5e-16)
    np.testing.assert_allclose(effect.factor(0)[:, 1], 1 / 32, rtol=0, atol=5e-16)
