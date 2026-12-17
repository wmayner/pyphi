"""One binary transition law for very small micro and macro probabilities."""

from fractions import Fraction

import numpy as np
import pytest

from pyphi import config
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm import marginalization
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import macro_tpms
from pyphi.macro import micro_unit
from pyphi.substrate import Substrate
from pyphi.system import System

D = 2.0**-1074
T = 2.0**-1022


def _identity(sub, obs, column, expected):
    """Compare one-bit reductions, including at widths above the axis limit."""
    micro = sub.factored_tpm
    compact = marginalization.cause_marginal_compact(micro, obs, (0,))[0][0]
    assert compact[column] == expected
    system = System(sub, obs, subset=(0,))
    assert system.proper_cause_marginal.factor(0)[0, column] == expected
    if len(obs) >= 64:
        return
    dense = marginalization.cause_marginal(micro, obs, (0,)).factor(0)
    assert dense.reshape(2)[column] == expected
    cause, _ = macro_tpms(sub, (micro_unit(0),), (obs,))
    np.testing.assert_array_equal(cause.factor(0)[:, column], [expected] * 2)


@pytest.mark.parametrize("cap", [4096, 4])
def test_a_stricter_event_cannot_create_a_positive_probability(monkeypatch, cap):
    # A and B reach exactly the zero midpoint. Adding (not C or D)
    # removes a positive outcome. With the literal stored pair for C,
    # .9 + .1*(1-2**-53) exceeds one.
    probabilities = (D, 0.5, 0.1, 1 - 2.0**-53)
    rows = [np.array([1 - p, p]) for p in probabilities]
    sub = Substrate.from_factors(rows, [()] * 4)
    broad = tuple(int(i & 3 == 3) for i in range(16))
    narrow = tuple(int(v and i >> 2 != 1) for i, v in enumerate(broad))
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", cap)
    with config.override(**presets.iit4_2026):
        for mapping in (broad, narrow):
            gate = MacroUnit((0, 1, 2, 3), 1, mapping)
            history = ((1, 1, 1, 1),)
            for tpm in macro_tpms(sub, (gate,), history):
                np.testing.assert_array_equal(tpm.factor(0)[:, 1], [0, 0])
            with pytest.raises(exceptions.StateUnreachableForwardsError):
                MacroSystem.from_micro(sub, (gate,), history)


@pytest.mark.parametrize("flip", [0, 1])
def test_larger_column_is_the_exact_complement_of_the_smaller(flip):
    # 5 times stored .9 is above 4.5, 5 times (1 - stored .1) is below.
    pair = np.array([0.9, 0.1])[:: 1 - 2 * flip]
    sub = Substrate.from_factors([np.array([1.0, 5 * D]), pair], [(), ()])
    gate = MacroUnit((0, 1), 1, tuple(int(x == 1 + 2 * flip) for x in range(4)))
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), ((1, flip),)):
            np.testing.assert_array_equal(tpm.factor(0)[:, 1], [4 * D] * 2)


@pytest.mark.parametrize("n,cap", [(3, 4096), (3, 2), (12, 4096), (36, 4096), (100, 2)])
def test_posterior_uses_both_columns(monkeypatch, n, cap):
    # The two stored majority probabilities coincide, yet complementing
    # the two minority probabilities exactly favors X=0 on observation.
    # This moves D times the posterior mass from the midpoint to above it.
    rows = [
        np.array([[1.0, D], [1.0, 0.0]]),
        np.array([[0.9, 1 - 0.9], [0.9, 0.1]]),
        *([np.array([0.5, 0.5])] * (n - 2)),
    ]
    sub = Substrate.from_factors(rows, [(2,), (2,)] + [()] * (n - 2))
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", cap)
    with config.override(**presets.iit4_2026):
        _identity(sub, (0,) * n, 1, D)


@pytest.mark.parametrize("n,cap", [(4, 4096), (4, 2), (12, 4096), (36, 4096), (100, 2)])
def test_forward_column_uses_the_same_law_as_observation(monkeypatch, n, cap):
    # X has posterior odds 2D to 3. The forward column is above 3/4 by
    # 2**-55 when reconstructed. Multiplication by literal .75 loses D.
    e = 2.0**-53
    rows = [
        np.array([[(1 - e) / 4, 0.75], [1.0, 0.0]]),
        np.array([[1.0, 2 * D], [0.25, 0.75]]),
        np.array([[0.0, 1.0], [e, 1 - e]]),
        *([np.array([0.5, 0.5])] * (n - 3)),
    ]
    sub = Substrate.from_factors(rows, [(3,)] * 3 + [()] * (n - 3))
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", cap)
    with config.override(**presets.iit4_2026):
        _identity(sub, (0, 1, 1) + (0,) * (n - 3), 1, D)


def test_normal_results_are_checked_even_without_underflow(monkeypatch):
    # All rows sum to one exactly. The twenty witnesses give a likelihood
    # ratio 9/(5 * 2**1019). A contributes the additional factor 29/32.
    # The final probability is normal. Rounding the posterior first can
    # still move the result by one unit in its last place.
    p = 3 / 32
    odds = Fraction(9, 5 << 1019) * Fraction(29, 32)
    expected = float(Fraction(p) * odds / (1 + odds))
    assert T <= expected < 2 * T
    weights = [(2.0**-53, 0.5)] * 19 + [(9 / 16 * 2.0**-31, 5 / 16)]
    rows = [np.array([[1 - p, p], [1.0, 0.0]])]
    rows.extend(np.array([[a, 1 - a], [b, 1 - b]]) for a, b in weights)
    sub = Substrate.from_factors(rows, [(1,)] * len(rows))

    def unexpected(*args, **kwargs):
        pytest.fail("the ordinary calculation did not require an underflow retry")

    monkeypatch.setattr(marginalization, "_divide_cause_frexp", unexpected)
    with config.override(**presets.iit4_2026):
        _identity(sub, (0,) * len(rows), 1, expected)


@pytest.mark.parametrize("tau", [6, 7])
def test_final_bit_with_a_negative_transition_eigenvalue(tau):
    # Both inputs almost certainly flip. Use rational iteration to
    # check the closed two-state recurrence for both parities.
    rows = np.array([[D, 1.0], [1.0, 3 * D]])
    sub = Substrate.from_factors([rows], [(0,)])
    gate = MacroUnit((0,), tau, (0,) * (1 << (tau - 1)) + (1,) * (1 << (tau - 1)))
    history = tuple((i % 2,) for i in range(tau))
    a, b = Fraction(D), Fraction(3 * D)
    expected = []
    for bit in (0, 1):
        value = Fraction(bit)
        for _ in range(tau):
            value = (1 - value) * (1 - a) + value * b
        expected.append([float(1 - value), float(value)])
    with config.override(**presets.iit4_2026):
        for tpm in macro_tpms(sub, (gate,), history):
            np.testing.assert_array_equal(tpm.factor(0), expected)


def test_refused_binary_posterior_leaves_reachability_open(monkeypatch):
    # Observing unit 0 ON forces input 1 OFF, so the answer is exactly D.
    # The other four likelihoods form a path. Once input 1 is fixed,
    # a one-cell table needs 16 slices, above the 14-entry work estimate.
    receiver = np.array([[1.0, D], [1.0, 0.0]])
    p = 0.25 + 0.5 * np.eye(2)
    edge = np.stack((p, 1 - p), axis=-1)
    sub = Substrate.from_factors(
        [receiver] + [edge] * 4, [(1,), (1, 2), (2, 3), (3, 4), (4, 0)]
    )
    state = (1, 0, 0, 0, 0)
    monkeypatch.setattr(_dyadic, "_SLICE_BITS", 2)
    with config.override(**presets.iit4_2026):
        monkeypatch.setattr(_dyadic, "_MAX_CELLS", 1)
        with pytest.raises(
            exceptions.IntractableCauseInversionError, match="integer posterior"
        ):
            marginalization.cause_marginal_compact(sub.factored_tpm, state, (0,))
        monkeypatch.setattr(_dyadic, "_MAX_CELLS", 2)
        _identity(sub, state, 1, D)


@pytest.mark.parametrize("declare", [False, True])
def test_constant_microscopic_receiver_keeps_the_stored_probability(declare):
    # This accepted row sums to slightly less than one. A direct micro
    # reading returns T. Macro construction always divides by the row sum.
    row = np.array([1 - 2.0**-53, T])
    assert row[1] / row.sum() == T + D
    parents = (1,) if declare else ()
    table = np.broadcast_to(row, (2,) * (len(parents) + 1))
    sub = Substrate.from_factors([table, np.array([0.5, 0.5])], [parents, ()])
    obs = (0, 0)
    with config.override(**presets.iit4_2026):
        system = System(sub, obs, subset=(0,))
        compact, _ = marginalization.cause_marginal_compact(sub.factored_tpm, obs, (0,))
        assert compact[0][1] == T
        for tpm in (system.proper_cause_marginal, system.proper_effect_marginal):
            assert tpm.factor(0)[0, 1] == T
        for tpm in macro_tpms(sub, (micro_unit(0),), (obs,)):
            np.testing.assert_array_equal(tpm.factor(0)[:, 1], [T + D] * 2)


@pytest.mark.parametrize("n", [4, 100])
@pytest.mark.parametrize("declare", [False, True])
def test_variation_on_system_inputs_only(n, declare):
    # A different receiver uses a real exterior input. This receiver
    # depends on both interior bits. Declared parents are out of order.
    expected = np.array([[T, T + 3 * D], [T + 11 * D, T + 13 * D]])
    short = np.stack((np.full_like(expected, 1 - 2.0**-53), expected), axis=-1)
    rows = [np.array([0.5, 0.5])] * n
    parents: list[tuple[int, ...]] = [()] * n
    if declare:
        full = np.broadcast_to(short[None, :, None, :, :], (2,) * 5)
        rows[1] = full.transpose(3, 2, 1, 0, 4)
        parents[1] = (3, 2, 1, 0)
    else:
        rows[1] = short
        parents[1] = (1, 3)
    rows[3] = np.array([[0.25, 0.75], [0.5, 0.5]])
    parents[3] = (0,)
    sub = Substrate.from_factors(rows, parents)
    obs = (0,) * n
    with config.override(**presets.iit4_2026):
        compact, axes = marginalization.cause_marginal_compact(
            sub.factored_tpm, obs, (1, 3)
        )
        assert axes[1] == (1, 3)
        np.testing.assert_array_equal(compact[1][..., 1], expected)
        system = System(sub, obs, subset=(1, 3))
        stored = system.proper_cause_marginal.compact_factor(0)
        np.testing.assert_array_equal(stored[..., 1], expected)
