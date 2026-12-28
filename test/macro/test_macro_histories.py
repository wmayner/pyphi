"""Macro units that take several micro updates, most of them made of other macro units."""

import math

import numpy as np
import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.macro import MacroSystem
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate


def _factors(substrate, roots, history):
    return tuple(f for t in macro_tpms(substrate, roots, history) for f in t.factors)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_same_letter_different_futures(preset):
    # Swap 00 and 10. Leave 01 and 11 fixed. The first OR output is 1
    # from 00 and 01. Only the path from 01 has another 1 next.
    substrate = Substrate(np.array([[1, 0], [0, 0], [0, 1], [1, 1]], dtype=float))
    inner = MacroUnit((0, 1), 1, (0, 1, 1, 1))
    unit = MacroUnit((inner,), 2, (0, 0, 0, 1))
    # The AND of the two ORs is 1 from exactly the last two origins.
    # Uniform formal histories give endpoint counts (4,1,1,1) for 0
    # and (0,3,3,3) for 1. Actual transition paths have no role here.
    with config.override(**preset):
        for f in _factors(substrate, (unit,), ((0, 0), (1, 0))):
            np.testing.assert_allclose(
                f, [[5 / 7, 2 / 7], [1 / 3, 2 / 3]], rtol=0, atol=2e-16
            )


@pytest.mark.parametrize("tau", [2, 3])
def test_child_order_history_order_and_cache_isolation(tau):
    rng = np.random.default_rng(204)
    substrate = Substrate(rng.integers(1, 32, size=(32, 5)) / 32)
    history = ((1, 0, 1, 0, 0), (0, 1, 1, 0, 1), (0, 0, 0, 1, 0))[-tau:]
    gate = tuple(int((7 * i + 2) % 11 < 5) for i in range(4**tau))
    off = []
    with config.override(**presets.iit4_2026):
        for mapping in ((0, 1, 0, 0), (1, 1, 0, 1)):
            child = MacroUnit((2, 0), 1, mapping)
            unit = MacroUnit((3, child), tau, gate, (1,))
            flat = MacroUnit(unit.micro_constituents, tau, unit.micro_mapping, (1,))
            other = micro_unit(4)
            reference = _factors(substrate, (other, flat), history)
            with config.override(cache_macro_construction=False):
                fresh = _factors(substrate, (other, unit), history)
            for _ in range(2):
                cached = _factors(substrate, (other, unit), history)
                for a, b, c in zip(cached, fresh, reference, strict=True):
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_allclose(a, c, rtol=0, atol=2e-15)
            off.append(cached[1])
    assert not np.allclose(*off)


def test_a_unit_with_too_many_sequences_to_list():
    # One of the 2**72 sequences of micro states makes the unit OFF.
    n, tau = 6, 12
    substrate = Substrate(np.full((2**n, n), 0.5))
    child = MacroUnit(tuple(range(n)), 1, (0,) + (1,) * (2**n - 1))
    unit = MacroUnit((child,), tau, (0,) + (1,) * (2**tau - 1))
    with config.override(**presets.iit4_2026):
        for f in _factors(substrate, (unit,), ((0,) * n,) * tau):
            np.testing.assert_array_equal(f[:, 0], [2.0**-72, 2.0**-72])


def _cycle():
    # (A, B) advances to (B, 1 - A), a four-cycle.
    return Substrate(np.array([[0, 1], [0, 0], [1, 1], [1, 0]], dtype=float))


@pytest.mark.parametrize("reverse", [False, True])
def test_final_letter_still_needs_every_transition_and_the_right_cache(reverse):
    # The outer map reads the last child letter. Only the first child
    # below reads the last frame of its own block. Both span four updates.
    last = MacroUnit((1, 0), 2, blackbox(2, 2, (1,)))
    first = MacroUnit((1, 0), 2, tuple((x >> 1) & 1 for x in range(16)))
    history = ((0, 0), (0, 1), (1, 1), (1, 0))
    substrate = _cycle()
    cases = [(last, np.eye(2)), (first, np.full((2, 2), 0.5))]
    if reverse:
        cases.reverse()
    with config.override(**presets.iit4_2026):
        for child, expected in cases:
            outer = MacroUnit((child,), 2, blackbox(1, 2, (0,)))
            for f in _factors(substrate, (outer,), history):
                np.testing.assert_array_equal(f, expected)


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
def test_ten_levels_of_units(dtype):
    unit = MacroUnit((1, 0), 2, blackbox(2, 2, (1,)))
    for _ in range(9):
        unit = MacroUnit((unit,), dtype(2), blackbox(1, 2, (0,)))
    assert unit.micro_grain == 1024
    history = ((0, 0), (0, 1), (1, 1), (1, 0)) * 256

    with config.override(**presets.iit4_2026):
        for f in _factors(_cycle(), (unit,), history):
            np.testing.assert_array_equal(f, np.eye(2))


def test_rare_switches_add_up_over_many_updates():
    # OFF can switch on at any step. ON is absorbing. Each single-step
    # survival probability rounds to one but the combined one does not.
    p = 2.0**-54
    substrate = Substrate(np.array([[p], [1.0]]))
    unit = 0
    for _ in range(9):
        unit = MacroUnit((unit,), 2, (0, 0, 1, 1))
    on = -math.expm1(512 * math.log1p(-p))
    with config.override(**presets.iit4_2026, precision=13):
        for f in _factors(substrate, (unit,), ((0,),) * 512):
            np.testing.assert_allclose(f, [[1 - on, on], [0, 1]], rtol=1e-13, atol=0)


@pytest.mark.parametrize("p", [2.0**-1074, 3 * 2.0**-1074])
def test_hidden_coin_toss_keeps_rare_return_reachable(p):
    # Sites 0 to 2 encode 0 → 1 → 2 → 0 (probability p) or 4 (otherwise).
    # Site 3 tosses a coin at 0. Both paths merge at 2 before the rare
    # return. Rounding p/2 twice loses a return or adds a spurious ulp.
    x = np.arange(8).reshape(2, 2, 2, order="F")
    off = [x != 0, x != 1, np.where(x == 2, p, x < 2), np.where(x == 0, 0.5, 1.0)]
    sub = Substrate.from_factors(
        [np.stack([q, 1.0 - q], axis=-1) for q in off], parents=[(0, 1, 2)] * 4
    )
    history = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0))
    child = MacroUnit((0, 1, 2), 1, (1,) + (0,) * 7)
    # Both maps require a final zero. The second also requires that the
    # first two states be nonzero. From zero, the first two states are 1 and 2.
    with config.override(**presets.iit4_2026):
        for gate in ((0, 0, 0, 0, 1, 1, 1, 1), (0, 0, 0, 0, 1, 0, 0, 0)):
            unit = MacroUnit((child,), 3, gate, (3,))
            for f in _factors(sub, (unit,), history):
                assert f[1, 1] == p
            assert MacroSystem.from_micro(sub, (unit,), history).state == (1,)


@pytest.mark.parametrize("background", [False, True])
def test_rare_paths_add_before_rounding_over_columns_and_inputs(background):
    # From A=0 only three of four initial BC pairs can turn A on.
    # The rare branch then splits into two equiprobable output columns.
    # An optional unused coin splits each microscopic transition too.
    tiny = 2.0**-1074
    child = MacroUnit((0, 1, 2), 1, (0, 1) * 4)
    history = ((1,) * (3 + int(background)),) * 2
    with config.override(**presets.iit4_2026, precision=13):
        for k in (1, 3, 5):
            for gate, after in (
                ((0, 0, 1, 1), [1, 0.5, 1]),  # final A
                ((0, 1, 1, 1), [0.5, 1, 1]),  # OR of both A readings
            ):
                rows = np.array(
                    [
                        after if x & 1 else [k * tiny if x != 6 else 0, 1, 1]
                        for x in range(8)
                    ]
                )
                if background:
                    rows = np.column_stack((np.vstack((rows, rows)), np.full(16, 0.5)))
                unit = MacroUnit((child,), 2, gate)
                for f in _factors(Substrate(rows), (unit,), history):
                    assert f[0, 1] == round(3 * k / 4) * tiny


@pytest.mark.parametrize("tau", [1, 2])
def test_unreachable_letters_cannot_make_a_coin_relevant(tau):
    # D and E both copy A. On every possible successor, A and B and
    # (C or D == E) reduces to A and B. C's stored columns sum to just
    # over one in exact arithmetic. Including that sum would round up.
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [
            np.array([1.0, d]),
            np.array([0.5, 0.5]),
            np.array([0.9, 0.1]),
            np.eye(2),
            np.eye(2),
        ],
        [(), (), (), (0,), (0,)],
    )
    mapping = tuple(
        int((i & 3) == 3 and (bool(i & 4) or i >> 3 in (0, 3))) for i in range(32)
    )
    child = MacroUnit(tuple(range(5)), 1, mapping)
    gate = child if tau == 1 else MacroUnit((child,), 2, (0, 0, 1, 1))
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), ((1,) * 5,) * tau):
            np.testing.assert_array_equal(f[:, 1], [0.0, 0.0])


def test_joint_exterior_decides_a_temporal_midpoint():
    # The probability of all six ON is 2**-215 on row 63. Elsewhere
    # it is larger by a factor 1+2**-72 when G and H agree and smaller
    # by the same amount when they differ. Five readings give a tie at
    # row 63. Observing all ON biases the posterior toward agreement,
    # even though both exterior marginals are fair. Currently G != H.
    rows = []
    for i in range(256):
        sign = 1 if i >> 6 in (0, 3) else -1
        x = 0.0 if i % 64 == 63 else sign * 2.0**-24
        rows.append([0.5 * (1 + x), 0.25 * (1 - x + x * x), *([2.0**-53] * 4), 0.5, 0.5])
    child = MacroUnit(tuple(range(6)), 1, (0,) * 63 + (1,))
    gate = MacroUnit((child,), 5, (0,) * 31 + (1,))
    history = ((1,) * 6 + (1, 0),) * 5
    with config.override(**presets.iit4_2026):
        cause, effect = _factors(Substrate(np.array(rows)), (gate,), history)
        np.testing.assert_array_equal(cause[:, 1], [2.0**-1074, 0])
        np.testing.assert_array_equal(effect[:, 1], [0, 0])


def test_a_constituent_that_the_mapping_ignores_with_its_own_input():
    # C reads D, A reads E, and the gate reads A and B. The observed states of D and E
    # show that A turns on with probability d, so that the gate does with d/2.
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [
            np.array([[0.5, 0.5], [1.0, d]]),
            np.array([0.5, 0.5]),
            np.array([[0.9, 0.1], [0.7, 0.3]]),
            np.eye(2),
            np.eye(2),
        ],
        [(4,), (), (3,), (3,), (4,)],
    )
    gate = MacroUnit((0, 1, 2), 1, (0, 0, 0, 1) * 2)
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), ((0, 1, 1, 0, 1),)):
            np.testing.assert_array_equal(f[:, 1], [0.0, 0.0])


def test_three_readings_of_a_majority_on_a_noisy_ring():
    """Five of six units, each copying the one before it with probability 3/4."""
    inputs = (np.arange(64)[:, None] >> np.array([5, 0, 1, 2, 3, 4])) & 1
    substrate = Substrate(0.25 + inputs * 0.5)
    majority = tuple(int(x.bit_count() >= 3) for x in range(32))
    child = MacroUnit(tuple(range(5)), 1, majority)
    unit = MacroUnit((child,), 3, (0, 1, 0, 0, 1, 0, 1, 1))
    with config.override(**presets.iit4_2026):
        cause, effect = _factors(substrate, (unit,), ((0,) * 6, (0,) * 6, (1,) * 6))
    # Sums over paths in integers. The sixth unit is in the background: its past state
    # has weights 3/4 and 1/4, and its present state is known. Half of the 2**15
    # sequences of the other five units belong to each state of the macro unit.
    on = np.array([[1083607, 1149289], [1172086, 1230346]]) / 2**21
    np.testing.assert_array_equal([cause, effect], np.stack([1 - on, on], axis=-1))
