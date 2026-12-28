"""Temporal units whose direct constituents already combine micro units."""

import math
from fractions import Fraction

import numpy as np
import pytest

from pyphi import config
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.core.tpm import _dyadic
from pyphi.macro import MacroSystem
from pyphi.macro import _temporal
from pyphi.macro import tpm as construction
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate


def _factors(substrate, roots, history):
    return tuple(f for t in macro_tpms(substrate, roots, history) for f in t.factors)


def test_temporal_replay_can_slice_within_transition_budget(monkeypatch):
    # Two copy gates preserve XOR. Each factor fits four cells, but
    # eliminating either output from XOR initially needs eight. The
    # allowed work of a 4 by 4 transition permits slicing an output.
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", 4)
    monkeypatch.setattr(_dyadic, "_SLICE_BITS", 2)
    xor = np.array([[0, 1], [1, 0]], dtype=object)
    updates = [(((i, i + 2), np.eye(2, dtype=object)), 1) for i in range(2)]
    weights, divisor = _temporal._advance(xor, 1, updates)
    assert divisor == 1
    np.testing.assert_array_equal(weights, xor)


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


def test_nested_rare_outcome_is_not_reconstructed_by_subtraction():
    p = 2.0**-60
    substrate = Substrate.from_factors(
        [np.array([p, 1.0]), np.array([1.0, 0.0])], parents=[(), ()]
    )
    child = MacroUnit((0, 1), 1, (0, 1, 1, 1))
    unit = MacroUnit((child,), 3, (0,) + (1,) * 7)
    with config.override(**presets.iit4_2026):
        for f in _factors(substrate, (unit,), ((0, 0),) * 3):
            np.testing.assert_array_equal(f[:, 0], [p**3, p**3])


def test_large_formal_history_uses_only_constituent_letters(monkeypatch):
    # 2**72 formal histories, 4096 child words. Block either expansion
    # before evaluating the public construction on an ordinary laptop.
    n, tau = 6, 12
    substrate = Substrate(np.full((2**n, n), 0.5))
    child = MacroUnit(tuple(range(n)), 1, (0,) + (1,) * (2**n - 1))
    unit = MacroUnit((child,), tau, (0,) + (1,) * (2**tau - 1))
    original = MacroUnit.micro_mapping

    def small_table(self):
        assert self.micro_grain == 1
        return original.__get__(self, MacroUnit)

    def forbid(*args, **kwargs):
        pytest.fail("expanded the microscopic sequence table")

    monkeypatch.setattr(MacroUnit, "micro_mapping", property(small_table))
    monkeypatch.setattr(construction, "_unit_sequence_distributions", forbid)
    with config.override(**presets.iit4_2026):
        for f in _factors(substrate, (unit,), ((0,) * n,) * tau):
            np.testing.assert_array_equal(f[:, 0], [2.0**-72, 2.0**-72])
        counts = construction._unit_final_state_counts(unit, 1)
        assert counts[0] == 2**66 - 1
        assert sum(counts) == 2**72 - 1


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


@pytest.fixture
def forbid_temporal_expansion(monkeypatch):
    original = MacroUnit.micro_mapping

    def forbid(self):
        if self.micro_grain == 1:
            return original.__get__(self, MacroUnit)
        pytest.fail("expanded the temporal truth table")

    monkeypatch.setattr(MacroUnit, "micro_mapping", property(forbid))


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
def test_deep_final_read_does_not_form_or_cast_all_histories(
    forbid_temporal_expansion, dtype
):
    unit = MacroUnit((1, 0), 2, blackbox(2, 2, (1,)))
    for _ in range(9):
        unit = MacroUnit((unit,), dtype(2), blackbox(1, 2, (0,)))
    assert unit.micro_grain == 1024
    history = ((0, 0), (0, 1), (1, 1), (1, 0)) * 256

    with config.override(**presets.iit4_2026):
        for f in _factors(_cycle(), (unit,), history):
            np.testing.assert_array_equal(f, np.eye(2))
        counts = construction._unit_final_state_counts(unit, 0)
        assert list(counts) == [2**2046, 0, 2**2046, 0]


def test_deep_final_read_preserves_rare_switches(forbid_temporal_expansion):
    # OFF can switch on at any step. ON is absorbing. Each single-step
    # survival probability rounds to one but the combined one does not.
    p = 2.0**-54
    substrate = Substrate(np.array([[p], [1.0]]))
    unit = 0
    for _ in range(11):
        unit = MacroUnit((unit,), 2, (0, 0, 1, 1))
    on = -math.expm1(2048 * math.log1p(-p))
    with config.override(**presets.iit4_2026, precision=13):
        for f in _factors(substrate, (unit,), ((0,),) * 2048):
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


@pytest.mark.parametrize("apportionment", [(), (1,)])
def test_discounted_background_keeps_two_rare_chances(apportionment):
    # A updates to A OR B. B can turn on only if C is on. Noising C
    # gives B probability p/2, whether or not B is apportioned to A.
    # From all OFF, A is ON after three updates iff either of the first
    # two B updates is ON. The exact 1 - (1 - p/2)**2 rounds to p.
    unit = MacroUnit((0,), 3, blackbox(1, 3, (0,)), apportionment)
    with config.override(**presets.iit4_2026):
        for p in (2.0**-1074, 3 * 2.0**-1074):
            rows = [[int(bool(x & 3)), p if x & 4 else 0, 0] for x in range(8)]
            substrate = Substrate(np.array(rows))
            for f in _factors(substrate, (unit,), ((0, 0, 0),) * 3):
                assert f[0, 1] == p


@pytest.mark.parametrize("background", [False, True])
def test_one_step_keeps_split_probabilities(background):
    # Read A and ignore the fair coin B. At each starting state the two
    # output columns contributing to A=1 each carry p/2.
    unit = MacroUnit((0, 1), 1, (0, 1, 0, 1))
    with config.override(**presets.iit4_2026):
        for p in (2.0**-1074, 3 * 2.0**-1074):
            n = 2 + int(background)
            rows = [
                [1 if x & 1 else p, 0.5] + [0] * int(background) for x in range(1 << n)
            ]
            for f in _factors(Substrate(np.array(rows)), (unit,), ((0,) * n,)):
                assert f[0, 1] == p


@pytest.mark.parametrize(
    "tau,k,b,expected",
    [(3, 2, 0.6299605249474366, 1), (4, 5, 0.5623413251903491, 0)],
)
def test_one_temporal_word_rounds_only_at_the_end(tau, k, b, expected):
    # A single path crosses the rounding threshold in either direction.
    # All inputs agree, so it also determines forward reachability.
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [np.array([1.0, k * d]), np.array([1 - b, b])], [(), ()]
    )
    history = ((0, 1),) * (tau - 1) + ((1, 1),)
    index = sum((x + 2 * y) * 4**i for i, (x, y) in enumerate(history))
    gate = MacroUnit((0, 1), tau, tuple(int(i == index) for i in range(4**tau)))
    assert round(k * Fraction(b) ** tau) == expected
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), history):
            np.testing.assert_array_equal(f[:, 1], [expected * d] * 2)
        if expected:
            assert MacroSystem.from_micro(sub, (gate,), history).state == (1,)
        else:
            with pytest.raises(exceptions.StateUnreachableForwardsError):
                MacroSystem.from_micro(sub, (gate,), history)


def test_normal_inputs_can_straddle_a_subnormal_temporal_midpoint(
    forbid_temporal_expansion,
):
    # The all-ON word has probability (2**-215)**5, halfway from zero
    # to the least subnormal. At input zero the first frame gains the
    # factor (1+x)(1-x+x**2) = 1+x**3. Only the OFF cell contains it.
    rows = np.broadcast_to([0.5, 0.25, *([2.0**-53] * 4)], (64, 6)).copy()
    x = 2.0**-24
    rows[0, :2] = (0.5 * (1 + x), 0.25 * (1 - x + x * x))
    child = MacroUnit(tuple(range(6)), 1, (0,) * 63 + (1,))
    gate = MacroUnit((child,), 5, (0,) * 31 + (1,))
    history = ((1,) * 6,) * 5
    sub = Substrate(rows)
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), history):
            np.testing.assert_array_equal(f[:, 1], [2.0**-1074, 0])
        assert MacroSystem.from_micro(sub, (gate,), history).state == (1,)


@pytest.mark.parametrize("tau", [1, 2])
@pytest.mark.parametrize("k,c,expected", [(1, 0.1, 0), (7, 0.3, 4)])
def test_ignored_output_cannot_shift_a_rounding_tie(tau, k, c, expected):
    # An unused coin contributes one even if its two binary64 columns
    # sum to slightly more or less than one in exact arithmetic.
    d = 2.0**-1074
    sub = Substrate.from_factors(
        [np.array([1.0, k * d]), np.array([0.5, 0.5]), np.array([1 - c, c])],
        [(), (), ()],
    )
    gate = MacroUnit(
        (0, 1, 2), tau, tuple(int(i >> (3 * (tau - 1)) & 3 == 3) for i in range(8**tau))
    )
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), ((1, 1, 1),) * tau):
            np.testing.assert_array_equal(f[:, 1], [expected * d] * 2)


@pytest.mark.parametrize("tau,cap", [(1, 4096), (1, 4), (2, 4096)])
def test_unreachable_letters_cannot_make_a_coin_relevant(monkeypatch, tau, cap):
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
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", cap)
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), ((1,) * 5,) * tau):
            np.testing.assert_array_equal(f[:, 1], [0.0, 0.0])


def test_joint_exterior_decides_a_temporal_midpoint(forbid_temporal_expansion):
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


def test_ignored_output_keeps_cached_exterior_indices(monkeypatch):
    # C reads D, A reads E and the gate reads A and B. The cached
    # posterior identifies D=0,E=1. Dropping C must not renumber E.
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
    monkeypatch.setattr(_dyadic, "fits", lambda *_: False)
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (gate,), ((0, 1, 1, 0, 1),)):
            np.testing.assert_array_equal(f[:, 1], [0.0, 0.0])


def test_deep_final_integer_replay_does_not_expand_histories(forbid_temporal_expansion):
    d = 2.0**-1074
    sub = Substrate(np.array([[d], [1.0]]))
    unit = 0
    for _ in range(7):
        unit = MacroUnit((unit,), 2, (0, 0, 1, 1))
    with config.override(**presets.iit4_2026):
        for f in _factors(sub, (unit,), ((0,),) * 128):
            assert f[0, 1] == 128 * d


def test_excessive_temporal_replay_leaves_reachability_undecided(monkeypatch):
    sub = Substrate.from_factors(
        [np.array([1.0, 5 * 2.0**-1074]), np.array([0.9, 0.1])], [(), ()]
    )
    child = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    gate = MacroUnit((child,), 2, (0, 0, 1, 1))
    monkeypatch.setattr(_dyadic, "_MAX_CELLS", 2)
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(exceptions.IntractableMacroTransitionError),
    ):
        MacroSystem.from_micro(sub, (gate,), ((1, 1),) * 2)


def test_one_step_rounds_after_averaging_inputs():
    # B is always updated to OFF. It still contributes two equally likely
    # initial states in the A=0 cell. Rounding each term first gives 2d.
    d = 2.0**-1074
    unit = MacroUnit((0, 1), 1, (0, 1, 0, 1))
    rows = [[d, 0], [1, 0], [5 * d, 0], [1, 0]]
    with config.override(**presets.iit4_2026):
        for f in _factors(Substrate(np.array(rows)), (unit,), ((0, 0),)):
            assert f[0, 1] == 3 * d


@pytest.mark.parametrize("background", [False, True])
def test_one_step_rounds_exact_midpoints_in_a_three_state_cell(background):
    # The AND fires with probability 7d/2 at every input. Summing
    # three terms after multiplying each by a rounded 1/3 can give 3d.
    d = 2.0**-1074
    unit = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    n = 2 + int(background)
    rows = [[7 * d, 0.5] + [0.25] * int(background)] * (1 << n)
    with config.override(**presets.iit4_2026):
        for f in _factors(Substrate(np.array(rows)), (unit,), ((0,) * n,)):
            assert f[0, 1] == 4 * d


@pytest.mark.parametrize("background", [False, True])
def test_one_step_rounds_constituent_product_once(background):
    # In binary64, 5 * 0.1 rounds to 1/2. Its exact value is
    # 1/2 + 2**-55, so the AND must retain one subnormal ulp.
    d = 2.0**-1074
    unit = MacroUnit((0, 1), 1, (0, 0, 0, 1))
    n = 2 + int(background)
    with config.override(**presets.iit4_2026):
        for k, p, expected in ((5, 0.1, d), (3, 1 / 6, 0), (1, 0.5, 0)):
            rows = [[k * d, p] + [0.25] * int(background)] * (1 << n)
            for f in _factors(Substrate(np.array(rows)), (unit,), ((0,) * n,)):
                np.testing.assert_array_equal(f[:, 1], expected)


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
