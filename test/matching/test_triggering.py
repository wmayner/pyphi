"""Tests for triggering coefficients (Eq 5-7)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import pyphi
from pyphi import config
from pyphi.labels import NodeLabels
from pyphi.matching.triggered_tpm import TriggeredTPM
from pyphi.matching.triggered_tpm import build_triggered_tpm
from pyphi.matching.triggering import TriggeringCoefficient
from pyphi.matching.triggering import triggering_coefficient


@pytest.fixture
def relay_ttpm():
    sbn = np.zeros((2, 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            sbn[a, b, 1] = a
    substrate = pyphi.Substrate(sbn)
    return build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
    )


def test_triggering_coefficient_fully_triggered(relay_ttpm):
    # unit 1 fully determined by stimulus: p=1, q=0.5, c=log2(2)=1, info=1, t=1
    tc = triggering_coefficient(relay_ttpm, (1,), (1,), (1,))
    assert isinstance(tc, TriggeringCoefficient)
    assert tc.p == pytest.approx(1.0)
    assert tc.q == pytest.approx(0.5)
    assert tc.connectedness == pytest.approx(1.0)
    assert tc.value == pytest.approx(1.0)


def test_triggering_coefficient_in_unit_interval(relay_ttpm):
    for state in [(0,), (1,)]:
        for stimulus in [(0,), (1,)]:
            tc = triggering_coefficient(relay_ttpm, (1,), state, stimulus)
            assert 0.0 <= tc.value <= 1.0
            assert tc.connectedness >= 0.0


def test_triggering_coefficient_no_effect_is_zero():
    # system unit ignores the sensory unit: p == q -> connectedness 0 -> t 0
    sbn = np.zeros((2, 2, 2))  # all next-states 0
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
    )
    tc = triggering_coefficient(t, (1,), (0,), (1,))
    assert tc.p == pytest.approx(tc.q)
    assert tc.connectedness == pytest.approx(0.0)
    assert tc.value == pytest.approx(0.0)


# --- Numerical behaviour near a certain mechanism state ----------------------


def _coefficient(p, q):
    """The coefficient for given conditional and marginal probabilities."""
    probabilities = SimpleNamespace(
        conditional_probability=lambda *_: p,
        marginal_probability=lambda *_: q,
    )
    return triggering_coefficient(probabilities, (0,), (1,), (0,))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("gap", [1e-2, 1e-6, 1e-9, 1e-12])
def test_coefficient_is_one_when_stimulus_makes_state_certain(gap):
    # Along p = 1, Eq. 7 is 1 for every q < 1: the numerator and the
    # denominator are both log2(1 / q).
    tc = _coefficient(1.0, 1.0 - gap)
    assert tc.value == 1.0
    assert tc.connectedness == pytest.approx(-math.log2(1.0 - gap), rel=1e-12)


@pytest.mark.parametrize("gap", [1e-3, 1e-9, 1e-12])
def test_coefficient_is_accurate_when_marginal_is_nearly_one(gap):
    # p halfway between q and 1: log(p / q) / log(1 / q) tends to 1/2 as the
    # gap shrinks (the ratio is (g/2 + 3g²/8 + ...) / (g + g²/2 + ...)).
    q = 1.0 - gap
    p = 1.0 - gap / 2
    exact = 0.5 + gap / 8
    assert _coefficient(p, q).value == pytest.approx(exact, rel=1e-3, abs=0)


def test_coefficient_never_exceeds_one_at_rounding_scale():
    # Direct evaluation of log2(p / q) rounds the ratio first and returns a
    # coefficient near 2 here.
    below = np.nextafter(1.0, 0.0)
    ttpm = TriggeredTPM(
        np.array(
            [[0.0, 1.0], [1.0 - np.nextafter(below, 0.0), np.nextafter(below, 0.0)]]
        ),
        sensory_indices=(0,),
        system_indices=(1,),
        node_labels=NodeLabels(("X", "Y"), (0, 1)),
    )
    for stimulus in [(0,), (1,)]:
        for state in [(0,), (1,)]:
            tc = triggering_coefficient(ttpm, (1,), state, stimulus)
            assert 0.0 <= tc.value <= 1.0
            assert 0.0 <= tc.p <= 1.0
            assert 0.0 <= tc.q <= 1.0


@pytest.mark.parametrize(
    ("p", "q"),
    [
        (1.0, 1.0),  # exact 0/0
        (1.0000000000000002, 0.9999999999999999),  # rounding on both sides of 1
        (1.0, np.nextafter(1.0, 0.0)),
        (0.3 + 2e-16, 0.3),  # no influence, p above q by rounding only
        (0.3, 0.3),
        (0.2, 0.3),  # the stimulus lowers the probability
        (0.0, 0.0),
        (0.5, 0.0),
    ],
)
def test_coefficient_is_zero_without_a_rise_beyond_tolerance(p, q):
    tc = _coefficient(p, q)
    assert tc.value == 0.0
    assert tc.connectedness == 0.0


def test_rise_is_judged_at_the_configured_precision():
    # A rise of 1e-12 is a rise at the default precision (13 decimal places)
    # and rounding noise at precision 9.
    assert _coefficient(0.5 + 1e-12, 0.5).value > 0.0
    with config.override(precision=9):
        assert _coefficient(0.5 + 1e-12, 0.5).value == 0.0


@pytest.mark.parametrize("q", [1e-300, 1e-12, 0.01, 0.25, 0.5, 0.75, 0.99])
@pytest.mark.parametrize("fraction", [0.0, 1e-9, 0.1, 0.5, 0.9, 1.0])
def test_coefficient_matches_direct_formula_away_from_edges(q, fraction):
    p = q + fraction * (1.0 - q)
    tc = _coefficient(p, q)
    assert 0.0 <= tc.value <= 1.0
    if p - q > 1e-9:
        expected = math.log2(p / q) / -math.log2(q)
        assert tc.value == pytest.approx(expected, rel=1e-9)
        assert tc.connectedness == pytest.approx(math.log2(p / q), rel=1e-9)
