"""Tests for the composite-unit combination strategies."""

import math

import numpy as np
import pytest

from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import mechanism_combinations as C


def test_selective_picks_farthest_from_half():
    assert C.selective([0.9, 0.2, 0.6]) == 0.9
    assert C.selective([0.4, 0.55]) == 0.4  # |0.4-0.5|=0.1 > |0.55-0.5|=0.05


def test_average_and_maximal():
    assert C.average([0.2, 0.4, 0.6]) == pytest.approx(0.4)
    assert C.maximal([0.2, 0.9, 0.6]) == 0.9


def test_integrator_clamps_to_unit_interval():
    assert C.integrator([0.2, 0.3]) == pytest.approx(0.5)
    assert C.integrator([0.6, 0.7]) == 1.0
    assert C.integrator([0.0, 0.0]) == 0.0


def test_serial_is_one_minus_product_of_complements():
    assert C.serial([0.5, 0.5]) == pytest.approx(0.75)
    assert C.serial([0.2, 0.3, 0.4]) == pytest.approx(1 - 0.8 * 0.7 * 0.6)


def test_first_necessary_boosts_only_above_half():
    # Primary <= 0.5: returned unchanged.
    assert C.first_necessary([0.3, 0.9]) == 0.3
    assert C.first_necessary([0.5, 1.0]) == 0.5
    # Primary > 0.5: boosted toward 1, more the more active the others are.
    boosts = [C.first_necessary([0.8, other]) for other in (0.0, 0.5, 1.0)]
    assert 0.8 < boosts[0] < boosts[1] < boosts[2] <= 1.0
    assert boosts[1] == pytest.approx(0.9)  # σ(0) = 1/2 of the maximal boost


def test_first_necessary_boost_saturates_without_overflow():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert C.first_necessary([0.8, 0.0], steepness=1e6) == 0.8
        assert C.first_necessary([0.8, 1.0], steepness=1e6) == 1.0


@pytest.mark.parametrize("p", [0.0, 0.01, 0.1, 0.2, 0.3, 0.4, 0.45])
def test_selective_tie_goes_to_the_first_listed(p):
    """``p`` and ``1 − p`` are equally far from 0.5. In floating point the two
    distances can differ in the last bit (0.2 and 0.8, 0.3 and 0.7), so the
    winner must be decided by listing order, not by rounding."""
    q = 1.0 - p
    assert C.selective([p, q]) == p
    assert C.selective([q, p]) == q


def test_selective_tie_uses_the_configured_precision():
    from pyphi import config

    # The distances differ by 5e-14: a tie at the default precision of 13,
    # and a strict maximum at precision 15.
    probs = [0.9, 0.1 - 5e-14]
    assert C.selective(probs) == 0.9
    with config.override(precision=15):
        assert C.selective(probs) == probs[1]


def test_selective_saturated_resonator_with_corrector_is_decided_by_order():
    """A saturated resonator (exactly 1) and a mismatch corrector that returns
    exactly 0 are equally decisive; the first listed wins."""
    assert C.selective([1.0, 0.0]) == 1.0
    assert C.selective([0.0, 1.0]) == 0.0


def test_selective_does_not_hide_an_undefined_probability():
    assert np.isnan(C.selective([0.9, np.nan]))


def test_first_necessary_constants_are_parametrized():
    """The original's fixed 5 / 0.5 are the defaults; both are tunable."""
    default = C.first_necessary([0.8, 0.1])
    explicit = C.first_necessary([0.8, 0.1], steepness=5.0, offset=0.5)
    assert default == explicit
    # A different steepness changes the boost.
    assert C.first_necessary([0.8, 0.1], steepness=50.0) != default


@pytest.mark.parametrize("name", C.MECHANISM_COMBINATIONS)
def test_rules_combine_the_probabilities_of_each_state_separately(name):
    rule = C.MECHANISM_COMBINATIONS[name]
    levels = [0.0, 0.2, 0.5, 0.7, 0.8, 1.0, np.nan]
    probs = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"))
    expected = np.empty((7, 7, 7))
    for state in np.ndindex(expected.shape):
        expected[state] = rule([float(p) for p in probs[:, *state]])
    assert np.isnan(expected).any()
    np.testing.assert_allclose(rule(probs), expected, rtol=0, atol=1e-15)


_TAIL = math.exp(-40)


@pytest.mark.parametrize(
    ("name", "on", "off"),
    [
        ("selective", _TAIL, _TAIL),
        ("average", _TAIL, _TAIL),
        ("maximal", _TAIL, _TAIL),
        ("first_necessary", _TAIL, _TAIL / (1 + math.exp(2.5))),
        ("integrator", 2 * _TAIL, 0.0),
        ("serial", 2 * _TAIL, _TAIL**2),
    ],
)
def test_composite_units_keep_small_probabilities_of_on_and_off(name, on, off):
    """Each of two mechanisms is in the other state than its inputs with e⁻⁴⁰."""
    steep = {"mechanism": "sigmoid", "params": {"determinism": 20.0}}
    unit = C.composite([steep, steep], name)
    table = build_substrate(unit, np.ones((2, 2))).tpm.factor(0)
    assert table[0, 0, 1] == pytest.approx(on, rel=1e-12, abs=0)
    assert table[1, 1, 0] == pytest.approx(off, rel=1e-12, abs=0)
    assert np.all(table.sum(axis=-1) == 1)


def test_composite_evaluates_and_combines_subspecs():
    weights = np.zeros((3, 3))
    weights[1, 0] = weights[2, 0] = 1.0
    comp = C.composite(
        [{"mechanism": "and", "inputs": (1, 2)}, {"mechanism": "or", "inputs": (1, 2)}],
        "maximal",
    )
    # max(and, or): or dominates whenever any input is on.
    assert comp(0, weights, (0, 1, 0)) == 1.0
    assert comp(0, weights, (0, 0, 0)) == 0.0


def test_composite_accepts_callable_combination():
    weights = np.zeros((2, 2))
    weights[1, 0] = 1.0
    comp = C.composite(
        [{"mechanism": "copy", "inputs": (1,)}],
        combination=lambda probs, **_: probs[0],
    )
    assert comp(0, weights, (0, 1)) == 1.0


def test_a_callable_combination_may_return_whole_numbers():
    """The number type of its first result does not decide the others."""

    def mean_or_zero(probs, minimum):
        assert type(probs) is list
        return 0 if min(probs) < minimum else sum(probs) / len(probs)

    params = {"floor": 0.05, "ceiling": 0.6}
    copies = [{"mechanism": "copy", "inputs": (i,), "params": params} for i in (0, 1)]
    comp = C.composite(copies, mean_or_zero, minimum=0.1)
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    expected = [0.0, 0.0, 0.0, 0.6]
    assert [comp(0, np.zeros((2, 2)), state) for state in states] == expected
    assert comp(0, np.zeros((2, 2)), np.array(states)).tolist() == expected


@pytest.mark.parametrize(
    ("sub_specs", "kwargs", "message"),
    [
        ([{"mechanism": "sigmoid", "inputs": (1,), "parms": {}}], {}, "'parms'"),
        (
            [{"mechanism": "sigmoid", "inputs": (1,), "params": {"determinsm": 4}}],
            {},
            "'determinsm'",
        ),
        ([{"mechanism": "copy", "inputs": (1,)}], {"steepnes": 9.0}, "'steepnes'"),
    ],
    ids=["spec key", "mechanism parameter", "combination option"],
)
def test_composite_rejects_misspelt_keys_and_parameters(sub_specs, kwargs, message):
    """A misspelt name would be dropped and its parameter left at its default."""
    with pytest.raises(TypeError, match=message):
        C.composite(sub_specs, "first_necessary", **kwargs)


def test_composite_accepts_the_options_it_uses():
    C.composite(
        [{"mechanism": "sigmoid", "inputs": (1,), "params": {"determinism": 4}}],
        "first_necessary",
        steepness=9.0,
    )
