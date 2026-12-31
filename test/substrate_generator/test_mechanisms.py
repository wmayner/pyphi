"""Golden tests: ``create_substrate`` reproduces the original ``substrate_modeler``.

The fixtures in ``test/data/substrate_generator/dynamic_tpms.npz`` are the
``dynamic_tpm`` of the substrate built by Bjørn Juel's original library for each
spec in :data:`GOLDEN_CONFIGS` (regenerate with
``scripts/gen_substrate_generator_goldens.py``). Here we rebuild each substrate
natively and assert the state-by-unit TPM is byte-identical.
"""

import math
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import build_tpm
from pyphi.substrate_generator import create_substrate
from pyphi.substrate_generator import mechanisms as M
from pyphi.system import System
from test.substrate_generator.golden_configs import GOLDEN_CONFIGS

FIXTURE = Path(__file__).parents[1] / "data" / "substrate_generator" / "dynamic_tpms.npz"
GOLDENS = np.load(FIXTURE)


@pytest.mark.parametrize("config_id", list(GOLDEN_CONFIGS))
def test_create_substrate_matches_substrate_modeler(config_id):
    reference = GOLDENS[config_id]
    substrate = create_substrate(GOLDEN_CONFIGS[config_id])
    # State-by-node ON-probabilities: last axis is the binary alphabet.
    native = np.asarray(substrate.tpm.to_joint())[..., 1]
    assert native.shape == reference.shape
    assert np.allclose(native, reference, atol=1e-12)


def test_a_function_of_your_own_can_depend_on_a_unit_without_a_weight():
    """PyPhi doesn't know which units it reads, so it tries the states of all."""

    def follow_the_last(element, weights, state):
        return 0.1 + 0.8 * state[-1]

    weights = np.zeros((3, 3))
    tpm = build_tpm(follow_the_last, weights)
    assert tpm[0, 0, :, 0] == pytest.approx([0.1, 0.9])
    with pytest.raises(ValueError, match="omits C -> A"):
        build_substrate(follow_the_last, weights)


def test_every_paper_mechanism_has_a_golden():
    """The matching-paper mechanisms must all appear in a golden config."""
    used = set()
    for unit_params in GOLDEN_CONFIGS.values():
        for spec in unit_params.values():
            subs = spec.get("composite", [spec])
            used.update(sub["mechanism"] for sub in subs)
    assert {"sigmoid", "resonator", "mismatch_corrector", "sor"} <= used


def test_mismatch_pattern_detector_intended_behavior():
    """The original ``mismatch_pattern_detector`` is broken (a ``Nonee`` typo),
    so there is no golden; assert this port's documented behavior directly.

    Unit ON: weak to matching patterns, strong (floor) to non-patterns.
    Unit OFF: strong (ceiling) to patterns, weak to non-patterns.
    """
    weights = np.zeros((3, 3))
    weights[1, 0] = weights[2, 0] = 1.0
    weights[0, 0] = 1.0  # self-loop (state-dependent)
    patterns = [(1, 0)]

    def p(state):
        return M.mismatch_pattern_detector(
            0,
            weights,
            state,
            pattern_selection=patterns,
            selectivity=2.0,
            floor=0.0,
            ceiling=1.0,
            inputs=(1, 2),
        )

    # Unit OFF (state[0] == 0): pattern -> ceiling, non-pattern -> weak.
    assert p((0, 1, 0)) == 1.0
    assert p((0, 0, 0)) == pytest.approx(0.5 - 0.5 / 2.0)
    # Unit ON (state[0] == 1): pattern -> weak, non-pattern -> floor.
    assert p((1, 1, 0)) == pytest.approx(0.5 + 0.5 / 2.0)
    assert p((1, 0, 0)) == 0.0


def test_build_tpm_uniform_mechanism_shape():
    """A uniform-mechanism substrate via build_tpm has state-by-unit shape."""
    weights = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    tpm = build_tpm("sigmoid", weights, determinism=4.0)
    assert tpm.shape == (2, 2, 2, 3)
    assert np.all((tpm >= 0) & (tpm <= 1))


# -- The logistic saturates instead of overflowing ------------------------------

_PAIR = np.array([[0.0, 1.0], [1.0, 0.0]])
_MODULATION = {"modulator": (1,), "threshold": 0.0, "determinism": 0.0}
_STABILIZING = {**_MODULATION, "selectivity": 2.0}


def test_stabilized_sigmoid_midpoint_respects_floor_and_ceiling():
    # At threshold the logistic is exactly 1/2, midway from 1/8 to 1/2.
    probability = M.stabilized_sigmoid(
        0,
        _PAIR,
        (1, 1),
        input_weights=(1.0,),
        modulation=_STABILIZING,
        determinism=2.0,
        threshold=1.0,
        floor=0.25,
        ceiling=0.5,
        inputs=(0, 1),
    )
    assert probability == 5 / 16


_SATURATING_CALLS = {
    "sigmoid": lambda d: M.sigmoid(0, _PAIR, (0, 0), determinism=d),
    "sigmoid, numpy slope": lambda d: M.sigmoid(
        0, _PAIR, (0, 0), determinism=np.float64(d)
    ),
    "sigmoid, large weight": lambda d: M.sigmoid(0, _PAIR * d, (0, 0), determinism=5.0),
    "resonator": lambda d: M.resonator(
        0, _PAIR, (0, 0), determinism=d, threshold=0.0, inputs=(1,)
    ),
    "modulated_sigmoid": lambda d: M.modulated_sigmoid(
        0,
        _PAIR,
        (0, 0),
        input_weights=(1.0,),
        modulation=_MODULATION,
        determinism=d,
        threshold=1.0,
        inputs=(0,),
    ),
    "stabilized_sigmoid": lambda d: M.stabilized_sigmoid(
        0,
        _PAIR,
        (0, 0),
        input_weights=(1.0,),
        modulation=_STABILIZING,
        determinism=d,
        threshold=1.0,
        inputs=(0,),
    ),
    "biased_sigmoid": lambda d: M.biased_sigmoid(
        0,
        _PAIR,
        (0, 1),
        input_weights=(1.0, 1.0),
        determinism=d,
        threshold=1.0,
        inputs=(0, 1),
    ),
}


@pytest.mark.parametrize("n_on", range(5))
def test_majority_needs_more_than_half_of_the_inputs(n_on):
    state = (1,) * n_on + (0,) * (4 - n_on)
    p = M.majority(0, np.ones((4, 4)), state, floor=0.1, ceiling=0.9)
    assert p == (0.9 if n_on > 2 else 0.1)


@pytest.mark.parametrize("name", list(_SATURATING_CALLS))
@pytest.mark.parametrize("determinism", [710.0, 1000.0, 1e6])
def test_logistic_mechanisms_saturate_without_overflow(name, determinism):
    """Past a logistic argument of about 709.78 the exponential exceeds the
    largest double. The mechanisms must return exactly 0, with no
    ``OverflowError`` and no ``RuntimeWarning``."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _SATURATING_CALLS[name](determinism) == 0.0


def test_sigmoid_saturates_at_one_and_keeps_extreme_small_values():
    assert M.sigmoid(0, _PAIR, (0, 1), determinism=1000.0) == 1.0
    # Just inside the representable range the value is tiny but not 0.
    assert 0.0 < M.sigmoid(0, _PAIR, (0, 0), determinism=700.0) < 1e-300


_WITHOUT_MODULATORS = {
    "input_weights": (1.0, 1.0),
    "modulation": {**_STABILIZING, "modulator": ()},
}
_STEEP = {"determinism": 40.0, "threshold": 1.0}
_TAIL = math.exp(-40)


@pytest.mark.parametrize(
    ("rule", "parameters", "on", "off"),
    [
        ("sigmoid", {"determinism": 20.0}, _TAIL, _TAIL),
        ("ising", {"temperature": 1 / 20}, _TAIL, _TAIL),
        ("resonator", {"determinism": 16.0, "threshold": 0.5}, _TAIL, _TAIL),
        ("modulated_sigmoid", _STEEP | _WITHOUT_MODULATORS, _TAIL, _TAIL),
        ("stabilized_sigmoid", _STEEP | _WITHOUT_MODULATORS, _TAIL, _TAIL),
        (
            "biased_sigmoid",
            {**_STEEP, "input_weights": (2.0, 4.0)},
            _TAIL / 4,
            _TAIL / 4,
        ),
        ("naka_rushton", {"exponent": 60.0}, 0.0, 1 / (2**60 + 1)),
        (
            "mismatch_pattern_detector",
            {"pattern_selection": [(1, 1)], "floor": 1e-20},
            1e-20,
            0.0,
        ),
    ],
)
def test_small_probabilities_of_on_and_off_are_exact(rule, parameters, on, off):
    """They would be 0 if they were calculated as a difference from 1 or from 1/2."""
    table = build_substrate(rule, np.ones((2, 2)), **parameters).tpm.factor(0)
    assert table[0, 0, 1] == pytest.approx(on, rel=1e-12, abs=0)
    assert table[1, 1, 0] == pytest.approx(off, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    ("rule", "parameters"),
    [
        ("modulated_sigmoid", _WITHOUT_MODULATORS),
        ("stabilized_sigmoid", _WITHOUT_MODULATORS),
        ("biased_sigmoid", {"input_weights": (1.0, 1.0)}),
    ],
)
def test_a_very_improbable_state_is_possible(rule, parameters):
    """Each unit is ON with a probability of at least 1 − e⁻⁴⁰, but both can be OFF."""
    substrate = build_substrate(
        rule, np.ones((2, 2)), determinism=40.0, threshold=-1.0, **parameters
    )
    cause = System(substrate, (0, 0)).cause_repertoire((0, 1), (0, 1))
    # Unit 0 was probably OFF before, which gave both units the smaller input.
    assert cause[0].sum() == pytest.approx(1)


@pytest.mark.parametrize("unit_function", ["sigmoid", "ising"])
def test_builders_accept_a_near_deterministic_logistic(unit_function):
    kwargs = (
        {"determinism": 1000.0} if unit_function == "sigmoid" else {"temperature": 1e-3}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        substrate = build_substrate(unit_function, _PAIR, **kwargs)
    on = np.asarray(substrate.tpm.to_joint())[..., 1]
    # Each unit copies the other exactly.
    assert on[0, 1].tolist() == [1.0, 0.0]
    assert on[1, 0].tolist() == [0.0, 1.0]


def test_create_substrate_accepts_a_near_deterministic_sigmoid():
    spec = [
        {
            "mechanism": "sigmoid",
            "inputs": (1,),
            "params": {"input_weights": (1.0,), "determinism": 1000.0},
        },
        {"mechanism": "copy", "inputs": (0,)},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        substrate = create_substrate(spec)
    assert np.asarray(substrate.tpm.to_joint())[..., 0, 1].tolist() == [
        [0.0, 1.0],
        [0.0, 1.0],
    ]


# -- Weights given to a mechanism directly --------------------------------------


@pytest.mark.parametrize("mechanism", [M.sigmoid, M.weighted_mean])
def test_explicit_input_weights_override_the_weight_matrix(mechanism):
    matrix = np.array([[0.0, 0.0, 9.0], [0.0, 0.0, 9.0], [0.0, 0.0, 0.0]])
    own = np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.7], [0.0, 0.0, 0.0]])
    for state in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]:
        given = mechanism(2, matrix, state, inputs=(0, 1), input_weights=(0.2, 0.7))
        assert given == pytest.approx(mechanism(2, own, state, inputs=(0, 1)))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: M.sigmoid(0, _PAIR, (0, 0), inputs=(0, 1), input_weights=(1.0,)),
            "sigmoid has 2 inputs but 1 input_weights",
        ),
        (
            lambda: M.resonator(
                0,
                _PAIR,
                (0, 0),
                determinism=1.0,
                threshold=0.0,
                inputs=(1,),
                input_weights=(1.0, 2.0),
            ),
            "resonator has 1 inputs but 2 input_weights",
        ),
        (
            lambda: M.weighted_mean(
                0, _PAIR, (0, 0), inputs=(0, 1), input_weights=(1.0,)
            ),
            "weighted_mean has 2 inputs but 1 input_weights",
        ),
        (
            lambda: M.modulated_sigmoid(
                0,
                _PAIR,
                (0, 0),
                input_weights=(1.0, 2.0),
                modulation=_MODULATION,
                inputs=(0, 1),
            ),
            "modulated_sigmoid has 1 inputs that are not modulators but 2",
        ),
        (
            lambda: M.stabilized_sigmoid(
                0,
                _PAIR,
                (0, 0),
                input_weights=(),
                modulation=_STABILIZING,
                determinism=1.0,
                threshold=0.0,
                inputs=(0, 1),
            ),
            "stabilized_sigmoid has 1 inputs that are not modulators but 0",
        ),
        (
            lambda: M.biased_sigmoid(
                0, _PAIR, (0, 0), input_weights=(1.0,), inputs=(0, 1)
            ),
            "biased_sigmoid has 2 inputs but 1 input_weights",
        ),
    ],
)
def test_mechanisms_reject_input_weights_of_the_wrong_length(call, message):
    with pytest.raises(ValueError, match=message):
        call()


# -- Documented formulas ----------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_weighted_mean_formula_and_range(n):
    """``weighted_mean`` is 1/2 + (Σ wᵢσᵢ)/(2n) with normalized weights: its
    range shrinks as 1/n, and it equals the weighted mean of the input states
    only for a single input."""
    weights = np.zeros((n + 1, n + 1))
    weights[:n, n] = 1.0
    inputs = tuple(range(n))
    all_on = M.weighted_mean(n, weights, (1,) * (n + 1), inputs=inputs)
    all_off = M.weighted_mean(n, weights, (0,) * (n + 1), inputs=inputs)
    assert all_on == pytest.approx(0.5 + 1 / (2 * n))
    assert all_off == pytest.approx(0.5 - 1 / (2 * n))
    rng = np.random.default_rng(n)
    w = rng.random(n)
    state = (*(int(x) for x in rng.integers(0, 2, n)), 0)
    spins = 2 * np.array(state[:n]) - 1
    expected = 0.5 + float(np.sum(w / w.sum() * spins)) / (2 * n)
    got = M.weighted_mean(n, weights, state, inputs=inputs, input_weights=tuple(w))
    assert got == pytest.approx(expected)


def test_floor_and_ceiling_ranges_differ_between_sigmoid_families():
    """``sigmoid`` maps the logistic onto [floor, ceiling]; the modulated
    family maps it onto [ceiling · floor, ceiling]."""
    floor, ceiling = 0.1, 0.9
    low = M.sigmoid(0, _PAIR, (0, 0), determinism=1000.0, floor=floor, ceiling=ceiling)
    high = M.sigmoid(0, _PAIR, (0, 1), determinism=1000.0, floor=floor, ceiling=ceiling)
    assert (low, high) == pytest.approx((floor, ceiling))

    def modulated(state):
        return M.modulated_sigmoid(
            0,
            _PAIR,
            state,
            input_weights=(1.0,),
            modulation={"modulator": (), "threshold": 0.0, "determinism": 0.0},
            determinism=1000.0,
            threshold=0.5,
            floor=floor,
            ceiling=ceiling,
            inputs=(1,),
        )

    assert modulated((0, 0)) == pytest.approx(ceiling * floor)
    assert modulated((0, 1)) == pytest.approx(ceiling)


def test_configuration_detector_of_the_perception_paper():
    """Mayner, Juel & Tononi (2024), Eqs. 27 and 28: 0.99 for the preferred
    patterns of the inputs and 0.01 for all others."""
    weights = np.array([[0.0, 0.0], [1.0, 0.0]])
    detector = partial(M.sor_gate, 0, weights, pattern_selection=[(1,)], inputs=(1,))
    assert detector((0, 1), ceiling=0.99, floor=0.01) == 0.99
    assert detector((0, 0), ceiling=0.99, floor=0.01) == 0.01
    assert (detector((0, 1)), detector((0, 0))) == (1.0, 0.0)


@pytest.mark.parametrize("patterns", [[(1,)], [(1, 0), (1, 0, 1)], [(1, -1)]])
@pytest.mark.parametrize(
    ("mechanism", "parameter"),
    [
        (M.sor_gate, "pattern_selection"),
        (M.mismatch_pattern_detector, "pattern_selection"),
        (M.gabor_gate, "preferred_states"),
    ],
)
def test_patterns_give_one_state_for_each_input(mechanism, parameter, patterns):
    """Any other pattern could never occur, so the unit would never respond."""
    with pytest.raises(ValueError, match="0 or 1, for each of the 2 inputs"):
        mechanism(0, _PAIR, (0, 0), inputs=(0, 1), **{parameter: patterns})


def test_state_dependent_set_matches_the_mechanisms_that_read_their_own_state():
    """A mechanism is state-dependent exactly when flipping the unit's own
    state, with the unit absent from its inputs, can change its output."""
    params = {
        "resonator": {"determinism": 2.0, "threshold": 0.0, "input_weights": (1.0,)},
        "mismatch_corrector": {"bias": 0.5},
        "mismatch_pattern_detector": {"pattern_selection": [(1,)], "selectivity": 2.0},
        "modulated_sigmoid": {
            "input_weights": (),
            "modulation": {"modulator": (1,), "threshold": 0.3, "determinism": 1.0},
        },
        "stabilized_sigmoid": {
            "input_weights": (),
            "determinism": 2.0,
            "threshold": 0.0,
            "modulation": {
                "modulator": (1,),
                "threshold": 0.3,
                "determinism": 1.0,
                "selectivity": 2.0,
            },
        },
        "sigmoid": {"input_weights": (1.0,)},
        "weighted_mean": {"input_weights": (1.0,)},
        "biased_sigmoid": {"input_weights": (1.0, 2.0)},
        "sor": {"pattern_selection": [(1,)]},
        "gabor": {"preferred_states": [(1,)]},
    }
    two_input = {"and", "or", "xor", "biased_sigmoid"}
    weights = np.zeros((3, 3))
    reads_own_state = set()
    for name, mechanism in M.MECHANISMS.items():
        inputs = (1, 2) if name in two_input else (1,)
        for others in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            off, on = (
                mechanism(
                    0, weights, (own, *others), inputs=inputs, **params.get(name, {})
                )
                for own in (0, 1)
            )
            if off != on:
                reads_own_state.add(name)
    assert reads_own_state == M.STATE_DEPENDENT


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ising_rejects_nonfinite_weights(bad):
    """Direct calls to ising.energy and ising.probability reject NaN and Inf weights."""
    from pyphi.substrate_generator import ising

    weights = np.array([[bad, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        ising.energy(0, weights, (-1, 1))
    with pytest.raises(ValueError, match="finite"):
        ising.probability(0, weights, (0, 1))
