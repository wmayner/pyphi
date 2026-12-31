"""Value-based tests for pyphi.substrate_generator."""

import itertools
import math
from fractions import Fraction
from functools import partial

import numpy as np
import pytest

from pyphi import Substrate
from pyphi.substrate_generator import MECHANISMS
from pyphi.substrate_generator import UNIT_FUNCTIONS
from pyphi.substrate_generator import build_substrate
from pyphi.substrate_generator import build_tpm
from pyphi.substrate_generator import create_substrate
from pyphi.substrate_generator import ising
from pyphi.substrate_generator import mechanisms
from pyphi.substrate_generator import unit_functions

# 3-node all-to-all weights (no self-loops); element 0 has two inputs (nodes 1, 2),
# each weight 1, so total_weighted_input(0, W, state) == state[1] + state[2].
W3 = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])


# Whether each gate is ON, given the states of its inputs.
GATES = {
    "and": all,
    "or": any,
    "nand": lambda inputs: not all(inputs),
    "nor": lambda inputs: not any(inputs),
    "parity": lambda inputs: sum(inputs) % 2 == 1,
    "nparity": lambda inputs: sum(inputs) % 2 == 0,
}


# Parameters for unit 0 of ``W3``, for the functions that need some.
PARAMETERS = {
    "boolean": {"on_inputs": [(1, 0)]},
    "resonator": {"determinism": 1.0, "threshold": 0.3},
    "sor": {"pattern_selection": [(1, 0), (0, 0)]},
    "mismatch_pattern_detector": {"pattern_selection": [(1, 0)], "selectivity": 3.0},
    "gabor": {"preferred_states": [(1, 0)]},
    "copy": {"inputs": (1,)},
    "mismatch_corrector": {"inputs": (1,), "bias": 0.5},
    "modulated_sigmoid": {
        "input_weights": (0.7,),
        "modulation": {"modulator": (2,), "threshold": 0.2, "determinism": 0.5},
    },
    "stabilized_sigmoid": {
        "input_weights": (0.7,),
        "determinism": 2.0,
        "threshold": 0.3,
        "modulation": {
            "modulator": (2,),
            "threshold": 0.2,
            "determinism": 1.5,
            "selectivity": 2.0,
        },
    },
    "biased_sigmoid": {"input_weights": (0.7, 2.0)},
}


@pytest.mark.parametrize("name", UNIT_FUNCTIONS)
def test_unit_functions_take_one_state_or_an_array_of_states(name):
    function = partial(UNIT_FUNCTIONS[name], 0, W3, **PARAMETERS.get(name, {}))
    states = list(itertools.product((0, 1), repeat=3))
    one_by_one = [function(state) for state in states]
    assert {type(p) for p in one_by_one} <= {float, bool}
    assert len(set(one_by_one)) > 1
    together = function(np.reshape(states, (2, 4, 3)))
    assert together.shape == (2, 4)
    assert together.ravel().tolist() == pytest.approx(one_by_one, abs=1e-15)


# Rules for one or two inputs, or with a parameter that depends on their order.
SPECIAL = {
    "boolean",
    "copy",
    "gabor",
    "mismatch_corrector",
    "mismatch_pattern_detector",
    "sor",
    "xor",
}


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("name", sorted(UNIT_FUNCTIONS.keys() - SPECIAL))
def test_the_order_of_the_inputs_makes_no_difference(name, sign):
    """Units with the same rule and the same weights have the same probabilities.

    In floating-point numbers, (0.1 + 0.2) + 0.7 is 1, but 0.1 + (0.2 + 0.7) is less. So
    an OR unit with these weights could be ON or OFF when all its inputs are ON.
    """
    parameters = dict(PARAMETERS.get(name, {}))
    if "modulation" in parameters:
        parameters["modulation"] = {**parameters["modulation"], "modulator": (0,)}
    states = np.array(list(itertools.product((0, 1), repeat=4)))
    results = set()
    for order in itertools.permutations((1, 2, 3)):
        weights = np.zeros((4, 4))
        weights[order, 0] = 0.1 * sign, 0.2 * sign, 0.7 * sign
        renumbered = states.copy()
        renumbered[:, order] = states[:, 1:]
        if "input_weights" in parameters:
            parameters["inputs"] = 1, 2, 3, 0
            bias = (2.0,) if name == "biased_sigmoid" else ()
            parameters["input_weights"] = (*weights[1:, 0], *bias)
        results.add(tuple(UNIT_FUNCTIONS[name](0, weights, renumbered, **parameters)))
    assert len(results) == 1


@pytest.mark.parametrize("name", MECHANISMS)
def test_the_probabilities_of_off_and_on_add_up_to_exactly_one(name):
    """So no rounding error enters where they are added."""
    parameters = {"floor": 0.03, "ceiling": 0.9, **PARAMETERS.get(name, {})}
    inputs = parameters.pop("inputs", (1, 2))
    if name in ("sigmoid", "resonator", "weighted_mean"):
        parameters["input_weights"] = (0.7, 0.4)
    unit = {"mechanism": name, "inputs": inputs, "params": parameters}
    gate = {"mechanism": "or", "inputs": (0,)}
    table = create_substrate([unit, gate, gate]).tpm.factor(0)
    assert np.all(table.sum(axis=-1) == 1)


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_gates_read_only_the_states_of_their_inputs(gate, n):
    """Both builders make the same gate of any number of inputs, whatever the
    weights of these inputs are."""
    noise = {"floor": 0.1, "ceiling": 0.8}
    expected = np.empty((2,) * 4 + (4,))
    for state in np.ndindex(2, 2, 2, 2):
        expected[state] = noise["ceiling" if GATES[gate](state[:n]) else "floor"]
    weights = np.zeros((4, 4))
    weights[:n] = np.array([0.5, -2.0, 1.0])[:n, np.newaxis]
    assert np.array_equal(build_tpm(gate, weights, **noise), expected)
    spec = {"mechanism": gate, "inputs": tuple(range(n)), "params": noise}
    for substrate in (
        build_substrate(gate, weights, **noise),
        create_substrate([spec] * 4),
    ):
        assert np.array_equal(substrate.joint_tpm()[..., 1], expected)


@pytest.mark.parametrize("spread", [0, 20, 60, 300, 1000])
def test_the_weighted_input_is_rounded_once(spread):
    """Its digits don't get lost if the weights have very different sizes or cancel."""
    rng = np.random.default_rng(spread)
    weights = rng.normal(size=8) * 2.0 ** rng.integers(-spread, spread + 1, 8)
    weights[-1] = -weights[0]
    states = np.array(list(itertools.product((0, 1), repeat=8)))
    for rows in (states, ising.utils.binary2spin(states)):
        found = ising.energy(0, weights[:, np.newaxis], rows)
        exact = rows.astype(object) @ list(map(Fraction, weights))
        assert found.tolist() == list(map(float, exact))


def test_threshold_gates_compare_the_weighted_input():
    """``"logical_or"`` compares it with 1, and ``"logical_and"`` with the number of
    positive weights, so weak inputs add up and a negative weight inhibits."""
    weak = np.array([[0.0, 0.5], [0.0, 0.5]])
    inhibited = np.array([[0.0, 1.0], [0.0, -1.0]])
    for weights, name, expected in (
        (weak, "logical_or", [[0, 0], [0, 1]]),
        (weak, "logical_and", [[0, 0], [0, 0]]),
        (inhibited, "logical_or", [[0, 0], [1, 0]]),
        (inhibited, "logical_and", [[0, 0], [1, 0]]),
    ):
        assert build_tpm(name, weights)[..., 1].tolist() == expected


def test_naka_rushton():
    # x = twi**exponent; return x / (x + threshold). exponent=2, threshold=1.
    # state (0,1,1): twi=2 -> x=4 -> 4/5 = 0.8
    assert unit_functions.naka_rushton(
        0, W3, (0, 1, 1), exponent=2.0, threshold=1.0
    ) == pytest.approx(0.8)
    # state (0,1,0): twi=1 -> x=1 -> 1/2 = 0.5
    assert unit_functions.naka_rushton(
        0, W3, (0, 1, 0), exponent=2.0, threshold=1.0
    ) == pytest.approx(0.5)


def test_gaussian():
    # gaussian binary2spin's the state first (0 -> -1), then gauss(twi, mu, sigma).
    # state (0,1,1) -> spin (-1,1,1); twi(0) = -1*0 + 1*1 + 1*1 = 2.
    # gauss(2, mu=0, sigma=0.5) = exp(-0.5 * (2/0.5)**2) = exp(-8).
    assert unit_functions.gaussian(0, W3, (0, 1, 1), mu=0.0, sigma=0.5) == pytest.approx(
        np.exp(-8.0)
    )


def test_ising_energy_and_probability():
    # energy == total_weighted_input on the (already-spin) state.
    assert ising.energy(0, W3, (-1, 1, 1)) == pytest.approx(2.0)
    # probability binary2spin's first: state (0,1,1) -> spin (-1,1,1); E=2;
    # sigmoid(E, T=1, field=0) = 1 / (1 + exp(-2)).
    assert ising.probability(
        0, W3, (0, 1, 1), temperature=1.0, field=0.0
    ) == pytest.approx(1.0 / (1.0 + np.exp(-2.0)))


def test_ising_constant_log_odds_survives_input_cancellation():
    # All spins ON make the energy equal to the total input weight. The
    # log odds must be one at unit temperature, even for tiny totals.
    expected = 1 / (1 + np.exp(-1.0))
    tiny = 2.0**-54
    for inputs in ([1.0, tiny, -1.0], [1.0, -1.0, tiny]):
        weights = np.tile(inputs, (3, 1)).T
        on = (1, 1, 1)
        assert ising.probability(0, weights, on, constant_log_odds=True) == expected
        assert build_tpm("ising", weights, constant_log_odds=True)[on][0] == expected
        sub = build_substrate("ising", weights, constant_log_odds=True)
        assert sub.tpm.factors[0][*on, 1] == expected


def test_a_name_means_the_same_in_both_builders():
    assert MECHANISMS.items() <= UNIT_FUNCTIONS.items()


# 2-node ring W[[0,1],[1,0]]: total_weighted_input(0, state)=state[1];
# total_weighted_input(1, state)=state[0].
W2 = np.array([[0, 1], [1, 0]])


def test_build_tpm_parity_exact():
    tpm = build_tpm("parity", W2)
    # tpm[s0, s1, element]; parity(elem) is True iff its single input == 1.
    expected = np.array(
        [
            [
                [0.0, 0.0],
                [1.0, 0.0],
            ],  # (0,0)->[0,0]  (0,1)->[parity(s1=1)=1, parity(s0=0)=0]
            [[0.0, 1.0], [1.0, 1.0]],  # (1,0)->[0,1]  (1,1)->[1,1]
        ]
    )
    assert tpm.shape == (2, 2, 2)
    assert np.array_equal(tpm, expected)


def test_build_tpm_rejects_non_square_weights():
    with pytest.raises(ValueError, match="square"):
        build_tpm("or", np.array([[0, 1, 1], [1, 0, 1]]))


def test_builders_take_nested_lists_of_finite_weights():
    ring = [[0.0, 0.5], [2.0, 0.0]]
    expected = build_tpm("sigmoid", np.array(ring))
    assert np.array_equal(build_tpm("sigmoid", ring), expected)
    assert build_substrate("sigmoid", ring) == build_substrate("sigmoid", np.array(ring))
    for build in (build_tpm, build_substrate):
        for weight in (np.nan, np.inf):
            with pytest.raises(ValueError, match="finite"):
                build("ising", [[0.0, weight], [1.0, 0.0]])
        with pytest.raises(ValueError, match="too large"):
            build("ising", np.full((2, 2), 1e308))
        assert build("ising", np.full((2, 2), 8e307)) is not None


@pytest.mark.parametrize("build", [build_tpm, build_substrate])
@pytest.mark.parametrize("bound", [True, False])
def test_builders_refuse_iterators_as_parameters(build, bound):
    """An iterator is empty when it is read again, by the same unit or by another."""
    function, params = "sor", {"pattern_selection": iter([(1, 0)])}
    if bound:
        function, params = partial(UNIT_FUNCTIONS["sor"], **params), {}
    with pytest.raises(TypeError, match="'pattern_selection' is an iterator"):
        build(function, np.ones((2, 2)), **params)


def test_build_tpm_rejects_mismatched_unit_function_count():
    with pytest.raises(ValueError, match="3 unit functions for 2 units"):
        build_tpm(["or", "and", "or"], W2)


def test_build_substrate_returns_substrate_with_correct_cm():
    sub = build_substrate("parity", W2)
    assert isinstance(sub, Substrate)
    assert np.array_equal(np.asarray(sub.cm), np.array([[0, 1], [1, 0]]))
    assert [str(label) for label in sub.unit_labels] == ["A", "B"]


def test_random_substrate_is_seed_reproducible():
    import numpy as np

    from pyphi.substrate_generator import random_substrate

    a = random_substrate(3, seed=42)
    b = random_substrate(3, seed=42)
    c = random_substrate(3, seed=43)
    assert a == b
    assert not np.allclose(a.tpm.to_joint(), c.tpm.to_joint())
    banded = random_substrate(2, seed=1, epsilon=0.1)
    arr = banded.tpm.to_joint()
    assert arr.min() >= 0.1 and arr.max() <= 0.9


# -- boolean_function -------------------------------------------------------------


def test_boolean_function_default_is_always_off():
    """With no ON patterns (the default) the element is OFF in every state."""
    from pyphi.utils import all_states

    for state in all_states(3):
        assert unit_functions.boolean_function(0, W3, state) is False
    tpm = build_tpm("boolean", W3)
    assert tpm.shape == (2, 2, 2, 3)
    assert not tpm.any()


@pytest.mark.parametrize("patterns", [((1, 1),), [[1, 1]], [np.array([1, 1])]])
def test_boolean_function_accepts_tuple_list_and_array_patterns(patterns):
    assert unit_functions.boolean_function(0, W3, (0, 1, 1), on_inputs=patterns)
    assert not unit_functions.boolean_function(0, W3, (0, 1, 0), on_inputs=patterns)


def test_boolean_function_pattern_order_starts_at_the_element_and_wraps():
    """For element 1 with inputs 0 and 2, a pattern is (state[2], state[0])."""
    assert unit_functions.boolean_function(1, W3, (1, 0, 0), on_inputs=[(0, 1)])
    assert not unit_functions.boolean_function(1, W3, (1, 0, 0), on_inputs=[(1, 0)])
    assert unit_functions.boolean_function(1, W3, (0, 0, 1), on_inputs=[(1, 0)])


def test_boolean_function_rejects_inconsistent_patterns():
    with pytest.raises(ValueError, match="for each of the 2 inputs"):
        unit_functions.boolean_function(0, W3, (0, 1, 1), on_inputs=[(1, 1), (1,)])
    with pytest.raises(ValueError, match="for each of the 2 inputs"):
        unit_functions.boolean_function(0, W3, (0, 1, 1), on_inputs=[(1, 1, 1)])


# -- weights ------------------------------------------------------------------------


def test_normalize_inputs_and_outputs():
    from pyphi.substrate_generator import weights

    W = np.array([[1.0, 3.0], [1.0, 1.0]])
    assert np.allclose(weights.normalize_inputs(W), [[0.5, 0.75], [0.5, 0.25]])
    assert np.allclose(weights.normalize_outputs(W), [[0.25, 0.75], [0.5, 0.5]])


def test_normalized_weights_do_not_depend_on_their_order():
    """In floating-point numbers, (0.1 + 0.2) + 0.7 and 0.1 + (0.2 + 0.7) differ."""
    from pyphi.substrate_generator import weights

    orders = itertools.permutations((0.1, 0.2, 0.7))
    columns = weights.normalize_inputs(np.transpose(list(orders))).T
    assert len({tuple(sorted(column)) for column in columns}) == 1


def test_normalize_keeps_an_all_zero_line_at_zero_without_warning():
    import warnings

    from pyphi.substrate_generator import weights

    W = np.array([[0.0, 1.0], [0.0, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        normalized = weights.normalize_inputs(W)
        assert np.array_equal(normalized, [[0.0, 0.25], [0.0, 0.75]])
        assert np.array_equal(weights.normalize_outputs(W.T), normalized.T)


@pytest.mark.parametrize(
    "column", [[1.0, -1.0], [0.1 + 0.2, -0.3]], ids=["exact", "rounding"]
)
def test_normalize_rejects_cancelling_weights(column):
    """Nonzero weights that sum to zero have no normalization. Dividing by the
    sum would return ±1.8e308 (or rounding error scaled to about 1e16)."""
    from pyphi.substrate_generator import weights

    W = np.array([[column[0], 1.0], [column[1], 1.0]])
    with pytest.raises(ValueError, match=r"column\(s\) \[0\]"):
        weights.normalize_inputs(W)
    with pytest.raises(ValueError, match=r"row\(s\) \[0\]"):
        weights.normalize_outputs(W.T)


def test_normalize_negative_sum_reverses_signs():
    from pyphi.substrate_generator import weights

    normalized = weights.normalize_inputs(np.array([[1.0, 1.0], [-3.0, 1.0]]))
    assert np.allclose(normalized, [[-0.5, 0.5], [1.5, 0.5]])
    assert np.all(np.isfinite(normalized))


def test_compensatory_pareto_is_callable():
    from pyphi.substrate_generator import weights

    W = weights.compensatory_pareto(4, 1.0, False, False, 0.1, 0.1, (1, 1, 0, 0))
    assert W.shape == (4, 4)
    assert np.all(np.isfinite(W))
    base = weights.pareto(4, alpha=1.0, periodic=False)
    expected = weights.compensatory_potentiation(
        base, unit_indicator=(1, 1, 0, 0), self_amount=0.1, lateral_amount=0.1
    )
    assert np.allclose(W, expected)
    # Compensation leaves every unit's total input unchanged.
    assert np.allclose(W.sum(axis=0), base.sum(axis=0))
    normalized = weights.compensatory_pareto(4, 1.0, False, True, 0.0, 0.0, (1, 1, 0, 0))
    assert np.allclose(normalized.sum(axis=0), 1.0)


def test_nearest_neighbor_limit_message_matches_the_test():
    from pyphi.substrate_generator import weights

    assert weights.nearest_neighbor(4, 1.0, k=3).shape == (4, 4)
    with pytest.raises(ValueError, match=r"k must be < 4 "):
        weights.nearest_neighbor(4, 1.0, k=4)
    with pytest.raises(ValueError, match=r"k must be < 3\.0 "):
        weights.nearest_neighbor(5, 1.0, k=3, periodic=True)


# -- utils --------------------------------------------------------------------------


def test_ising_sigmoid_saturates_without_warning():
    import warnings

    from pyphi.substrate_generator import utils

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert utils.sigmoid(-1000.0) == 0.0
        assert utils.sigmoid(np.float64(-1000.0)) == 0.0
        assert utils.sigmoid(1000.0) == 1.0
        assert np.array_equal(utils.sigmoid(np.array([-1e4, 0.0, 1e4])), [0.0, 0.5, 1.0])


def test_random_substrate_is_public_and_fully_connected_by_default():
    import pyphi.substrate_generator as sg

    assert "random_substrate" in sg.__all__
    substrate = sg.random_substrate(3, seed=0)
    assert np.array_equal(np.asarray(substrate.cm), np.ones((3, 3), dtype=int))


def test_random_substrate_sparse_cm_and_validation():
    from pyphi.substrate_generator import random_substrate

    ring5 = np.roll(np.eye(5, dtype=int), 1, axis=1)
    sub5 = random_substrate(5, seed=7, epsilon=0.1, cm=ring5)
    assert np.array_equal(np.asarray(sub5.cm), ring5)
    assert sub5 == random_substrate(5, seed=7, epsilon=0.1, cm=ring5)
    for u in range(5):
        factor = sub5.tpm.compact_factor(u)
        assert factor.min() >= 0.1 and factor.max() <= 0.9

    # Scales to large sparse substrates without materializing 2**n states.
    ring40 = np.roll(np.eye(40, dtype=int), 1, axis=1)
    sub40 = random_substrate(40, seed=0, cm=ring40)
    assert sub40.size == 40
    assert all(len(sub40.tpm.parents(u)) == 1 for u in range(40))

    with pytest.raises(ValueError, match="n must be"):
        random_substrate(0, seed=0)
    with pytest.raises(ValueError, match="epsilon"):
        random_substrate(2, seed=0, epsilon=0.6)
    with pytest.raises(ValueError, match="cm must have shape"):
        random_substrate(3, seed=0, cm=np.eye(2, dtype=int))


def test_partial_ising_uses_sparse_factored_path_and_matches_dense():
    w4 = np.roll(np.eye(4), 1, axis=1) + np.roll(np.eye(4), -1, axis=1)
    units = [partial(ising.probability, temperature=0.8)] * 4
    sub_partial = build_substrate(units, w4)
    sub_named = build_substrate("ising", w4, temperature=0.8)
    assert np.array_equal(sub_partial.joint_tpm(), sub_named.joint_tpm())
    assert all(len(sub_partial.tpm.parents(u)) == 2 for u in range(4))

    # 14-unit sparse ring stays compact rather than building 2**14 states.
    w14 = np.roll(np.eye(14), 1, axis=1)
    sub14 = build_substrate([partial(ising.probability, temperature=1.0)] * 14, w14)
    assert sub14.size == 14
    assert all(len(sub14.tpm.parents(u)) == 1 for u in range(14))


@pytest.mark.parametrize(
    ("mechanism", "parameters"),
    [
        ("xor_gate", {"inputs": (0, 1)}),
        (
            "modulated_sigmoid",
            {
                "inputs": (0,),
                "input_weights": (1.0,),
                "modulation": {"modulator": (2,), "threshold": 0.5, "determinism": 1.0},
            },
        ),
    ],
)
def test_parameters_for_all_units_equal_parameters_bound_to_each(mechanism, parameters):
    """A unit reads its ``inputs`` and modulators whichever way they are passed,
    also where the weight matrix has no connection from them."""
    function = getattr(mechanisms, mechanism)
    bound = partial(function, **parameters)
    # Every unit reads unit 0 and itself; no other connection is listed.
    weights = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1]])
    expected = np.empty((2, 2, 2, 3))
    for state in np.ndindex(2, 2, 2):
        expected[state] = [bound(unit, weights, state) for unit in range(3)]
    for functions, kwargs in ((bound, {}), (function, parameters)):
        assert np.array_equal(build_tpm(functions, weights, **kwargs), expected)
        with pytest.raises(ValueError, match="under-specified"):
            build_substrate(functions, weights, **kwargs)


def test_a_modulation_that_is_not_a_dict_is_refused():
    parameters = {"input_weights": (1.0,), "modulation": (1, 2)}
    with pytest.raises(TypeError, match="has to be a dict with the keys 'modulator'"):
        build_substrate(["modulated_sigmoid"] * 2, np.ones((2, 2)), **parameters)


def test_unit_function_domain_validation():
    assert type(unit_functions.logical_and_function(0, W3, (0, 1, 1))) is bool
    assert type(unit_functions.logical_or_function(0, W3, (0, 0, 1))) is bool

    with pytest.raises(ValueError, match="temperature"):
        ising.probability(0, W3, (0, 1, 1), temperature=0.0)
    with pytest.raises(ValueError, match="sigma"):
        unit_functions.gauss(1.0, mu=0.0, sigma=0.0)
    with pytest.raises(ValueError, match="negative weighted input"):
        unit_functions.naka_rushton(
            0, np.array([[0.0, 0.0], [-1.0, 0.0]]), (0, 1), exponent=0.5
        )
    with pytest.raises(ValueError, match="denominator"):
        unit_functions.naka_rushton(0, W3, (0, 0, 0), exponent=2.0, threshold=0.0)


@pytest.mark.parametrize(
    "name, options",
    [
        ("naka_rushton", {}),
        ("naka_rushton", {"exponent": 1.5, "threshold": 0.4}),
        ("gaussian", {}),
        ("gaussian", {"mu": 0.7, "sigma": 1.3}),
        ("ising", {}),
        ("ising", {"temperature": 0.6, "field": 0.3}),
    ],
)
def test_graded_functions_of_all_input_states(name, options):
    formula = {
        "naka_rushton": lambda x, exponent=2.0, threshold=1.0: (
            x**exponent / (x**exponent + threshold)
        ),
        "gaussian": lambda x, mu=0.0, sigma=0.5: math.exp(
            -(((x - mu) / sigma) ** 2) / 2
        ),
        "ising": lambda x, temperature=1.0, field=0.0: (
            1 / (1 + math.exp((field - x) / temperature))
        ),
    }[name]
    rng = np.random.default_rng(0)
    weights = rng.random((4, 4)) * (rng.random((4, 4)) < 0.7)
    tpm = np.asarray(build_tpm(name, weights, **options))
    for state in itertools.product((0, 1), repeat=4):
        # The last two functions take an inactive input as -1 instead of 0.
        values = state if name == "naka_rushton" else [2 * s - 1 for s in state]
        for unit in range(4):
            expected = pytest.approx(
                formula(weights[:, unit] @ values, **options), abs=1e-14
            )
            assert tpm[(*state, unit)] == expected
            assert UNIT_FUNCTIONS[name](unit, weights, state, **options) == expected


def test_mechanisms_and_weights_validation_and_vectorized_parity():
    from pyphi.substrate_generator import weights

    with pytest.raises(ValueError, match="exactly 1 input"):
        mechanisms.copy_gate(0, W3, (0, 1, 1), inputs=[1, 2])
    with pytest.raises(ValueError, match="exactly 2 input"):
        mechanisms.xor_gate(0, W3, (0, 1, 1), inputs=[1])
    with pytest.raises(ValueError, match="at least 1 input"):
        mechanisms.democracy(0, W3, (0, 1, 1), inputs=[])
    with pytest.raises(ValueError, match="at least 1 input"):
        mechanisms.majority(0, W3, (0, 1, 1), inputs=[])
    with pytest.raises(ValueError, match="selectivity"):
        mechanisms.mismatch_pattern_detector(
            0, W3, (0, 1, 1), inputs=[1, 2], selectivity=0.0
        )
    with pytest.raises(ValueError, match="selectivity"):
        mechanisms.stabilized_sigmoid(
            0,
            W3,
            (0, 1, 1),
            inputs=[1],
            input_weights=[1.0],
            determinism=5.0,
            threshold=0.0,
            modulation={"modulator": [2], "selectivity": -1.0},
        )
    with pytest.raises(ValueError, match="bias_factor"):
        mechanisms.biased_sigmoid(
            0, W3, (0, 1, 1), inputs=[1, 2], input_weights=[1.0, 0.5]
        )

    w = np.arange(16, dtype=float).reshape(4, 4)
    ind = np.array([0, 0, 1, 1])
    pot = weights.potentiate_laterals(w, ind, amount=2.5)
    expected_pot = w.copy()
    for i in range(4):
        for j in range(4):
            if ind[i] != ind[j]:
                expected_pot[i, j] += 2.5
    assert np.array_equal(pot, expected_pot)
    hom, het = weights.separate_weights(w, ind)
    assert np.array_equal(hom + het, w)
    assert np.all(hom[:2, 2:] == 0.0) and np.all(het[:2, :2] == 0.0)

    with pytest.raises(ValueError, match="size"):
        weights.nearest_neighbor(0, 1.0)
    with pytest.raises(ValueError, match="size must be"):
        weights.copy_loop(0)
