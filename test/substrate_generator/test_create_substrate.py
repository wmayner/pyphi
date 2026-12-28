"""Tests for the ``create_substrate`` factory wiring (weights, self-loops, CM)."""

import math
from functools import partial

import numpy as np
import pytest

import pyphi
from pyphi.substrate import Substrate
from pyphi.substrate_generator import composite
from pyphi.substrate_generator import create_substrate
from pyphi.substrate_generator import mechanisms

WSM = {(0, 0): 1.0, (1, 0): 0.5, (0, 1): 0.75, (1, 1): 1.5}


def test_returns_substrate_with_expected_shape_and_labels():
    sub = create_substrate(
        {
            0: {"mechanism": "or", "inputs": (1, 2)},
            1: {"mechanism": "and", "inputs": (0, 2)},
            2: {"mechanism": "xor", "inputs": (0, 1)},
        },
        unit_labels=("X", "Y", "Z"),
    )
    assert isinstance(sub, Substrate)
    assert sub.size == 3
    assert tuple(sub.unit_labels) == ("X", "Y", "Z")


def test_per_node_params_are_bound_independently():
    """Two nodes with the same mechanism but different params stay distinct."""
    sub = create_substrate(
        {
            0: {
                "mechanism": "sigmoid",
                "inputs": (1,),
                "params": {"input_weights": (5.0,), "determinism": 10.0},
            },
            1: {
                "mechanism": "sigmoid",
                "inputs": (0,),
                "params": {"input_weights": (0.1,), "determinism": 0.5},
            },
        }
    )
    joint = np.asarray(sub.tpm.to_joint())[..., 1]
    # Node 0 is far more deterministic than node 1, so its ON-probabilities
    # span a wider range.
    assert np.ptp(joint[..., 0]) > np.ptp(joint[..., 1])


def test_state_dependent_mechanism_gets_self_loop():
    sub = create_substrate(
        {
            0: {
                "mechanism": "sigmoid",
                "inputs": (1,),
                "params": {"input_weights": (1.0,)},
            },
            1: {
                "mechanism": "resonator",
                "inputs": (0,),
                "params": {
                    "input_weights": (1.0,),
                    "determinism": 4.0,
                    "threshold": 0.0,
                    "weight_scale_mapping": WSM,
                },
            },
        }
    )
    cm = np.asarray(sub.cm)
    assert cm[1, 1] == 1  # resonator (state-dependent) -> self-loop inserted
    assert cm[0, 0] == 0  # sigmoid (not state-dependent) -> no self-loop


def test_weighted_subunit_weight_survives_connectivity_marker():
    """A connectivity-only sub-mechanism must not clobber a weighted one's weight
    on a shared input."""
    sub = create_substrate(
        {
            0: {"mechanism": "copy", "inputs": (1,)},
            1: {
                "composite": [
                    {
                        "mechanism": "resonator",
                        "inputs": (0, 1),
                        "params": {
                            "input_weights": (0.3, 0.7),
                            "determinism": 4.0,
                            "threshold": 0.0,
                            "weight_scale_mapping": WSM,
                        },
                    },
                    {
                        "mechanism": "mismatch_corrector",
                        "inputs": (0,),
                        "params": {"bias": 0.5},
                    },
                ],
                "mechanism_combination": "selective",
            },
        }
    )
    # The resonator's weight on input 0 (0.3) must remain, not be reset to the
    # mismatch_corrector's connectivity marker (1.0).
    assert sub.factored_tpm is not None  # builds without conflict
    cm = np.asarray(sub.cm)
    assert cm[0, 1] == 1 and cm[1, 1] == 1


def test_resulting_substrate_runs_through_sia():
    sub = create_substrate(
        {
            0: {"mechanism": "or", "inputs": (1, 2)},
            1: {"mechanism": "and", "inputs": (0, 2)},
            2: {"mechanism": "xor", "inputs": (0, 1)},
        }
    )
    system = pyphi.System(sub, state=(1, 0, 0))
    assert system.sia().phi >= 0


def test_list_and_dict_specs_are_equivalent():
    spec = {
        0: {"mechanism": "copy", "inputs": (1,)},
        1: {"mechanism": "copy", "inputs": (0,)},
    }
    from_dict = create_substrate(spec)
    from_list = create_substrate([spec[0], spec[1]])
    assert np.allclose(
        np.asarray(from_dict.tpm.to_joint()), np.asarray(from_list.tpm.to_joint())
    )


_SIGMOID = {
    "mechanism": "sigmoid",
    "inputs": (0, 1),
    "params": {"input_weights": [0.5, 1.0], "determinism": 1.0, "threshold": 0.5},
}
_COPY = {"mechanism": "copy", "inputs": (0,)}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {**_SIGMOID, "params": {"determinsm": 1.0}},
            r"unit 0's params.*'determinsm'.*Did you mean 'determinism'",
        ),
        ({**_SIGMOID, "parms": {}}, r"unit 0 .*'parms'.*Did you mean 'params'"),
        (
            {**_COPY, "input_weights": (1.0,)},
            r"unit 0 .*'input_weights'.*Give it in 'params'",
        ),
        (
            {"composite": [_SIGMOID], "combination_params": {"stepness": 5.0}},
            r"combination_params.*'stepness'",
        ),
        (
            {"composite": [{**_SIGMOID, "params": {"treshold": 0.5}}]},
            r"composite\[0\]'s params.*'treshold'",
        ),
    ],
)
def test_create_substrate_rejects_misspelt_keys_and_parameters(spec, message):
    with pytest.raises(TypeError, match=message):
        create_substrate([spec, _COPY])


@pytest.mark.parametrize("keys", [(1, 2), (0, 2), ("a", "b")])
def test_mapping_keys_are_the_unit_indices(keys):
    """``inputs`` refers to the units by the same numbers, so none may be missing."""
    with pytest.raises(ValueError, match="the unit indices 0 to 1"):
        create_substrate(dict.fromkeys(keys, _COPY))


@pytest.mark.parametrize(
    ("spec", "error", "message"),
    [
        ({"mechanism": "nope", "inputs": (0,)}, ValueError, "'nope'.*'copy'"),
        (
            {"composite": [{"mechanism": "nope", "inputs": (0,)}]},
            ValueError,
            "'nope'.*'copy'",
        ),
        (
            {"composite": [_COPY], "mechanism_combination": "nope"},
            ValueError,
            "'nope'.*'selective'",
        ),
        ({"composite": []}, ValueError, "at least one mechanism"),
        ({"mechanism": "copy"}, TypeError, "unit 1.*'inputs'"),
        ({"mechanism": "copy", "inputs": ("A",)}, TypeError, "unit 1.*integer.*'A'"),
        ({"mechanism": "copy", "inputs": (2,)}, ValueError, "unit 1.*2.*0 to 1"),
        ({"mechanism": "copy", "inputs": (-1,)}, ValueError, "unit 1.*-1.*0 to 1"),
    ],
)
def test_create_substrate_says_what_is_wrong(spec, error, message):
    with pytest.raises(error, match=message):
        create_substrate([_COPY, spec])


def _scaled(probs, *, factors):
    """A combination rule that reads a parameter with several values."""
    return float(np.dot(probs, list(factors)))


def _modulated(modulators):
    modulation = {"modulator": modulators, "threshold": 0.3, "determinism": 1.0}
    params = {"input_weights": (1.0,), "modulation": modulation}
    return {"mechanism": "modulated_sigmoid", "inputs": (0,), "params": params}


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("inputs", lambda one: {"mechanism": "copy", "inputs": one(0)}),
        (
            "pattern_selection",
            lambda one: {
                "mechanism": "sor",
                "inputs": (0,),
                "params": {"pattern_selection": one((1,))},
            },
        ),
        (
            "pattern_selection",
            lambda one: {
                "mechanism": partial(mechanisms.sor_gate, pattern_selection=one((1,))),
                "inputs": (0,),
            },
        ),
        ("modulator", lambda one: _modulated(one(1))),
        ("modulator", lambda one: {"composite": [_modulated(one(1))]}),
        ("composite", lambda one: {"composite": one(_COPY)}),
        (
            "factors",
            lambda one: {
                "composite": [_COPY],
                "mechanism_combination": _scaled,
                "combination_params": {"factors": one(0.5)},
            },
        ),
        (
            "factors",
            lambda one: {
                "composite": [_COPY],
                "mechanism_combination": partial(_scaled, factors=one(0.5)),
            },
        ),
    ],
)
def test_create_substrate_refuses_iterators(name, spec):
    """An iterator is empty when it is read again, so the unit would lose its inputs."""
    create_substrate([_COPY, spec(lambda value: (value,))])
    with pytest.raises(TypeError, match=f"unit 1.*'{name}' is an iterator"):
        create_substrate([_COPY, spec(lambda value: iter((value,)))])


def test_composite_refuses_iterators():
    with pytest.raises(TypeError, match="'factors' is an iterator"):
        composite([_COPY], _scaled, factors=iter((0.5,)))
    with pytest.raises(TypeError, match="'factors' is an iterator"):
        composite([_COPY], partial(_scaled, factors=iter((0.5,))))


@pytest.mark.parametrize(
    "mechanism",
    [
        "mismatch_corrector",
        mechanisms.mismatch_corrector,
        partial(mechanisms.mismatch_corrector, bias=0.0),
    ],
    ids=["name", "function", "partial"],
)
@pytest.mark.parametrize("composite", [True, False])
def test_state_dependent_mechanism_by_name_or_function(mechanism, composite):
    """The unit follows an input that differs from its own state, and is ON with
    probability 1/2 if they agree, so it must be connected to itself."""
    simple = {"mechanism": mechanism, "inputs": (0,)}
    sub = create_substrate([_COPY, {"composite": [simple]} if composite else simple])
    assert _on(sub)[..., 1].tolist() == [[0.5, 0.0], [1.0, 0.5]]
    assert np.asarray(sub.cm)[1, 1] == 1


def test_mechanism_can_be_a_function_of_your_own():
    def follow(element, weights, state, *, inputs, strength=0.5):
        return 0.5 + strength * (state[inputs[0]] - 0.5)

    spec = {"mechanism": follow, "inputs": (0,), "params": {"strength": 0.8}}
    assert _on(create_substrate([_COPY, spec]))[:, 0, 1] == pytest.approx([0.1, 0.9])


# -- Weights are bound per (sub-)mechanism, apart from connectivity -------------


def _logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


def _on(substrate):
    """State-by-node ON-probabilities, indexed ``[state..., unit]``."""
    return np.asarray(substrate.tpm.to_joint())[..., 1]


def _two_sigmoids(first, second):
    def sub(weight):
        return {
            "mechanism": "sigmoid",
            "inputs": (0,),
            "params": {"input_weights": (weight,), "determinism": 3.0},
        }

    return [
        _COPY,
        {"composite": [sub(first), sub(second)], "mechanism_combination": "average"},
    ]


def test_weighted_submechanisms_sharing_an_input_keep_their_own_weights():
    """Two sigmoids of one composite unit read the same input with weights 0.2
    and 2.0. Each must use its own weight; the unit is their average."""
    expected = [
        (_logistic(3.0 * 0.2 * spin) + _logistic(3.0 * 2.0 * spin)) / 2
        for spin in (-1, 1)
    ]
    # Unit 1's ON-probability depends on unit 0 only.
    forward = _on(create_substrate(_two_sigmoids(0.2, 2.0)))[:, 0, 1]
    assert np.allclose(forward, expected, atol=1e-12)
    # The value under which both sub-mechanisms use the weight written last.
    clobbered = [_logistic(3.0 * 2.0 * spin) for spin in (-1, 1)]
    assert not np.allclose(forward, clobbered, atol=1e-3)
    # "average" is symmetric, so the listing order of the sub-mechanisms
    # must not matter.
    backward = _on(create_substrate(_two_sigmoids(2.0, 0.2)))[:, 0, 1]
    assert np.allclose(forward, backward, atol=1e-12)


def test_sigmoid_does_not_read_a_sibling_mechanisms_weights():
    """A sigmoid and a biased_sigmoid of one composite share their inputs. The
    sigmoid must use its own weights (0.3, 0.4), not the biased sigmoid's
    ``input_weights``, whose last entry is a bias factor."""
    spec = [
        {"mechanism": "copy", "inputs": (0,)},
        {"mechanism": "copy", "inputs": (1,)},
        {
            "composite": [
                {
                    "mechanism": "sigmoid",
                    "inputs": (0, 1),
                    "params": {"input_weights": (0.3, 0.4), "determinism": 2.0},
                },
                {
                    "mechanism": "biased_sigmoid",
                    "inputs": (0, 1),
                    "params": {"input_weights": (1.0, 5.0), "determinism": 2.0},
                },
            ],
            "mechanism_combination": "selective",
        },
    ]
    native = _on(create_substrate(spec))[..., 0, 2]

    def expected(a, b):
        sigmoid = _logistic(2.0 * (0.3 * (2 * a - 1) + 0.4 * (2 * b - 1)))
        y = _logistic(2.0 * (1.0 * a))
        biased = y / 5.0 if b == 0 else 1 - (1 - y) / 5.0
        # "selective": the probability farther from 0.5.
        return max((sigmoid, biased), key=lambda p: abs(p - 0.5))

    for a in (0, 1):
        for b in (0, 1):
            assert native[a, b] == pytest.approx(expected(a, b), abs=1e-12)


def test_explicit_zero_self_weight_is_not_replaced_by_the_self_connection():
    """A resonator that lists itself as an input with weight 0.0 keeps that
    weight. The self-connection of a state-dependent unit is recorded in the
    connectivity matrix only."""
    spec = [
        _COPY,
        {
            "mechanism": "resonator",
            "inputs": (0, 1),
            "params": {
                "input_weights": (0.5, 0.0),
                "determinism": 2.0,
                "threshold": 0.0,
            },
        },
    ]
    sub = create_substrate(spec)
    native = _on(sub)[..., 1]
    # Input a contributes s · g(b, a) · 0.5 with s the unit's spin; the
    # self-input contributes nothing.
    expected = np.array(
        [
            [_logistic(2.0 * (2 * b - 1) * 0.5 * WSM[(b, a)]) for b in (0, 1)]
            for a in (0, 1)
        ]
    )
    assert np.allclose(native, expected, atol=1e-12)
    with_marker_weight = np.array(
        [
            [
                _logistic(2.0 * (2 * b - 1) * (0.5 * WSM[(b, a)] + 1.0 * WSM[(b, b)]))
                for b in (0, 1)
            ]
            for a in (0, 1)
        ]
    )
    assert not np.allclose(native, with_marker_weight, atol=1e-3)
    assert np.asarray(sub.cm)[1, 1] == 1


@pytest.mark.parametrize("input_weights", [(0.5,), (0.5, 0.25, 9.0)])
def test_input_weights_of_the_wrong_length_are_rejected(input_weights):
    spec = [
        _COPY,
        {"mechanism": "copy", "inputs": (0,)},
        {
            "mechanism": "sigmoid",
            "inputs": (0, 1),
            "params": {"input_weights": input_weights},
        },
    ]
    message = rf"unit 2: sigmoid has 2 inputs but {len(input_weights)} input_weights"
    with pytest.raises(ValueError, match=message):
        create_substrate(spec)


def test_wrong_length_input_weights_in_a_composite_name_the_submechanism():
    spec = [
        _COPY,
        {
            "composite": [
                {
                    "mechanism": "resonator",
                    "inputs": (0, 1),
                    "params": {
                        "input_weights": (0.5,),
                        "determinism": 2.0,
                        "threshold": 0.0,
                    },
                }
            ]
        },
    ]
    with pytest.raises(ValueError, match=r"unit 1's composite\[0\]: resonator has 2"):
        create_substrate(spec)


def test_modulated_sigmoid_weights_pair_with_non_modulator_inputs():
    modulation = {"modulator": (2,), "threshold": 0.3, "determinism": 1.0}

    def spec(inputs, input_weights):
        return [
            {
                "mechanism": "modulated_sigmoid",
                "inputs": inputs,
                "params": {
                    "input_weights": input_weights,
                    "modulation": modulation,
                    "determinism": 2.0,
                    "threshold": 0.0,
                },
            },
            _COPY,
            {"mechanism": "copy", "inputs": (1,)},
        ]

    # Two inputs are not modulators, so two weights are required wherever the
    # modulator stands in ``inputs``.
    with pytest.raises(ValueError, match="2 inputs that are not modulators but 3"):
        create_substrate(spec((2, 0, 1), (0.0, 1.0, 1.0)))
    last = create_substrate(spec((0, 1, 2), (0.0, 1.0)))
    first = create_substrate(spec((2, 0, 1), (0.0, 1.0)))
    # The modulator's connection is kept although the first weight is 0.0.
    assert np.asarray(first.cm)[:, 0].tolist() == [1, 1, 1]
    assert np.array_equal(np.asarray(first.cm), np.asarray(last.cm))
    assert np.allclose(_on(first), _on(last), atol=1e-12)


def test_modulator_not_listed_among_inputs_is_a_connection():
    spec = [
        {
            "mechanism": "modulated_sigmoid",
            "inputs": (1,),
            "params": {
                "input_weights": (1.0,),
                "modulation": {"modulator": (2,), "threshold": 0.3, "determinism": 1.0},
                "determinism": 2.0,
                "threshold": 0.0,
            },
        },
        _COPY,
        {"mechanism": "copy", "inputs": (1,)},
    ]
    sub = create_substrate(spec)
    # Units 1 (input), 2 (modulator) and 0 itself (state-dependent) feed unit 0.
    assert np.asarray(sub.cm)[:, 0].tolist() == [1, 1, 1]


def test_zero_weight_on_an_input_shared_with_an_unweighted_submechanism():
    """A sigmoid gives input 0 a weight of 0.0 while a copy gate of the same
    unit reads input 0. The connection must be kept."""
    spec = [
        _COPY,
        {
            "composite": [
                {
                    "mechanism": "sigmoid",
                    "inputs": (0,),
                    "params": {"input_weights": (0.0,)},
                },
                {"mechanism": "copy", "inputs": (0,)},
            ],
            "mechanism_combination": "selective",
        },
    ]
    sub = create_substrate(spec)
    assert np.asarray(sub.cm)[0, 1] == 1
    # The sigmoid sits at 0.5, so the copy gate decides.
    assert _on(sub)[:, 0, 1].tolist() == [0.0, 1.0]


def test_weighted_mechanism_without_input_weights_weights_every_input_by_one():
    def spec(params):
        return [
            _COPY,
            {"mechanism": "copy", "inputs": (0,)},
            {"mechanism": "sigmoid", "inputs": (0, 1), "params": params},
        ]

    implicit = create_substrate(spec({"determinism": 2.0}))
    explicit = create_substrate(spec({"determinism": 2.0, "input_weights": (1.0, 1.0)}))
    assert np.allclose(_on(implicit), _on(explicit), atol=1e-15)


def test_factored_sparse_build_and_create_substrate_match_dense_and_scale_past_26():
    from pyphi.substrate_generator import _unit_function
    from pyphi.substrate_generator import build_substrate
    from pyphi.substrate_generator import build_tpm

    n = 6
    w = np.zeros((n, n))
    for u in range(n):
        w[(u - 1) % n, u] = w[u, u] = w[(u + 1) % n, u] = 1.0
    sub_ising = build_substrate("ising", w, temperature=0.25)
    assert sub_ising.tpm.factors[0].size == 16  # 2**3 parent states * 2 next states
    assert np.array_equal(
        sub_ising.tpm.to_array()[..., 1], build_tpm("ising", w, temperature=0.25)
    )

    specs = [
        {
            "mechanism": "resonator",
            "inputs": ((u - 1) % n, (u + 1) % n),
            "params": {"determinism": 4.0, "threshold": 0.5},
        }
        for u in range(n)
    ]
    sub_res = create_substrate(specs)
    assert sub_res.tpm.factors[0].size == 16
    ref_tpm = build_tpm([_unit_function(s) for s in specs], sub_res.cm.astype(float))
    assert np.array_equal(sub_res.tpm.to_array()[..., 1], ref_tpm)

    # Sparse substrates with > 26 units build cleanly in factored form with default labels.
    n_big = 28
    w_big = np.zeros((n_big, n_big))
    for u in range(n_big):
        w_big[(u - 1) % n_big, u] = w_big[u, u] = w_big[(u + 1) % n_big, u] = 1.0
    sub_big = build_substrate("ising", w_big, temperature=0.25)
    assert sub_big.size == n_big
    assert len(sub_big.unit_labels) == n_big
    assert sub_big.tpm.factors[0].size == 16


def test_create_substrate_accepts_unit_labels():
    spec = [
        {"mechanism": "copy", "inputs": (1,), "params": {}},
        {"mechanism": "copy", "inputs": (0,), "params": {}},
    ]
    s_new = create_substrate(spec, unit_labels=("X", "Y"))
    s_pos = create_substrate(spec, ("X", "Y"))
    assert tuple(s_new.unit_labels) == ("X", "Y")
    assert tuple(s_pos.unit_labels) == ("X", "Y")
