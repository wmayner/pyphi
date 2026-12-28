"""Tests for PerceptualSystem (the environment->system layer)."""

import itertools
import math

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import matching
from pyphi import utils
from pyphi.conf import presets
from pyphi.exceptions import StateUnreachableError
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import PerceptualSystem
from pyphi.substrate import Substrate
from pyphi.substrate_generator import create_substrate
from test.conftest import skip_if_no_emd_backend


@pytest.fixture(scope="module")
def perceptual_system():
    return PerceptualSystem(
        examples.basic_substrate(), system_indices=(1, 2), sensory_indices=(0,)
    )


def test_environment_indices(perceptual_system):
    assert perceptual_system.environment_indices == (0,)


def test_rejects_overlapping_partition():
    with pytest.raises(ValueError, match="disjoint"):
        PerceptualSystem(
            examples.basic_substrate(), system_indices=(0, 1), sensory_indices=(1,)
        )


def test_rejects_sensory_in_system():
    with pytest.raises(ValueError):
        PerceptualSystem(
            examples.basic_substrate(), system_indices=(0, 1, 2), sensory_indices=(0,)
        )


def test_triggered_tpm_delegates(perceptual_system):
    ttpm = perceptual_system.triggered_tpm(tau=2, tau_clamp=1)
    assert ttpm.array.shape == (2, 2, 2)


def test_triggered_states_mapping(perceptual_system):
    states = perceptual_system.triggered_states(tau=2, tau_clamp=1)
    assert set(states) == set(utils.all_states(1))
    for response in states.values():
        assert len(response) == 2


def test_triggered_state_single(perceptual_system):
    response = perceptual_system.triggered_state((1,), tau=2, tau_clamp=1)
    assert response == perceptual_system.triggered_states(tau=2, tau_clamp=1)[(1,)]


def test_invalid_tau_raises(perceptual_system):
    with pytest.raises(ValueError):
        perceptual_system.triggered_tpm(tau=1, tau_clamp=2)


def _kary_substrate():
    """A ternary sensory unit, and a ternary and a binary system unit."""
    rng = np.random.default_rng(1)
    sizes = (3, 3, 2)
    factors = []
    for size in sizes:
        factor = rng.random((*sizes, size)) ** 3
        factors.append(factor / factor.sum(axis=-1, keepdims=True))
    factors[0] = np.full((*sizes, 3), 1 / 3)
    return Substrate(marginals=factors)


def test_perceptual_system_accepts_kary_substrate():
    system = PerceptualSystem(
        _kary_substrate(), system_indices=(1, 2), sensory_indices=(0,)
    )
    ttpm = system.triggered_tpm(tau=2, tau_clamp=2)
    assert ttpm.array.shape == (3, 3, 2)
    states = system.triggered_states(tau=2, tau_clamp=2)
    assert list(states) == [(0,), (1,), (2,)]
    for stimulus, response in states.items():
        assert response == ttpm.argmax_state(stimulus)
        assert 0 <= response[0] < 3
        assert 0 <= response[1] < 2
        assert system.triggered_state(stimulus, tau=2, tau_clamp=2) == response


def test_kary_perceptions_and_exact_matching():
    """Perception, differentiation and matching on non-binary units."""
    system = PerceptualSystem(
        _kary_substrate(), system_indices=(1, 2), sensory_indices=(0,)
    )
    world = {(0,): 0.6, (1,): 0.3, (2,): 0.1}
    with pyphi.config.override(**presets.iit4_2026):
        perceptions = system.perceptions(tau=2, tau_clamp=2)
    analysis = MatchingAnalysis(perceptions, world)
    result = analysis.exact_matching(k=3, subsequence_max=True)
    assert list(perceptions) == [(0,), (1,), (2,)]
    states = system.triggered_states(tau=2, tau_clamp=2)
    for stimulus, perception in perceptions.items():
        assert tuple(perception.ces.sia.current_state) == states[stimulus]
        assert sum(len(d.mechanism) for d in perception.ces.distinctions) > 0
        for coefficient in perception.triggering_coefficients.values():
            assert 0.0 <= coefficient.value <= 1.0
        enumerated = math.fsum(
            [perception.distinction_perception(d) for d in perception.ces.distinctions]
            + [perception.relation_perception(r) for r in perception._relations]
        )
        assert perception.richness == pytest.approx(enumerated, rel=1e-14)

    # Matching against enumeration of every sequence of three stimuli.
    def expectation(distribution, length):
        return math.fsum(
            math.prod(distribution[s] for s in sequence)
            * Differentiation(
                tuple(perceptions[s] for s in sorted(set(sequence)))
            ).perceptual_differentiation
            for sequence in itertools.product(perceptions, repeat=length)
        )

    gaps = {
        length: expectation(world, length)
        - expectation(analysis.noise_distribution, length)
        for length in (2, 3)
    }
    assert result.gap_by_length == pytest.approx(gaps, abs=1e-13)
    assert result.value == max(result.gap_by_length.values())
    sampled = analysis.matching(seed=5, n_trials=2000, k=3)
    assert abs(sampled.value - gaps[3]) < 3 * sampled.standard_error


def test_perceptual_system_rejects_unsorted_indices():
    substrate = examples.basic_substrate()
    with pytest.raises(ValueError, match="system_indices"):
        PerceptualSystem(substrate, system_indices=(2, 1), sensory_indices=(0,))
    with pytest.raises(ValueError, match="sensory_indices"):
        PerceptualSystem(substrate, system_indices=(2,), sensory_indices=(1, 0))


def _hidden_input_substrate():
    """Unit 0 sensory, unit 1 system, unit 2 an environment unit read by 1."""
    sbn = np.zeros((2, 2, 2, 3))
    for state in utils.all_states(3):
        sbn[(*state, 1)] = float(state[0] or state[2])
    return Substrate(sbn)


def test_rejects_interface_missing_an_input_to_the_system():
    substrate = _hidden_input_substrate()
    labels = substrate.unit_labels
    with pytest.raises(ValueError, match="sensory interface") as excinfo:
        PerceptualSystem(substrate, system_indices=(1,), sensory_indices=(0,))
    assert f"{labels[2]} -> {labels[1]}" in str(excinfo.value)


def test_accepts_interface_holding_every_input_to_the_system():
    system = PerceptualSystem(
        _hidden_input_substrate(), system_indices=(1,), sensory_indices=(0, 2)
    )
    assert system.triggered_state((0, 1), tau=1, tau_clamp=1) == (1,)
    assert system.triggered_state((0, 0), tau=1, tau_clamp=1) == (0,)


def test_interface_check_follows_the_tpm_not_the_declared_connectivity():
    # A substrate built without a connectivity matrix declares every
    # connection; only those the TPM uses constrain the interface.
    sbn = np.zeros((2, 2, 2, 3))
    for state in utils.all_states(3):
        sbn[(*state, 1)] = float(state[0])
    substrate = Substrate(sbn)
    assert substrate.cm[2, 1] == 1
    PerceptualSystem(substrate, system_indices=(1,), sensory_indices=(0,))


# --- Tied responses -----------------------------------------------------------


@pytest.mark.parametrize(("tau", "tied"), [(1, 1), (2, 0)])
def test_the_cards_show_tied_responses(tau, tied):
    """B reads only A, so after one update B doesn't depend on the stimulus yet."""
    system = PerceptualSystem(
        _fed_back_pair({"mechanism": _always(0.5), "inputs": ()}),
        system_indices=("A", "B"),
        sensory_indices=("X",),
    )
    with pyphi.config.override(**presets.iit4_2026):
        perceptions = system.perceptions(tau=tau, tau_clamp=tau, parallel=False)
    analysis = MatchingAnalysis(perceptions, {(0,): 0.5, (1,): 0.5})
    for stimulus, perception in perceptions.items():
        assert len(perception.triggered_tpm.argmax_states(stimulus)) == tied + 1
        assert ("Tied responses" in str(perception)) == bool(tied)
    assert ("Stimuli with tied responses" in str(analysis)) == bool(tied)


# --- Stimuli that the environment would not produce by itself -----------------


def _always(probability):
    """A mechanism that ignores all units."""

    def mechanism(element, weights, state, *, inputs):
        return probability

    return mechanism


def _fed_back_pair(*environment):
    """A system whose unit A reads B and the first unit of the environment.

    B reads A. The environment comes first in the substrate.
    """
    first = len(environment)
    noisy = {"input_weights": (1.0, 1.0), "determinism": 2.0}
    copy = {"input_weights": (1.0,), "determinism": 2.0}
    labels = [*"XYZ"[:first], "A", "B"]
    return create_substrate(
        [
            *environment,
            {"mechanism": "sigmoid", "inputs": (0, first + 1), "params": noisy},
            {"mechanism": "sigmoid", "inputs": (first,), "params": copy},
        ],
        unit_labels=labels,
    )


@pytest.mark.parametrize(
    ("environment", "sensory", "stimulus", "named"),
    [
        # X is always OFF, so it never shows the stimulus (1,).
        ([{"mechanism": _always(0.0), "inputs": ()}], ("X",), (1,), "of X:"),
        # Y isn't a sensory unit. It is always ON, but unfolded in state 0.
        (
            [
                {"mechanism": _always(0.5), "inputs": ()},
                {"mechanism": _always(1.0), "inputs": ()},
            ],
            ("X",),
            (0,),
            "of Y:",
        ),
        # X and Y both copy X, so they are never in different states.
        (
            [
                {"mechanism": "copy", "inputs": (0,)},
                {"mechanism": "copy", "inputs": (0,)},
            ],
            ("X", "Y"),
            (1, 0),
            "of X, Y:",
        ),
    ],
    ids=["sensory unit", "other unit", "two sensory units"],
)
def test_the_error_for_an_impossible_stimulus_names_the_units(
    environment, sensory, stimulus, named
):
    """Eq. 4 of IIT 4.0 infers the background's past from its present state."""
    system = PerceptualSystem(
        _fed_back_pair(*environment),
        system_indices=("A", "B"),
        sensory_indices=sensory,
    )
    with pytest.raises(StateUnreachableError) as caught:
        system.perceptions(tau=2, tau_clamp=2, formalism="IIT_4_0_2026", parallel=False)
    message = str(caught.value)
    assert f"stimulus {stimulus}" in message
    assert named in message


@pytest.mark.parametrize(
    "settings",
    [
        {**presets.iit4_2026, "background_conditioning": "CONDITION_CURRENT_STATE"},
        pytest.param(presets.iit3, marks=skip_if_no_emd_backend),
    ],
    ids=["IIT 4.0 with the background held", "IIT 3.0"],
)
def test_rules_of_the_environment_do_not_matter_if_it_is_held(settings):
    """The rules of X and Y may even exclude the states in which they are held."""

    def unfold(probability_of_x, probability_of_y):
        system = PerceptualSystem(
            _fed_back_pair(
                {"mechanism": _always(probability_of_x), "inputs": ()},
                {"mechanism": _always(probability_of_y), "inputs": ()},
            ),
            system_indices=("A", "B"),
            sensory_indices=("X",),
        )
        return system.perceptions(tau=2, tau_clamp=2, parallel=False)[(1,)].ces

    with pyphi.config.override(**settings, progress_bars=False):
        coins = unfold(0.5, 0.5)
        # X is held ON, and Y is put in state 0.
        excluded = unfold(0.0, 1.0)
    assert excluded.sia.phi == coins.sia.phi > 0
    assert [d.phi for d in excluded.distinctions] == [d.phi for d in coins.distinctions]
    assert len(coins.distinctions) == 2


def test_a_response_that_the_stimulus_excludes_has_no_causes():
    """A copies X. When the clamp ends early, A can be OFF although X is held ON."""
    system = PerceptualSystem(
        create_substrate(
            [
                {"mechanism": _always(0.5), "inputs": ()},
                {"mechanism": "copy", "inputs": (0,)},
                {"mechanism": "copy", "inputs": (1,)},
            ],
            unit_labels=("X", "A", "B"),
        ),
        system_indices=("A", "B"),
        sensory_indices=("X",),
    )
    assert system.triggered_state((1,), tau=2, tau_clamp=1) == (0, 1)
    settings = {
        **presets.iit4_2026,
        "background_conditioning": "CONDITION_CURRENT_STATE",
    }
    with (
        pyphi.config.override(**settings),
        pytest.raises(StateUnreachableError, match="tau_clamp"),
    ):
        system.perceptions(tau=2, tau_clamp=1, parallel=False)


def test_matching_accepts_unit_labels():
    sub = examples.basic_substrate()
    ps_idx = matching.PerceptualSystem(sub, system_indices=(0, 1), sensory_indices=(2,))
    ps_lbl = matching.PerceptualSystem(
        sub, system_indices=("A", "B"), sensory_indices=("C",)
    )
    assert ps_lbl == ps_idx
    ttpm_idx = matching.build_triggered_tpm(
        sub, sensory_indices=(2,), system_indices=(0, 1), tau=1, tau_clamp=1
    )
    ttpm_lbl = matching.build_triggered_tpm(
        sub, sensory_indices=("C",), system_indices=("A", "B"), tau=1, tau_clamp=1
    )
    assert np.allclose(ttpm_lbl.array, ttpm_idx.array)
    assert ttpm_lbl.conditional_probability(("A",), (1,), (0,)) == pytest.approx(
        ttpm_idx.conditional_probability((0,), (1,), (0,))
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        matching.PerceptualSystem(sub, system_indices=("B", "A"), sensory_indices=("C",))


def test_matching_index_arguments_are_keyword_only():
    substrate = examples.basic_substrate()
    with pytest.raises(TypeError):
        PerceptualSystem(substrate, (1,), (0,))
    with pytest.raises(TypeError):
        matching.build_triggered_tpm(substrate, (0,), (1,), tau=1, tau_clamp=1)
    with pytest.raises(TypeError):
        matching.TriggeredTPM(np.ones((2, 2)), (0,), (1,), substrate.unit_labels)
