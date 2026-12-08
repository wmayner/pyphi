"""Tests for PerceptualSystem (the environment->system layer)."""

import itertools
import math

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import utils
from pyphi.conf import presets
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import PerceptualSystem
from pyphi.substrate import Substrate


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
        result = system.exact_matching(
            world, tau=2, tau_clamp=2, k=3, subsequence_max=True
        )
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
    analysis = MatchingAnalysis(perceptions=perceptions, world_distribution=world)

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
    labels = substrate.node_labels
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
