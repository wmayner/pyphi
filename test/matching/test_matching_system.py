"""Tests for PerceptualSystem (the environment->system layer)."""

import numpy as np
import pytest

from pyphi import examples
from pyphi import utils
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


def test_perceptual_system_rejects_kary_substrate():
    f0 = np.full((3, 2, 3), 1 / 3)
    f1 = np.full((3, 2, 2), 1 / 2)
    substrate = Substrate(
        marginals=[f0, f1],
        state_space=((0, 1, 2), (0, 1)),
        cm=np.ones((2, 2)),
    )
    with pytest.raises(ValueError, match="binary"):
        PerceptualSystem(substrate, system_indices=(1,), sensory_indices=(0,))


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
