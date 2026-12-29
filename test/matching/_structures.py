"""Seeded substrates and triggered structures shared by the matching tests."""

import itertools

import numpy as np

import pyphi
from pyphi.conf import presets
from pyphi.matching import PerceptualSystem
from pyphi.matching.perception import Perception
from pyphi.models.ces import CauseEffectStructure
from pyphi.relations import relations as compute_relations


def hierarchy_substrate(seed, *, n_sensory=2, n_system=3, gain=2.0, drive=2.5):
    """Sensory fair coins that drive a recurrently coupled stochastic system.

    Sensory unit ``k`` drives system unit ``k`` (modulo the system size); the
    system units are coupled all-to-all with seeded Gaussian weights.

    Returns ``(substrate, sensory_indices, system_indices)``.
    """
    rng = np.random.default_rng(seed)
    n = n_sensory + n_system
    sensory = tuple(range(n_sensory))
    system = tuple(range(n_sensory, n))
    weights = np.zeros((n, n))
    for i in system:
        for j in system:
            weights[i, j] = rng.normal(0.0, 1.0)
    for k, s in enumerate(sensory):
        weights[s, system[k % n_system]] = drive
    bias = rng.normal(0.0, 0.3, size=n)
    tpm = np.zeros((2,) * n + (n,))
    for state in itertools.product((0, 1), repeat=n):
        spins = np.array(state) * 2 - 1
        for j in range(n):
            tpm[(*state, j)] = (
                0.5
                if j in sensory
                else 1.0 / (1.0 + np.exp(-gain * (spins @ weights[:, j] + bias[j])))
            )
    substrate = pyphi.Substrate(tpm, cm=(weights != 0).astype(int))
    return substrate, sensory, system


def full_state(n, sensory, system, stimulus, response):
    state = [0] * n
    for i, value in zip(sensory, stimulus, strict=True):
        state[i] = value
    for i, value in zip(system, response, strict=True):
        state[i] = value
    return tuple(state)


def triggered_perceptions(
    substrate, sensory, system, *, tau=3, tau_clamp=3, fixed_background=False
):
    """``{stimulus: Perception}`` with closed-form relation summaries.

    The sensory units are held at the stimulus. With ``fixed_background`` every
    structure is unfolded with the sensory units in state 0 instead, so that
    structures depend only on the triggered system state, and stimuli that
    trigger the same state share one structure while their triggering
    coefficients differ. That is not the procedure of the matching paper; it is
    a way to make structures overlap.
    """
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=tau, tau_clamp=tau_clamp)
    n = len(substrate.unit_indices)
    by_state = {}
    result = {}
    settings = dict(presets.iit4_2026)
    if not fixed_background:
        settings["background_conditioning"] = "CONDITION_CURRENT_STATE"
    with (
        pyphi.config.override(**settings),
        pyphi.config.override(relation_computation="ANALYTICAL", progress_bars=False),
    ):
        for stimulus in ttpm.stimuli:
            response = ttpm.argmax_state(stimulus)
            background = (0,) * len(sensory) if fixed_background else stimulus
            key = (background, response)
            if key not in by_state:
                by_state[key] = substrate.ces(
                    state=full_state(n, sensory, system, background, response),
                    subset=system,
                )
            result[stimulus] = Perception(
                ces=by_state[key], triggered_tpm=ttpm, stimulus=stimulus
            )
    return result


def with_concrete_relations(perception):
    """The same perception over an enumerated relation set."""
    ces = perception.ces
    return Perception(
        ces=CauseEffectStructure(
            sia=ces.sia,
            distinctions=ces.distinctions,
            relations=compute_relations(ces.distinctions, "CONCRETE"),
        ),
        triggered_tpm=perception.triggered_tpm,
        stimulus=perception.stimulus,
    )
