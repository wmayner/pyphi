"""Tests for the Perception view (single-stimulus perception)."""

from dataclasses import replace

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.conf import presets
from pyphi.matching import PerceptualSystem
from pyphi.matching.perception import Perception


def _full_state(sensory_indices, system_indices, x, y):
    n = len(sensory_indices) + len(system_indices)
    full = [0] * n
    for i, xi in zip(sensory_indices, x, strict=True):
        full[i] = xi
    for i, yi in zip(system_indices, y, strict=True):
        full[i] = yi
    return tuple(full)


@pytest.fixture(scope="module")
def perception():
    # grid3 over (1,2) yields 3 distinctions and 5 relations -> exercises the
    # relation-perception path (basic_substrate over (1,2) has no relations).
    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    stimulus = (1,)
    y = ttpm.argmax_state(stimulus)
    with (
        pyphi.config.override(**presets.iit4_2026),
        pyphi.config.override(relation_computation="CONCRETE"),
    ):
        ces = substrate.ces(
            state=_full_state(sensory, system, stimulus, y), subset=system
        )
    return Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)


def test_distinction_perception_is_t_times_phi(perception):
    for d in perception.ces.distinctions:
        tc = perception.triggering_coefficients[d.mechanism]
        assert perception.distinction_perception(d) == pytest.approx(
            tc.value * float(d.phi)
        )


def test_distinction_perception_at_most_phi(perception):
    for d in perception.ces.distinctions:
        assert perception.distinction_perception(d) <= float(d.phi) + 1e-12


def test_relation_perception_is_phi_times_mean_t(perception):
    for r in perception.ces.relations:
        mean_t = np.mean(
            [perception.triggering_coefficients[rel.mechanism].value for rel in r]
        )
        assert perception.relation_perception(r) == pytest.approx(float(r.phi) * mean_t)


def test_richness_is_sum_of_component_perceptions(perception):
    expected = sum(
        perception.distinction_perception(d) for d in perception.ces.distinctions
    ) + sum(perception.relation_perception(r) for r in perception.ces.relations)
    assert perception.richness == pytest.approx(expected)


def test_fold_perception_uses_big_phi_contribution(perception):
    d = next(iter(perception.ces.distinctions))
    fold = perception.ces.fold([d])
    tc = perception.triggering_coefficients[d.mechanism]
    assert perception.fold_perception(fold) == pytest.approx(
        tc.value * fold.big_phi_contribution
    )


def test_consistency_guard_rejects_wrong_state():
    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    stimulus = (1,)
    y = ttpm.argmax_state(stimulus)
    wrong = tuple(1 - v for v in y)
    with pyphi.config.override(**presets.iit4_2026):
        ces = substrate.ces(
            state=_full_state(sensory, system, stimulus, wrong), subset=system
        )
    with pytest.raises(ValueError, match="triggered"):
        Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)


def test_a_fold_is_not_the_structure_of_a_perception(perception):
    """Its relations can bind distinctions that it doesn't have."""
    fold = perception.ces.fold([perception.ces.distinctions[0]])
    with pytest.raises(ValueError, match=r"Φ-fold.*fold_perception"):
        replace(perception, ces=fold)


def test_consistency_guard_accepts_any_tied_triggered_state():
    from types import SimpleNamespace

    from pyphi.labels import UnitLabels
    from pyphi.matching.triggered_tpm import TriggeredTPM

    # States (1, 0) and (0, 1) of the system are tied up to rounding.
    low = 0.4
    high = np.nextafter(low, 1.0)
    row = np.reshape([1.0 - low - high, low, high, 0.0], (2, 2), order="F")
    ttpm = TriggeredTPM(
        np.stack([row, row]),
        sensory_indices=(0,),
        system_indices=(1, 2),
        unit_labels=UnitLabels(("X", "A", "B"), (0, 1, 2)),
    )

    def structure_in(state):
        return SimpleNamespace(
            relation_closed=True,
            sia=SimpleNamespace(unit_indices=(1, 2), current_state=state),
        )

    for state in [(1, 0), (0, 1)]:
        Perception(ces=structure_in(state), triggered_tpm=ttpm, stimulus=(0,))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"\(1, 0\), \(0, 1\)"):
        Perception(ces=structure_in((0, 0)), triggered_tpm=ttpm, stimulus=(0,))  # pyright: ignore[reportArgumentType]


@pytest.fixture(scope="module")
def analytical_perception():
    """The same stimulus/system as ``perception``, with analytical relations."""
    from pyphi.relations import AnalyticalRelations

    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    stimulus = (1,)
    y = ttpm.argmax_state(stimulus)
    with (
        pyphi.config.override(**presets.iit4_2026),
        pyphi.config.override(relation_computation="ANALYTICAL"),
    ):
        ces = substrate.ces(
            state=_full_state(sensory, system, stimulus, y), subset=system
        )
        assert isinstance(ces.relations, AnalyticalRelations)  # precondition
    return Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)


def test_richness_analytical_matches_concrete(perception, analytical_perception):
    assert analytical_perception.richness == pytest.approx(perception.richness)


def test_perceptual_differentiation_accepts_analytical(
    perception, analytical_perception
):
    from pyphi.matching import Differentiation

    d_concrete = Differentiation((perception,)).perceptual_differentiation
    d_analytical = Differentiation((analytical_perception,)).perceptual_differentiation
    assert d_analytical == pytest.approx(d_concrete)
