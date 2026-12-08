"""Tests for the triggered TPM and its clamp-then-noise construction."""

import numpy as np
import pytest

from pyphi import examples
from pyphi import utils
from pyphi.matching.triggered_tpm import build_triggered_tpm
from pyphi.substrate import Substrate


@pytest.fixture(scope="module")
def ttpm():
    substrate = examples.basic_substrate()  # 3 binary units A,B,C
    return build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=2, tau_clamp=1
    )


def test_array_shape_is_sensory_then_system_axes(ttpm):
    # 1 sensory unit + 2 system units -> shape (2, 2, 2)
    assert ttpm.array.shape == (2, 2, 2)


def test_rows_are_distributions(ttpm):
    for x in utils.all_states(1):
        row = ttpm.row(x)
        assert row.sum() == pytest.approx(1.0)
        assert np.all(row >= 0)


def test_argmax_state_in_support(ttpm):
    for x in utils.all_states(1):
        state = ttpm.argmax_state(x)
        assert len(state) == 2
        assert ttpm.row(x)[state] > 0


def test_tau_clamp_zero_is_pure_noise():
    substrate = examples.basic_substrate()
    noised = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=2, tau_clamp=0
    )
    rows = [noised.row(x) for x in utils.all_states(1)]
    assert np.allclose(rows[0], rows[1])


def test_to_pandas_round_trips(ttpm):
    df = ttpm.to_pandas()
    assert df.shape == (2, 4)
    for x in utils.all_states(1):
        for s in utils.all_states(2):
            assert df.loc[x, s] == pytest.approx(ttpm.array[x + s])


def test_relay_triggered_tpm_hand_computed():
    import pyphi

    # 2 binary units; unit 1 (system) next-state = current unit 0 (sensory).
    # state-by-node shape (2, 2, 2): [a, b] -> P(node ON) for [unit0, unit1].
    sbn = np.zeros((2, 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            sbn[a, b, 0] = 0.0  # unit 0 (sensory) — clamped/marginalized
            sbn[a, b, 1] = a  # unit 1 copies unit 0
    substrate = pyphi.Substrate(sbn)

    ttpm = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
    )
    # stimulus 0 -> system unit OFF w.p. 1; stimulus 1 -> ON w.p. 1
    assert ttpm.row((0,))[(0,)] == 1.0
    assert ttpm.row((1,))[(1,)] == 1.0
    assert ttpm.argmax_state((0,)) == (0,)
    assert ttpm.argmax_state((1,)) == (1,)


def test_conditional_probability_relay():
    import pyphi

    sbn = np.zeros((2, 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            sbn[a, b, 1] = a
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
    )
    assert t.conditional_probability((1,), (1,), (1,)) == pytest.approx(1.0)
    assert t.conditional_probability((1,), (0,), (1,)) == pytest.approx(0.0)
    assert t.conditional_probability((1,), (0,), (0,)) == pytest.approx(1.0)


def test_marginal_probability_relay():
    import pyphi

    sbn = np.zeros((2, 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            sbn[a, b, 1] = a
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
    )
    assert t.marginal_probability((1,), (1,)) == pytest.approx(0.5)
    assert t.marginal_probability((1,), (0,)) == pytest.approx(0.5)


def test_conditional_probability_subset_marginalizes(ttpm):
    for x in utils.all_states(1):
        p1 = ttpm.conditional_probability((1,), (1,), x)
        row = ttpm.row(x)  # shape (2, 2): axes = unit1, unit2
        assert p1 == pytest.approx(row[1, :].sum())


def test_marginalization_rejects_out_of_system_mechanism(ttpm):
    with pytest.raises(ValueError):
        ttpm.conditional_probability((0,), (1,), (0,))


def test_system_axes_follow_unit_order():
    import pyphi

    # 3 units; unit 1 copies unit 0, unit 2 is constant OFF. The triggered
    # distribution for stimulus (1,) puts all mass on (unit1, unit2) = (1, 0)
    # — an asymmetric state, so any axis-order mixup is visible.
    sbn = np.zeros((2, 2, 2, 3))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sbn[a, b, c, 1] = a
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=1, tau_clamp=1
    )
    assert t.argmax_state((1,)) == (1, 0)
    assert t.conditional_probability((1,), (1,), (1,)) == pytest.approx(1.0)
    assert t.conditional_probability((2,), (1,), (1,)) == pytest.approx(0.0)
    assert t.row((1,))[1, 0] == pytest.approx(1.0)
    assert t.array[1, 1, 0] == pytest.approx(1.0)
    df = t.to_pandas()
    assert df.loc[(1,), (1, 0)] == pytest.approx(1.0)


def test_sensory_axes_follow_unit_order():
    import pyphi

    # 3 units; unit 2 (system) copies unit 0 (the first sensory unit) only,
    # so the rows for stimuli (1, 0) and (0, 1) differ.
    sbn = np.zeros((2, 2, 2, 3))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sbn[a, b, c, 2] = a
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0, 1), system_indices=(2,), tau=1, tau_clamp=1
    )
    assert t.conditional_probability((2,), (1,), (1, 0)) == pytest.approx(1.0)
    assert t.conditional_probability((2,), (1,), (0, 1)) == pytest.approx(0.0)
    assert t.row((1, 0))[(1,)] == pytest.approx(1.0)
    assert t.row((0, 1))[(0,)] == pytest.approx(1.0)


def test_build_triggered_tpm_rejects_kary_substrate():
    f0 = np.full((3, 2, 3), 1 / 3)
    f1 = np.full((3, 2, 2), 1 / 2)
    substrate = Substrate(
        marginals=[f0, f1],
        state_space=((0, 1, 2), (0, 1)),
        cm=np.ones((2, 2)),
    )
    with pytest.raises(ValueError, match="binary"):
        build_triggered_tpm(
            substrate, sensory_indices=(0,), system_indices=(1,), tau=1, tau_clamp=1
        )


def test_build_triggered_tpm_rejects_unsorted_indices():
    substrate = examples.basic_substrate()
    with pytest.raises(ValueError, match="system_indices"):
        build_triggered_tpm(
            substrate, sensory_indices=(0,), system_indices=(2, 1), tau=1, tau_clamp=1
        )
    with pytest.raises(ValueError, match="sensory_indices"):
        build_triggered_tpm(
            substrate, sensory_indices=(1, 0), system_indices=(2,), tau=1, tau_clamp=1
        )


def test_build_triggered_tpm_rejects_duplicate_indices():
    substrate = examples.basic_substrate()
    with pytest.raises(ValueError, match="system_indices"):
        build_triggered_tpm(
            substrate, sensory_indices=(0,), system_indices=(1, 1), tau=1, tau_clamp=1
        )


def test_mechanism_order_is_canonicalized():
    import pyphi

    sbn = np.zeros((2, 2, 2, 3))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sbn[a, b, c, 1] = a
    substrate = pyphi.Substrate(sbn)
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=1, tau_clamp=1
    )
    # (unit1, unit2) = (1, 0) with certainty for stimulus (1,).
    assert t.conditional_probability((1, 2), (1, 0), (1,)) == pytest.approx(1.0)
    # Same query with the mechanism in reversed order, state paired to match.
    assert t.conditional_probability((2, 1), (0, 1), (1,)) == pytest.approx(1.0)
    assert t.marginal_probability((2, 1), (0, 1)) == pytest.approx(
        t.marginal_probability((1, 2), (1, 0))
    )


def test_marginalization_rejects_duplicate_mechanism(ttpm):
    with pytest.raises(ValueError, match="duplicate"):
        ttpm.conditional_probability((1, 1), (0, 0), (0,))


# --- Tied triggered states ---------------------------------------------------


def _ttpm_from_rows(rows):
    """A TriggeredTPM over one sensory unit and two system units.

    ``rows[x]`` is the response distribution to stimulus ``(x,)``, listed in
    little-endian state order: (0, 0), (1, 0), (0, 1), (1, 1).
    """
    from pyphi.labels import NodeLabels
    from pyphi.matching.triggered_tpm import TriggeredTPM

    array = np.stack([np.reshape(row, (2, 2), order="F") for row in rows])
    return TriggeredTPM(
        array,
        sensory_indices=(0,),
        system_indices=(1, 2),
        node_labels=NodeLabels(("X", "A", "B"), (0, 1, 2)),
    )


def test_argmax_states_returns_every_state_tied_within_tolerance():
    # States (1, 0) and (0, 1) are equally probable up to rounding; the
    # larger by one unit in the last place is listed second.
    low = 0.4
    high = np.nextafter(low, 1.0)
    ttpm = _ttpm_from_rows(
        [
            [1.0 - low - high, low, high, 0.0],
            [1.0 - low - high, high, low, 0.0],
        ]
    )
    for stimulus in [(0,), (1,)]:
        assert ttpm.argmax_states(stimulus) == ((1, 0), (0, 1))
        # The first tied state in little-endian order, for either rounding.
        assert ttpm.argmax_state(stimulus) == (1, 0)


def test_argmax_states_is_a_single_state_without_ties(ttpm):
    for x in utils.all_states(1):
        states = ttpm.argmax_states(x)
        flat = ttpm.row(x).ravel(order="F")
        if np.sum(np.isclose(flat, flat.max(), rtol=0, atol=1e-9)) == 1:
            assert states == (ttpm.argmax_state(x),)
        assert ttpm.argmax_state(x) == states[0]


def test_argmax_states_separates_values_beyond_tolerance():
    ttpm = _ttpm_from_rows([[0.1, 0.4, 0.4 + 1e-9, 0.1 - 1e-9], [0.25] * 4])
    assert ttpm.argmax_states((0,)) == ((0, 1),)
    assert ttpm.argmax_states((1,)) == ((0, 0), (1, 0), (0, 1), (1, 1))


# --- The sensory interface must hold every input to the system ---------------


def _substrate_with_hidden_input(*, hidden_input_used):
    """Four units: 0 sensory, 1 and 2 system, 3 environment.

    Unit 1 is ON when unit 0 is ON, or (if ``hidden_input_used``) when
    unit 3 is ON. Unit 2 copies unit 1. Units 0 and 3 stay OFF.
    """
    sbn = np.zeros((2, 2, 2, 2, 4))
    for state in utils.all_states(4):
        drive = state[0] or (state[3] if hidden_input_used else 0)
        sbn[(*state, 1)] = float(drive)
        sbn[(*state, 2)] = float(state[1])
    return Substrate(sbn)


def test_build_rejects_interface_missing_an_input_to_the_system():
    substrate = _substrate_with_hidden_input(hidden_input_used=True)
    labels = substrate.node_labels
    with pytest.raises(ValueError, match="sensory interface") as excinfo:
        build_triggered_tpm(
            substrate, sensory_indices=(0,), system_indices=(1, 2), tau=1, tau_clamp=1
        )
    assert f"{labels[3]} -> {labels[1]}" in str(excinfo.value)
    # Listing the unit in the interface is accepted.
    build_triggered_tpm(
        substrate, sensory_indices=(0, 3), system_indices=(1, 2), tau=1, tau_clamp=1
    )


def test_build_accepts_environment_units_the_system_does_not_read():
    # The substrate declares every connection (no cm is given), but the TPM
    # does not depend on unit 3, and the check follows the TPM.
    substrate = _substrate_with_hidden_input(hidden_input_used=False)
    assert substrate.cm[3, 1] == 1
    ttpm = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=1, tau_clamp=1
    )
    assert ttpm.argmax_state((1,))[0] == 1


# --- Unclamped steps ---------------------------------------------------------


def test_unclamped_steps_noise_each_system_unit_independently():
    # Two system units copy one sensory unit. With the interface unclamped,
    # each unit's input is replaced by its own noise, so the units are
    # independent: every joint state has probability 1/4. Running the
    # sensory unit itself as noise would instead make the two copies agree.
    sbn = np.zeros((2, 2, 2, 3))
    for state in utils.all_states(3):
        sbn[(*state, 1)] = float(state[0])
        sbn[(*state, 2)] = float(state[0])
    ttpm = build_triggered_tpm(
        Substrate(sbn), sensory_indices=(0,), system_indices=(1, 2), tau=1, tau_clamp=0
    )
    for x in utils.all_states(1):
        assert np.allclose(ttpm.row(x), 0.25)
