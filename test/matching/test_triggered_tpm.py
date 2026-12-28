"""Tests for the triggered TPM and its clamp-then-noise construction."""

import itertools
import math

import numpy as np
import pytest

from pyphi import examples
from pyphi import utils
from pyphi.labels import UnitLabels
from pyphi.matching import triggering_coefficient
from pyphi.matching.triggered_tpm import TriggeredTPM
from pyphi.matching.triggered_tpm import build_triggered_tpm
from pyphi.substrate import Substrate
from pyphi.substrate_generator import build_substrate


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
    # state-by-unit shape (2, 2, 2): [a, b] -> P(node ON) for [unit0, unit1].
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


def _kary_substrate(seed=1):
    """A ternary sensory unit, and a ternary and a binary system unit."""
    rng = np.random.default_rng(seed)
    sizes = (3, 3, 2)
    factors = []
    for size in sizes:
        factor = rng.random((*sizes, size)) ** 3
        factors.append(factor / factor.sum(axis=-1, keepdims=True))
    # The sensory unit has no inputs.
    factors[0] = np.full((*sizes, 3), 1 / 3)
    return Substrate(marginals=factors), factors


def _kary_reference(factors, tau, tau_clamp):
    """The triggered TPM of ``_kary_substrate`` by enumeration of paths.

    Clamped steps use the factors at the stimulus; unclamped steps use each
    system unit's distribution averaged over the three stimuli.
    """
    states = list(itertools.product(range(3), range(2)))

    def step(x):
        def distributions(y):
            if x is not None:
                return factors[1][(x, *y)], factors[2][(x, *y)]
            return (
                np.mean([factors[1][(v, *y)] for v in range(3)], axis=0),
                np.mean([factors[2][(v, *y)] for v in range(3)], axis=0),
            )

        return {
            y: {z: distributions(y)[0][z[0]] * distributions(y)[1][z[1]] for z in states}
            for y in states
        }

    reference = np.zeros((3, 3, 2))
    for x in range(3):
        occupancy = dict.fromkeys(states, 1 / len(states))
        for t in range(tau):
            transition = step(x if t < tau_clamp else None)
            occupancy = {
                z: math.fsum(occupancy[y] * transition[y][z] for y in states)
                for z in states
            }
        for z, probability in occupancy.items():
            reference[(x, *z)] = probability
    return reference


@pytest.mark.parametrize(
    ("tau", "tau_clamp"), [(1, 1), (2, 2), (2, 1), (3, 1), (3, 0), (4, 4)]
)
def test_kary_triggered_tpm_matches_enumeration_of_paths(tau, tau_clamp):
    substrate, factors = _kary_substrate()
    t = build_triggered_tpm(
        substrate,
        sensory_indices=(0,),
        system_indices=(1, 2),
        tau=tau,
        tau_clamp=tau_clamp,
    )
    assert t.array.shape == (3, 3, 2)
    assert t.sensory_alphabet_sizes == (3,)
    assert t.system_alphabet_sizes == (3, 2)
    assert t.array == pytest.approx(_kary_reference(factors, tau, tau_clamp), abs=1e-15)
    assert t.array.sum(axis=(1, 2)) == pytest.approx(np.ones(3), abs=1e-15)


def test_kary_triggered_tpm_lists_stimuli_and_states_in_little_endian_order():
    rng = np.random.default_rng(3)
    sizes = (2, 3, 3, 2)
    factors = []
    for size in sizes:
        factor = rng.random((*sizes, size))
        factors.append(factor / factor.sum(axis=-1, keepdims=True))
    # The two sensory units read nothing.
    factors[0] = np.full((*sizes, 2), 1 / 2)
    factors[1] = np.full((*sizes, 3), 1 / 3)
    t = build_triggered_tpm(
        Substrate(marginals=factors),
        sensory_indices=(0, 1),
        system_indices=(2, 3),
        tau=1,
        tau_clamp=1,
    )
    assert t.stimuli == ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2))
    for stimulus in t.stimuli:
        row = t.row(stimulus)
        expected = np.zeros((3, 2))
        for y in itertools.product(range(3), range(2)):
            expected += (
                np.multiply.outer(
                    factors[2][(*stimulus, *y)], factors[3][(*stimulus, *y)]
                )
                / 6
            )
        assert row == pytest.approx(expected, abs=1e-15)
        best = t.argmax_state(stimulus)
        assert row[best] == row.max()
        assert t.argmax_states(stimulus)[0] == best
    frame = t.to_pandas()
    assert frame.shape == (6, 6)
    assert list(frame.index) == list(t.stimuli)
    assert frame.loc[(1, 2), (2, 1)] == t.array[1, 2, 2, 1]


def test_kary_argmax_ties_are_listed_in_little_endian_order():
    array = np.zeros((2, 3, 2))
    array[0, 2, 0] = array[0, 0, 1] = array[0, 1, 0] = 1 / 3
    array[1, 1, 1] = 1.0
    t = TriggeredTPM(
        array,
        sensory_indices=(0,),
        system_indices=(1, 2),
        unit_labels=UnitLabels(None, (0, 1, 2)),
    )
    assert t.argmax_states((0,)) == ((1, 0), (2, 0), (0, 1))
    assert t.argmax_state((0,)) == (1, 0)
    assert t.argmax_states((1,)) == ((1, 1),)


def test_kary_triggering_coefficient_follows_eq_7():
    substrate, _ = _kary_substrate()
    t = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2), tau=2, tau_clamp=2
    )
    for stimulus, state in itertools.product(range(3), range(3)):
        p = float(t.array[stimulus].sum(axis=1)[state])
        q = float(t.array.mean(axis=0).sum(axis=1)[state])
        coefficient = triggering_coefficient(t, (1,), (state,), (stimulus,))
        assert coefficient.p == pytest.approx(p, abs=1e-15)
        assert coefficient.q == pytest.approx(q, abs=1e-15)
        expected = np.log(p / q) / -np.log(q) if p > q else 0.0
        assert coefficient.value == pytest.approx(expected, abs=1e-12)
        assert 0.0 <= coefficient.value <= 1.0


def _state_by_node_triggered_tpm(substrate, sensory, system, tau, tau_clamp):
    """The binary construction on the state-by-unit form.

    The clamp-then-noise evolution written for two-state units: one-step
    probabilities of being ON, joined by
    :func:`pyphi.convert.state_by_unit2state_by_state`.
    """
    from pyphi import convert

    n = len(substrate.unit_indices)
    on = np.asarray(substrate.tpm.to_array())[..., 1]

    def full(x, y):
        state = [0] * n
        for i, value in zip(sensory, x, strict=True):
            state[i] = value
        for i, value in zip(system, y, strict=True):
            state[i] = value
        return tuple(state)

    def step(clamp_to):
        result = np.zeros(((2,) * len(system)) + (len(system),))
        for y in utils.all_states(len(system)):
            if clamp_to is not None:
                result[y] = on[full(clamp_to, y)][list(system)]
            else:
                total = np.zeros(len(system))
                for x in utils.all_states(len(sensory)):
                    total += on[full(x, y)][list(system)]
                result[y] = total / (2 ** len(sensory))
        return result

    def lagged(step_tpm, t):
        sbs = convert.state_by_unit2state_by_state(step_tpm)
        return np.eye(sbs.shape[0]) if t == 0 else np.linalg.matrix_power(sbs, t)

    noised = lagged(step(None), tau - tau_clamp)
    rows = [
        (lagged(step(x), tau_clamp) @ noised).mean(axis=0)
        for x in utils.all_states(len(sensory))
    ]
    array = np.array(rows).reshape((2,) * (len(sensory) + len(system)))
    sensory_axes = tuple(reversed(range(len(sensory))))
    system_axes = tuple(len(sensory) + a for a in reversed(range(len(system))))
    return array.transpose(sensory_axes + system_axes)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("sensory", "system"), [((0, 1), (2, 3, 4)), ((1, 3), (0, 2, 4)), ((2,), (0, 4))]
)
def test_binary_triggered_tpm_equals_the_state_by_node_construction(
    seed, sensory, system
):
    """Binary substrates give what the two-state construction gives."""
    rng = np.random.default_rng(seed)
    n = 5
    sbn = rng.random((2,) * n + (n,))
    # Environment units outside the interface must not reach the system.
    for unit in set(range(n)) - set(sensory) - set(system):
        sbn = np.repeat(np.take(sbn, [0], axis=unit), 2, axis=unit)
    substrate = Substrate(sbn)
    for tau, tau_clamp in [(1, 1), (3, 1), (4, 4), (2, 0), (5, 2)]:
        t = build_triggered_tpm(
            substrate,
            sensory_indices=sensory,
            system_indices=system,
            tau=tau,
            tau_clamp=tau_clamp,
        )
        reference = _state_by_node_triggered_tpm(
            substrate, sensory, system, tau, tau_clamp
        )
        np.testing.assert_allclose(t.array, reference, rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    ("n_system", "n_sensory", "tau", "tau_clamp"),
    [(2, 1, 40, 20), (7, 1, 8, 3), (4, 7, 3, 2)],
    ids=["more updates than states", "large system", "many stimuli"],
)
def test_triggered_tpm_equals_a_product_of_matrix_powers(
    n_system, n_sensory, tau, tau_clamp
):
    rng = np.random.default_rng(99)
    n_states, n_stimuli = 2**n_system, 2**n_sensory
    # The sensory units come last, so the rows of one stimulus follow each other.
    on = rng.uniform(0.05, 0.95, size=(n_stimuli * n_states, n_system + n_sensory))
    t = build_triggered_tpm(
        Substrate(on),
        system_indices=tuple(range(n_system)),
        sensory_indices=tuple(range(n_system, n_system + n_sensory)),
        tau=tau,
        tau_clamp=tau_clamp,
    )

    next_state = np.arange(n_states)[:, None] >> np.arange(n_system) & 1

    def power(p_on, times):
        p_on = p_on[:, None, :]
        step = np.where(next_state, p_on, 1 - p_on).prod(axis=-1)
        return np.linalg.matrix_power(step, times)

    p_on = on.reshape(n_stimuli, n_states, -1)[..., :n_system]
    unclamped = power(p_on.mean(axis=0), tau - tau_clamp)
    expected = [(power(p, tau_clamp) @ unclamped).mean(axis=0) for p in p_on]
    np.testing.assert_allclose(
        t.array.reshape((n_stimuli, n_states), order="F"), expected, rtol=1e-12, atol=0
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
    from pyphi.labels import UnitLabels
    from pyphi.matching.triggered_tpm import TriggeredTPM

    array = np.stack([np.reshape(row, (2, 2), order="F") for row in rows])
    return TriggeredTPM(
        array,
        sensory_indices=(0,),
        system_indices=(1, 2),
        unit_labels=UnitLabels(("X", "A", "B"), (0, 1, 2)),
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
    labels = substrate.unit_labels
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


@pytest.mark.parametrize("row", [[1, 1, 0, 0], [np.nan, 0, 0, 0], [-1, 1, 1, 0]])
def test_response_probabilities_are_valid_for_every_stimulus(row):
    with pytest.raises(ValueError, match="response probabilities"):
        _ttpm_from_rows([[0.25] * 4, row])


def test_roundoff_scaled_across_the_whole_response_not_the_last_unit():
    tpm = _ttpm_from_rows([[-1e-16, 0.25, 0.5, 0.25], [0.25] * 4])
    np.testing.assert_array_equal(tpm.row((0,)).ravel(order="F"), [0, 0.25, 0.5, 0.25])


def test_nearly_deterministic_units_have_a_response():
    """The stimulus X = OFF makes four units ON with a probability below 1e-500."""
    weights = np.diag([1.0] * 4, k=1)  # X → A → B → C → D
    substrate = build_substrate("sigmoid", weights, determinism=300.0)
    on = float(substrate.factored_tpm.compact_factor(1)[0, 1])
    assert on > 0
    assert on**4 == 0
    ttpm = build_triggered_tpm(
        substrate, sensory_indices=(0,), system_indices=(1, 2, 3, 4), tau=4, tau_clamp=4
    )
    for x in (0, 1):
        assert ttpm.argmax_state((x,)) == (x,) * 4
        assert ttpm.row((x,)).sum() == pytest.approx(1, rel=1e-15)
    assert ttpm.row((0,))[1, 1, 1, 1] == 0
