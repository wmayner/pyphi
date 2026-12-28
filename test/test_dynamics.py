"""Value-based tests for pyphi.dynamics."""

import itertools
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import convert
from pyphi import dynamics
from pyphi import utils
from pyphi.dynamics import apply_clamp
from pyphi.dynamics import insert_clamp
from pyphi.dynamics import mean_dynamics
from pyphi.dynamics import most_probable_next_state
from pyphi.dynamics import number_of_units
from pyphi.dynamics import settle
from pyphi.dynamics import simulate
from pyphi.exceptions import InvalidTPM
from pyphi.exceptions import NonConvergenceError


@pytest.mark.parametrize("layout,seed", [("state-by-unit", 42), ("state-by-state", 0)])
def test_simulate_reproduces_ising_stationary_distribution(layout, seed):
    """Both independent binary draws and joint inverse-CDF draws must
    reproduce the saved analytical distribution of this Ising system."""
    joint = np.load("test/data/ising_tpm.npy")
    expected = np.load("test/data/ising_stationary_distribution.npy")
    states = list(utils.all_states(int(np.log2(len(joint)))))
    if layout == "state-by-state":
        labels = pd.MultiIndex.from_tuples(states)
        tpm = pd.DataFrame(joint, index=labels, columns=labels)
    else:
        tpm = convert.state_by_state2state_by_unit(joint)

    # At these seeds, 200,000 steps keep the sampling noise below 3e-3.
    steps = 200_000
    path = simulate(tpm, initial_state=states[0], timesteps=steps, seed=seed)
    assert len(path) == steps
    # The saved distribution uses little-endian state order.
    counts = Counter(path)
    assert counts.keys() <= set(states)
    empirical = np.array([counts[state] for state in states]) / steps
    np.testing.assert_allclose(empirical, expected, atol=3e-3, rtol=0)


def test_apply_clamp():
    # apply_clamp overwrites in place by index (no length change).
    assert apply_clamp({1: 0}, (1, 1, 1)) == (1, 0, 1)
    assert apply_clamp({}, (1, 1)) == (1, 1)  # empty clamp is identity


def test_insert_clamp():
    # insert_clamp inserts the clamped values at their indices (length grows).
    assert insert_clamp({1: 9}, (1, 1)) == (1, 9, 1)
    assert insert_clamp({}, (1, 1)) == (1, 1)  # empty clamp is identity


def test_number_of_units():
    tpm = np.zeros((2, 2, 2))  # state-by-unit, 2 binary units
    assert number_of_units(tpm) == 2


def test_simulate_deterministic_tpm():
    # A state-by-unit TPM with every entry == 1 sends both units to ON each step,
    # independent of the RNG (P(on) = 1 > any threshold in [0, 1)).
    tpm = np.ones((2, 2, 2))
    rng = np.random.default_rng(0)
    path = simulate(tpm, initial_state=(0, 0), timesteps=3, rng=rng)
    assert path == [(0, 0), (1, 1), (1, 1)]


@pytest.mark.parametrize("state", [(0,), (0, 0, 0)])
def test_a_state_needs_one_entry_per_unit(state):
    tpm = np.ones((2, 2, 2))
    for call in (simulate, settle, most_probable_next_state):
        with pytest.raises(ValueError, match="one entry per unit"):
            call(tpm, state)


def test_mean_dynamics_deterministic():
    # All-ones TPM -> every trajectory converges to ON; the per-step mean over all
    # initial states converges to 1 for both units after the first transition.
    tpm = np.ones((2, 2, 2))
    rng = np.random.default_rng(0)
    mean = mean_dynamics(tpm, repetitions=2, timesteps=3, rng=rng)
    # mean has shape (timesteps, N): row 0 is the mean over the initial states,
    # and every later row is all ON.
    assert mean.shape == (3, 2)
    assert np.allclose(mean[1:], 1.0)


def test_settle_reaches_fixed_point():
    # 2-unit system: deterministic map driving any state to (1, 1) (le-index 3)
    sbs = np.zeros((4, 4))
    sbs[:, 3] = 1.0
    tpm = convert.state_by_state2state_by_unit(sbs)
    trajectory = settle(tpm, initial_state=(0, 0))
    assert trajectory[-1] == (1, 1)
    assert isinstance(trajectory, list)


def test_settle_already_fixed_returns_length_one():
    sbs = np.zeros((4, 4))
    sbs[:, 3] = 1.0
    tpm = convert.state_by_state2state_by_unit(sbs)
    assert settle(tpm, initial_state=(1, 1)) == [(1, 1)]


def test_settle_raises_on_limit_cycle():
    # 1-unit system that flips every step: (0,)->(1,)->(0,)->...
    sbs = np.array([[0.0, 1.0], [1.0, 0.0]])
    tpm = convert.state_by_state2state_by_unit(sbs)
    with pytest.raises(NonConvergenceError, match="cycle"):
        settle(tpm, initial_state=(0,))


def test_settle_clamp_holds_units_fixed():
    # both units flip toward all-ON, but clamp unit 0 OFF -> fixed point (0, 1)
    sbs = np.zeros((4, 4))
    sbs[:, 3] = 1.0
    tpm = convert.state_by_state2state_by_unit(sbs)
    assert settle(tpm, initial_state=(0, 0), clamp={0: 0})[-1] == (0, 1)


def test_settle_in_exactly_max_steps_returns():
    # Every state maps to (1, 1): a one-step settle from (0, 0).
    sbs = np.zeros((4, 4))
    sbs[:, 3] = 1
    tpm = convert.state_by_state2state_by_unit(sbs)
    trajectory = settle(tpm, (0, 0), max_steps=1)
    assert trajectory == [(0, 0), (1, 1)]
    assert len(trajectory) - 1 == 1  # settling time == max_steps is allowed


def test_settle_raises_when_settling_time_exceeds_max_steps():
    # Chain (0,0) -> (1,0) -> (1,1) -> (1,1): settling time 2.
    # Little-endian state indices: (0,0)=0, (1,0)=1, (0,1)=2, (1,1)=3.
    sbs = np.zeros((4, 4))
    sbs[0, 1] = 1
    sbs[1, 3] = 1
    sbs[2, 3] = 1
    sbs[3, 3] = 1
    tpm = convert.state_by_state2state_by_unit(sbs)
    with pytest.raises(NonConvergenceError, match="max_steps"):
        settle(tpm, (0, 0), max_steps=1)
    assert settle(tpm, (0, 0), max_steps=2) == [(0, 0), (1, 0), (1, 1)]


def test_simulate_needs_a_length_unless_the_clamps_give_it():
    with pytest.raises(TypeError, match="timesteps must be an integer"):
        simulate(np.full((2, 2, 2), 0.5), (0, 0), timesteps=None, seed=0)


def test_simulate_seed_reproducible():
    tpm = convert.to_multidimensional(
        np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    )
    a = simulate(tpm, timesteps=20, seed=42)
    b = simulate(tpm, timesteps=20, seed=42)
    c = simulate(tpm, timesteps=20, seed=43)
    assert a == b
    assert a != c


def test_mean_dynamics_seed_reproducible():
    tpm = convert.to_multidimensional(
        np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    )
    a = mean_dynamics(tpm, repetitions=3, timesteps=5, seed=7)
    b = mean_dynamics(tpm, repetitions=3, timesteps=5, seed=7)
    assert np.array_equal(a, b)


def _ternary_cycle_joint():
    """Explicit-alphabet joint TPM of a deterministic 2-unit ternary substrate
    where each unit steps ``s -> (s + 1) mod 3``. Shape (3, 3, 2, 3)."""
    joint = np.zeros((3, 3, 2, 3))
    for a in range(3):
        for b in range(3):
            joint[a, b, 0, (a + 1) % 3] = 1.0
            joint[a, b, 1, (b + 1) % 3] = 1.0
    return joint


def test_number_of_units_explicit_alphabet_layout():
    # (3, 3, 2, 3) is (*alphabets, n_units, max_alphabet): 2 units, not 3.
    assert number_of_units(_ternary_cycle_joint()) == 2


def test_simulate_explicit_alphabet_deterministic():
    # Deterministic +1 cycle: (0,0) -> (1,1) -> (2,2) -> (0,0) -> ...
    path = simulate(_ternary_cycle_joint(), initial_state=(0, 0), timesteps=5, seed=0)
    assert path == [(0, 0), (1, 1), (2, 2), (0, 0), (1, 1)]


def test_simulate_explicit_alphabet_random_initial_state_covers_alphabet():
    # Each unit's random initial state is drawn from its own alphabet, so
    # ternary units can start in state 2.
    joint = _ternary_cycle_joint()
    initials = {simulate(joint, timesteps=1, seed=seed)[0] for seed in range(60)}
    assert all(len(state) == 2 for state in initials)
    assert any(2 in state for state in initials)


def test_simulate_explicit_alphabet_heterogeneous_padding():
    # Alphabets (2, 3): the binary unit's distribution occupies slots [:2] of
    # the padded trailing axis and must never be sampled from the padding.
    joint = np.zeros((2, 3, 2, 3))
    for a in range(2):
        for b in range(3):
            joint[a, b, 0, 1 - a] = 1.0  # binary unit flips
            joint[a, b, 1, (b + 1) % 3] = 1.0  # ternary unit cycles
    path = simulate(joint, initial_state=(0, 2), timesteps=4, seed=1)
    assert path == [(0, 2), (1, 0), (0, 1), (1, 2)]
    assert all(state[0] < 2 for state in path)


def test_settle_explicit_alphabet():
    # Every state maps deterministically to (2, 2): a fixed point.
    joint = np.zeros((3, 3, 2, 3))
    joint[..., 0, 2] = 1.0
    joint[..., 1, 2] = 1.0
    assert settle(joint, (0, 0)) == [(0, 0), (2, 2)]
    assert settle(joint, (2, 2)) == [(2, 2)]


def test_mean_dynamics_explicit_alphabet():
    # Initial states enumerate each unit's own alphabet (9 states, not 2**3),
    # and the mean trajectory has one column per unit.
    mean = mean_dynamics(_ternary_cycle_joint(), repetitions=2, timesteps=3, seed=0)
    assert mean.shape == (3, 2)
    # Deterministic +1 cycle: the mean over all 9 initial states is the mean
    # unit state, 1.0, at every step.
    assert np.allclose(mean, 1.0)


def test_simulate_state_by_state_initial_state_covers_full_alphabet():
    """The random initial state must be drawn from the TPM's own state
    labels, so non-binary units can start in states >= 2."""

    states = [(0,), (1,), (2,)]
    tpm = pd.DataFrame(
        np.full((3, 3), 1 / 3),
        index=pd.Index(states),
        columns=pd.Index(states),
    )
    initials = {simulate(tpm, timesteps=1, seed=seed)[0] for seed in range(60)}
    assert (2,) in initials


# -- Per-step clamp schedules ---------------------------------------------------


def _clamp_schedule():
    return [{}, {0: 0}, {}, {1: 0}]


@pytest.mark.parametrize(
    "make",
    [
        list,
        tuple,
        iter,
        lambda schedule: (clamp for clamp in schedule),
        lambda schedule: map(dict, schedule),
    ],
    ids=["list", "tuple", "iterator", "generator", "map"],
)
def test_simulate_accepts_any_iterable_of_per_step_clamps(make):
    # All-ones TPM: every unclamped unit turns ON at each step, so the
    # trajectory is determined by the clamps alone.
    tpm = np.ones((2, 2, 2))
    expected = [(0, 0), (0, 1), (1, 1), (1, 0)]
    path = simulate(tpm, (0, 0), timesteps=None, clamp=make(_clamp_schedule()), seed=0)
    assert path == expected


def test_simulate_first_clamp_applies_to_initial_state():
    tpm = np.ones((2, 2, 2))
    assert simulate(tpm, (0, 0), clamp=[{1: 1}, {}], seed=0) == [(0, 1), (1, 1)]


def test_simulate_per_step_clamps_set_the_length():
    # One state per clamp; `timesteps` is not used with a schedule.
    tpm = np.ones((2, 2, 2))
    path = simulate(tpm, (0, 0), timesteps=50, clamp=itertools.repeat({}, 3), seed=0)
    assert path == [(0, 0), (1, 1), (1, 1)]


def test_simulate_empty_schedule_and_zero_timesteps_return_no_states():
    tpm = np.ones((2, 2, 2))
    assert simulate(tpm, (0, 0), clamp=[], seed=0) == []
    assert simulate(tpm, (0, 0), timesteps=0, seed=0) == []


def test_simulate_timesteps_counts_states_including_the_initial_one():
    tpm = np.ones((2, 2, 2))
    assert simulate(tpm, (0, 0), timesteps=1, seed=0) == [(0, 0)]
    assert len(simulate(tpm, (0, 0), timesteps=5, seed=0)) == 5


def test_simulate_rejects_negative_timesteps():
    with pytest.raises(ValueError, match="non-negative"):
        simulate(np.ones((2, 2, 2)), (0, 0), timesteps=-3, seed=0)


# -- State types ----------------------------------------------------------------


def _shift_register_tpm():
    """State-by-node TPM of the rule A' = B, B' = C, C' = NOT A."""
    states = list(utils.all_states(3))
    sbs = np.zeros((8, 8))
    for i, (a, b, c) in enumerate(states):
        sbs[i, states.index((b, c, 1 - a))] = 1.0
    return convert.state_by_state2state_by_unit(sbs)


def test_the_first_of_several_most_probable_states_is_taken():
    three_states = np.array([[0.2, 0.4, 0.4]] * 2)
    substrate = pyphi.Substrate.from_factors(
        [[0.5, 0.5], three_states], parents=[(), (0,)]
    )
    assert most_probable_next_state(substrate, (1, 0)) == (0, 1)


@pytest.mark.parametrize(
    "state",
    [(0, 1, 1), [0, 1, 1], np.array([0, 1, 1]), np.array([[0, 1, 1]])[0]],
    ids=["tuple", "list", "ndarray", "row of a 2-D array"],
)
def test_state_by_node_form_accepts_any_state_sequence(state):
    """A list or array state must select one row of the binary state-by-unit
    form, not be read as a NumPy advanced index."""

    tpm = _shift_register_tpm()
    assert most_probable_next_state(tpm, state) == (1, 1, 1)
    path = simulate(tpm, state, timesteps=3, seed=0)
    assert path == [(0, 1, 1), (1, 1, 1), (1, 1, 0)]
    assert all(type(x) is int for s in path for x in s)
    # The rule has no fixed point; settle must walk the cycle, not crash on
    # the state's type.
    with pytest.raises(NonConvergenceError, match="cycle"):
        settle(tpm, state)


def _in_every_form(state_by_unit):
    """The same dynamics in every form that a simulation accepts."""
    substrate = pyphi.Substrate(state_by_unit)
    states = pd.Index(list(utils.all_states(substrate.size)), tupleize_cols=False)
    joint = convert.state_by_unit2state_by_state(state_by_unit)
    return {
        "Substrate": substrate,
        "FactoredTPM": substrate.tpm,
        "state-by-unit": state_by_unit,
        "state-by-state": joint,
        "explicit": np.asarray(substrate.joint_tpm()),
        "DataFrame": pd.DataFrame(joint, index=states, columns=states),
    }


FORMS = [
    "Substrate",
    "FactoredTPM",
    "state-by-unit",
    "state-by-state",
    "explicit",
    "DataFrame",
]


def test_a_seed_gives_the_same_trajectory_in_every_form_but_a_dataframe():
    forms = _in_every_form(_noisy_three_unit_tpm_2d())
    assert list(forms) == FORMS
    del forms["DataFrame"]
    paths = [simulate(tpm, timesteps=50, seed=3) for tpm in forms.values()]
    assert all(path == paths[0] for path in paths)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("state", [(-1, 0, 0), (2, 0, 0), (0.7, 0, 0)])
def test_a_state_that_a_unit_does_not_have_is_rejected(form, state):
    tpm = _in_every_form(_noisy_three_unit_tpm_2d())[form]
    with pytest.raises(ValueError, match="state"):
        simulate(tpm, state, timesteps=3, seed=0)
    if form != "DataFrame":
        with pytest.raises(ValueError, match="state"):
            settle(tpm, state)
        with pytest.raises(ValueError, match="state"):
            most_probable_next_state(tpm, state)


@pytest.mark.parametrize("form", FORMS)
def test_an_initial_state_that_is_a_dict_is_rejected(form):
    tpm = _in_every_form(_noisy_three_unit_tpm_2d())[form]
    with pytest.raises(TypeError, match="a state is a sequence"):
        simulate(tpm, {0: 1, 1: 0, 2: 0}, timesteps=1, seed=0)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("clamp", [{0: -1}, {0: 5}, {0: 0.5}, {-1: 1}, {7: 1}])
def test_a_clamp_of_a_unit_or_state_that_does_not_exist_is_rejected(form, clamp):
    tpm = _in_every_form(_noisy_three_unit_tpm_2d())[form]
    for clamps in (clamp, [{}, clamp]):
        with pytest.raises(ValueError, match=r"unit|state"):
            simulate(tpm, (0, 0, 0), timesteps=3, clamp=clamps, seed=0)
    if form != "DataFrame":
        with pytest.raises(ValueError, match=r"unit|state"):
            settle(tpm, (0, 0, 0), clamp=clamp)
        with pytest.raises(ValueError, match=r"unit|state"):
            mean_dynamics(tpm, repetitions=1, timesteps=3, clamp=clamp, seed=0)


def test_a_transition_to_a_state_without_a_row_is_an_error():
    states = pd.Index([(0,), (1,)], tupleize_cols=False)
    tpm = pd.DataFrame([[0.0, 1.0]], index=states[:1], columns=states)
    assert simulate(tpm, (0,), timesteps=2, seed=0) == [(0,), (1,)]
    with pytest.raises(ValueError, match=r"no row for state \(1,\)"):
        simulate(tpm, (0,), timesteps=3, seed=0)


# -- State-by-state rows ----------------------------------------------------------


def _ternary_frame(rows):
    labels = pd.Index([(0,), (1,), (2,)])
    return pd.DataFrame(rows, index=labels, columns=labels)


def test_state_by_state_row_total_below_one_never_enters_impossible_state():
    """A row is sampled in proportion to its entries: the mass missing from a
    row that sums to 0.5 must not be assigned to the last column."""
    tpm = _ternary_frame([[0.25, 0.25, 0.0]] * 3)
    path = simulate(tpm, (0,), timesteps=20_000, seed=0)
    counts = {state: path.count(state) for state in set(path)}
    assert (2,) not in counts
    assert abs(counts[(0,)] / len(path) - 0.5) < 0.02


def test_state_by_state_row_total_above_one_reaches_every_positive_state():
    tpm = _ternary_frame([[1.0, 0.5, 0.5]] * 3)
    path = simulate(tpm, (0,), timesteps=20_000, seed=0)
    shares = [path.count((k,)) / len(path) for k in range(3)]
    assert np.allclose(shares, [0.5, 0.25, 0.25], atol=0.02)


class _FixedDraw:
    """Stand-in generator whose uniform draws are a fixed value."""

    def __init__(self, value):
        self.value = value

    def random(self, size=None):
        return self.value if size is None else np.full(size, self.value)


@pytest.mark.parametrize("draw", [0.999999464, np.nextafter(1.0, 0.0)])
def test_state_by_state_single_precision_rows_never_sample_zero_probability(draw):
    """Rows normalized in single precision have a cumulative total slightly
    below 1. A uniform draw in that gap must land on a state with positive
    probability, not on the last column."""
    n_states = 4096
    row = np.random.default_rng(0).random(n_states).astype(np.float32)
    row[-1] = 0.0
    row /= row.sum()
    assert float(np.cumsum(row.astype(float))[-1]) != 1.0
    columns = pd.Index([(k,) for k in range(n_states)])
    tpm = pd.DataFrame(row[np.newaxis, :], index=pd.Index([(0,)]), columns=columns)
    _, (nxt,) = simulate(tpm, (0,), timesteps=2, rng=_FixedDraw(draw))
    assert row[nxt] > 0


@pytest.mark.parametrize(
    "scale",
    [np.finfo(float).max, np.nextafter(0.0, 1.0)],
    ids=["largest-finite", "smallest-positive"],
)
def test_common_row_scale_keeps_the_seeded_sample_path(scale):
    """Equal weights stay equiprobable even when their sum would overflow."""
    normal = np.tile([1.0, 1.0, 0.0], (3, 1))
    weights = normal.copy()
    weights[0] *= scale
    original = weights.copy()

    def simulate_rows(rows):
        return simulate(_ternary_frame(rows), (0,), timesteps=256, seed=8)

    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_array_equal(simulate_rows(weights), simulate_rows(normal))
    np.testing.assert_array_equal(weights, original)


@pytest.mark.parametrize("draw", [0.0, 0.25, 0.5, np.nextafter(1.0, 0.0)])
@pytest.mark.parametrize(
    "row", [[1.0, 0.0, 1.0, 0.0], [0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 0.3, 0.7]]
)
def test_a_state_with_probability_zero_is_never_drawn(row, draw):
    states = pd.Index([(0,), (1,), (2,), (3,)])
    frame = pd.DataFrame([row] * 4, index=states, columns=states)
    explicit = np.tile(row, (4, 1))[:, None, :] / np.sum(row)
    expected = (int(np.searchsorted(np.cumsum(row) / np.sum(row), draw, "right")),)
    assert row[expected[0]] > 0
    for tpm in (frame, explicit):
        assert simulate(tpm, (0,), timesteps=2, rng=_FixedDraw(draw))[1] == expected


@pytest.mark.parametrize(
    "rows",
    [
        [[0.0, 0.0, 0.0]] * 3,
        [[-0.5, 1.5, 0.0]] * 3,
        [[np.nan, 1.0, 0.0]] * 3,
        [[np.inf, 1.0, 0.0]] * 3,
    ],
    ids=["all zero", "negative", "nan", "inf"],
)
def test_state_by_state_rejects_rows_that_cannot_be_sampled(rows):
    with pytest.raises(ValueError, match="row of a state-by-state TPM"):
        simulate(_ternary_frame(rows), (0,), timesteps=5, seed=0)


def test_units_with_different_numbers_of_states_are_drawn_from_their_distributions():
    # Two states for A, three for B, which is more often in the state 2 if A is ON.
    b_next = np.array([[0.5, 0.25, 0.25], [0.2, 0.2, 0.6]])
    substrate = pyphi.Substrate.from_factors(
        [np.array([0.3, 0.7]), b_next], parents=[(), (0,)], alphabet=(2, 3)
    )
    path = simulate(substrate, (0, 0), timesteps=40_000, seed=0)
    assert np.mean([a for a, _ in path]) == pytest.approx(0.7, abs=0.01)
    for a in (0, 1):
        after = [new[1] for old, new in itertools.pairwise(path) if old[0] == a]
        shares = np.bincount(after, minlength=3) / len(after)
        np.testing.assert_allclose(shares, b_next[a], atol=0.015)


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf])
def test_arrays_must_hold_probabilities(bad):
    state_by_unit = np.full((2, 2, 2), 0.5)
    state_by_unit[0, 1, 0] = bad
    explicit = np.stack([1 - state_by_unit, state_by_unit], axis=-1)
    for tpm in (state_by_unit, explicit):
        with pytest.raises(InvalidTPM):
            simulate(tpm, (0, 0), timesteps=5, seed=0)
        with pytest.raises(InvalidTPM):
            mean_dynamics(tpm, repetitions=1, timesteps=5, seed=0)


# -- mean_dynamics clamps ---------------------------------------------------------


def test_mean_dynamics_accepts_clamp_none():
    tpm = np.ones((2, 2, 2))
    without = mean_dynamics(tpm, repetitions=2, timesteps=3, seed=0)
    with_none = mean_dynamics(tpm, repetitions=2, timesteps=3, seed=0, clamp=None)
    assert np.array_equal(without, with_none)
    assert np.allclose(without, [[0.5, 0.5], [1.0, 1.0], [1.0, 1.0]])


def test_mean_dynamics_mapping_clamp():
    mean = mean_dynamics(
        np.ones((2, 2, 2)), repetitions=2, timesteps=3, seed=0, clamp={0: 0}
    )
    assert np.allclose(mean, [[0.0, 0.5], [0.0, 1.0], [0.0, 1.0]])


def test_mean_dynamics_rejects_per_step_clamps_and_dataframes():
    tpm = np.ones((2, 2, 2))
    with pytest.raises(TypeError, match="per-step schedule"):
        mean_dynamics(tpm, repetitions=1, timesteps=2, seed=0, clamp=[{}, {}])
    with pytest.raises(TypeError, match="DataFrame"):
        mean_dynamics(_ternary_frame([[1.0, 0.0, 0.0]] * 3), repetitions=1, seed=0)


def test_dynamics_accepts_substrate_and_factored_tpm():
    """simulate, most_probable_next_state, settle, and mean_dynamics accept
    Substrate and FactoredTPM directly, matching joint_tpm() bit-for-bit."""

    sub = pyphi.examples.basic_substrate()
    expected = simulate(sub.joint_tpm(), (1, 0, 0), timesteps=25, seed=11)
    assert simulate(sub, (1, 0, 0), timesteps=25, seed=11) == expected
    assert simulate(sub.tpm, (1, 0, 0), timesteps=25, seed=11) == expected
    assert sub.simulate((1, 0, 0), timesteps=25, seed=11) == expected
    assert type(sub.simulate((1, 0, 0), timesteps=1)[0]) is tuple

    # Custom state labels and label-keyed clamps on a Substrate.
    labeled = pyphi.Substrate(
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        unit_labels=("A", "B"),
        state_space=("off", "on"),
    )
    assert labeled.simulate(("off", "off"), timesteps=4, clamp={"A": "on"}, seed=0) == [
        (1, 0),
        (1, 1),
        (1, 1),
        (1, 1),
    ]
    assert type(labeled.simulate(("off", "off"), timesteps=1)[0]) is tuple
    assert most_probable_next_state(labeled, ("on", "off")) == (0, 1)
    assert settle(labeled, ("off", "off"), clamp={"A": "on"}) == [(1, 0), (1, 1)]
    assert mean_dynamics(labeled, repetitions=2, timesteps=3, seed=0).shape == (3, 2)
    assert number_of_units(labeled) == 2 and number_of_units(labeled.tpm) == 2


def _noisy_three_unit_tpm_2d():
    eps = 0.05
    tpm = np.zeros((8, 3))
    for i in range(8):
        w, s, c = convert.le_index2state(i, 3)
        for k, d in enumerate((s, w ^ c, s)):
            tpm[i, k] = (1.0 - eps) * d + eps * (1.0 - d)
    return tpm


def test_dynamics_accept_2d_state_by_unit_tpm():
    """A 2-D state-by-unit TPM must behave exactly like its multidimensional form."""
    tpm_2d = _noisy_three_unit_tpm_2d()
    tpm_md = convert.to_multidimensional(tpm_2d)
    for state in itertools.product((0, 1), repeat=3):
        assert simulate(tpm_2d, initial_state=state, timesteps=20, seed=3) == simulate(
            tpm_md, initial_state=state, timesteps=20, seed=3
        )
        assert settle(tpm_2d, state) == settle(tpm_md, state)
        assert most_probable_next_state(tpm_2d, state) == most_probable_next_state(
            tpm_md, state
        )
    np.testing.assert_array_equal(
        mean_dynamics(
            tpm_2d, repetitions=3, timesteps=6, seed=5, parallel=False, progress=False
        ),
        mean_dynamics(
            tpm_md, repetitions=3, timesteps=6, seed=5, parallel=False, progress=False
        ),
    )


def test_dynamics_2d_state_by_unit_tpm_follows_little_endian_rows():
    # Deterministic copy network: unit 0' = unit 1, unit 1' = unit 0.
    tpm_2d = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    assert most_probable_next_state(tpm_2d, (1, 0)) == (0, 1)
    assert most_probable_next_state(tpm_2d, (0, 1)) == (1, 0)


def test_dynamics_rejects_malformed_2d_tpm_with_value_error():
    with pytest.raises(ValueError, match="2-D state-by-unit TPM"):
        simulate(np.full((5, 3), 0.5), initial_state=(0, 0, 0), timesteps=2, seed=0)


def test_dynamics_seed_and_rng_are_keyword_only_and_exclusive():
    tpm = np.array([[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]])
    with pytest.raises(TypeError):
        dynamics.simulate(tpm, (0, 0), 3, None, None, 0)  # type: ignore[misc]
    with pytest.raises(TypeError, match="at most one"):
        dynamics.simulate(tpm, timesteps=3, seed=0, rng=np.random.default_rng(0))
    with pytest.raises(TypeError, match="at most one"):
        dynamics.mean_dynamics(
            tpm, repetitions=1, timesteps=3, seed=0, rng=np.random.default_rng(0)
        )
    with pytest.raises(TypeError):
        dynamics.mean_dynamics(tpm, 1, 0)  # type: ignore[misc]
    first = dynamics.mean_dynamics(tpm, repetitions=2, timesteps=3, seed=1)
    second = dynamics.mean_dynamics(tpm, repetitions=2, timesteps=3, seed=1)
    assert np.array_equal(first, second)
