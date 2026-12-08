"""Tests for MatchingAnalysis / MatchingResult (matching M)."""

import itertools
import json
import math
import pickle

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.conf import presets
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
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
def perceptions():
    substrate = examples.grid3_substrate()
    sensory, system = (0,), (1, 2)
    ps = PerceptualSystem(substrate, system_indices=system, sensory_indices=sensory)
    ttpm = ps.triggered_tpm(tau=2, tau_clamp=1)
    result = {}
    with pyphi.config.override(**presets.iit4_2026):
        for stimulus in [(0,), (1,)]:
            y = ttpm.argmax_state(stimulus)
            ces = substrate.ces(
                state=_full_state(sensory, system, stimulus, y), subset=system
            )
            result[stimulus] = Perception(ces=ces, triggered_tpm=ttpm, stimulus=stimulus)
    return result


@pytest.fixture(scope="module")
def analysis(perceptions):
    return MatchingAnalysis(
        perceptions=perceptions,
        world_distribution={(0,): 0.75, (1,): 0.25},
    )


# --- Validation --------------------------------------------------------------


def test_world_keys_must_have_perceptions(perceptions):
    with pytest.raises(ValueError, match="without a perceptual structure"):
        MatchingAnalysis(perceptions=perceptions, world_distribution={(7,): 1.0})


def test_world_probabilities_must_be_nonnegative(perceptions):
    with pytest.raises(ValueError, match="nonnegative"):
        MatchingAnalysis(
            perceptions=perceptions,
            world_distribution={(0,): 1.5, (1,): -0.5},
        )


def test_world_probabilities_must_sum_to_one(perceptions):
    with pytest.raises(ValueError, match="sum to 1"):
        MatchingAnalysis(
            perceptions=perceptions,
            world_distribution={(0,): 0.4, (1,): 0.4},
        )


def test_perceptions_must_be_nonempty():
    with pytest.raises(ValueError, match="at least one"):
        MatchingAnalysis(perceptions={}, world_distribution={})


def test_matching_parameter_validation(analysis):
    with pytest.raises(ValueError, match="n_trials"):
        analysis.matching(seed=0, n_trials=0, k=1)
    with pytest.raises(ValueError, match="k must be at least 1"):
        analysis.matching(seed=0, n_trials=1, k=0)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"seed": None}, TypeError, "seed must be an integer"),
        ({"seed": 1.0}, TypeError, "seed must be an integer"),
        ({"seed": -1}, ValueError, "seed must be at least 0"),
        ({"n_trials": 2.5}, TypeError, "n_trials must be an integer"),
        ({"n_trials": -3}, ValueError, "n_trials must be at least 1"),
        ({"k": 2.0}, TypeError, "k must be an integer"),
        ({"k": "3"}, TypeError, "k must be an integer"),
    ],
)
def test_matching_arguments_are_checked_by_name(analysis, arguments, error, message):
    # A seed of None would run from operating-system entropy and leave a
    # result that cannot be reproduced.
    valid = {"seed": 0, "n_trials": 2, "k": 2}
    with pytest.raises(error, match=message):
        analysis.matching(**{**valid, **arguments})


def test_matching_accepts_numpy_integers(analysis):
    result = analysis.matching(seed=np.int64(5), n_trials=np.int32(3), k=np.int64(2))
    assert result == analysis.matching(seed=5, n_trials=3, k=2)
    for value in (result.seed, result.n_trials, result.k):
        assert type(value) is int


def test_noise_distribution_is_uniform(analysis):
    assert analysis.noise_distribution == {(0,): 0.5, (1,): 0.5}


# --- Sampling ----------------------------------------------------------------


def test_fixed_seed_is_reproducible(analysis):
    a = analysis.matching(seed=42, n_trials=5, k=3)
    b = analysis.matching(seed=42, n_trials=5, k=3)
    assert a == b


def test_uniform_world_matching_is_zero(perceptions):
    uniform = MatchingAnalysis(
        perceptions=perceptions,
        world_distribution={(0,): 0.5, (1,): 0.5},
    )
    for seed in [0, 1, 2026]:
        result = uniform.matching(seed=seed, n_trials=4, k=3)
        # World and noise distributions coincide, so the paired sampling
        # yields identical sequences and the gap is exactly zero.
        assert result.value == 0.0
        assert result.world_differentiation == result.noise_differentiation


def test_raw_arrays_reconstruct_value(analysis):
    result = analysis.matching(seed=7, n_trials=6, k=2)
    assert len(result.world_differentiation) == 6
    assert len(result.noise_differentiation) == 6
    reconstructed = float(
        np.mean(result.world_differentiation) - np.mean(result.noise_differentiation)
    )
    assert result.value == pytest.approx(reconstructed)
    assert result.seed == 7
    assert result.n_trials == 6
    assert result.k == 2
    assert result.window_length is None
    assert result.gap_by_length is None


def test_subsequence_max_rejects_k1(analysis):
    # Eq. 21 maximizes over windows with a < b, so k = 1 has no valid window.
    with pytest.raises(ValueError, match="a < b"):
        analysis.matching(seed=3, n_trials=4, k=1, subsequence_max=True)


def test_subsequence_max_dominates_full_sequence(analysis):
    default = analysis.matching(seed=3, n_trials=4, k=3)
    fancy = analysis.matching(seed=3, n_trials=4, k=3, subsequence_max=True)
    assert fancy.value >= default.value - 1e-12
    assert fancy.window_length in (2, 3)
    assert fancy.gap_by_length is not None
    assert set(fancy.gap_by_length) == {2, 3}
    # The full sequence is the only window of length k.
    assert fancy.gap_by_length[3] == pytest.approx(default.value)
    # Raw arrays reconstruct the value in subsequence mode too.
    reconstructed = float(
        np.mean(fancy.world_differentiation) - np.mean(fancy.noise_differentiation)
    )
    assert fancy.value == pytest.approx(reconstructed)


def _sampled_sequences(analysis, seed, n_trials, k):
    """The world and noise stimulus sequences ``matching`` draws."""
    stimuli = sorted(analysis.perceptions)
    world_cdf = np.cumsum([analysis.world_distribution.get(s, 0.0) for s in stimuli])
    noise_cdf = np.cumsum(list(analysis.noise_distribution.values()))
    world_cdf[-1] = noise_cdf[-1] = 1.0
    deviates = np.random.default_rng(seed).random((n_trials, k))

    def sequences(cdf):
        indices = np.searchsorted(cdf, deviates, side="right")
        return [[stimuli[i] for i in row] for row in indices]

    return sequences(world_cdf), sequences(noise_cdf)


def _perceptual_differentiation(analysis, sequence):
    return Differentiation(
        tuple(analysis.perceptions[s] for s in sorted(set(sequence)))
    ).perceptual_differentiation


@pytest.mark.parametrize("seed", [0, 3, 11])
def test_subsequence_max_pools_windows_of_equal_length(analysis, seed):
    """The gap for a length is the mean over every window of that length.

    Stimuli are independent across positions, so windows of one length share
    one expected gap; picking the best of them would select on noise.
    """
    n_trials, k = 16, 4
    result = analysis.matching(seed=seed, n_trials=n_trials, k=k, subsequence_max=True)
    world, noise = _sampled_sequences(analysis, seed, n_trials, k)

    def pooled(sequences, length):
        return [
            np.mean(
                [
                    _perceptual_differentiation(analysis, sequence[a : a + length])
                    for a in range(k - length + 1)
                ]
            )
            for sequence in sequences
        ]

    expected = {
        length: float(np.mean(np.subtract(pooled(world, length), pooled(noise, length))))
        for length in range(2, k + 1)
    }
    assert result.gap_by_length == pytest.approx(expected, abs=1e-12)
    best = max(expected.values())
    assert result.value == pytest.approx(best, abs=1e-12)
    assert result.gap_by_length[result.window_length] == result.value
    # Per-trial values are those of the winning length.
    assert result.world_differentiation == pytest.approx(
        pooled(world, result.window_length), abs=1e-12
    )
    assert result.noise_differentiation == pytest.approx(
        pooled(noise, result.window_length), abs=1e-12
    )


def test_subsequence_max_ties_resolve_to_the_shortest_length(perceptions):
    # World and noise coincide, so the gap is exactly zero at every length.
    uniform = MatchingAnalysis(
        perceptions=perceptions, world_distribution={(0,): 0.5, (1,): 0.5}
    )
    result = uniform.matching(seed=1, n_trials=4, k=4, subsequence_max=True)
    assert result.gap_by_length == {2: 0.0, 3: 0.0, 4: 0.0}
    assert result.window_length == 2
    assert result.value == 0.0


def _exact_gap_by_length(analysis, k):
    """Expected D_p(world window) − D_p(noise window) for each window length."""
    stimuli = sorted(analysis.perceptions)

    def expectation(distribution, length):
        return math.fsum(
            math.prod(distribution.get(s, 0.0) for s in sequence)
            * _perceptual_differentiation(analysis, sequence)
            for sequence in itertools.product(stimuli, repeat=length)
        )

    return {
        length: expectation(analysis.world_distribution, length)
        - expectation(analysis.noise_distribution, length)
        for length in range(1, k + 1)
    }


def test_estimates_converge_to_the_exact_expectations(analysis):
    """Monte-Carlo estimates against enumeration of every sequence."""
    k, n_trials = 3, 4000
    exact = _exact_gap_by_length(analysis, k)
    full = analysis.matching(seed=2026, n_trials=n_trials, k=k)
    assert abs(full.value - exact[k]) < 4 * full.standard_error
    pooled = analysis.matching(seed=2026, n_trials=n_trials, k=k, subsequence_max=True)
    exact_matching = max(exact[length] for length in range(2, k + 1))
    assert abs(pooled.value - exact_matching) < 4 * pooled.standard_error
    for length in range(2, k + 1):
        assert pooled.gap_by_length[length] == pytest.approx(exact[length], abs=0.01)


# --- Standard error and export -------------------------------------------------


def test_standard_error_is_that_of_the_paired_differences(analysis):
    result = analysis.matching(seed=7, n_trials=12, k=3)
    differences = np.subtract(result.world_differentiation, result.noise_differentiation)
    assert result.differences == pytest.approx(tuple(differences))
    assert np.mean(result.differences) == pytest.approx(result.value)
    assert result.standard_error == pytest.approx(
        np.std(differences, ddof=1) / np.sqrt(12)
    )
    # Pairing matters: the two sequences of a trial share their random
    # numbers, so the unpaired formula gives a different number.
    unpaired = np.sqrt(
        (
            np.var(result.world_differentiation, ddof=1)
            + np.var(result.noise_differentiation, ddof=1)
        )
        / 12
    )
    assert result.standard_error != pytest.approx(unpaired)


def test_standard_error_is_nan_for_a_single_trial(analysis):
    assert math.isnan(analysis.matching(seed=0, n_trials=1, k=3).standard_error)


def test_standard_error_is_zero_when_world_is_noise(perceptions):
    uniform = MatchingAnalysis(
        perceptions=perceptions, world_distribution={(0,): 0.5, (1,): 0.5}
    )
    assert uniform.matching(seed=0, n_trials=5, k=3).standard_error == 0.0


@pytest.mark.parametrize("subsequence_max", [False, True])
def test_to_dict_is_json_compatible(analysis, subsequence_max):
    result = analysis.matching(seed=9, n_trials=6, k=3, subsequence_max=subsequence_max)
    record = result.to_dict()
    restored = json.loads(json.dumps(record))
    assert restored["value"] == result.value
    assert restored["standard_error"] == result.standard_error
    assert restored["seed"] == 9
    assert restored["n_trials"] == 6
    assert restored["k"] == 3
    assert restored["window_length"] == result.window_length
    assert tuple(restored["world_differentiation"]) == result.world_differentiation
    assert tuple(restored["noise_differentiation"]) == result.noise_differentiation
    if subsequence_max:
        assert {
            int(length): gap for length, gap in restored["gap_by_length"].items()
        } == (result.gap_by_length)
    else:
        assert restored["gap_by_length"] is None


def test_to_pandas_has_one_row_per_trial(analysis):
    result = analysis.matching(seed=9, n_trials=6, k=3)
    df = result.to_pandas()
    assert list(df.columns) == [
        "trial",
        "world_differentiation",
        "noise_differentiation",
        "difference",
    ]
    assert list(df["trial"]) == list(range(6))
    assert tuple(df["world_differentiation"]) == result.world_differentiation
    assert tuple(df["noise_differentiation"]) == result.noise_differentiation
    assert df["difference"].mean() == pytest.approx(result.value)
    assert df["difference"].sem() == pytest.approx(result.standard_error)


@pytest.mark.parametrize("subsequence_max", [False, True])
def test_result_is_hashable_and_pickles(analysis, subsequence_max):
    result = analysis.matching(seed=9, n_trials=6, k=3, subsequence_max=subsequence_max)
    assert pickle.loads(pickle.dumps(result)) == result
    assert hash(result) == hash(pickle.loads(pickle.dumps(result)))


# --- Regression self-golden ---------------------------------------------------

# Frozen values for the module fixture with seed=42, n_trials=8, k=3 and
# world = {(0,): 0.75, (1,): 0.25}. Regenerate only deliberately (they change
# only if the formalism defaults, the grid3 example, or the sampling change).
GOLDEN_VALUE = -3.469446951953614e-18
GOLDEN_WORLD = (
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.15026248380581234,
    0.3005249676116247,
    0.3005249676116247,
)
GOLDEN_NOISE = (
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.3005249676116247,
    0.15026248380581236,
    0.3005249676116247,
)


def test_matching_self_golden(analysis):
    result = analysis.matching(seed=42, n_trials=8, k=3)
    assert result.value == pytest.approx(GOLDEN_VALUE, abs=1e-10)
    assert result.world_differentiation == pytest.approx(GOLDEN_WORLD, abs=1e-10)
    assert result.noise_differentiation == pytest.approx(GOLDEN_NOISE, abs=1e-10)
