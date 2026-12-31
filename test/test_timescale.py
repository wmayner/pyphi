"""Value-based tests for pyphi.timescale."""

import numpy as np
import pytest

from pyphi import Substrate
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.exceptions import ConditionallyDependentError
from pyphi.timescale import dense_time
from pyphi.timescale import run_cm
from pyphi.timescale import run_tpm
from pyphi.timescale import sparse
from pyphi.timescale import sparse_time


def test_sparse_density_threshold():
    # sparse() returns whether (#nonzero / size) <= threshold.
    assert not sparse(np.array([[1, 0], [0, 1]]), threshold=0.1)  # density 0.5
    assert sparse(np.array([[1, 0], [0, 0]]), threshold=0.4)  # density 0.25


def test_dense_time_matrix_power():
    m = np.array([[0, 1], [1, 0]])
    assert np.array_equal(dense_time(m, 2), np.eye(2))  # swap^2 == identity


def test_sparse_time_matches_dense():
    m = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(sparse_time(m, 2), dense_time(m, 2))


@pytest.mark.parametrize("steps", [2, 64, np.int64(100)])
def test_run_cm_tracks_reachability_without_path_count_overflow(steps):
    cm = np.array([[1, 1], [1, 1]], dtype=np.int64)
    np.testing.assert_array_equal(run_cm(cm, steps), cm)


@pytest.mark.parametrize("steps", [-1, 1.5, 2.0, True])
def test_run_cm_rejects_invalid_steps(steps):
    with pytest.raises(ValueError, match="nonnegative integer"):
        run_cm(np.eye(2), steps)


def test_run_cm_tracks_paths_of_exact_length():
    directed_cycle = np.roll(np.eye(3, dtype=int), 1, axis=1)
    np.testing.assert_array_equal(run_cm(directed_cycle, 0), np.eye(3))
    np.testing.assert_array_equal(run_cm(directed_cycle, 64), directed_cycle)


@pytest.mark.parametrize("factored", [False, True])
def test_run_tpm_rejects_ternary_tpm(factored):
    tpm = np.eye(3)
    if factored:
        tpm = FactoredTPM((tpm,))
    with pytest.raises(ValueError, match="binary state-by-unit TPM"):
        run_tpm(tpm, 2)


def test_run_tpm_one_step_is_identity_roundtrip():
    # A deterministic 2-node state-by-unit TPM; running it for 1 step is the
    # convert -> matrix_power(1) -> convert round-trip, which returns the input.
    tpm = np.array(
        [
            [[1.0, 0.0], [1.0, 1.0]],
            [[0.0, 1.0], [0.0, 0.0]],
        ]
    )
    assert np.allclose(run_tpm(tpm, 1), tpm)


def test_run_tpm_correlated_nodes_raise_at_two_steps():
    # Both nodes read node 0 with different noise, so the exact two-step
    # dynamics are conditionally dependent: no state-by-unit TPM represents
    # them, and silently returning the lossy round-trip would be wrong
    # (max abs error ~0.043 on this TPM).
    tpm = np.array(
        [
            [[0.1, 0.2], [0.1, 0.2]],
            [[0.9, 0.8], [0.9, 0.8]],
        ]
    )
    assert np.allclose(run_tpm(tpm, 1), tpm)  # single step is unaffected
    with pytest.raises(ConditionallyDependentError):
        run_tpm(tpm, 2)


def test_run_tpm_independent_nodes_return_exact_iterated_dynamics():
    # Node i depends only on node i, so the iterated dynamics stay
    # conditionally independent and each node's two-step transition is the
    # square of its own 2x2 Markov chain.
    p0 = np.array([[0.7, 0.3], [0.4, 0.6]])  # P(node 0 next | node 0 now)
    p1 = np.array([[0.8, 0.2], [0.1, 0.9]])  # P(node 1 next | node 1 now)

    def sbn(m0, m1):
        tpm = np.empty((2, 2, 2))
        for s0 in (0, 1):
            for s1 in (0, 1):
                tpm[s0, s1] = [m0[s0, 1], m1[s1, 1]]
        return tpm

    got = run_tpm(sbn(p0, p1), 2)
    expected = sbn(p0 @ p0, p1 @ p1)
    assert np.allclose(got, expected)


@pytest.mark.parametrize("steps", [2, 3, 20])
def test_run_tpm_does_not_connect_separate_units(steps):
    for seed in range(8):
        rng = np.random.default_rng([steps, seed])
        after_off, after_on = rng.uniform(0.1, 0.3, 3), rng.uniform(0.7, 0.9, 3)
        states = np.moveaxis(np.indices((2, 2, 2)), 0, -1)
        tpm = run_tpm(np.where(states, after_on, after_off), steps)
        np.testing.assert_array_equal(Substrate(tpm).tpm.infer_cm(), np.eye(3))


def test_run_cm_does_not_mutate_the_caller():
    cm = np.array([[0, 1], [1, 0]])
    original = cm.copy()
    run_cm(cm, 1)
    assert np.array_equal(cm, original)


def test_run_cm_accepts_read_only_matrix():
    cm = np.array([[0, 1], [1, 1]])
    cm.setflags(write=False)
    result = run_cm(cm, 1)
    assert result.max() <= 1


def test_sparse_predicate_true_for_sparse_matrices():
    """sparse() means sparse: few nonzero entries."""
    nearly_empty = np.zeros((10, 10))
    nearly_empty[0, 0] = 1.0
    dense = np.ones((10, 10))
    assert sparse(nearly_empty)
    assert not sparse(dense)


def test_run_tpm_branches_agree():
    """The sparse and dense matrix-power branches give the same result."""
    sbs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    assert np.allclose(sparse_time(sbs, 2), dense_time(sbs, 2))


@pytest.mark.parametrize("steps", [-1, 1.5, 2.0, True, False, "2"])
def test_run_tpm_rejects_invalid_steps(steps):
    tpm = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="nonnegative integer"):
        run_tpm(tpm, steps)


def test_run_tpm_zero_and_one_step_short_circuit(monkeypatch):
    from pyphi import convert

    def fail(*args, **kwargs):
        raise AssertionError("state-by-state conversion should be skipped")

    tpm = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    expected_zero = convert.state_by_state2state_by_unit(np.eye(4))
    expected_one = convert.to_multidimensional(tpm)

    monkeypatch.setattr(convert, "state_by_unit2state_by_state", fail)
    np.testing.assert_array_equal(run_tpm(tpm, 0), expected_zero)
    np.testing.assert_array_equal(run_tpm(tpm, 1), expected_one)


def test_run_tpm_ci_check_follows_config_precision():
    from pyphi.conf import config

    # Mildly correlated 2-step dynamics: max deviation from product is ~2.5e-7,
    # accepted at precision=5 (tol=1e-5) and rejected at precision=13 (tol=1e-13).
    eps = 1e-3
    tpm = np.array(
        [
            [[0.5 - eps, 0.5 - eps], [0.5 - eps, 0.5 - eps]],
            [[0.5 + eps, 0.5 + eps], [0.5 + eps, 0.5 + eps]],
        ]
    )
    with config.override(precision=5):
        out = run_tpm(tpm, 2)
        assert out.shape == (2, 2, 2)
    with config.override(precision=13), pytest.raises(ConditionallyDependentError):
        run_tpm(tpm, 2)


def test_sparse_handles_empty_matrix():
    assert sparse(np.zeros((0, 0))) is True


@pytest.mark.parametrize("func", [dense_time, sparse_time])
@pytest.mark.parametrize("steps", [-1, 1.5, 2.0, True])
def test_state_by_state_time_rejects_invalid_steps(func, steps):
    tpm = np.array([[0.1, 0.9], [0.8, 0.2]])
    with pytest.raises(ValueError, match="nonnegative integer"):
        func(tpm, steps)
