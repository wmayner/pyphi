"""Tests for pyphi.optimize: black-box optimization over substrate weights."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi.optimization import OptimizationResult
from pyphi.optimization import _eval_one
from pyphi.optimization import _objective_value
from pyphi.optimization import optimize
from pyphi.optimization import weight_axes
from pyphi.substrate_generator import ising
from pyphi.warnings import PyPhiWarning
from test.conftest import skip_if_no_emd_backend

# The IIT 4.0 (2023) Fig. 1A substrate; STATE is reachable with positive φ_s.
FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)
STATE = (1, 0, 0)


@pytest.fixture(autouse=True)
def _quiet():
    with pyphi.config.override(progress_bars=False):
        yield


def test_weight_axes_sets_indexed_entries_without_mutating():
    original = FIG1A_WEIGHTS.copy()
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1), (1, 0)], temperature=0.25
    )
    substrate = axis(np.array([0.55, 0.35]))
    # Base matrix untouched.
    np.testing.assert_array_equal(FIG1A_WEIGHTS, original)
    # The built substrate is a real Substrate carrying the varied weights.
    assert substrate.unit_labels is not None
    # A different vector yields a different substrate (weights actually applied).
    other = axis(np.array([0.10, 0.90]))
    one = np.asarray(substrate.joint_tpm())
    two = np.asarray(other.joint_tpm())
    assert one.shape == two.shape
    assert not np.array_equal(one, two)


def test_objective_value_named_and_callable():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    sia = pyphi.analyze(axis(np.array([0.7])), STATE, compute="sia")
    assert _objective_value(sia, "signed_normalized_phi") == pytest.approx(
        float(sia.signed_normalized_phi)
    )
    assert _objective_value(sia, lambda s: 2.0 * float(s.phi)) == pytest.approx(
        2.0 * float(sia.phi)
    )


def test_eval_one_reachable_row_carries_margins_and_sia():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    row = _eval_one(
        np.array([0.7]),
        builder=axis,
        state=STATE,
        subset=None,
        formalism=None,
        quantity="signed_normalized_phi",
    )
    assert row["reachable"] is True
    assert row["_sia"] is not None
    assert np.isfinite(row["objective"])
    assert row["cause_state"] == tuple(row["_sia"].system_state.cause.state)
    assert np.isfinite(row["partition_margin"])


def test_eval_one_unreachable_row_is_penalized_not_raised():
    substrate = examples.basic_substrate()  # deterministic; (0,1,1) never reached

    def build(_theta):
        return substrate

    row = _eval_one(
        np.array([0.0]),
        builder=build,
        state=(0, 1, 1),
        subset=None,
        formalism=None,
        quantity="signed_normalized_phi",
    )
    assert row["reachable"] is False
    assert row["_sia"] is None
    assert np.isnan(row["objective"])


def test_optimize_concentrates_above_random_mean():
    # The optimizer returns a point better than a typical blind draw. Beating a
    # same-budget random *max* is not a reliable claim at small n (random search
    # is competitive there — see the substrate-landscape FINDINGS); beating the
    # random *mean* is the robust, meaningful baseline.
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1), (1, 0)], temperature=0.25
    )
    bounds = [(0.1, 1.3), (0.1, 1.3)]
    result = optimize(
        axis, STATE, bounds, seed=20260711, popsize=6, maxiter=8, parallel=False
    )
    rng = np.random.default_rng(20260711)
    n = result.n_evaluations
    baseline_mean = np.mean(
        [
            _eval_one(
                rng.uniform([0.1, 0.1], [1.3, 1.3]),
                builder=axis,
                state=STATE,
                subset=None,
                formalism=None,
                quantity="signed_normalized_phi",
            )["objective"]
            for _ in range(n)
        ]
    )
    assert result.best_objective >= baseline_mean
    assert result.goal == "maximize"
    assert result.seed == 20260711
    assert len(result.trajectory) == result.n_evaluations
    # The best row's objective matches best_objective.
    assert result.trajectory["objective"].max() == pytest.approx(result.best_objective)


def test_rejects_different_dynamics_when_rebuilding_the_winner():
    # Both substrates are reducible and have the same score. Comparing
    # only the objective cannot detect this change in the transition law.
    seen = set()

    def builder(theta):
        key = tuple(theta)
        probability = 0.25 if key in seen else 0.5
        seen.add(key)
        return pyphi.Substrate(np.full((4, 2), probability))

    with pytest.raises(ValueError, match="winning candidate changed"):
        optimize(
            builder,
            (0, 0),
            [(0.0, 1.0)],
            formalism="IIT_4_0_2026",
            seed=7,
            maxiter=1,
            popsize=5,
            parallel=False,
        )


def test_optimize_is_reproducible():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    bounds = [(0.2, 1.2)]
    kwargs = {"seed": 7, "popsize": 5, "maxiter": 5, "parallel": False}
    r1 = optimize(axis, STATE, bounds, **kwargs)
    r2 = optimize(axis, STATE, bounds, **kwargs)
    pd.testing.assert_frame_equal(r1.trajectory, r2.trajectory)
    np.testing.assert_array_equal(r1.best_params, r2.best_params)


def test_optimize_logs_unreachable_not_raised():
    substrate = examples.basic_substrate()
    result = optimize(
        lambda _t: substrate,
        (0, 1, 1),
        [(0.0, 1.0)],
        seed=1,
        popsize=4,
        maxiter=3,
        parallel=False,
    )
    assert result.n_unreachable == result.n_evaluations
    assert not result.trajectory["reachable"].any()


def _reachable_only_above(threshold):
    """A builder whose substrate reaches STATE only for parameters above a threshold."""
    never = pyphi.Substrate(np.zeros((8, 3)))
    noisy = _fig1a_axis()(np.array([0.7]))
    return lambda theta: noisy if theta[0] > threshold else never


def test_the_search_goes_on_until_a_candidate_is_reachable():
    """Candidates that are all unreachable are not a converged population."""
    with pyphi.config.override(**pyphi.iit4_2026):
        result = optimize(
            _reachable_only_above(0.97),
            STATE,
            [(0.0, 1.0)],
            seed=3,
            popsize=5,
            maxiter=30,
            parallel=False,
        )
    table = result.trajectory
    assert table.loc[table["reachable"], "generation"].min() >= 2
    assert result.best_params[0] > 0.97


def test_a_search_without_a_reachable_candidate_warns():
    """It counts two generations of five candidates, each evaluated once."""
    with pytest.warns(PyPhiWarning, match="unreachable for 10 of the 10 candidates"):
        result = _unreachable_run()
    assert result.best_sia is None


def test_optimize_rejects_unknown_quantity_name():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with pytest.raises(ValueError, match="unknown quantity"):
        optimize(axis, STATE, [(0.2, 1.2)], seed=1, quantity="not_a_quantity")


def test_parallel_matches_sequential_best():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1), (1, 0)], temperature=0.25
    )
    bounds = [(0.1, 1.3), (0.1, 1.3)]
    kwargs = {"seed": 99, "popsize": 5, "maxiter": 5}
    seq = optimize(axis, STATE, bounds, parallel=False, **kwargs)
    par = optimize(axis, STATE, bounds, parallel=True, **kwargs)
    assert par.best_objective == pytest.approx(seq.best_objective)
    np.testing.assert_allclose(par.best_params, seq.best_params)


def test_optimize_callable_objective_and_minimize():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    result = optimize(
        axis,
        STATE,
        [(0.2, 1.2)],
        seed=3,
        quantity=lambda sia: float(sia.phi),
        goal="minimize",
        popsize=5,
        maxiter=5,
        parallel=False,
    )
    assert result.quantity_name == "<callable>"
    assert result.goal == "minimize"
    # Minimizing φ: the best is the smallest logged objective.
    assert result.best_objective == pytest.approx(result.trajectory["objective"].min())


@pytest.fixture(scope="module")
def completed_optimization():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with pyphi.config.override(**pyphi.iit4_2026):
        return optimize(
            axis, STATE, [(0.2, 1.2)], seed=5, popsize=4, maxiter=3, parallel=False
        )


def test_result_to_pandas_copies_trajectory(completed_optimization):
    result = completed_optimization
    pd.testing.assert_frame_equal(result.to_pandas(), result.trajectory)
    assert result.to_pandas() is not result.trajectory


@pytest.mark.usefixtures("parquet")
def test_result_round_trip(completed_optimization, tmp_path):
    result = completed_optimization
    path = tmp_path / "run_seed5.json"
    result.save(path)
    back = OptimizationResult.load(path)
    np.testing.assert_array_equal(back.best_params, result.best_params)
    assert back.best_objective == pytest.approx(result.best_objective)
    assert back.best_substrate == result.best_substrate
    assert back.best_sia == result.best_sia
    pd.testing.assert_frame_equal(back.trajectory, result.trajectory)


@skip_if_no_emd_backend
def test_eval_one_iit3_returns_finite_phi_objective():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    row = _eval_one(
        np.array([0.7]),
        builder=axis,
        state=STATE,
        subset=None,
        formalism="IIT_3_0",
        quantity="phi",
    )
    assert row["reachable"] is True
    assert np.isfinite(row["objective"])
    assert isinstance(row["partition"], str)
    assert row["cause_state"] is None
    assert row["effect_state"] is None
    assert np.isnan(row["partition_margin"])
    assert np.isnan(row["cause_state_margin"])
    assert np.isnan(row["effect_state_margin"])


def test_objective_value_missing_attribute_raises_clear_error():
    class MinimalSIA:
        phi = 0.5

    assert _objective_value(MinimalSIA(), "phi") == 0.5
    with pytest.raises(ValueError, match="signed_normalized_phi"):
        _objective_value(MinimalSIA(), "signed_normalized_phi")


def test_an_objective_the_formalism_lacks_raises_its_own_error():
    # IIT 3.0 analyses have no signed normalized φₛ; the error must name that,
    # not scipy's complaint about its map-like callable.
    basic = examples.basic_substrate()
    with pytest.raises(ValueError, match="signed_normalized_phi"):
        optimize(
            lambda _: basic,
            (1, 0, 0),
            [(0, 1)],
            seed=1,
            formalism="iit3",
            maxiter=1,
            popsize=2,
            progress=False,
        )


def test_optimization_result_equality_does_not_raise():
    """The generated dataclass ``__eq__`` compared ndarray/DataFrame fields
    with ``==``, whose elementwise results have no truth value."""
    import numpy as np
    import pandas as pd

    from pyphi.optimization import OptimizationResult

    def make(objective):
        return OptimizationResult(
            best_params=np.array([0.1, 0.2]),
            best_objective=objective,
            best_substrate=None,
            best_sia=None,
            trajectory=pd.DataFrame({"eval": [0], "objective": [objective]}),
            bounds=[(0.0, 1.0)],
            seed=1,
            goal="maximize",
            quantity_name="phi",
            settings={},
            config_snapshot={},
            n_evaluations=1,
            n_unreachable=0,
        )

    assert make(0.5) == make(0.5)
    assert make(0.5) != make(0.6)
    assert make(0.5) != object()


def test_optimize_takes_quantity_not_objective():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with pytest.raises(TypeError, match="objective"):
        optimize(axis, STATE, [(0.2, 1.2)], seed=1, objective="phi")  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("subset", [None, (0, 1)])
@pytest.mark.usefixtures("parquet")
def test_a_result_saved_by_a_release_candidate_loads_with_current_partitions(
    tmp_path, subset
):
    """rc1-rc3 wrote '[[0, 1], [2]]|[(2, 0), (2, 1)]' in the trajectory's
    partition column; loading gives the string the SIA frame writes."""
    from dataclasses import replace

    from pyphi.models.partitions import NullCut
    from pyphi.models.partitions import concise_partition
    from pyphi.partition import system_partitions
    from test.test_landscape import _rc_part_id

    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with pyphi.config.override(**pyphi.iit4_2026):
        result = optimize(
            axis,
            STATE,
            [(0.2, 1.2)],
            seed=5,
            popsize=4,
            maxiter=3,
            subset=subset,
            parallel=False,
        )
        units = result.best_sia.unit_indices
        labels = result.best_substrate.unit_labels
        partitions = [
            *system_partitions(units, unit_labels=labels),
            NullCut(units, labels),
        ]
    rc = {concise_partition(p): _rc_part_id(p) for p in partitions}
    trajectory = result.trajectory.copy()
    trajectory["partition"] = [rc.get(p, p) for p in trajectory["partition"]]
    assert (trajectory["partition"] != result.trajectory["partition"]).any()
    path = tmp_path / "result.json"
    replace(result, trajectory=trajectory).save(path)
    back = OptimizationResult.load(path)
    pd.testing.assert_frame_equal(back.trajectory, result.trajectory)
    # The conversion does not depend on the configuration active at load time.
    from pyphi.landscape import _set_partition_ids

    for active in (
        pyphi.conf.presets.by_name["IIT_3_0"],
        {**pyphi.iit4_2026, "system_partition_include_total": True},
    ):
        _set_partition_ids.cache_clear()
        with pyphi.config.override(**active):
            back = OptimizationResult.load(path)
        pd.testing.assert_frame_equal(back.trajectory, result.trajectory)


@pytest.mark.parametrize(
    "formalism",
    [
        "IIT_4_0_2026",
        "IIT_4_0_2023",
        pytest.param("IIT_3_0", marks=skip_if_no_emd_backend),
    ],
)
def test_every_trajectory_row_matches_a_direct_analysis(formalism):
    """Each evaluated point's objective equals φ_s of the substrate at that
    point computed directly, and the best row is the reported optimum."""
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1), (1, 0)], temperature=0.25
    )
    with pyphi.config.override(**pyphi.conf.presets.by_name[formalism]):
        result = optimize(
            axis,
            STATE,
            [(0.1, 1.3), (0.1, 1.3)],
            seed=11,
            popsize=3,
            maxiter=2,
            quantity="phi",
            formalism=formalism,
            parallel=False,
        )
        df = result.to_pandas()
        direct = [
            pyphi.analyze(axis(np.array([row["p0"], row["p1"]])), STATE, compute="sia")
            for _, row in df.iterrows()
        ]
        best = pyphi.analyze(axis(np.asarray(result.best_params)), STATE, compute="sia")
    assert any(sia.phi > 0 for sia in direct)
    for (_, row), sia in zip(df.iterrows(), direct, strict=True):
        assert row["objective"] == pytest.approx(float(sia.phi), rel=1e-10, abs=1e-10)
    assert result.best_objective == pytest.approx(float(best.phi), rel=1e-10, abs=1e-10)
    assert result.best_objective == df["objective"].max()


# --- Signed objectives are evaluated over every partition -------------------

# At A→B = 0.9 the Fig. 1A system is reducible, and the minimum over all 22
# system partitions of the normalized integration before the clamp is
# −0.100602930. The early stop reports −0.022078495.
PLATEAU = np.array([0.9])
PLATEAU_SIGNED_NORMALIZED_PHI = -0.100602930


def _fig1a_axis(indices=((0, 1),)):
    return weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, list(indices), temperature=0.25
    )


def _evaluate(quantity, formalism=None):
    return _eval_one(
        PLATEAU,
        builder=_fig1a_axis(),
        state=STATE,
        subset=None,
        formalism=formalism,
        quantity=quantity,
    )


@pytest.mark.parametrize("formalism", [None, "IIT_4_0_2026", "IIT_4_0_2023"])
@pytest.mark.parametrize("shortcircuit_sia", [True, False])
def test_a_signed_objective_ignores_the_ambient_early_stop(formalism, shortcircuit_sia):
    with pyphi.config.override(**pyphi.iit4_2026, shortcircuit_sia=shortcircuit_sia):
        row = _evaluate("signed_normalized_phi", formalism)
    assert row["objective"] == pytest.approx(PLATEAU_SIGNED_NORMALIZED_PHI, abs=1e-9)
    assert row["partition_margin"] == 0.0
    assert not row["_sia"].config.formalism.iit.shortcircuit_sia


def test_a_callable_objective_is_evaluated_over_every_partition():
    """A callable may read the signed values, so it gets the same analysis."""
    with pyphi.config.override(**pyphi.iit4_2026):
        row = _evaluate(lambda sia: float(sia.signed_normalized_phi))
    assert row["objective"] == pytest.approx(PLATEAU_SIGNED_NORMALIZED_PHI, abs=1e-9)


@pytest.mark.parametrize("quantity", ["phi", "normalized_phi"])
def test_a_clamped_objective_keeps_the_active_early_stop(quantity):
    """The clamped values are 0 at whichever partition the sweep stops at,
    so the early stop is kept; the logged partition then has no margin."""
    with pyphi.config.override(**pyphi.iit4_2026):
        stopped = _evaluate(quantity)
        with pyphi.config.override(shortcircuit_sia=False):
            full = _evaluate(quantity)
    assert stopped["objective"] == full["objective"] == 0.0
    assert np.isnan(stopped["partition_margin"])
    assert full["partition_margin"] == 0.0


def test_minimizing_the_default_quantity_ignores_the_ambient_early_stop():
    """With the early stop, a search that minimizes the signed value follows
    another path to another optimum; the run is the same either way."""
    kwargs = {"seed": 3, "goal": "minimize", "popsize": 4, "maxiter": 3}
    results = []
    for shortcircuit_sia in (True, False):
        with pyphi.config.override(**pyphi.iit4_2026, shortcircuit_sia=shortcircuit_sia):
            results.append(
                optimize(_fig1a_axis(), STATE, [(0.3, 1.3)], parallel=False, **kwargs)
            )
    stopped, full = results
    pd.testing.assert_frame_equal(stopped.trajectory, full.trajectory)
    assert stopped.best_objective == full.best_objective < 0
    assert stopped.config_snapshot == full.config_snapshot
    assert stopped.config_snapshot["shortcircuit_sia"] is False


def test_parallel_workers_evaluate_every_partition_too():
    """The setting is applied around each analysis, so a worker process
    reports the same plateau values as the calling process."""
    kwargs = {"seed": 3, "goal": "minimize", "popsize": 4, "maxiter": 2}
    with pyphi.config.override(**pyphi.iit4_2026):
        sequential = optimize(
            _fig1a_axis(), STATE, [(0.75, 1.3)], parallel=False, **kwargs
        )
        parallel = optimize(_fig1a_axis(), STATE, [(0.75, 1.3)], parallel=True, **kwargs)
    assert (sequential.trajectory["objective"] < 0).all()
    pd.testing.assert_frame_equal(parallel.trajectory, sequential.trajectory)
    # With the early stop a reducible candidate has no partition margin.
    assert (parallel.trajectory["partition_margin"] == 0.0).all()


# --- Arguments are checked and coerced before the search --------------------


def _counting(builder):
    calls = []

    def build(theta):
        calls.append(np.array(theta))
        return builder(theta)

    return build, calls


@pytest.mark.parametrize(
    "seed",
    [None, np.random.default_rng(7), [1, 2], 7.0, "7"],
    ids=lambda seed: type(seed).__name__,
)
def test_a_seed_that_cannot_be_recorded_is_rejected_before_the_search(seed):
    builder, calls = _counting(_fig1a_axis())
    with pytest.raises(TypeError, match="seed must be an integer"):
        optimize(builder, STATE, [(0.2, 1.2)], seed=seed, popsize=2, maxiter=1)
    assert calls == []


def test_a_negative_seed_is_rejected_before_the_search():
    builder, calls = _counting(_fig1a_axis())
    with pytest.raises(ValueError, match="seed must be non-negative"):
        optimize(builder, STATE, [(0.2, 1.2)], seed=-1, popsize=2, maxiter=1)
    assert calls == []


@pytest.mark.parametrize("argument", ["popsize", "maxiter"])
def test_a_budget_that_is_not_an_integer_is_rejected_before_the_search(argument):
    builder, calls = _counting(_fig1a_axis())
    kwargs = {"popsize": 2, "maxiter": 1, argument: 2.5}
    with pytest.raises(TypeError, match=f"{argument} must be an integer"):
        optimize(builder, STATE, [(0.2, 1.2)], seed=1, **kwargs)
    assert calls == []


@pytest.fixture(scope="module")
def typed_and_plain_results():
    """A loop over ``np.arange`` budgets passes NumPy scalars."""
    with pyphi.config.override(**pyphi.iit4_2026):
        plain = optimize(
            _fig1a_axis(),
            STATE,
            [(0.2, 1.2)],
            seed=5,
            popsize=4,
            maxiter=2,
            tol=0.01,
            parallel=False,
        )
        typed = optimize(
            _fig1a_axis(),
            STATE,
            np.array([[0.2, 1.2]]),
            seed=np.int64(5),
            popsize=np.int64(4),
            maxiter=np.int64(2),
            tol=np.float64(0.01),
            parallel=False,
        )
    return typed, plain


def test_numpy_typed_arguments_produce_plain_settings(typed_and_plain_results):
    typed, plain = typed_and_plain_results
    assert {key: type(value) for key, value in typed.settings.items()} == {
        "backend": str,
        "selection": str,
        "verified_mip_search": str,
        "popsize": int,
        "maxiter": int,
        "tol": float,
    }
    assert type(typed.seed) is int
    assert typed == plain


@pytest.mark.parametrize("suffix", [".json", ".msgpack"])
@pytest.mark.usefixtures("parquet")
def test_a_result_from_numpy_typed_arguments_saves(
    typed_and_plain_results, tmp_path, suffix
):
    typed, _ = typed_and_plain_results
    path = tmp_path / f"result{suffix}"
    typed.save(path)
    assert OptimizationResult.load(path) == typed


def test_weight_axes_reads_each_index_as_one_entry():
    expected = _fig1a_axis([(0, 1), (1, 0)])
    built = _fig1a_axis([[0, 1], np.array([1, 0])])
    theta = np.array([0.55, 0.35])
    np.testing.assert_array_equal(
        np.asarray(built(theta).joint_tpm()), np.asarray(expected(theta).joint_tpm())
    )


@pytest.mark.parametrize(
    ("index", "error"),
    [((0, 5), IndexError), ((0.7, 1), TypeError), ((0, 1, 2), ValueError)],
)
def test_weight_axes_rejects_a_bad_index_at_construction(index, error):
    """A float index was truncated to an integer; an index outside the
    matrix failed only at the first call."""
    with pytest.raises(error):
        _fig1a_axis([(0, 1), index])


# --- What the result records -------------------------------------------------


def _unreachable_run(**kwargs):
    substrate = examples.basic_substrate()  # deterministic; (0, 1, 1) never reached
    return optimize(
        lambda _theta: substrate,
        (0, 1, 1),
        [(0.0, 1.0)],
        seed=1,
        popsize=2,
        maxiter=1,
        parallel=False,
        **kwargs,
    )


def test_config_snapshot_records_what_the_candidates_ran_under():
    """The formalism and precision are those the analyses used, also when
    ``formalism=`` applied a preset and when no candidate was reachable."""
    with pyphi.config.override(**pyphi.iit4_2026):
        default = _unreachable_run()
        clamped = _unreachable_run(quantity="phi")
        iit3 = _unreachable_run(quantity="phi", formalism="IIT_3_0")
        assert pyphi.config.numerics.precision == 13
    assert default.best_sia is None
    assert default.config_snapshot == {
        "precision": 13,
        "formalism": "IIT_4_0_2026",
        "shortcircuit_sia": False,
    }
    assert clamped.config_snapshot["shortcircuit_sia"] is True
    assert iit3.config_snapshot["formalism"] == "IIT_3_0"
    assert iit3.config_snapshot["precision"] == 6


def test_config_snapshot_matches_the_best_analysis():
    with pyphi.config.override(**pyphi.iit4_2026):
        result = optimize(
            _fig1a_axis(),
            STATE,
            [(0.2, 1.2)],
            seed=5,
            popsize=3,
            maxiter=1,
            formalism="IIT_4_0_2023",
            parallel=False,
        )
    ran_under = result.best_sia.config
    assert result.config_snapshot == {
        "precision": ran_under.numerics.precision,
        "formalism": ran_under.formalism.iit.version,
        "shortcircuit_sia": ran_under.formalism.iit.shortcircuit_sia,
    }
    assert result.config_snapshot["formalism"] == "IIT_4_0_2023"


def test_no_reachable_candidate_results_compare_equal():
    """Its ``best_objective`` is NaN, which must not make it unequal to
    itself."""
    result = _unreachable_run()
    assert np.isnan(result.best_objective)
    assert result == result  # noqa: PLR0124
    assert result == _unreachable_run()


@pytest.mark.parametrize("suffix", [".json", ".msgpack"])
@pytest.mark.usefixtures("parquet")
def test_a_result_with_no_reachable_candidate_equals_its_reloaded_copy(tmp_path, suffix):
    result = _unreachable_run()
    path = tmp_path / f"result{suffix}"
    result.save(path)
    assert OptimizationResult.load(path) == result


# --- Progress ----------------------------------------------------------------


class _RecordingBar:
    instances: ClassVar[list] = []

    def __init__(self, *_args, **kwargs):
        self.kwargs = kwargs
        self.updates = 0
        self.closed = False
        type(self).instances.append(self)

    def update(self, n=1):
        self.updates += n

    def close(self):
        self.closed = True


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("progress", [True, False])
def test_progress_is_one_bar_over_generations(monkeypatch, parallel, progress):
    """The bar advances once per generation in both modes; the population's
    own bar, drawn once per generation in parallel mode only, is off."""
    import pyphi.parallel

    _RecordingBar.instances = []
    monkeypatch.setattr("pyphi.optimization.tqdm", _RecordingBar)
    population_progress = []
    map_reduce = pyphi.parallel.map_reduce

    def recording_map_reduce(*args, **kwargs):
        population_progress.append(kwargs.get("progress"))
        return map_reduce(*args, **kwargs)

    monkeypatch.setattr(pyphi.parallel, "map_reduce", recording_map_reduce)
    maxiter = 2
    with pyphi.config.override(**pyphi.iit4_2026):
        result = optimize(
            _fig1a_axis(),
            STATE,
            [(0.2, 1.2)],
            seed=5,
            popsize=3,
            maxiter=maxiter,
            tol=0.0,
            parallel=parallel,
            progress=progress,
        )
    (bar,) = _RecordingBar.instances
    generations = result.trajectory["generation"].nunique()
    assert generations == maxiter + 1
    assert bar.kwargs["total"] == maxiter + 1
    assert bar.kwargs["disable"] is (not progress)
    assert bar.updates == generations
    assert bar.closed
    assert population_progress == ([False] * generations if parallel else [])


def test_the_progress_bar_is_closed_when_an_evaluation_fails(monkeypatch):
    _RecordingBar.instances = []
    monkeypatch.setattr("pyphi.optimization.tqdm", _RecordingBar)

    def failing(_sia):
        raise RuntimeError("objective failed")

    with pytest.raises(RuntimeError, match="objective failed"):
        optimize(
            _fig1a_axis(),
            STATE,
            [(0.2, 1.2)],
            seed=5,
            popsize=3,
            maxiter=1,
            quantity=failing,
            parallel=False,
        )
    (bar,) = _RecordingBar.instances
    assert bar.closed
