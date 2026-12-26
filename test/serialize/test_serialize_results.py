"""Round-trip serialization of SweepResult and OptimizationResult."""

import json
import math
import sys
import warnings
from pathlib import Path

import msgspec
import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import examples
from pyphi import serialize
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.measures.distribution import DistanceResult
from pyphi.optimization import OptimizationResult
from pyphi.optimization import optimize
from pyphi.optimization import weight_axes
from pyphi.serialize import frames
from pyphi.substrate_generator import ising
from pyphi.sweeps import SweepResult
from pyphi.sweeps import sweep


def test_frame_roundtrip_is_independent_of_pandas_engine_preference():
    pytest.importorskip("pyarrow")
    original = pd.DataFrame({"pair": [(1, 2), (2, 3)]})
    with pd.option_context("io.parquet.engine", "fastparquet"):
        restored = frames.schema_to_dataframe(frames.dataframe_to_schema(original))
    pd.testing.assert_frame_equal(original, restored)


class TestDataFrameCodec:
    def _roundtrip(self, df):
        pytest.importorskip("pyarrow")
        return frames.schema_to_dataframe(frames.dataframe_to_schema(df))

    def test_multiindex_tuple_levels(self):
        idx = pd.MultiIndex.from_arrays(
            [
                ["IIT_4_0_2026", "IIT_4_0_2026", "IIT_3_0"],
                [(0, 1), (0, 1, 2), (0, 1)],
                [(1, 0), (1, 1, 0), (0, 0)],
            ],
            names=["formalism", "subset", "state"],
        )
        df = pd.DataFrame(
            {
                "phi": [0.5, math.nan, 1.25],
                "is_irreducible": [True, False, True],
                "effectively_tied": [None, True, None],
                "n": [3, 4, 5],
            },
            index=idx,
        )
        pd.testing.assert_frame_equal(self._roundtrip(df), df)

    def test_single_named_tuple_index(self):
        df = pd.DataFrame(
            {"phi": [0.5, 0.7]},
            index=pd.Index([(0, 1), (1, 0)], name="state", tupleize_cols=False),
        )
        back = self._roundtrip(df)
        pd.testing.assert_frame_equal(back, df)
        # Tuple entries stay scalar index entries (not a MultiIndex).
        assert back.index[0] == (0, 1)

    def test_range_index_with_nan_and_tuples(self):
        df = pd.DataFrame(
            {
                "eval": [0, 1, 2],
                "objective": [0.1, math.nan, 0.3],
                "partition": ["a", None, "b"],
                "cause_state": [(1, 0), None, (0, 1)],
            }
        )
        back = self._roundtrip(df)
        pd.testing.assert_frame_equal(back, df)
        assert back["cause_state"][0] == (1, 0)
        assert back["cause_state"][1] is None

    def test_unnamed_nondefault_index_raises(self):
        df = pd.DataFrame({"x": [1, 2]}, index=pd.Index([10, 20]))
        with pytest.raises(ValueError, match="unnamed"):
            frames.dataframe_to_schema(df)


@pytest.fixture(scope="module")
def multi_axis_sweep():
    # Enumerating all states includes unreachable cells in .skipped.
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023, progress_bars=False):
        return sweep(
            substrate,
            states="all",
            subsets=[(0, 1, 2), (0, 1)],
            parallel=False,
        )


@pytest.fixture(scope="module")
def single_axis_sweep():
    substrate = examples.basic_substrate()
    with config.override(**presets.iit4_2023, progress_bars=False):
        return sweep(substrate, states="all", parallel=False)


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
@pytest.mark.usefixtures("parquet")
def test_sweep_and_trajectory_states_replay_as_positions(fmt):
    # Label 1 is index 0, the only reachable state. Tuple equality alone
    # misses a lost positional marker, so feed each state back to the model.
    sub = pyphi.Substrate(np.zeros((2, 1)), state_space=(1, 0))
    with config.override(**presets.iit4_2026, parallel=False, progress_bars=False):
        batch = sweep(sub, states="all")
        path = pyphi.analyze_trajectory(
            sub, [(0,), (1,), (0,)], compute="sia", on_unreachable="skip"
        )
    assert batch.skipped and path.skipped == ((1,),)
    for original in (batch, path):
        loaded = serialize.loads(serialize.dumps(original, format=fmt), format=fmt)
        assert loaded == original
        for result in (original, loaded):
            states = list(result.df.state)
            if isinstance(result, SweepResult):
                states.extend(row[-1] for row in result.skipped)
            else:
                states.extend(result.states)
                states.extend(result.unique_results)
                states.extend(result.skipped)
            for state in states:
                assert sub.simulate(state, timesteps=1) == [state]


def _assert_sweep_equal(a, b):
    assert isinstance(b, SweepResult)
    pd.testing.assert_frame_equal(a.df, b.df)
    assert a.skipped == b.skipped
    for x, y in zip(a.results, b.results, strict=True):
        assert x == y


@pytest.mark.usefixtures("parquet")
class TestSweepResultRoundTrip:
    @pytest.mark.parametrize("fmt", ["json", "msgpack"])
    def test_multi_axis(self, multi_axis_sweep, fmt):
        assert multi_axis_sweep.skipped  # precondition: exercises skipped cells
        data = serialize.dumps(multi_axis_sweep, format=fmt)
        _assert_sweep_equal(multi_axis_sweep, serialize.loads(data, format=fmt))

    @pytest.mark.parametrize("fmt", ["json", "msgpack"])
    def test_single_axis(self, single_axis_sweep, fmt):
        data = serialize.dumps(single_axis_sweep, format=fmt)
        _assert_sweep_equal(single_axis_sweep, serialize.loads(data, format=fmt))

    def test_ces_compute(self):
        substrate = examples.basic_substrate()
        with config.override(**presets.iit4_2023, progress_bars=False):
            result = sweep(substrate, states=[(1, 0, 0)], compute="ces", parallel=False)
        _assert_sweep_equal(result, serialize.loads(serialize.dumps(result)))

    def test_float_results(self):
        substrate = examples.basic_substrate()
        with config.override(**presets.iit4_2023, progress_bars=False):
            result = sweep(
                substrate,
                states=[(1, 0, 0)],
                compute=lambda s: float(s.sia().phi),
                parallel=False,
            )
        back = serialize.loads(serialize.dumps(result))
        assert back.results == result.results
        assert isinstance(back.results[0], float)

    def test_save_load_gz(self, single_axis_sweep, tmp_path):
        path = tmp_path / "sweep.json.gz"
        single_axis_sweep.save(path)
        _assert_sweep_equal(single_axis_sweep, SweepResult.load(path))

    @pytest.mark.parametrize("fmt", ["json", "msgpack"])
    @pytest.mark.parametrize("fn", [pyphi.sweep, pyphi.analyze_trajectory])
    @pytest.mark.parametrize(
        "value",
        [
            None,
            False,
            1,
            "inf",
            np.bool_(True),
            np.int64(7),
            np.float32(1.25),
            np.float64(1.25),
            math.nan,
            math.inf,
            -math.inf,
            DistanceResult(1.25, method="KLD"),
            pytest.param(DistanceResult(math.inf, method="KLD"), id="infinite-kld"),
        ],
    )
    def test_scalar_callbacks(self, fmt, fn, value):
        with config.override(**presets.iit4_2026, parallel=False):
            original = fn(
                examples.basic_substrate(), states=[(1, 0, 0)], compute=lambda _: value
            )
        restored = serialize.loads(serialize.dumps(original, format=fmt), format=fmt)
        expected = value.item() if isinstance(value, np.generic) else value
        observed = restored.results[0]
        assert type(observed) is type(expected)
        if isinstance(value, float) and math.isnan(value):
            assert math.isnan(observed)
        else:
            assert observed == expected
        if isinstance(value, DistanceResult):
            assert observed.method == value.method
        pd.testing.assert_frame_equal(original.df, restored.df)

    @pytest.mark.parametrize("fn", [pyphi.sweep, pyphi.analyze_trajectory])
    @pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
    def test_legacy_json_uses_independent_scalar_table(self, fn, value):
        with config.override(**presets.iit4_2026, parallel=False):
            original = fn(
                examples.basic_substrate(), states=[(1, 0, 0)], compute=lambda _: value
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        field = "results" if fn is pyphi.sweep else "unique_results"
        doc["payload"][field] = [None]
        back = serialize.loads(json.dumps(doc).encode())
        observed = back.results[0]
        assert math.isnan(observed) if math.isnan(value) else observed == value

    def test_legacy_missing_trajectory_value_stays_missing(self):
        with config.override(**presets.iit4_2026, parallel=False):
            original = pyphi.analyze_trajectory(
                examples.basic_substrate(), states=[(1, 0, 0)], compute=lambda _: None
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        assert serialize.loads(json.dumps(doc).encode()).results == (None,)

    def test_mixed_legacy_null_trajectory_does_not_guess_nan(self):
        with config.override(**presets.iit4_2026, parallel=False):
            original = pyphi.analyze_trajectory(
                examples.basic_substrate(),
                states=[(1, 0, 0), (0, 0, 0)],
                compute=lambda s: None if s.state[0] else 1.0,
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        with pytest.warns(RuntimeWarning, match="None or NaN"):
            restored = serialize.loads(json.dumps(doc).encode())
        assert restored.results == (None, 1.0)

    @pytest.mark.parametrize("fn", [pyphi.sweep, pyphi.analyze_trajectory])
    @pytest.mark.parametrize("value", [True, b"abc", "text"])
    def test_mixed_object_callback_preserves_missing_table_cell(self, fn, value):
        with config.override(**presets.iit4_2026, parallel=False):
            original = fn(
                examples.basic_substrate(),
                states=[(1, 0, 0), (0, 0, 0)],
                compute=lambda s: value if s.state[0] else None,
            )
        restored = serialize.loads(serialize.dumps(original))
        assert list(restored.results) == [value, None]
        # Object columns use None. Pandas 3 infers a string dtype with NaN.
        column = original.df["value"]
        assert column.isna().tolist() == [False, True]
        if column.dtype == object:
            assert column.iloc[1] is None
        pd.testing.assert_frame_equal(original.df, restored.df)

    @pytest.mark.parametrize(
        ("value", "stored"),
        [
            (None, None),
            (1.0, {"type": "campaign_scalar", "value": 1.0}),
            (-math.inf, {"type": "campaign_special_float", "kind": "-inf"}),
            (b"abc", {"type": "campaign_bytes", "data": "YWJj"}),
            (
                DistanceResult(1.5, method="KLD"),
                {"type": "distance_result", "value": 1.5, "aux": {"method": "KLD"}},
            ),
        ],
    )
    def test_format_2_campaign_sweep_keeps_explicit_none(self, value, stored):
        with config.override(**presets.iit4_2026, parallel=False):
            original = pyphi.sweep(
                examples.basic_substrate(),
                states=[(1, 0, 0), (0, 0, 0)],
                compute=lambda s: value if s.state[0] else None,
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        doc["payload"]["results"] = [stored, None]
        restored = serialize.loads(json.dumps(doc).encode())
        assert restored.results == [value, None]
        assert type(restored.results[0]) is type(value)
        pd.testing.assert_frame_equal(original.df, restored.df)

    def test_format_2_ambiguous_sweep_warns_only_for_json(self):
        with config.override(**presets.iit4_2026, parallel=False):
            original = pyphi.sweep(
                examples.basic_substrate(),
                states=[(1, 0, 0), (0, 0, 0)],
                compute=lambda s: Direction.CAUSE if s.state[0] else None,
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        with pytest.warns(RuntimeWarning, match=r"results\[1\].*None or NaN"):
            restored = serialize.loads(json.dumps(doc).encode())
        assert restored.results == [Direction.CAUSE, None]

        # MessagePack always had a native representation of NaN.
        mp = msgspec.msgpack.decode(serialize.dumps(original, format="msgpack"))
        mp["format_version"] = 2
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            restored = serialize.loads(msgspec.msgpack.encode(mp), format="msgpack")
        assert restored.results == [Direction.CAUSE, None]

    def test_missing_legacy_sweep_value_needs_independent_evidence(self):
        with config.override(**presets.iit4_2026, parallel=False):
            original = pyphi.sweep(
                examples.basic_substrate(), states=[(1, 0, 0)], compute=lambda _: 0.5
            )
        doc = json.loads(serialize.dumps(original))
        doc["format_version"] = 2
        doc["payload"]["results"] = [None]
        with pytest.raises(ValueError, match="cannot recover"):
            serialize.loads(json.dumps(doc).encode())


def test_load_wrong_type_raises(tmp_path):
    path = tmp_path / "direction.json"
    serialize.save(Direction.CAUSE, path)
    with pytest.raises(TypeError, match="SweepResult"):
        SweepResult.load(path)


def test_missing_parquet_preserves_checkpoint_and_names_extra(
    single_axis_sweep, tmp_path, monkeypatch
):
    path = tmp_path / "checkpoint.json"
    serialize.save(Direction.CAUSE, path)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(MissingOptionalDependenciesError, match=r"pyphi\[parquet\]"):
        serialize.save(single_axis_sweep, path)
    assert serialize.load(path) is Direction.CAUSE
    saved = Path(__file__).parents[1] / "data/serialize/rc3_fig1a_sia_sweep.json.gz"
    with pytest.raises(MissingOptionalDependenciesError, match=r"pyphi\[parquet\]"):
        serialize.load(saved)


# The IIT 4.0 (2023) Fig. 1A substrate; (1, 0, 0) is reachable.
FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)


@pytest.fixture(scope="module")
def optimization_result():
    axis = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with config.override(**presets.iit4_2023, progress_bars=False):
        return optimize(
            axis,
            (1, 0, 0),
            [(0.2, 1.2)],
            seed=5,
            popsize=4,
            maxiter=3,
            parallel=False,
        )


def _assert_optimization_equal(a, b):
    assert isinstance(b, OptimizationResult)
    np.testing.assert_array_equal(a.best_params, b.best_params)
    assert a.best_objective == b.best_objective or (
        math.isnan(a.best_objective) and math.isnan(b.best_objective)
    )
    assert a.best_substrate == b.best_substrate
    assert a.best_sia == b.best_sia
    pd.testing.assert_frame_equal(a.trajectory, b.trajectory)
    assert a.bounds == b.bounds
    assert a.seed == b.seed
    assert a.goal == b.goal
    assert a.quantity_name == b.quantity_name
    assert a.settings == b.settings
    assert a.config_snapshot == b.config_snapshot
    assert a.n_evaluations == b.n_evaluations
    assert a.n_unreachable == b.n_unreachable


@pytest.mark.usefixtures("parquet")
class TestOptimizationResultRoundTrip:
    @pytest.mark.parametrize("fmt", ["json", "msgpack"])
    def test_round_trip(self, optimization_result, fmt):
        assert optimization_result.best_sia is not None  # precondition
        data = serialize.dumps(optimization_result, format=fmt)
        _assert_optimization_equal(
            optimization_result, serialize.loads(data, format=fmt)
        )

    def test_save_load_path(self, optimization_result, tmp_path):
        path = tmp_path / "run.mpk.gz"
        optimization_result.save(path)
        _assert_optimization_equal(optimization_result, OptimizationResult.load(path))

    def test_all_unreachable_nan_round_trips(self):
        # An unreachable objective and the all-None and all-NaN trajectory
        # columns survive.
        n = 2
        trajectory = pd.DataFrame(
            {
                "eval": [0, 1],
                "generation": [0, 0],
                "p0": [0.1, 0.9],
                "objective": [math.nan] * n,
                "reachable": [False] * n,
                "partition": [None] * n,
                "cause_state": [None] * n,
                "effect_state": [None] * n,
                "partition_margin": [math.nan] * n,
                "cause_state_margin": [math.nan] * n,
                "effect_state_margin": [math.nan] * n,
            }
        )
        result = OptimizationResult(
            best_params=np.array([0.1]),
            best_objective=math.nan,
            best_substrate=examples.basic_substrate(),
            best_sia=None,
            trajectory=trajectory,
            bounds=[(0.0, 1.0)],
            seed=1,
            goal="maximize",
            quantity_name="signed_normalized_phi",
            settings={
                "backend": "scipy.differential_evolution",
                "popsize": 4,
                "maxiter": 3,
                "tol": 0.01,
            },
            config_snapshot={"precision": 13, "formalism": None},
            n_evaluations=n,
            n_unreachable=n,
        )
        for fmt in ["json", "msgpack"]:
            back = serialize.loads(serialize.dumps(result, format=fmt), format=fmt)
            assert math.isnan(back.best_objective)
            assert back.best_sia is None
            _assert_optimization_equal(result, back)


# Written by PyPhi 2.0.0rc3 (``SweepResult.save`` / ``OptimizationResult.save``
# on the Fig. 1A substrate under the IIT_4_0_2026 preset), before sweep tables
# became long-format and before ``optimize`` renamed ``direction`` to ``goal``.
RC3_DATA = Path(__file__).parents[1] / "data" / "serialize"


@pytest.mark.usefixtures("parquet")
class TestRC3Files:
    def _fresh(self, compute, subsets):
        with config.override(**presets.iit4_2026, progress_bars=False):
            return sweep(
                examples.iit4_2023_fig1a_substrate(),
                states=[(0, 1, 1), (1, 0, 0)],
                subsets=subsets,
                formalisms=["IIT_4_0_2026"],
                compute=compute,
                parallel=False,
            )

    def test_multi_index_ces_sweep_loads_long_format(self):
        # rc3 indexed this table by (subset, state) and its rows had no
        # big_phi or sum_phi_d.
        loaded = SweepResult.load(RC3_DATA / "rc3_fig1a_ces_sweep.json.gz")
        fresh = self._fresh("ces", [(0, 1, 2), (0, 1)])
        assert isinstance(loaded.df.index, pd.RangeIndex)
        assert {"subset", "state", "big_phi", "sum_phi_d"} <= set(loaded.df.columns)
        # The old artifact contains neither model identity nor evidence of
        # the winning reading. Loading it must not certify either.
        absent = [
            "system_fingerprint",
            "search_domain",
            "reading_selection",
            "reading_status",
            "composition_certified",
            "mechanism_mip_search",
        ]
        assert loaded.df[absent].isna().all().all()
        assert fresh.df[absent].notna().all().all()
        pd.testing.assert_frame_equal(
            loaded.df, fresh.df.assign(**dict.fromkeys(absent))
        )
        assert loaded.skipped == fresh.skipped

    def test_single_index_sia_sweep_loads_long_format(self):
        # rc3 indexed this table by state alone.
        loaded = SweepResult.load(RC3_DATA / "rc3_fig1a_sia_sweep.json.gz")
        fresh = self._fresh("sia", "full")
        assert isinstance(loaded.df.index, pd.RangeIndex)
        absent = ["system_fingerprint", "search_domain"]
        assert loaded.df[absent].isna().all().all()
        assert fresh.df[absent].notna().all().all()
        pd.testing.assert_frame_equal(
            loaded.df, fresh.df.assign(**dict.fromkeys(absent))
        )
        # Recomputed φ can differ from the stored value in the last bits
        # across platforms.
        assert [r.phi for r in loaded.results] == pytest.approx(
            [r.phi for r in fresh.results], abs=1e-12
        )

    def test_optimization_direction_loads_as_goal(self):
        loaded = OptimizationResult.load(RC3_DATA / "rc3_fig1a_optimization.json.gz")
        assert loaded.goal == "minimize"
        assert loaded.quantity_name == "signed_normalized_phi"
        back = serialize.loads(serialize.dumps(loaded))
        _assert_optimization_equal(loaded, back)


@pytest.mark.usefixtures("parquet")
class TestTrajectoryAnalysisRoundTrip:
    @pytest.mark.parametrize("compute", ["sia", "ces", "full", "distinctions"])
    @pytest.mark.parametrize("fmt", ["json", "msgpack"])
    def test_round_trip(self, compute, fmt):
        sub = examples.basic_substrate()
        states = [(1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 0)]
        with config.override(**presets.iit4_2026, progress_bars=False):
            tr = pyphi.analyze_trajectory(
                sub, states, compute=compute, on_unreachable="skip", parallel=False
            )
        assert tr.skipped == ((0, 1, 0),)
        back = serialize.loads(serialize.dumps(tr, format=fmt), format=fmt)
        assert back == tr
        assert back.results == tr.results
        pd.testing.assert_frame_equal(back.to_pandas(), tr.to_pandas())

    def test_save_load_and_scalar_callable_and_empty(self, tmp_path):
        sub = examples.basic_substrate()
        states = [(1, 0, 0), (0, 1, 0), (1, 0, 0)]
        with config.override(**presets.iit4_2026, progress_bars=False):
            tr = pyphi.analyze_trajectory(
                sub,
                states,
                compute=lambda s: float(s.sia().phi),
                on_unreachable="skip",
                parallel=False,
            )
            empty = pyphi.analyze_trajectory(sub, [], compute="sia", parallel=False)
        path = tmp_path / "traj.mpk.gz"
        tr.save(path)
        loaded = pyphi.load(path)
        assert loaded == tr
        assert serialize.loads(serialize.dumps(empty)) == empty
