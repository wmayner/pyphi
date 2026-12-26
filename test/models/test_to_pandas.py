"""Tests for the unified to_pandas labeled-export convention."""

import numpy as np
import pandas as pd
import pytest

from pyphi import examples
from pyphi.direction import Direction
from pyphi.labels import UnitLabels
from pyphi.models.pandas import distribution_rows
from pyphi.models.pandas import records_to_frame
from pyphi.models.pandas import state_multiindex
from pyphi.utils import all_states


def _one_row(frame):
    """The single row of a single object's ``to_pandas()`` frame."""
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 1
    return frame.iloc[0]


def test_state_multiindex_binary():
    labels = UnitLabels(("A", "B"), (0, 1))
    mi = state_multiindex(labels, (0, 1))
    assert list(mi.names) == ["A", "B"]
    assert list(mi) == list(all_states(2))


def test_state_multiindex_kary():
    labels = UnitLabels(("A", "B"), (0, 1))
    mi = state_multiindex(labels, (0, 1), alphabet=(3, 2))
    assert list(mi) == list(all_states((3, 2)))


def test_distribution_rows_binary():
    # shape (2, 2) over purview (0, 1); flatten is little-endian (order="F")
    rep = np.array([[0.1, 0.4], [0.1, 0.4]])
    rows = distribution_rows(Direction.CAUSE, "repertoire", (0, 1), rep, None)
    assert [r["state"] for r in rows] == list(all_states((2, 2)))
    assert rows[0] == {
        "direction": "CAUSE",
        "kind": "repertoire",
        "purview": (0, 1),
        "state": (0, 0),
        "probability": 0.1,
    }
    assert sum(r["probability"] for r in rows) == pytest.approx(1.0)


def test_distribution_rows_asymmetric_pins_flatten_order():
    """Pin state-to-probability pairs on an asymmetric repertoire.

    The binary fixture above is symmetric along axis 0, so a C-order
    (big-endian) flatten flip would pass it unnoticed; these pins fail
    for any axis-order or endianness mistake.
    """
    rep = np.array([[0.1, 0.2], [0.3, 0.4]])
    rows = distribution_rows(Direction.CAUSE, "repertoire", (0, 1), rep, None)
    by_state = {r["state"]: r["probability"] for r in rows}
    assert by_state == {
        (0, 0): pytest.approx(0.1),
        (1, 0): pytest.approx(0.3),  # first purview unit varies fastest
        (0, 1): pytest.approx(0.2),
        (1, 1): pytest.approx(0.4),
    }


@pytest.mark.parametrize("shape", [(2,), (1, 1, 2)])
def test_distribution_rows_use_only_purview_axes(shape):
    """Compact and full-rank repertoires name the same states on unit 2."""
    rep = np.array([0.25, 0.75]).reshape(shape)
    rows = distribution_rows(Direction.EFFECT, "repertoire", (2,), rep)
    assert [(r["state"], r["probability"]) for r in rows] == [
        ((0,), 0.25),
        ((1,), 0.75),
    ]


def test_distribution_rows_kary_states():
    rep = np.arange(6, dtype=float).reshape(3, 2)
    rep = rep / rep.sum()
    rows = distribution_rows(Direction.EFFECT, "repertoire", (0, 1), rep, None)
    assert [r["state"] for r in rows] == list(all_states((3, 2)))
    assert all(r["direction"] == "EFFECT" for r in rows)


def test_distribution_rows_none_is_empty():
    assert distribution_rows(Direction.CAUSE, "repertoire", (0,), None, None) == []


def test_single_object_is_a_one_row_frame_in_record_order():
    from pyphi.models.pandas import ToPandasMixin

    class Record(ToPandasMixin):
        def _pandas_record(self):
            return {"phi": 0.5, "mechanism": ("A",)}

    frame = Record().to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["phi", "mechanism"]
    assert isinstance(frame.index, pd.RangeIndex)
    assert len(frame) == 1


def test_records_to_frame_empty_has_columns():
    frame = records_to_frame([], index="mechanism", columns=["mechanism", "phi"])
    assert frame.index.name == "mechanism"
    assert list(frame.columns) == ["phi"]


@pytest.fixture(scope="module")
def basic_ces():
    return examples.basic_system().ces()


def test_distinction_to_pandas_is_labeled_series(basic_ces):
    distinction = next(iter(basic_ces.distinctions))
    series = _one_row(distinction.to_pandas())
    assert {
        "phi",
        "mechanism",
        "mechanism_state",
        "cause_purview",
        "effect_purview",
    } <= set(series.index)
    # units render as label strings, never raw ints
    assert all(isinstance(label, str) for label in series["mechanism"])


def test_mice_to_pandas_is_labeled_series(basic_ces):
    mice = next(iter(basic_ces.distinctions)).cause
    series = _one_row(mice.to_pandas())
    assert all(isinstance(label, str) for label in series["mechanism"])
    assert str(series["direction"]) == "CAUSE"


def test_ria_to_pandas_is_labeled_series(basic_ces):
    ria = next(iter(basic_ces.distinctions)).cause.ria
    series = _one_row(ria.to_pandas())
    assert all(isinstance(label, str) for label in series["purview"])
    assert series["direction"] in ("CAUSE", "EFFECT")


def test_mice_frame_holds_plain_values(basic_ces):
    mice = next(iter(basic_ces.distinctions)).cause
    series = _one_row(mice.to_pandas())
    assert series["specified_state"] == tuple(mice.specified_state.state)
    assert series["intrinsic_specification"] == pytest.approx(
        float(mice.specified_state.intrinsic_specification)
    )


@pytest.mark.usefixtures("parquet")
def test_mice_frame_writes_to_parquet(basic_ces):
    import io

    mice = next(iter(basic_ces.distinctions)).cause
    mice.to_pandas().to_parquet(io.BytesIO())


def test_distinctions_to_pandas_dataframe(basic_ces):
    distinctions = basic_ces.distinctions
    frame = distinctions.to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert isinstance(frame.index, pd.RangeIndex)
    assert list(frame.columns) == [
        "phi",
        "mechanism",
        "mechanism_state",
        "cause_purview",
        "cause_state",
        "effect_purview",
        "effect_state",
    ]
    assert len(frame) == len(distinctions)
    # the mechanism column holds labeled mechanisms (tuples of label strings)
    first_mechanism = frame["mechanism"].iloc[0]
    assert all(isinstance(label, str) for label in first_mechanism)


def test_empty_distinctions_to_pandas_has_schema():
    from pyphi.models.distinctions import ResolvedDistinctions

    frame = ResolvedDistinctions([]).to_pandas()
    assert isinstance(frame.index, pd.RangeIndex)
    assert list(frame.columns) == [
        "phi",
        "mechanism",
        "mechanism_state",
        "cause_purview",
        "cause_state",
        "effect_purview",
        "effect_state",
    ]
    assert len(frame) == 0


def _make_state_spec(direction, purview):
    # full-shape repertoire over 2 binary nodes; purview drives the cardinality
    repertoire = np.array([[0.1, 0.4], [0.2, 0.3]])
    unconstrained = np.full((2, 2), 0.25)
    from pyphi.models.state_specification import StateSpecification

    return StateSpecification(
        direction=direction,
        purview=purview,
        state=(0, 0),
        intrinsic_specification=0.5,
        repertoire=repertoire,
        unconstrained_repertoire=unconstrained,
    )


def test_state_specification_to_pandas_is_tidy():
    spec = _make_state_spec(Direction.CAUSE, (0, 1))
    frame = spec.to_pandas()
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == [
        "direction",
        "kind",
        "purview",
        "state",
        "probability",
    ]
    assert set(frame["kind"]) == {"repertoire", "unconstrained"}
    assert set(frame["direction"]) == {"CAUSE"}
    # 2 kinds x 4 states
    assert len(frame) == 8
    repertoire_rows = frame[frame["kind"] == "repertoire"]
    assert repertoire_rows["probability"].sum() == pytest.approx(1.0)


def test_system_state_specification_is_concat():
    from pyphi.models.state_specification import SystemStateSpecification

    cause = _make_state_spec(Direction.CAUSE, (0, 1))
    effect = _make_state_spec(Direction.EFFECT, (0, 1))
    system = SystemStateSpecification(cause=cause, effect=effect)
    frame = system.to_pandas()
    assert list(frame.columns) == [
        "direction",
        "kind",
        "purview",
        "state",
        "probability",
    ]
    assert set(frame["direction"]) == {"CAUSE", "EFFECT"}
    assert len(frame) == len(cause.to_pandas()) + len(effect.to_pandas())


def test_triggered_tpm_to_pandas_byte_identical():
    from pyphi.matching.triggered_tpm import TriggeredTPM

    labels = UnitLabels(("A", "B", "C"), (0, 1, 2))
    sensory = (0,)
    system = (1, 2)
    array = np.random.default_rng(0).random((2, 2, 2))
    array /= array.sum(axis=(1, 2), keepdims=True)
    ttpm = TriggeredTPM(
        array=array,
        sensory_indices=sensory,
        system_indices=system,
        unit_labels=labels,
    )

    result = ttpm.to_pandas()

    # expected via the explicit (pre-consolidation) construction
    sensory_states = list(all_states(len(sensory)))
    system_states = list(all_states(len(system)))
    expected = pd.DataFrame(
        [[array[x + s] for s in system_states] for x in sensory_states],
        index=pd.MultiIndex.from_tuples(sensory_states, names=["A"]),
        columns=pd.MultiIndex.from_tuples(system_states, names=["B", "C"]),
    )

    pd.testing.assert_frame_equal(result, expected)
    assert list(result.index.names) == ["A"]
    assert list(result.columns.names) == ["B", "C"]


def test_label_carrying_types_never_emit_raw_int_units(basic_ces):
    """Every label-carrying export renders units as label strings, and no
    export has dotted-path (json_normalize) columns."""
    distinction = next(iter(basic_ces.distinctions))
    series_exports = [
        distinction.to_pandas(),
        distinction.cause.to_pandas(),
        distinction.cause.ria.to_pandas(),
    ]
    for frame in series_exports:
        series = _one_row(frame)
        assert not any("." in str(label) for label in series.index)

    frame = basic_ces.distinctions.to_pandas()
    assert not any("." in str(column) for column in frame.columns)
    for mechanism in frame["mechanism"]:
        assert all(isinstance(label, str) for label in mechanism)


def test_base_to_pandas_raises_for_unimplemented():
    from pyphi.models.pandas import ToPandasMixin

    class Unimplemented(ToPandasMixin):
        pass

    with pytest.raises(NotImplementedError, match="Unimplemented"):
        Unimplemented().to_pandas()
