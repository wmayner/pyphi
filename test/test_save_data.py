"""Saving the data of a script with :func:`pyphi.provenance.save_data`."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyphi import provenance
from pyphi.provenance import read_metadata
from pyphi.provenance import save_data

FORMATS = ["json", "npz", "parquet"]


def _data(format, value):
    """Return data for a file format that contains a number."""
    if format == "json":
        return {"value": value}
    if format == "npz":
        return {"value": np.array(value)}
    pytest.importorskip("pyarrow")
    return pd.DataFrame({"value": [value]})


def _value(path):
    """Return this number from a file, without the help of PyPhi."""
    if path.suffix == ".json":
        return json.loads(path.read_bytes())["data"]["value"]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            return arrays["value"].item()
    return pd.read_parquet(path)["value"].item()


# ---- names ----


@pytest.mark.parametrize(
    ("params", "run_label", "stem"),
    [
        (None, None, "study"),
        ({"trials": 60, "seed": 42}, None, "study_trials60_seed42"),
        ({"noise": 0.7}, None, "study_noise0p7"),
        ({"tag": "a/b c"}, None, "study_taga-b-c"),
        ({"seed": 1}, "post_reduction", "study_seed1_post_reduction"),
    ],
)
def test_format_stem(params, run_label, stem):
    assert provenance.format_stem("study", params, run_label) == stem


def test_long_parameters_are_shortened_in_the_name_only(tmp_path):
    """They must not keep the data of a finished computation from being saved."""
    params = {"grid": np.linspace(0, 1, 101).tolist(), "seed": 42}
    path = save_data({}, tmp_path, "study", params=params)
    assert path.name == "study_grid-0p0--0p01--0p02--0p03--0p04--0p_seed42.json"
    assert read_metadata(path)["params"] == params
    params |= {f"parameter{i}": i for i in range(100)}
    path = save_data({}, tmp_path, "study", params=params, run_label="pilot")
    assert path.name.endswith("_pilot.json")
    assert read_metadata(path)["params"] == params


def test_the_name_of_a_file_has_no_folder(tmp_path):
    with pytest.raises(ValueError, match="without a folder"):
        save_data({}, tmp_path, "sub/study")


def test_unique_path_gives_a_name_that_is_free(tmp_path):
    folder = tmp_path / "a" / "b"
    for name in ("run.json", "run_v2.json", "run_v3.json"):
        path = provenance.unique_path(folder, "run", ".json")
        assert path == folder / name
        path.touch()


# ---- files ----


@pytest.mark.parametrize("format", FORMATS)
def test_a_file_has_the_data_the_parameters_and_the_provenance(tmp_path, format):
    params = {"seed": 42, "trials": 60}
    data = _data(format, 0.5)
    path = save_data(data, tmp_path, "study", format=format, params=params, note="x")
    assert path == tmp_path / f"study_seed42_trials60.{format}"
    assert _value(path) == 0.5
    metadata = read_metadata(path)
    assert metadata["params"] == params
    record = metadata["provenance"]
    assert (record["seed"], record["note"]) == (42, "x")
    assert record["pyphi_version"]
    assert record["timestamp"]


@pytest.mark.parametrize("format", FORMATS)
def test_an_existing_file_is_not_replaced(tmp_path, format):
    paths = [save_data(_data(format, i), tmp_path, "x", format=format) for i in range(3)]
    assert [path.stem for path in paths] == ["x", "x_v2", "x_v3"]
    assert [_value(path) for path in paths] == [0, 1, 2]


@pytest.mark.parametrize(
    ("options", "seed"),
    [
        ({"params": {"seed": np.int64(3)}}, 3),
        ({"params": {"seed": 3}, "seed": 0}, 0),
        ({"params": {"seed": None}}, None),
        ({}, None),
    ],
)
def test_the_seed_can_be_one_of_the_parameters(tmp_path, options, seed):
    path = save_data({}, tmp_path, "study", **options)
    assert read_metadata(path)["provenance"]["seed"] == seed


def test_json_takes_numpy_values_mappings_and_paths(tmp_path):
    record = provenance.Provenance.capture(estimator={"n": 3})
    data = {
        "phi": np.float64(0.5),
        "counts": np.arange(3),
        "estimator": record.estimator,
        "source": Path("a/b"),
    }
    path = save_data(data, tmp_path, "study")
    expected = {"phi": 0.5, "counts": [0, 1, 2], "estimator": {"n": 3}, "source": "a/b"}
    assert json.loads(path.read_text())["data"] == expected


def test_npz_keeps_arrays_whatever_their_names(tmp_path):
    arrays = {
        "file": np.array([-np.inf, np.nan, np.inf]),
        "allow_pickle": np.arange(12).reshape(3, 4).T,
    }
    path = save_data(arrays, tmp_path, "study", format="npz")
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == {*arrays, "_provenance", "_params"}
        for name, array in arrays.items():
            np.testing.assert_array_equal(saved[name], array)


def test_parquet_keeps_the_index(tmp_path):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"n": [3, 4]}, index=pd.Index(["a", "b"], name="system"))
    path = save_data(df, tmp_path, "study", format="parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), df)


@pytest.mark.parametrize(
    ("format", "data", "params", "error", "message"),
    [
        ("json", {"x": object()}, {}, TypeError, "not JSON serializable"),
        ("json", {"x": np.array([np.nan])}, {}, ValueError, "JSON"),
        ("npz", {}, {"x": np.inf}, ValueError, "JSON"),
        ("npz", {"x": np.array([object()])}, {}, ValueError, "allow_pickle"),
        ("npz", {"_params": np.zeros(1)}, {}, ValueError, "begin with '_'"),
        ("npz", {"x\0y": np.zeros(1)}, {}, ValueError, "null byte"),
        ("csv", {}, {}, ValueError, "'json', 'npz' or 'parquet'"),
    ],
)
def test_what_cannot_be_saved_leaves_no_file(
    tmp_path, format, data, params, error, message
):
    with pytest.raises(error, match=message):
        save_data(data, tmp_path, "study", format=format, params=params)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("format", FORMATS)
def test_files_without_a_record_are_refused(tmp_path, format):
    data = _data(format, 1)
    path = tmp_path / f"other.{format}"
    if format == "json":
        path.write_text(json.dumps(data))
    elif format == "npz":
        np.savez(path, **data)
    else:
        data.to_parquet(path)
    with pytest.raises(ValueError, match="no pyphi provenance"):
        read_metadata(path)


def test_files_with_another_suffix_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unrecognized suffix"):
        read_metadata(tmp_path / "file.csv")


def _no_hard_links(*_args, **_kwargs):
    raise PermissionError(1, "Operation not permitted")


@pytest.mark.parametrize("hard_links", [True, False])
@pytest.mark.parametrize("format", FORMATS)
def test_simultaneous_writers_get_different_files(
    tmp_path, monkeypatch, format, hard_links
):
    if not hard_links:
        # As on FAT and some network drives.
        monkeypatch.setattr("os.link", _no_hard_links)
    # Force the first lookup in each thread to see the same free name.
    choose = provenance.unique_path
    ready = threading.Barrier(2)

    def choose_together(*args, **kwargs):
        path = choose(*args, **kwargs)
        if path.stem == "run":
            ready.wait(timeout=10)
        return path

    monkeypatch.setattr(provenance, "unique_path", choose_together)
    data = [_data(format, i) for i in range(2)]
    with ThreadPoolExecutor(2) as workers:
        paths = list(
            workers.map(lambda x: save_data(x, tmp_path, "run", format=format), data)
        )
    assert {path.stem for path in paths} == {"run", "run_v2"}
    assert set(tmp_path.iterdir()) == set(paths)
    assert [_value(path) for path in paths] == [0, 1]
