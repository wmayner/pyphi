"""Tests for the script-facing provenance writers."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from pyphi import provenance


class TestFormatStem:
    def test_params_in_insertion_order(self):
        assert (
            provenance.format_stem("study", {"seed": 42, "trials": 60})
            == "study_seed42_trials60"
        )

    def test_float_dot_becomes_p(self):
        assert provenance.format_stem("study", {"noise": 0.7}) == "study_noise0p7"

    def test_unsafe_characters_sanitized(self):
        assert provenance.format_stem("study", {"tag": "a/b c"}) == "study_taga-b-c"

    def test_run_label_appended(self):
        assert (
            provenance.format_stem("study", {"seed": 1}, "post_reduction")
            == "study_seed1_post_reduction"
        )

    def test_no_params(self):
        assert provenance.format_stem("study") == "study"


class TestUniquePath:
    def test_fresh_path(self, tmp_path):
        assert provenance.unique_path(tmp_path, "run", ".json") == tmp_path / "run.json"

    def test_versions_on_collision(self, tmp_path):
        (tmp_path / "run.json").touch()
        assert (
            provenance.unique_path(tmp_path, "run", ".json") == tmp_path / "run_v2.json"
        )
        (tmp_path / "run_v2.json").touch()
        assert (
            provenance.unique_path(tmp_path, "run", ".json") == tmp_path / "run_v3.json"
        )

    def test_creates_directory(self, tmp_path):
        target = tmp_path / "a" / "b"
        provenance.unique_path(target, "run", ".json")
        assert target.is_dir()


class TestSaveJson:
    def test_envelope_and_numpy_values(self, tmp_path):
        path = provenance.save_json(
            {"phi": np.float64(0.5), "counts": np.arange(3)},
            tmp_path,
            "study",
            params={"seed": 42},
        )
        assert path == tmp_path / "study_seed42.json"
        document = json.loads(path.read_text())
        assert document["data"] == {"phi": 0.5, "counts": [0, 1, 2]}
        assert document["params"] == {"seed": 42}
        assert document["provenance"]["seed"] == 42
        assert document["provenance"]["pyphi_version"]
        assert document["provenance"]["timestamp"]

    def test_explicit_seed_overrides_params(self, tmp_path):
        path = provenance.save_json({}, tmp_path, "study", params={"seed": 42}, seed=7)
        assert json.loads(path.read_text())["provenance"]["seed"] == 7

    def test_note_stored(self, tmp_path):
        path = provenance.save_json({}, tmp_path, "study", note="pilot run")
        assert json.loads(path.read_text())["provenance"]["note"] == "pilot run"

    def test_unserializable_payload_raises(self, tmp_path):
        with pytest.raises(TypeError, match="not JSON serializable"):
            provenance.save_json({"bad": object()}, tmp_path, "study")

    def test_no_clobber(self, tmp_path):
        first = provenance.save_json({"x": 1}, tmp_path, "study", params={"seed": 1})
        second = provenance.save_json({"x": 2}, tmp_path, "study", params={"seed": 1})
        assert second == tmp_path / "study_seed1_v2.json"
        assert json.loads(first.read_text())["data"] == {"x": 1}


class TestSaveNpz:
    def test_arrays_round_trip_with_metadata(self, tmp_path):
        arrays = {"phis": np.linspace(0, 1, 5), "states": np.eye(2)}
        path = provenance.save_npz(arrays, tmp_path, "study", params={"seed": 3})
        assert path == tmp_path / "study_seed3.npz"
        with np.load(path, allow_pickle=False) as npz:
            assert set(npz.files) == {*arrays, "_provenance", "_params"}
            np.testing.assert_array_equal(npz["phis"], arrays["phis"])
            np.testing.assert_array_equal(npz["states"], arrays["states"])
        metadata = provenance.read_metadata(path)
        assert metadata["params"] == {"seed": 3}
        assert metadata["provenance"]["seed"] == 3

    def test_reserved_names_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="reserved"):
            provenance.save_npz({"_provenance": np.zeros(1)}, tmp_path, "study")

    def test_names_are_archive_entries_and_nonfinite_array_data_survives(self, tmp_path):
        arrays = {
            "file": np.array([-np.inf, np.nan, np.inf]),
            "allow_pickle": np.arange(12).reshape(3, 4).T,
        }
        path = provenance.save_npz(arrays, tmp_path, "study")
        with np.load(path, allow_pickle=False) as archive:
            for name, array in arrays.items():
                np.testing.assert_array_equal(archive[name], array)

    def test_truncated_name_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="null byte"):
            provenance.save_npz({"x\0y": np.zeros(1)}, tmp_path, "study")
        assert not list(tmp_path.iterdir())


class TestSaveDataframe:
    def test_round_trip_and_metadata(self, tmp_path):
        pytest.importorskip("pyarrow")
        df = pd.DataFrame(
            {"phi": [0.1, 0.2], "n": [3, 4]},
            index=pd.Index(["a", "b"], name="system"),
        )
        path = provenance.save_dataframe(df, tmp_path, "study", params={"seed": 9})
        assert path == tmp_path / "study_seed9.parquet"
        pd.testing.assert_frame_equal(pd.read_parquet(path), df)
        metadata = provenance.read_metadata(path)
        assert metadata["provenance"]["seed"] == 9
        assert metadata["params"] == {"seed": 9}


class TestReadMetadata:
    def test_json_metadata(self, tmp_path):
        path = provenance.save_json({"x": 1}, tmp_path, "study", params={"seed": 5})
        metadata = provenance.read_metadata(path)
        assert metadata["params"] == {"seed": 5}
        assert metadata["provenance"]["seed"] == 5
        assert "pyphi_version" in metadata["provenance"]

    def test_plain_json_rejected(self, tmp_path):
        path = tmp_path / "plain.json"
        path.write_text('{"x": 1}')
        with pytest.raises(ValueError, match="no pyphi provenance"):
            provenance.read_metadata(path)

    def test_unknown_suffix_rejected(self, tmp_path):
        path = tmp_path / "file.csv"
        path.touch()
        with pytest.raises(ValueError, match="unrecognized suffix"):
            provenance.read_metadata(path)


def test_writers_accept_seed_none(tmp_path):
    """params={"seed": None} must not crash the provenance writers."""
    from pyphi.provenance import save_json

    path = save_json({"x": 1}, tmp_path, "out", params={"seed": None})
    assert path.exists()


def _no_hard_links(*_args, **_kwargs):
    raise PermissionError(1, "Operation not permitted")


@pytest.mark.parametrize("hard_links", [True, False])
@pytest.mark.parametrize("kind", ["json", "npz", "dataframe"])
def test_simultaneous_publication_preserves_each_run(
    tmp_path, monkeypatch, kind, hard_links
):
    if kind == "dataframe":
        pytest.importorskip("pyarrow")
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

    def write(i):
        if kind == "json":
            data = {"i": i}
        elif kind == "npz":
            data = {"i": np.array(i)}
        else:
            data = pd.DataFrame({"i": [i]})
        return getattr(provenance, f"save_{kind}")(data, tmp_path, "run", note=str(i))

    monkeypatch.setattr(provenance, "unique_path", choose_together)
    with ThreadPoolExecutor(2) as workers:
        paths = list(workers.map(write, (0, 1)))
    assert {p.stem for p in paths} == {"run", "run_v2"}
    assert set(tmp_path.iterdir()) == set(paths)
    for i, path in enumerate(paths):
        assert provenance.read_metadata(path)["provenance"]["note"] == str(i)
        if kind == "json":
            assert json.loads(path.read_bytes())["data"]["i"] == i
        elif kind == "npz":
            with np.load(path) as data:
                assert data["i"].item() == i
        else:
            assert pd.read_parquet(path)["i"].tolist() == [i]


def test_npz_error_leaves_no_partial_run(tmp_path):
    with pytest.raises(ValueError):
        provenance.save_npz({"data": np.array([object()])}, tmp_path, "run")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", [float("nan"), np.inf, -np.inf])
def test_experiment_json_rejects_nonfinite_data_and_metadata(value, tmp_path):
    with pytest.raises(ValueError, match="JSON"):
        provenance.save_json({"data": np.array([value])}, tmp_path, "run")
    with pytest.raises(ValueError, match="JSON"):
        provenance.save_npz({}, tmp_path, "run", params={"p": value})
    assert list(tmp_path.iterdir()) == []
