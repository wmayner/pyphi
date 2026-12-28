"""Files: their formats, interrupted writes, damage, and what can't be saved or loaded."""

from __future__ import annotations

import gzip
import io
import json
import stat
import subprocess
import sys
import zlib
from contextlib import contextmanager
from typing import Any

import msgspec
import numpy as np
import pandas as pd
import pytest

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import _files
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.labels import UnitLabels
from pyphi.warnings import PyPhiWarning
from test.compare import differences
from test.serialize import samples


@pytest.fixture(scope="module")
def sia():
    with config.override(**pyphi.iit4_2023):
        return examples.basic_system().sia()


# ---- Names, formats and file objects ----


@pytest.mark.parametrize(
    ("name", "format", "written", "compressed"),
    [
        ("a.json", None, "json", False),
        ("a.msgpack", None, "msgpack", False),
        ("a.mpk", None, "msgpack", False),
        ("a.dat", None, "json", False),
        ("a.json", "msgpack", "msgpack", False),
        ("a.json.gz", None, "json", True),
        ("a.mpk.gz", None, "msgpack", True),
        ("a.gz", None, "json", True),
        ("a.json.gz", "msgpack", "msgpack", True),
    ],
)
def test_the_name_of_a_file_decides_its_format(
    tmp_path, sia, name, format, written, compressed
):
    pyphi.save(sia, tmp_path / name, format=format)
    assert pyphi.load(tmp_path / name, format=format) == sia
    data = (tmp_path / name).read_bytes()
    assert data.startswith(b"\x1f\x8b") == compressed
    data = gzip.decompress(data) if compressed else data
    assert serialize.loads(data, format=written) == sia


def test_file_objects_hold_json(sia):
    stream = io.BytesIO()
    pyphi.save(sia, stream)
    assert serialize.loads(stream.getvalue()) == sia
    stream.seek(0)
    assert pyphi.load(stream) == sia


def test_the_load_method_of_a_class_checks_the_type(tmp_path, sia):
    substrate = examples.basic_substrate()
    substrate.save(tmp_path / "substrate.json")
    assert Substrate.load(tmp_path / "substrate.json") == substrate
    sia.save(tmp_path / "sia.json")
    with pytest.raises(TypeError, match="Substrate"):
        Substrate.load(tmp_path / "sia.json")


# ---- Replacing a file ----


def test_an_interrupted_write_keeps_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    serialize.save(1.0, path)
    original = path.read_bytes()
    fdopen = _files.os.fdopen

    @contextmanager
    def failing_stream(*args, **kwargs):
        with fdopen(*args, **kwargs) as stream:

            class Interrupted:
                def write(self, data):
                    stream.write(data[:20])
                    raise OSError("interrupted write")

            yield Interrupted()

    monkeypatch.setattr(_files.os, "fdopen", failing_stream)
    with pytest.raises(OSError, match="interrupted write"):
        serialize.save(2.0, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_an_interrupted_compressed_write_keeps_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "result.json.gz"
    serialize.save(1.0, path)
    original = path.read_bytes()
    write = gzip.GzipFile.write

    def fail_after_prefix(stream, data):
        write(stream, data[:8])
        raise OSError("interrupted write")

    monkeypatch.setattr(gzip.GzipFile, "write", fail_after_prefix)
    with pytest.raises(OSError, match="interrupted write"):
        serialize.save(2.0, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_a_file_can_be_written_twice_at_the_same_time(tmp_path):
    path = tmp_path / "result"

    def write_during_another(stream):
        stream.write(b"first")
        _files.write_atomic(path, lambda other: other.write(b"second"))
        assert path.read_bytes() == b"second"

    _files.write_atomic(path, write_during_another)
    assert path.read_bytes() == b"first"
    assert list(tmp_path.iterdir()) == [path]


def test_replacing_a_file_keeps_its_permissions_and_links(tmp_path):
    path = tmp_path / "checkpoint.mpk"
    serialize.save(1.0, path)
    path.chmod(0o640)
    # Windows exposes only the read-only flag through chmod. Compare the
    # actual permissions before and after replacing the symlink target.
    mode = stat.S_IMODE(path.stat().st_mode)
    link = tmp_path / "current.mpk"
    link.symlink_to(path)
    serialize.save(2.0, link)
    assert link.is_symlink()
    assert serialize.load(path) == 2.0
    assert stat.S_IMODE(path.stat().st_mode) == mode


# ---- Arrays, tables and labels ----


@pytest.mark.parametrize(
    "array",
    [
        *(np.arange(6).reshape(2, 3).astype(code) for code in "?bhilqBHILQefdFD"),
        np.array(0.5),
        np.zeros((0, 3)),
        np.arange(24.0).reshape(2, 3, 4)[:, ::-2, 1:],
        np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        np.array([np.nan, -0.0, np.inf, 5e-324]),
        np.arange(3, dtype=">i4"),
    ],
    ids=lambda array: f"{array.dtype}{array.shape}",
)
@pytest.mark.parametrize("writeable", [True, False])
def test_arrays_keep_every_bit(array, writeable):
    expected = array.astype(array.dtype.newbyteorder("<"))  # the order of bytes in files
    expected.flags.writeable = array.flags.writeable = writeable
    for format in ("json", "msgpack"):
        loaded = serialize.loads(serialize.dumps(array, format=format), format=format)
        assert list(differences(expected, loaded)) == []


@pytest.mark.parametrize("values", [["a"], [None], ["2026-01-01"]])
def test_arrays_of_other_things_are_refused(values):
    kind = "datetime64[D]" if values[0] == "2026-01-01" else None
    with pytest.raises(TypeError, match=r"array\.tolist\(\)"):
        serialize.dumps([np.array(values, dtype=kind)])


COLUMNS = pd.DataFrame(
    {
        "phi": [0.5, np.nan, 1.25],
        "n": np.array([3, 4, 5], "i2"),
        "z": [1j, -0.0, 2],
        "day": pd.to_datetime(["2026-12-28", None, "1969-07-20"]),
        "state": [(1, 0), None, (0, 1)],
        "purviews": [((0,), (0, 1)), (), ((1,),)],
        "tied": [None, True, 1],
        "other": [{0, 1}, {"a": 1}, np.arange(3)],
    }
)
LEVELS = [["a", "a", "b"], [(0, 1), (0, 1, 2), (0, 1)]]
TABLES = {
    "whole": COLUMNS,
    "some rows": COLUMNS.iloc[1:],
    "reversed": COLUMNS.iloc[::-1],
    "no rows": COLUMNS.iloc[:0],
    "no columns": COLUMNS[[]],
    "index of tuples": COLUMNS.set_index("state"),
    "index of dates": COLUMNS.set_index("day"),
    "index with two levels": COLUMNS.set_axis(
        pd.MultiIndex.from_arrays(LEVELS, names=["name", None])
    ),
    "numbers as names": COLUMNS.set_axis(range(8), axis=1).rename_axis(columns="number"),
    "equal names": COLUMNS.set_axis(["a"] * 8, axis=1),
    "names with two levels": COLUMNS.iloc[:, :3].set_axis(
        pd.MultiIndex.from_arrays(LEVELS), axis=1
    ),
    "tuples as names": COLUMNS.iloc[:, :2].set_axis(
        pd.Index([(0,), (1,)], tupleize_cols=False), axis=1
    ),
}


@pytest.mark.parametrize("name", TABLES)
def test_tables_come_back_unchanged(name):
    table = TABLES[name]
    for format in ("json", "msgpack"):
        loaded = serialize.loads(serialize.dumps(table, format=format), format=format)
        pd.testing.assert_index_equal(loaded.index, table.index, exact=True)
        pd.testing.assert_index_equal(loaded.columns, table.columns, exact=True)
        assert list(loaded.dtypes) == list(table.dtypes)
        for i in range(table.shape[1]):
            before, after = table.iloc[:, i].tolist(), loaded.iloc[:, i].tolist()
            assert list(differences(before, after)) == []


@pytest.mark.parametrize("dtype", ["category", "Int64", "string"])
def test_columns_of_other_types_are_refused(dtype):
    table = pd.DataFrame({"kind": pd.Series([1, 2], dtype=dtype)})
    for refused in (table, table.set_index("kind")):
        with pytest.raises(TypeError, match=f"'kind' of a table has the type {dtype}"):
            serialize.dumps(refused)


def test_labels_can_be_replaced_when_loading(sia):
    labels = UnitLabels(("X", "Y", "Z"), (0, 1, 2))
    loaded = serialize.loads(serialize.dumps(sia), unit_labels=labels)
    assert loaded.unit_labels is loaded.cause.unit_labels is labels
    other = UnitLabels(("X",), (0,))
    assert serialize.loads(serialize.dumps(sia), unit_labels=other) == sia


def test_large_integers_and_enumerations_stay_the_same():
    for value in (10**5000, Direction.CAUSE):  # Python writes at most 4,300 digits
        assert serialize.loads(serialize.dumps(value)) == value


def test_numpy_numbers_become_python_numbers():
    numbers = [np.bool_(True), np.int64(7), np.float32(1.25), np.float64(-np.inf)]
    loaded = serialize.loads(serialize.dumps(numbers))
    assert list(map(repr, loaded)) == ["True", "7", "1.25", "-inf"]


def test_equal_labels_are_stored_once():
    # Each worker process returns results with labels of its own.
    labels = [UnitLabels(("A", "B"), (0, 1)) for _ in range(100)]
    assert serialize.dumps(labels).count(b"UnitLabels") == 1
    assert serialize.loads(serialize.dumps(labels)) == labels


def test_a_binary_unit_needs_one_number_per_state():
    n = 10
    rng = np.random.default_rng(7)
    substrate = Substrate(rng.uniform(size=(2**n, n)))
    encoded = serialize.dumps(substrate, format="msgpack")
    assert len(encoded) < 1.2 * (2**n * n * 8)


def test_loaded_systems_can_be_analyzed():
    *_, macro_system, _ = samples.complexes_and_macro_units()
    for system in (examples.basic_system(), macro_system):
        with config.override(**pyphi.iit4_2023):
            loaded = serialize.loads(serialize.dumps(system))
            assert loaded.ces() == system.ces()


def test_loading_does_not_apply_the_current_settings():
    # Under IIT 3.0, which fixes the other unit, the first can't have reached its state.
    substrate = Substrate(np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]]))
    with config.override(**pyphi.iit4_2023):
        analysis = pyphi.analyze(substrate, (1, 0), subset=(0,))
    with config.override(**pyphi.iit3):
        loaded = serialize.loads(serialize.dumps(analysis))
        with pytest.raises(StateUnreachableForwardsError):
            loaded.system.sia()
    assert list(differences(analysis, loaded)) == []


def test_threads_can_load_at_once(tmp_path):
    for name, obj in samples.one_of_each().items():
        if name != "DataFrame":
            serialize.save(obj, tmp_path / f"{name}.json")
    # Only a new process still has to import the classes.
    code = (
        "import sys, pyphi, concurrent.futures as cf; sys.setswitchinterval(1e-5)\n"
        "with cf.ThreadPoolExecutor(8) as pool: list(pool.map(pyphi.load, sys.argv[1:]))"
    )
    subprocess.run([sys.executable, "-c", code, *tmp_path.iterdir()], check=True)


# ---- What can't be saved ----


@pytest.mark.parametrize("thing", [object(), len, Substrate, iter([])])
def test_other_objects_are_refused(thing):
    with pytest.raises(TypeError, match=f"type {type(thing).__name__} can't be saved"):
        serialize.dumps({"a": [thing]})


def test_parts_of_a_structure_are_refused():
    with config.override(**pyphi.iit4_2023):
        structure = examples.basic_system().ces()
    fold = structure.fold([structure.distinctions[0]])
    with pytest.raises(NotImplementedError, match="structure"):
        serialize.dumps(fold)


# ---- What can't be loaded ----


def write(content: Any, format: int = serialize.FORMAT_VERSION) -> bytes:
    """Return a file with a correct checksum."""
    data = json.dumps(content).encode()
    document = serialize._Document(format, "9.9", zlib.crc32(data), msgspec.Raw(data))
    return msgspec.json.encode(document)


@pytest.mark.parametrize("format", ["json", "msgpack"])
def test_damaged_files_are_refused(sia, format):
    data = serialize.dumps(sia, format=format)
    for length in range(0, len(data), 97):
        with pytest.raises(ValueError):
            serialize.loads(data[:length], format=format)
    start = data.index(b"content")
    for bit in np.random.default_rng(0).integers(8 * start, 8 * len(data), 300):
        damaged = bytearray(data)
        damaged[bit // 8] ^= 1 << (bit % 8)
        with pytest.raises(ValueError):
            serialize.loads(bytes(damaged), format=format)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "not valid json"),
        (b"\x82\xa6format", "not valid json.*pass format='msgpack'"),
        (b'{"a": 1}', "not a file saved by pyphi.save"),
        (b'{"__version__": "1.2.0", "tpm": 1}', r"PyPhi 1\.x.*pyphi\.Substrate\("),
        (b'{"format_version": 2, "payload": 1.0}', "release candidate"),
        (write(1.0, format=7), "format 6, not 7; load it with a newer version"),
    ],
)
def test_other_files_are_named(data, message):
    with pytest.raises(ValueError, match=message):
        serialize.loads(data)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"type": "Popen", "args": "ls"}, "objects of the type 'Popen'"),
        ({"type": "RunnerUp", "__class__": 1}, "with the attribute '__class__'"),
        ({"type": "RunnerUp", "phi": {"Direction": "UP"}}, "Direction called 'UP'"),
        ({"type": "RunnerUp", "phi": {"eval": "1"}}, "objects of the type 'eval'"),
    ],
)
def test_unknown_names_come_from_a_newer_version(row, message):
    with pytest.raises(ValueError, match=f"{message}; load it with a newer version"):
        serialize.loads(write({"root": {"ref": 0}, "objects": [row]}))


ARRAY = {
    "type": "ndarray",
    "dtype": "<f8",
    "shape": [1],
    "data": {"bytes": "A" * 11 + "="},
}


ONE_ROW = [["range", {"list": [0, 1, 1]}]]
TABLE = {
    "type": "DataFrame",
    "data": [["float64", {"list": [0.5]}]],
    "index": ONE_ROW,
    "index_names": [None],
    "columns": ONE_ROW,
    "columns_names": [None],
}


@pytest.mark.parametrize(
    "content",
    [
        None,
        {},
        {"root": {"ref": 5}, "objects": []},
        {"root": {"list": [], "set": []}, "objects": []},
        {"root": {"int": "x"}, "objects": []},
        {"root": None, "objects": [ARRAY | {"shape": [2**40]}]},
        {"root": None, "objects": [ARRAY | {"dtype": "|O"}]},
        {"root": None, "objects": [ARRAY | {"dtype": "<M8[D]"}]},
        {"root": None, "objects": [TABLE | {"data": [["phi", {"list": [0.5]}]]}]},
        {"root": None, "objects": [TABLE | {"data": [["float64", {"list": [1, 2]}]]}]},
        {"root": None, "objects": [TABLE | {"columns": []}]},
    ],
)
def test_senseless_content_is_refused(content):
    for sensible in (ARRAY, TABLE):
        serialize.loads(write({"root": {"ref": 0}, "objects": [sensible]}))
    with pytest.raises(ValueError, match="can't read it"):
        serialize.loads(write(content))


def test_deeply_nested_content_is_refused():
    data = write({"root": None, "objects": []}).replace(
        b"null", b"[" * 100_000 + b"]" * 100_000
    )
    with pytest.raises(ValueError):
        serialize.loads(data)


def test_settings_can_differ_between_versions():
    """Unknown options are ignored, and missing ones get their default."""
    numerics = {"dict": [["precision", 6], ["of_another_version", 1]]}
    row = {"type": "ConfigSnapshot", "options": {"dict": [["numerics", numerics]]}}
    loaded = serialize.loads(write({"root": {"ref": 0}, "objects": [row]}))
    assert loaded == ConfigSnapshot.from_builtins({"numerics": {"precision": 6}})
    assert loaded.numerics.precision == 6


def test_a_value_of_another_type_gives_a_warning():
    row = {"type": "StateTieEvidence", "alternatives": 1, "status": "resolved"}
    data = write({"root": {"ref": 0}, "objects": [row | {"maximizers": []}]})
    with pytest.warns(PyPhiWarning, match="the alternatives of a StateTieEvidence is a"):
        assert serialize.loads(data).alternatives == 1


def test_the_message_names_the_file(tmp_path):
    (tmp_path / "x.json").write_bytes(b"{}")
    with pytest.raises(ValueError) as caught:
        pyphi.load(tmp_path / "x.json")
    assert str(tmp_path / "x.json") in "".join(caught.value.__notes__)
    (tmp_path / "x.json.gz").write_bytes(b"{}")
    with pytest.raises(ValueError, match="gzip"):
        pyphi.load(tmp_path / "x.json.gz")
