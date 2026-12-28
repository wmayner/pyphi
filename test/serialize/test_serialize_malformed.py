"""A damaged or hand-edited document raises ``ValueError``; it never decodes
to an object other than the one that was saved, and never fails with another
error type."""

import base64
import gzip
import importlib.util
import io
import json
import pickle
import sys
import traceback
from pathlib import Path

import msgspec
import numpy as np
import pandas as pd
import pytest

from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.conf import presets
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.measures.distribution import DistanceResult
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut
from pyphi.serialize.arrays import array_to_bytes
from pyphi.serialize.arrays import bytes_to_array

FORMATS = ["json", "msgpack"]

TEST_DATA = Path(__file__).parent.parent / "data"


def _decode_builtins(data, fmt):
    return (msgspec.json if fmt == "json" else msgspec.msgpack).decode(data)


def _encode_builtins(doc, fmt):
    return (msgspec.json if fmt == "json" else msgspec.msgpack).encode(doc)


def _edited(obj, fmt, edit):
    """Serialize ``obj``, apply ``edit`` to the decoded document, re-encode."""
    doc = _decode_builtins(serialize.dumps(obj, format=fmt), fmt)
    edit(doc)
    return _encode_builtins(doc, fmt)


def _wire_bytes(raw, fmt):
    """``raw`` as a bytes field appears in a decoded document of ``fmt``."""
    return base64.b64encode(raw).decode() if fmt == "json" else raw


def _full_message(error):
    """The error with its notes and every chained cause, as a user sees it."""
    return "".join(traceback.format_exception(error))


# ---- format_version ----


def _document_with_version(version):
    doc = json.loads(serialize.dumps(1.0))
    doc["format_version"] = version
    return json.dumps(doc).encode()


@pytest.mark.parametrize("version", sorted(serialize.SUPPORTED_FORMAT_VERSIONS))
def test_supported_format_versions_load(version):
    assert serialize.loads(_document_with_version(version)) == 1.0


def test_written_format_version_is_supported():
    assert serialize.FORMAT_VERSION in serialize.SUPPORTED_FORMAT_VERSIONS
    assert max(serialize.SUPPORTED_FORMAT_VERSIONS) == serialize.FORMAT_VERSION


@pytest.mark.parametrize(
    "version", [0, -1, -5, serialize.FORMAT_VERSION + 1, 10**6, -(10**6)]
)
def test_unsupported_format_version_rejected(version):
    assert version not in serialize.SUPPORTED_FORMAT_VERSIONS
    with pytest.raises(ValueError, match=f"format_version {version}"):
        serialize.loads(_document_with_version(version))


def test_newer_and_unknown_versions_are_told_apart():
    with pytest.raises(ValueError, match="newer version of PyPhi"):
        serialize.loads(_document_with_version(serialize.FORMAT_VERSION + 1))
    with pytest.raises(ValueError, match="no version of PyPhi writes"):
        serialize.loads(_document_with_version(0))


@pytest.mark.parametrize("version", [True, "2", 2.0, 2.5, None, [2]])
def test_format_version_must_be_an_integer(version):
    with pytest.raises(ValueError):
        serialize.loads(_document_with_version(version))


def _saved_documents():
    """Every file under ``test/data`` that ``pyphi.save`` wrote."""
    paths = sorted(TEST_DATA.rglob("*.json")) + sorted(TEST_DATA.rglob("*.json.gz"))
    for path in paths:
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else None
        try:
            doc = json.loads(raw if raw is not None else path.read_bytes())
        except ValueError:
            continue
        if isinstance(doc, dict) and "format_version" in doc and "payload" in doc:
            yield path, doc


def test_every_saved_fixture_has_a_supported_version_and_loads():
    documents = list(_saved_documents())
    versions = {doc["format_version"] for _, doc in documents}
    # The fixtures exercise every earlier version that the reader claims to
    # support. The other tests write and read the current one.
    assert versions | {serialize.FORMAT_VERSION} == serialize.SUPPORTED_FORMAT_VERSIONS
    has_parquet = importlib.util.find_spec("pyarrow") is not None
    for path, doc in documents:
        if not has_parquet and doc["payload"]["type"] in {
            "sweep_result",
            "optimization_result",
            "trajectory_analysis",
            "landscape_section",
        }:
            with pytest.raises(MissingOptionalDependenciesError, match="parquet"):
                serialize.load(path)
        else:
            serialize.load(path)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "corruption",
    [
        "negative_member",
        "duplicate_member",
        "unknown_group",
        "missing_link",
        "wrapper_ria",
        "forward_state",
        "state_index",
        "conflicting_peers",
    ],
)
def test_bad_tie_references_are_rejected(fmt, corruption):
    with config.override(**presets.iit4_2026):
        cause = examples.xor_system().ces()[(0, 1)].cause

    def corrupt(doc):
        wrapper = doc["payload"]
        ria = wrapper["ria"]
        ties = ria["ties"]
        match corruption:
            case "negative_member":
                ties["groups"][0][0] = -1
            case "duplicate_member":
                ties["groups"][0] = [0, 0]
            case "unknown_group":
                ties["links"][0][0] = len(ties["groups"])
            case "missing_link":
                wrapper["ties"]["links"].pop()
            case "wrapper_ria":
                wrapper["ties"]["peers"][0]["ria"] = -1
            case "forward_state":
                ties["peers"][0]["specified_state"] = {"type": "state_ref", "ria": 1}
            case "state_index":
                ties["peers"][0]["specified_state"] = {
                    "type": "state_ref",
                    "ria": 0,
                    "tie": -1,
                }
            case "conflicting_peers":
                wrapper["purview_tie_peers"] = []

    changed = _edited(cause, fmt, corrupt)
    with pytest.raises(ValueError, match=r"ties|tie links|specified_state|tie fields"):
        serialize.loads(changed, format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("corruption", ["out_of_range", "nested", "mixed"])
def test_bad_system_tie_references_are_rejected(fmt, corruption):
    with config.override(**presets.iit4_2026):
        sia = examples.xor_system().sia()

    def corrupt(doc):
        root = doc["payload"]
        ties = root["ties"]
        if corruption == "out_of_range":
            ties["list_groups"] = [-1]
        elif corruption == "nested":
            ties["peers"][0]["ties"] = {"groups": [], "links": [], "peers": []}
        else:
            root["tie_peers"] = ties["peers"]

    with pytest.raises(ValueError, match=r"ties\.list_groups|tie tables"):
        serialize.loads(_edited(sia, fmt, corrupt), format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("prefix", ["", "runner_up_"])
def test_conflicting_current_and_legacy_fields_are_rejected(fmt, prefix):
    with config.override(**presets.iit4_2026):
        spec = examples.xor_system().ces()[(0, 1)].cause.specified_state

    def corrupt(doc):
        if prefix:
            doc["payload"][prefix + "intrinsic_specification"] = None
        doc["payload"][prefix + "intrinsic_information"] = 99.0

    with pytest.raises(ValueError, match=f"conflicting.*{prefix}intrinsic_information"):
        serialize.loads(_edited(spec, fmt, corrupt), format=fmt)


# ---- arrays ----


def _with_declared_shape(raw, shape):
    """The ``.npy`` bytes ``raw`` with a header declaring ``shape``; the data
    that follows the header is unchanged."""
    buffer = io.BytesIO(raw)
    assert np.lib.format.read_magic(buffer) == (1, 0)
    _, fortran_order, dtype = np.lib.format.read_array_header_1_0(buffer)
    out = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        out,
        {
            "descr": np.lib.format.dtype_to_descr(dtype),
            "fortran_order": fortran_order,
            "shape": shape,
        },
    )
    return out.getvalue() + raw[buffer.tell() :]


@pytest.mark.parametrize(
    "arr",
    [
        np.float64(0.25),
        np.zeros((0,), dtype=float),
        np.zeros((3, 0, 2), dtype=np.int64),
        np.asfortranarray(np.arange(6, dtype=float).reshape(2, 3)),
        np.array([True, False]),
        np.arange(4, dtype=np.uint8),
        np.array([1 + 2j]),
    ],
    ids=["scalar", "empty", "empty-3d", "fortran", "bool", "uint8", "complex"],
)
def test_array_edge_cases_round_trip(arr):
    restored = bytes_to_array(array_to_bytes(np.asarray(arr)))
    assert restored.dtype == np.asarray(arr).dtype
    assert restored.shape == np.asarray(arr).shape
    assert restored.tobytes() == np.asarray(arr).tobytes()


@pytest.mark.parametrize(
    "shape",
    [(10**6, 10**6), (3, 3, 3), (9,), (10**30,)],
    ids=["terabytes", "larger", "one-more", "beyond-int64"],
)
def test_header_declaring_more_elements_than_follow_is_rejected(shape):
    raw = array_to_bytes(np.arange(8, dtype=float).reshape(2, 2, 2))
    # A ValueError, raised before any allocation: not MemoryError.
    with pytest.raises(ValueError, match="corrupt"):
        bytes_to_array(_with_declared_shape(raw, shape))


@pytest.mark.parametrize("shape", [(7,), (2, 2), (), (0,)])
def test_header_declaring_fewer_elements_than_follow_is_rejected(shape):
    raw = array_to_bytes(np.arange(8, dtype=float).reshape(2, 2, 2))
    with pytest.raises(ValueError, match="corrupt"):
        bytes_to_array(_with_declared_shape(raw, shape))


def test_header_declaring_a_negative_dimension_is_rejected():
    raw = array_to_bytes(np.arange(8, dtype=float))
    with pytest.raises(ValueError, match="corrupt"):
        bytes_to_array(_with_declared_shape(raw, (-8,)))


def test_truncated_array_is_rejected():
    raw = array_to_bytes(np.arange(8, dtype=float))
    for cut in (1, 8, 40, len(raw) - 1):
        with pytest.raises(ValueError, match="corrupt"):
            bytes_to_array(raw[:-cut])


def _object_array_bytes():
    buffer = io.BytesIO()
    np.save(buffer, np.array([{"a": 1}, None], dtype=object), allow_pickle=True)
    return buffer.getvalue()


def _npz_bytes():
    buffer = io.BytesIO()
    np.savez(buffer, a=np.arange(3))
    return buffer.getvalue()


def _string_array_bytes():
    buffer = io.BytesIO()
    np.save(buffer, np.array(["a", "bc"]))
    return buffer.getvalue()


_FLOATS = array_to_bytes(np.arange(3.0))

NOT_ARRAYS = {
    "empty": b"",
    "text": b"this is not npy data at all",
    "pickle": pickle.dumps([1, 2, 3]),
    "object-array": _object_array_bytes(),
    "npz": _npz_bytes(),
    "strings": _string_array_bytes(),
    "magic-only": b"\x93NUMPY",
    "unknown-version": b"\x93NUMPY\x09\x00" + b"\x00" * 64,
    "null-byte-in-header": _FLOATS.replace(b"'<f8'", b"'\x00f8'"),
    "open-quote-in-header": _FLOATS.replace(b"'<f8'", b"'<f8 "),
    "open-bracket-in-header": _FLOATS.replace(b"(3,)", b"(3, "),
}


@pytest.mark.parametrize("raw", NOT_ARRAYS.values(), ids=NOT_ARRAYS.keys())
def test_bytes_that_are_not_a_numeric_array_are_rejected(raw):
    with pytest.raises(ValueError, match="corrupt") as excinfo:
        bytes_to_array(raw)
    # numpy's own messages recommend unpickling; none of that reaches the user.
    message = _full_message(excinfo.value)
    assert "pickle" not in message


@pytest.mark.parametrize(
    "array",
    [np.array(["a", "bc"]), np.array(["2026-01-01"], dtype="datetime64[D]")],
    ids=["text", "dates"],
)
def test_arrays_that_could_not_be_loaded_are_not_saved(array):
    with pytest.raises(ValueError, match="cannot save an array of dtype"):
        serialize.dumps([array])


def test_a_damaged_map_key_is_a_value_error():
    """In MessagePack, damage can turn the key of a map into another map."""
    with pytest.raises(ValueError, match="not valid msgpack"):
        serialize.loads(b"\x81\x80\x01", format="msgpack")


def test_a_damaged_table_is_a_value_error():
    pytest.importorskip("pyarrow")
    table = pd.DataFrame({"x": np.arange(100.0)})

    def edit(doc):
        raw = doc["payload"]["items"][0]["parquet"]
        doc["payload"]["items"][0]["parquet"] = raw[:8] + bytes(100) + raw[108:]

    with pytest.raises(ValueError, match="a saved table is corrupt"):
        serialize.loads(_edited([table], "msgpack", edit), format="msgpack")


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "kind", ["terabytes", "text", "pickle", "object-array", "truncated"]
)
def test_corrupt_array_inside_a_document_is_a_value_error(fmt, kind, tmp_path):
    substrate = examples.basic_substrate()

    def edit(doc):
        factors = doc["payload"]["factors"]
        raw = (
            base64.b64decode(factors[0]) if fmt == "json" else bytes(factors[0])
        )  # the original .npy bytes
        damaged = {
            "terabytes": lambda: _with_declared_shape(raw, (10**6, 10**6)),
            "text": lambda: NOT_ARRAYS["text"],
            "pickle": lambda: NOT_ARRAYS["pickle"],
            "object-array": lambda: NOT_ARRAYS["object-array"],
            "truncated": lambda: raw[:-3],
        }[kind]()
        factors[0] = _wire_bytes(damaged, fmt)

    data = _edited(substrate, fmt, edit)
    with pytest.raises(ValueError, match="corrupt") as excinfo:
        serialize.loads(data, format=fmt)
    assert "pickle" not in _full_message(excinfo.value)

    path = tmp_path / f"substrate.{fmt}"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="corrupt") as excinfo:
        serialize.load(path)
    assert str(path) in _full_message(excinfo.value)


# ---- relation references ----


@pytest.fixture(scope="module")
def concrete_ces():
    with config.override(**presets.iit4_2023, relation_computation="CONCRETE"):
        return examples.iit4_2023_fig1a_substrate().ces((0, 1, 1))


def _relation_members(ces):
    """Each relation as the sorted mechanisms of its relata.

    Compares membership by exact index tuples, independently of the
    tolerance-aware equality of the result classes.
    """
    return sorted(
        tuple(sorted(tuple(d.mechanism) for d in relation)) for relation in ces.relations
    )


def _self_relation_position(doc):
    relations = doc["payload"]["relations"]["relations"]
    return next(
        i for i, ref in enumerate(relations) if ref["distinction_indices"] == [0]
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_relation_references_round_trip_exactly(concrete_ces, fmt):
    restored = serialize.loads(serialize.dumps(concrete_ces, format=fmt), format=fmt)
    assert len(restored.relations) == len(concrete_ces.relations) > 0
    assert _relation_members(restored) == _relation_members(concrete_ces)
    # The decoded relations hold the structure's own distinction objects.
    own = {id(d) for d in restored.distinctions}
    assert all(id(d) in own for relation in restored.relations for d in relation)


BAD_REFERENCES = {
    "negative": ([-1], "not a position"),
    "negative-in-range-from-end": ([-6], "not a position"),
    "past-the-end": ([999], "not a position"),
    "one-past-the-end": ([6], "not a position"),
    "repeated-member": ([0, 0], "repeats a position"),
    "empty": ([], "is empty"),
}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    ("reference", "reason"), BAD_REFERENCES.values(), ids=BAD_REFERENCES.keys()
)
def test_malformed_relation_reference_is_rejected(concrete_ces, fmt, reference, reason):
    assert len(concrete_ces.distinctions) == 6
    position = None

    def edit(doc):
        nonlocal position
        position = _self_relation_position(doc)
        relations = doc["payload"]["relations"]["relations"]
        relations[position]["distinction_indices"] = reference

    data = _edited(concrete_ces, fmt, edit)
    # The error names the wire field and which relation holds the reference.
    field = rf"relations\.relations\[{position}\]\.distinction_indices"
    with pytest.raises(ValueError, match=f"{field}.*{reason}"):
        serialize.loads(data, format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_repeated_relation_is_rejected(concrete_ces, fmt):
    def edit(doc):
        relations = doc["payload"]["relations"]["relations"]
        relations[-1]["distinction_indices"] = list(
            reversed(relations[0]["distinction_indices"])
        )

    data = _edited(concrete_ces, fmt, edit)
    last = len(concrete_ces.relations) - 1
    with pytest.raises(
        ValueError,
        match=rf"relations\.relations\[{last}\].*repeats an earlier relation",
    ):
        serialize.loads(data, format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_relation_reference_error_reaches_through_an_analysis(fmt):
    import pyphi

    with config.override(**presets.iit4_2023, relation_computation="CONCRETE"):
        analysis = pyphi.analyze(
            examples.iit4_2023_fig1a_substrate(),
            (0, 1, 1),
            parallel=False,
            progress=False,
        )

    def edit(doc):
        relations = doc["payload"]["ces"]["relations"]["relations"]
        relations[0]["distinction_indices"] = [-1]

    with pytest.raises(ValueError, match=r"relations\[0\]\.distinction_indices"):
        serialize.loads(_edited(analysis, fmt, edit), format=fmt)


# ---- cuts and set partitions ----


def _directed_set_partition():
    cut = np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])
    return DirectedSetPartition((0, 1, 2), cut, set_partition=[[0], [1, 2]])


BAD_SET_PARTITIONS = {
    "negative": ([[0], [1, -1]], "not a position"),
    "past-the-end": ([[0], [1, 3]], "not a position"),
    "repeated": ([[0], [1, 1]], "repeats a position"),
    "repeated-across-blocks": ([[0, 1], [1, 2]], "repeats a position"),
    "missing": ([[0], [1]], "covers 2 of the 3 positions"),
    "empty-block": ([[0], [], [1, 2]], "empty block"),
}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    ("blocks", "reason"), BAD_SET_PARTITIONS.values(), ids=BAD_SET_PARTITIONS.keys()
)
def test_malformed_set_partition_is_rejected(fmt, blocks, reason):
    def edit(doc):
        doc["payload"]["set_partition"] = blocks

    data = _edited(_directed_set_partition(), fmt, edit)
    with pytest.raises(ValueError, match=f"set_partition.*{reason}"):
        serialize.loads(data, format=fmt)


def test_set_partition_round_trips():
    partition = _directed_set_partition()
    for fmt in FORMATS:
        restored = serialize.loads(serialize.dumps(partition, format=fmt), format=fmt)
        assert restored == partition
        assert restored.set_partition == partition.set_partition
        assert restored.parts == partition.parts


BAD_CUT_MATRICES = {
    # A 1 x 1 matrix would otherwise broadcast over every pair of units.
    "broadcastable": (np.ones((1, 1), dtype=int), "has shape"),
    "one-dimensional": (np.ones(3, dtype=int), "has shape"),
    "too-large": (np.zeros((4, 4), dtype=int), "has shape"),
    "not-binary": (np.array([[0, 2, 1], [0, 0, 0], [0, 0, 0]]), "other than 0 and 1"),
    "negative": (np.array([[0, -1, 1], [0, 0, 0], [0, 0, 0]]), "other than 0 and 1"),
    "fractional": (np.full((3, 3), 0.5), "other than 0 and 1"),
}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("make", [_directed_set_partition, "edge_cut"])
@pytest.mark.parametrize(
    ("matrix", "reason"), BAD_CUT_MATRICES.values(), ids=BAD_CUT_MATRICES.keys()
)
def test_malformed_cut_matrix_is_rejected(fmt, make, matrix, reason):
    cut = (
        EdgeCut((0, 1, 2), np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]]))
        if make == "edge_cut"
        else make()
    )

    def edit(doc):
        doc["payload"]["cut_matrix"] = _wire_bytes(array_to_bytes(matrix), fmt)

    with pytest.raises(ValueError, match=f"cut_matrix.*{reason}"):
        serialize.loads(_edited(cut, fmt, edit), format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "cut",
    [
        _directed_set_partition(),
        EdgeCut((0, 1, 2), np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])),
        TotalCut((0, 1, 2)),
    ],
    ids=["directed-set-partition", "edge-cut", "total-cut"],
)
@pytest.mark.parametrize(
    ("indices", "reason"),
    [([0, 0, 2], "repeats a unit index"), ([0, -1, 2], "not a unit index")],
    ids=["repeated", "negative"],
)
def test_malformed_cut_indices_are_rejected(fmt, cut, indices, reason):
    def edit(doc):
        doc["payload"]["unit_indices"] = indices

    with pytest.raises(ValueError, match=f"unit_indices.*{reason}"):
        serialize.loads(_edited(cut, fmt, edit), format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_bool_and_int_cut_matrices_round_trip(fmt):
    for dtype in (bool, np.int64, np.uint8, float):
        cut = EdgeCut((1, 3), np.array([[0, 1], [0, 0]], dtype=dtype))
        restored = serialize.loads(serialize.dumps(cut, format=fmt), format=fmt)
        assert restored == cut
        assert restored._cut_matrix.dtype == np.dtype(dtype)


# ---- distance results ----


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_distance_result_cannot_guess_a_null_value(version):
    doc = json.loads(serialize.dumps(DistanceResult(0.5, method="KLD")))
    doc["format_version"] = version
    doc["payload"]["value"] = None
    with pytest.raises(ValueError, match=r"payload\.value.*nonfinite.*recompute"):
        serialize.loads(json.dumps(doc).encode())


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("key", ["bad-key", "values_array", "cls", "value"])
def test_distance_result_rejects_unreadable_aux_keys_before_writing(fmt, key):
    result = DistanceResult(0.5)
    setattr(result, key, 1)
    with pytest.raises(ValueError, match=f"aux of a distance result.*{key}"):
        serialize.dumps(result, format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_distance_result_auxiliary_data_round_trips(fmt):
    result = DistanceResult(0.5, method="EMD", direction="CAUSE", system="ABC")
    restored = serialize.loads(serialize.dumps(result, format=fmt), format=fmt)
    assert type(restored) is DistanceResult
    assert float(restored) == 0.5
    assert restored._public_aux_data() == result._public_aux_data()


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "key",
    ["_private", "__class__", "__dict__", "_public_aux_data", "values_array", "real"],
)
def test_distance_result_rejects_keys_the_encoder_never_writes(fmt, key):
    def edit(doc):
        doc["payload"]["aux"] = {key: 1}

    data = _edited(DistanceResult(0.5, method="EMD"), fmt, edit)
    with pytest.raises(ValueError, match="aux of a distance result"):
        serialize.loads(data, format=fmt)


@pytest.mark.parametrize("key", ["not an identifier", "", "1abc", "a-b"])
def test_distance_result_rejects_keys_that_are_not_names(key):
    def edit(doc):
        doc["payload"]["aux"] = {key: 1}

    data = _edited(DistanceResult(0.5, method="EMD"), "json", edit)
    with pytest.raises(ValueError, match="aux of a distance result"):
        serialize.loads(data)


# ---- nesting ----


@pytest.mark.parametrize("factor", [1, 10])
def test_deeply_nested_document_is_a_value_error(factor):
    # Decoding takes at least one Python frame per level, so a document
    # nested to the recursion limit cannot be decoded. The limit is read
    # here because a library imported earlier in the session may have raised
    # it above Python's default.
    depth = factor * sys.getrecursionlimit()
    nested = '{"type":"sequence","items":[' * depth + "1.0" + "]}" * depth
    data = f'{{"format_version":{serialize.FORMAT_VERSION},"payload":{nested}}}'
    with pytest.raises(ValueError, match="nests objects too deeply"):
        serialize.loads(data.encode())


def test_moderately_nested_sequences_load():
    obj = (1.0, [2.0, (3.0, [4.0])])
    assert serialize.loads(serialize.dumps(obj)) == obj


def test_v4_preserves_a_proven_residual_tie():
    # The two equivalent-score readings with 41 and 57 relation faces
    # in test/models/test_composition.py, stored at the mechanism level.
    with config.override(precision=5):
        bag = serialize.load(TEST_DATA / "serialize/v4_mechanism_tie.json.gz")
    assert bag.composition.status == "indeterminate"
    assert bag.composition.selected == (0,)
    assert bag.composition.distinct_witness[0][1][0] == (1,)
    assert bag.config.numerics.precision != 5
    assert bag.system_fingerprint


@pytest.mark.parametrize(
    "field, bad",
    [
        ("selected", [-1]),
        ("selected", [1]),
        ("maximizers", []),
        ("distinct_witness", []),
    ],
)
def test_reject_invalid_composition_evidence(field, bad):
    data = TEST_DATA / "serialize/v4_mechanism_tie.json.gz"
    doc = json.loads(gzip.decompress(data.read_bytes()))
    doc["payload"]["composition"][field] = bad
    with pytest.raises(ValueError):
        serialize.loads(json.dumps(doc).encode())
