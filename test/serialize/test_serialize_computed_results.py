"""Exact save/load round trips of computed analyses and complexes, and reuse
of a loaded result as the input of a new computation."""

import io
import json
from copy import deepcopy
from pathlib import Path

import msgspec
import numpy as np
import pytest

import pyphi
from pyphi import serialize
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.exceptions import StateUnreachableForwardsError
from pyphi.system import System
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend
from test.hypothesis_utils import random_substrate

FORMATS = ["json", "msgpack"]

BINARY = ({"seed": 52, "n": 3}, (0, 0, 1), None)
KARY = ({"seed": 18, "n": 3, "alphabet": (3, 2, 2)}, (1, 1, 1), None)
SUBSET = ({"seed": 81, "n": 4, "extreme": 0.3}, (1, 0, 1, 0), (0, 1, 2))

ANALYSIS_CASES = [
    pytest.param("IIT_4_0_2026", *BINARY, id="2026-binary"),
    pytest.param("IIT_4_0_2026", *KARY, id="2026-kary"),
    pytest.param("IIT_4_0_2026", *SUBSET, id="2026-subset"),
    pytest.param("IIT_3_0", *BINARY, marks=skip_if_no_emd_backend, id="iit3-binary"),
    pytest.param("IIT_3_0", *KARY, marks=skip_if_no_emd_backend, id="iit3-kary"),
]


def _round_trip(obj, fmt):
    buffer = io.BytesIO()
    pyphi.save(obj, buffer, format=fmt)
    buffer.seek(0)
    return pyphi.load(buffer, format=fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(("name", "kwargs", "state", "subset"), ANALYSIS_CASES)
def test_analysis_round_trips_exactly_and_is_reusable(name, kwargs, state, subset, fmt):
    """An analysis with concretely computed relations loads equal to the one
    saved, with bit-equal repertoires; the loaded substrate recomputes the
    same analysis, and the loaded SIA gives the same structure as the
    original when passed to System.ces."""
    substrate = random_substrate(**kwargs)
    with config.override(**presets.by_name[name], relation_computation="CONCRETE"):
        original = pyphi.analyze(
            substrate, state, subset=subset, parallel=False, progress=False
        )
        loaded = _round_trip(original, fmt)
        loaded_substrate = _round_trip(substrate, fmt)
        recomputed = pyphi.analyze(
            loaded_substrate, state, subset=subset, parallel=False, progress=False
        )
        system = System(substrate, state, subset=subset)
        from_loaded = system.ces(sia=loaded.sia)
        from_original = system.ces(sia=original.sia)
    assert original.phi > 0 and original.ces.distinctions
    assert loaded == original
    assert loaded.sia is loaded.ces.sia
    assert loaded.sia == original.sia and loaded.ces == original.ces
    for x, y in zip(original.ces.distinctions, loaded.ces.distinctions, strict=True):
        for direction in ("cause", "effect"):
            assert (
                np.asarray(getattr(x, direction).repertoire).tobytes()
                == np.asarray(getattr(y, direction).repertoire).tobytes()
            )
    assert loaded_substrate == substrate
    for i in range(substrate.size):
        np.testing.assert_array_equal(
            np.asarray(loaded_substrate.factored_tpm.factor(i)),
            np.asarray(substrate.factored_tpm.factor(i)),
        )
    assert recomputed == original
    assert from_loaded == from_original


@pytest.mark.parametrize("fmt", FORMATS)
def test_restore_under_saved_conditioning_then_follow_active_preset(fmt):
    # The predecessor of (1, 0) is (0, 1). Fixing the second unit at
    # its current state makes the first unit unreachable.
    sub = pyphi.Substrate(
        np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        cm=[[0, 1], [1, 0]],
    )
    with IIT_4_CONFIG:
        original = pyphi.analyze(sub, (1, 0), subset=(0,))
        pinned = System(
            sub, (1, 0), subset=(0,), background_conditioning="CAUSAL_MARGINALIZATION"
        )
    with IIT_3_CONFIG:
        reader = config.snapshot()
        # Even when saved after the active preset has changed.
        loaded = _round_trip(original, fmt)
        assert loaded == original
        assert config.snapshot() == reader
        for system in (loaded.system, _round_trip(original.system, fmt)):
            assert system.background_conditioning is None
            with pytest.raises(StateUnreachableForwardsError):
                system.sia()
        assert (
            _round_trip(pinned, fmt).background_conditioning
            == pinned.background_conditioning
        )
        assert config.snapshot() == reader
    with IIT_4_CONFIG:
        assert loaded.system.sia() == original.sia


def test_archived_infrastructure_cannot_disable_validation_or_leak_on_failure():
    with IIT_4_CONFIG, config.override(validate_system_states=False, parallel=False):
        original = pyphi.analyze(pyphi.Substrate([[0.0], [0.0]]), (0,))
        doc = json.loads(serialize.dumps(original))
    doc["payload"]["system"]["state"] = [1]
    with IIT_3_CONFIG, config.override(validate_system_states=True):
        reader = config.snapshot()
        with pytest.raises(StateUnreachableForwardsError):
            serialize.loads(json.dumps(doc).encode())
        assert config.snapshot() == reader


def _legacy_analysis():
    path = Path(__file__).parents[1] / "data/serialize/rc3_fig1a_ab_analysis.json"
    return json.loads(path.read_bytes())


def test_analysis_has_one_sia_after_migration():
    loaded = serialize.loads(json.dumps(_legacy_analysis()).encode())
    assert loaded.sia is loaded.ces.sia
    loaded.sia.with_provenance(note="run one")
    assert loaded.ces.sia.provenance.note == "run one"
    doc = json.loads(serialize.dumps(loaded))
    assert "sia" not in doc["payload"]
    assert doc["payload"]["ces"]["sia"]["provenance"]["note"] == "run one"


@pytest.mark.parametrize("conflict", ["signed_phi", "provenance"])
def test_analysis_rejects_conflicting_duplicate_sias(conflict):
    doc = _legacy_analysis()
    if conflict == "provenance":
        doc["payload"]["sia"]["provenance"]["note"] = "other"
    else:
        doc["payload"]["sia"][conflict] = 7.5
    with pytest.raises(ValueError, match=f"conflicting.*{conflict}"):
        serialize.loads(json.dumps(doc).encode())


def test_legacy_msgpack_duplicate_sias_can_agree_on_nan():
    # Decode the old arrays from base64 before moving the fixture to MessagePack.
    old = serialize._decode(json.dumps(_legacy_analysis()).encode(), "json")
    doc = msgspec.msgpack.decode(msgspec.msgpack.encode(old))
    outer = doc["payload"]["sia"]
    embedded = doc["payload"]["ces"]["sia"]
    for sia in (outer, embedded):
        sia["partition_score"] = float("nan")
        sia["provenance"]["estimator"] = {"scores": [float("nan"), 1.0]}

    def load():
        return serialize.loads(msgspec.msgpack.encode(doc), format="msgpack")

    result = load()
    assert result.sia is result.ces.sia
    assert np.isnan(result.sia.partition_score)
    assert np.isnan(result.sia.provenance.estimator["scores"][0])
    outer["provenance"]["estimator"]["scores"][1] = 2.0
    with pytest.raises(ValueError, match="conflicting SIA provenance"):
        load()
    outer["provenance"] = embedded["provenance"]
    outer["partition_score"] = None
    with pytest.raises(ValueError, match="conflicting SIA partition_score"):
        load()


def test_analysis_merges_missing_legacy_annotation_and_rejects_conflict_on_save():
    doc = _legacy_analysis()
    doc["payload"]["sia"]["provenance"]["note"] = "only surviving note"
    doc["payload"]["ces"]["sia"]["provenance"] = None
    loaded = serialize.loads(json.dumps(doc).encode())
    assert loaded.ces.sia.provenance.note == "only surviving note"
    separate = deepcopy(loaded.sia)
    separate.with_provenance(note="different")
    with pytest.raises(ValueError, match=r"conflicting.*provenance"):
        serialize.dumps(pyphi.Analysis(loaded.system, separate, loaded.ces))


@pytest.mark.parametrize("fmt", FORMATS)
def test_legacy_iit3_bare_distinctions_without_snapshot(fmt):
    path = Path(__file__).parents[1] / "data/serialize/rc3_xor_iit3_analysis.json"
    doc = json.loads(path.read_bytes())
    for key in ("config", "provenance"):
        doc["payload"]["sia"].pop(key)
    with IIT_4_CONFIG:
        result = _round_trip(serialize.loads(json.dumps(doc).encode()), fmt)
    assert result.formalism == "IIT_3_0"
    assert result._phi_label == "Φ"
    assert result.sia is result.ces.sia
    assert result.ces.provenance is result.ces.config is None
    with pytest.raises(AttributeError, match=r"IIT 3\.0"):
        _ = result.big_phi


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    ("name", "kwargs", "state"),
    [
        pytest.param("IIT_4_0_2026", *SUBSET[:2], id="2026"),
        pytest.param("IIT_3_0", *BINARY[:2], marks=skip_if_no_emd_backend, id="iit3"),
    ],
)
def test_complexes_round_trip_exactly_and_their_sias_are_reusable(
    name, kwargs, state, fmt
):
    """Complexes load equal to the ones saved, margins and maximality
    included, and each loaded complex's SIA gives the structure System.ces()
    computes for its units."""
    substrate = random_substrate(**kwargs)
    with config.override(**presets.by_name[name]):
        found = substrate.complexes(state, parallel=False, progress=False)
        loaded = _round_trip(found, fmt)
        structures = [
            (
                System(substrate, state, subset=c.node_indices).ces(sia=d.sia),
                System(substrate, state, subset=c.node_indices).ces(),
            )
            for c, d in zip(found, loaded, strict=True)
        ]
    assert found and found[0].phi > 0
    assert loaded == found
    assert [c.exclusion_margin for c in loaded] == [c.exclusion_margin for c in found]
    assert [c.is_maximal for c in loaded] == [c.is_maximal for c in found]
    for from_loaded, computed in structures:
        assert from_loaded == computed
