"""Round-trips for macro-level results: MacroSystem and ComplexesResult."""

import json

import numpy as np
import pytest

from pyphi import analyze
from pyphi import config
from pyphi import serialize
from pyphi.conf import presets
from pyphi.macro.search import ComplexesResult
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import complexes
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.substrate import Substrate
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG

FORMATS = ["json", "msgpack"]

MIN_TPM = np.array([[0, 0], [1, 1], [0, 0], [1, 1]], dtype=float)
ASYMMETRIC_TPM = np.array([[0.1, 0.2], [0.3, 0.85], [0.85, 0.55], [0.65, 0.7]])


def round_trip(obj, fmt):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


def make_macro_system():
    sub = Substrate(MIN_TPM, unit_labels=("A", "B"))
    unit = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))
    return MacroSystem.from_micro(sub, (unit,), ((0, 0),))


@pytest.mark.parametrize("fmt", FORMATS)
def test_macro_system_round_trips(fmt):
    obj = make_macro_system()
    restored = round_trip(obj, fmt)
    assert type(restored) is MacroSystem
    # MacroSystem equality covers micro substrate, units, history, partition.
    assert restored == obj
    assert hash(restored) == hash(obj)
    assert restored.state == obj.state
    assert restored.substrate == obj.substrate
    # The construction's cause TPM is stored, not recomputed.
    fresh = obj.cause_marginal
    loaded = restored.cause_marginal
    assert loaded.state_space == fresh.state_space
    for i in range(fresh.n_units):
        assert np.array_equal(loaded.factor(i), fresh.factor(i))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("alphabet", [(1, 0), (-1, 1)])
@pytest.mark.parametrize(
    "preset",
    [IIT_4_CONFIG, config.override(**presets.iit4_2026)],
    ids=["2023", "2026"],
)
def test_macro_history_replays_by_position(fmt, alphabet, preset):
    """Position zero can denote a different label, or no label named zero."""
    sub = Substrate(ASYMMETRIC_TPM, state_space=alphabet)
    with preset:
        result = analyze(sub, (alphabet[0],) * 2, grains=True)
        restored = round_trip(result, fmt)
        before = next(r.system for r in result.records if len(r.system.macro_units) == 2)
        after = next(
            r.system for r in restored.records if len(r.system.macro_units) == 2
        )
        rebuilt = MacroSystem.from_micro(
            after.micro_substrate, after.macro_units, after.micro_history
        )
        assert before.state == rebuilt.state == (0, 0)
        assert before.sia().phi == rebuilt.sia().phi > 0
        for i in before.unit_indices:
            for name in ("cause_marginal", "effect_marginal"):
                np.testing.assert_array_equal(
                    getattr(before, name).factor(i), getattr(rebuilt, name).factor(i)
                )
        replay = analyze(after.micro_substrate, after.micro_history, grains=True)
        assert replay.complexes == result.complexes
        assert [c.phi for c in replay.complexes] == [c.phi for c in result.complexes]


@pytest.mark.parametrize("fmt", FORMATS)
def test_grain_search_without_snapshot_displays_only_the_iit_family(fmt):
    with IIT_4_CONFIG:
        result = complexes(Substrate(ASYMMETRIC_TPM), (0, 0), bounds=SearchBounds())
    doc = json.loads(serialize.dumps(result))
    assert doc["payload"]["complexes"]
    for candidate in doc["payload"]["complexes"]:
        candidate["sia"].pop("config")
        candidate["sia"].pop("provenance")
    with IIT_3_CONFIG:
        loaded = round_trip(serialize.loads(json.dumps(doc).encode()), fmt)
        assert loaded.maximal_complex.sia.config is None
        assert loaded.maximal_complex.sia.provenance is None
        summary = str(loaded)
        assert "IIT_4_0" in summary
        assert "IIT_4_0_" not in summary and "IIT_3_0" not in summary


@pytest.mark.parametrize("fmt", FORMATS)
def test_macro_system_save_load_preserves_type(tmp_path, fmt):
    obj = make_macro_system()
    path = tmp_path / f"macro_system.{fmt}"
    obj.save(path)
    restored = MacroSystem.load(path)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_complexes_result_round_trips(fmt):
    sub = Substrate(MIN_TPM, unit_labels=("A", "B"))
    with IIT_4_CONFIG:
        result = complexes(sub, (0, 0), bounds=SearchBounds())
        restored = round_trip(result, fmt)
        assert type(restored) is ComplexesResult
        assert len(restored.complexes) == len(result.complexes)
        for fresh, loaded in zip(result.complexes, restored.complexes, strict=True):
            assert float(loaded.phi) == float(fresh.phi)
            assert loaded.unit_indices == fresh.unit_indices
            assert loaded.macro_units == fresh.macro_units
        assert len(restored.records) == len(result.records)
        for fresh, loaded in zip(result.records, restored.records, strict=True):
            assert loaded.system == fresh.system
            assert loaded.phi == fresh.phi
            assert loaded.ii_ceiling == fresh.ii_ceiling
            assert loaded.gated == fresh.gated
        assert restored.ties == result.ties
        assert float(restored.maximal_complex.phi) == float(result.maximal_complex.phi)


def test_legacy_macro_wire_keys_still_load_and_resave_as_macro_units():
    """Legacy v3 macro payloads using ``units`` / ``node_labels`` / ``node_indices``
    / ``no_node_labels`` still load and re-save under ``macro_units`` / ``unit_*``."""
    sub = Substrate(MIN_TPM)
    with IIT_4_CONFIG:
        result = complexes(sub, (0, 0), bounds=SearchBounds())
    doc = json.loads(serialize.dumps(result))

    def rewrite_legacy(node):
        if isinstance(node, list):
            for item in node:
                rewrite_legacy(item)
            return
        if not isinstance(node, dict):
            return
        if node.get("type") == "unit_labels":
            node["type"] = "node_labels"
        elif node.get("type") == "no_unit_labels":
            node["type"] = "no_node_labels"
        for new_key, old_key in (
            ("macro_units", "units"),
            ("unit_labels", "node_labels"),
            ("unit_indices", "node_indices"),
            ("from_units", "from_nodes"),
            ("to_units", "to_nodes"),
        ):
            if new_key in node:
                node[old_key] = node.pop(new_key)
        for v in node.values():
            rewrite_legacy(v)

    rewrite_legacy(doc)
    raw = json.dumps(doc)
    assert '"macro_units"' not in raw
    assert '"unit_labels"' not in raw
    assert '"unit_indices"' not in raw
    assert '"units"' in raw

    restored = serialize.loads(raw.encode())
    assert type(restored) is ComplexesResult
    assert len(restored.complexes) == len(result.complexes)
    for fresh, loaded in zip(result.complexes, restored.complexes, strict=True):
        assert loaded.unit_indices == fresh.unit_indices
        assert loaded.macro_units == fresh.macro_units
        assert float(loaded.phi) == float(fresh.phi)

    resaved = serialize.dumps(restored).decode()
    assert '"macro_units"' in resaved
    assert '"unit_labels"' in resaved
    assert '"unit_indices"' in resaved
    assert '"node_labels"' not in resaved
    assert '"node_indices"' not in resaved
    assert '"no_node_labels"' not in resaved
