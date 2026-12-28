import json
from pathlib import Path

import numpy as np
import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.models.explanation import NullResultReason
from pyphi.models.frozen import set_fields
from pyphi.models.mice import MaximallyIrreducibleCause
from pyphi.models.mice import MaximallyIrreducibleEffect
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.relabel import relabel_ria
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG

FORMATS = ["json", "msgpack"]
DATA = Path(__file__).parents[1] / "data"


def round_trip(obj, fmt):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


def make_ria(direction=Direction.CAUSE, phi=0.3):
    return RepertoireIrreducibilityAnalysis(
        signed_phi=phi,
        signed_normalized_phi=phi / 2,
        direction=direction,
        mechanism=(0,),
        purview=(1,),
        partition=JointPartition(Part((0,), (1,))),
        repertoire=np.array([0.4, 0.6]),
        partitioned_repertoire=np.array([0.5, 0.5]),
        mechanism_state=(1,),
        current_state=(0,),
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_round_trips(fmt):
    obj = make_ria()
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert np.array_equal(restored.repertoire, obj.repertoire)


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_preserves_partition_tie_peers(fmt):
    a = make_ria(phi=0.3)
    b = make_ria(phi=0.3)
    tied = (a, b)
    a.set_partition_ties(tied)
    b.set_partition_ties(tied)
    restored = round_trip(a, fmt)
    assert restored == a
    peers = [t for t in restored._partition_ties if t is not restored]
    assert len(peers) == 1
    assert restored in peers[0]._partition_ties


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_preserves_state_tie_peers(fmt):
    a = make_ria(phi=0.3)
    b = make_ria(phi=0.3)
    tied = (a, b)
    a.set_state_ties(tied)
    b.set_state_ties(tied)
    restored = round_trip(a, fmt)
    assert restored == a
    peers = [t for t in restored._state_ties if t is not restored]
    assert len(peers) == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_overlapping_groups_keep_order_and_identity(fmt):
    a, b, c, d = (make_ria() for _ in range(4))
    states = (b, a)
    for group in ((c, a), (d, b)):
        for tie in group:
            set_fields(tie, _state_ties=states, _partition_ties=group)
    restored = round_trip(a, fmt)
    other, owner = restored.state_ties
    assert owner is restored
    assert other is not owner
    assert other.state_ties is owner.state_ties
    assert owner.partition_ties[1] is owner
    assert other.partition_ties[1] is other
    assert other.partition_ties[0] is not owner.partition_ties[0]
    assert other.partition_ties[0].state_ties is owner.state_ties


@pytest.mark.parametrize("fmt", FORMATS)
def test_xor_alternative_keeps_its_own_partitions_and_the_winning_purview(fmt):
    with config.override(**presets.iit4_2026):
        original = examples.xor_system().ces()[(0, 1)].cause
    loaded = round_trip(original, fmt)
    assert [t.specified_state.state for t in loaded.state_ties] == [(0, 0, 0), (1, 1, 1)]
    for source, result in zip(original.state_ties, loaded.state_ties, strict=True):
        assert type(result) is MaximallyIrreducibleCause
        assert result.num_purview_ties == 0
        assert result.state_ties is loaded.state_ties
        assert len(result.partition_ties) == 2
        assert [p.partition for p in result.partition_ties] == [
            p.partition for p in source.partition_ties
        ]
        for peer in result.partition_ties:
            assert peer.specified_state is result.specified_state
            assert peer.state_ties is loaded.state_ties
        assert result.specified_state.ties is loaded.specified_state.ties


@pytest.mark.parametrize("fmt", FORMATS)
def test_mic_round_trips(fmt):
    obj = MaximallyIrreducibleCause.from_analysis(make_ria(Direction.CAUSE))
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is MaximallyIrreducibleCause


@pytest.mark.parametrize("fmt", FORMATS)
def test_mie_round_trips(fmt):
    obj = MaximallyIrreducibleEffect.from_analysis(make_ria(Direction.EFFECT))
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is MaximallyIrreducibleEffect


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_preserves_negative_signed_phi(fmt):
    obj = make_ria(phi=-0.25)
    assert float(obj.phi) == 0.0
    assert float(obj.signed_phi) == -0.25
    restored = round_trip(obj, fmt)
    assert float(restored.signed_phi) == -0.25
    assert float(restored.signed_normalized_phi) == float(obj.signed_normalized_phi)
    assert float(restored.phi) == 0.0


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_preserves_selectivity_and_reasons(fmt):
    obj = RepertoireIrreducibilityAnalysis(
        signed_phi=0.3,
        direction=Direction.CAUSE,
        mechanism=(0,),
        purview=(1,),
        partition=JointPartition(Part((0,), (1,))),
        repertoire=np.array([0.4, 0.6]),
        partitioned_repertoire=np.array([0.5, 0.5]),
        mechanism_state=(1,),
        current_state=(0,),
        selectivity=0.5,
        reasons=[NullResultReason.NO_PURVIEWS],
    )
    restored = round_trip(obj, fmt)
    assert restored.selectivity == 0.5
    assert restored.reasons == [NullResultReason.NO_PURVIEWS]


def test_ria_loads_without_new_fields():
    # Payloads written before these fields existed decode with the defaults.
    obj = make_ria()
    data = json.loads(serialize.dumps(obj, format="json"))

    def strip(o):
        if isinstance(o, dict):
            for key in ("signed_phi", "selectivity", "reasons"):
                o.pop(key, None)
            for v in o.values():
                strip(v)
        elif isinstance(o, list):
            for item in o:
                strip(item)

    strip(data)
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert float(restored.signed_phi) == float(restored.phi)
    assert restored.selectivity is None
    assert restored.reasons is None


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_preserves_purview_ties(fmt):
    a, b, tied_state = make_ria(), make_ria(), make_ria()
    for tie in (a, tied_state):
        tie.set_state_ties((a, tied_state))
    cause = MaximallyIrreducibleCause.from_analysis(a, (a, b), 0.0)
    for obj, position in ((cause, 0), (cause.state_ties[1], 1)):
        restored = round_trip(obj, fmt)
        assert restored.num_purview_ties == 1
        assert restored.purview_margin == 0.0
        # Both tied states have the tied purviews of the one that was chosen.
        first, second = restored.purview_ties
        assert first.state_ties[position] is restored
        assert first.purview_ties is second.purview_ties is restored.purview_ties


@pytest.mark.parametrize("preset", [presets.iit3, presets.iit4_2023, presets.iit4_2026])
def test_ties_of_a_structure_survive_a_round_trip(preset):
    with config.override(**preset):
        ces = examples.basic_system().ces()
    for distinction, restored in zip(
        ces.distinctions, round_trip(ces, "msgpack").distinctions, strict=True
    ):
        for direction in Direction.both():
            a, b = distinction.mice(direction), restored.mice(direction)
            for ties in ("purview_ties", "state_ties", "partition_ties"):
                assert getattr(a, ties) == getattr(b, ties)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("reader", [IIT_3_CONFIG, IIT_4_CONFIG])
def test_legacy_normalization_requires_a_stored_rule(fmt, reader):
    # Both files omit normalized values. Only the full structure has the
    # calculation's normalization rule, on the embedded system analysis.
    with reader:
        original = serialize.load(DATA / "relations/ces_xor.json")
        full = serialize.load(DATA / "phi_structure/xor.json")
        for distinctions in (original, round_trip(original, fmt)):
            cause = distinctions[(0, 1)].cause
            assert cause.signed_phi == 0.5
            assert cause.normalized_phi is cause.signed_normalized_phi is None
            assert relabel_ria(cause, {0: 0, 1: 1, 2: 2}).normalized_phi is None
        for structure in (full, round_trip(full, fmt)):
            cause = structure[(0, 1)].cause
            assert cause.signed_phi == 0.5
            assert cause.normalized_phi == cause.signed_normalized_phi == 0.125


def test_legacy_ria_uses_outer_config_when_only_the_structure_has_one():
    doc = json.loads((DATA / "phi_structure/xor.json").read_bytes())
    payload = doc["payload"]
    payload["config"] = payload["sia"].pop("config")
    with IIT_3_CONFIG:
        ces = serialize.loads(json.dumps(doc).encode())
        assert ces.sia.config is None
        assert ces[(0, 1)].cause.normalized_phi == 0.125
        assert ces.sia.cause.normalized_phi == pytest.approx(
            ces.sia.cause.phi / ces.sia.cause.partition.num_connections_cut()
        )


def test_missing_legacy_normalization_cannot_be_supplied_by_a_config_default():
    doc = json.loads((DATA / "phi_structure/xor.json").read_bytes())
    settings = doc["payload"]["sia"]["config"]["formalism"]["iit"]
    del settings["distinction_phi_normalization"]
    with IIT_4_CONFIG:
        ces = serialize.loads(json.dumps(doc).encode())
        assert ces[(0, 1)].cause.normalized_phi is None
        assert round_trip(ces, "json")[(0, 1)].cause.normalized_phi is None
