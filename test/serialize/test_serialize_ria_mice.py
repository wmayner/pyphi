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
        phi=phi,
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
    a._partition_ties = tied
    b._partition_ties = tied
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
    a._state_ties = tied
    b._state_ties = tied
    restored = round_trip(a, fmt)
    assert restored == a
    peers = [t for t in restored._state_ties if t is not restored]
    assert len(peers) == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_overlapping_groups_keep_order_and_identity(fmt):
    a, b, c, d = (make_ria() for _ in range(4))
    a._state_ties = b._state_ties = c._state_ties = d._state_ties = (b, a)
    a._partition_ties = c._partition_ties = (c, a)
    b._partition_ties = d._partition_ties = (d, b)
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
        assert result.num_purview_ties == 0
        assert result.purview_ties[0] is loaded
        assert result.ria.state_ties is loaded.ria.state_ties
        assert len(result.ria.partition_ties) == 2
        assert [p.partition for p in result.ria.partition_ties] == [
            p.partition for p in source.ria.partition_ties
        ]
        for peer in result.ria.partition_ties:
            assert peer.specified_state is result.specified_state
            assert peer.state_ties is loaded.ria.state_ties
        assert result.specified_state.ties is loaded.specified_state.ties
    assert loaded.partition_ties[1].ria is loaded.ria.partition_ties[1]


@pytest.mark.parametrize("fmt", FORMATS)
def test_wrappers_preserve_distinct_links_and_shared_rias(fmt):
    a = MaximallyIrreducibleCause(make_ria())
    b = MaximallyIrreducibleCause(a.ria)
    c = MaximallyIrreducibleCause(make_ria())
    c.purview_margin = 0.125
    a._state_ties = (a, b)
    a._partition_ties = (c, a)
    c._purview_ties = b._purview_ties = (c,)
    assert b._partition_ties is None
    restored = round_trip(a, fmt)
    assert b._partition_ties is None  # saving must not materialize lazy peers
    peer = restored.state_ties[1]
    assert peer is not restored and peer.ria is restored.ria
    assert peer._partition_ties is None
    assert peer.purview_ties[0] is restored.partition_ties[0]
    assert peer.purview_ties[0].purview_margin == 0.125
    assert restored.purview_ties is None


@pytest.mark.parametrize("fmt", FORMATS)
def test_mic_round_trips(fmt):
    obj = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is MaximallyIrreducibleCause


@pytest.mark.parametrize("fmt", FORMATS)
def test_mie_round_trips(fmt):
    obj = MaximallyIrreducibleEffect(make_ria(Direction.EFFECT))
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
        phi=0.3,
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
    a = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    b = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    tied = (a, b)
    a._purview_ties = tied
    b._purview_ties = tied
    assert a.num_purview_ties == 1
    restored = round_trip(a, fmt)
    assert restored.num_purview_ties == 1
    peers = [t for t in restored._purview_ties if t is not restored]
    assert len(peers) == 1
    assert peers[0]._purview_ties is restored._purview_ties


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_nonmember_tie_tuple_round_trips(fmt):
    # set_purview_ties assigns the winner's tie tuple to state- and
    # partition-tie MICE that are not members of it; the round trip must
    # preserve the tuple instead of grafting the non-member in.
    winner = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    other = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    other._purview_ties = (winner,)  # `other` is not a member
    assert other.num_purview_ties == 0
    restored = round_trip(other, fmt)
    assert restored.num_purview_ties == 0
    assert len(restored._purview_ties) == 1
    assert all(t is not restored for t in restored._purview_ties)


def test_ces_purview_tie_counts_survive_round_trip():
    # End-to-end: in the basic system under the 2023 preset, the (2,) cause
    # carries the winner's tie tuple without being a member of it; its
    # num_purview_ties must not change from 0 to 1 across save/load.
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets

    with pyphi.config.override(**presets.iit4_2023):
        ces = examples.basic_system().ces()
    restored = round_trip(ces, "msgpack")
    checked_nonmember = False
    for d, d2 in zip(ces.distinctions, restored.distinctions, strict=True):
        for side in ("cause", "effect"):
            m = getattr(d, side)
            m2 = getattr(d2, side)
            if m._purview_ties is None:
                assert m2._purview_ties is None
                continue
            assert len(m2._purview_ties) == len(m._purview_ties), (
                d.mechanism,
                side,
            )
            assert m2.num_purview_ties == m.num_purview_ties, (d.mechanism, side)
            if not any(t is m for t in m._purview_ties):
                checked_nonmember = True
    assert checked_nonmember, (
        "fixture no longer exercises a non-member tie tuple; "
        "pick a scenario where set_purview_ties assigns the winner's tuple"
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_not_computed_ties_round_trip(fmt):
    obj = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    assert obj._purview_ties is None
    assert np.isnan(obj.num_purview_ties)
    restored = round_trip(obj, fmt)
    assert restored._purview_ties is None
    assert np.isnan(restored.num_purview_ties)


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_computed_no_ties_round_trip(fmt):
    obj = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    obj._purview_ties = (obj,)
    restored = round_trip(obj, fmt)
    assert restored._purview_ties == (restored,)
    assert restored.num_purview_ties == 0
    assert restored._state_ties is restored._partition_ties is None


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_materialized_singletons_are_independent_of_ria_ties(fmt):
    obj = MaximallyIrreducibleCause(make_ria())
    obj.set_purview_ties((obj,))
    # The wrapper has already materialized all three singleton groups.
    # A later RIA tie must not be used to reconstruct any of them.
    obj.ria.set_state_ties((obj.ria, make_ria()))
    restored = round_trip(obj, fmt)
    assert len(restored.ria.state_ties) == 2
    for group in (
        restored._state_ties,
        restored._partition_ties,
        restored._purview_ties,
    ):
        assert isinstance(group, tuple)
        assert len(group) == 1 and group[0] is restored


@pytest.mark.parametrize("fmt", FORMATS)
def test_mice_preserves_list_group_even_with_one_member(fmt):
    obj = MaximallyIrreducibleCause(make_ria())
    obj.set_purview_ties([obj])
    assert isinstance(obj.purview_ties, list)
    restored = round_trip(obj, fmt)
    assert isinstance(restored.purview_ties, list)
    assert restored.purview_ties[0] is restored


def test_mice_loads_without_tie_field_as_not_computed():
    # A payload without the field decodes as "ties not computed", not as
    # a claim of zero ties.
    obj = MaximallyIrreducibleCause(make_ria(Direction.CAUSE))
    obj._purview_ties = (obj,)
    data = json.loads(serialize.dumps(obj, format="json"))

    def strip(o):
        if isinstance(o, dict):
            o.pop("purview_tie_peers", None)
            for v in o.values():
                strip(v)
        elif isinstance(o, list):
            for item in o:
                strip(item)

    strip(data)
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert restored._purview_ties is None
    assert np.isnan(restored.num_purview_ties)


@pytest.mark.parametrize("fmt", FORMATS)
def test_ria_normalized_phi_survives_cross_formalism_reload(fmt):
    """normalized_phi is stored, not recomputed from the ambient config.

    The RIA constructor derives normalized phi from the live
    ``distinction_phi_normalization`` option, so deserializing under a
    different formalism used to silently change the value (e.g. an IIT 3.0
    result reloaded under the 2026 default: 0.5 -> 0.1667).
    """
    from pyphi.conf import config
    from pyphi.conf import presets

    def make_discriminating_ria():
        # A partition cutting 2 connections, so NUM_CONNECTIONS_CUT (the
        # 2026 scheme) yields factor 1/2 while NONE (the IIT 3.0 scheme)
        # yields 1 -- the two schemes must disagree for this test to have
        # power against the recompute-from-ambient-config behavior.
        return RepertoireIrreducibilityAnalysis(
            phi=0.3,
            direction=Direction.CAUSE,
            mechanism=(0, 1),
            purview=(1, 2),
            partition=JointPartition(Part((0,), (1, 2)), Part((1,), ())),
            repertoire=np.ones((1, 2, 2)) / 4,
            partitioned_repertoire=np.ones((1, 2, 2)) / 4,
            mechanism_state=(1, 0),
            current_state=(0, 1),
        )

    with config.override(**presets.iit3):
        obj = make_discriminating_ria()
        original = obj.normalized_phi
        blob = serialize.dumps(obj, format=fmt)
    with config.override(**presets.iit4_2026):
        # The schemes disagree on this fixture; without the stored value the
        # reload under the 2026 scheme would recompute a different number.
        assert make_discriminating_ria().normalized_phi != original
        restored = serialize.loads(blob, format=fmt)
    assert restored.normalized_phi == original
    assert restored.signed_normalized_phi == obj.signed_normalized_phi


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
            assert relabel_ria(cause.ria, {0: 0, 1: 1, 2: 2}).normalized_phi is None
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


@pytest.mark.parametrize("fmt", FORMATS)
def test_symbolic_peer_preserves_partition_and_state_owners(fmt):
    """The saved wrapper is partition 17 of specified state 9 of 128."""
    obj = serialize.load(DATA / "serialize/v5_symbolic_peer.json.gz")
    first = obj.ria.state_ties[0].partition_ties[17]
    for state_index, peer in [(0, first), (9, obj.ria)]:
        restored = round_trip(peer, fmt)
        assert restored.partition == peer.partition
        assert restored.num_state_ties == 127
        assert len(restored.state_ties) == 128
        owner = restored.state_ties[state_index]
        assert owner is restored.partition_ties[0]
        assert owner.partition_ties is restored.partition_ties
        assert owner.partition_margin == 0.0
        assert restored.partition_margin is None
        assert restored.partition_ties.index(restored) == 17

    for wrapper in (
        round_trip(obj, fmt),
        obj._owned_copy(0.0),
        MaximallyIrreducibleCause(obj.ria),
    ):
        group = wrapper.partition_ties
        family = wrapper.ria.partition_ties.partitions
        assert group.size == 191_738
        assert group.index(wrapper) == 17
        assert [family.rank(group[i].partition) for i in (0, 1, 17, -1)] == [
            0,
            1,
            17,
            191737,
        ]
        assert [family.rank(peer.partition) for peer in group[:18]] == list(range(18))
        assert next(iter(group)) is group[0] is wrapper.state_ties[0]
        assert group[0].ria is wrapper.ria.state_ties[9]
        assert len(wrapper.state_ties) == 128
        if wrapper.purview_ties:
            assert wrapper.purview_ties[0] is group[0]
            assert group[0] is not obj.partition_ties[0]


def test_symbolic_owner_references_are_checked():
    obj = serialize.load(DATA / "serialize/v5_symbolic_peer.json.gz")
    data = json.loads(serialize.dumps(obj))
    link = data["payload"]["ria"]["ties"]["links"][0][1]
    assert link["type"] == "partition_owner"
    for position in (-1, 0, 10000):
        link["row"] = position
        with pytest.raises(ValueError, match=r"partition_owner|partition owner"):
            serialize.loads(json.dumps(data).encode())


def test_legacy_symbolic_peer_can_precede_its_winner():
    obj = serialize.load(DATA / "serialize/v5_symbolic_peer.json.gz")
    data = json.loads(serialize.dumps(obj.ria))
    data["format_version"] = 4
    root = data["payload"]
    table = root["ties"]
    rows = [root, *table["peers"]]
    # The original representation stored a descriptor on each row, even
    # if the serialized root was a peer of a later state representative.
    for row, link in zip(rows, table["links"], strict=True):
        owner = rows[link[1]["row"]]
        row["symbolic_partition_ties"] = owner["symbolic_partition_ties"]
        link[1] = None
    result = serialize.loads(json.dumps(data).encode())
    assert result.partition_ties[0] is result.state_ties[9]
    assert len(result.state_ties) == 128
    assert result.partition_ties.index(result) == 17
