import json

import numpy as np
import pytest

from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.actual import Transition
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.direction import Direction
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.models.complex import Complex
from pyphi.models.complex import ExcludedCandidate
from pyphi.models.explanation import NullResultReason
from pyphi.substrate import Substrate
from pyphi.substrate import _StateIndices
from test.conftest import IIT_4_CONFIG

FORMATS = ["json", "msgpack"]


def round_trip(obj, fmt):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


def make_transition():
    sub = examples.actual_causation_substrate()
    return Transition(
        sub,
        before_state=(1, 1),
        after_state=(1, 1),
        cause_indices=(0, 1),
        effect_indices=(0, 1),
    )


@pytest.fixture
def ac_2019():
    with (
        IIT_4_CONFIG,
        config.override({"actual_causation.version": "AC_2019", "precision": 13}),
    ):
        yield


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("value", ["missing", "NaN", "Infinity", "-1e-400", "1.1"])
def test_invalid_decimal_probability_is_rejected(value):
    ria = make_transition().find_actual_effect((0,)).ria
    data = json.loads(serialize.dumps(ria))
    data["payload"]["probability"] = value
    with pytest.raises(ValueError, match="probability"):
        serialize.loads(json.dumps(data).encode())


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_sia_replays_positions_when_integer_labels_are_reversed(fmt):
    # The labels (1, 1) mean positions (0, 0). Reading positions as labels
    # would select a different row and a different observed outcome.
    a = np.array([[[0.85, 0.15], [0.25, 0.75]], [[0.60, 0.40], [0.10, 0.90]]])
    b = np.array([[[0.80, 0.20], [0.35, 0.65]], [[0.30, 0.70], [0.90, 0.10]]])
    substrate = Substrate(FactoredTPM(factors=[a, b], state_space=((1, 0), (1, 0))))
    units = (0, 1)
    original = Transition(substrate, (1, 1), (1, 1), units, units)
    result = round_trip(actual.sia(original), fmt)
    for peer in result.partition_ties:
        replay = Transition(
            substrate,
            peer.before_state,
            peer.after_state,
            peer.cause_indices,
            peer.effect_indices,
        )
        assert replay == original
        assert replay.probability(Direction.EFFECT, units, units) == pytest.approx(0.68)
        assert actual.sia(replay).alpha == pytest.approx(1.3637797718527)
        assert all(isinstance(link.ria.state, _StateIndices) for link in peer.account)


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_link_retains_partitions_for_each_alternative_purview(fmt):
    a, b = np.indices((2, 2))
    substrate = Substrate(np.stack([a | b, a | b], axis=-1).astype(float))
    t = Transition(substrate, (1, 1), (1, 1), (0, 1), (0, 1))
    link = t.find_actual_cause((0, 1))

    def groups(causal_link):
        return {
            peer.purview: {p.partition for p in peer.partition_ties}
            for peer in causal_link.purview_ties
        }

    assert {key: len(v) for key, v in groups(link).items()} == {(0,): 2, (1,): 2}
    restored = round_trip(link, fmt)
    assert groups(restored) == groups(link)
    assert any(peer is restored.ria for peer in restored.purview_ties)
    for original, peer in zip(link.purview_ties, restored.purview_ties, strict=True):
        assert peer.purview == original.purview
        assert [p.partition for p in peer.partition_ties] == [
            p.partition for p in original.partition_ties
        ]
        assert [p is peer for p in peer.partition_ties] == [
            p is original for p in original.partition_ties
        ]
        assert all(p.partition_ties is peer.partition_ties for p in peer.partition_ties)


def _tied_nexus():
    substrate = Substrate([[0, 0], [0, 0], [0, 0], [0, 1]])
    return actual.causal_nexus(substrate, (0, 0), (0, 0), Direction.EFFECT)


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_nexus_preserves_each_transitions_minimum_partitions(fmt):
    nexus = _tied_nexus()

    def groups(result):
        return {
            (peer.cause_indices, peer.effect_indices): {
                p.partition.lex_key() for p in peer.partition_ties
            }
            for peer in result.nexus_ties
        }

    assert {k: len(v) for k, v in groups(nexus).items()} == {
        ((0, 1), (1,)): 2,
        ((0, 1), (0, 1)): 6,
    }
    restored = round_trip(nexus, fmt)
    assert groups(restored) == groups(nexus)
    assert restored.ties is restored.nexus_ties
    for original, peer in zip(nexus.nexus_ties, restored.nexus_ties, strict=True):
        assert (original is nexus) == (peer is restored)
        assert [p.partition.lex_key() for p in peer.partition_ties] == [
            p.partition.lex_key() for p in original.partition_ties
        ]
        assert peer.nexus_ties is restored.nexus_ties
        assert all(p.partition_ties is peer.partition_ties for p in peer.partition_ties)
        assert isinstance(peer.before_state, _StateIndices)
        assert all(isinstance(p.after_state, _StateIndices) for p in peer.partition_ties)


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_alternative_partition_can_reach_the_nexus_through_its_peer(fmt):
    nexus = _tied_nexus()
    alternative = next(p for p in nexus.partition_ties if p is not nexus)
    restored = round_trip(alternative, fmt)
    assert restored.nexus_ties is None
    winner = next(p for p in restored.partition_ties if p.nexus_ties is not None)
    assert winner.partition_ties is restored.partition_ties
    assert [p.effect_indices for p in winner.nexus_ties] == [
        p.effect_indices for p in nexus.nexus_ties
    ]
    assert sum(len(p.partition_ties) for p in winner.nexus_ties) == 8


@pytest.mark.usefixtures("ac_2019")
def test_ac_legacy_nexus_ties_are_recognized_by_the_transition_domains():
    nexus = _tied_nexus()
    data = json.loads(serialize.dumps(nexus))
    data["format_version"] = 1
    payload = data["payload"]
    # Legacy documents carried just one group and had no nested peers.
    payload.pop("ties")
    payload["tie_peers"] = []
    for peer in nexus.nexus_ties:
        if peer is not nexus:
            row = json.loads(serialize.dumps(peer))["payload"]
            row.pop("ties")
            payload["tie_peers"].append(row)
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert {p.effect_indices for p in restored.nexus_ties} == {(1,), (0, 1)}
    assert restored.partition_ties == (restored,)


@pytest.mark.usefixtures("ac_2019")
@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_unique_nexus_differs_from_an_ordinary_sia(fmt):
    substrate = Substrate([[0], [1]])
    t = Transition(substrate, (0,), (0,), (0,), (0,))
    assert round_trip(actual.sia(t), fmt).nexus_ties is None
    winner = round_trip(actual.causal_nexus(substrate, (0,), (0,)), fmt)
    assert winner.nexus_ties == (winner,)


@pytest.mark.parametrize("fmt", FORMATS)
def test_substrate_round_trips(fmt):
    obj = examples.basic_substrate()
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_system_round_trips(fmt):
    obj = examples.basic_system()
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_transition_round_trips(fmt):
    obj = make_transition()
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_transition_system_round_trips(fmt):
    for obj in (make_transition().cause_system, make_transition().effect_system):
        restored = round_trip(obj, fmt)
        assert type(restored) is type(obj)
        assert restored == obj
        assert restored.direction == obj.direction


def test_transition_system_save_load_preserves_type(tmp_path):
    # Regression: ``save`` used to delegate to the underlying ``System``, so
    # ``load`` returned a System -- silent loss of the transition data.
    from pyphi.actual import TransitionSystem

    obj = make_transition().cause_system
    path = tmp_path / "ts.json"
    obj.save(path)
    restored = TransitionSystem.load(path)
    assert type(restored) is TransitionSystem
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_account_round_trips(fmt):
    obj = actual.account(make_transition())
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is type(obj)


@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_sia_round_trips(fmt):
    obj = actual.sia(make_transition())
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_complex_round_trips(fmt):
    obj = Complex(
        sia=NullSystemIrreducibilityAnalysis(unit_indices=(0, 1)),
        substrate=examples.basic_substrate(),
        is_maximal=True,
        excluded=(ExcludedCandidate((0,), 0.1),),
    )
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is Complex


@pytest.mark.parametrize("fmt", FORMATS)
def test_excluded_candidate_round_trips_gated_and_certified(fmt):
    """Gated candidates (phi=None) from the certified prune must serialize,
    and the certification record (ii_ceiling, gated) must survive the
    round-trip -- for both gated and measured candidates.
    """
    gated = ExcludedCandidate((0, 1), None, ii_ceiling=0.25, gated=True)
    restored = round_trip(gated, fmt)
    assert restored == gated
    assert restored.phi is None
    assert restored.gated is True
    assert restored.ii_ceiling == 0.25

    measured = ExcludedCandidate((0, 1), 0.1, ii_ceiling=0.5)
    restored = round_trip(measured, fmt)
    assert restored == measured
    assert restored.ii_ceiling == 0.5


@pytest.mark.parametrize("fmt", FORMATS)
def test_kary_substrate_round_trips(fmt):
    obj = examples.gomez_p53_mdm2_substrate()  # ternary p53 + binary Mdm2 units
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert list(restored.unit_labels) == list(obj.unit_labels)
    assert restored.factored_tpm.state_space == obj.factored_tpm.state_space


@pytest.mark.parametrize("fmt", FORMATS)
def test_transition_preserves_noise_background(fmt):
    # OR gate driven by a noised background unit: the EFFECT ratio is
    # nonzero only when noise_background survives the round-trip.
    substrate = Substrate(np.array([[0, 0], [1, 1], [1, 1], [1, 1]]))
    obj = Transition(substrate, (1, 1), (1, 1), (0,), (1,), noise_background=True)
    restored = round_trip(obj, fmt)
    assert restored.noise_background is True
    assert restored == obj
    original_ratio = obj._ratio(Direction.EFFECT, (0,), (1,))
    assert restored._ratio(Direction.EFFECT, (0,), (1,)) == original_ratio
    assert original_ratio != 0.0


@pytest.mark.parametrize("fmt", FORMATS)
def test_null_ac_sia_round_trips(fmt):
    sia = actual._null_ac_sia(make_transition(), Direction.CAUSE)
    restored = round_trip(sia, fmt)
    assert restored == sia
    assert len(restored.account) == 0
    assert len(restored.partitioned_account) == 0


@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_ria_preserves_node_labels(fmt):
    s = actual.sia(make_transition())
    link = next(iter(s.account))
    assert link.ria.unit_labels is not None
    restored = round_trip(s, fmt)
    rlink = next(iter(restored.account))
    assert rlink.ria.unit_labels == link.ria.unit_labels


@pytest.mark.parametrize("fmt", FORMATS)
def test_ac_sia_preserves_reasons_ties_config_provenance(fmt):
    t = make_transition()
    a = actual._null_ac_sia(t, Direction.CAUSE, reasons=[NullResultReason.NO_SYSTEM])
    b = actual._null_ac_sia(t, Direction.CAUSE, alpha=0.5)
    a.set_ties([a, b])
    restored = round_trip(a, fmt)
    assert restored.reasons == [NullResultReason.NO_SYSTEM]
    peers = [p for p in restored.ties if p is not restored]
    assert len(peers) == 1
    assert isinstance(restored.config, ConfigSnapshot)
    assert restored.provenance == a.provenance


def test_ac_sia_loads_without_new_fields():
    sia = actual._null_ac_sia(
        make_transition(), Direction.CAUSE, reasons=[NullResultReason.NO_SYSTEM]
    )
    data = json.loads(serialize.dumps(sia, format="json"))

    def strip(o):
        if isinstance(o, dict):
            for key in ("reasons", "config", "provenance", "tie_peers"):
                o.pop(key, None)
            for v in o.values():
                strip(v)
        elif isinstance(o, list):
            for item in o:
                strip(item)

    strip(data)
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert restored.reasons == []
    assert restored.ties == (restored,)
    assert restored.config is None
    assert restored.provenance is None


@pytest.mark.parametrize("fmt", FORMATS)
def test_reducible_causal_link_round_trips(fmt):
    # Two independent copy units: the joint mechanism is reducible, so its
    # causal link carries a null RIA with purview/partition/probability None.
    sub = Substrate(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float))
    t = Transition(
        sub,
        before_state=(1, 1),
        after_state=(1, 1),
        cause_indices=(0, 1),
        effect_indices=(0, 1),
    )
    link = t.find_causal_link(Direction.CAUSE, (0, 1))
    assert link.alpha == 0.0
    assert link.ria.probability is None
    restored = round_trip(link, fmt)
    assert restored == link
    assert restored.ria.purview == link.ria.purview
    assert restored.ria.partition == link.ria.partition
    assert restored.ria.probability is None
    assert restored.ria.partitioned_probability is None
    assert restored.ria.reasons == link.ria.reasons


@pytest.mark.parametrize("fmt", FORMATS)
def test_substrate_round_trip_preserves_factored_tpm_labels(fmt):
    obj = examples.basic_substrate()
    assert obj.factored_tpm.unit_labels is not None
    restored = round_trip(obj, fmt)
    assert restored.factored_tpm.unit_labels == obj.factored_tpm.unit_labels
