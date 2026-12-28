import json

import numpy as np
import pytest

import pyphi
from pyphi import serialize
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.labels import UnitLabels
from pyphi.measures.distribution import DistanceResult
from pyphi.measures.distribution import kld
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.provenance import Provenance

FORMATS = ["json", "msgpack"]


def round_trip(obj, fmt):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


def make_state_spec(direction=Direction.CAUSE, state=(1, 0)):
    return StateSpecification(
        direction=direction,
        purview=(0, 1),
        state=state,
        intrinsic_specification=0.25,
        repertoire=np.array([[0.1, 0.4], [0.3, 0.2]]),
        unconstrained_repertoire=np.array([[0.25, 0.25], [0.25, 0.25]]),
    )


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("obj", [0.375])
def test_phi_value_round_trips_as_float(obj, fmt):
    restored = round_trip(obj, fmt)
    assert restored == 0.375
    assert type(restored) is float


@pytest.mark.parametrize("fmt", FORMATS)
def test_distance_result_round_trips(fmt):
    obj = DistanceResult(0.5, method="EMD")
    restored = round_trip(obj, fmt)
    assert restored == obj
    assert type(restored) is DistanceResult
    assert restored.method == "EMD"


@pytest.mark.parametrize("fmt", FORMATS)
def test_nonfinite_values_retain_sign_and_distance_metadata(fmt):
    divergence = kld(np.array([0.5, 0.5]), np.array([0.0, 1.0]))
    result = round_trip(divergence, fmt)
    assert result == np.inf and isinstance(result, DistanceResult)
    assert result.method == divergence.method == "KLD"
    assert result.asymmetric == divergence.asymmetric
    assert str(result) == "inf"
    values = round_trip((np.inf, -np.inf, float("nan")), fmt)
    assert values[:2] == (np.inf, -np.inf)
    assert np.isnan(values[2])
    assert round_trip(np.float64(1.25), fmt) == 1.25


@pytest.mark.parametrize("fmt", FORMATS)
def test_primitive_scalars_use_one_policy_in_sequences_and_alone(fmt):
    values = [np.bool_(True), np.int64(2), np.float32(1.25), np.str_("nan")]
    restored = round_trip(values, fmt)
    for original, item in zip(values, restored, strict=True):
        assert item == round_trip(original, fmt) == original.item()
        assert type(item) is type(original.item())
    record = round_trip(Provenance.capture(wall_time=np.inf), fmt)
    assert record.wall_time == np.inf


def test_untyped_nonfinite_metadata_identifies_field_before_json_write(tmp_path):
    result = DistanceResult(1.0, method="custom", samples={"values": [np.inf]})
    path = tmp_path / "result.json"
    with pytest.raises(ValueError, match=r"aux.samples.values\[0\].*msgpack"):
        serialize.save(result, path)
    assert not path.exists()
    assert round_trip(result, "msgpack").samples == result.samples
    record = Provenance.capture(estimator={"nested": [np.nan]})
    with pytest.raises(ValueError, match=r"estimator.nested\[0\].*msgpack"):
        serialize.dumps(record)
    assert np.isnan(round_trip(record, "msgpack").estimator["nested"][0])


@pytest.mark.parametrize("fmt", FORMATS)
def test_node_labels_round_trips(fmt):
    obj = UnitLabels(("A", "B", "C"), (0, 1, 2))
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_round_trips(fmt):
    obj = make_state_spec()
    restored = round_trip(obj, fmt)
    assert restored == obj


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_preserves_tie_peers(fmt):
    a = make_state_spec()
    b = make_state_spec(state=(0, 1))
    a.set_ties((a, b))
    b.set_ties((a, b))
    restored = round_trip(a, fmt)
    assert restored == a
    # The tie peer is reconstructed and mutual.
    peers = [t for t in restored.ties if t is not restored]
    assert len(peers) == 1
    assert restored in peers[0].ties


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_shares_only_the_original_arrays_in_order(fmt):
    a = make_state_spec()
    b = StateSpecification(
        direction=a.direction,
        purview=a.purview,
        state=(0, 1),
        intrinsic_specification=a.intrinsic_specification,
        repertoire=a.repertoire,
        unconstrained_repertoire=np.array([[0.1, 0.2], [0.3, 0.4]]),
    )
    for spec in (a, b):
        spec.set_ties((b, a))
    loaded = round_trip(a, fmt)
    first, second = loaded.ties
    assert second is loaded
    assert first.ties is loaded.ties
    assert first.repertoire is second.repertoire
    assert first.unconstrained_repertoire is not second.unconstrained_repertoire
    np.testing.assert_array_equal(
        first.unconstrained_repertoire, b.unconstrained_repertoire
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_selected_state_copy_preserves_the_originals_annotation(fmt):
    original = make_state_spec()
    selected = make_state_spec()
    original.set_unit_labels(UnitLabels(("A", "B"), (0, 1)))
    selected.set_unit_labels(UnitLabels(("X", "Y"), (0, 1)))
    original.set_ties((original,))
    selected.set_ties(original.ties)
    restored = round_trip(selected, fmt)
    assert restored.unit_labels == selected.unit_labels
    (peer,) = restored.ties
    assert peer is not restored
    assert peer.unit_labels == original.unit_labels
    assert peer.ties is restored.ties


def test_uniform_state_family_keeps_one_pair_of_arrays():
    n = 8
    with pyphi.config.override(**presets.iit4_2026):
        sub = pyphi.Substrate(np.full((2**n, n), 0.5))
        system = pyphi.System(sub, (0,) * n)
        spec = system.intrinsic_specification(
            Direction.EFFECT,
            system.unit_indices,
            system.unit_indices,
            specification_measure=pyphi.config.formalism.iit.specification_measure,
        )
    assert len(spec.ties) == 2**n
    data = serialize.dumps(spec, format="msgpack")
    # Two float64 arrays plus a bounded record per state.
    assert len(data) < 512 * len(spec.ties)
    loaded = serialize.loads(data, format="msgpack")
    assert [t.state for t in loaded.ties] == [t.state for t in spec.ties]
    assert all(t.repertoire is loaded.repertoire for t in loaded.ties)
    assert all(
        t.unconstrained_repertoire is loaded.unconstrained_repertoire
        for t in loaded.ties
    )
    np.testing.assert_array_equal(loaded.repertoire, spec.repertoire)
    np.testing.assert_array_equal(
        loaded.unconstrained_repertoire, spec.unconstrained_repertoire
    )


def test_standalone_state_cannot_inherit_a_repertoire():
    doc = json.loads(serialize.dumps(make_state_spec()))
    doc["payload"]["repertoire"] = None
    with pytest.raises(ValueError, match="repertoire"):
        serialize.loads(json.dumps(doc).encode())


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_preserves_singleton_ties(fmt):
    # A computed tie family with no peers is (self,); it must not collapse
    # to the never-computed empty tuple on round-trip.
    obj = make_state_spec()
    obj.set_ties((obj,))
    restored = round_trip(obj, fmt)
    assert len(restored.ties) == 1
    assert restored.ties[0] is restored


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_never_computed_ties_stay_empty(fmt):
    obj = make_state_spec()
    assert obj.ties == ()
    restored = round_trip(obj, fmt)
    assert restored.ties == ()


@pytest.mark.parametrize("fmt", FORMATS)
def test_state_specification_preserves_node_labels(fmt):
    obj = make_state_spec()
    obj.set_unit_labels(UnitLabels(("A", "B"), (0, 1)))
    restored = round_trip(obj, fmt)
    assert restored.unit_labels is not None
    assert tuple(restored.unit_labels) == ("A", "B")
    assert restored.purview_label == obj.purview_label


@pytest.mark.parametrize("fmt", FORMATS)
def test_system_state_specification_round_trips(fmt):
    obj = SystemStateSpecification(
        cause=make_state_spec(Direction.CAUSE),
        effect=make_state_spec(Direction.EFFECT),
    )
    restored = round_trip(obj, fmt)
    assert restored == obj
