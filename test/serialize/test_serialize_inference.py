"""Round-trip serialization of estimation-layer objects."""

import numpy as np
import pytest

import pyphi
from pyphi import serialize
from pyphi.inference import estimate_substrate
from pyphi.inference import phi_posterior

FORMATS = ["json", "msgpack"]


def round_trip(obj, fmt):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


@pytest.fixture(scope="module")
def posterior():
    traj = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]] * 5)
    return estimate_substrate(traj, regime="observational")


@pytest.mark.parametrize("fmt", FORMATS)
def test_substrate_posterior_round_trip(posterior, fmt):
    restored = round_trip(posterior, fmt)
    np.testing.assert_array_equal(restored.alpha_on, posterior.alpha_on)
    np.testing.assert_array_equal(restored.alpha_off, posterior.alpha_off)
    assert restored.regime == posterior.regime
    assert restored.prior == pytest.approx(posterior.prior)
    np.testing.assert_array_equal(restored.coverage.counts, posterior.coverage.counts)
    assert restored.provenance.estimator == posterior.provenance.estimator
    # A restored posterior is fully functional.
    a = restored.sample(seed=11)
    b = posterior.sample(seed=11)
    np.testing.assert_array_equal(
        np.asarray(a.factored_tpm.factor(0)), np.asarray(b.factored_tpm.factor(0))
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_phi_posterior_round_trip(posterior, fmt):
    with pyphi.config.override(progress_bars=False):
        pp = phi_posterior(posterior, (1, 0, 0), n_samples=4, seed=3)
    restored = round_trip(pp, fmt)
    np.testing.assert_array_equal(restored.samples, pp.samples)
    assert restored.complex_samples == pp.complex_samples
    assert restored.seed == pp.seed
    assert restored.regime == pp.regime
    assert restored.p_positive == pytest.approx(pp.p_positive)
    with pytest.raises(TypeError):
        float(restored)  # coercion semantics survive the round trip


# ---- units with more than two states ----


@pytest.fixture(scope="module")
def mixed_posterior():
    """A ternary unit and a binary unit, with some states never visited."""
    trajectory = np.array([[0, 0], [2, 1], [1, 1], [2, 0], [0, 1], [2, 1], [1, 0]] * 3)
    return estimate_substrate(
        trajectory, regime="observational", alphabet=(3, 2), unit_labels=("A", "B")
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_estimator_snapshots_own_their_nested_data(fmt):
    from pyphi.provenance import Provenance

    source = {"alphabet": [3, 2], "prior": {"counts": [1]}}
    first = Provenance.capture(estimator=source)
    source["alphabet"][0] = 9
    second = Provenance.capture(estimator=first.estimator)
    for prov in (first, second, round_trip(second, fmt)):
        exported = dict(prov.estimator)
        exported["alphabet"][1] = 8
        exported["prior"]["counts"].append(2)
        assert prov.estimator == {"alphabet": [3, 2], "prior": {"counts": [1]}}
        with pytest.raises(TypeError):
            prov.estimator["prior"] = {}
    assert first.estimator["alphabet"] == [3, 2]


@pytest.mark.parametrize("fmt", FORMATS)
def test_kary_substrate_posterior_round_trip(mixed_posterior, fmt):
    restored = round_trip(mixed_posterior, fmt)
    assert restored == mixed_posterior
    assert restored.alphabet == (3, 2)
    assert [unit.shape for unit in restored.alpha] == [(6, 3), (6, 2)]
    for mine, theirs in zip(restored.alpha, mixed_posterior.alpha, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert restored.coverage.alphabet == (3, 2)
    assert (
        restored.coverage.uncovered_states == mixed_posterior.coverage.uncovered_states
    )
    assert restored.provenance.estimator == mixed_posterior.provenance.estimator
    assert tuple(restored.unit_labels) == ("A", "B")
    a = restored.sample(seed=11)
    b = mixed_posterior.sample(seed=11)
    for i in range(2):
        np.testing.assert_array_equal(
            np.asarray(a.factored_tpm.factor(i)), np.asarray(b.factored_tpm.factor(i))
        )


@pytest.mark.parametrize("fmt", FORMATS)
def test_kary_phi_posterior_round_trip(mixed_posterior, fmt):
    with pyphi.config.override(progress_bars=False):
        pp = phi_posterior(
            mixed_posterior, (2, 1), n_samples=3, seed=3, formalism="IIT_4_0_2026"
        )
    restored = round_trip(pp, fmt)
    assert restored == pp
    assert restored.coverage.alphabet == (3, 2)
    assert restored.coverage.n_states == 6


@pytest.mark.parametrize("fmt", FORMATS)
def test_binary_posterior_is_saved_as_alpha_on_and_alpha_off(posterior, fmt):
    """A binary posterior keeps the two-array form, and a document without
    the fields for other alphabets loads as binary."""
    import msgspec

    decode = msgspec.json.decode if fmt == "json" else msgspec.msgpack.decode
    encode = msgspec.json.encode if fmt == "json" else msgspec.msgpack.encode
    document = decode(serialize.dumps(posterior, format=fmt))
    payload = document["payload"]
    assert payload["alpha"] is None
    assert payload["alpha_on"] is not None
    assert payload["coverage"]["alphabet"] is None
    del payload["alpha"]
    del payload["coverage"]["alphabet"]
    restored = serialize.loads(encode(document), format=fmt)
    assert restored == posterior
    assert restored.is_binary
