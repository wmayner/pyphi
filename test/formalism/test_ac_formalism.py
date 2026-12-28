"""Tests for the Actual Causation formalism object and registry."""

from __future__ import annotations

import pytest

from pyphi import Direction
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import colliding_formalism_fields
from pyphi.formalism.actual_causation.formalism import _resolve_ac_measures
from pyphi.formalism.base import ACTUAL_CAUSATION_FORMALISM_REGISTRY
from pyphi.formalism.base import ActualCausationFormalism
from pyphi.formalism.base import ActualCausationFormalismRegistry
from pyphi.formalism.base import MeasureNotCompatibleError


def test_ac_formalism_registry_exists_and_is_typed():
    assert isinstance(
        ACTUAL_CAUSATION_FORMALISM_REGISTRY, ActualCausationFormalismRegistry
    )


def test_ac_formalism_registry_rejects_wrong_shape():
    registry = ActualCausationFormalismRegistry()
    with pytest.raises(TypeError):
        registry.register("BOGUS", object())


def test_ac_config_version_default_and_override():
    assert config.formalism.actual_causation.version == "AC_2019"
    with config.override({"actual_causation.version": "AC_2019"}):
        assert config.formalism.actual_causation.version == "AC_2019"


def test_version_is_colliding_field():
    """``version`` exists in both IIT and AC sub-namespaces, so the bare leaf
    is ambiguous: flat reads/writes raise and the dotted forms are required."""
    assert "version" in colliding_formalism_fields()
    with pytest.raises(AttributeError):
        _ = config.version
    with pytest.raises(ConfigurationError), config.override(version="AC_2019"):
        pass


def test_ac2019_formalism_registered_and_satisfies_protocol():
    formalism = ACTUAL_CAUSATION_FORMALISM_REGISTRY["AC_2019"]
    assert isinstance(formalism, ActualCausationFormalism)
    assert formalism.name == "AC_2019"
    assert "PMI" in formalism.compatible_measures
    assert "WPMI" in formalism.compatible_measures


def test_ac_formalism_rejects_incompatible_measure():
    formalism = ACTUAL_CAUSATION_FORMALISM_REGISTRY["AC_2019"]
    # An IIT measure name is not in AC's compatible_measures.
    with pytest.raises(MeasureNotCompatibleError):
        _resolve_ac_measures(
            formalism, alpha_measure_name="GENERALIZED_INTRINSIC_DIFFERENCE"
        )


def test_ac_formalism_resolves_default_measures():
    formalism = ACTUAL_CAUSATION_FORMALISM_REGISTRY["AC_2019"]
    resolved = _resolve_ac_measures(formalism)
    assert callable(resolved["alpha_measure"])
    assert callable(resolved["partitioned_repertoire_scheme"])


def test_ac_formalism_unknown_version_raises():
    with pytest.raises(KeyError):
        ACTUAL_CAUSATION_FORMALISM_REGISTRY["NOPE"]


def test_public_api_dispatches_through_active_formalism():
    """The public AC entry points resolve the formalism from the registry by
    ``config.formalism.actual_causation.version``; an unknown version raises
    KeyError, which is only possible if dispatch goes through the registry.
    (The config rejects an unknown version when it is written, so the check is
    switched off to reach dispatch.)"""
    transition = examples.prevention_transition()
    # Default version computes a result.
    assert actual.account(transition) is not None
    with config.override({"actual_causation.version": "NOPE"}, validate_config=False):
        with pytest.raises(KeyError):
            actual.account(transition)
        with pytest.raises(KeyError):
            actual.sia(transition)
        with pytest.raises(KeyError):
            transition.find_causal_link(Direction.CAUSE, (2,))


@pytest.mark.parametrize(
    "method, args",
    [
        ("evaluate_account", (Direction.BIDIRECTIONAL,)),
        ("evaluate_system", (Direction.BIDIRECTIONAL,)),
        ("evaluate_mechanism", (Direction.EFFECT, (0,), (2,))),
        ("evaluate_causal_link", (Direction.EFFECT, (0,))),
    ],
)
def test_a_misspelt_option_raises(method, args):
    """Ignoring it would compute something other than what was asked for."""
    formalism = ACTUAL_CAUSATION_FORMALISM_REGISTRY["AC_2019"]
    with pytest.raises(TypeError, match="mechansims"):
        getattr(formalism, method)(
            examples.prevention_transition(), *args, mechansims=[(0,)]
        )
