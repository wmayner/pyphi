"""Regression checks for label and positional state boundaries in actual causation."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi import exceptions
from pyphi import serialize
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from test.integration.test_a17_indexed_state_roundtrip import (
    _reversed_alphabet_substrate,
)


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_transition_and_directional_views_preserve_state_indices(fmt):
    def roundtrip(obj):
        return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)

    substrate = _reversed_alphabet_substrate()
    units = (0, 1)
    with config.override(**presets.iit3):
        t = actual.Transition(substrate, (1, 1), (0, 0), units, units)
        for copy in (t, t.apply_partition(t.partition), roundtrip(t)):
            assert copy.before_state == (0, 0)
            assert copy.after_state == (1, 1)
            # Index (0, 0) gives 0.15 and 0.20 for the two units switching on.
            assert copy.probability(Direction.EFFECT, units, units) == pytest.approx(
                0.03
            )
            assert copy.cause_system._underlying_system.state == copy.after_state
            assert (
                copy.cause_system._underlying_system.background_state
                == copy.before_state
            )
        restored = roundtrip(t.effect_system)
        assert restored.effect_repertoire(units, units)[1, 1] == pytest.approx(0.03)


def test_labelled_realization_uses_the_observed_positions():
    # Both positional states map to position 0, which is labelled 1.
    substrate = Substrate(
        FactoredTPM(factors=[np.array([[1.0, 0.0], [1.0, 0.0]])], state_space=((1, 0),)),
        cm=np.ones((1, 1), dtype=int),
    )
    on, off = (1,), (0,)
    with config.override(**presets.iit3):
        [transition] = actual.transitions(substrate, off, on)
        assert transition.before_state == (1,)
        assert transition.after_state == (0,)
        assert actual.events(substrate, off, on, on) == ()
        assert actual.nexus(substrate, off, on) == ()
        assert actual.causal_nexus(substrate, off, on).alpha == 0
        with pytest.raises(exceptions.TransitionUnreachableError):
            actual.transitions(substrate, on, off)
