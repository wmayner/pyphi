"""Tests for Substrate.units, System.units, internal _UnitFactors, and legacy hints."""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.core._unit_factors import build_unit_factors
from pyphi.core.unit import Unit
from pyphi.models.state_specification import UnitState
from pyphi.system import System


def test_substrate_units_returns_lightweight_unit_values():
    sub = examples.basic_substrate()
    assert sub.units == (
        Unit(index=0, label="A", alphabet_size=2),
        Unit(index=1, label="B", alphabet_size=2),
        Unit(index=2, label="C", alphabet_size=2),
    )


def test_system_units_returns_unit_states(s):
    assert s.units == (
        UnitState(index=0, state=1, label="A"),
        UnitState(index=1, state=0, label="B"),
        UnitState(index=2, state=0, label="C"),
    )
    assert repr(s.units[0]) == "A"
    assert str(s.units[1]) == "b"


def test_system_units_subset_preserves_substrate_indices_and_labels(s):
    sub_sys = System(s.substrate, s.state, subset=(1, 2))
    assert sub_sys.units == (
        UnitState(index=1, state=0, label="B"),
        UnitState(index=2, state=0, label="C"),
    )


def test_unit_factors_marginals_and_wiring(s):
    # fmt: off
    answer = [
        np.array([
            [[[1, 0],
              [0, 1]],
             [[0, 1],
              [0, 1]]],
        ]),
        np.array([
            [[[1, 0],
              [0, 1]]],
        ]),
        np.array([
            [[[1, 0]],
              [[0, 1]]],
             [[[0, 1]],
               [[1, 0]]],
        ]),
    ]
    # fmt: on
    expected_inputs = [{1, 2}, {2}, {0, 1}]
    expected_outputs = [{2}, {0, 2}, {0, 1}]

    factors = build_unit_factors(
        s.cause_marginal, s.effect_marginal, s.cm, s.state, s.unit_indices
    )
    assert set(factors) == {0, 1, 2}
    for i in range(3):
        uf = factors[i]
        assert uf.index == i
        assert uf.state == s.state[i]
        assert np.array_equal(uf.cause_marginal, uf.effect_marginal)
        assert np.array_equal(uf.cause_marginal, answer[i])
        assert uf.inputs == expected_inputs[i]
        assert uf.outputs == expected_outputs[i]


def test_unit_factors_subset_indices(s):
    factors = build_unit_factors(
        s.cause_marginal, s.effect_marginal, s.cm, s.state, (1, 2)
    )
    assert set(factors) == {1, 2}
    assert factors[1].inputs == {2}
    assert factors[2].inputs == {0, 1}


def test_top_level_unit_exports_and_renamed_hints(s):
    assert pyphi.Unit is Unit
    assert pyphi.UnitState is UnitState
    assert pyphi.UnitLabels is pyphi.labels.UnitLabels

    with pytest.raises(AttributeError, match=r"pyphi\.Unit"):
        _ = pyphi.Node
    with pytest.raises(AttributeError, match=r"pyphi\.UnitLabels"):
        _ = pyphi.NodeLabels
    with pytest.raises(AttributeError, match="units"):
        _ = s.nodes
    with pytest.raises(AttributeError, match="unit_labels"):
        _ = s.node_labels
    with pytest.raises(AttributeError, match="unit_indices"):
        _ = s.node_indices
