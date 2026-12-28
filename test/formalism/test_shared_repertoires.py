"""Repertoires and factors that several searches share, against direct calculations."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.core import repertoire_algebra as ra
from pyphi.formalism.iit4 import _cause_purviews
from pyphi.formalism.iit4 import _effect_purviews
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG
from test.formalism.search_systems import SEED
from test.formalism.search_systems import build
from test.formalism.search_systems import random_substrate


class Spy:
    """Count the calls of a module-level function, and its ``None`` results."""

    def __init__(self, monkeypatch, module, name):
        self.calls = self.declined = 0
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            self.calls += 1
            result = original(*args, **kwargs)
            self.declined += result is None
            return result

        monkeypatch.setattr(module, name, wrapper)


def test_probabilities_for_each_subset_of_the_inputs():
    """The first two states of the ternary input have the same effect, the last another.

    A seventh or eighth input has none.
    """
    law = np.full((3,) + (2,) * 6 + (2,), 0.5)
    law[2, ..., 0] = 0.25
    law[2, ..., 1] = 0.75
    sub = Substrate.from_factors(
        [np.full(3, 1 / 3), law, *[np.full(2, 0.5) for _ in range(5)]],
        parents=[(), tuple(range(7)), *[() for _ in range(5)]],
    )
    with IIT_4_CONFIG:
        tables = System(sub, (0,) * 7)._unit_tables(Direction.CAUSE)
    average = (0.5 + 0.5 + 0.25) / 3
    for state, given_state in enumerate([0.5, 0.5, 0.25]):
        cells, inputs = tables.subsets(1, 0, {0: state, **dict.fromkeys(range(1, 7), 0)})
        assert inputs == (0,)
        np.testing.assert_allclose(cells, [average, given_state], rtol=1e-15)


def test_a_small_dependence_is_not_dropped():
    """An input is left out only if it doesn't change any probability at all."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    on = np.where(bits[:, 0] ^ bits[:, 4], 0.75, 0.25)
    table = np.broadcast_to(on[:, None], (256, 8)).copy()
    table[-1, 1] = np.nextafter(table[-1, 1], 1.0)
    with IIT_4_CONFIG:
        tables = System(Substrate(table), (1,) * 8)._unit_tables(Direction.CAUSE)
    assert tables.inputs(0) == {0, 4}
    assert tables.inputs(1) == set(range(8))
    for unit, state in itertools.product((0, 1), map(tuple, bits.tolist())):
        cells, inputs = tables.subsets(unit, 1, dict(enumerate(state)))
        by_state = table[:, unit].reshape((2,) * 8, order="F")
        for kept in range(1 << len(inputs)):
            index = [slice(None)] * 8
            for position, i in enumerate(inputs):
                if kept >> position & 1:
                    index[i] = state[i]
            expected = (
                math.fsum(by_state[tuple(index)].flat) / by_state[tuple(index)].size
            )
            assert cells[kept] == pytest.approx(expected, rel=1e-15)


def test_shared_cause_likelihoods_match_direct_repertoires():
    """Keep every binary mean and product in direct arithmetic order."""
    system = System(random_substrate(SEED, (2,) * 4), (1, 0, 1, 0))
    purviews = tuple(powerset(system.unit_indices, nonempty=True))
    with ra.transient_repertoires():
        for mechanism in purviews:
            forward = _cause_purviews.by_purview(system, mechanism, purviews)
            assert forward is not None
            for p in purviews:
                actual = forward(p)
                expected = ra.forward_cause_repertoire(system, mechanism, p)
                # It must not keep the table of all purviews in memory.
                assert actual.base.size == actual.size
                assert not actual.flags.writeable
                np.testing.assert_array_equal(actual, expected, strict=True)
                assert actual.sum() == expected.sum()
                assert actual.mean() == expected.mean()


def test_shared_cause_scope():
    """Decline unsupported alphabets, omitted inputs and sparse requests."""
    units = (0, 1, 2)
    purviews = tuple(powerset(units, nonempty=True))
    by_purview = _cause_purviews.by_purview
    assert by_purview(build("mixed_233"), units, purviews) is None
    partial = _partly_shared_inputs()
    assert by_purview(partial, units, [(0,), (1,), (0, 1)]) is None
    whole = (0, 1, 2, 3)
    assert by_purview(build("binary4"), whole, [(0,), whole]) is None


def test_shared_cause_budget_preserves_selection(monkeypatch):
    """Check the public result at the exact allocation limit and just below."""
    units = (0, 1, 2)
    sub = random_substrate(SEED, (2,) * 3)
    purviews = tuple(powerset(units, nonempty=True))
    spy = Spy(monkeypatch, _cause_purviews, "by_purview")

    def run(limit):
        monkeypatch.setattr(_cause_purviews, "_MAX_ENTRIES", limit)
        cause = System(sub, (0, 1, 1)).mic(units, purviews=purviews)
        return (
            cause.purview,
            cause.phi,
            cause.purview_margin,
            tuple((t.purview, t.partition) for t in cause.purview_ties),
        )

    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        shared = run(3**3)
        assert spy.calls == 1 and spy.declined == 0
        assert run(3**3 - 1) == shared
        assert spy.calls == 2 and spy.declined == 1


def _partly_shared_inputs():
    """Return a system whose units share different inputs in different purviews."""
    cm = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 0]])
    x = (np.arange(8)[:, None] >> np.arange(3)) & 1
    return System(Substrate(0.1 + (x @ cm) * 0.2, cm=cm), (1, 0, 1))


@pytest.mark.parametrize("limit", [1 << 22, 1])
@pytest.mark.parametrize("name", ["binary4", "mixed_233", "binary_with_background"])
def test_shared_effect_repertoires_match_direct_repertoires(monkeypatch, name, limit):
    """One table for all purviews gives the same repertoires as one calculation each."""
    monkeypatch.setattr(_effect_purviews, "_MAX_ENTRIES", limit)
    table = Spy(monkeypatch, _effect_purviews, "_table")
    system = build(name)
    purviews = tuple(powerset(system.unit_indices, nonempty=True))
    for mechanism in purviews:
        pair = _effect_purviews.by_purview(system, mechanism, purviews)
        for purview in purviews:
            rep, ue = pair(purview)
            assert not rep.flags.writeable and not ue.flags.writeable
            np.testing.assert_array_equal(
                rep, ra.effect_repertoire(system, mechanism, purview), strict=True
            )
            np.testing.assert_allclose(
                ue,
                ra.unconstrained_forward_effect_repertoire(system, mechanism, purview),
                rtol=1e-15,
                strict=True,
            )
    assert table.calls == (0 if limit == 1 else len(purviews))
