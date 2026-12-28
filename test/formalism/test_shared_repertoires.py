"""Repertoires and factors that several searches share, against direct calculations."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.core import repertoire_algebra as ra
from pyphi.formalism.iit4 import _cause_purviews
from pyphi.formalism.iit4 import _effect_purviews
from pyphi.formalism.iit4 import _kernels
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


@pytest.mark.parametrize("inputs", [7, 8])
def test_cause_table_key_with_ternary_input_and_background(inputs):
    """Letters zero and one agree, but the third letter changes the output."""
    shapes = (3,) + (2,) * inputs
    law = np.full((*shapes, 2), 0.5)
    law[2, ..., 0] = 0.25
    law[2, ..., 1] = 0.75
    sub = Substrate.from_factors(
        [np.full(3, 1 / 3), law, *[np.full(2, 0.5) for _ in range(inputs - 1)]],
        parents=[(), tuple(range(inputs + 1)), *[() for _ in range(inputs - 1)]],
    )
    with (
        IIT_4_CONFIG,
        config.override(background_conditioning="CONDITION_CURRENT_STATE"),
    ):
        system = System(sub, (0,) * (inputs + 1), subset=tuple(range(inputs)))
        tables = _kernels.factor_tables(system)
        assert len(tables.cause_inputs[1]) == inputs
        a = tables.cause_table(1, (0,) * inputs)
        b = tables.cause_table(1, (2,) + (0,) * (inputs - 1))
        assert (a[0], b[0]) == (0.5, 0.25)
        assert a[-1] == b[-1]


def test_cause_tables_share_only_bitwise_invariant_inputs():
    """Declared edges remain in the masks even when a column ignores them."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    on = np.where(bits[:, 0] ^ bits[:, 4], 0.75, 0.25)
    table = np.broadcast_to(on[:, None], (256, 8)).copy()
    table[-1, 1] = np.nextafter(table[-1, 1], 1.0)
    with IIT_4_CONFIG:
        system = System(Substrate(table), (1,) * 8)
        tables = _kernels.factor_tables(system)
        assert tables.cause_inputs[0] == tuple(range(8))
        seen = set()
        for state in map(tuple, bits.tolist()):
            actual = tables.cause_table(0, state)
            expected = _kernels.subset_table(tables.cause_likelihood(0), state)
            np.testing.assert_array_equal(actual, expected)
            seen.add(id(actual))
        assert len(seen) == 4
        first = tables.cause_table(1, (1,) * 8)
        second = tables.cause_table(1, (1,) * 7 + (0,))
        assert first[0] != second[0]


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
                assert actual.flags.owndata and not actual.flags.writeable
                np.testing.assert_array_equal(actual, expected, strict=True)
                assert actual.sum() == expected.sum()
                assert actual.mean() == expected.mean()


def test_shared_cause_scope():
    """Decline unsupported alphabets, omitted inputs and sparse requests."""
    units = (0, 1, 2)
    purviews = tuple(powerset(units, nonempty=True))
    by_purview = _cause_purviews.by_purview
    assert by_purview(build("mixed_233"), units, purviews) is None
    partial = _three_targets(partial=True)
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


@pytest.mark.parametrize("name", ["binary4", "mixed_233", "binary_with_background"])
def test_shared_effect_factors_match_direct_repertoires(name):
    """State selection needs both repertoires in direct arithmetic order."""
    system = build(name)
    all_purviews = tuple(powerset(system.unit_indices, nonempty=True))
    for mechanism in all_purviews:
        pair = _effect_purviews.by_purview(system, mechanism, all_purviews)
        for purview in all_purviews:
            rep, ue = pair(purview)
            assert not rep.flags.writeable and not ue.flags.writeable
            np.testing.assert_array_equal(
                rep, ra.effect_repertoire(system, mechanism, purview)
            )
            np.testing.assert_array_equal(
                ue,
                ra.unconstrained_forward_effect_repertoire(system, mechanism, purview),
            )


@pytest.mark.parametrize("limit", [256, 432])
def test_dense_binary_effect_product_in_slices(monkeypatch, limit):
    """Fix two or one output coordinates of a 16 × 81 entry product."""
    units = tuple(range(4))
    system = System(random_substrate(SEED, (2,) * 4), (1, 0, 1, 0))
    purviews = tuple(powerset(units, nonempty=True))
    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", limit)
    padded = Spy(monkeypatch, _effect_purviews, "_padded")
    pair = _effect_purviews.by_purview(system, units, purviews)
    assert padded.calls == 1 and not padded.declined
    for p in purviews:
        _, ue = pair(p)
        ref = ra.unconstrained_forward_effect_repertoire(system, units, p)
        assert not ue.flags.writeable
        np.testing.assert_array_equal(ue, ref)


def _three_targets(*, partial):
    # Input 0 feeds every target. Inputs 1 and 2 are private unless 1 also
    # feeds target 2, in which case the shared inputs depend on the purview.
    cm = np.array([[1, 1, 1], [1, 0, int(partial)], [0, 1, 0]])
    x = (np.arange(8)[:, None] >> np.arange(3)) & 1
    return System(Substrate(0.1 + (x @ cm) * 0.2, cm=cm), (1, 0, 1))


@pytest.mark.parametrize("partial", [False, True])
def test_effect_factor_scope_and_budget(monkeypatch, partial):
    units = (0, 1, 2)
    purviews = tuple(powerset(units, nonempty=True))
    system = _three_targets(partial=partial)
    # The padded table has 2 × 3³ entries. Binary alignment uses 2⁶.
    cap = 64 if partial else 54
    padded = Spy(monkeypatch, _effect_purviews, "_padded")
    aligned = Spy(monkeypatch, _effect_purviews, "_aligned_binary")
    factors = Spy(monkeypatch, ra, "_marginalized_effect_factor")
    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", cap - 1)
    fallback = _effect_purviews.by_purview(system, units, purviews)
    assert padded.declined == aligned.declined == 1
    assert not factors.calls

    monkeypatch.setattr(_effect_purviews, "_MAX_PRODUCT_ENTRIES", cap)
    pair = _effect_purviews.by_purview(system, units, purviews)
    assert padded.calls == 2 and padded.declined == 1 + int(partial)
    assert aligned.calls == 1 + int(partial) and aligned.declined == 1
    for p in purviews:
        rep, ue = pair(p)
        ref, uref = fallback(p)
        np.testing.assert_array_equal(rep, ref)
        np.testing.assert_array_equal(ue, uref)
        np.testing.assert_array_equal(
            ue, ra.unconstrained_forward_effect_repertoire(system, units, p)
        )
