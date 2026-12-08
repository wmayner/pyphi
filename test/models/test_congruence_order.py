"""The joint resolution of tied readings does not depend on the order in
which the distinctions are listed.

Tied readings of several distinctions are resolved together, by the
structure integrated information Φ of each combination of readings. These
tests drive the selection code with prescribed Σφ_r scores, so that the
scores sit exactly where the rule is delicate: on a chain of values each
within tolerance of its neighbour but not of the far end.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

import pyphi.relations
from pyphi import numerics
from pyphi.models import distinctions as D
from pyphi.warnings import PyPhiWarning

EPS = 1e-13  # the default comparison tolerance
X = 0.5
STEP = 0.8 * EPS  # neighbours on the chain are tied; two steps apart are not


class Reading:
    def __init__(self, name: str) -> None:
        self.name = name
        self.purview = (0,)
        self.specified_state = SimpleNamespace(state=name)
        self.purview_margin = 0.0

    def __repr__(self) -> str:
        return self.name


class FakeDistinction:
    def __init__(self, mechanism, cause, effect) -> None:
        self.mechanism = mechanism
        self.cause = cause
        self.effect = effect


def _install(monkeypatch, options, scores) -> None:
    """Make the selection code see ``options`` as each distinction's
    congruent readings and ``scores`` as the Σφ_r of each combination of
    effect readings (keyed by effect names with the mechanisms ordered by
    size, then lexicographically)."""
    mechanisms = sorted(options, key=lambda m: (len(m), m))

    class FakeRelations:
        def __init__(self, resolved) -> None:
            self.resolved = resolved

        def sum_phi(self) -> float:
            effect = {d.mechanism: d.effect.name for d in self.resolved}
            return scores[tuple(effect[m] for m in mechanisms)]

    monkeypatch.setattr(
        D,
        "_congruent_reading_options",
        lambda distinction, _system_state: options[distinction.mechanism],
    )
    monkeypatch.setattr(D, "ResolvedDistinctions", list)
    monkeypatch.setattr(pyphi.relations, "AnalyticalRelations", FakeRelations)


def _selected(distinctions, mechanisms) -> tuple[str, ...]:
    resolved = D._resolve_congruence_jointly(list(distinctions), None)
    effect = {d.mechanism: d.effect.name for d in resolved}
    return tuple(effect[m] for m in mechanisms)


def _two_distinctions():
    a1, a2, b1, b2 = Reading("A1"), Reading("A2"), Reading("B1"), Reading("B2")
    options = {
        (0,): ([Reading("cA")], [a1, a2]),
        (1,): ([Reading("cB")], [b1, b2]),
    }
    distinctions = [
        FakeDistinction((0,), options[(0,)][0][0], a1),
        FakeDistinction((1,), options[(1,)][0][0], b1),
    ]
    return options, distinctions


def test_tolerance_chain_selection_is_order_independent(monkeypatch) -> None:
    options, distinctions = _two_distinctions()
    # (A2, B1) < (A1, B1) = (A2, B2) < (A1, B2), each step 0.8 tolerances.
    scores = {
        ("A1", "B1"): X + STEP,
        ("A1", "B2"): X + 2 * STEP,
        ("A2", "B1"): X,
        ("A2", "B2"): X + STEP,
    }
    # Premise: neighbours are tied, the two ends are not.
    assert numerics.eq(X, X + STEP)
    assert numerics.eq(X + STEP, X + 2 * STEP)
    assert not numerics.eq(X, X + 2 * STEP)
    _install(monkeypatch, options, scores)

    forward = _selected(distinctions, [(0,), (1,)])
    backward = _selected(reversed(distinctions), [(0,), (1,)])
    assert forward == backward
    # The family is every combination within tolerance of the maximum; the
    # winner is its lexicographically first member.
    assert forward == ("A1", "B1")
    assert numerics.eq(scores[forward], max(scores.values()))


def test_exact_tie_selection_is_order_independent(monkeypatch) -> None:
    options, distinctions = _two_distinctions()
    scores = {
        ("A1", "B1"): 0.5,
        ("A1", "B2"): 1.0,
        ("A2", "B1"): 1.0,
        ("A2", "B2"): 0.5,
    }
    _install(monkeypatch, options, scores)
    forward = _selected(distinctions, [(0,), (1,)])
    backward = _selected(reversed(distinctions), [(0,), (1,)])
    assert forward == backward == ("A1", "B2")


def test_selected_reading_is_within_tolerance_of_the_maximum(monkeypatch) -> None:
    # One distinction with three readings whose scores rise along the chain
    # in key order. A family anchored on the first score seen would stop at
    # the middle reading and never reach the maximum; anchored on the exact
    # maximum, it holds the middle and the top reading only.
    a1, a2, a3 = Reading("A1"), Reading("A2"), Reading("A3")
    b1 = Reading("B1")
    options = {
        (0,): ([Reading("cA")], [a1, a2, a3]),
        (1,): ([Reading("cB")], [b1]),
    }
    scores = {
        ("A1", "B1"): X,
        ("A2", "B1"): X + STEP,
        ("A3", "B1"): X + 2 * STEP,
    }
    _install(monkeypatch, options, scores)
    distinctions = [
        FakeDistinction((0,), options[(0,)][0][0], a1),
        FakeDistinction((1,), options[(1,)][0][0], b1),
    ]
    forward = _selected(distinctions, [(0,), (1,)])
    backward = _selected(reversed(distinctions), [(0,), (1,)])
    assert forward == backward == ("A2", "B1")
    assert numerics.eq(scores[forward], max(scores.values()))
    assert not numerics.eq(scores[("A1", "B1")], max(scores.values()))


def test_three_distinctions_every_listing_order(monkeypatch) -> None:
    readings = {
        m: [Reading(f"{label}1"), Reading(f"{label}2")]
        for m, label in [((0,), "A"), ((1,), "B"), ((0, 1), "C")]
    }
    options = {m: ([Reading(f"c{m}")], readings[m]) for m in readings}
    mechanisms = [(0,), (1,), (0, 1)]  # by size, then lexicographically
    # Scores on a chain indexed by how many second readings are chosen.
    scores = {
        combo: X + STEP * sum(name.endswith("2") for name in combo)
        for combo in itertools.product(
            *([r.name for r in readings[m]] for m in mechanisms)
        )
    }
    _install(monkeypatch, options, scores)
    distinctions = [
        FakeDistinction(m, options[m][0][0], readings[m][0]) for m in mechanisms
    ]
    results = {
        _selected(order, mechanisms) for order in itertools.permutations(distinctions)
    }
    assert len(results) == 1
    (selected,) = results
    best = max(scores.values())
    assert numerics.eq(scores[selected], best)
    # Smallest key among the combinations within tolerance of the maximum.
    tied = sorted(combo for combo, value in scores.items() if numerics.eq(value, best))
    assert selected == tied[0]


def test_output_keeps_the_listing_order(monkeypatch) -> None:
    options, distinctions = _two_distinctions()
    scores = dict.fromkeys(itertools.product(["A1", "A2"], ["B1", "B2"]), 1.0)
    _install(monkeypatch, options, scores)
    forward = D._resolve_congruence_jointly(list(distinctions), None)
    backward = D._resolve_congruence_jointly(list(reversed(distinctions)), None)
    assert [d.mechanism for d in forward] == [(0,), (1,)]
    assert [d.mechanism for d in backward] == [(1,), (0,)]


def test_greedy_pass_is_order_independent(monkeypatch) -> None:
    options, distinctions = _two_distinctions()
    scores = {
        ("A1", "B1"): X + STEP,
        ("A1", "B2"): X + 2 * STEP,
        ("A2", "B1"): X,
        ("A2", "B2"): X + STEP,
    }
    _install(monkeypatch, options, scores)
    # Force the greedy pass used above the exact-resolution bound.
    monkeypatch.setattr(D, "_JOINT_READING_BOUND", 1)
    with pytest.warns(PyPhiWarning, match="resolving greedily"):
        forward = _selected(distinctions, [(0,), (1,)])
    with pytest.warns(PyPhiWarning, match="resolving greedily"):
        backward = _selected(reversed(distinctions), [(0,), (1,)])
    assert forward == backward
