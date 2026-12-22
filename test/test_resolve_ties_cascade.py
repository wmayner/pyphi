"""Tests for the cascade tie-resolution primitive.

The cascade walks the IIT postulate hierarchy (Existence → ... →
Composition) to resolve ties at the lowest sufficient postulate. The
``ResolutionContext`` carries the entry-point's escalation budget and
memoization caches.

See ``docs/superpowers/specs/2026-05-13-cascade-execution-model.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pyphi import Substrate
from pyphi import System
from pyphi.resolve_ties import CascadeLevel
from pyphi.resolve_ties import NotAComplex
from pyphi.resolve_ties import ResolutionContext
from pyphi.resolve_ties import cascade
from pyphi.resolve_ties import congruent_distinction_readings
from pyphi.resolve_ties import resolve_complex_tie
from pyphi.resolve_ties import resolve_state_tie
from test.conftest import IIT_4_CONFIG

# ----- Postulate ordering -----


def test_can_escalate_to_returns_true_for_lower_or_equal_postulate():
    """ResolutionContext respects postulate order via can_escalate_to."""
    ctx = ResolutionContext(max_escalation_level="Integration")
    assert ctx.can_escalate_to("Information")
    assert ctx.can_escalate_to("Integration")


def test_can_escalate_to_returns_false_for_higher_postulate():
    """ResolutionContext refuses escalation past its budget."""
    ctx = ResolutionContext(max_escalation_level="Integration")
    assert not ctx.can_escalate_to("Composition")
    assert not ctx.can_escalate_to("Exclusion")


def test_can_escalate_to_full_budget_allows_all():
    """Composition-budget context permits any postulate."""
    ctx = ResolutionContext(max_escalation_level="Composition")
    assert ctx.can_escalate_to("Information")
    assert ctx.can_escalate_to("Integration")
    assert ctx.can_escalate_to("Exclusion")
    assert ctx.can_escalate_to("Composition")


# ----- Memoization -----


def test_memoize_computes_once_per_key():
    """ResolutionContext.memoize caches by key; second call doesn't re-run fn."""
    ctx = ResolutionContext(max_escalation_level="Composition")
    call_count = [0]

    def expensive():
        call_count[0] += 1
        return 42

    assert ctx.memoize("k1", expensive) == 42
    assert ctx.memoize("k1", expensive) == 42
    assert call_count[0] == 1


def test_memoize_distinct_keys_compute_separately():
    """Different memo keys cache independently."""
    ctx = ResolutionContext(max_escalation_level="Composition")
    call_count = [0]

    def increment_and_return():
        call_count[0] += 1
        return call_count[0]

    a = ctx.memoize("a", increment_and_return)
    b = ctx.memoize("b", increment_and_return)
    assert (a, b) == (1, 2)


def test_child_context_inherits_budget_and_memo():
    """A child context reuses the parent's escalation budget and memo cache."""
    parent = ResolutionContext(max_escalation_level="Composition")
    parent.memoize("shared", lambda: "value")
    child = parent.child()
    assert child.max_escalation_level == "Composition"
    # Should hit the parent's cache, not re-run.
    sentinel_calls = [0]

    def should_not_run():
        sentinel_calls[0] += 1
        return "WRONG"

    assert child.memoize("shared", should_not_run) == "value"
    assert sentinel_calls[0] == 0


# ----- Cascade walks -----


@dataclass(frozen=True)
class FakePhiObject:
    """Minimal stand-in for RIA/SIA/MICE in cascade unit tests."""

    label: str
    phi: float = 0.0
    big_phi: float = 0.0


def test_cascade_resolves_at_first_level_with_unique_winner():
    """Single argmax level with a unique winner returns RESOLVED."""
    candidates = [FakePhiObject("a", phi=1.0), FakePhiObject("b", phi=2.0)]
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = cascade(
        candidates,
        levels=[CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi)],
        context=ctx,
    )
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is candidates[1]
    assert outcome.cascade_level == "Integration"


def test_cascade_walks_to_second_level_when_first_ties():
    """Tie at level 1 escalates to level 2; unique winner there resolves."""
    candidates = [
        FakePhiObject("a", phi=2.0, big_phi=1.0),
        FakePhiObject("b", phi=2.0, big_phi=3.0),
        FakePhiObject("c", phi=1.0, big_phi=10.0),  # not tied at phi
    ]
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = cascade(
        candidates,
        levels=[
            CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi),
            CascadeLevel(postulate="Composition", op="argmax", key=lambda c: c.big_phi),
        ],
        context=ctx,
    )
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is candidates[1]
    assert outcome.cascade_level == "Composition"


def test_cascade_stops_at_budget_when_higher_levels_would_escalate():
    """If a tie remains at the budget boundary, return UNRESOLVED_WITHIN_BUDGET."""
    candidates = [
        FakePhiObject("a", phi=2.0, big_phi=1.0),
        FakePhiObject("b", phi=2.0, big_phi=3.0),
    ]
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = cascade(
        candidates,
        levels=[
            CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi),
            CascadeLevel(postulate="Composition", op="argmax", key=lambda c: c.big_phi),
        ],
        context=ctx,
    )
    assert outcome.outcome == "UNRESOLVED_WITHIN_BUDGET"
    assert outcome.resolved is None
    assert outcome.tied_set == tuple(candidates)
    assert outcome.cascade_level == "Integration"


def test_cascade_fails_when_all_levels_tie_and_on_unresolved_is_fail():
    """on_unresolved='fail' raises NotAComplex if cascade exhausts levels with a tie."""
    candidates = [
        FakePhiObject("a", phi=2.0, big_phi=3.0),
        FakePhiObject("b", phi=2.0, big_phi=3.0),
    ]
    ctx = ResolutionContext(max_escalation_level="Composition")
    with pytest.raises(NotAComplex) as exc_info:
        cascade(
            candidates,
            levels=[
                CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi),
                CascadeLevel(
                    postulate="Composition", op="argmax", key=lambda c: c.big_phi
                ),
            ],
            context=ctx,
            on_unresolved="fail",
        )
    assert tuple(exc_info.value.tied_set) == tuple(candidates)
    assert exc_info.value.cascade_level == "Composition"


def test_cascade_lone_candidate_resolves_despite_blocked_budget():
    """A single candidate resolves even when the next level is over budget."""
    lone = FakePhiObject("a", phi=1.0)
    ctx = ResolutionContext(max_escalation_level="Existence")
    outcome = cascade(
        [lone],
        levels=[CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi)],
        context=ctx,
        on_unresolved="fail",
    )
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is lone


def test_cascade_budget_blocked_tie_honors_on_unresolved_fail():
    """on_unresolved='fail' raises NotAComplex when budget blocks a tied level."""
    candidates = [FakePhiObject("a", phi=2.0), FakePhiObject("b", phi=2.0)]
    ctx = ResolutionContext(max_escalation_level="Existence")
    with pytest.raises(NotAComplex) as exc_info:
        cascade(
            candidates,
            levels=[
                CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi)
            ],
            context=ctx,
            on_unresolved="fail",
        )
    assert tuple(exc_info.value.tied_set) == tuple(candidates)


def test_cascade_budget_blocked_tie_honors_on_unresolved_warn():
    """on_unresolved='warn' emits a warning when budget blocks a tied level."""
    candidates = [FakePhiObject("a", phi=2.0), FakePhiObject("b", phi=2.0)]
    ctx = ResolutionContext(max_escalation_level="Existence")
    with pytest.warns(UserWarning, match="tied candidates"):
        outcome = cascade(
            candidates,
            levels=[
                CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi)
            ],
            context=ctx,
            on_unresolved="warn",
        )
    assert outcome.outcome == "UNRESOLVED_WITHIN_BUDGET"
    assert outcome.tied_set == tuple(candidates)


def test_cascade_argmin_op_picks_smallest_key_value():
    """argmin works symmetrically to argmax."""
    candidates = [FakePhiObject("a", phi=3.0), FakePhiObject("b", phi=1.0)]
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = cascade(
        candidates,
        levels=[CascadeLevel(postulate="Integration", op="argmin", key=lambda c: c.phi)],
        context=ctx,
    )
    assert outcome.resolved is candidates[1]


def test_cascade_with_single_candidate_returns_resolved_without_walking_levels():
    """Trivial case: one candidate is already resolved at any level."""
    candidates = [FakePhiObject("only", phi=1.0)]
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = cascade(
        candidates,
        levels=[CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi)],
        context=ctx,
    )
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is candidates[0]


def test_cascade_empty_candidates_raises():
    """Passing an empty candidate set is a programming error."""
    ctx = ResolutionContext(max_escalation_level="Integration")
    with pytest.raises(ValueError):
        cascade(
            [],
            levels=[CascadeLevel(postulate="Integration", op="argmax", key=lambda _: 0)],
            context=ctx,
        )


def test_cascade_outcome_includes_tied_set_at_each_level():
    """The tied_set on the outcome reflects candidates surviving at the resolved level."""
    candidates = [
        FakePhiObject("a", phi=2.0, big_phi=1.0),
        FakePhiObject("b", phi=2.0, big_phi=3.0),
        FakePhiObject("c", phi=1.0, big_phi=10.0),
    ]
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = cascade(
        candidates,
        levels=[
            CascadeLevel(postulate="Integration", op="argmax", key=lambda c: c.phi),
            CascadeLevel(postulate="Composition", op="argmax", key=lambda c: c.big_phi),
        ],
        context=ctx,
    )
    # tied_set is the set entering the resolving level: (a, b) at Composition.
    assert outcome.tied_set == (candidates[0], candidates[1])


# ----- Cascade interaction with memoization -----


def test_cascade_calls_key_function_once_per_candidate_per_level():
    """The cascade does not re-call a key function for already-evaluated candidates."""
    candidates = [FakePhiObject("a", phi=1.0), FakePhiObject("b", phi=2.0)]
    call_counts: dict[str, int] = {"phi": 0}

    def phi_key(c):
        call_counts["phi"] += 1
        return c.phi

    ctx = ResolutionContext(max_escalation_level="Composition")
    cascade(
        candidates,
        levels=[CascadeLevel(postulate="Integration", op="argmax", key=phi_key)],
        context=ctx,
    )
    assert call_counts["phi"] == 2


# ----- State-tie cascade (Phase C.1: paper-faithful per-state max-min) -----
#
# Per Albantakis et al. 2023 S1 Text + Eq 20 parenthetical: when multiple
# cause/effect states tie at max ii, the canonical winner is the state
# whose per-state φ_s (its own MIP value) is maximum. If still tied at
# φ_s, escalate to Composition (max per-state Φ). If still tied, the
# substrate fails the information postulate (NotAComplex) unless the
# CESes are intrinsically identical.


@dataclass(frozen=True)
class FakeStateMIP:
    """Synthetic per-state MIP value — stand-in for SystemIrreducibilityAnalysis."""

    spec_label: str
    phi: float
    big_phi: float = 0.0


def test_resolve_state_tie_picks_max_phi_paper_faithful():
    """Among tied specs, pick the one with maximum per-state φ_s.

    This is the *paper-faithful* rule (S1 Text): the system "exists the most"
    in the state that maximizes integrated information. The legacy
    cruelest-cut convention would pick the *minimum* φ_s among ties.
    """
    spec_a = "spec_a"
    spec_b = "spec_b"
    per_state_mips = {
        spec_a: FakeStateMIP(spec_label="a", phi=2.0),
        spec_b: FakeStateMIP(spec_label="b", phi=5.0),  # higher → wins
    }
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = resolve_state_tie(per_state_mips, context=ctx)
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved == spec_b


def test_resolve_state_tie_escalates_to_composition_when_phi_ties():
    """If per-state φ_s ties, cascade escalates to per-state Φ (Composition)."""
    spec_a = "spec_a"
    spec_b = "spec_b"
    per_state_mips = {
        spec_a: FakeStateMIP(spec_label="a", phi=3.0, big_phi=10.0),
        spec_b: FakeStateMIP(spec_label="b", phi=3.0, big_phi=20.0),  # higher Φ → wins
    }
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = resolve_state_tie(per_state_mips, context=ctx)
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved == spec_b
    assert outcome.cascade_level == "Composition"


def test_resolve_state_tie_defers_when_budget_only_integration():
    """If budget caps at Integration, Φ-escalation defers; tied set surfaced."""
    spec_a = "spec_a"
    spec_b = "spec_b"
    per_state_mips = {
        spec_a: FakeStateMIP(spec_label="a", phi=3.0, big_phi=10.0),
        spec_b: FakeStateMIP(spec_label="b", phi=3.0, big_phi=20.0),
    }
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = resolve_state_tie(per_state_mips, context=ctx)
    assert outcome.outcome == "UNRESOLVED_WITHIN_BUDGET"
    assert outcome.resolved is None
    assert set(outcome.tied_set) == {spec_a, spec_b}


def test_resolve_state_tie_single_spec_resolves_trivially():
    """A single-spec input is already resolved."""
    spec_a = "spec_a"
    per_state_mips = {spec_a: FakeStateMIP(spec_label="a", phi=1.0)}
    ctx = ResolutionContext(max_escalation_level="Integration")
    outcome = resolve_state_tie(per_state_mips, context=ctx)
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved == spec_a


# ----- Substrate-exclusion cascade (S1 Eq. 25 escalation) -----
#
# Per Albantakis et al. 2023 S1 Text: among overlapping substrates tied
# at maximum φ_s, the exclusion postulate is resolved by escalating to
# Φ (Composition). The candidate with the maximum Φ becomes the complex;
# overlapping losers are excluded. If multiple substrates also tie at
# Φ, the exclusion postulate fails for that group and they do not
# qualify as complexes (caller skips to next-best by φ_s).


@dataclass(frozen=True)
class FakeComplexCandidate:
    """Synthetic SIA-like candidate for substrate-exclusion cascade tests."""

    label: str
    phi: float
    big_phi: float


def test_resolve_complex_tie_picks_max_big_phi():
    """Overlapping candidates tied at φ_s: max-Φ candidate wins."""
    candidates = [
        FakeComplexCandidate(label="a", phi=2.0, big_phi=5.0),
        FakeComplexCandidate(label="b", phi=2.0, big_phi=8.0),  # max Φ
        FakeComplexCandidate(label="c", phi=2.0, big_phi=3.0),
    ]
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = resolve_complex_tie(candidates, context=ctx)
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is candidates[1]
    assert outcome.cascade_level == "Composition"


def test_resolve_complex_tie_fails_when_big_phi_also_ties():
    """Φ-tied overlapping candidates do not qualify as complexes."""
    candidates = [
        FakeComplexCandidate(label="a", phi=2.0, big_phi=5.0),
        FakeComplexCandidate(label="b", phi=2.0, big_phi=5.0),
    ]
    ctx = ResolutionContext(max_escalation_level="Composition")
    with pytest.raises(NotAComplex) as exc_info:
        resolve_complex_tie(candidates, context=ctx, on_unresolved="fail")
    assert exc_info.value.cascade_level == "Composition"
    assert len(exc_info.value.tied_set) == 2


def test_resolve_complex_tie_single_candidate_resolves():
    """Trivial: one candidate is already resolved."""
    candidates = [FakeComplexCandidate(label="only", phi=1.0, big_phi=4.0)]
    ctx = ResolutionContext(max_escalation_level="Composition")
    outcome = resolve_complex_tie(candidates, context=ctx)
    assert outcome.outcome == "RESOLVED"
    assert outcome.resolved is candidates[0]


# ----- Congruent readings for joint Composition -----


@dataclass(frozen=True)
class FakeMice:
    """Synthetic MICE for distinction-tie cascade tests."""

    label: str
    state: tuple[int, ...]
    purview: tuple[int, ...]
    congruent_states: frozenset[tuple[int, ...]]
    state_ties: tuple[FakeMice, ...] = ()

    def is_congruent(self, other: FakeMice) -> bool:
        return other.state in self.congruent_states


def test_duplicate_states_do_not_count_as_alternative_readings():
    """The two-unit parity system has one congruent reading of its whole."""
    with IIT_4_CONFIG:
        system = System(Substrate([[0, 0], [1, 1], [1, 1], [0, 0]]), (0, 0))
        ces = system.ces()

    (distinction,) = ces.distinctions
    assert distinction.mechanism == (0, 1)
    assert ces.distinctions.resolution_method == "unique"
    assert ces.big_phi == 2.0


def test_congruent_readings_visit_each_tied_state_once(monkeypatch):
    """Even parity has eight tied causes, one congruent with the given state."""
    table = [[x.bit_count() % 2] * 4 for x in range(16)]
    with IIT_4_CONFIG:
        cause = System(Substrate(table), (0,) * 4).mic((0,))

    # A tied state can itself become the representative after Composition.
    # Its peers and the original purview can wrap the same RIA separately.
    states = cause.state_ties[-1].state_ties
    assert len(states) == 8
    expected = states[-1]
    expanded = []
    original = type(cause).state_ties

    def track(reading):
        expanded.append(reading)
        return original.__get__(reading)

    monkeypatch.setattr(type(cause), "state_ties", property(track))
    readings = congruent_distinction_readings(
        states, cause.purview_ties, expected.specified_state
    )
    assert len(readings) == 1 and readings[0] is expected
    assert len(expanded) <= len(cause.purview_ties)


def test_congruent_readings_filters_state_ties():
    """State ties within a purview: only the congruent reading survives."""
    system_state = FakeMice(
        label="s'", state=(0, 1), purview=(0, 1), congruent_states=frozenset()
    )
    state_ties = [
        FakeMice(
            label="a",
            state=(1, 0),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
        FakeMice(
            label="b",
            state=(0, 1),
            purview=(0, 1),
            congruent_states=frozenset({(0, 1)}),
        ),
    ]
    readings = congruent_distinction_readings(
        state_ties=state_ties,
        purview_ties=None,
        system_state_spec=system_state,
    )
    assert readings == [state_ties[1]]


def test_congruent_readings_unions_purview_ties_and_their_state_ties():
    """Cross-purview ties contribute every congruent reading — including
    each tied purview's own state ties — exactly once. Selection among
    them is the joint Φ-maximization in Distinctions.resolve_congruence,
    not a per-reading heuristic."""
    system_state = FakeMice(
        label="s'", state=(1, 1), purview=(0, 1, 2), congruent_states=frozenset()
    )
    small = FakeMice(
        label="small", state=(1,), purview=(0,), congruent_states=frozenset({(1, 1)})
    )
    incongruent = FakeMice(
        label="incongruent", state=(0, 1), purview=(0, 1), congruent_states=frozenset()
    )
    large = FakeMice(
        label="large",
        state=(1, 1, 0),
        purview=(0, 1, 2),
        congruent_states=frozenset({(1, 1)}),
    )
    peer = FakeMice(
        label="peer",
        state=(0, 0, 0),
        purview=large.purview,
        congruent_states=frozenset(),
        state_ties=(large,),
    )
    readings = congruent_distinction_readings(
        state_ties=[small],
        purview_ties=[small, incongruent, peer],
        system_state_spec=system_state,
    )
    assert readings == [small, large]


def test_congruent_readings_empty_when_none_congruent():
    """No congruent reading in either tie set: the distinction is excluded."""
    system_state = FakeMice(
        label="s'", state=(1, 0), purview=(0, 1), congruent_states=frozenset()
    )
    state_ties = [
        FakeMice(
            label="incongruent",
            state=(0, 1),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
    ]
    purview_ties = [
        FakeMice(
            label="also_incongruent",
            state=(1, 1),
            purview=(0, 1),
            congruent_states=frozenset(),
        ),
    ]
    assert (
        congruent_distinction_readings(
            state_ties=state_ties,
            purview_ties=purview_ties,
            system_state_spec=system_state,
        )
        == []
    )


def test_cascade_level_and_context_validate_postulate_and_op():
    with pytest.raises(ValueError, match="unknown postulate"):
        ResolutionContext("Integraton")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown postulate"):
        CascadeLevel("Bogus", "argmax", lambda x: x)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown cascade op"):
        CascadeLevel("Integration", "max", lambda x: x)  # type: ignore[arg-type]


def test_cascade_filter_eliminating_all_candidates_does_not_crash():
    candidates = [FakePhiObject("a", phi=1.0), FakePhiObject("b", phi=2.0)]
    levels = [
        CascadeLevel("Information", "filter", lambda _: False),
        CascadeLevel("Integration", "argmax", lambda c: c.phi),
    ]
    ctx = ResolutionContext("Composition")

    outcome = cascade(candidates, levels, context=ctx, on_unresolved="defer")
    assert outcome.outcome == "UNRESOLVED_WITHIN_BUDGET"
    assert outcome.resolved is None
    assert outcome.tied_set == ()
    assert outcome.cascade_level == "Information"

    with pytest.raises(NotAComplex) as exc_info:
        cascade(candidates, levels, context=ctx, on_unresolved="fail")
    assert exc_info.value.tied_set == ()
    assert exc_info.value.cascade_level == "Information"
