"""Unit tests for recursive exclusion among candidate systems."""

from types import SimpleNamespace

import pytest

from pyphi import config
from pyphi import numerics
from pyphi.condensation import Candidate
from pyphi.condensation import _overlapping_groups
from pyphi.condensation import exclusion_cascade
from pyphi.condensation import find_complexes
from pyphi.conf import presets


class _StubSystem:
    """System stand-in: fingerprint + counted ces() with a fixed big Φ."""

    calls = 0

    def __init__(self, big_phi, fingerprint):
        self._big_phi = big_phi
        self._fingerprint = fingerprint

    def ces(self):
        type(self).calls += 1
        outer = self

        class _CES:
            big_phi = outer._big_phi

        return _CES()


def _candidate(footprint, phi, big_phi=0.0, fingerprint=None):
    system = _StubSystem(big_phi, fingerprint if fingerprint is not None else object())
    return Candidate(
        footprint=frozenset(footprint),
        phi=phi,
        sia_provider=lambda: SimpleNamespace(phi=phi),
        system_provider=lambda: system,
    )


def _footprint(candidate):
    return tuple(sorted(candidate.footprint))


def _footprints(outcome):
    return [_footprint(c) for c in outcome.accepted]


def _excluded(candidates):
    """The excluded candidates of each complex, and their φₛ."""
    found, _ = find_complexes(None, candidates)
    return {c.unit_indices: [(e.unit_indices, e.phi) for e in c.excluded] for c in found}


def test_chain_recursion_accepts_disjoint_lower_candidate():
    """A candidate beaten only by *excluded* rivals is a complex.

    Chain: {0,1} phi=3 overlaps {1,2} phi=2 overlaps {2,3} phi=1;
    {0,1} and {2,3} are disjoint. Recursive carving yields both.
    """
    candidates = [
        _candidate({0, 1}, 3.0),
        _candidate({1, 2}, 2.0),
        _candidate({2, 3}, 1.0),
    ]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(0, 1), (2, 3)]
    assert outcome.ties == ()


def test_overlapping_candidates_with_tied_phi_are_decided_by_big_phi():
    """phi-tied overlapping candidates resolve by big Φ."""
    winner = _candidate({0, 1}, 1.0, big_phi=5.0)
    loser = _candidate({1, 2}, 1.0, big_phi=3.0)
    outcome = exclusion_cascade([winner, loser])
    assert _footprints(outcome) == [(0, 1)]


def test_units_of_candidates_with_tied_big_phi_stay_available():
    """Neither is a complex, but one of their units can belong to one below."""
    a = _candidate({0, 1}, 1.0, big_phi=2.0)
    b = _candidate({1, 2}, 1.0, big_phi=2.0)
    lower = _candidate({0}, 0.5)
    outcome = exclusion_cascade([a, b, lower])
    assert _footprints(outcome) == [(0,)]
    assert len(outcome.ties) == 1
    assert {tuple(sorted(c.footprint)) for c in outcome.ties[0]} == {
        (0, 1),
        (1, 2),
    }


def test_a_candidate_with_lower_big_phi_can_overlap_a_tie():
    """All three have the same φₛ. Neither of the two with the highest Φ is a complex.

    So the third doesn't overlap a complex, and is one.
    """
    a = _candidate({0, 1}, 1.0, big_phi=2.0)
    b = _candidate({1, 2}, 1.0, big_phi=2.0)
    third = _candidate({2, 3}, 1.0, big_phi=1.0)
    assert _footprints(exclusion_cascade([a, b, third])) == [(2, 3)]


def test_big_phi_is_not_computed_if_all_fingerprints_are_equal():
    """Systems with the same fingerprint have the same Φ, so ces() never runs."""
    _StubSystem.calls = 0
    fp = b"same-digest"
    a = _candidate({0, 1}, 1.0, big_phi=2.0, fingerprint=fp)
    b = _candidate({1, 2}, 1.0, big_phi=2.0, fingerprint=fp)
    outcome = exclusion_cascade([a, b])
    assert outcome.accepted == ()
    assert len(outcome.ties) == 1
    assert _StubSystem.calls == 0


def test_big_phi_is_computed_once_per_fingerprint():
    _StubSystem.calls = 0
    fp = b"shared"
    a = _candidate({0, 1}, 1.0, big_phi=2.0, fingerprint=fp)
    b = _candidate({1, 2}, 1.0, big_phi=2.0, fingerprint=fp)
    c = _candidate({0, 2}, 1.0, big_phi=7.0, fingerprint=b"other")
    outcome = exclusion_cascade([a, b, c])
    assert _footprints(outcome) == [(0, 2)]
    assert _StubSystem.calls == 2  # one per distinct fingerprint, not per member


def test_excluded_candidates_are_listed_for_each_complex_in_input_order():
    candidates = [
        _candidate({0, 1}, 3.0),
        _candidate({1, 2}, 2.0),  # overlaps both complexes
        _candidate({0, 2}, 0.0),  # has no φₛ, so nothing excludes it
        _candidate({0}, 0.4),
        _candidate({2, 3}, 1.0),
        _candidate({3}, 0.3),
    ]
    assert _excluded(candidates) == {
        (0, 1): [((1, 2), 2.0), ((0,), 0.4)],
        (2, 3): [((1, 2), 2.0), ((3,), 0.3)],
    }
    found, _ = find_complexes(None, candidates)
    assert [c.is_maximal for c in found] == [True, False]


def test_noise_level_big_phi_difference_ties_at_precision():
    """Φ differing only in the last ulps is a tie, not a resolution."""
    a = _candidate({0, 1}, 1.0, big_phi=0.9726647808729815, fingerprint=b"x")
    b = _candidate({1, 2}, 1.0, big_phi=0.9726647808729809, fingerprint=b"y")
    outcome = exclusion_cascade([a, b])
    assert outcome.accepted == ()
    assert len(outcome.ties) == 1


def test_a_candidate_with_the_same_micro_units_can_be_excluded():
    """In a grain search, several systems consist of the same micro units."""
    candidates = [_candidate({0, 1}, 2.0), _candidate({0, 1}, 1.0)]
    assert _excluded(candidates) == {(0, 1): [((0, 1), 1.0)]}


def test_tied_chain_accepts_disjoint_end_beaten_only_by_excluded_rival():
    """φ-tied chain: the Φ-max end wins its conflicts; the far end overlaps
    only the excluded middle and must be accepted (Marshall et al. 2023,
    Alg. A1 tied branch)."""
    candidates = [
        _candidate({0, 1}, 1.0, big_phi=5.0),
        _candidate({1, 2}, 1.0, big_phi=4.0),
        _candidate({2, 3}, 1.0, big_phi=3.0),
    ]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(0, 1), (2, 3)]
    assert outcome.ties == ()


def test_tied_chain_reuses_composition_scores_across_rounds():
    """After the first winner excludes its neighbor, the last pair still overlaps."""
    _StubSystem.calls = 0
    candidates = [_candidate({i, i + 1}, 1.0, big_phi=4.0 - i) for i in range(4)]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(0, 1), (2, 3)]
    assert _StubSystem.calls == len(candidates)


def test_tied_chain_middle_winner_excludes_both_ends():
    """φ-tied chain where the middle is Φ-max: both ends overlap the winner."""
    candidates = [
        _candidate({0, 1}, 1.0, big_phi=2.0),
        _candidate({1, 2}, 1.0, big_phi=9.0),
        _candidate({2, 3}, 1.0, big_phi=2.0),
    ]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(1, 2)]
    assert outcome.ties == ()


def test_tied_chain_disjoint_phi_max_pair_both_accepted():
    """A Φ tie between candidates that do NOT overlap each other is not an
    exclusion conflict: both are complexes; only the overlapping loser falls."""
    candidates = [
        _candidate({0, 1}, 1.0, big_phi=9.0),
        _candidate({1, 2}, 1.0, big_phi=2.0),
        _candidate({2, 3}, 1.0, big_phi=9.0),
    ]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(0, 1), (2, 3)]
    assert outcome.ties == ()


def test_tied_isolated_candidates_never_escalate_to_big_phi():
    """φ-tied candidates with no overlap conflict are accepted without any
    cause-effect-structure computation."""

    class _ExplodingSystem:
        _fingerprint = b"exploding"

        def ces(self):
            raise AssertionError("Φ escalation must not run for isolated candidates")

    exploding = _ExplodingSystem()
    candidates = [
        Candidate(
            footprint=frozenset({0, 1}),
            phi=1.0,
            sia_provider=lambda: None,
            system_provider=lambda: exploding,
        ),
        Candidate(
            footprint=frozenset({2, 3}),
            phi=1.0,
            sia_provider=lambda: None,
            system_provider=lambda: exploding,
        ),
    ]
    outcome = exclusion_cascade(candidates)
    assert _footprints(outcome) == [(0, 1), (2, 3)]
    assert outcome.ties == ()


def test_an_excluded_candidate_cannot_connect_two_others():
    """φₛ ties within the precision with the middle candidate, but not with the last.

    If {0, 1} were still there, it and {2, 3} would tie for the highest φₛ, and
    {2, 3} would be a complex without a comparison of its Φ to that of {3, 4}.
    """
    epsilon = numerics.tolerance()
    candidates = [
        _candidate({0}, 0.5),
        _candidate({0, 1}, 0.4 + 1.5 * epsilon),
        _candidate({2, 3}, 0.4 + 0.75 * epsilon, big_phi=1.0),
        _candidate({3, 4}, 0.4, big_phi=2.0),
    ]
    phis = [c.phi for c in candidates]
    assert numerics.eq(phis[1], phis[2])
    assert numerics.eq(phis[2], phis[3])
    assert not numerics.eq(phis[1], phis[3])
    assert _footprints(exclusion_cascade(candidates)) == [(0,), (3, 4)]


@pytest.mark.parametrize(("preset", "num_complexes"), [("iit4_2023", 1), ("iit3", 0)])
def test_only_candidates_with_positive_phi_are_complexes(preset, num_complexes):
    """Under IIT 4.0 every value above 0 is positive, however small."""
    candidates = [_candidate({0, 1}, 0.0), _candidate({2}, 1e-16)]
    with config.override(**getattr(presets, preset)):
        outcome = exclusion_cascade(candidates)
    assert outcome.accepted == tuple(candidates[1:])[:num_complexes]
    assert outcome.ties == ()


class TestIIT3:
    """Overlapping systems with the same Φ are not complexes, whatever else they are."""

    @pytest.fixture(autouse=True)
    def _iit3(self):
        with config.override(**presets.iit3):
            yield

    def test_overlapping_candidates_with_the_same_phi_are_not_complexes(self):
        candidates = [
            _candidate({0, 2}, 2.0, big_phi=5.0),
            _candidate({1, 2}, 2.0, big_phi=3.0),
            _candidate({0, 1}, 1.0),
        ]
        outcome = exclusion_cascade(candidates)
        assert _footprints(outcome) == [(0, 1)]
        assert outcome.ties == (tuple(candidates[:2]),)

    def test_disjoint_candidates_with_the_same_phi_are_complexes(self):
        candidates = [_candidate({0, 1}, 1.0), _candidate({2, 3}, 1.0)]
        assert exclusion_cascade(candidates).accepted == tuple(candidates)


def test_overlapping_groups_connect_candidates_through_others():
    assert _overlapping_groups([]) == []
    first = _candidate({0, 1}, 1.0)
    assert _overlapping_groups([first]) == [[first]]
    apart = _candidate({4, 5}, 1.0)
    link = _candidate({1, 2}, 1.0)
    empty = _candidate(set(), 1.0)
    last = _candidate({2, 3}, 1.0)
    assert _overlapping_groups([first, apart, link, empty, last]) == [
        [first, link, last],
        [apart],
        [empty],
    ]
