# condensation.py
"""Recursive exclusion, which finds the complexes among candidate systems.

The candidate with the highest φₛ is a complex. Every candidate that shares units
with it is excluded, and the rule is repeated among the rest (Albantakis et al.
2023, Eq. 25; Marshall et al. 2023, Algorithm A1).

:func:`pyphi.substrate.complexes` does this for the systems of a substrate, and
:func:`pyphi.macro.complexes` for systems of macro units. Use this module only to
apply the rule to candidates whose φₛ you have computed yourself.

Notes
-----
If candidates that share units tie for the highest φₛ, the one with the highest Φ
is the complex. If Φ also ties, none of them is a complex, but their units can
still belong to a complex with lower φₛ (Albantakis et al. 2023, S1 Text). IIT 3.0
has no rule for such ties, so none of the tied candidates is a complex.

Whether candidates overlap is decided by their micro units, so that systems of
macro units can be compared with systems of micro units.

A candidate with φₛ = 0 is not a complex and excludes no other. Values are equal if
they agree to ``config.numerics.precision``. Under IIT 4.0, every value above 0
counts as positive, however small; under IIT 3.0, it must exceed 0 by more than
the precision.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pyphi.combinatorics import Score
from pyphi.combinatorics import comparable_scores


def _sia_unit_indices(sia: Any) -> tuple[int, ...] | None:
    """Return the unit indices of the system that an analysis describes, or None."""
    system = getattr(sia, "system", None)
    if system is not None:
        return system.unit_indices
    return getattr(sia, "unit_indices", None)


def composition_score(ces: Any) -> Score:
    """Return the Φ of a cause-effect structure, for comparison with others.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.

    Returns
    -------
    float or tuple[float, int]
        Φ. If it is too large for a float, its mantissa and its base-2 exponent,
        which ``pyphi.combinatorics.comparable_scores`` can compare.

    Raises
    ------
    UnresolvedCompositionError
        If tied causes and effects in the structure were resolved approximately,
        so that its Φ may not be the largest possible.
    ValueError
        If Φ is too large for a float and the relations give no scaled total.
    """
    import math

    from pyphi.combinatorics import ScaledSum

    distinctions = getattr(ces, "distinctions", None)
    if (
        distinctions is not None
        and getattr(distinctions, "resolution_method", None) == "greedy"
    ):
        distinctions.check_composition(selection=True)
    value = float(ces.big_phi)
    if math.isfinite(value):
        return value
    scaled = getattr(getattr(ces, "relations", None), "sum_phi_scaled", None)
    if scaled is None:
        raise ValueError(
            "Cannot select on a nonfinite Φ without a scaled relation total"
        )
    total = ScaledSum()
    m, e = scaled()
    total.add([m], shifts=[e])
    total.add([float(ces.sum_phi_distinctions)])
    return total.result()


def _structure_phi(system: Any) -> Score:
    """Return the Φ of a system, by computing its cause-effect structure."""
    return composition_score(system.ces())


@dataclass(frozen=True)
class Candidate:
    """A system that may be a complex.

    Parameters
    ----------
    footprint : frozenset[int]
        The indices of its micro units.
    phi : float
        Its φₛ.
    sia_provider : Callable
        A function without arguments that returns its irreducibility analysis.
    system_provider : Callable
        A function without arguments that returns the system. It is called only
        when Φ is needed to resolve a tie.
    macro_units : tuple, optional
        Its macro units. None for a system of micro units.
    compute_big_phi : Callable, optional
        A function that takes the system and returns its Φ. By default, this
        computes the cause-effect structure.
    """

    footprint: frozenset[int]
    phi: float
    sia_provider: Callable[[], Any]
    system_provider: Callable[[], Any]
    macro_units: tuple[Any, ...] | None = None
    compute_big_phi: Callable[[Any], Score] = _structure_phi


@dataclass(frozen=True)
class CondensationOutcome:
    """The complexes found among candidate systems.

    Attributes
    ----------
    accepted : tuple[Candidate, ...]
        The complexes, from the highest φₛ to the lowest.
    failed_cliques : tuple[tuple[Candidate, ...], ...]
        Groups of overlapping candidates that tied for the highest φₛ and for the
        highest Φ or, under IIT 3.0, only for the highest Φ of that version. None of
        them is a complex.
    """

    accepted: tuple[Candidate, ...]
    failed_cliques: tuple[tuple[Candidate, ...], ...]


def _config_iit_version() -> str:
    from pyphi.conf import config as _config

    return _config.formalism.iit.version


def _find_overlap_cliques(candidates: list[Candidate]) -> list[list[Candidate]]:
    """Group candidates so that no unit occurs in more than one group.

    Two candidates in a group need not overlap if a chain of others connects them.
    """
    n = len(candidates)
    if n <= 1:
        return [list(candidates)] if n else []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    owner: dict[int, int] = {}
    for i, candidate in enumerate(candidates):
        for unit in candidate.footprint:
            first = owner.get(unit)
            if first is None:
                owner[unit] = i
            else:
                union(first, i)

    groups: dict[int, list[Candidate]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(candidates[i])
    return list(groups.values())


def _partition_conflicted(
    candidates: list[Candidate],
) -> tuple[list[Candidate], list[Candidate]]:
    """Return the candidates that overlap no other, and those that overlap another."""
    unit_counts = Counter(u for c in candidates for u in c.footprint)
    unconflicted: list[Candidate] = []
    conflicted: list[Candidate] = []
    for c in candidates:
        if any(unit_counts[u] > 1 for u in c.footprint):
            conflicted.append(c)
        else:
            unconflicted.append(c)
    return unconflicted, conflicted


def _fingerprint_key(system: Any):
    """Return a key that is equal for systems with the same Φ computation.

    Systems without a fingerprint each get a key of their own.
    """
    key = getattr(system, "_fingerprint", None)
    return key if key is not None else object()


def _composition_scores(candidates: list[Candidate]) -> dict[int, Score]:
    """Return the Φ of each candidate, by the identity of the candidate object.

    Φ is computed once for candidates whose systems have equal fingerprints. If all
    of them do, Φ necessarily ties and an empty dictionary is returned.
    """
    representatives: dict[Any, tuple[Candidate, Any]] = {}
    keys = {}
    for candidate in candidates:
        system = candidate.system_provider()
        key = _fingerprint_key(system)
        keys[id(candidate)] = key
        representatives.setdefault(key, (candidate, system))
    if len(representatives) == 1:
        return {}
    scores = {
        key: candidate.compute_big_phi(system)
        for key, (candidate, system) in representatives.items()
    }
    return {identity: scores[key] for identity, key in keys.items()}


def _resolve_phi_tied_group(
    survivors: list[Candidate],
) -> tuple[list[Candidate], list[tuple[Candidate, ...]]]:
    """Find the complexes among candidates that tie for the highest φₛ.

    A candidate that overlaps none of the others is a complex. Among those that
    overlap, the ones with the highest Φ are complexes, unless they overlap each
    other. In that case none of these is a complex. Candidates that overlap a new
    complex are excluded, and the rule is applied again to those that are left
    (Marshall et al. 2023, Algorithm A1; Albantakis et al. 2023, S1 Text).

    Returns
    -------
    accepted : list[Candidate]
        The complexes.
    failed : list[tuple[Candidate, ...]]
        The groups that could not be resolved.
    """
    from pyphi import numerics as _numerics

    accepted: list[Candidate] = []
    failed: list[tuple[Candidate, ...]] = []
    remaining = list(survivors)
    scores: dict[int, Score] | None = None
    while remaining:
        unconflicted, remaining = _partition_conflicted(remaining)
        accepted.extend(unconflicted)
        if not remaining:
            break

        # Later rounds can only remove rivals from this first conflict.
        if scores is None:
            scores = _composition_scores(remaining)
        if scores:
            values = comparable_scores(scores[id(c)] for c in remaining)
            best = max(values)
            # numerics: tolerant — Φ-tier membership is a selection.
            tier = [
                c
                for c, value in zip(remaining, values, strict=True)
                if _numerics.eq(value, best)
            ]
        else:
            tier = remaining

        tier_ids = {id(c) for c in tier}
        winners, conflicted_tier = _partition_conflicted(tier)
        failed.extend(tuple(clique) for clique in _find_overlap_cliques(conflicted_tier))
        accepted.extend(winners)
        if winners:
            winner_units = set().union(*(w.footprint for w in winners))
            remaining = [
                c
                for c in remaining
                if id(c) not in tier_ids and c.footprint.isdisjoint(winner_units)
            ]
        else:
            remaining = [c for c in remaining if id(c) not in tier_ids]
    return accepted, failed


def _pop_top_tier(
    remaining: list[tuple[int, Candidate]],
    *,
    precision: int | None = None,
) -> tuple[list[Candidate], list[tuple[int, Candidate]]]:
    """Return the candidates that tie for the highest φₛ, and the others.

    The first list is in the order of the input.
    """
    from pyphi import numerics as _numerics

    # numerics: exact — tier-head selection; membership decided by numerics.eq.
    level = max(c.phi for _, c in remaining)
    # numerics: exact — ordered by input position; membership is tolerant.
    tier_pairs = sorted(
        (
            pair
            for pair in remaining
            if _numerics.eq(pair[1].phi, level, precision=precision)
        ),
        key=lambda pair: pair[0],
    )
    tier_ids = {id(c) for _, c in tier_pairs}
    rest = [pair for pair in remaining if id(pair[1]) not in tier_ids]
    return [c for _, c in tier_pairs], rest


def exclusion_cascade(candidates: Sequence[Candidate]) -> CondensationOutcome:
    """Find the complexes among candidate systems under IIT 4.0.

    Parameters
    ----------
    candidates : Sequence[Candidate]
        The candidate systems, in any order.

    Returns
    -------
    CondensationOutcome
        The complexes. Those with equal φₛ are in the order of ``candidates``.
    """
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config

    precision = _config.numerics.precision
    remaining = [
        (i, c) for i, c in enumerate(candidates) if _numerics.strictly_positive(c.phi)
    ]
    accepted: list[Candidate] = []
    covered: set[int] = set()
    failed: list[tuple[Candidate, ...]] = []
    while remaining:
        tier, remaining = _pop_top_tier(remaining, precision=precision)
        tier_accepted, tier_failed = _resolve_phi_tied_group(tier)
        position = {id(c): i for i, c in enumerate(tier)}
        tier_accepted.sort(key=lambda c: position[id(c)])
        accepted.extend(tier_accepted)
        failed.extend(tier_failed)
        if tier_accepted:
            for complex_candidate in tier_accepted:
                covered |= complex_candidate.footprint
            remaining = [
                pair for pair in remaining if pair[1].footprint.isdisjoint(covered)
            ]
    return CondensationOutcome(tuple(accepted), tuple(failed))


@dataclass(frozen=True)
class PendingCandidate:
    """A system that may be a complex and whose φₛ is known only to have an upper bound.

    Parameters
    ----------
    footprint : frozenset[int]
        The indices of its micro units.
    ceiling : float
        An upper bound on its φₛ.
    payload : optional
        Anything needed to compute its φₛ later.
    """

    footprint: frozenset[int]
    ceiling: float
    payload: Any = None


def gated_exclusion_cascade(
    pending: Sequence[PendingCandidate],
    evaluate_batch: Callable[[Sequence[PendingCandidate]], Sequence[Candidate]],
) -> tuple[CondensationOutcome, tuple[PendingCandidate, ...]]:
    """Find the complexes under IIT 4.0, computing φₛ only for candidates that need it.

    The complexes are those that :func:`exclusion_cascade` finds. A candidate need
    not be evaluated if it overlaps a complex whose φₛ exceeds the upper bound on its
    own.

    Parameters
    ----------
    pending : Sequence[PendingCandidate]
        The candidate systems, with an upper bound on the φₛ of each.
    evaluate_batch : Callable
        A function that takes some of these and returns a :class:`Candidate` with
        the exact φₛ for each, in the same order.

    Returns
    -------
    outcome : CondensationOutcome
        The complexes. Those with equal φₛ are in the order of ``pending``.
    skipped : tuple[PendingCandidate, ...]
        The candidates that were not evaluated.

    Raises
    ------
    RuntimeError
        If a φₛ exceeds the upper bound given for it.
    """
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config

    precision = _config.numerics.precision
    tol = _numerics.tolerance(precision)
    order = {id(p): i for i, p in enumerate(pending)}
    pending_left = list(pending)
    evaluated: list[tuple[int, Candidate]] = []
    accepted: list[Candidate] = []
    failed: list[tuple[Candidate, ...]] = []
    gated: list[PendingCandidate] = []
    covered: set[int] = set()

    while evaluated or pending_left:
        # Force every pending candidate whose ceiling reaches the current
        # tier level; with nothing evaluated, force the top ceiling band.
        while pending_left:
            if evaluated:
                # numerics: exact — level selection; band membership is tolerant.
                level = max(c.phi for _, c in evaluated)
                band = [
                    p
                    for p in pending_left
                    if p.ceiling >= level
                    or _numerics.eq(p.ceiling, level, precision=precision)
                ]
            else:
                top = max(p.ceiling for p in pending_left)
                band = [
                    p
                    for p in pending_left
                    if _numerics.eq(p.ceiling, top, precision=precision)
                ]
            if not band:
                break
            band_ids = {id(p) for p in band}
            pending_left = [p for p in pending_left if id(p) not in band_ids]
            for p, candidate in zip(band, list(evaluate_batch(band)), strict=True):
                # numerics: exact — tolerance applied explicitly via tol.
                if candidate.phi > p.ceiling + tol:
                    raise RuntimeError(
                        "certified gate premise violated: "
                        f"φₛ = {candidate.phi} exceeds the "
                        f"certified ceiling {p.ceiling}"
                    )
                if _numerics.strictly_positive(candidate.phi):
                    evaluated.append((order[id(p)], candidate))
        if not evaluated:
            # Every candidate was forced and found reducible.
            break
        # Resolve the top tier among remaining uncovered candidates.
        tier, evaluated = _pop_top_tier(evaluated, precision=precision)
        tier_accepted, tier_failed = _resolve_phi_tied_group(tier)
        position = {id(c): i for i, c in enumerate(tier)}
        tier_accepted.sort(key=lambda c: position[id(c)])
        accepted.extend(tier_accepted)
        failed.extend(tier_failed)
        if tier_accepted:
            for complex_candidate in tier_accepted:
                covered |= complex_candidate.footprint
            evaluated = [
                pair for pair in evaluated if pair[1].footprint.isdisjoint(covered)
            ]
            # Certified skips: pending candidates overlapping accepted coverage.
            still: list[PendingCandidate] = []
            for p in pending_left:
                if p.footprint.isdisjoint(covered):
                    still.append(p)
                else:
                    gated.append(p)
            pending_left = still
    return CondensationOutcome(tuple(accepted), tuple(failed)), tuple(gated)


def _resolve_clique_iit3(clique: list[Candidate]) -> Candidate | None:
    """Return the only candidate of a group, or None if there are several.

    IIT 3.0 has no rule to choose between overlapping candidates with equal Φ.
    """
    from pyphi import resolve_ties

    if len(clique) == 1:
        return clique[0]
    sias = [candidate.sia_provider() for candidate in clique]
    ctx = resolve_ties.ResolutionContext(max_escalation_level="Exclusion")
    outcome = resolve_ties.resolve_iit3_complex_tie(sias, context=ctx)
    if outcome.outcome == "RESOLVED" and outcome.resolved is not None:
        for candidate, sia in zip(clique, sias, strict=True):
            if sia is outcome.resolved:
                return candidate
    return None


def iit3_exclusion_cascade(candidates: Sequence[Candidate]) -> CondensationOutcome:
    """Find the complexes among candidate systems under IIT 3.0.

    Candidates that overlap and tie for the highest Φ are not complexes, because IIT
    3.0 has no rule to choose between them.

    Parameters
    ----------
    candidates : Sequence[Candidate]
        The candidate systems, in any order. Their ``phi`` is the Φ of IIT 3.0.

    Returns
    -------
    CondensationOutcome
        The complexes. Those with equal Φ are in the order of ``candidates``.
    """
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config

    precision = _config.numerics.precision
    remaining = [
        (i, c)
        for i, c in enumerate(candidates)
        if _numerics.is_positive(c.phi, precision=precision)
    ]
    accepted: list[Candidate] = []
    covered: set[int] = set()
    failed: list[tuple[Candidate, ...]] = []
    while remaining:
        tier, remaining = _pop_top_tier(remaining, precision=precision)
        tier_accepted: list[Candidate] = []
        for clique in _find_overlap_cliques(tier):
            winner = _resolve_clique_iit3(clique)
            if winner is None:
                failed.append(tuple(clique))
                continue
            tier_accepted.append(winner)
            covered |= winner.footprint
        if tier_accepted:
            position = {id(c): i for i, c in enumerate(tier)}
            tier_accepted.sort(key=lambda c: position[id(c)])
            accepted.extend(tier_accepted)
            remaining = [
                pair for pair in remaining if pair[1].footprint.isdisjoint(covered)
            ]
    return CondensationOutcome(tuple(accepted), tuple(failed))


def exclusion_records(
    accepted: Sequence[Candidate], candidates: Sequence[Candidate]
) -> dict[tuple[int, ...], tuple[Any, ...]]:
    """Return the candidates that each complex excludes.

    These are the other candidates with φₛ > 0 that share units with the complex. One
    that overlaps several complexes is listed for each of them. It can have a higher
    φₛ than one of these, if another complex with a still higher φₛ excluded it.

    Parameters
    ----------
    accepted : Sequence[Candidate]
        The complexes, as the same objects as in ``candidates``.
    candidates : Sequence[Candidate]
        All of the candidate systems.

    Returns
    -------
    dict[tuple[int, ...], tuple[ExcludedCandidate, ...]]
        The excluded candidates for each complex, by its sorted micro units.
    """
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config
    from pyphi.models.complex import ExcludedCandidate

    precision = _config.numerics.precision
    accepted_ids = {id(c) for c in accepted}
    excluded_cands: list[Candidate] = []
    by_unit: dict[int, list[int]] = {}
    for cand in candidates:
        positive = (
            _numerics.is_positive(cand.phi, precision=precision)
            if _config_iit_version() == "IIT_3_0"
            else _numerics.strictly_positive(cand.phi)
        )
        if id(cand) in accepted_ids or not positive:
            continue
        idx = len(excluded_cands)
        excluded_cands.append(cand)
        for unit in cand.footprint:
            by_unit.setdefault(unit, []).append(idx)

    cache: list[Any] = [None] * len(excluded_cands)
    records: dict[tuple[int, ...], tuple[Any, ...]] = {}
    for acc in accepted:
        hit_indices: set[int] = set()
        for unit in acc.footprint:
            hits = by_unit.get(unit)
            if hits:
                hit_indices.update(hits)
        recs = []
        for i in sorted(hit_indices):
            rec = cache[i]
            if rec is None:
                cand = excluded_cands[i]
                rec = ExcludedCandidate(
                    tuple(sorted(cand.footprint)),
                    cand.phi,
                    macro_units=cand.macro_units,
                )
                cache[i] = rec
            recs.append(rec)
        records[tuple(sorted(acc.footprint))] = tuple(recs)
    return records
