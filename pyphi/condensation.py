# condensation.py
"""Condensation of candidate systems into complexes.

Implements the recursive exclusion cascade (Marshall et al. 2023,
Algorithm A1; Albantakis et al. 2023, Exclusion): walk candidates in
descending φₛ tiers, accept each tier's overlap-clique winners, and drop
candidates that overlap an accepted complex. Ties within a clique escalate
to Composition (big Φ) per the S1 tie-resolution supplement; a clique whose
Φ also ties fails exclusion — its members are removed, but their units stay
available to lower-φ candidates in later tiers.

Overlap is assessed in micro units: each candidate carries a ``footprint``
of micro indices, so candidate systems of micro units and of macro units
compete in the same cascade.

A complex requires φₛ > 0. Every cascade drops candidates whose φₛ is not
positive at ``config.numerics.precision`` before the walk: a reducible
candidate is neither a complex nor a rival that excludes or is excluded.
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
    """Return the candidate-system unit indices of a SIA, across formalisms.

    IIT 3.0 SIAs carry a ``System`` reference under ``.system``; IIT 4.0
    SIAs expose ``.unit_indices`` directly.
    """
    system = getattr(sia, "system", None)
    if system is not None:
        return system.unit_indices
    return getattr(sia, "unit_indices", None)


def composition_score(ces: Any) -> Score:
    """Return the certified Composition objective, retaining overflow scale."""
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
    return composition_score(system.ces())


@dataclass(frozen=True)
class Candidate:
    """A candidate system as the exclusion cascade sees it.

    ``footprint`` holds the candidate's micro units — the currency in which
    overlap is assessed (a macro system's own analysis indexes macro units
    of a synthetic substrate, so its indices cannot be compared with other
    candidates' directly). The providers defer materialization: the SIA is
    needed only for accepted complexes, the system only when a tie escalates
    to Composition.

    Attributes
    ----------
    footprint : frozenset[int]
        The candidate's micro units.
    phi : float
        The candidate's φₛ.
    sia_provider : Callable
        Zero-argument callable returning the candidate's system
        irreducibility analysis.
    system_provider : Callable
        Zero-argument callable returning the candidate's system, used to
        compute Φ when a φₛ tie escalates to Composition.
    macro_units : tuple or None
        The candidate's macro unit structure; ``None`` for a system of
        micro units.
    compute_big_phi : Callable
        Compute Φ for the supplied system. Candidates that already hold
        an SIA can reuse it when a tie requires the structure.
    """

    footprint: frozenset[int]
    phi: float
    sia_provider: Callable[[], Any]
    system_provider: Callable[[], Any]
    macro_units: tuple[Any, ...] | None = None
    compute_big_phi: Callable[[Any], Score] = _structure_phi


@dataclass(frozen=True)
class CondensationOutcome:
    """The cascade's result.

    Attributes
    ----------
    accepted : tuple[Candidate, ...]
        The complexes, in descending-φₛ acceptance order.
    failed_cliques : tuple[tuple[Candidate, ...], ...]
        Cliques of overlapping candidates that tied at φₛ and still tied
        at Φ, failing the exclusion postulate; none of their members is a
        complex.
    """

    accepted: tuple[Candidate, ...]
    failed_cliques: tuple[tuple[Candidate, ...], ...]


def _config_iit_version() -> str:
    from pyphi.conf import config as _config

    return _config.formalism.iit.version


def _find_overlap_cliques(candidates: list[Candidate]) -> list[list[Candidate]]:
    """Group candidates into connected components by footprint overlap."""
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
    """Split ``candidates`` into (unconflicted, conflicted) by footprint overlap."""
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
    """Content digest used to deduplicate Φ computations; systems without
    one never deduplicate."""
    key = getattr(system, "_fingerprint", None)
    return key if key is not None else object()


def _composition_scores(candidates: list[Candidate]) -> dict[int, Score]:
    """Compute Φ once per distinct system for all rounds of a tied group.

    Return only scores keyed by candidate identity so the systems can be
    released. An empty mapping means every fingerprint agrees and the tie
    can be decided without computing any structure.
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
    """Recursive exclusion among the φₛ-tied survivors of one tier.

    Per Marshall et al. 2023 (Algorithm A1, tied branch) and the Albantakis
    et al. 2023 S1 tie supplement: a tied candidate that overlaps no other
    tied candidate is a complex outright. Among candidates that do overlap
    another tied candidate, Φ (Composition) escalates the tie: the Φ-maximal
    candidates win — unless two Φ-maximal candidates overlap *each other*,
    in which case that clique fails the exclusion postulate and none of its
    members is a complex. Accepting a winner removes only the candidates
    overlapping it; everything else (including candidates that overlapped
    only excluded or failed rivals) re-enters the walk.

    Φ is computed once per distinct system content fingerprint: equal
    fingerprints denote byte-identical kernel computations, so their Φ
    values tie exactly, and a conflicted group whose members all share one
    fingerprint fails exclusion with no cause-effect-structure computation
    at all.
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
    """Pop the highest-φₛ tier from ``remaining``, preserving input order."""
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
    """Condense candidates into complexes by the recursive exclusion cascade.

    ``candidates`` may arrive in any order. Those with φₛ > 0 enter the
    pool; the rest are reducible and dropped. Each step takes the highest-φₛ
    tier among the *remaining uncovered* candidates (Marshall et al. 2023,
    Algorithm A1), resolves overlap cliques recursively (see
    :func:`_resolve_phi_tied_group`), and drops every remaining candidate
    overlapping an accepted complex before forming the next tier. Thus an
    already-excluded candidate cannot phantom-anchor a tolerance tier among
    unrelated uncovered systems. Within-tier presentation order follows the
    input order.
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
    """A candidate the gated cascade knows only by a certified φₛ ceiling.

    Attributes
    ----------
    footprint : frozenset[int]
        The candidate's micro units.
    ceiling : float
        A certified upper bound on the candidate's φₛ.
    payload : Any
        Opaque caller data, handed back through ``evaluate_batch``.
    """

    footprint: frozenset[int]
    ceiling: float
    payload: Any = None


def gated_exclusion_cascade(
    pending: Sequence[PendingCandidate],
    evaluate_batch: Callable[[Sequence[PendingCandidate]], Sequence[Candidate]],
) -> tuple[CondensationOutcome, tuple[PendingCandidate, ...]]:
    """Condense candidates known by certified φₛ ceilings, evaluating lazily.

    Candidates are forced to exact φₛ — via ``evaluate_batch``, which must
    return one :class:`Candidate` per pending item, in order — only when
    their ceiling reaches the tier currently being resolved at
    ``config.numerics.precision``. A forced candidate whose φₛ is not
    positive is reducible and dropped. Whenever a complex is accepted, every
    remaining candidate overlapping its footprint — both pending and already
    evaluated — is immediately excluded before the next tier is formed,
    matching :func:`exclusion_cascade` (Marshall et al. 2023, Algorithm A1)
    identically while never evaluating certified-excluded pending candidates.
    Skipped pending candidates are returned in the second element.

    Within-tier presentation order follows the input order of ``pending``,
    matching the eager cascade's contract.

    Raises
    ------
    RuntimeError
        If a forced candidate's φₛ exceeds its ceiling beyond precision —
        the certified premise itself is violated, and pruning would be
        unsound.
    """
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config

    precision = _config.numerics.precision
    tol = 10.0 ** (-precision)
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
    """Return the unique complex from an IIT 3.0 overlap clique, or ``None``
    when the clique is indeterminate.

    Single-candidate cliques resolve trivially; multi-candidate cliques
    always flag ``UNRESOLVED_WITHIN_BUDGET`` because IIT 3.0 has no
    paper-canonical escalation level. The caller treats ``None`` as
    exclusion-postulate failure for the clique.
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
    """Condense candidates under IIT 3.0: the recursive tier walk with no
    Composition escalation.

    ``candidates`` may arrive in any order. Those with φₛ > 0 enter the
    pool; the rest are reducible and dropped. Each step takes the highest-φₛ
    tier among the remaining uncovered candidates, groups them into overlap
    cliques, accepts single-member cliques, marks multi-member cliques
    indeterminate (IIT 3.0 has no paper-canonical system-level tie-break),
    and drops every remaining candidate overlapping an accepted complex
    before forming the next tier. Within-tier presentation order follows the
    input order.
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
    """Map each accepted complex (by sorted footprint) to the
    ExcludedCandidate records it excluded: every candidate with φₛ > 0 that
    overlaps it and was not itself accepted.

    A candidate that overlaps several accepted complexes appears in each of
    their exclusion sets. An excluded candidate may carry higher φₛ than a
    complex whose record it appears in, when it was carved away by a
    different overlapping complex. Accepted candidates are identified by
    object identity, not footprint, so a losing candidate that shares an
    accepted complex's exact footprint — a rival grain over the same micro
    units — is recorded. Reads only values the cascade already computed.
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
