# condensation.py
"""Recursive exclusion, which finds the complexes among candidate systems.

The candidate with the highest φₛ is a complex. Every candidate that shares units
with it is excluded, and the rule is repeated among the rest (Albantakis et al.
2023, Eq. 25; Marshall et al. 2023, Algorithm A1).

:meth:`Substrate.complexes() <pyphi.substrate.Substrate.complexes>` does this for
the systems of a substrate, and :func:`pyphi.macro.complexes` for systems of macro
units. Use this module only to apply the rule to candidates whose φₛ you have
computed yourself.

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

import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi import validate
from pyphi.combinatorics import ScaledSum
from pyphi.combinatorics import Score
from pyphi.combinatorics import comparable_scores
from pyphi.conf import config

if TYPE_CHECKING:
    from pyphi.models.complex import Complex
    from pyphi.substrate import Substrate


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


@dataclass(eq=False)
class Candidate:
    """A system that may be a complex.

    Parameters
    ----------
    footprint : frozenset[int]
        The indices of its micro units.
    phi : float or None
        Its φₛ, or None if it has not been computed. :func:`exclusion_cascade` then
        computes it if necessary, and stores it here.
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
    ceiling : float, optional
        An upper bound on its φₛ, for a candidate whose φₛ has not been computed.
    """

    footprint: frozenset[int]
    phi: float | None
    sia_provider: Callable[[], Any]
    system_provider: Callable[[], Any]
    macro_units: tuple[Any, ...] | None = None
    compute_big_phi: Callable[[Any], Score] = _structure_phi
    ceiling: float = math.inf


# Returns the φₛ of each candidate in a list.
_Evaluate = Callable[[list[Candidate]], Iterable[float]]


@dataclass(frozen=True)
class CondensationOutcome:
    """The complexes found among candidate systems.

    Attributes
    ----------
    accepted : tuple[Candidate, ...]
        The complexes, from the highest φₛ to the lowest.
    ties : tuple[tuple[Candidate, ...], ...]
        Groups of overlapping candidates that have the same φₛ and also the same Φ, so
        that none of them is a complex. Under IIT 3.0, the same value of that version's
        Φ is enough.
    """

    accepted: tuple[Candidate, ...]
    ties: tuple[tuple[Candidate, ...], ...]


def _iit3() -> bool:
    return config.formalism.iit.version == "IIT_3_0"


def _is_irreducible(phi: float) -> bool:
    """Return whether φₛ is positive according to the configured version of IIT."""
    return numerics.is_positive(phi) if _iit3() else numerics.strictly_positive(phi)


def _overlapping_groups(candidates: list[Candidate]) -> list[list[Candidate]]:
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


def _separate(
    candidates: Iterable[Candidate],
) -> tuple[list[Candidate], list[list[Candidate]]]:
    """Return the candidates that overlap no other, and the groups of the others."""
    groups = _overlapping_groups(list(candidates))
    return [g[0] for g in groups if len(g) == 1], [g for g in groups if len(g) > 1]


def _not_covered(
    candidates: list[Candidate], compared: list[Candidate], winners: list[Candidate]
) -> list[Candidate]:
    """Return the candidates to go on with after a comparison.

    They are those that were not part of it and overlap none of its winners.
    """
    done = set(compared)
    covered = frozenset().union(*(c.footprint for c in winners))
    return [c for c in candidates if c not in done and c.footprint.isdisjoint(covered)]


def _fingerprint_key(system: Any):
    """Return a key that is equal for systems with the same Φ computation.

    Systems without a fingerprint each get a key of their own.
    """
    key = getattr(system, "_fingerprint", None)
    return key if key is not None else object()


def _composition_scores(candidates: list[Candidate]) -> dict[Candidate, Score]:
    """Return the Φ of each candidate.

    Φ is computed once for candidates whose systems have equal fingerprints. If all
    of them do, Φ necessarily ties and an empty dictionary is returned.
    """
    representatives: dict[Any, tuple[Candidate, Any]] = {}
    keys = {}
    for candidate in candidates:
        system = candidate.system_provider()
        key = _fingerprint_key(system)
        keys[candidate] = key
        representatives.setdefault(key, (candidate, system))
    if len(representatives) == 1:
        return {}
    scores = {
        key: candidate.compute_big_phi(system)
        for key, (candidate, system) in representatives.items()
    }
    return {candidate: scores[key] for candidate, key in keys.items()}


def _resolve_phi_tied_group(
    tier: list[Candidate],
) -> tuple[list[Candidate], list[tuple[Candidate, ...]]]:
    """Find the complexes among candidates that tie for the highest φₛ.

    A candidate that overlaps none of the others is a complex. Among those that
    overlap, the ones with the highest Φ are complexes, unless they overlap each
    other. In that case none of these is a complex. Candidates that overlap a new
    complex are excluded, and the rule is applied again to those that are left
    (Marshall et al. 2023, Algorithm A1; Albantakis et al. 2023, S1 Text).

    Under IIT 3.0, the candidates already tie for the highest Φ.

    Returns
    -------
    accepted : list[Candidate]
        The complexes, in the order of ``tier``.
    failed : list[tuple[Candidate, ...]]
        The groups that could not be resolved.
    """
    accepted: set[Candidate] = set()
    failed: list[tuple[Candidate, ...]] = []
    scores: dict[Candidate, Score] | None = {} if _iit3() else None
    remaining = tier
    while remaining:
        separate, _ = _separate(remaining)
        accepted.update(separate)
        remaining = [c for c in remaining if c not in accepted]
        if not remaining:
            break
        # Later rounds can only remove rivals from this first conflict.
        if scores is None:
            scores = _composition_scores(remaining)
        best = remaining
        if scores:
            values = comparable_scores(scores[c] for c in remaining)
            top = max(values)
            # numerics: tolerant — having the highest Φ is a selection.
            best = [
                c
                for c, value in zip(remaining, values, strict=True)
                if numerics.eq(value, top)
            ]
        winners, tied = _separate(best)
        accepted.update(winners)
        failed.extend(map(tuple, tied))
        remaining = _not_covered(remaining, best, winners)
    return [c for c in tier if c in accepted], failed


def _store_phi(candidates: list[Candidate], evaluate: _Evaluate | None) -> None:
    """Compute the φₛ of candidates and store it in them."""
    if evaluate is None:
        raise ValueError("some candidates have no φₛ, so `evaluate` is needed")
    for candidate, phi in zip(candidates, evaluate(candidates), strict=True):
        if not numerics.le(phi, candidate.ceiling):
            raise RuntimeError(
                f"φₛ = {phi} exceeds its upper bound, which is {candidate.ceiling}"
            )
        candidate.phi = phi


def exclusion_cascade(
    candidates: Sequence[Candidate], evaluate: _Evaluate | None = None
) -> CondensationOutcome:
    """Find the complexes among candidate systems.

    Parameters
    ----------
    candidates : Sequence[Candidate]
        The candidate systems, in any order.
    evaluate : Callable, optional
        A function that takes a list of candidates and returns the φₛ of each. It is
        needed only if some have none. It is not called for a candidate that overlaps
        a complex whose φₛ exceeds the upper bound on that of the candidate.

    Returns
    -------
    CondensationOutcome
        The complexes. Those with equal φₛ are in the order of ``candidates``.

    Raises
    ------
    ValueError
        If a φₛ is needed and there is no ``evaluate``.
    RuntimeError
        If a φₛ exceeds the upper bound that was given for it.
    """
    remaining = list(candidates)
    accepted: list[Candidate] = []
    ties: list[tuple[Candidate, ...]] = []
    while True:
        known = {
            c: c.phi for c in remaining if c.phi is not None and _is_irreducible(c.phi)
        }
        waiting = [c for c in remaining if c.phi is None]
        # If no φₛ is known, start with the candidates with the highest upper bound.
        top = max(known.values() or [c.ceiling for c in waiting], default=None)
        if top is None:
            break
        if reach_top := [c for c in waiting if numerics.le(top, c.ceiling)]:
            _store_phi(reach_top, evaluate)
            continue
        tier = [c for c, phi in known.items() if numerics.eq(phi, top)]
        winners, failed = _resolve_phi_tied_group(tier)
        accepted.extend(winners)
        ties.extend(failed)
        remaining = _not_covered(remaining, tier, winners)
    return CondensationOutcome(tuple(accepted), tuple(ties))


def _excluded_by(winner: Candidate, candidates: Iterable[Candidate]) -> list[Candidate]:
    """Return the other candidates that overlap a complex and may have φₛ > 0."""
    return [
        c
        for c in candidates
        if c is not winner
        and not winner.footprint.isdisjoint(c.footprint)
        and _is_irreducible(c.ceiling if c.phi is None else c.phi)
    ]


def _evaluate_closest_rival(
    winner: Candidate, rivals: list[Candidate], evaluate: _Evaluate
) -> None:
    """Compute φₛ for the rivals that may be the closest one to a complex.

    This is the one with the highest φₛ that does not exceed that of the complex. The
    difference is the margin of the complex.
    """
    phi = winner.phi
    assert phi is not None

    def closest() -> float:
        # numerics: exact — the reported margin's rival, not a selection.
        return max(
            (c.phi for c in rivals if c.phi is not None and numerics.le(c.phi, phi)),
            default=0.0,
        )

    for rival in sorted(
        (c for c in rivals if c.phi is None), key=lambda c: c.ceiling, reverse=True
    ):
        if numerics.le(rival.ceiling, closest()):
            break
        _store_phi([rival], evaluate)


def find_complexes(
    substrate: Substrate,
    candidates: Sequence[Candidate],
    evaluate: _Evaluate | None = None,
) -> tuple[tuple[Complex, ...], tuple[tuple[Candidate, ...], ...]]:
    """Find the complexes among candidate systems, and what each of them excludes.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the systems.
    candidates : Sequence[Candidate]
        The candidate systems, in any order.
    evaluate : Callable, optional
        As for :func:`exclusion_cascade`. It is also called for candidates that may
        determine the ``exclusion_margin`` of a complex.

    Returns
    -------
    complexes : tuple[Complex, ...]
        The complexes, from the highest φₛ to the lowest. The ``excluded`` of each one
        are the candidates that share units with it and have φₛ > 0, or may have, in
        the order of ``candidates``.
    ties : tuple[tuple[Candidate, ...], ...]
        As in :class:`CondensationOutcome`.
    """
    from pyphi.models.complex import Complex
    from pyphi.models.complex import ExcludedCandidate

    outcome = exclusion_cascade(candidates, evaluate)
    if evaluate is not None:
        for winner in outcome.accepted:
            _evaluate_closest_rival(winner, _excluded_by(winner, candidates), evaluate)
    complexes = tuple(
        Complex(
            sia=winner.sia_provider(),
            substrate=substrate,
            is_maximal=winner is outcome.accepted[0],
            excluded=[
                ExcludedCandidate(
                    sorted(c.footprint),
                    c.phi,
                    macro_units=c.macro_units,
                    ii_ceiling=c.ceiling if c.phi is None else None,
                    gated=c.phi is None,
                )
                for c in _excluded_by(winner, candidates)
            ],
            macro_units=winner.macro_units,
            unit_indices=sorted(winner.footprint),
        )
        for winner in outcome.accepted
    )
    validate.non_overlapping(complexes)
    return complexes, outcome.ties
