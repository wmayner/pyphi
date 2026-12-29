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
from collections.abc import Hashable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi import validate
from pyphi.combinatorics import Score
from pyphi.combinatorics import comparable_scores
from pyphi.conf import config
from pyphi.models.complex import Complex
from pyphi.models.complex import ExcludedCandidate

if TYPE_CHECKING:
    from pyphi.substrate import Substrate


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
    # Σφ_d is too small to change any digit of such a sum.
    return scaled()


def _structure_phi(system: Any) -> Score:
    """Return the Φ of a system, by computing its cause-effect structure."""
    return composition_score(system.ces())


@dataclass(frozen=True, eq=False)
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
    orbit : hashable, optional
        The same value for candidates that are known to have the same Φ, because an
        automorphism of the substrate turns one into the other. By default, each
        candidate has its own.
    """

    footprint: frozenset[int]
    phi: float
    sia_provider: Callable[[], Any]
    system_provider: Callable[[], Any]
    macro_units: tuple[Any, ...] | None = None
    compute_big_phi: Callable[[Any], Score] = _structure_phi
    orbit: Hashable = field(default_factory=object)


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

    Φ is computed once for candidates in the same orbit, and for those whose systems
    have equal fingerprints. If this is so for all of them, Φ necessarily ties and an
    empty dictionary is returned.
    """
    first: dict[Hashable, Candidate] = {}
    for candidate in candidates:
        first.setdefault(candidate.orbit, candidate)
    systems = {orbit: candidate.system_provider() for orbit, candidate in first.items()}
    keys = {orbit: _fingerprint_key(system) for orbit, system in systems.items()}
    if len(set(keys.values())) == 1:
        return {}
    scores: dict[Hashable, Score] = {}
    for orbit, key in keys.items():
        if key not in scores:
            scores[key] = first[orbit].compute_big_phi(systems[orbit])
    return {candidate: scores[keys[candidate.orbit]] for candidate in candidates}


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


def exclusion_cascade(candidates: Sequence[Candidate]) -> CondensationOutcome:
    """Find the complexes among candidate systems.

    Parameters
    ----------
    candidates : Sequence[Candidate]
        The candidate systems, in any order.

    Returns
    -------
    CondensationOutcome
        The complexes. Those with equal φₛ are in the order of ``candidates``.
    """
    remaining = [c for c in candidates if _is_irreducible(c.phi)]
    accepted: list[Candidate] = []
    ties: list[tuple[Candidate, ...]] = []
    while remaining:
        # numerics: exact — the next line selects all that equal it at the precision.
        top = max(c.phi for c in remaining)
        tier = [c for c in remaining if numerics.eq(c.phi, top)]
        winners, failed = _resolve_phi_tied_group(tier)
        accepted.extend(winners)
        ties.extend(failed)
        remaining = _not_covered(remaining, tier, winners)
    return CondensationOutcome(tuple(accepted), tuple(ties))


def find_complexes(
    substrate: Substrate, candidates: Sequence[Candidate]
) -> tuple[tuple[Complex, ...], tuple[tuple[Candidate, ...], ...]]:
    """Find the complexes among candidate systems, and what each of them excludes.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the systems.
    candidates : Sequence[Candidate]
        The candidate systems, in any order.

    Returns
    -------
    complexes : tuple[Complex, ...]
        The complexes, from the highest φₛ to the lowest. The ``excluded`` of each one
        are the candidates that share units with it and have φₛ > 0, in the order of
        ``candidates``.
    ties : tuple[tuple[Candidate, ...], ...]
        As in :class:`CondensationOutcome`.
    """
    outcome = exclusion_cascade(candidates)
    irreducible = [c for c in candidates if _is_irreducible(c.phi)]
    complexes = tuple(
        Complex(
            sia=winner.sia_provider(),
            substrate=substrate,
            is_maximal=numerics.eq(winner.phi, outcome.accepted[0].phi),
            unit_indices=tuple(sorted(winner.footprint)),
            excluded=tuple(
                ExcludedCandidate(
                    tuple(sorted(c.footprint)), c.phi, macro_units=c.macro_units
                )
                for c in irreducible
                if c is not winner and not winner.footprint.isdisjoint(c.footprint)
            ),
            macro_units=winner.macro_units,
        )
        for winner in outcome.accepted
    )
    validate.non_overlapping(complexes)
    return complexes, outcome.ties
