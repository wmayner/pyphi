"""Test helpers for relations: synthetic distinctions and a brute-force oracle.

``make_distinctions`` builds real :class:`pyphi.models.distinction.Distinction`
objects with hand-chosen purviews, specified states and φ, so the relation
backends can be driven by structures whose exact answers are known.

``Oracle`` enumerates every relation directly from the definitions in
Albantakis et al. (2023), Eqs. 49-56, on plain Python data. It never calls
``pyphi.relations``. Its arithmetic is exact (``fractions.Fraction``) from the
same float inputs the library starts from: one float density per distinction
(φ_d divided by the size of its purview union, rounded once). The φ_r of a
self-relation is the float product of its overlap size and that density,
which is the value the library itself assigns.

``enumerate_relations`` also tries every set of distinctions, and returns PyPhi's
objects.
"""

from __future__ import annotations

import copy
import itertools
import math
from fractions import Fraction

from pyphi.direction import Direction
from pyphi.labels import UnitLabels
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.mice import MaximallyIrreducibleCause
from pyphi.models.mice import MaximallyIrreducibleEffect
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.models.state_specification import StateSpecification
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relation


def _ria(direction, mechanism, purview_states, phi, labels):
    purview = tuple(sorted(purview_states))
    state = tuple(purview_states[i] for i in purview)
    specified_state = StateSpecification(
        direction=direction,
        purview=purview,
        state=state,
        intrinsic_specification=1.0,
        repertoire=None,
        unconstrained_repertoire=None,
    )
    return RepertoireIrreducibilityAnalysis(
        signed_phi=phi,
        direction=direction,
        mechanism=tuple(mechanism),
        purview=purview,
        partition=None,
        repertoire=None,
        partitioned_repertoire=None,
        specified_state=specified_state,
        mechanism_state=tuple(0 for _ in mechanism),
        unit_labels=labels,
    )


def make_distinction(mechanism, phi, cause, effect, n_units=8):
    """Return a distinction with the given cause and effect purview states.

    ``cause`` and ``effect`` map a unit index to its specified state. Both
    sides carry ``phi``, so the distinction's φ_d is ``phi``.
    """
    labels = UnitLabels(tuple(f"n{i}" for i in range(n_units)), tuple(range(n_units)))
    return Distinction(
        mechanism=tuple(mechanism),
        cause=MaximallyIrreducibleCause.from_analysis(
            _ria(Direction.CAUSE, mechanism, cause, phi, labels)
        ),
        effect=MaximallyIrreducibleEffect.from_analysis(
            _ria(Direction.EFFECT, mechanism, effect, phi, labels)
        ),
    )


def make_distinctions(specs, n_units=8):
    """Return resolved distinctions from ``(mechanism, phi, cause, effect)``
    tuples (see :func:`make_distinction`)."""
    return ResolvedDistinctions(
        make_distinction(mechanism, phi, cause, effect, n_units=n_units)
        for mechanism, phi, cause, effect in specs
    )


def mechanisms(n, n_units=8):
    """Return the first ``n`` distinct non-empty mechanisms over ``n_units``."""
    result = []
    if n == 0:
        return result
    for size in range(1, n_units + 1):
        for combination in itertools.combinations(range(n_units), size):
            result.append(combination)
            if len(result) == n:
                return result
    raise ValueError("not enough mechanisms")


def random_specs(rng, n, n_units, phis):
    """Return ``n`` random distinction specs over ``n_units`` units.

    Each side specifies a random non-empty set of units, most of them in
    state 1 so that congruent overlaps are common. ``phis`` is a callable
    drawing one φ value from ``rng``.
    """

    def side():
        units = rng.sample(range(n_units), rng.randint(1, n_units))
        return {unit: (1 if rng.random() < 0.8 else 0) for unit in units}

    return [(mechanism, phis(rng), side(), side()) for mechanism in mechanisms(n)]


def enumerate_relations(distinctions, max_degree=None):
    """Return the relation of every set of distinctions that has one."""
    sizes = range(1, (max_degree or len(distinctions)) + 1)
    sets = (itertools.combinations(distinctions, size) for size in sizes)
    return ConcreteRelations(filter(None, map(Relation, itertools.chain(*sets))))


class Oracle:
    """Every relation among a set of distinctions, from the definitions.

    For each non-empty subset of the distinctions: a face is a set of two or
    more causes and effects that contains the cause, the effect, or both, of
    every distinction in the subset, with a non-empty congruent overlap
    (Eqs. 49-50); the relation purview is the union of the face overlaps
    (Eq. 54); φ_r is the purview size times the smallest density in the
    subset (Eq. 55); and the relation exists when φ_r > 0 (Eq. 56).

    Attributes
    ----------
    relations : dict
        Maps each relation, as a frozenset of distinction positions, to a
        dict with its exact ``phi`` (a ``Fraction``), its ``purview`` (a
        frozenset of ``(unit, state)`` pairs) and its ``num_faces``.
    """

    def __init__(self, distinctions):
        self.mechanisms = [tuple(d.mechanism) for d in distinctions]
        self.causes = [
            frozenset((u.index, u.state) for u in d.cause.purview_units)
            for d in distinctions
        ]
        self.effects = [
            frozenset((u.index, u.state) for u in d.effect.purview_units)
            for d in distinctions
        ]
        self.densities = [
            float(d.phi) / len(cause | effect)
            for d, cause, effect in zip(
                distinctions, self.causes, self.effects, strict=True
            )
        ]
        self.n = len(self.mechanisms)
        self.relations = self._enumerate()

    def _enumerate(self):
        relations = {}
        for size in range(1, self.n + 1):
            for subset in itertools.combinations(range(self.n), size):
                purview, num_faces = self._faces(subset)
                if not purview:
                    continue
                if size == 1:
                    phi = Fraction(len(purview) * self.densities[subset[0]])
                else:
                    phi = len(purview) * min(Fraction(self.densities[i]) for i in subset)
                if phi > 0:
                    relations[frozenset(subset)] = {
                        "phi": phi,
                        "purview": purview,
                        "num_faces": num_faces,
                    }
        return relations

    def _faces(self, subset):
        """Enumerate the direction choices of Eq. 49 and unite the overlaps."""
        union = set()
        count = 0
        # Per distinction: 0 = its cause, 1 = its effect, 2 = both.
        for choice in itertools.product((0, 1, 2), repeat=len(subset)):
            sides = []
            for c, i in zip(choice, subset, strict=True):
                if c in (0, 2):
                    sides.append(self.causes[i])
                if c in (1, 2):
                    sides.append(self.effects[i])
            if len(sides) < 2:
                continue
            overlap = frozenset.intersection(*sides)
            if overlap:
                count += 1
                union |= overlap
        return frozenset(union), count

    def incident(self, seeds):
        """Return the oracle restricted to relations containing a seed."""
        seeds = set(seeds)
        view = copy.copy(self)
        view.relations = {s: r for s, r in self.relations.items() if s & seeds}
        return view

    # Queries, all exact -----------------------------------------------

    def num_relations(self):
        return len(self.relations)

    def sum_phi(self):
        return sum((r["phi"] for r in self.relations.values()), Fraction(0))

    def sum_phi_moment(self, k):
        return sum((r["phi"] ** k for r in self.relations.values()), Fraction(0))

    def share_weighted_sum_phi(self, seeds):
        seeds = set(seeds)
        return sum(
            (r["phi"] * len(s & seeds) / len(s) for s, r in self.relations.items()),
            Fraction(0),
        )

    def sum_phi_of_degree(self, degree):
        return sum(
            (r["phi"] for s, r in self.relations.items() if len(s) == degree),
            Fraction(0),
        )

    def num_relations_of_degree(self, degree):
        return sum(1 for s in self.relations if len(s) == degree)

    def sum_phi_by_distinction(self):
        totals = [Fraction(0)] * self.n
        for s, r in self.relations.items():
            for i in s:
                totals[i] += r["phi"]
        return totals

    def num_faces(self):
        return sum(r["num_faces"] for r in self.relations.values())

    def binding(self):
        """Return ``{(atom, atom): Σ φ_r / |O|}`` over non-self relations."""
        weights = {}
        for s, r in self.relations.items():
            if len(s) == 1:
                continue
            weight = r["phi"] / len(r["purview"])
            for a in r["purview"]:
                for b in r["purview"]:
                    weights[a, b] = weights.get((a, b), Fraction(0)) + weight
        return weights

    def maximal_relations(self):
        """Return the inclusion-maximal relations of degree ≥ 2."""
        candidates = [s for s in self.relations if len(s) >= 2]
        return {s for s in candidates if not any(s < t for t in candidates)}

    def relation_mechanisms(self, relation):
        return frozenset(self.mechanisms[i] for i in relation)


def ulps(mantissa, exponent, exact):
    """Return ``|mantissa × 2**exponent − exact|`` in units of the last place
    of ``exact`` (a ``Fraction``); 0.5 is a correctly rounded result."""
    if exact == 0:
        return 0.0 if mantissa == 0 else math.inf
    leading = Fraction(2) ** (
        exact.numerator.bit_length() - exact.denominator.bit_length()
    )
    while leading > exact:
        leading /= 2
    while leading * 2 <= exact:
        leading *= 2
    got = Fraction(mantissa) * Fraction(2) ** exponent
    return float(abs(got - exact) / (leading / 2**52))


def relative_error(got, exact):
    """Return ``|got − exact| / exact`` for a float and a ``Fraction``."""
    if exact == 0:
        return 0.0 if got == 0 else math.inf
    return float(abs(Fraction(got) - exact) / exact)
