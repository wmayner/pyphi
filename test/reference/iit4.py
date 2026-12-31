"""IIT 4.0 as its papers define it, to compare PyPhi with.

Every function is the plain enumeration that its equation describes. The module imports
nothing from PyPhi and shares no method with it, so that one does not repeat the errors
of the other. It is slow: the cause-effect structure of 3 units takes about a tenth of a
second, and that of 4 units a few seconds.

Probabilities are fractions. Every φ is then a fraction times the logarithm of a fraction.
The logarithms are computed to 60 digits, and values that agree to 40 digits are equal.
Floats would lose ties, because 0.2, for example, is not a float. All ties are returned.

The state of a set of units is a frozenset of pairs (unit, state), as in the papers. So
``z <= s`` means that z is congruent with s, and ``z & s`` is their congruent overlap. A
partition is the frozenset of the connections (source, target) that it severs, because it
enters the equations in no other way.

Equation numbers are those of Albantakis et al. (2023). The other sources are

- [S1] and [S3], its S1 Text (ties) and S3 Text (sums over relations),
- [Ma], Marshall et al. (2023), on φₛ,
- [My], Mayner et al. (2026), the later version of φₛ.

Where the papers are open or disagree, this module takes the same side as PyPhi:

- **Tied system states.** If several states have the maximal intrinsic information, the
  one with the largest φₛ is taken, then the one with the largest Φ ([S1]; [Ma], Section
  2.4). The text after Eq. (20) says the largest φ_c and the largest φ_e instead.
- **No intrinsic information.** If the maximum is 0, the system "has no causal power" (after
  Eq. 13), so φₛ = 0. Eqs. (19)-(23) alone can give φₛ > 0 for one of the tied states.
- **Single units.** They have no partition (Eq. 14). φₛ is their intrinsic information, which
  agrees with the values printed in 2023 and is Eq. (14) of [My].
- **Normalization.** Each severed connection counts log₂ of the number of states of its
  source, the most that it can add to φ ([Ma], Appendix B). The sum printed below Eq. (23)
  counts the connections, which is the same for binary units.
- **Tied partitions.** The largest φ among them counts. The paper says so for systems (after
  Eq. 23) and nothing for mechanisms.
- **Eq. (23) of [My].** One partition is chosen for the smaller of φ_c and φ_e, as in 2023,
  before the limit is applied. Taken literally, each direction has a partition of its own.
- **Tied structures.** A system whose tied states also tie in Φ is no complex "unless the
  cause-effect structures are actually identical from the intrinsic perspective" ([S1]).
  When they are is not defined, so :meth:`System.structures` keeps all of these states.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Context
from decimal import Decimal
from fractions import Fraction
from functools import cache
from itertools import chain
from itertools import combinations
from itertools import product
from math import prod

CAUSE, EFFECT = DIRECTIONS = ("CAUSE", "EFFECT")
EQUAL = Fraction(1, 10**40)
_CONTEXT = Context(prec=60)


@cache
def log2(ratio):
    """Return the logarithm of a positive fraction to about 60 digits."""
    above, below, two = (
        _CONTEXT.ln(Decimal(n)) for n in (ratio.numerator, ratio.denominator, 2)
    )
    return Fraction(_CONTEXT.divide(_CONTEXT.subtract(above, below), two))


def largest(items, value):
    """Return all items with the largest value."""
    values = [(value(item), item) for item in items]
    top = max(v for v, _ in values)
    return [item for v, item in values if top - v < EQUAL]


def subsets(items):
    """Return the nonempty subsets of a sequence as tuples, the smallest first."""
    items = tuple(items)
    return chain.from_iterable(combinations(items, k + 1) for k in range(len(items)))


def units_of(state):
    """Return the units of a set of (unit, state) pairs, in order."""
    return tuple(sorted(unit for unit, _ in state))


# Partitions


def set_partitions(items):
    """Yield every division of a tuple into nonempty parts."""
    if not items:
        yield []
        return
    first, rest = items[:1], items[1:]
    for parts in set_partitions(rest):
        yield [first, *parts]
        for i, part in enumerate(parts):
            yield [*parts[:i], first + part, *parts[i + 1 :]]


@cache
def mechanism_partitions(direction, mechanism, purview):
    """Return Θ(M, Z), Eq. (38).

    Each part has some units of M and some of Z, and either can be missing. If one part has
    all of M, it has no unit of Z. The connections go from M to Z for effects, and from Z to
    M for causes.
    """
    found = set()
    for parts in set_partitions(mechanism):
        without_mechanism = ()
        allowed = [*parts, without_mechanism] if len(parts) > 1 else [without_mechanism]
        for chosen in product(allowed, repeat=len(purview)):
            severed = [
                (i, j)
                for j, part in zip(purview, chosen, strict=True)
                for i in mechanism
                if i not in part
            ]
            found.add(
                frozenset(
                    severed if direction == EFFECT else ((j, i) for i, j in severed)
                )
            )
    return found


@cache
def system_partitions(units):
    """Return Θ(S), Eqs. (14)-(16).

    Each of two or more parts has the connections from the other parts, to them, or both
    severed.
    """
    found = set()
    for parts in set_partitions(units):
        for sides in product(("from", "to", "both"), repeat=len(parts)):
            directed = list(zip(parts, sides, strict=True))
            found.add(
                frozenset(
                    (i, j)
                    for source, out in directed
                    for target, into in directed
                    if source != target and (out != "from" or into != "to")
                    for i in source
                    for j in target
                )
            )
    return found - {frozenset()}


# Results


@dataclass(frozen=True)
class Minimum:
    """The smallest φ over all partitions.

    ``partitions`` has every partition that gives it, and ``margin`` is the distance of the
    smallest normalized φ from the next one, or None if there is only one partition.
    """

    phi: Fraction
    partitions: frozenset = frozenset()
    margin: Fraction | None = None


@dataclass(frozen=True)
class Distinction:
    """A distinction, Eq. (27)."""

    mechanism: frozenset
    cause: frozenset
    effect: frozenset
    phi: Fraction


class System:
    """A candidate system in its current state.

    Parameters
    ----------
    tpm : dict
        The transition probabilities of the substrate, Eqs. (1)-(2). ``tpm[u][i]`` has the
        probabilities of the states 0, 1, ... of unit i after the state ``u``, a tuple with
        the state of every unit.
    state : tuple of int
        The current state of the substrate. Some state must lead to it.
    units : tuple of int, optional
        The units of the system. The others are its background units.

    Notes
    -----
    The ``version`` of some methods is that of φₛ, 2023 or 2026.
    """

    def __init__(self, tpm, state, units=None):
        self.units = tuple(range(len(state)) if units is None else units)
        self.num_states = [len(p) for p in tpm[state]]
        self.state = frozenset((i, state[i]) for i in self.units)

        def background(u):
            return frozenset((i, v) for i, v in enumerate(u) if i not in self.units)

        # The background units are in their current state for effects, Eq. (3). For causes
        # they are averaged over their past states, given the present one, Eq. (4).
        weights = {
            EFFECT: {background(state): Fraction(1)},
            CAUSE: defaultdict(Fraction),
        }
        likelihood = {
            u: prod(p[v] for p, v in zip(row, state, strict=True))
            for u, row in tpm.items()
        }
        for u, p in likelihood.items():
            weights[CAUSE][background(u)] += p / sum(likelihood.values())
        self.tpm = {
            direction: {
                s: {
                    (i, v): sum(
                        weight * tpm[tuple(v for _, v in sorted(s | w))][i][v]
                        for w, weight in weights[direction].items()
                    )
                    for i in self.units
                    for v in range(self.num_states[i])
                }
                for s in self.states(self.units)
            }
            for direction in DIRECTIONS
        }
        # These are asked for again and again.
        for name in (
            "probability",
            "selectivity",
            "information",
            "mechanism_minimum",
            "purviews",
            "solutions",
        ):
            setattr(self, name, cache(getattr(self, name)))

    def states(self, units):
        """Return all states of some units."""
        values = product(*(range(self.num_states[i]) for i in units))
        return [frozenset(zip(units, v, strict=True)) for v in values]

    # In the following, m is the state of a mechanism and z that of a purview. Both can be the
    # whole system, for which Eqs. (28)-(37) and (41)-(44) are Eqs. (3)-(13) and (17)-(20).

    def probability(self, direction, output, inputs):
        """Return p(output | inputs) of one unit, the rest of the system averaged uniformly.

        Eqs. (18), (28) and (33), and Eq. (40) if there are no inputs.
        """
        rows = [row[output] for s, row in self.tpm[direction].items() if inputs <= s]
        return sum(rows) / len(rows)

    def pi(self, direction, m, z, severed=frozenset()):
        """Return π(z | m) for effects, Eq. (29), or π(m | z) for causes, Eq. (30).

        A unit whose connection to an output unit is severed is averaged for that unit, like
        the units outside of the mechanism, Eqs. (17)-(18) and (39)-(40).
        """
        inputs, outputs = (m, z) if direction == EFFECT else (z, m)
        return prod(
            self.probability(
                direction,
                output,
                frozenset(x for x in inputs if (x[0], output[0]) not in severed),
            )
            for output in outputs
        )

    def selectivity(self, direction, m, z):
        """Return π(z | m), for causes by Bayes' rule, Eqs. (9) and (33)."""
        if direction == EFFECT:
            return self.pi(direction, m, z)
        states = self.states(units_of(z))
        return self.pi(direction, m, z) / sum(self.pi(direction, m, x) for x in states)

    def intrinsic_difference(self, direction, m, z, other):
        """Return π(z | m) log₂(π / other), the form that ii and φ share."""
        p = self.selectivity(direction, m, z)
        return p * log2(self.pi(direction, m, z) / other) if p else Fraction(0)

    def information(self, direction, m, z):
        """Return ii(m, z), Eqs. (5), (7), (34) and (35).

        It compares π with its average over all states of the inputs, Eqs. (6), (8), (31)
        and (32).
        """
        if direction == EFFECT:
            values = [self.pi(direction, x, z) for x in self.states(units_of(m))]
        else:
            values = [self.pi(direction, m, x) for x in self.states(units_of(z))]
        return self.intrinsic_difference(direction, m, z, sum(values) / len(values))

    def differentiation(self, direction, z):
        """Return the intrinsic differentiation of the system, Eqs. (4) and (6) of [My]."""
        return -log2(self.selectivity(direction, self.state, z))

    def specified_states(self, direction, m, purview):
        """Return the states with the largest ii, Eqs. (12)-(13) and (36)-(37)."""
        return largest(self.states(purview), lambda z: self.information(direction, m, z))

    def phi(self, direction, m, z, severed):
        """Return φ for one partition, Eqs. (19), (20), (41) and (44)."""
        partitioned = self.pi(direction, m, z, severed)
        return max(0, self.intrinsic_difference(direction, m, z, partitioned))

    def minimum(self, partitions, phi):
        """Return the minimum over partitions, Eqs. (22)-(23) and (42)-(43)."""
        scores = []
        for severed in partitions:
            value = phi(severed)
            normalization = sum(log2(self.num_states[source]) for source, _ in severed)
            scores.append((value / normalization, value, severed))
        tied = largest(scores, lambda x: -x[0])
        tied = largest(tied, lambda x: x[1])
        normalized = sorted(x[0] for x in scores)
        return Minimum(
            tied[0][1],
            frozenset(x[2] for x in tied),
            normalized[1] - normalized[0] if len(scores) > 1 else None,
        )

    def mechanism_minimum(self, direction, m, z):
        """Return φ of a mechanism over a purview in one state."""
        return self.minimum(
            mechanism_partitions(direction, units_of(m), units_of(z)),
            lambda severed: self.phi(direction, m, z, severed),
        )

    def purviews(self, direction, m):
        """Return φ_c(m) or φ_e(m) and all purviews that reach it, Eqs. (45)-(46)."""
        found = [
            (self.mechanism_minimum(direction, m, z).phi, z)
            for purview in subsets(self.units)
            for z in self.specified_states(direction, m, purview)
        ]
        best = largest(found, lambda x: x[0])
        return best[0][0], [z for _, z in best]

    # The system

    def system_minimum(self, cause, effect, version):
        """Return φₛ for one cause and one effect state, Eqs. (21)-(23)."""
        states = {CAUSE: cause, EFFECT: effect}
        limits = [self.information(d, self.state, z) for d, z in states.items()]
        if min(limits) < EQUAL:  # no causal power
            return Minimum(Fraction(0))
        if version == 2026:  # Eq. (13) of [My]
            limits += [self.differentiation(d, z) for d, z in states.items()]
        if len(self.units) == 1:
            return Minimum(min(limits))
        found = self.minimum(
            system_partitions(self.units),
            lambda severed: min(
                self.phi(d, self.state, z, severed) for d, z in states.items()
            ),
        )
        if version == 2026:  # Eq. (23) of [My]
            return Minimum(min(found.phi, *limits), found.partitions, found.margin)
        return found

    def solutions(self, version=2023):
        """Return the specified states with the largest φₛ, and what they give.

        A dictionary from pairs of a cause and an effect to a :class:`Minimum`.
        """
        pairs = product(
            *(self.specified_states(d, self.state, self.units) for d in DIRECTIONS)
        )
        found = {pair: self.system_minimum(*pair, version) for pair in pairs}
        return {pair: found[pair] for pair in largest(found, lambda x: found[x].phi)}

    def phi_s(self, version=2023):
        """Return system integrated information, Eq. (22)."""
        return next(iter(self.solutions(version).values())).phi

    # The cause-effect structure

    def distinctions(self, cause, effect):
        """Return the distinctions congruent with a cause and an effect of the system.

        A dictionary with a list of tied distinctions for every mechanism that has any,
        Eqs. (47)-(48).
        """
        found = {}
        for units in subsets(self.units):
            m = frozenset(x for x in self.state if x[0] in units)
            (phi_c, causes), (phi_e, effects) = (self.purviews(d, m) for d in DIRECTIONS)
            tied = [
                Distinction(m, c, e, min(phi_c, phi_e))
                for c, e in product(causes, effects)
                if c <= cause and e <= effect
            ]
            if min(phi_c, phi_e) > EQUAL and tied:
                found[units] = tied
        return found

    def structures(self, version=2023):
        """Return those of :meth:`solutions` with the largest Φ ([S1]), with this Φ."""
        found = {
            pair: largest_big_phi(self.distinctions(*pair))
            for pair in self.solutions(version)
        }
        return {pair: found[pair] for pair in largest(found, found.get)}

    def big_phi(self, version=2023):
        """Return structure integrated information, Φ."""
        return next(iter(self.structures(version).values()))


def big_phi(distinctions):
    """Return Φ of some distinctions, Eq. (59), with their relations summed as in [S3].

    The φ of a relation is the size of its purview times the smallest φ per unit among its
    distinctions, Eq. (55), where d.phi is spread over the units of d.cause | d.effect. The
    purview, Eq. (54), is the overlap of these unions, or for a single distinction that of
    its cause and effect. So each state of a unit can be counted on its own: a distinction
    that contains it, and has fewer φ per unit than j others that do, sets the φ of the
    2ʲ - 1 relations with some of them.
    """
    total = Fraction(0)
    per_unit = defaultdict(list)
    for d in distinctions:
        density = d.phi / len(d.cause | d.effect)
        total += d.phi + len(d.cause & d.effect) * density
        for x in d.cause | d.effect:
            per_unit[x].append(density)
    for densities in per_unit.values():
        for j, density in enumerate(sorted(densities, reverse=True)):
            total += density * (2**j - 1)
    return total


def relations(distinctions):
    """Return φ of every relation among some distinctions, Eqs. (54) and (55).

    The keys are the sets of the related distinctions. :func:`big_phi` has the same sum
    without listing them.
    """
    found = {}
    for related in subsets(distinctions):
        unions = [d.cause | d.effect for d in related]
        purview = frozenset.intersection(*unions)
        if len(related) == 1:
            purview = related[0].cause & related[0].effect
        if purview:
            densities = (d.phi / len(x) for d, x in zip(related, unions, strict=True))
            found[frozenset(related)] = len(purview) * min(densities)
    return found


def largest_big_phi(distinctions):
    """Return the largest Φ over all choices between tied distinctions ([S1]).

    ``distinctions`` is a result of :meth:`System.distinctions`.
    """
    choices = []
    for tied in distinctions.values():
        # Only these two sets enter the relations.
        distinct = {(d.cause | d.effect, d.cause & d.effect): d for d in tied}
        choices.append(distinct.values())
    return max(big_phi(chosen) for chosen in product(*choices))


def complexes(tpm, state, version=2023, rejected=()):
    """Return the units of every complex, Eqs. (24)-(26).

    The system with the largest φₛ is a complex and excludes those that overlap it. If
    overlapping systems tie, the one with the largest Φ is. If that is a tie too, none of
    them is, and they exclude nothing ([S1]). ``rejected`` has the units of systems that are
    no complexes because their own states tie, see "Tied structures" above.
    """
    systems = {units: System(tpm, state, units) for units in subsets(range(len(state)))}
    phi_s = {units: system.phi_s(version) for units, system in systems.items()}
    left = [x for x in systems if phi_s[x] > EQUAL and x not in rejected]
    found = []
    while left:
        top = largest(left, phi_s.get)
        # By how much the Φ of each exceeds that of the others that it overlaps.
        lead = {
            x: min(
                (
                    systems[x].big_phi(version) - systems[y].big_phi(version)
                    for y in top
                    if overlap(x, y)
                ),
                default=1,
            )
            for x in top
        }
        winners = [x for x in top if lead[x] > EQUAL]
        decided = winners or [x for x in top if lead[x] > -EQUAL]
        left = [
            x
            for x in left
            if x not in decided and not any(overlap(x, y) for y in winners)
        ]
        found += winners
    return sorted(found)


def overlap(units, others):
    """Return whether two different systems have a unit in common."""
    return units != others and not set(units).isdisjoint(others)
