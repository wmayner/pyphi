"""Differentiation across the structures triggered by a set of stimuli."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .perception import Perception


def _optional(values) -> tuple[int, ...]:
    """Encode an optional sequence of integers as a sortable tuple.

    ``None`` and the empty sequence stay distinct, and every encoding
    compares with every other, so keys built from them can be sorted.
    """
    return (0,) if values is None else (1, *(int(value) for value in values))


def _specified_state(side):
    """The state a cause or effect specifies over its purview, or ``None``."""
    specification = getattr(side, "specified_state", None) if side is not None else None
    return getattr(specification, "state", None) if specification is not None else None


def _has_specified_states(distinction) -> bool:
    """Whether both sides of a distinction specify a purview state."""
    return (
        _specified_state(distinction.cause) is not None
        and _specified_state(distinction.effect) is not None
    )


def _structural_key(distinction) -> tuple:
    """The exactly compared part of a distinction's identity.

    The mechanism, its state, the cause and effect purviews, and the states
    the cause and effect specify over them. Repertoires are not part of it.
    """
    return (
        tuple(int(unit) for unit in distinction.mechanism),
        _optional(distinction.mechanism_state),
        _optional(distinction.cause_purview),
        _optional(_specified_state(distinction.cause)),
        _optional(distinction.effect_purview),
        _optional(_specified_state(distinction.effect)),
    )


def _cluster_maxima(values: Iterable[float]) -> list[float]:
    """Group values that are equal within tolerance; return each group's maximum.

    Two values share a group when a chain of values joins them in which
    neighbours are equal up to ``config.numerics.precision``. That relation is
    transitive, unlike equality within tolerance itself, so the grouping does
    not depend on the order of the values. The maxima are increasing.
    """
    ordered = sorted(values)
    maxima = [ordered[0]]
    for value in ordered[1:]:
        if numerics.eq(maxima[-1], value):
            maxima[-1] = value
        else:
            maxima.append(value)
    return maxima


class _DistinctionIdentity:
    """Decide which distinctions of a set of structures are the same component.

    Two distinctions are the same component when they agree in mechanism,
    mechanism state, cause and effect purviews and specified cause and effect
    states, and their φ_d values fall in one tolerance group (see
    :func:`_cluster_maxima`). Their repertoires are not compared.
    """

    def __init__(self, distinctions: Iterable):
        values: dict[tuple, list[float]] = {}
        for distinction in distinctions:
            values.setdefault(_structural_key(distinction), []).append(
                float(distinction.phi)
            )
        self._maxima = {key: _cluster_maxima(phis) for key, phis in values.items()}

    def key(self, distinction) -> tuple:
        """The canonical key of a distinction: equal keys, same component."""
        structural = _structural_key(distinction)
        # Each group is the interval between consecutive maxima, so the group
        # of a value is the first one whose maximum is not below it.
        rank = bisect_left(self._maxima[structural], float(distinction.phi))
        return (structural, rank)

    def phi(self, key: tuple) -> float:
        """The φ_d of a component: the largest among its instances."""
        structural, rank = key
        return self._maxima[structural][rank]


@dataclass(frozen=True)
class Differentiation:
    """The union of components across the structures triggered by a sequence.

    A view over ``Perception`` objects realizing the differentiation structure
    C_D (Eq. 15): the distinctions and relations of the structures are pooled,
    each unique component is counted once, and it carries the maximum
    perception it attains in any of the structures. Duplicate structures
    collapse in the union, so sequence order and repeats do not affect the
    result.

    Attributes
    ----------
    perceptions : tuple of Perception
        The perceptual structures triggered by the stimuli in the sequence.

    Notes
    -----
    The paper counts "every unique component" of the triggered structures
    without stating when two components of different structures are the same
    one. The rule used here:

    - Two distinctions are the same component when they have the same
      mechanism, mechanism state, cause purview, specified cause state,
      effect purview and specified effect state, and equal φ_d up to
      ``config.numerics.precision``. Their cause and effect repertoires are
      not compared.
    - Two relations are the same component when they relate the same
      distinctions in that sense.

    Distinctions that agree under this rule are interchangeable in everything
    Eqs. 15 to 19 use: they have the same φ_d, the same triggering coefficient
    (which depends only on the mechanism and its state), and the same
    relations with any other distinction (a relation is determined by its
    relata's purview units, specified states and φ_d). Comparing repertoires
    as well would count such a pair twice whenever the stimuli change a
    repertoire that does not set φ_d.

    Equality up to a tolerance is not transitive, so φ_d values are grouped
    by chaining: values join one group when consecutive values, in sorted
    order, are equal within tolerance. A component's φ is the largest among
    its instances, and its perception the largest perception among them, so
    perceptual differentiation never exceeds differentiation. Sums are
    correctly rounded (``math.fsum``). Together these make every quantity
    here independent of the order of the structures.
    """

    perceptions: tuple[Perception, ...]

    @cached_property
    def _identity(self) -> _DistinctionIdentity:
        """The component identity of every distinction in the structures."""
        return _DistinctionIdentity(
            distinction
            for perception in self.perceptions
            for distinction in perception.ces.distinctions
        )

    @cached_property
    def _components(self) -> dict[Any, list]:
        """Map each unique component to ``[instance, φ, maximum perception]``.

        Distinctions are keyed by a serial number of their canonical key and
        relations by the set of their relata's serial numbers. The instance
        kept is the first one met.
        """
        identity = self._identity
        serials: dict[tuple, int] = {}
        components: dict[Any, list] = {}

        def record(key, component, phi: float, value: float) -> None:
            entry = components.get(key)
            if entry is None:
                components[key] = [component, phi, value]
                return
            # Exact maxima: instances of one component differ at most within
            # tolerance in φ, and the largest value is the one reported.
            entry[1] = max(entry[1], phi)
            entry[2] = max(entry[2], value)

        for perception in self.perceptions:
            # A structure holds one distinction per mechanism.
            by_mechanism: dict[tuple, int] = {}
            for distinction in perception.ces.distinctions:
                key = identity.key(distinction)
                serial = serials.setdefault(key, len(serials))
                by_mechanism[tuple(distinction.mechanism)] = serial
                record(
                    serial,
                    distinction,
                    identity.phi(key),
                    perception.distinction_perception(distinction),
                )
            for relation in perception._relations:
                key = frozenset(
                    by_mechanism[tuple(relatum.mechanism)] for relatum in relation
                )
                record(
                    key,
                    relation,
                    float(relation.phi),
                    perception.relation_perception(relation),
                )
        return components

    @cached_property
    def projection(self) -> dict:
        """Mapping ``{component: maximum perception across structures}``.

        Each unique distinction or relation maps to the largest perception
        value it attains in any triggered structure containing it. A
        component found in several structures is represented by one of its
        instances; see the class notes for when two instances are the same
        component.
        """
        return {component: value for component, _phi, value in self._components.values()}

    @cached_property
    def differentiation(self) -> float:
        """Differentiation D (Eq. 16): summed φ of the unique components."""
        return math.fsum(phi for _component, phi, _value in self._components.values())

    @cached_property
    def perceptual_differentiation(self) -> float:
        """Perceptual differentiation D_p (Eq. 19): summed maximum perception.

        The sum over unique components of the maximum perception value each
        attains across the triggered structures.
        """
        return math.fsum(value for _component, _phi, value in self._components.values())

    @cached_property
    def analytical_differentiation(self) -> float:
        """Differentiation D (Eq. 16) in closed form, without concrete relations.

        Equal to :attr:`differentiation` wherever that is computable, but reads
        only each structure's ``distinctions`` (never ``relations``), so it is
        the cheap path when the structures carry ``AnalyticalRelations``: it never
        enumerates a relation, where the concrete properties would first materialize
        the relation sets. D splits into the distinction-union term Σφ_d plus
        the relation-union term, the latter computed by inclusion-exclusion over
        the unique structures:

        .. math::

            \\sum_r \\varphi_r = \\sum_{\\emptyset \\neq T} (-1)^{|T|+1}\\,
            \\mathrm{AnalyticalRelations}\\!\\left(\\bigcap_{k \\in T} D_k\\right)
            .\\mathrm{sum\\_phi}()

        Cost is ``2**K - 1`` analytical relation-sum calls for ``K`` unique
        structures, which is practical only for small ``K`` (a small sensory
        interface), the regime where enumerating concrete relations is instead
        the bottleneck.

        Returns
        -------
        float
            The differentiation D, ``0.0`` when there are no perceptions.
            Structures whose distinctions specify no purview states (IIT 3.0
            concepts) have no relations, and D is then the distinction term
            alone. ``inf`` when the relation sum of the distinctions shared by
            some of the structures exceeds the floating-point range: the
            relations among shared distinctions are relations of the union,
            so D exceeds it too.

        Raises
        ------
        ValueError
            If some distinctions specify purview states and others do not.
            The closed form needs a specified cause and effect state for
            every distinction (IIT 4.0) or for none (IIT 3.0).

        Notes
        -----
        The alternating sum subtracts relation sums of comparable size, so
        its relative error grows with the number of structures and with how
        much they share; :attr:`differentiation` has no such cancellation.
        """
        if not self.perceptions:
            return 0.0

        from pyphi.models.distinctions import ResolvedDistinctions
        from pyphi.relations import AnalyticalRelations

        identity = self._identity
        # One instance per component; among instances, one of largest φ_d.
        instances: dict[tuple, Any] = {}
        structures: set[frozenset] = set()
        for perception in self.perceptions:
            keys = []
            for distinction in perception.ces.distinctions:
                key = identity.key(distinction)
                keys.append(key)
                # The component's φ_d is the largest among its instances, so
                # an instance attaining it has exactly that value.
                # numerics: exact — picks the instance holding the maximum
                if key not in instances and float(distinction.phi) == identity.phi(key):
                    instances[key] = distinction
            # Duplicate structures do not change the union.
            structures.add(frozenset(keys))

        # Distinction union term: Σφ_d over the unique distinctions.
        distinction_sum = math.fsum(identity.phi(key) for key in instances)

        with_states = [_has_specified_states(d) for d in instances.values()]
        if not any(with_states):
            # No specified purview states, so no relations (IIT 3.0).
            return distinction_sum
        if not all(with_states):
            raise ValueError(
                "analytical_differentiation needs a specified cause and effect "
                "state for every distinction (IIT 4.0) or for none (IIT 3.0), "
                "but these structures mix the two"
            )

        # Relation union term: inclusion-exclusion over the unique structures,
        # in a canonical order so that the result does not depend on the
        # order of the perceptions.
        ordered = sorted(structures, key=sorted)
        terms = []
        for size in range(1, len(ordered) + 1):
            sign = 1.0 if size % 2 == 1 else -1.0
            for subset in combinations(ordered, size):
                common = frozenset.intersection(*subset)
                if not common:
                    continue
                relations = AnalyticalRelations(
                    ResolvedDistinctions(instances[key] for key in sorted(common))
                )
                try:
                    term = float(relations.sum_phi())
                except OverflowError:
                    return math.inf
                if math.isinf(term):
                    # Returned at once: summing terms of both signs would
                    # give inf − inf.
                    return math.inf
                terms.append(sign * term)
        return float(distinction_sum + math.fsum(terms))
