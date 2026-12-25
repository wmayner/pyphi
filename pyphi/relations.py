# relations.py
"""Implements the formalism for computing relations."""

from __future__ import annotations

import bisect
import heapq
import itertools
import math
import random
import statistics
from collections import Counter
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from functools import cached_property
from numbers import Integral
from typing import TYPE_CHECKING
from typing import Any
from typing import NoReturn

import numpy as np

from . import combinatorics
from . import conf
from . import numerics
from .conf import config
from .conf import fallback
from .direction import Direction
from .display import Description
from .display import Displayable
from .display import Row
from .display import Section
from .display import Table
from .display.numbers import format_value
from .display.tables import capped_table
from .models import cmp
from .models.distinctions import ResolvedDistinctions
from .models.pandas import ToPandasMixin
from .models.pandas import records_to_frame
from .parallel import map_reduce
from .registry import Registry
from .serializable import Serializable

if TYPE_CHECKING:
    import pandas as pd

    from .models.distinction import Distinction


def _restore_relation_face(cls, contents, phi):
    """Reconstruct a :class:`RelationFace` from pickled state."""
    return cls(contents, phi=phi)


class RelationFace(Displayable, ToPandasMixin, cmp.OrderableByPhi, frozenset):
    """A set of (potentially) related causes/effects.

    Ordering compares φ (via :class:`~pyphi.models.cmp.OrderableByPhi`);
    equality and hashing are set semantics inherited from ``frozenset``.
    """

    phi: float  # Set in __new__

    def __new__(cls, *args, phi=None):
        self = super().__new__(cls, *args)
        if phi is None:
            raise ValueError("phi keyword argument is required")

        # Preserve DistanceResult type if possible, otherwise convert to float
        from pyphi.measures.distribution import DistanceResult

        if isinstance(phi, DistanceResult):
            self.phi = phi
        else:
            self.phi = float(phi)
        return self

    # Orderable.__eq__ raises NotImplementedError; keep frozenset's set
    # semantics for equality and hashing. Comparisons (φ order) come from
    # OrderableByPhi, which precedes frozenset in the MRO.
    def __eq__(self, other: object) -> bool:
        return frozenset.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return frozenset.__ne__(self, other)

    def __hash__(self) -> int:
        return frozenset.__hash__(self)

    # frozenset's default __reduce__ reconstructs via ``cls(list(self))``,
    # which omits the required ``phi`` keyword; route pickling (and hence
    # copy/deepcopy) through a reconstructor that passes it. Cached
    # properties are recomputable and deliberately not carried.
    def __reduce__(self):
        return (_restore_relation_face, (type(self), list(self), self.phi))

    @cached_property
    def overlap(self):
        """The set of elements that are in the purview of every relatum."""
        return set.intersection(*map(set, self.relata_purviews)) if len(self) else set()

    @cached_property
    def congruent_overlap(self):
        """Return the congruent overlap(s) among the relata.

        These are the common purview elements among the relata whose specified
        states are consistent; that is, the largest subset of the union of the
        purviews such that each relatum specifies the same state for each
        element.
        """
        return set.intersection(*self.relata_units) if len(self) else set()

    # Alias
    @property
    def purview(self):
        """The purview of the relation face. Alias for ``congruent_overlap``."""
        return self.congruent_overlap

    @property
    def relata_units(self):
        """The Units in the purview of each cause/effect in this face."""
        return (set(relatum.purview_units) for relatum in self)

    @property
    def relata_purviews(self):
        """The purview of each cause/effect in this face."""
        return (relatum.purview for relatum in self)

    @property
    def distinctions(self):
        """The distinctions whose causes/effects are in this face."""
        return (relatum.parent for relatum in self)

    @property
    def num_distinctions(self):
        """The number of distinctions whose causes/effects are in this face."""
        return len(set(self.distinctions))

    def __bool__(self):
        return bool(self.congruent_overlap)

    def _pandas_record(self):
        return {
            "purview": tuple(sorted(self.purview)),
            "phi": float(self.phi),
            "degree": len(self),
        }

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("Purview", str(sorted(self.purview))),
                        Row("Relata", len(self)),
                    ),
                ),
            ),
            compact=f"{cls}(purview={sorted(self.purview)}, relata={len(self)})",
        )

    # frozenset.__repr__ takes priority in the MRO; delegate to Displayable.
    def __repr__(self) -> str:
        return Displayable.__repr__(self)

    __str__ = __repr__

    def _repr_html_(self) -> str:
        return Displayable._repr_html_(self)


class Relation(Displayable, ToPandasMixin, cmp.OrderableByPhi, Serializable, frozenset):
    """A set of relation faces forming the relation among a set of distinctions.

    Ordering compares φ (via :class:`~pyphi.models.cmp.OrderableByPhi`);
    equality and hashing are set semantics inherited from ``frozenset``.
    """

    @property
    def is_self_relation(self):
        return len(self) == 1

    @property
    def _ordered_relata(self):
        """The relatum distinctions, ordered by mechanism index."""
        return sorted(self, key=lambda d: tuple(d.mechanism))

    @property
    def labeled_mechanisms(self):
        """The state-labeled mechanism of each relatum, ordered by mechanism
        index — for display.

        Each relatum is rendered as its distinction's ``mechanism_label`` (node
        labels cased by the mechanism state), falling back to the raw index
        tuple when a relatum carries no labels.
        """
        return tuple(
            getattr(distinction, "mechanism_label", None)
            or str(tuple(distinction.mechanism))
            for distinction in self._ordered_relata
        )

    def _relatum_labels(self, distinction):
        unit_labels = getattr(distinction, "unit_labels", None)
        mechanism = distinction.mechanism
        if unit_labels is None:
            return tuple(mechanism)
        return tuple(unit_labels.coerce_to_labels(mechanism))

    def _pandas_record(self):
        # Structured data for analysis: each relatum is a plain label tuple,
        # not a display string. Card formatting lives in ``relations_table``.
        return {
            "relata": tuple(self._relatum_labels(d) for d in self._ordered_relata),
            "phi": float(self.phi),
            "degree": len(self),
            "purview": tuple(sorted(self.purview)),
        }

    def _faces(self):
        """Yield faces of the relation.

        A face takes from every relatum its cause, its effect, or both, such
        that all the causes and effects taken specify at least one unit in a
        common state.

        Notes
        -----
        The choices are searched depth-first, one relatum at a time, carrying
        the units that every cause and effect taken so far specifies in a
        common state. Taking a further cause or effect can only remove units
        from that set, so a partial choice whose set is already empty has no
        face among its completions and is abandoned. The faces are those of
        the exhaustive search over all ``3**len(self)`` choices, in the same
        order; the cost is proportional to the number of partial choices
        with a nonempty overlap, not to ``3**len(self)``.
        """
        # Exclude single-relatum faces for self-relations as a special case
        if self.is_self_relation:
            direction_set = [Direction.BIDIRECTIONAL]
        else:
            direction_set = Direction.all()

        # Per relatum, each choice of direction as the causes/effects it
        # contributes and the units they all specify in a common state.
        choices = []
        for distinction in self:
            options = []
            for direction in direction_set:
                if direction is Direction.BIDIRECTIONAL:
                    mice = (distinction.cause, distinction.effect)
                else:
                    mice = (distinction.mice(direction),)
                units = frozenset.intersection(
                    *(frozenset(relatum.purview_units) for relatum in mice)
                )
                options.append((mice, units))
            choices.append(options)

        # An explicit stack keeps the search independent of the recursion
        # limit; pushing each relatum's choices in reverse pops them in
        # ``direction_set`` order, the order of ``itertools.product``.
        stack: list[tuple[int, tuple, frozenset | None]] = [(0, (), None)]
        while stack:
            index, mice, overlap = stack.pop()
            if index == len(choices):
                yield RelationFace(mice, phi=self.phi)
                continue
            for chosen, units in reversed(choices[index]):
                remaining = units if overlap is None else overlap & units
                if remaining:
                    stack.append((index + 1, mice + chosen, remaining))

    @cached_property
    def faces(self):
        return frozenset(self._faces())

    @property
    def num_faces(self):
        return len(self.faces)

    @cached_property
    def purview(self) -> frozenset:
        """frozenset: The relation purview, the union of the face purviews
        (Albantakis et al. 2023, Eq. 54).

        Its elements are units tagged with their specified states: the units
        that every relatum's cause or effect specifies in a common state. For
        a self-relation, the units its cause and effect specify in a common
        state."""
        if len(self) == 0:
            return frozenset()
        if self.is_self_relation:
            distinction = next(iter(self))
            return frozenset(
                distinction.cause.purview_units & distinction.effect.purview_units
            )
        return frozenset.intersection(
            *(frozenset(distinction.purview_union) for distinction in self)
        )

    @cached_property
    def phi(self) -> float:  # pyright: ignore[reportIncompatibleVariableOverride]  # Overrides OrderableByPhi.phi with cached_property
        if len(self) == 0:
            return 0.0
        return float(
            len(self.purview) * min(self.distinction_phi_per_unique_purview_unit())
        )

    def distinction_phi_per_unique_purview_unit(self):
        return (relatum.phi / len(relatum.purview_union) for relatum in self)

    def __bool__(self):
        return numerics.strictly_positive(self.phi)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Relation):
            return NotImplemented
        return frozenset.__eq__(self, other)

    def __hash__(self) -> int:
        return frozenset.__hash__(self)

    @cached_property
    def mechanisms(self):
        return {distinction.mechanism for distinction in self}

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("φ_r", self.phi),
                        Row("Purview", str(sorted(self.purview))),
                        Row("Degree", len(self)),
                        Row("Faces", self.num_faces),
                    ),
                ),
            ),
            compact=f"{cls}(φ_r={format_value(self.phi)}, degree={len(self)})",
        )


def _relation_size_func(purview_unions):
    """Build a parent-side relation cost estimate over a combination.

    The cost of a relation rises with its overlap (the relation is computed
    over the intersection of the relata's purview unions) and its degree. Only
    the relative ordering matters, so this cheap proxy suffices for chunking.
    """

    def cost(combination):
        overlap = set.intersection(*(purview_unions[i] for i in combination))
        return len(overlap) * len(combination)

    return cost


def _passes(relation, max_degree, min_phi):
    """Filter predicate shared by ``materialize`` and ``strongest``."""
    if max_degree is not None and len(relation) > max_degree:
        return False
    if min_phi is not None:
        phi = float(relation.phi)
        if not (phi > min_phi or numerics.eq(phi, min_phi)):
            return False
    return True


def all_relations(distinctions, min_degree=2, max_degree=None, **kwargs):
    """Yield causal relations among a set of distinctions."""
    # Self relations
    yield from _self_relations(distinctions)
    # Non-self relations
    combinations = _combinations_with_nonempty_congruent_overlap(
        distinctions, min_degree=min_degree, max_degree=max_degree
    )

    # ``Relation`` is lazy (phi/faces are cached properties), so each mapped
    # item is nearly free (~µs) and parallel dispatch cost is dominated by
    # pickling the relations back — measured never to pay at any size
    # (benchmarks/b18_dispatch_gate.py), which is what the high
    # ``parallel_relation_evaluation`` sequential_threshold default encodes.
    # If relation evaluation gains real per-item cost (e.g. an eager or
    # expensive phi), force that work inside this worker and remeasure;
    # note eager phi also caches ~1 kB/relation (phi + purview) on objects
    # whose count grows combinatorially with the number of distinctions.
    def worker(combination):
        return Relation(distinctions[i] for i in combination)

    pkwargs = conf.parallel_kwargs(
        config.infrastructure.parallel_relation_evaluation, **kwargs
    )
    result = map_reduce(
        worker,
        combinations,
        desc="Evaluating relations",
        size_func=_relation_size_func([d.purview_union for d in distinctions]),
        **pkwargs,
    )
    if result is not None:
        yield from result


def _self_relations(distinctions):
    """Yield the self-relation of each distinction that has one.

    A self-relation exists when its φ_r is positive, the criterion every
    relation of higher degree is held to: a relation among two or more
    distinctions exists whenever its relata overlap congruently, however
    small its φ_r. The comparison is therefore exact and not subject to
    ``config.numerics.precision``.
    """
    for distinction in distinctions:
        relation = Relation([distinction])
        # numerics: exact — existence of a relation, as at degree ≥ 2.
        if relation.phi > 0:
            yield relation


def _combinations_with_nonempty_congruent_overlap(
    components, min_degree=2, max_degree=None
):
    """Return combinations of distinctions with nonempty congruent overlap.

    Two distinctions can relate only if their purview-unions share a unit; a
    combination can relate only if all its members share a common unit, i.e.
    the intersection of their purview-unions is nonempty. Because the
    intersection compares :class:`UnitState` values — ``(index, state)``
    pairs — congruence of the shared state is enforced here at candidate
    generation, so the family is exactly the Eq. 49/56 congruent overlaps.

    Parameters
    ----------
    components : Distinctions
        The distinctions to find overlaps among.
    """
    purview_unions = [frozenset(component.purview_union) for component in components]
    return combinatorics.combinations_with_nonempty_intersection(
        purview_unions, min_size=min_degree, max_size=max_degree
    )


def _atom_groups(distinctions, atoms=None):
    """Map each atom (a state-tagged unit) to the distinctions whose
    purview-union contains it.

    This is the incidence Z(n) of the S3 Text. When ``atoms`` is given,
    only those atoms are indexed.
    """
    groups = defaultdict(set)
    for distinction in distinctions:
        for atom in distinction.purview_union:
            if atoms is None or atom in atoms:
                groups[atom].add(distinction)
    return groups


def _cluster_histogram(raw: Mapping[float, int]) -> dict[float, int]:
    """Merge the buckets of ``{value: count}`` whose values are equal up to
    ``config.numerics.precision``.

    The values are sorted, and each maximal run in which every value equals
    its predecessor up to precision (:func:`pyphi.numerics.eq`) becomes one
    bucket. The bucket's key is the smallest value of the run, rounded to
    the configured precision. Because the runs are found on the sorted
    values, the result depends only on the multiset of values, not on the
    order in which they were produced.
    """
    histogram: dict[float, int] = {}
    key = previous = None
    for value in sorted(value for value, count in raw.items() if count):
        if key is None or previous is None or not numerics.eq(previous, value):
            key = numerics.round_to_precision(value)
        histogram[key] = histogram.get(key, 0) + raw[value]
        previous = value
    return histogram


def _scaled_ratio(scaled: tuple[float, int], count: int) -> float:
    """Return ``mantissa × 2**exponent / count`` for a positive integer
    ``count`` of any size, saturating to ``inf`` beyond float64 range.

    The division is carried out on exact integers, so neither the scaled
    value nor the count has to be representable as a float.
    """
    mantissa, exponent = scaled
    numerator = int(math.ldexp(mantissa, 53))
    exponent -= 53
    try:
        if exponent >= 0:
            return (numerator << exponent) / count
        return numerator / (count << -exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


def _scale_by_count(value: float, count: int) -> float:
    """Return ``value × count`` for an integer ``count`` of any size,
    saturating to ``±inf`` beyond float64 range."""
    if not math.isfinite(value):
        return value
    total = combinatorics.ScaledSum()
    total.add([value], coefficients=[count])
    return combinatorics.scaled_to_float(*total.result())


def _maximal_sets(sets):
    """Return the maximal elements of a family of sets under inclusion."""
    distinct = sorted(set(sets), key=len, reverse=True)
    maximal = []
    for candidate in distinct:
        if not any(candidate < kept for kept in maximal):
            maximal.append(candidate)
    return maximal


def maximal_relations(distinctions, atoms=None):
    """Return the relations maximal under set inclusion of their relata.

    These are the facets of the relation complex: the relations (degree ≥ 2) form a
    downward-closed family, so every relation's relata are a subset of some maximal
    relation's. A set of distinctions is a relation exactly when it is contained in some
    Z(n) — the distinctions whose purview-union contains the state-tagged unit n [1]_ —
    and each Z(n) is itself a relation, so the maximal relations are the
    inclusion-maximal elements of {Z(n)}. No relations are enumerated; cost is quadratic
    in the number of atoms. Self-relations are excluded: the family is not
    downward-closed into degree 1 (a self-relation's overlap is the congruent
    intersection of one distinction's cause and effect purviews, which can be empty even
    when the distinction relates strongly to others). For φ_r-ranked relations see
    :meth:`Relations.strongest`.

    Parameters
    ----------
    distinctions : Iterable
        The distinctions generating the relation complex.
    atoms : collection, optional
        If given, only relations whose overlap contains one of these atoms
        are considered. If None, all atoms count.

    Returns
    -------
    ConcreteRelations
        The maximal relations, as lazy :class:`Relation` objects.

    References
    ----------
    .. [1] Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023).
       Integrated information theory (IIT) 4.0. PLoS Computational Biology
       19(10): e1011465, S3 Text.
    """
    groups = _atom_groups(distinctions, atoms)
    candidates = [frozenset(group) for group in groups.values() if len(group) >= 2]
    return ConcreteRelations(Relation(group) for group in _maximal_sets(candidates))


def maximal_faces(distinctions, atoms=None):
    """Return the relation faces maximal under set inclusion of their
    relata (causes/effects), across all relations of degree ≥ 2.

    The face at atom n is M(n), the causes and effects whose purview
    contains n; every face of every relation of degree ≥ 2 is contained in
    some M(n), and M(n) is itself a face of the relation Z(n) (the
    distinctions whose purview-union contains n [1]_), so the maximal faces
    are the inclusion-maximal elements of {M(n)} over the atoms that two or
    more distinctions share. Each face carries the φ_r of the relation it is
    a face of. A maximal face's parent relation need not be a maximal
    relation, so the maximal faces are not obtainable from
    :func:`maximal_relations`. Faces of self-relations are excluded, as
    self-relations are from :func:`maximal_relations`: the face of a
    self-relation (a distinction's cause paired with its own effect) is not
    returned even when no face of a higher-degree relation contains it.

    Parameters
    ----------
    distinctions : Iterable
        The distinctions generating the relation complex.
    atoms : collection, optional
        If given, only faces whose overlap contains one of these atoms are
        considered. If None, all atoms count.

    Returns
    -------
    frozenset[RelationFace]
        The maximal faces.

    References
    ----------
    .. [1] Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023).
       Integrated information theory (IIT) 4.0. PLoS Computational Biology
       19(10): e1011465, S3 Text.
    """
    groups = _atom_groups(distinctions, atoms)
    candidates = {}
    for atom, group in groups.items():
        if len(group) < 2:
            continue
        sides = frozenset(
            side
            for distinction in group
            for side in (distinction.cause, distinction.effect)
            if atom in side.purview_units
        )
        candidates.setdefault(sides, frozenset(group))
    return frozenset(
        RelationFace(sides, phi=Relation(candidates[sides]).phi)
        for sides in _maximal_sets(candidates)
    )


def relations_table(relations: Relations) -> Table | None:
    """Capped display table of relations (relata, ``φ_r``, degree).

    Returns ``None`` for relation sets that are not row-enumerable (e.g.
    :class:`AnalyticalRelations`). The cap
    (``config.infrastructure.repr_max_table_rows``) bounds how many rows are
    materialized, so a huge relation set is not fully realized to display.
    """
    try:
        iter(relations)  # pyright: ignore[reportArgumentType, reportCallIssue]  # any object is accepted; the TypeError is caught below
    except TypeError:
        return None
    return capped_table(
        ("Relata (mechanisms)", "φ_r", "Degree"),
        relations,  # pyright: ignore[reportArgumentType]  # iterability guarded above
        lambda r: (", ".join(r.labeled_mechanisms), r.phi, len(r)),
        total=relations.num_relations(),
    )


class Relations(Displayable, ToPandasMixin, Serializable):
    """A set of relations among distinctions."""

    def __init__(self, *args, **kwargs):
        self._num_relations_cached = None
        self._sum_phi_cached = None
        self._sum_phi_scaled_cached = None
        self._apportioned_sum_phi_cached = None

    def _to_pandas(self):
        rows = [
            r._pandas_record()
            for r in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
        ]
        return records_to_frame(rows, columns=["relata", "phi", "degree", "purview"])

    def sum_phi(self):
        if self._sum_phi_cached is None:
            self._sum_phi_cached = self._sum_phi()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._sum_phi_cached

    def sum_phi_scaled(self) -> tuple[float, int]:
        """Return Σφ_r as a mantissa and a base-2 exponent.

        Σφ_r grows doubly exponentially with the number of units and leaves
        float64 range near a thousand distinctions on one unit-state, where
        :meth:`sum_phi` saturates to ``inf``. The scaled form has no such
        limit.

        Returns
        -------
        tuple[float, int]
            ``(mantissa, exponent)`` with Σφ_r = ``mantissa × 2**exponent``
            and ``0.5 ≤ mantissa < 1``, or ``(0.0, 0)`` when Σφ_r is zero.

        Notes
        -----
        The mantissa is the exact sum rounded once to 53 bits (see
        :class:`pyphi.combinatorics.ScaledSum`), so the pair is within half a
        unit in the last place of Σφ_r at any magnitude, and
        ``math.ldexp(mantissa, exponent)`` equals :meth:`sum_phi` whenever
        that is finite. To compare two scaled sums, compare the exponents
        exactly and the mantissas up to precision; two sums that differ by
        less than one part in 2⁵³ are equal in this form, as they are in any
        float.
        """
        if self._sum_phi_scaled_cached is None:
            self._sum_phi_scaled_cached = self._sum_phi_scaled()
        return self._sum_phi_scaled_cached

    def log2_sum_phi(self) -> float:
        """Return log₂ Σφ_r, or ``-inf`` when there are no relations.

        Derived from :meth:`sum_phi_scaled`, so it is finite at any size.
        The absolute resolution of a float logarithm falls as it grows
        (about 2.3 × 10⁻¹⁰ at log₂ Σφ_r ≈ 2²¹); the scaled pair keeps full
        relative precision and is the better form for comparisons.
        """
        return combinatorics.scaled_log2(*self.sum_phi_scaled())

    def _sum_phi_scaled(self) -> tuple[float, int]:
        total = combinatorics.ScaledSum()
        total.add([float(relation.phi) for relation in self])  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
        return total.result()

    def _sum_phi_moment_scaled(self, k: int) -> tuple[float, int]:
        total = combinatorics.ScaledSum()
        total.add([float(relation.phi) ** k for relation in self])  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
        return total.result()

    def apportioned_sum_phi(self):
        if self._apportioned_sum_phi_cached is None:
            self._apportioned_sum_phi_cached = self._apportioned_sum_phi()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._apportioned_sum_phi_cached

    def num_relations(self):
        if self._num_relations_cached is None:
            self._num_relations_cached = self._num_relations()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._num_relations_cached

    def sum_phi_moment(self, k: int = 2) -> float:
        """Return Σφ_r^k over all relations, including self-relations."""
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError(f"moment order must be a positive integer: {k}")
        power = int(k)
        return math.fsum(float(relation.phi) ** power for relation in self)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def phi_mean_std(self) -> tuple[float, float]:
        """Return the population mean and standard deviation of φ_r.

        Derived from the count, Σφ_r, and Σφ_r², so it is exact on any
        backend that answers those queries without enumeration. The two
        sums are divided by the count in scaled form (see
        :meth:`sum_phi_scaled`), so the result is finite even when the sums
        and the count are beyond float64 range.

        Raises
        ------
        ValueError
            If there are no relations.
        """
        n = self.num_relations()
        if n == 0:
            raise ValueError("no relations to summarize")
        mean = _scaled_ratio(self.sum_phi_scaled(), n)
        variance = _scaled_ratio(self._sum_phi_moment_scaled(2), n) - mean**2
        return mean, math.sqrt(max(variance, 0.0))

    def num_relations_of_degree(self, degree: int) -> int:
        """Return the number of relations with exactly ``degree`` relata.

        Degree 1 counts the self-relations.
        """
        return sum(1 for relation in self if len(relation) == degree)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over relations with exactly ``degree`` relata."""
        return math.fsum(
            float(relation.phi)
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            if len(relation) == degree
        )

    def degree_spectrum(self) -> dict[int, tuple[int, float]]:
        """Return ``{degree: (count, Σφ_r)}`` over all relations.

        Degrees with no relations are omitted. The counts sum to
        ``num_relations()`` and the φ sums to ``sum_phi()``.
        """
        counts: Counter[int] = Counter()
        sums: defaultdict[int, list[float]] = defaultdict(list)
        for relation in self:  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            counts[len(relation)] += 1
            sums[len(relation)].append(float(relation.phi))
        return {
            degree: (counts[degree], math.fsum(sums[degree]))
            for degree in sorted(counts)
        }

    def sum_phi_by_distinction(self, distinctions=None) -> tuple[float, ...]:
        """Return each distinction's incident Σφ_r, aligned to ``distinctions``.

        A distinction's incident Σφ_r is the sum of φ_r over every relation
        that contains it, including its self-relation. The result is a tuple
        parallel to ``distinctions``; a distinction that no relation reaches
        contributes ``0.0``. Concrete relations do not record the
        distinctions no relation reaches, so ``distinctions`` is required
        for them; :class:`AnalyticalRelations` defaults to its own.
        """
        if distinctions is None:
            raise TypeError(
                "pass the structure's distinctions: concrete relations do not "
                "record the distinctions that no relation reaches"
            )
        keys = tuple(tuple(d.mechanism) for d in distinctions)
        if not keys:
            return ()
        buckets = {key: [] for key in keys}
        for relation in self:  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            value = float(relation.phi)
            for d in relation:
                if (bucket := buckets.get(d.mechanism)) is not None:
                    bucket.append(value)
        totals = {}
        for key, values in buckets.items():
            try:
                totals[key] = math.fsum(values)
            except OverflowError:
                # The strengths are nonnegative, so overflow is final.
                totals[key] = math.inf
        return tuple(totals[key] for key in keys)

    def _share_totals(self, keys):
        """Return each seed's unrounded contribution and their common divisor."""
        raise NotImplementedError

    def _shares_by_distinction(self, keys):
        """Round each seed's share after summing all incident relations."""
        totals, divisor = self._share_totals(keys)
        return {
            key: combinatorics._rounded_total(value, divisor)
            for key, value in totals.items()
        }

    def _sum_shares(self, keys):
        """Sum the shares of a group of seeds before rounding to a float."""
        totals, divisor = self._share_totals(keys)
        return combinatorics._rounded_total(sum(totals.values()), divisor)

    def max_phi(self) -> float:
        """Return the maximum φ_r over all relations, or ``0.0`` if empty."""
        # numerics: exact — the reported maximum, not a tolerant selection.
        return max(
            (float(relation.phi) for relation in self),  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            default=0.0,
        )

    def phi_histogram(self) -> dict[float, int]:
        """Return ``{φ_r: count}`` over all relations.

        Values of φ_r that are equal up to ``config.numerics.precision``
        share a bucket: the values are sorted and each run of values equal
        to their neighbour (:func:`pyphi.numerics.eq`) is merged, so
        mathematically equal values that differ by float noise are counted
        together wherever they fall. Each key is the smallest φ_r of its
        bucket, rounded to the configured precision. Counts sum to
        ``num_relations()``. Every backend buckets the same multiset of φ_r
        values by this rule, so their histograms are identical.
        """
        return _cluster_histogram(self._raw_phi_histogram())

    def _raw_phi_histogram(self) -> Counter[float]:
        """Return ``{φ_r: count}`` keyed by the exact float values of φ_r."""
        return Counter(
            float(relation.phi)
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
        )

    def num_faces(self) -> int:
        """Return the total number of faces across all relations."""
        return sum(relation.num_faces for relation in self)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def binding_matrix(self) -> pd.DataFrame:
        """Return the atom-pair binding matrix of the relational structure.

        Entry ``(a, b)`` is the total minimum density (``φ_r / |O|``) of the
        non-self relations whose congruent overlap contains both atoms — the
        strength with which the two unit-states are jointly bound by
        relations. The diagonal decomposes the apportioned relation strength
        per atom. Index and columns are the atoms (state-tagged units)
        incident to at least one non-self relation, sorted. Self-relations
        are excluded: the matrix measures binding between distinctions.
        """
        weights: defaultdict[tuple, float] = defaultdict(float)
        atoms = set()
        for relation in self:  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            if relation.is_self_relation:
                continue
            purview = sorted(relation.purview)
            atoms.update(purview)
            weight = float(relation.phi) / len(purview)
            for idx, a in enumerate(purview):
                weights[a, a] += weight
                for b in purview[idx + 1 :]:
                    weights[a, b] += weight
        ordered = sorted(atoms)
        pos = {atom: i for i, atom in enumerate(ordered)}
        arr = np.zeros((len(ordered), len(ordered)), dtype=np.float64)
        for (a, b), weight in weights.items():
            i, j = pos[a], pos[b]
            arr[i, j] = weight
            arr[j, i] = weight
        import pandas as pd

        return pd.DataFrame(arr, index=pd.Index(ordered), columns=pd.Index(ordered))

    def strongest(
        self,
        k: int | None = None,
        min_phi: float | None = None,
        max_degree: int | None = None,
    ) -> Iterator[Relation]:
        """Yield relations in descending φ_r order.

        Ties in φ_r yield in an unspecified but deterministic order.

        Parameters
        ----------
        k : int, optional
            Yield at most this many relations. If None, yield all.
        min_phi : float, optional
            Stop once φ_r falls below this threshold (compared tolerantly
            at the configured precision).
        max_degree : int, optional
            Skip relations with more than this many relata.
        """
        if k is not None and k <= 0:
            return
        # Descending sort for a stream; the min_phi threshold below is tolerant.
        # numerics: exact — total order for streaming, not a tolerant selection.
        candidates = sorted(self, key=lambda r: float(r.phi), reverse=True)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue, reportCallIssue]  # iterable in subclasses
        yielded = 0
        for relation in candidates:
            if min_phi is not None:
                phi = float(relation.phi)
                if not (phi > min_phi or numerics.eq(phi, min_phi)):
                    return
            if max_degree is not None and len(relation) > max_degree:
                continue
            yield relation
            yielded += 1
            if k is not None and yielded >= k:
                return

    def materialize(
        self, max_degree: int | None = None, min_phi: float | None = None
    ) -> ConcreteRelations:
        """Return the relations as an explicit :class:`ConcreteRelations`.

        Enumerates relation objects from a backend that otherwise answers
        queries in closed form. ``max_degree`` and ``min_phi`` (tolerant ``≥``)
        bound what is materialized.
        """
        return ConcreteRelations(
            relation
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            if _passes(relation, max_degree, min_phi)
        )

    def _facet_context(self) -> tuple[Iterable, frozenset | None]:
        """Return ``(distinctions, atoms)`` generating this set's maximal
        relations and faces: the participating distinctions and the atom
        filter (None means all atoms).

        For a set that holds its relations, the atoms are those whose full
        group Z(n) — the participating distinctions whose purview-union
        contains the atom — is itself a member of the set.
        """
        members = frozenset(self)  # pyright: ignore[reportArgumentType]  # iterable in subclasses
        distinctions = {d for relation in members for d in relation}
        atoms = frozenset(
            atom
            for atom, group in _atom_groups(distinctions).items()
            if len(group) >= 2 and Relation(group) in members
        )
        return (distinctions, atoms)

    def maximal_relations(self) -> ConcreteRelations:
        """Return the relations maximal under set inclusion of their relata.

        Every relation's relata are a subset of some maximal relation's.
        Degree ≥ 2 only; self-relations are excluded. No relations are
        enumerated: the candidates are the groups Z(n) of
        :func:`maximal_relations`, restricted to those that are members of
        this set. For a complete relation set these are the facets of the
        relation complex, and for a Φ-fold they are the maximal relations
        among those that contain a seed, whichever backend holds the fold.
        On a set filtered by degree or φ_r (for example by
        :meth:`materialize` with bounds), a relation is returned only if it
        is the full group Z(n) of an atom; other members that happen to be
        maximal within the filtered set are not. For φ_r-ranked relations
        see :meth:`strongest`.
        """
        distinctions, atoms = self._facet_context()
        return maximal_relations(distinctions, atoms=atoms)

    def maximal_faces(self) -> frozenset:
        """Return the relation faces maximal under set inclusion of their
        relata (causes/effects), across the relations of degree ≥ 2; see
        :func:`maximal_faces`.

        Faces of self-relations are excluded. The candidates are restricted
        to the same relations as in :meth:`maximal_relations`, so on a
        Φ-fold every returned face belongs to a relation that contains a
        seed."""
        distinctions, atoms = self._facet_context()
        return maximal_faces(distinctions, atoms=atoms)

    def maximal_relations_by_distinction(self, distinctions) -> tuple:
        """Return, for each distinction, the maximal relations containing it.

        Parallel to ``distinctions``; a distinction contained in no maximal
        relation (an isolated distinction) gets an empty tuple. Within each
        tuple, facets are ordered by their sorted mechanism tuples.
        """
        facets = sorted(
            self.maximal_relations(),
            key=lambda r: tuple(sorted(tuple(d.mechanism) for d in r)),
        )
        return tuple(
            tuple(facet for facet in facets if distinction in facet)
            for distinction in distinctions
        )

    def sample(self, n: int, *, seed: int) -> RelationSample:
        """Draw a coverage-weighted sample of relations.

        Implemented on backends that hold the distinction set; see
        :meth:`AnalyticalRelations.sample`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support sampling; use AnalyticalRelations"
        )

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        num_r = self.num_relations()
        sum_phi_r = self.sum_phi()
        table = relations_table(self)
        relations_section = (
            (Section(label="Relations", body=(table,)),) if table is not None else ()
        )
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("Relations", num_r),
                        Row("Σφ_r", sum_phi_r),
                    ),
                ),
                *relations_section,
            ),
            compact=f"{cls}({num_r} relations, Σφ_r={format_value(sum_phi_r)})",
        )


class NullRelations(Relations):
    """An empty set of relations, for a cause-effect structure computed under
    a version of IIT that does not define relations (IIT 3.0).
    """

    def __init__(self, *args, **kwargs):
        super().__init__()

    def __iter__(self):
        return iter(())

    def _sum_phi(self):
        return 0

    def _apportioned_sum_phi(self):
        return 0

    def _num_relations(self):
        return 0

    def _share_totals(self, keys):
        return dict.fromkeys(keys, 0), 1

    def __len__(self):
        return 0

    @property
    def self_relations(self) -> tuple:
        """Empty tuple: IIT 3.0 defines no relations."""
        return ()

    # NullRelations carries no state (it is always empty), so all instances
    # are interchangeable: value equality, constant hash.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NullRelations):
            return NotImplemented
        return True

    def __hash__(self) -> int:
        return hash("pyphi.relations.NullRelations")


class ConcreteRelations(frozenset, Relations):
    # ``math.fsum`` returns the exact sum rounded once, so the totals do not
    # depend on the iteration order of the set.
    def _sum_phi(self):
        return math.fsum(float(relation.phi) for relation in self)

    def _degree_denominator(self):
        return math.lcm(*{len(r) for r in self})

    def _apportioned_terms(self, divisor):
        """Yield each stored relation and its exact share in common units."""
        # A degree filter may leave gaps. Many relations still have the
        # same minimum density and overlap, so reuse converted strengths.
        weights = {}
        for relation in self:
            phi = float(relation.phi)
            units = weights.get(phi)
            if units is None:
                units = weights[phi] = combinatorics._density_units(phi)
            yield relation, units * (divisor // len(relation))

    def _apportioned_sum_phi(self):
        divisor = self._degree_denominator()
        total = sum(value for _, value in self._apportioned_terms(divisor))
        return combinatorics._rounded_total(total, divisor)

    def _share_totals(self, keys):
        totals = dict.fromkeys(keys, 0)
        divisor = self._degree_denominator()
        for relation, value in self._apportioned_terms(divisor):
            for d in relation:
                key = d.mechanism
                if key in totals:
                    totals[key] += value
        return totals, divisor

    def _num_relations(self):
        return len(self)

    @property
    def self_relations(self) -> tuple:
        """Tuple of degree-1 (self) relations in this set, ordered by mechanism."""
        return tuple(
            sorted(
                (relation for relation in self if len(relation) == 1),
                key=lambda r: tuple(next(iter(r)).mechanism),
            )
        )

    def filter(self, predicate) -> ConcreteRelations:
        """Return relations satisfying ``predicate``."""
        return self.__class__(relation for relation in self if predicate(relation))

    # frozenset.__repr__ and __str__ take priority over Displayable in the MRO;
    # delegate explicitly so the unified display card is used instead.
    def __repr__(self) -> str:
        return Displayable.__repr__(self)

    __str__ = __repr__

    def _repr_html_(self) -> str:
        return Displayable._repr_html_(self)


class RelationSample:
    """An i.i.d., coverage-weighted sample of non-self relations.

    Relations are drawn with probability proportional to the size of their
    congruent overlap ``|O(S)|`` — the number of atoms covering them — which
    is known exactly per sample, so any sum over non-self relations is
    estimable without bias by Horvitz-Thompson reweighting (the union-of-sets
    sampling scheme of Karp & Luby (1983)). Self-relations are never sampled:
    there are at most ``|D|`` of them, and their exact totals are carried on
    the sample so the convenience estimators cover all relations.

    Attributes
    ----------
    relations : tuple[Relation, ...]
        The sampled relations, drawn with replacement.
    normalization : int
        The exact coverage-weighted total ``Σ_S |O(S)|`` over all non-self
        relations.
    seed : int
        The seed of the isolated random generator that produced the sample.
    num_self_relations : int
        The exact number of self-relations in the structure.
    sum_phi_self_relations : float
        The exact Σφ_r over the self-relations.
    """

    def __init__(
        self,
        relations,
        normalization,
        seed,
        num_self_relations,
        sum_phi_self_relations,
    ):
        self.relations = tuple(relations)
        self.normalization = normalization
        self.seed = seed
        self.num_self_relations = num_self_relations
        self.sum_phi_self_relations = sum_phi_self_relations

    def __len__(self):
        return len(self.relations)

    def __iter__(self):
        return iter(self.relations)

    def __repr__(self):
        return (
            f"{type(self).__name__}(n={len(self.relations)}, "
            f"normalization={self.normalization}, seed={self.seed})"
        )

    def estimate(self, f) -> tuple[float, float]:
        """Return an unbiased estimate and standard error of ``Σ f(S)`` over
        all non-self relations.

        Parameters
        ----------
        f : Callable[[Relation], float]
            The per-relation summand.
        """
        if not self.relations:
            return 0.0, 0.0
        # Each draw estimates the total as ``normalization × f(S) / |O(S)|``.
        # The normalization is an integer of any size, so it multiplies the
        # mean and the spread of the ratios last, saturating to ``inf`` only
        # if the estimate itself is beyond float64 range.
        ratios = [
            float(f(relation)) / len(relation.purview) for relation in self.relations
        ]
        mean = _scale_by_count(math.fsum(ratios) / len(ratios), self.normalization)
        stderr = (
            _scale_by_count(
                statistics.stdev(ratios) / math.sqrt(len(ratios)), self.normalization
            )
            if len(ratios) > 1
            else float("nan")
        )
        return mean, stderr

    def num_relations(self) -> tuple[float, float]:
        """Return an estimate and standard error of the total relation
        count, including the exact self-relation count."""
        estimate, stderr = self.estimate(lambda _: 1.0)
        return estimate + self.num_self_relations, stderr

    def sum_phi(self) -> tuple[float, float]:
        """Return an estimate and standard error of Σφ_r over all
        relations, including the exact self-relation total."""
        estimate, stderr = self.estimate(lambda relation: float(relation.phi))
        return estimate + self.sum_phi_self_relations, stderr


def _encode_distinction_bitmasks(
    distinctions: list,
) -> tuple[list[int], list[float]]:
    """Encode each distinction's purview-union as an integer bitmask and density."""
    atom_bits: dict[Any, int] = {}
    masks: list[int] = []
    densities: list[float] = []
    for d in distinctions:
        mask = 0
        for atom in d.purview_union:
            bit = atom_bits.get(atom)
            if bit is None:
                bit = 1 << len(atom_bits)
                atom_bits[atom] = bit
            mask |= bit
        masks.append(mask)
        densities.append(float(d.phi) / len(d.purview_union))
    return masks, densities


def _max_phi_from_bitmasks(
    masks: list[int],
    densities: list[float],
    self_relations: Iterable[Relation],
    *,
    seed_prefix: int | None = None,
) -> float:
    """Return the maximum φ_r over self-relations and degree-2 pairs via bitmasks."""
    # numerics: exact — seeds a running max; callers compare tolerantly.
    best = max((float(relation.phi) for relation in self_relations), default=0.0)
    n = len(masks)
    i_limit = n if seed_prefix is None else seed_prefix
    for i in range(i_limit):
        mi = masks[i]
        di = densities[i]
        for j in range(i + 1, n):
            overlap = mi & masks[j]
            if overlap:
                dj = densities[j]
                phi = overlap.bit_count() * (di if di < dj else dj)
                # numerics: exact — running max; callers compare tolerantly.
                best = max(best, phi)
    return best


def _strongest_from_bitmasks(
    ds: list,
    masks: list[int],
    densities: list[float],
    self_relations: Iterable[Relation],
    *,
    seed_prefix: int | None = None,
    k: int | None = None,
    min_phi: float | None = None,
    max_degree: int | None = None,
) -> Iterator[Relation]:
    """Yield relations in descending φ_r order using incremental bitmask overlaps.

    When ``seed_prefix`` is set, ``ds[:seed_prefix]`` holds the seed
    distinctions and the heap explores only combinations containing at least
    one index ``< seed_prefix``, never touching non-incident relations.
    """
    if k is not None and k <= 0:
        return
    if max_degree is not None and max_degree < 1:
        return

    heap: list = []
    counter = itertools.count()

    def push(phi: float, payload: Any) -> None:
        # numerics: exact — heap ordering is a total order over floats;
        # the min_phi threshold at yield time is tolerant.
        heapq.heappush(heap, (-phi, next(counter), payload))

    for relation in self_relations:
        push(float(relation.phi), relation)

    n = len(ds)
    if max_degree is None or max_degree >= 2:
        i_limit = n if seed_prefix is None else seed_prefix
        for i in range(i_limit):
            mi = masks[i]
            di = densities[i]
            for j in range(i + 1, n):
                overlap = mi & masks[j]
                if overlap:
                    dj = densities[j]
                    min_d = di if di < dj else dj
                    push(overlap.bit_count() * min_d, ((i, j), overlap, min_d))

    yielded = 0
    while heap:
        negative_phi, _, payload = heapq.heappop(heap)
        phi = -negative_phi
        if min_phi is not None and not (phi > min_phi or numerics.eq(phi, min_phi)):
            return
        if isinstance(payload, Relation):
            relation = payload
        else:
            indices, overlap, min_d = payload
            relation = Relation(ds[i] for i in indices)
            if max_degree is None or len(indices) < max_degree:
                for nxt in range(indices[-1] + 1, n):
                    new_overlap = overlap & masks[nxt]
                    if new_overlap:
                        d_nxt = densities[nxt]
                        new_min = d_nxt if d_nxt < min_d else min_d
                        push(
                            new_overlap.bit_count() * new_min,
                            ((*indices, nxt), new_overlap, new_min),
                        )
        yield relation
        yielded += 1
        if k is not None and yielded >= k:
            return


class AnalyticalRelations(Relations):
    """A closed-form summary of the relations among a set of distinctions.

    Every query (``sum_phi``, ``num_relations``, degree spectra, ...) is a
    pure function of ``distinctions``, so two instances are equal exactly
    when their ``distinctions`` are equal — regardless of whether either was
    freshly computed, deserialized, or produced by a separate call. A
    :class:`ConcreteRelations` built from the same distinctions is never
    equal to one: the two are distinct representations, and comparing them
    would require materializing one into the other's form.

    Notes
    -----
    Write U_d for the union of the cause and effect purviews of a
    distinction d, as a set of atoms (units tagged with their specified
    states), q_d for its density (φ_d divided by the size of U_d), and Z(n)
    for the distinctions whose U_d contains the atom n. A set of two or
    more distinctions is a relation exactly when some Z(n) contains it,
    with φ_r equal to the number of such atoms times the smallest density
    in the set, so Σφ_r over the relations of degree ≥ 2 is, per atom, a
    sum of subset minima over the densities of Z(n) [1]_. Ranking those
    densities as v₁ ≤ … ≤ v_m, the subsets whose minimum is at rank i
    number ``2**(m − i) − 1``, which gives ::

        Σ_r φ_r = Σ_n Σ_{i < m_n} v_i · (2**(m_n − i) − 1) + Σ_d σ_d

    where σ_d is the φ_r of the self-relation of d. Every term is
    non-negative. The sums restricted to the relations that contain one of
    a set of seed distinctions (:class:`AnalyticalFoldRelations`) or one
    given distinction (:meth:`sum_phi_by_distinction`) have non-negative
    closed-form coefficients of the same kind, derived in
    :func:`pyphi.combinatorics.accumulate_minimum_among_subsets` and its
    companions; no sum is obtained by subtracting one total from another.
    All of them are accumulated exactly and rounded once
    (:class:`pyphi.combinatorics.ScaledSum`), and a result beyond float64
    range is returned as ``inf``.

    References
    ----------
    .. [1] Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023).
       Integrated information theory (IIT) 4.0. PLoS Computational Biology
       19(10): e1011465, S3 Text.
    """

    #: Mechanisms of the seed distinctions to which every sum is restricted
    #: (the relations that contain at least one of them), or None for the
    #: sums over all relations.
    _seed_mechanisms: frozenset | None = None

    def __init__(self, distinctions):
        self.distinctions = distinctions
        super().__init__()

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.distinctions == other.distinctions

    def __hash__(self) -> int:
        return hash((type(self), self.distinctions))

    def _not_enumerable(self, verb: str) -> NoReturn:
        raise TypeError(
            f"AnalyticalRelations is a closed-form summary and cannot be {verb}: "
            "it does not enumerate the relation set. Use .strongest(k) for the "
            "top-k relations by φ_r, .materialize() to enumerate all of them "
            "(may be expensive on large structures), or set "
            "pyphi.config.relation_computation = 'CONCRETE' to compute "
            "the full concrete relation set."
        )

    def __iter__(self) -> NoReturn:
        self._not_enumerable("iterated")

    def __getitem__(self, index: object) -> NoReturn:
        self._not_enumerable("indexed")

    @cached_property
    def self_relations(self):
        return tuple(_self_relations(self.distinctions))

    @cached_property
    def _atom_index(self):
        """Map each atom (a state-tagged unit) to the distinctions whose
        purview-union contains it.

        This incidence, together with each distinction's φ density, generates
        the entire relational structure (Albantakis et al. 2023, S3 Text);
        every closed-form query below is computed from it. Groups are
        deterministically ordered by mechanism.
        """
        index = {}
        for purview, group in self.distinctions.purview_inclusion(max_order=1):
            (atom,) = purview
            index[atom] = tuple(sorted(group, key=lambda d: tuple(d.mechanism)))
        return index

    @staticmethod
    def _density(distinction) -> float:
        """The distinction's φ per unique purview unit."""
        return float(distinction.phi) / len(distinction.purview_union)

    def _group_values(self, group, power: int = 1) -> tuple[list, list | None]:
        """Return the ``power``-th powers of the densities of ``group`` and
        the flags marking its seed distinctions (None when the sums run
        over all relations)."""
        group = tuple(group)
        values = [self._density(distinction) ** power for distinction in group]
        if self._seed_mechanisms is None:
            return values, None
        return values, [
            tuple(distinction.mechanism) in self._seed_mechanisms
            for distinction in group
        ]

    def _facet_context(self) -> tuple[Iterable, frozenset | None]:
        return (self.distinctions, None)

    def sample(self, n: int, *, seed: int) -> RelationSample:
        """Draw ``n`` non-self relations, coverage-weighted, i.i.d.

        Sampling walks the atom incidence: an atom is drawn with probability
        proportional to the number of relations inside its distinction
        group (``2**m − m − 1`` for a group of ``m``), then a subset of size
        ≥ 2 of that group is drawn uniformly. The resulting relation is
        drawn with probability proportional to its overlap size ``|O(S)|``,
        which is known per sample, so the returned
        :class:`RelationSample` yields unbiased estimates with standard
        errors for any per-relation sum. No burn-in; exact normalization.
        The atom is drawn in integer arithmetic (a uniform integer below the
        total weight, located among the cumulative weights), so the draw is
        exact for weights of any size.

        Parameters
        ----------
        n : int
            The number of draws (with replacement). Must be a nonnegative integer.
        seed : int
            Seed for the isolated random generator. Required.
        """
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
            raise ValueError(f"n must be a nonnegative integer; got {n!r}")
        draws = int(n)
        rng = random.Random(seed)
        index = self._atom_index
        atoms = sorted(index)
        weights = [2 ** len(index[a]) - len(index[a]) - 1 for a in atoms]
        cumulative = list(itertools.accumulate(weights))
        normalization = cumulative[-1] if cumulative else 0
        sampled = []
        if normalization > 0:
            for _ in range(draws):
                draw = rng.randrange(normalization)
                atom = atoms[bisect.bisect_right(cumulative, draw)]
                group = index[atom]
                while True:
                    mask = rng.getrandbits(len(group))
                    if mask.bit_count() >= 2:
                        break
                sampled.append(
                    Relation(
                        distinction
                        for i, distinction in enumerate(group)
                        if mask >> i & 1
                    )
                )
        return RelationSample(
            relations=sampled,
            normalization=normalization,
            seed=seed,
            num_self_relations=len(self.self_relations),
            sum_phi_self_relations=math.fsum(
                float(relation.phi) for relation in self.self_relations
            ),
        )

    def sum_phi_moment(self, k: int = 2) -> float:
        """Return Σφ_r^k over all relations, in closed form.

        Since ``φ_r = |O(S)| · min q`` and ``|O(S)|^k`` counts the ordered
        k-tuples of atoms covering ``S``, the k-th moment decomposes over
        atom k-tuples, each contributing a sum-of-minimum of ``q^k`` over the
        distinctions shared by the tuple. Cost is ``O(N^k)`` inner sums for
        ``N`` atoms.
        """
        return combinatorics.scaled_to_float(*self._sum_phi_moment_scaled(k))

    def _sum_phi_moment_scaled(self, k: int) -> tuple[float, int]:
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError(f"moment order must be a positive integer: {k}")
        power = int(k)
        index = self._atom_index
        atoms = sorted(index)
        total = combinatorics.ScaledSum()
        if power == 1:
            for group in index.values():
                if len(group) >= 2:
                    combinatorics.accumulate_minimum_among_subsets(
                        total, *self._group_values(group, power=1)
                    )
        elif power == 2:
            atom_sets = [set(index[a]) for a in atoms]
            m = len(atoms)
            for i in range(m):
                gi = index[atoms[i]]
                if len(gi) < 2:
                    continue
                combinatorics.accumulate_minimum_among_subsets(
                    total, *self._group_values(gi, power=2)
                )
                si = atom_sets[i]
                for j in range(i + 1, m):
                    group = [d for d in index[atoms[j]] if d in si]
                    if len(group) >= 2:
                        combinatorics.accumulate_minimum_among_subsets(
                            total, *self._group_values(group, power=2), multiplicity=2
                        )
        else:
            atom_sets = [set(index[a]) for a in atoms]
            fact_k = math.factorial(power)
            for combo in itertools.combinations_with_replacement(
                range(len(atoms)), power
            ):
                counts = Counter(combo)
                distinct = tuple(counts)
                group_set = set(atom_sets[distinct[0]])
                for idx in distinct[1:]:
                    group_set &= atom_sets[idx]
                    if len(group_set) < 2:
                        break
                if len(group_set) >= 2:
                    mult = fact_k // math.prod(
                        math.factorial(c) for c in counts.values()
                    )
                    combinatorics.accumulate_minimum_among_subsets(
                        total,
                        *self._group_values(list(group_set), power=power),
                        multiplicity=mult,
                    )
        total.add([float(relation.phi) ** power for relation in self.self_relations])
        return total.result()

    def _relation_counts_by_degree(self) -> dict[int, int]:
        """Return ``{degree: count}`` in one inclusion-exclusion pass."""
        counts: dict[int, int] = {}
        if self.self_relations:
            counts[1] = len(self.self_relations)
        inclusions = [
            (len(purview), len(group))
            for purview, group in self.distinctions.purview_inclusion(max_order=None)
        ]
        max_degree = max((g_len for _, g_len in inclusions), default=0)
        for degree in range(2, max_degree + 1):
            count = 0
            for p_len, g_len in inclusions:
                if g_len >= degree:
                    term = math.comb(g_len, degree)
                    count += term if (p_len & 1) else -term
            if count:
                counts[degree] = count
        return counts

    def num_relations_of_degree(self, degree: int) -> int:
        """Return the number of relations with exactly ``degree`` relata,
        by inclusion-exclusion over shared purview subsets."""
        if degree < 1:
            return 0
        if degree == 1:
            return len(self.self_relations)
        count = 0
        for purview, group in self.distinctions.purview_inclusion(max_order=None):
            count += (-1) ** (len(purview) - 1) * math.comb(len(group), degree)
        return count

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over relations with exactly ``degree`` relata, as a
        per-atom sorted dot product with binomial coefficients."""
        total = combinatorics.ScaledSum()
        if degree == 1:
            total.add([float(r.phi) for r in self.self_relations])
        elif degree > 1:
            for group in self._atom_index.values():
                values, seeds = self._group_values(group)
                combinatorics.accumulate_minimum_of_size_among_subsets(
                    total, values, degree, seeds
                )
        return combinatorics.scaled_to_float(*total.result())

    def degree_spectrum(self) -> dict[int, tuple[int, float]]:
        """Return ``{degree: (count, Σφ_r)}``, in closed form per degree."""
        counts = self._relation_counts_by_degree()
        if not counts:
            return {}
        spectrum: dict[int, tuple[int, float]] = {}
        if 1 in counts:
            total_1 = combinatorics.ScaledSum()
            total_1.add([float(r.phi) for r in self.self_relations])
            spectrum[1] = (
                counts[1],
                combinatorics.scaled_to_float(*total_1.result()),
            )
        top_degree = max(counts)
        if top_degree >= 2:
            totals = [combinatorics.ScaledSum() for _ in range(top_degree + 1)]
            for group in self._atom_index.values():
                values, seeds = self._group_values(group)
                combinatorics.accumulate_minimum_by_size_among_subsets(
                    totals, values, seeds
                )
            for degree, count in counts.items():
                if degree >= 2:
                    spectrum[degree] = (
                        count,
                        combinatorics.scaled_to_float(*totals[degree].result()),
                    )
        return spectrum

    def _to_pandas(self) -> pd.DataFrame:
        """The degree spectrum as a table: one row per relation degree, with
        the number of relations of that degree and their Σφ_r, in closed
        form. The columns sum to :meth:`num_relations` and :meth:`sum_phi`."""
        rows = [
            {"degree": degree, "num_relations": count, "sum_phi": sum_phi}
            for degree, (count, sum_phi) in self.degree_spectrum().items()
        ]
        return records_to_frame(rows, columns=["degree", "num_relations", "sum_phi"])

    def sum_phi_by_distinction(self, distinctions=None) -> tuple[float, ...]:
        """Return each distinction's incident Σφ_r in closed form.

        A distinction's incident Σφ_r is the sum of φ_r over the relations
        that contain it, including its self-relation. It is computed per
        atom of the distinction's purview union as a sum of subset minima
        over the subsets that contain the distinction
        with non-negative coefficients, so a distinction whose relations
        are few is not obscured by the size of the rest of the structure.
        No relations are enumerated. The result is parallel to
        ``distinctions``, which defaults to the structure's own; a
        distinction that is not in the structure gets ``0.0``.
        """
        if distinctions is None:
            distinctions = self.distinctions
        keys = tuple(tuple(d.mechanism) for d in distinctions)
        if not keys:
            return ()
        totals, divisor = self._distinction_totals(keys, apportioned=False)
        return tuple(combinatorics._rounded_total(totals[key], divisor) for key in keys)

    def _share_totals(self, keys):
        # Every relation containing a seed is incident, even in a fold.
        return self._distinction_totals(keys, apportioned=True)

    def _distinction_totals(self, keys, *, apportioned):
        """Accumulate unrounded integer totals over all atoms and self-relations."""
        totals = dict.fromkeys(keys, 0)
        own = self.distinctions._by_mechanism()
        requested = Counter()
        for key in totals:
            d = own.get(key)
            if d is None:
                continue
            requested.update(d.purview_union)
            if self._seed_mechanisms is None or key in self._seed_mechanisms:
                # A self-relation uses the intersection of the two purviews.
                phi = self._density(d) * len(d.purview_intersection)
                totals[key] = combinatorics._density_units(phi)

        groups = [(self._atom_index[a], count) for a, count in requested.items()]
        denominator = None
        if apportioned:
            denominator = combinatorics._share_denominator(
                max((len(group) for group, _ in groups), default=0)
            )
            for key in totals:
                totals[key] *= denominator
        for group, count in groups:
            if len(group) < 2:
                continue
            values = [self._density(d) for d in group]
            marked = None
            if not apportioned and self._seed_mechanisms is not None:
                marked = [tuple(d.mechanism) in self._seed_mechanisms for d in group]
            contributions = combinatorics._subset_totals(
                values, marked, denominator=denominator
            )
            pending = count
            for i, contribution in contributions:
                key = tuple(group[i].mechanism)
                if key in totals:
                    totals[key] += contribution
                    pending -= 1
                    if pending == 0:
                        break
        return totals, denominator or 1

    def max_phi(self) -> float:
        """Return the maximum φ_r, scanning only pairs and self-relations.

        Notes
        -----
        The maximum over relations of degree ≥ 2 is always attained at
        degree 2: for any relation ``S`` with minimum-density member ``d*``
        and any other member ``d'``, the pair ``{d*, d'}`` has overlap
        containing ``O(S)`` and the same minimum density, so its φ_r is at
        least ``φ_r(S)``. The scan is ``O(D^2)``.
        """
        ds = list(self.distinctions)
        masks, densities = _encode_distinction_bitmasks(ds)
        return _max_phi_from_bitmasks(masks, densities, self.self_relations)

    def strongest(
        self,
        k: int | None = None,
        min_phi: float | None = None,
        max_degree: int | None = None,
    ) -> Iterator[Relation]:
        """Yield relations in descending φ_r order, lazily.

        Best-first search over the subset lattice: φ_r never increases when
        a relatum is added (the overlap shrinks and the minimum density can
        only fall), so seeding a max-heap with all valid pairs and the
        self-relations, and expanding each popped combination by
        larger-index distinctions only, yields relations in exact descending
        order. The first ``K`` yields cost ``O(|D|²)`` seeding plus
        ``O(K·|D|)`` heap pushes, independent of the total relation count.

        Ties in φ_r yield in an unspecified but deterministic order. The
        heap can grow to ``O(yielded · |D|)`` entries when the stream is
        consumed deeply; full enumeration is better served by
        :meth:`materialize`.

        Parameters
        ----------
        k : int, optional
            Yield at most this many relations. If None, yield all.
        min_phi : float, optional
            Stop once φ_r falls below this threshold (compared tolerantly
            at the configured precision). Sound as an early exit because
            the stream is globally descending.
        max_degree : int, optional
            Do not yield or expand relations with more than this many
            relata.
        """
        ds = list(self.distinctions)
        masks, densities = _encode_distinction_bitmasks(ds)
        yield from _strongest_from_bitmasks(
            ds,
            masks,
            densities,
            self.self_relations,
            k=k,
            min_phi=min_phi,
            max_degree=max_degree,
        )

    def materialize(
        self, max_degree: int | None = None, min_phi: float | None = None
    ) -> ConcreteRelations:
        """Enumerate the relations as an explicit
        :class:`ConcreteRelations`.

        The output is exponential in the number of distinctions, so
        ``max_degree`` and ``min_phi`` (tolerant ``≥``) bound it. Self-relations are
        always included (they have degree 1 and
        there are at most ``|D|`` of them).
        """
        return ConcreteRelations(
            relation
            for relation in all_relations(self.distinctions, max_degree=max_degree)
            if _passes(relation, max_degree, min_phi)
        )

    def binding_matrix(self) -> pd.DataFrame:
        """Return the atom-pair binding matrix, in closed form.

        Each entry is one sum-of-minimum over the distinctions shared by the
        atom pair — ``O(A²)`` sorted dot products over the upper triangle for
        ``A`` atoms, mirrored by symmetry, never touching a relation.
        """
        index = self._atom_index
        atoms = sorted(a for a in index if len(index[a]) >= 2)
        m = len(atoms)
        arr = np.zeros((m, m), dtype=np.float64)
        atom_sets = [set(index[a]) for a in atoms]
        for i in range(m):
            gi = index[atoms[i]]
            total = combinatorics.ScaledSum()
            combinatorics.accumulate_minimum_among_subsets(
                total, *self._group_values(gi)
            )
            arr[i, i] = combinatorics.scaled_to_float(*total.result())
            si = atom_sets[i]
            for j in range(i + 1, m):
                group = [d for d in index[atoms[j]] if d in si]
                if len(group) >= 2:
                    total = combinatorics.ScaledSum()
                    combinatorics.accumulate_minimum_among_subsets(
                        total, *self._group_values(group)
                    )
                    val = combinatorics.scaled_to_float(*total.result())
                    arr[i, j] = val
                    arr[j, i] = val
        import pandas as pd

        return pd.DataFrame(arr, index=pd.Index(atoms), columns=pd.Index(atoms))

    def phi_histogram(self) -> dict[float, int]:
        """Return ``{φ_r: count}`` over all relations, in closed form.

        φ_r takes at most ``A × D`` distinct values, for ``A`` purview atoms
        and ``D`` distinctions (overlap size times minimum density). The
        histogram is computed by sweeping the distinct densities from high
        to low: at each one, relations among the distinctions at or above it
        are counted by exact overlap size via Möbius inversion over the
        intersection closure of their purview-unions, and differencing
        consecutive sweeps counts the relations whose minimum density is
        exactly that value. Each count is filed under the float
        ``overlap size × density``, the value :attr:`Relation.phi` takes for
        those relations, and only then are values equal up to precision
        merged (see :meth:`Relations.phi_histogram`). The buckets are
        therefore those of the enumerated relation set.

        Notes
        -----
        The intersection closure is bounded by ``2 ** A`` for ``A`` purview
        atoms but is small for structured systems; if it grows
        pathologically, materialization or sampling are the fallbacks.
        """
        return _cluster_histogram(self._raw_phi_histogram())

    def _raw_phi_histogram(self) -> Counter[float]:
        histogram: Counter[float] = Counter()
        atom_bits: dict[Any, int] = {}
        by_density: defaultdict[float, list[int]] = defaultdict(list)
        for distinction in self.distinctions:
            mask = 0
            for atom in distinction.purview_union:
                bit = atom_bits.get(atom)
                if bit is None:
                    bit = 1 << len(atom_bits)
                    atom_bits[atom] = bit
                mask |= bit
            by_density[self._density(distinction)].append(mask)
        mask_counts: Counter[int] = Counter()
        closure: set[int] = set()
        previous: Counter[int] = Counter()
        for density in sorted(by_density, reverse=True):
            new_masks = by_density[density]
            for m in new_masks:
                if m:
                    mask_counts[m] += 1
            combinatorics._update_bitmask_closure(closure, new_masks)
            exact = combinatorics._bitmask_mobius_counts(closure, mask_counts)
            counts: Counter[int] = Counter()
            for mask, count in exact.items():
                counts[mask.bit_count()] += count
            for size in counts.keys() | previous.keys():
                delta = counts[size] - previous[size]
                if delta:
                    histogram[size * density] += delta
            previous = counts
        for relation in self.self_relations:
            histogram[float(relation.phi)] += 1
        return histogram

    def _sum_phi(self):
        return combinatorics.scaled_to_float(*self.sum_phi_scaled())

    def _sum_phi_scaled(self) -> tuple[float, int]:
        total = combinatorics.ScaledSum()
        # Sum of phi excluding self-relations
        for _, overlapping_distinctions in self.distinctions.purview_inclusion(
            max_order=1
        ):
            combinatorics.accumulate_minimum_among_subsets(
                total, *self._group_values(overlapping_distinctions)
            )
        # Self-relations
        total.add([float(relation.phi) for relation in self.self_relations])
        return total.result()

    def _apportioned_sum_phi(self):
        total = combinatorics.ScaledSum()
        # Apportioned sum (Σ φ_r / |r|) excluding self-relations
        for _, overlapping_distinctions in self.distinctions.purview_inclusion(
            max_order=1
        ):
            combinatorics.accumulate_minimum_over_size_among_subsets(
                total, *self._group_values(overlapping_distinctions)
            )
        # Self-relations have |r| = 1, so they enter at full phi
        total.add([float(relation.phi) for relation in self.self_relations])
        return combinatorics.scaled_to_float(*total.result())

    def _num_relations(self):
        count = 0
        # Compute number of relations excluding self-relations
        for purview, overlapping_distinctions in self.distinctions.purview_inclusion(
            max_order=None
        ):
            inclusion_exclusion_term = (-1) ** (len(purview) - 1)
            overlap_size_term = (
                2 ** len(overlapping_distinctions) - len(overlapping_distinctions) - 1
            )
            count += inclusion_exclusion_term * overlap_size_term
        # Count self-relations
        count += len(self.self_relations)
        return count

    def num_faces(self) -> int:
        """Return the total number of faces across all relations, in closed
        form.

        A face is a set of two or more causes/effects (one per direction
        choice per relatum) with nonempty state-tagged overlap, so the total
        face count is the same subfamily count that
        :meth:`num_relations` computes over distinctions, run instead over
        the individual causes and effects — Möbius inversion over the
        intersection closure of the per-side purviews. Faces of
        self-relations (a distinction's cause paired with its own effect)
        are included, matching enumeration.
        """
        mice_purviews = [
            frozenset(side.purview_units)
            for distinction in self.distinctions
            for side in (distinction.cause, distinction.effect)
        ]
        return sum(combinatorics.exact_intersection_counts(mice_purviews).values())

    # No __len__: analytical relations hold no relation objects (iteration
    # raises), and the closed-form count (~2^(2^n)) exceeds sys.maxsize on
    # large systems, so a length would work at small sizes and raise at
    # production sizes. The count is num_relations().


class AnalyticalFoldRelations(AnalyticalRelations):
    """Closed-form sums over the relations incident to a set of seed
    distinctions within a parent structure.

    A relation is incident when it contains at least one seed. Every sum of
    φ_r over the incident relations is evaluated directly, per atom, with
    non-negative coefficients: with the densities of Z(n) ranked as
    v₁ ≤ … ≤ v_m, ``a = m − i`` distinctions ranked above position ``i`` and
    ``s`` of them seeds, the subsets with minimum ``v_i`` that contain a
    seed number ``2**a − 1`` when ``i`` is a seed and
    ``2**(a − s) · (2**s − 1)`` otherwise, so ::

        Σ_{r ∩ F ≠ ∅} φ_r = Σ_n Σ_i v_i · c_i + Σ_{d ∈ F} σ_d

    with σ_d the φ_r of the self-relation of a seed d. An atom that no seed
    touches contributes nothing, so the precision of a fold's sum does not
    depend on how large the rest of the structure is. The integer-valued
    queries (counts of relations and faces, histogram counts) are exact
    differences between the parent structure and the structure without the
    seeds. Enumeration (iteration, faces) is not supported -- use concrete
    relations for that.

    Equality additionally requires matching seed distinctions: a fold summary
    with the same parent distinctions but a different seed set describes a
    different (incident-only) relation set, so it is a distinct value, not
    just a distinct view.
    """

    def save(self, target, **kwargs):
        """Fold summaries have no serialized form; save the parent structure."""
        raise NotImplementedError(
            "AnalyticalFoldRelations is an incident-only summary over its "
            "parent structure and has no serialized form; save the parent "
            "CauseEffectStructure (or its AnalyticalRelations) instead"
        )

    def __init__(self, parent_distinctions, seeds):
        super().__init__(parent_distinctions)
        self._full = AnalyticalRelations(parent_distinctions)
        from pyphi.models.distinctions import _concept_sort_key

        self._seeds = tuple(sorted(seeds, key=_concept_sort_key))
        self._share_weighted_cached = None
        self._seed_mechanisms = frozenset(tuple(d.mechanism) for d in self._seeds)
        from pyphi.models.distinctions import ResolvedDistinctions

        complement = ResolvedDistinctions(
            d
            for d in parent_distinctions
            if tuple(d.mechanism) not in self._seed_mechanisms
        )
        self._complement = AnalyticalRelations(complement)

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.distinctions == other.distinctions and self._seeds == other._seeds

    def __hash__(self) -> int:
        return hash((type(self), self.distinctions, self._seeds))

    @cached_property
    def self_relations(self):
        """The self-relations of the seed distinctions: the only
        self-relations that are incident."""
        seeds = self._seed_mechanisms or frozenset()
        return tuple(
            relation
            for relation in self._full.self_relations
            if any(tuple(d.mechanism) in seeds for d in relation)
        )

    def _facet_context(self) -> tuple[Iterable, frozenset | None]:
        """Every incident relation lies inside an incident Z(n) with n in a
        seed's purview union, so fold facets restrict the atoms to the
        seeds' purview unions."""
        atoms = frozenset().union(*(seed.purview_union for seed in self._seeds))
        return (self.distinctions, atoms)

    def _num_relations(self):
        return self._full.num_relations() - self._complement.num_relations()

    def sum_phi_by_distinction(self, distinctions=None) -> tuple[float, ...]:
        """Each distinction's Σφ_r over the *incident* relations, in closed
        form.

        For a seed these are all the relations that contain it; for any
        other distinction, the relations that contain it together with at
        least one seed. Both are summed directly with non-negative
        coefficients (see :meth:`AnalyticalRelations.sum_phi_by_distinction`).
        The result is parallel to ``distinctions``, which defaults to the
        structure's own.
        """
        return super().sum_phi_by_distinction(distinctions)

    def share_weighted_sum_phi(self):
        """Σ over incident relations of ``φ_r · |r ∩ F| / |r|``, where ``F``
        is the seed set.

        Computed without enumeration, per atom, as a sum of subset minima
        weighted by the fraction of each subset that is a seed. Each seed
        receives the same share it would get in the full structure. The
        self-relation of a seed enters at its full φ_r.
        """
        if self._share_weighted_cached is None:
            self._share_weighted_cached = self._sum_shares(self._seed_mechanisms)
        return self._share_weighted_cached

    def _difference(self, query, *args, **kwargs):
        """Evaluate an integer-valued additive query as full − complement.

        A relation either contains a seed or it does not, so a count over
        the incident relations is the parent's count minus the count over
        the structure without the seeds. The difference is exact because
        both counts are integers; sums of φ_r are not computed this way.
        """
        return getattr(self._full, query)(*args, **kwargs) - getattr(
            self._complement, query
        )(*args, **kwargs)

    def sum_phi_moment(self, k: int = 2) -> float:
        """Return Σφ_r^k over the incident relations."""
        return super().sum_phi_moment(k)

    def _relation_counts_by_degree(self) -> dict[int, int]:
        full = self._full._relation_counts_by_degree()
        comp = self._complement._relation_counts_by_degree()
        return {
            degree: count
            for degree, full_count in full.items()
            if (count := full_count - comp.get(degree, 0))
        }

    def num_relations_of_degree(self, degree: int) -> int:
        """Return the number of incident relations with exactly ``degree``
        relata."""
        return self._difference("num_relations_of_degree", degree)

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over incident relations with exactly ``degree``
        relata."""
        return super().sum_phi_of_degree(degree)

    def num_faces(self) -> int:
        """Return the total face count over the incident relations."""
        return self._difference("num_faces")

    def phi_histogram(self) -> dict[float, int]:
        """Return ``{φ_r: count}`` over the incident relations.

        The counts are the parent's minus those of the structure without
        the seeds, taken on the exact float values of φ_r: a relation that
        contains no seed has the same overlap and the same minimum density
        in both structures, hence the same float φ_r, so the difference is
        exact. Values equal up to precision are merged afterwards (see
        :meth:`Relations.phi_histogram`).
        """
        return _cluster_histogram(self._raw_phi_histogram())

    def _raw_phi_histogram(self) -> Counter[float]:
        histogram = self._full._raw_phi_histogram()
        histogram.subtract(self._complement._raw_phi_histogram())
        return histogram

    def binding_matrix(self) -> pd.DataFrame:
        """Return the atom-pair binding matrix of the incident relations.

        Indexed like the parent's matrix; rows and columns for atoms bound
        only by relations that contain no seed are zero.
        """
        return super().binding_matrix()

    def _seed_ordered_distinctions(self) -> tuple[list, int]:
        """Return ``(ordered_distinctions, num_seeds)`` with seeds placed first."""
        seed_set = set(self._seeds)
        seeds = [d for d in self.distinctions if d in seed_set]
        non_seeds = [d for d in self.distinctions if d not in seed_set]
        return [*seeds, *non_seeds], len(seeds)

    def max_phi(self) -> float:
        """Return the maximum φ_r over the incident relations.

        Notes
        -----
        The incident maximum is attained at an incident pair or a seed's
        self-relation: for any incident relation ``S``, its
        minimum-density member ``d*`` paired with any seed in ``S`` is an
        incident pair with overlap containing ``O(S)`` and the same minimum
        density.
        """
        ds, n_seeds = self._seed_ordered_distinctions()
        masks, densities = _encode_distinction_bitmasks(ds)
        return _max_phi_from_bitmasks(
            masks, densities, self.self_relations, seed_prefix=n_seeds
        )

    def strongest(
        self,
        k: int | None = None,
        min_phi: float | None = None,
        max_degree: int | None = None,
    ) -> Iterator[Relation]:
        """Yield the incident relations in descending φ_r order.

        Orders seed distinctions first so the best-first heap explores only
        incident pairs and their extensions, never popping or discarding
        non-incident parent relations.
        """
        ds, n_seeds = self._seed_ordered_distinctions()
        masks, densities = _encode_distinction_bitmasks(ds)
        yield from _strongest_from_bitmasks(
            ds,
            masks,
            densities,
            self.self_relations,
            seed_prefix=n_seeds,
            k=k,
            min_phi=min_phi,
            max_degree=max_degree,
        )

    def materialize(
        self, max_degree: int | None = None, min_phi: float | None = None
    ) -> ConcreteRelations:
        """Return the incident relations as an explicit
        :class:`ConcreteRelations`, enumerating only incident combinations."""
        if max_degree is not None and max_degree < 1:
            return ConcreteRelations()
        ds, n_seeds = self._seed_ordered_distinctions()
        incident: list[Relation] = [
            rel for rel in self.self_relations if _passes(rel, max_degree, min_phi)
        ]
        if n_seeds > 0 and (max_degree is None or max_degree >= 2):
            unions = [frozenset(d.purview_union) for d in ds]
            for combo in combinatorics.combinations_with_nonempty_intersection(
                unions, min_size=2, max_size=max_degree, required_prefix=n_seeds
            ):
                rel = Relation(ds[i] for i in combo)
                if _passes(rel, max_degree, min_phi):
                    incident.append(rel)
        return ConcreteRelations(incident)

    def sample(self, n: int, *, seed: int) -> RelationSample:
        """Not supported on folds: sample the parent structure and restrict
        the summand to incident relations instead."""
        raise NotImplementedError(
            "sampling a fold is not supported; sample the parent "
            "AnalyticalRelations and restrict the estimated summand to "
            "relations touching the seeds"
        )


def relations(
    distinctions: ResolvedDistinctions,
    relation_computation: str | None = None,
    **kwargs: Any,
) -> Relations:
    """Return causal relations among a set of distinctions.

    Requires :class:`~pyphi.models.distinctions.ResolvedDistinctions`:
    relations between distinctions whose tied specified states haven't
    been disambiguated by a SIA system_state can include phantom faces
    that wouldn't exist after resolution. Pass the result of
    :meth:`~pyphi.models.distinctions.Distinctions.resolve_congruence`
    or use :func:`pyphi.formalism.iit4.ces` to obtain a
    consistent structure.
    """
    return relation_computations[
        fallback(relation_computation, config.formalism.iit.relation_computation)
    ](distinctions, **kwargs)


class RelationComputationsRegistry(Registry):
    """Storage for functions for computing relations.

    A computation accepts resolved distinctions and any keyword
    arguments forwarded by :func:`relations`. Use a local registry to
    try a computation before registering it on ``relation_computations``.

    Examples
    --------
    >>> registry = RelationComputationsRegistry()
    >>> @registry.register('NONE')
    ... def no_relations(distinctions, **kwargs):
    ...     return ConcreteRelations([])
    >>> registry['NONE'](ResolvedDistinctions()).num_relations()
    0
    """

    desc = "methods for computing relations"


relation_computations = RelationComputationsRegistry()


@relation_computations.register("CONCRETE")
def concrete_relations(
    distinctions: Iterable[Distinction], **kwargs: Any
) -> ConcreteRelations:
    from pyphi import _work

    if budget := _work.current():
        # The interactive analysis uses all degrees. Count the actual
        # intersections after congruence and before allocating any relations.
        budget.charge(
            "concrete relations", AnalyticalRelations(distinctions).num_relations()
        )
    return ConcreteRelations(all_relations(distinctions, **kwargs))


@relation_computations.register("ANALYTICAL")
def analytical_relations(
    distinctions: Iterable[Distinction], **kwargs: Any
) -> AnalyticalRelations:
    if kwargs:
        raise TypeError(
            f"analytical relation computation does not support keyword "
            f"arguments {sorted(kwargs)}: the analytical backend summarizes "
            f"all degrees in closed form. Use "
            f"relation_computation='CONCRETE' for degree caps or parallel "
            f"controls."
        )
    return AnalyticalRelations(distinctions)


# Functional alias
def relation(distinctions: Iterable[Distinction]) -> Relation:
    return Relation(distinctions)
