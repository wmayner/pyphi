# relations.py
"""The relations among the distinctions of a cause-effect structure.

Distinctions are related when they all specify some unit in the same state,
each through its cause, its effect or both: their purviews overlap
congruently. A single distinction has a self-relation when its own cause and
effect do. The integrated information of a relation is φ_r, and Σφ_r, the sum
over all relations, is their contribution to Φ, the structure integrated
information.

``ces.relations`` holds the relations of a cause-effect structure in one of
two forms:

- :class:`AnalyticalRelations`, the default, computes the number of relations,
  Σφ_r and other totals from the distinctions, without listing the relations.
  Call :meth:`~pyphi.relations.Relations.strongest` for the relations with the
  highest φ_r, or :meth:`~pyphi.relations.Relations.materialize` for all of
  them.
- :class:`ConcreteRelations` is a set of :class:`Relation` objects, which can
  be iterated and filtered.

Both give the same totals. The number of relations can grow exponentially with
the number of distinctions, so listing them all is practical only for small
structures. To have every computed structure list its relations, set
``pyphi.config.relation_computation = "CONCRETE"``.

See :doc:`/howto/query-relations` for worked examples.
"""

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
from .models import fmt
from .models.distinctions import ResolvedDistinctions
from .models.pandas import ToPandasMixin
from .models.pandas import records_to_frame
from .parallel import map_reduce
from .registry import Registry
from .serializable import Serializable

if TYPE_CHECKING:
    import pandas as pd

    from .models.distinction import Distinction


def _restore_relation_face(cls, relata, phi, distinctions):
    """Reconstruct a :class:`RelationFace` from pickled state."""
    return cls(relata, phi=phi, distinctions=distinctions)


def _overlap_label(purview, relata) -> str:
    """Return the units of a congruent overlap, in their states, as text."""
    units = sorted(purview)
    labels = next((relatum.unit_labels for relatum in relata), None)
    return fmt.fmt_units([u.index for u in units], labels, [u.state for u in units])


class RelationFace(Displayable, ToPandasMixin, cmp.OrderableByPhi, frozenset):
    """A set of causes and effects that all specify some unit in the same state.

    A face takes the cause, the effect or both from every distinction of a
    :class:`Relation`. The relation has one face for each choice whose causes and
    effects overlap in this way; see :attr:`Relation.faces`.

    A face is a frozenset of its causes and effects. ``==`` compares those, while
    ``<`` and ``>`` compare φ.

    Attributes
    ----------
    phi : float
        φ_r of the relation that the face belongs to.
    distinctions : frozenset[Distinction]
        The distinctions of that relation. The face has the cause, the effect or
        both of each.
    """

    phi: float  # Set in __new__
    distinctions: frozenset  # Set in __new__

    def __new__(cls, relata, *, phi, distinctions):
        self = super().__new__(cls, relata)
        self.phi = float(phi)
        self.distinctions = frozenset(distinctions)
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
    # which omits the required keywords; route pickling (and hence
    # copy/deepcopy) through a reconstructor that passes them. Cached
    # properties are recomputable and deliberately not carried.
    def __reduce__(self):
        state = (type(self), list(self), self.phi, self.distinctions)
        return (_restore_relation_face, state)

    @cached_property
    def overlap(self):
        """The units, by index, in the purview of every cause and effect in the face.

        Their specified states can differ; :attr:`congruent_overlap` requires them to
        be the same.
        """
        return set.intersection(*map(set, self.relata_purviews)) if len(self) else set()

    @cached_property
    def congruent_overlap(self):
        """The units that every cause and effect in the face specifies in the same state.

        Each element is a unit together with its state. Albantakis et al. (2023,
        Eq. 50) call this the face purview.
        """
        return set.intersection(*self.relata_units) if len(self) else set()

    # Alias
    @property
    def purview(self):
        """The face purview, the same as :attr:`congruent_overlap`."""
        return self.congruent_overlap

    @property
    def relata_units(self):
        """Iterator over each cause's and effect's purview units, with their states."""
        return (set(relatum.purview_units) for relatum in self)

    @property
    def relata_purviews(self):
        """Iterator over the purview of each cause and effect, as unit indices."""
        return (relatum.purview for relatum in self)

    @property
    def num_distinctions(self):
        """The number of distinctions of the relation."""
        return len(self.distinctions)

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
        purview = _overlap_label(self.purview, self)
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("Purview", purview),
                        Row("Relata", len(self)),
                    ),
                ),
            ),
            compact=f"{cls}(purview={purview}, relata={len(self)})",
        )

    # frozenset.__repr__ takes priority in the MRO; delegate to Displayable.
    def __repr__(self) -> str:
        return Displayable.__repr__(self)

    __str__ = __repr__

    def _repr_html_(self) -> str:
        return Displayable._repr_html_(self)


class Relation(Displayable, ToPandasMixin, cmp.OrderableByPhi, Serializable, frozenset):
    """A set of distinctions that all specify some unit in the same state.

    Each distinction takes part through its cause, its effect or both. The units
    that they all specify, with their states, are the relation :attr:`purview`
    (the congruent overlap), and :attr:`phi` is φ_r, the relation's integrated
    information. A self-relation has a single distinction, whose cause and effect
    specify some unit in the same state.

    A relation is a frozenset of its distinctions, so ``len(relation)`` is its
    degree. ``==`` compares the distinctions, while ``<`` and ``>`` compare φ_r.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.

    Notes
    -----
    Any set of distinctions is accepted. If no unit is specified in the same state
    by all of them, the purview is empty, φ_r is 0 and ``bool(relation)`` is
    False.
    """

    @property
    def is_self_relation(self):
        """Whether the relation has a single distinction, related to itself."""
        return len(self) == 1

    @property
    def _ordered_relata(self):
        """The relatum distinctions, ordered by mechanism index."""
        return sorted(self, key=lambda d: tuple(d.mechanism))

    @property
    def labeled_mechanisms(self):
        """The label of each distinction's mechanism, ordered by mechanism.

        The case of a label shows the unit's state: ``"aB"`` is unit A in state 0 and
        unit B in state 1. If a distinction has no unit labels, its unit indices are
        shown.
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
        """Yield the faces of the relation.

        A face takes from every distinction its cause, its effect or both, such
        that all the causes and effects taken specify at least one unit in a
        common state.

        Notes
        -----
        The choices are searched depth-first, one distinction at a time, keeping
        the units that every cause and effect taken so far specifies in a
        common state. Taking a further cause or effect can only remove units
        from that set, so a partial choice whose set is already empty has no
        face among its completions and is abandoned. The cost is proportional to
        the number of partial choices with a nonempty overlap, which is at most
        ``3**len(self)``.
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

        distinctions = frozenset(self)
        # An explicit stack keeps the search independent of the recursion
        # limit; pushing each relatum's choices in reverse pops them in
        # ``direction_set`` order, the order of ``itertools.product``.
        stack: list[tuple[int, tuple, frozenset | None]] = [(0, (), None)]
        while stack:
            index, mice, overlap = stack.pop()
            if index == len(choices):
                yield RelationFace(mice, phi=self.phi, distinctions=distinctions)
                continue
            for chosen, units in reversed(choices[index]):
                remaining = units if overlap is None else overlap & units
                if remaining:
                    stack.append((index + 1, mice + chosen, remaining))

    @cached_property
    def faces(self):
        """The faces of the relation, as a frozenset of :class:`RelationFace`.

        There is one for each way of taking the cause, the effect or both from every
        distinction such that they all specify some unit in the same state: at most
        3ⁿ for n ≥ 2 distinctions, and one for a self-relation.
        """
        return frozenset(self._faces())

    @property
    def num_faces(self):
        """The number of faces of the relation."""
        return len(self.faces)

    @cached_property
    def purview(self) -> frozenset:
        """The units that every distinction specifies in the same state.

        This is the relation purview, a frozenset of units with their specified
        states. For two or more distinctions it is the union of the face purviews
        (Albantakis et al. 2023, Eq. 54). For a self-relation, it is the units that the
        distinction's cause and effect specify in the same state.
        """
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
        """φ_r, the integrated information of the relation.

        For each distinction, divide its φ_d by the number of units in the union of
        its cause and effect purviews. φ_r is the smallest of these values times the
        number of units in the relation :attr:`purview` (Albantakis et al. 2023,
        Eq. 55), so it never exceeds the smallest φ_d. A unit that a distinction
        specifies in different states in its cause and in its effect counts twice in
        the union.
        """
        if len(self) == 0:
            return 0.0
        return float(
            len(self.purview) * min(self.distinction_phi_per_unique_purview_unit())
        )

    def distinction_phi_per_unique_purview_unit(self):
        """Yield each distinction's φ_d divided by the number of units it specifies.

        A distinction specifies the units in the union of its cause and effect
        purviews. :attr:`phi` is the smallest of these values times the number of
        units in the relation purview.
        """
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
        """The set of the distinctions' mechanisms, each a tuple of unit indices."""
        return {distinction.mechanism for distinction in self}

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("φ_r", self.phi),
                        Row("Purview", _overlap_label(self.purview, self)),
                        Row("Degree", len(self)),
                        Row("Faces", self.num_faces),
                    ),
                ),
            ),
            compact=f"{cls}(φ_r={format_value(self.phi)}, degree={len(self)})",
        )


def _relation_size_func(purview_unions):
    """Return a function that estimates the cost of computing a relation.

    The estimate is used only to balance work between parallel processes, so just
    its ordering matters: cost rises with the number of units that the
    distinctions share and with the number of distinctions.
    """

    def cost(combination):
        overlap = set.intersection(*(purview_unions[i] for i in combination))
        return len(overlap) * len(combination)

    return cost


def _passes(relation, max_degree, min_phi):
    """Whether a relation has at most ``max_degree`` distinctions and at least
    ``min_phi``, at the configured precision.
    """
    if max_degree is not None and len(relation) > max_degree:
        return False
    if min_phi is not None:
        phi = float(relation.phi)
        if not (phi > min_phi or numerics.eq(phi, min_phi)):
            return False
    return True


def all_relations(distinctions, min_degree=2, max_degree=None, **kwargs):
    """Yield every relation among a set of distinctions.

    Self-relations come first. Usually ``ces.relations`` or :func:`relations` is
    more convenient; use this to list only the relations among a few
    distinctions at a time with ``max_degree``.

    Parameters
    ----------
    distinctions : Sequence[Distinction]
        The distinctions to relate.
    min_degree : int, optional
        Leave out relations among fewer distinctions than this. Self-relations
        are always yielded.
    max_degree : int, optional
        Leave out relations among more distinctions than this. If None, there is
        no limit.
    **kwargs
        Parallelization options that override
        ``config.infrastructure.parallel_relation_evaluation``.

    Yields
    ------
    Relation
    """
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

    A self-relation exists if its φ_r is positive, however small, as for relations
    among more distinctions. The comparison is therefore exact and does not use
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
    """Return combinations of distinctions that specify a unit in the same state.

    A set of distinctions can relate only if the unions of their cause and effect
    purviews share a unit in the same state. The purviews are sets of
    :class:`~pyphi.models.state_specification.UnitState` values, which are equal
    only when both the unit and its state are, so the intersection is the
    congruent overlap (Albantakis et al. 2023, Eqs. 49 and 56).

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
    """Map each unit in a specified state to the distinctions that specify it in
    their cause or effect purview.

    This is Z(n) in the S3 Text of Albantakis et al. (2023). If ``atoms`` is
    given, only those units and states are included.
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
    """Return the relations that are not contained in a larger relation.

    Every relation among two or more distinctions is a subset of one of these, so
    they summarize which distinctions are related. Self-relations are not
    included. For the relations with the highest φ_r, use
    :meth:`Relations.strongest`.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.
    atoms : collection, optional
        Units with their specified states, as in :attr:`Relation.purview`. If
        given, only relations whose purview contains one of them are considered.

    Returns
    -------
    ConcreteRelations
        The maximal relations.

    Notes
    -----
    The distinctions that specify a given unit in a given state form a relation,
    and every relation among two or more distinctions is contained in one of
    these [1]_. Comparing them finds the maximal relations without listing the
    others.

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
    """Return the relation faces that are not contained in a larger face.

    All relations among two or more distinctions are considered; the faces of
    self-relations are not. The relation that a maximal face belongs to is not
    always one of the :func:`maximal_relations`.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.
    atoms : collection, optional
        Units with their specified states, as in :attr:`Relation.purview`. If
        given, only faces whose purview contains one of them are considered.

    Returns
    -------
    frozenset[RelationFace]
        The maximal faces, each with the φ_r of the relation it belongs to.

    Notes
    -----
    The causes and effects that specify a given unit in a given state form a face,
    and every face of these relations is contained in one of those [1]_.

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
        RelationFace(sides, phi=Relation(group).phi, distinctions=group)
        for sides in _maximal_sets(candidates)
        for group in [candidates[sides]]
    )


def relations_table(relations: Relations) -> Table | None:
    """Return a display table of the mechanisms, φ_r and degree of each relation.

    Parameters
    ----------
    relations : Relations
        The relations to show.

    Returns
    -------
    Table or None
        A table with at most ``config.infrastructure.repr_max_table_rows`` rows,
        or None if the relations cannot be iterated, as for
        :class:`AnalyticalRelations`.
    """
    try:
        iter(relations)  # pyright: ignore[reportArgumentType, reportCallIssue]  # any object is accepted; the TypeError is caught below
    except TypeError:
        return None
    return capped_table(
        ("Relata (mechanisms)", "φ_r", "Degree"),
        relations,  # pyright: ignore[reportArgumentType]  # iterability guarded above
        lambda r: (" | ".join(r.labeled_mechanisms), r.phi, len(r)),
        total=relations.num_relations(),
    )


class Relations(Displayable, ToPandasMixin, Serializable):
    """The relations among a set of distinctions.

    This is the base class of :class:`AnalyticalRelations`, the default form of
    ``ces.relations``, and :class:`ConcreteRelations`, a set of individual
    relations. Unless noted, the methods below are available on both and return
    the same values.

    - For totals, use :meth:`num_relations`, :meth:`sum_phi` and
      :meth:`degree_spectrum`.
    - For the relations with the highest φ_r, use :meth:`strongest`.
    - For all relations as a set of :class:`Relation` objects, use
      :meth:`materialize`.
    """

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
        """Return Σφ_r, the sum of φ_r over all relations, including self-relations.

        This is the contribution of the relations to Φ, the structure integrated
        information. A sum too large for a float is returned as ``inf``; use
        :meth:`log2_sum_phi` for such structures.
        """
        if self._sum_phi_cached is None:
            self._sum_phi_cached = self._sum_phi()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._sum_phi_cached

    def sum_phi_scaled(self) -> tuple[float, int]:
        """Return Σφ_r as a mantissa and a base-2 exponent.

        Use this when Σφ_r is too large for a float and :meth:`sum_phi` returns
        ``inf``. That happens when about a thousand distinctions specify the same unit
        in the same state.

        Returns
        -------
        tuple[float, int]
            ``(mantissa, exponent)`` with Σφ_r = ``mantissa × 2**exponent`` and
            ``0.5 ≤ mantissa < 1``, or ``(0.0, 0)`` when Σφ_r is zero.

        Notes
        -----
        The sum is computed exactly and then rounded once to a 53-bit mantissa, so
        ``math.ldexp(mantissa, exponent)`` equals :meth:`sum_phi` whenever that is
        finite.
        """
        if self._sum_phi_scaled_cached is None:
            self._sum_phi_scaled_cached = self._sum_phi_scaled()
        return self._sum_phi_scaled_cached

    def log2_sum_phi(self) -> float:
        """Return log₂ Σφ_r, or ``-inf`` when there are no relations.

        The result is finite even when Σφ_r is too large for a float. To compare very
        large sums precisely, use :meth:`sum_phi_scaled`: the logarithm of a large sum
        has fewer correct digits than the sum itself.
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
        """Return the sum over all relations of φ_r divided by the relation's degree.

        The degree of a relation is its number of distinctions. If the φ_r of each
        relation is divided equally among its distinctions, this is the sum of one
        share from each relation.
        """
        if self._apportioned_sum_phi_cached is None:
            self._apportioned_sum_phi_cached = self._apportioned_sum_phi()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._apportioned_sum_phi_cached

    def num_relations(self):
        """Return the number of relations, including self-relations."""
        if self._num_relations_cached is None:
            self._num_relations_cached = self._num_relations()  # pyright: ignore[reportAttributeAccessIssue]  # Defined in subclass
        return self._num_relations_cached

    def sum_phi_moment(self, k: int = 2) -> float:
        """Return the sum of φ_r raised to a power, over all relations.

        Self-relations are included.

        Parameters
        ----------
        k : int, optional
            The power. The default is the sum of squares.

        Raises
        ------
        ValueError
            If ``k`` is not a positive integer.
        """
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError(f"moment order must be a positive integer: {k}")
        power = int(k)
        return math.fsum(float(relation.phi) ** power for relation in self)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def phi_mean_std(self) -> tuple[float, float]:
        """Return the mean and the standard deviation of φ_r over all relations.

        The standard deviation is that of the whole set of relations, so its variance
        is divided by the number of relations and not by one less.

        Returns
        -------
        tuple[float, float]
            The mean and the standard deviation. Both are finite even when Σφ_r is too
            large for a float.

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
        """Return the number of relations among exactly ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation. Degree 1 counts the
            self-relations.
        """
        return sum(1 for relation in self if len(relation) == degree)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over the relations among exactly ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation. Degree 1 is the
            self-relations.
        """
        return math.fsum(
            float(relation.phi)
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            if len(relation) == degree
        )

    def degree_spectrum(self) -> dict[int, tuple[int, float]]:
        """Return the number of relations and their Σφ_r for each degree.

        The degree of a relation is its number of distinctions.

        Returns
        -------
        dict[int, tuple[int, float]]
            ``{degree: (count, Σφ_r)}``. Degrees with no relations are left out. The
            counts add up to :meth:`num_relations` and the sums to :meth:`sum_phi`.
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
        """Return, for each distinction, Σφ_r over the relations that contain it.

        Its self-relation is included. A relation counts in full for each of its
        distinctions, so the values add up to more than :meth:`sum_phi` when any
        relation has more than one. For contributions that add up to Φ, use
        :meth:`~pyphi.models.ces.CauseEffectStructure.distinction_importance`.

        Parameters
        ----------
        distinctions : Iterable[Distinction], optional
            The distinctions to report on. :class:`AnalyticalRelations` uses its own
            by default. They are required for :class:`ConcreteRelations`, which does
            not record the distinctions that have no relations.

        Returns
        -------
        tuple[float, ...]
            One value for each of ``distinctions``, in the same order. Distinctions are
            identified by their mechanisms. The value is ``0.0`` for a mechanism whose
            distinction has no relations.

        Raises
        ------
        TypeError
            If ``distinctions`` is needed and missing.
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
        """Return each distinction's share of Σφ_r as an integer, and a divisor.

        ``keys`` are the mechanisms of the distinctions. The φ_r of each relation is
        divided equally among its distinctions. ``combinatorics._rounded_total`` turns an
        integer and the divisor into a float.
        """
        raise NotImplementedError

    def _shares_by_distinction(self, keys):
        """Return each distinction's share of Σφ_r, by mechanism.

        Each share is summed exactly and then rounded once.
        """
        totals, divisor = self._share_totals(keys)
        return {
            key: combinatorics._rounded_total(value, divisor)
            for key, value in totals.items()
        }

    def _sum_shares(self, keys):
        """Return the sum of the shares of some distinctions, rounded once."""
        totals, divisor = self._share_totals(keys)
        return combinatorics._rounded_total(sum(totals.values()), divisor)

    def max_phi(self) -> float:
        """Return the largest φ_r of any relation, or ``0.0`` if there are none."""
        # numerics: exact — the reported maximum, not a tolerant selection.
        return max(
            (float(relation.phi) for relation in self),  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            default=0.0,
        )

    def phi_histogram(self) -> dict[float, int]:
        """Return the number of relations at each value of φ_r.

        Returns
        -------
        dict[float, int]
            ``{φ_r: count}``. Values that are equal at ``config.numerics.precision``
            are counted together; the key is the smallest of them, rounded to that
            precision. The counts add up to :meth:`num_relations`.
        """
        return _cluster_histogram(self._raw_phi_histogram())

    def _raw_phi_histogram(self) -> Counter[float]:
        """Return ``{φ_r: count}`` keyed by the exact float values of φ_r."""
        return Counter(
            float(relation.phi)
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
        )

    def num_faces(self) -> int:
        """Return the total number of faces over all relations.

        See :class:`RelationFace`.
        """
        return sum(relation.num_faces for relation in self)  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses

    def binding_matrix(self) -> pd.DataFrame:
        """Return a table of how strongly relations bind each pair of units.

        Take φ_r of each relation divided by the number of units in its purview. The
        entry for units a and b is the sum of this over the relations whose purview
        contains both. A diagonal entry is the same sum over the relations whose
        purview contains that unit, so the diagonal adds up to Σφ_r of the relations
        included. Self-relations are left out, because the table describes how
        different distinctions are bound together.

        Returns
        -------
        pandas.DataFrame
            A symmetric table. Rows and columns are units with their specified states,
            limited to those in the purview of a relation among two or more
            distinctions.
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
        """Yield relations from the highest φ_r to the lowest.

        Relations with equal φ_r come in a fixed order that has no meaning.

        Parameters
        ----------
        k : int, optional
            Stop after this many relations. If None, yield all of them.
        min_phi : float, optional
            Stop when φ_r falls below this value, at the configured precision.
        max_degree : int, optional
            Leave out relations among more distinctions than this.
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
        """Return the relations as a set of :class:`Relation` objects.

        Use this to iterate over or filter relations that are only available as
        totals. Check :meth:`num_relations` first: there can be exponentially many.

        Parameters
        ----------
        max_degree : int, optional
            Leave out relations among more distinctions than this.
        min_phi : float, optional
            Leave out relations with φ_r below this value, at the configured
            precision.
        """
        return ConcreteRelations(
            relation
            for relation in self  # pyright: ignore[reportGeneralTypeIssues]  # iterable in subclasses
            if _passes(relation, max_degree, min_phi)
        )

    def _facet_context(self) -> tuple[Iterable, frozenset | None]:
        """Return the distinctions and the units whose shared relations are candidates
        for :meth:`maximal_relations`, with None in place of the units for all.

        For a set that holds its relations, a unit (in a state) is included when the
        relation among all the distinctions that specify it is itself in the set.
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
        """Return the relations that are not contained in a larger relation.

        Every relation among two or more distinctions is a subset of one of these.
        Self-relations are not included. For the relations with the highest φ_r, use
        :meth:`strongest`.

        Notes
        -----
        After filtering by degree or φ_r, for example with :meth:`materialize`, a
        relation is returned only if it contains all the distinctions of the set that
        specify some unit in a given state. A relation that is maximal only because
        the larger ones were filtered out is not returned.
        """
        distinctions, atoms = self._facet_context()
        return maximal_relations(distinctions, atoms=atoms)

    def maximal_faces(self) -> frozenset:
        """Return the relation faces that are not contained in a larger face.

        The faces of self-relations are not included. The relations considered are the
        candidates of :meth:`maximal_relations`. See :func:`maximal_faces`.
        """
        distinctions, atoms = self._facet_context()
        return maximal_faces(distinctions, atoms=atoms)

    def maximal_relations_by_distinction(self, distinctions) -> tuple:
        """Return, for each distinction, the maximal relations that contain it.

        Parameters
        ----------
        distinctions : Iterable[Distinction]
            The distinctions to report on.

        Returns
        -------
        tuple[tuple[Relation, ...], ...]
            One tuple for each of ``distinctions``, in the same order. It is empty for
            a distinction that is related to no other.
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
        """Return a random sample of relations, if this form of the relations allows it.

        Only :class:`AnalyticalRelations` does.

        Parameters
        ----------
        n : int
            The number of draws.
        seed : int
            The seed for the random number generator.

        Raises
        ------
        NotImplementedError
            If this form of the relations does not support sampling.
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
    """The empty set of relations of a structure computed under IIT 3.0.

    IIT 3.0 does not define relations.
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
        """An empty tuple, because IIT 3.0 does not define relations."""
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
    """The relations of a cause-effect structure as a set of :class:`Relation` objects.

    :meth:`Relations.materialize` returns one, and ``ces.relations`` is one when
    ``config.formalism.iit.relation_computation`` is ``"CONCRETE"``. It is a
    frozenset with the methods of :class:`Relations`. ``to_pandas()`` gives one row
    per relation, with its mechanisms, φ_r, degree and purview.

    Parameters
    ----------
    relations : Iterable[Relation]
        The relations.
    """

    # ``math.fsum`` returns the exact sum rounded once, so the totals do not
    # depend on the iteration order of the set.
    def _sum_phi(self):
        return math.fsum(float(relation.phi) for relation in self)

    def _degree_denominator(self):
        return math.lcm(*{len(r) for r in self})

    def _apportioned_terms(self, divisor):
        """Yield each relation with its φ_r divided by its degree, as an integer.

        ``divisor`` is a multiple of every degree; see :meth:`Relations._share_totals`.
        """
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
        """The self-relations in the set, ordered by mechanism."""
        return tuple(
            sorted(
                (relation for relation in self if len(relation) == 1),
                key=lambda r: tuple(next(iter(r)).mechanism),
            )
        )

    def filter(self, predicate) -> ConcreteRelations:
        """Return the relations for which ``predicate`` is true.

        Parameters
        ----------
        predicate : Callable[[Relation], bool]
            A function of one relation, such as ``lambda relation: len(relation) == 2``.
        """
        return self.__class__(relation for relation in self if predicate(relation))

    # frozenset.__repr__ and __str__ take priority over Displayable in the MRO;
    # delegate explicitly so the unified display card is used instead.
    def __repr__(self) -> str:
        return Displayable.__repr__(self)

    __str__ = __repr__

    def _repr_html_(self) -> str:
        return Displayable._repr_html_(self)


class RelationSample:
    """A random sample of relations, for estimating sums over all of them.

    :meth:`AnalyticalRelations.sample` returns one. It is useful when there are too
    many relations to list. Pass a function of one relation to :meth:`estimate` to
    estimate the sum of that function over all relations.

    Attributes
    ----------
    relations : tuple[Relation, ...]
        The relations drawn, which can include the same one more than once. None
        is a self-relation.
    normalization : int
        The sum of the purview sizes of all relations among two or more
        distinctions.
    seed : int
        The seed that produced the sample.
    num_self_relations : int
        The exact number of self-relations.
    sum_phi_self_relations : float
        The exact Σφ_r over the self-relations.

    Notes
    -----
    Relations are drawn independently, with probability proportional to the number
    of units in their purview, following the scheme of Karp & Luby (1983) for
    sampling from a union of sets. Each draw is weighted by the inverse of its
    probability, which makes the estimates unbiased (the Hansen-Hurwitz estimator).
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
        """Estimate the sum of a function over all relations except self-relations.

        Parameters
        ----------
        f : Callable[[Relation], float]
            The function to sum.

        Returns
        -------
        tuple[float, float]
            An unbiased estimate of the sum and its standard error, which is ``nan``
            for a single draw. Both are ``0.0`` for an empty sample.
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
        """Estimate the number of relations, including self-relations.

        Returns
        -------
        tuple[float, float]
            The estimate and its standard error.
        """
        estimate, stderr = self.estimate(lambda _: 1.0)
        return estimate + self.num_self_relations, stderr

    def sum_phi(self) -> tuple[float, float]:
        """Estimate Σφ_r over all relations, including self-relations.

        Returns
        -------
        tuple[float, float]
            The estimate and its standard error.
        """
        estimate, stderr = self.estimate(lambda relation: float(relation.phi))
        return estimate + self.sum_phi_self_relations, stderr


def _encode_distinction_bitmasks(
    distinctions: list,
) -> tuple[list[int], list[float]]:
    """Return, for each distinction, the units it specifies as an integer bitmask and
    its φ_d divided by their number.
    """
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
    """Return the largest φ_r of the self-relations and of the relations between two.

    With ``seed_prefix``, only pairs that include one of that many first distinctions
    are considered.
    """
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
    """Yield relations from the highest φ_r to the lowest.

    When ``seed_prefix`` is set, ``ds[:seed_prefix]`` are the distinctions of a
    Φ-fold and only relations that contain at least one of them are explored.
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
    """The relations among a set of distinctions, summarized without listing them.

    This is the default form of ``ces.relations``. The number of relations, Σφ_r
    and the other totals are computed from the distinctions, so they are available
    even when there are far too many relations to list. The relations cannot be
    iterated or indexed, and have no ``len()``. Use :meth:`num_relations` to count
    them, :meth:`strongest` for those with the highest φ_r, or :meth:`materialize`
    to list them. ``to_pandas()`` gives the number of relations and Σφ_r for each
    degree.

    Parameters
    ----------
    distinctions : Distinctions
        The distinctions to relate.

    Examples
    --------
    >>> from pyphi import examples
    >>> relations = examples.grid3_system().ces().relations
    >>> relations.num_relations()
    39
    >>> round(relations.sum_phi(), 3)
    3.777
    >>> [relation.labeled_mechanisms for relation in relations.strongest(3)]
    [('a',), ('c',), ('b',)]
    >>> len(relations.materialize(max_degree=2))
    21

    Notes
    -----
    Let U_d be the units that distinction d specifies in its cause or effect
    purview, with their states, and let q_d be φ_d divided by the size of U_d. Two
    or more distinctions are related exactly when some unit in some state belongs
    to U_d for all of them, and φ_r is the number of such units times the smallest
    q_d among them. Σφ_r over these relations is therefore a sum, over units n, of
    the smallest q_d in every set of two or more of the distinctions that specify
    n [1]_. If m_n distinctions specify n, with q_d values v₁ ≤ v₂ ≤ …, then v_i is
    the smallest value in ``2**(m_n − i) − 1`` such sets, which gives ::

        Σφ_r = Σ_n Σ_{i < m_n} v_i · (2**(m_n − i) − 1) + Σ_d σ_d

    where σ_d is φ_r of the self-relation of d. Sums are computed exactly and
    rounded once.

    Two instances are equal when their distinctions are equal. An instance is
    never equal to a :class:`ConcreteRelations`, even for the same distinctions.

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
        """The self-relations, as a tuple of :class:`Relation` objects.

        A distinction has one when its cause and effect specify some unit in the same
        state.
        """
        return tuple(_self_relations(self.distinctions))

    @cached_property
    def _atom_index(self):
        """Map each unit in a specified state to the distinctions that specify it in
        their cause or effect purview, ordered by mechanism.

        The sums below are computed from this map and each distinction's φ_d per
        purview unit (Albantakis et al. 2023, S3 Text).
        """
        index = {}
        for purview, group in self.distinctions.purview_inclusion(max_order=1):
            (atom,) = purview
            index[atom] = tuple(sorted(group, key=lambda d: tuple(d.mechanism)))
        return index

    @staticmethod
    def _density(distinction) -> float:
        """φ_d divided by the number of units in the union of the distinction's cause and
        effect purviews.
        """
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
        """Draw a random sample of the relations among two or more distinctions.

        Use the result to estimate, with standard errors, sums over the relations when
        there are too many to list. The totals that this class has methods for are
        exact and need no sampling.

        Parameters
        ----------
        n : int
            The number of draws. The same relation can be drawn more than once.
        seed : int
            The seed for the random number generator. The same seed gives the same
            sample.

        Raises
        ------
        ValueError
            If ``n`` is negative or not an integer.

        Notes
        -----
        A unit in a state is drawn with probability proportional to the number of
        relations among the distinctions that specify it (``2**m − m − 1`` for m
        distinctions), then one of those relations uniformly. A relation is therefore
        drawn with probability proportional to the number of units in its purview,
        which :class:`RelationSample` corrects for.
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
        """Return the sum of φ_r raised to a power, over all relations.

        Self-relations are included.

        Parameters
        ----------
        k : int, optional
            The power. The default is the sum of squares.

        Raises
        ------
        ValueError
            If ``k`` is not a positive integer.

        Notes
        -----
        The cost grows as the ``k``-th power of the number of units that the
        distinctions specify, counting a unit once for each of its states.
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
        """Return ``{degree: count}``, by inclusion-exclusion over shared units."""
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
        """Return the number of relations among exactly ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation. Degree 1 counts the
            self-relations.
        """
        if degree < 1:
            return 0
        if degree == 1:
            return len(self.self_relations)
        count = 0
        for purview, group in self.distinctions.purview_inclusion(max_order=None):
            count += (-1) ** (len(purview) - 1) * math.comb(len(group), degree)
        return count

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over the relations among exactly ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation. Degree 1 is the
            self-relations.
        """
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
        """Return the number of relations and their Σφ_r for each degree.

        The degree of a relation is its number of distinctions.

        Returns
        -------
        dict[int, tuple[int, float]]
            ``{degree: (count, Σφ_r)}``. Degrees with no relations are left out.
        """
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
        """Return a table with the number of relations and Σφ_r for each degree.

        The columns add up to :meth:`num_relations` and :meth:`sum_phi`.
        """
        rows = [
            {"degree": degree, "num_relations": count, "sum_phi": sum_phi}
            for degree, (count, sum_phi) in self.degree_spectrum().items()
        ]
        return records_to_frame(rows, columns=["degree", "num_relations", "sum_phi"])

    def sum_phi_by_distinction(self, distinctions=None) -> tuple[float, ...]:
        """Return, for each distinction, Σφ_r over the relations that contain it.

        Its self-relation is included. A relation counts in full for each of its
        distinctions, so the values add up to more than :meth:`sum_phi` when any
        relation has more than one. For contributions that add up to Φ, use
        :meth:`~pyphi.models.ces.CauseEffectStructure.distinction_importance`.

        Parameters
        ----------
        distinctions : Iterable[Distinction], optional
            The distinctions to report on. By default, all the distinctions of the
            structure.

        Returns
        -------
        tuple[float, ...]
            One value for each of ``distinctions``, in the same order. Distinctions are
            identified by their mechanisms. The value is ``0.0`` for a mechanism that has
            no distinction in the structure.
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
        """Return each requested distinction's Σφ_r before rounding, as an integer, and
        the divisor that converts these integers to φ.
        """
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
        """Return the largest φ_r of any relation, or ``0.0`` if there are none.

        Notes
        -----
        Adding a distinction to a relation of two or more never increases φ_r, so the
        largest value belongs to a self-relation or to a relation between two
        distinctions. Only those are examined.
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
        """Yield relations from the highest φ_r to the lowest, without listing the rest.

        Relations with equal φ_r come in a fixed order that has no meaning.

        Parameters
        ----------
        k : int, optional
            Stop after this many relations. If None, yield all of them.
        min_phi : float, optional
            Stop when φ_r falls below this value, at the configured precision.
        max_degree : int, optional
            Leave out relations among more distinctions than this.

        Notes
        -----
        Adding a distinction to a relation of two or more never increases φ_r, so the
        search can start from the pairs and extend each one only when it is yielded.
        For D distinctions, the first k relations take on the order of ``D² + k·D``
        steps, however many relations there are. Memory grows with the number of
        relations yielded, so use :meth:`materialize` to go through all of them.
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
        """Return the relations as a set of :class:`Relation` objects.

        Check :meth:`num_relations` first: there can be exponentially many relations.

        Parameters
        ----------
        max_degree : int, optional
            Leave out relations among more distinctions than this.
        min_phi : float, optional
            Leave out relations with φ_r below this value, at the configured
            precision. This applies to self-relations too.

        Notes
        -----
        ``max_degree`` limits the search, but ``min_phi`` does not: every relation is
        built before its φ_r is compared. To get only the relations with a high φ_r,
        use :meth:`strongest`, which stops at ``min_phi``.
        """
        return ConcreteRelations(
            relation
            for relation in all_relations(self.distinctions, max_degree=max_degree)
            if _passes(relation, max_degree, min_phi)
        )

    def binding_matrix(self) -> pd.DataFrame:
        """Return a table of how strongly relations bind each pair of units.

        See :meth:`Relations.binding_matrix` for the definition of the entries. They
        are computed without listing the relations.

        Returns
        -------
        pandas.DataFrame
            A symmetric table. Rows and columns are units with their specified states,
            limited to those that two or more distinctions specify.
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
        """Return the number of relations at each value of φ_r.

        Returns
        -------
        dict[float, int]
            ``{φ_r: count}``. Values that are equal at ``config.numerics.precision``
            are counted together; the key is the smallest of them, rounded to that
            precision. The counts add up to :meth:`num_relations`.

        Notes
        -----
        φ_r is a number of units times the φ_d per purview unit of one distinction. If D
        distinctions specify n units, counting a unit once for each of its states, there
        are therefore at most n·D different values. The relations at each value are
        counted from the intersections of the distinctions' purviews, of which there can
        be up to 2ⁿ. If this is too slow, use :meth:`sample`.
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
        """Return the total number of faces over all relations.

        The faces of self-relations are included. See :class:`RelationFace`.

        Notes
        -----
        A face is a set of two or more causes and effects that specify some unit in
        the same state, so faces are counted from the individual causes and effects as
        relations are from the distinctions.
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
    """The relations of a Φ-fold: those that contain at least one of its distinctions.

    This is the ``relations`` of the :class:`~pyphi.models.ces.PhiFold` that
    ``ces.fold(distinctions)`` returns when the structure holds
    :class:`AnalyticalRelations`. Every total covers only these relations.
    :meth:`strongest` and :meth:`materialize` give individual relations;
    :meth:`sample` and :meth:`save` are not available.

    Parameters
    ----------
    parent_distinctions : Distinctions
        All the distinctions of the cause-effect structure.
    seeds : Iterable[Distinction]
        The distinctions of the Φ-fold.

    Notes
    -----
    Sums of φ_r are computed as in :class:`AnalyticalRelations`, counting for each
    unit only the sets of distinctions that contain a seed. If a unit is specified
    by distinctions with values v₁ ≤ v₂ ≤ … of φ_d per purview unit, and s of the
    ``a`` distinctions after the i-th are seeds, then v_i is counted ``2**a − 1``
    times when the i-th distinction is a seed and ``2**(a − s) · (2**s − 1)`` times
    otherwise. Counts are the difference between the structure with and without the
    seeds.

    Two instances are equal when both their parent distinctions and their seeds
    are equal.
    """

    def save(self, target, **kwargs):
        """Not available: save the cause-effect structure of the Φ-fold instead.

        Raises
        ------
        NotImplementedError
            Always.
        """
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
        """The self-relations of the Φ-fold's distinctions."""
        seeds = self._seed_mechanisms or frozenset()
        return tuple(
            relation
            for relation in self._full.self_relations
            if any(tuple(d.mechanism) in seeds for d in relation)
        )

    def _facet_context(self) -> tuple[Iterable, frozenset | None]:
        """Return the parent distinctions and the units that the seeds specify.

        Every relation that contains a seed has one of those units in its purview.
        """
        atoms = frozenset().union(*(seed.purview_union for seed in self._seeds))
        return (self.distinctions, atoms)

    def _num_relations(self):
        return self._full.num_relations() - self._complement.num_relations()

    def sum_phi_by_distinction(self, distinctions=None) -> tuple[float, ...]:
        """Return each distinction's Σφ_r over the Φ-fold's relations that contain it.

        For a distinction of the Φ-fold, those are all of its relations. For any other
        distinction, they are the relations that it shares with the Φ-fold.

        Parameters
        ----------
        distinctions : Iterable[Distinction], optional
            The distinctions to report on. By default, all the distinctions of the
            structure that the Φ-fold comes from.

        Returns
        -------
        tuple[float, ...]
            One value for each of ``distinctions``, in the same order.
        """
        return super().sum_phi_by_distinction(distinctions)

    def share_weighted_sum_phi(self):
        """Return the Φ-fold's share of Σφ_r.

        The φ_r of each relation is divided equally among its distinctions, and this is
        the sum of the shares of the Φ-fold's distinctions. Together with their φ_d, it
        is the Φ-fold's contribution to Φ
        (:attr:`~pyphi.models.ces.PhiFold.big_phi_contribution`).
        """
        if self._share_weighted_cached is None:
            self._share_weighted_cached = self._sum_shares(self._seed_mechanisms)
        return self._share_weighted_cached

    def _difference(self, query, *args, **kwargs):
        """Return a count over the Φ-fold's relations as the parent structure's count
        minus the count without the seeds.

        This is exact because counts are integers. Sums of φ_r are not computed this
        way.
        """
        return getattr(self._full, query)(*args, **kwargs) - getattr(
            self._complement, query
        )(*args, **kwargs)

    def sum_phi_moment(self, k: int = 2) -> float:
        """Return the sum of φ_r raised to a power, over the Φ-fold's relations.

        Parameters
        ----------
        k : int, optional
            The power, a positive integer. The default is the sum of squares.
        """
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
        """Return the number of the Φ-fold's relations among ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation, whether or not they are in
            the Φ-fold.
        """
        return self._difference("num_relations_of_degree", degree)

    def sum_phi_of_degree(self, degree: int) -> float:
        """Return Σφ_r over the Φ-fold's relations among ``degree`` distinctions.

        Parameters
        ----------
        degree : int
            The number of distinctions in each relation, whether or not they are in
            the Φ-fold.
        """
        return super().sum_phi_of_degree(degree)

    def num_faces(self) -> int:
        """Return the total number of faces over the Φ-fold's relations."""
        return self._difference("num_faces")

    def phi_histogram(self) -> dict[float, int]:
        """Return the number of the Φ-fold's relations at each value of φ_r.

        Returns
        -------
        dict[float, int]
            ``{φ_r: count}``, as in :meth:`Relations.phi_histogram`.
        """
        return _cluster_histogram(self._raw_phi_histogram())

    def _raw_phi_histogram(self) -> Counter[float]:
        histogram = self._full._raw_phi_histogram()
        histogram.subtract(self._complement._raw_phi_histogram())
        return histogram

    def binding_matrix(self) -> pd.DataFrame:
        """Return a table of how strongly the Φ-fold's relations bind each pair of units.

        See :meth:`Relations.binding_matrix` for the definition of the entries.

        Returns
        -------
        pandas.DataFrame
            A table with the same rows and columns as that of the whole structure.
            An entry is zero when no relation of the Φ-fold contains its units.
        """
        return super().binding_matrix()

    def _seed_ordered_distinctions(self) -> tuple[list, int]:
        """Return the distinctions with the seeds first, and the number of seeds."""
        seed_set = set(self._seeds)
        seeds = [d for d in self.distinctions if d in seed_set]
        non_seeds = [d for d in self.distinctions if d not in seed_set]
        return [*seeds, *non_seeds], len(seeds)

    def max_phi(self) -> float:
        """Return the largest φ_r of the Φ-fold's relations, or ``0.0`` if none."""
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
        """Yield the Φ-fold's relations from the highest φ_r to the lowest.

        Relations with equal φ_r come in a fixed order that has no meaning.

        Parameters
        ----------
        k : int, optional
            Stop after this many relations. If None, yield all of them.
        min_phi : float, optional
            Stop when φ_r falls below this value, at the configured precision.
        max_degree : int, optional
            Leave out relations among more distinctions than this.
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
        """Return the Φ-fold's relations as a set of :class:`Relation` objects.

        Parameters
        ----------
        max_degree : int, optional
            Leave out relations among more distinctions than this.
        min_phi : float, optional
            Leave out relations with φ_r below this value, at the configured
            precision.
        """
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
        """Not available for a Φ-fold.

        Sample the relations of the whole structure instead, and estimate the sum of a
        function that is zero for relations without a distinction of the Φ-fold.

        Raises
        ------
        NotImplementedError
            Always.
        """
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
    """Return the relations among a set of distinctions.

    ``system.ces()`` computes the relations of a system. Use this function to
    relate a set of distinctions that you have computed or selected yourself.

    Parameters
    ----------
    distinctions : ResolvedDistinctions
        The distinctions to relate, each with a single cause and effect. Those of
        a cause-effect structure can be used directly. ``system.distinctions()``
        keeps tied causes and effects, so call
        :meth:`~pyphi.models.distinctions.Distinctions.resolve_congruence` on its
        result first; otherwise the relations can include some that the
        cause-effect structure does not have.
    relation_computation : str, optional
        ``"ANALYTICAL"`` for totals without a list of relations, ``"CONCRETE"``
        for a set of relations, or a name registered in
        :data:`relation_computations`. Defaults to
        ``config.formalism.iit.relation_computation``.
    **kwargs
        Options for the computation. ``"CONCRETE"`` takes those of
        :func:`all_relations`, such as ``max_degree``. ``"ANALYTICAL"`` takes
        none.

    Returns
    -------
    Relations
        An :class:`AnalyticalRelations` or a :class:`ConcreteRelations`.

    Raises
    ------
    KeyError
        If ``relation_computation`` is not registered.
    TypeError
        If options are given for ``"ANALYTICAL"``.
    """
    return relation_computations[
        fallback(relation_computation, config.formalism.iit.relation_computation)
    ](distinctions, **kwargs)


class RelationComputationsRegistry(Registry):
    """The available ways of computing relations, by name.

    :data:`relation_computations` holds the names that
    ``config.formalism.iit.relation_computation`` accepts: ``"ANALYTICAL"`` for
    :class:`AnalyticalRelations` and ``"CONCRETE"`` for
    :class:`ConcreteRelations`. To add one, register a function that takes the
    distinctions and returns a :class:`Relations`, then set
    ``pyphi.config.relation_computation`` to its name.

    Examples
    --------
    A separate registry is used here so that the example does not add to the
    available names:

    >>> registry = RelationComputationsRegistry()
    >>> @registry.register("PAIRS")
    ... def relations_between_pairs(distinctions, **kwargs):
    ...     return ConcreteRelations(all_relations(distinctions, max_degree=2))
    >>> from pyphi import examples
    >>> ces = examples.grid3_system().ces()
    >>> registry["PAIRS"](ces.distinctions).num_relations()
    21
    """

    desc = "methods for computing relations"


relation_computations = RelationComputationsRegistry()
"""The ways to compute relations, by name."""


@relation_computations.register("CONCRETE")
def concrete_relations(
    distinctions: Iterable[Distinction], **kwargs: Any
) -> ConcreteRelations:
    """List the relations among a set of distinctions.

    This is the computation named ``"CONCRETE"``; see :func:`relations`.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.
    **kwargs
        Options for :func:`all_relations`, such as ``max_degree``.
    """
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
    """Summarize the relations among a set of distinctions without listing them.

    This is the computation named ``"ANALYTICAL"``; see :func:`relations`.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.

    Raises
    ------
    TypeError
        If any keyword argument is given.
    """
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
    """Return the relation among all of the given distinctions.

    The same as calling :class:`Relation`. If the distinctions are not related, its
    φ_r is 0.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions to relate.
    """
    return Relation(distinctions)
