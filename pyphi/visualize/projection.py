"""Convert a cause-effect structure into the numbers and labels that a figure needs.

:func:`~pyphi.visualize.plot_ces` calls :func:`project_ces` and draws the result, a
:class:`CESProjection`. Use these directly to draw a structure in your own way. No
plotting package is needed.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import overload

import numpy as np

from pyphi import combinatorics
from pyphi.conf import config
from pyphi.labels import UnitLabels
from pyphi.models.fmt import EMPTY_SET

DEFAULT_MAX_ANALYTICAL_RELATIONS = 1000
"""How many relations :func:`~pyphi.visualize.project_ces` includes by default.

This applies to structures that do not hold a list of their relations.
"""

__all__ = [
    "DEFAULT_MAX_ANALYTICAL_RELATIONS",
    "CESProjection",
    "DistinctionNode",
    "EndpointNode",
    "InclusionOrder",
    "LazyTuple",
    "RelationEdge",
    "RelationFaceEdge",
    "project_ces",
]


class LazyTuple[T](Sequence[T]):
    """A read-only sequence whose items are computed when they are first needed.

    Any use of it (indexing, iterating, taking its length, comparing it) computes the
    items once and keeps them. The relations in a :class:`CESProjection` have this form,
    so that figures that do not draw them do not have to wait for them.

    Parameters
    ----------
    factory : Callable[[], Iterable]
        Returns the items. Called at most once.

    Examples
    --------
    >>> items = LazyTuple(lambda: (1, 2, 3))
    >>> items.computed
    False
    >>> len(items), items[0], items.computed
    (3, 1, True)
    >>> items == (1, 2, 3)
    True
    """

    __slots__ = ("_factory", "_items")

    def __init__(self, factory: Callable[[], Iterable[T]]) -> None:
        self._factory: Callable[[], Iterable[T]] | None = factory
        self._items: tuple[T, ...] | None = None

    @property
    def computed(self) -> bool:
        """Whether the items have been computed."""
        return self._items is not None

    def _get(self) -> tuple[T, ...]:
        if self._items is None:
            assert self._factory is not None
            self._items = tuple(self._factory())
            self._factory = None
        return self._items

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[T, ...]: ...

    def __getitem__(self, index: int | slice) -> T | tuple[T, ...]:
        return self._get()[index]

    def __len__(self) -> int:
        return len(self._get())

    def __iter__(self) -> Iterator[T]:
        return iter(self._get())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, LazyTuple):
            return self._get() == other._get()
        if isinstance(other, tuple):
            return self._get() == other
        return NotImplemented

    # Unhashable: it compares by value with tuples of its items.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __repr__(self) -> str:
        if self._items is None:
            return f"{type(self).__name__}(<not computed>)"
        return f"{type(self).__name__}({self._items!r})"

    # The factory is usually a closure, which cannot be pickled; the items can.
    def __reduce__(self) -> tuple[Any, ...]:
        return (_computed_lazy_tuple, (self._get(),))


def _computed_lazy_tuple(items: tuple) -> LazyTuple:
    """Rebuild a :class:`LazyTuple` that already holds its items."""
    lazy: LazyTuple = LazyTuple(tuple)
    lazy._items = items
    lazy._factory = None
    return lazy


@dataclass(frozen=True)
class DistinctionNode:
    """One distinction in a :class:`~pyphi.visualize.projection.CESProjection`.

    Attributes
    ----------
    id : int
        Position of the distinction in ``CESProjection.nodes``.
    mechanism : tuple of int
        Units of the mechanism, by index.
    label : str
        Labels of those units, in upper case for ON and lower case for OFF.
    cause_purview, effect_purview : tuple of int
        Units of the purviews, by index.
    mechanism_state : tuple of int
        State of the mechanism.
    phi : float
        φ_d of the distinction.
    sum_phi_relations : float
        Sum of φ_r over all relations that contain the distinction.
    includes : bool
        Whether the units in its purviews include all those of another distinction and
        more.
    included : bool
        Whether another distinction includes this one in that sense.
    """

    id: int
    mechanism: tuple[int, ...]
    label: str
    cause_purview: tuple[int, ...]
    effect_purview: tuple[int, ...]
    mechanism_state: tuple[int, ...]
    phi: float
    sum_phi_relations: float
    includes: bool
    included: bool


@dataclass(frozen=True)
class RelationEdge:
    """One relation in a :class:`~pyphi.visualize.projection.CESProjection`.

    Attributes
    ----------
    relata : tuple of int
        The distinctions in the relation, by their ``DistinctionNode.id``.
    degree : int
        The number of distinctions.
    phi : float
        φ_r of the relation.
    overlap : tuple of int
        Units of the relation's purview, by index.
    """

    relata: tuple[int, ...]
    degree: int
    phi: float
    overlap: tuple[int, ...]


@dataclass(frozen=True)
class EndpointNode:
    """One cause or effect in a :class:`~pyphi.visualize.projection.CESProjection`.

    Attributes
    ----------
    id : int
        Position in ``CESProjection.endpoints``: twice the ``distinction_id`` for a
        cause, and one more for an effect.
    distinction_id : int
        The distinction, by its ``DistinctionNode.id``.
    direction : str
        ``"cause"`` or ``"effect"``.
    purview : tuple of int
        Units of the purview, by index.
    specified_state : tuple of int or None
        The state that the distinction specifies for those units. ``None`` under IIT 3.0.
    phi : float
        φ of the cause or effect.
    label : str
        Labels of the units, in upper case for ON and lower case for OFF in the specified
        state.
    """

    id: int
    distinction_id: int
    direction: str
    purview: tuple[int, ...]
    specified_state: tuple[int, ...] | None
    phi: float
    label: str


@dataclass(frozen=True)
class RelationFaceEdge:
    """One relation face in a :class:`~pyphi.visualize.projection.CESProjection`.

    Attributes
    ----------
    endpoints : tuple of int
        The causes and effects that overlap, by their ``EndpointNode.id``.
    degree : int
        The number of causes and effects.
    phi : float
        φ_r of the relation that the face belongs to.
    overlap : tuple of int
        Units that all of their purviews contain, by index.
    """

    endpoints: tuple[int, ...]
    degree: int
    phi: float
    overlap: tuple[int, ...]


@dataclass(frozen=True)
class InclusionOrder:
    """Which distinctions include which others.

    One distinction includes another if its units (of the mechanism, or of both purviews)
    are all those of the other and at least one more. Distinctions are given by their
    ``DistinctionNode.id``.

    Attributes
    ----------
    covers : tuple of tuple of int
        For each distinction, those that it includes directly, with no third distinction
        in between.
    rank : tuple of int
        For each distinction, the length of the longest series of distinctions below it,
        each including the next; 0 if it includes none.
    size : tuple of int
        For each distinction, the number of units compared.
    """

    covers: tuple[tuple[int, ...], ...]
    rank: tuple[int, ...]
    size: tuple[int, ...]


@dataclass(frozen=True)
class CESProjection:
    """A cause-effect structure as plain numbers and labels, ready to be drawn.

    :func:`project_ces` returns this.

    Attributes
    ----------
    nodes : tuple of DistinctionNode
        The distinctions.
    edges : Sequence of RelationEdge
        The relations, or the strongest of them if ``max_relations`` in
        :func:`project_ces` is lower than their number.
    mechanism_inclusion : InclusionOrder
        Which distinctions include which others, comparing the units of their mechanisms.
    purview_union_inclusion : InclusionOrder
        The same, comparing the units of their cause and effect purviews combined.
    unit_labels : UnitLabels
        Labels of the units.
    endpoints : tuple of EndpointNode
        The cause and the effect of each distinction: those of distinction ``i`` are at
        positions ``2*i`` and ``2*i + 1``.
    faces : Sequence of RelationFaceEdge
        The faces of the relations in ``edges``.
    degree_spectrum : dict of int to tuple of int and float
        For each degree, the number of relations and the sum of their φ_r.
    pair_sum_phi : Sequence of Sequence of float or None
        ``pair_sum_phi[i][j]`` is the sum of φ_r over the relations that contain both
        distinction ``i`` and distinction ``j``. ``pair_sum_phi[i][i]`` is the φ_r of the
        relation of distinction ``i`` with itself, or 0.
    related : Sequence of int or None
        The distinctions that have a relation with at least one other.

    Notes
    -----
    ``edges`` and ``faces`` can be limited to the strongest relations. All other
    attributes are computed from every relation. ``edges``, ``faces``, ``pair_sum_phi``
    and ``related`` are computed when they are first used (see :class:`LazyTuple`).

    If you construct a projection without ``pair_sum_phi`` or ``related``, the figures
    that need them take ``edges`` to be all the relations.
    """

    nodes: tuple[DistinctionNode, ...]
    edges: Sequence[RelationEdge]
    mechanism_inclusion: InclusionOrder
    purview_union_inclusion: InclusionOrder
    unit_labels: UnitLabels
    endpoints: tuple[EndpointNode, ...] = ()
    faces: Sequence[RelationFaceEdge] = ()
    degree_spectrum: dict[int, tuple[int, float]] = field(default_factory=dict)
    pair_sum_phi: Sequence[Sequence[float]] | None = None
    related: Sequence[int] | None = None

    @property
    def num_relations(self) -> int | None:
        """The number of relations in the whole structure.

        ``None`` if ``degree_spectrum`` is empty.
        """
        if not self.degree_spectrum:
            return None
        return sum(count for count, _ in self.degree_spectrum.values())

    def inclusion(self, order: str) -> InclusionOrder:
        """Return one of the two inclusion orders, by name.

        Parameters
        ----------
        order : {"mechanism", "purview_union"}
            ``"mechanism"`` for ``mechanism_inclusion``, ``"purview_union"`` for
            ``purview_union_inclusion``.

        Returns
        -------
        InclusionOrder
            The order.

        Raises
        ------
        ValueError
            If ``order`` is neither of these.
        """
        if order == "mechanism":
            return self.mechanism_inclusion
        if order == "purview_union":
            return self.purview_union_inclusion
        raise ValueError(f"unknown order {order!r}")


def _inclusion_order(unit_sets: Sequence[frozenset]) -> InclusionOrder:
    """Partial order by strict subset relation on unit sets.

    Encodes each unit set as a Python integer bitmask and sweeps elements in
    ascending cardinality order, maintaining each element's strict-descendant
    bitmask. Immediate covers are found in one descending-size pass over
    smaller elements, reducing transitive reduction from O(D³) to O(D² / w).
    """
    n = len(unit_sets)
    sizes = [len(s) for s in unit_sets]
    if n == 0:
        return InclusionOrder(covers=(), rank=(), size=())
    unit_bit: dict[Any, int] = {}
    masks: list[int] = []
    for s in unit_sets:
        mask = 0
        for u in s:
            bit = unit_bit.get(u)
            if bit is None:
                bit = 1 << len(unit_bit)
                unit_bit[u] = bit
            mask |= bit
        masks.append(mask)

    by_size: dict[int, list[int]] = {}
    for i, sz in enumerate(sizes):
        by_size.setdefault(sz, []).append(i)
    distinct_sizes = sorted(by_size)

    covers_list: list[tuple[int, ...]] = [()] * n
    rank_list: list[int] = [0] * n
    descendants: list[int] = [0] * n

    for pos, sz in enumerate(distinct_sizes):
        smaller_sizes = distinct_sizes[:pos]
        if not smaller_sizes:
            continue
        for a in by_size[sz]:
            mask_a = masks[a]
            covered = 0
            node_covers: list[int] = []
            max_child_rank = -1
            for sub_sz in reversed(smaller_sizes):
                for b in by_size[sub_sz]:
                    if (masks[b] & mask_a) == masks[b]:
                        bit_b = 1 << b
                        if not (covered & bit_b):
                            node_covers.append(b)
                            max_child_rank = max(max_child_rank, rank_list[b])
                            covered |= bit_b | descendants[b]
            node_covers.sort()
            covers_list[a] = tuple(node_covers)
            descendants[a] = covered
            if node_covers:
                rank_list[a] = max_child_rank + 1

    return InclusionOrder(
        covers=tuple(covers_list),
        rank=tuple(rank_list),
        size=tuple(sizes),
    )


def _unit_indices(units) -> tuple[int, ...]:
    """Sorted integer indices from an iterable of units (or bare ints)."""
    return tuple(sorted(getattr(u, "index", u) for u in units))


def _plain_label(indices, unit_labels) -> str:
    """Return the joined labels of the units, or the empty-set symbol for no units.

    The case of the letters is not changed to show the states of the units.
    """
    separator = config.infrastructure.label_separator
    return separator.join(map(str, unit_labels.indices2labels(indices))) or EMPTY_SET


def _endpoints(distinctions, unit_labels) -> tuple[EndpointNode, ...]:
    endpoints = []
    for i, d in enumerate(distinctions):
        for j, (direction, mice) in enumerate(
            (("cause", d.cause), ("effect", d.effect))
        ):
            purview = tuple(mice.purview)
            spec = mice.specified_state
            state = None if spec is None else tuple(spec.state)
            endpoints.append(
                EndpointNode(
                    id=2 * i + j,
                    distinction_id=i,
                    direction=direction,
                    purview=purview,
                    specified_state=state,
                    phi=float(mice.phi),
                    # Cased by the specified state, as RIA.purview_label is,
                    # but under the projection's own node labels. A purview
                    # with no specified state (IIT 3.0) is labeled by its
                    # units alone, joined as mechanism labels are.
                    label=(
                        _plain_label(purview, unit_labels)
                        if state is None
                        else unit_labels.label_string(purview, state)
                    ),
                )
            )
    return tuple(endpoints)


def _edges(relations, mechanism_to_id) -> tuple[RelationEdge, ...]:
    return tuple(
        RelationEdge(
            relata=tuple(sorted(mechanism_to_id[tuple(m)] for m in relation.mechanisms)),
            degree=len(relation),
            phi=float(relation.phi),
            overlap=_unit_indices(relation.purview),
        )
        for relation in relations
    )


def _faces(relations, mechanism_to_id) -> tuple[RelationFaceEdge, ...]:
    faces = []
    for relation in relations:
        for face in relation.faces:
            endpoint_ids = tuple(
                sorted(
                    2 * mechanism_to_id[tuple(relatum.mechanism)]
                    + (0 if relatum.direction.name == "CAUSE" else 1)
                    for relatum in face
                )
            )
            faces.append(
                RelationFaceEdge(
                    endpoints=endpoint_ids,
                    degree=len(face),
                    phi=float(face.phi),
                    overlap=_unit_indices(face.overlap),
                )
            )
    faces.sort(key=lambda f: (f.degree, f.endpoints, f.phi))
    return tuple(faces)


def _is_enumerable(relations) -> bool:
    """Whether the relation set can be iterated (it holds its relations)."""
    try:
        iter(relations)
    except TypeError:
        return False
    return True


def _generating_distinctions(relations):
    """The distinctions whose relations a closed-form relation set summarizes.

    Raises
    ------
    TypeError
        If the set is restricted to the relations of a Φ-fold, or does not
        say which distinctions generate it.
    """
    from pyphi.relations import AnalyticalFoldRelations

    generating = getattr(relations, "distinctions", None)
    if generating is None or isinstance(relations, AnalyticalFoldRelations):
        raise TypeError(
            f"cannot total the relations of a {type(relations).__name__} per "
            "pair of distinctions: it neither enumerates its relations nor "
            "is the complete relation set of its distinctions; project the "
            "parent structure or an induced substructure"
        )
    return generating


def _atom_groups(generating, mechanism_to_id):
    """Group distinctions by the atoms of their purview unions.

    An atom is a unit tagged with the state a distinction specifies for it.
    Each group lists, for the distinctions whose purview union contains the
    atom, the distinction's φ per unit of its purview union and its node id
    (None for a distinction that is not a node of the projection).
    """
    groups: dict[Any, list[tuple[float, int | None]]] = {}
    for distinction in generating:
        union = distinction.purview_union
        density = float(distinction.phi) / len(union)
        node_id = mechanism_to_id.get(tuple(distinction.mechanism))
        for atom in union:
            groups.setdefault(atom, []).append((density, node_id))
    return groups


def _pair_sums_enumerated(relations, mechanism_to_id) -> np.ndarray:
    n = len(mechanism_to_id)
    sums = np.zeros((n, n))
    for relation in relations:
        phi = float(relation.phi)
        ids = sorted(
            mechanism_to_id[mechanism]
            for mechanism in map(tuple, relation.mechanisms)
            if mechanism in mechanism_to_id
        )
        if len(relation) == 1:
            for i in ids:
                sums[i, i] += phi
            continue
        for a, i in enumerate(ids):
            for j in ids[a + 1 :]:
                sums[i, j] += phi
                sums[j, i] += phi
    return sums


def _pair_sums_closed_form(generating, mechanism_to_id) -> np.ndarray:
    """Pairwise relation sums from the distinctions, enumerating no relation.

    Notes
    -----
    Write U_d for the purview union of a distinction d as a set of atoms
    (units tagged with their specified states), q_d for φ_d divided by the
    size of U_d, and Z(n) for the distinctions whose U_d contains the atom
    n. A set S of two or more distinctions is a relation exactly when some
    Z(n) contains it, and its φ_r is the number of such atoms times the
    smallest q in S (Albantakis et al. 2023, S3 Text; the same structure
    that :class:`pyphi.relations.AnalyticalRelations` sums). The sum of φ_r
    over the relations that contain both i and j is therefore, per atom n
    shared by i and j, the sum of min(S) over the subsets S of Z(n) that
    contain both.

    Rank the m values of q in Z(n) in ascending order, v₀ ≤ … ≤ v_{m−1}, and
    let a be the lower of the two ranks of i and j. A subset containing both
    has its minimum at rank a when it holds no lower rank, and its other
    members are then drawn freely from the m − 2 − a higher ranks besides
    the pair's other member; or at a rank r < a, with the other members
    drawn freely from the m − 3 − r ranks above r besides the pair. The sum
    is ::

        v_a · 2**(m − 2 − a) + Σ_{r < a} v_r · 2**(m − 3 − r)

    which does not depend on the higher rank of the pair. Every term is
    non-negative. Each per-atom value is accumulated exactly and rounded
    once (:class:`pyphi.combinatorics.ScaledSum`), saturating to ``inf``
    beyond float64 range, and the per-atom values of a pair are then added
    as floats.
    """
    from pyphi.relations import Relation

    n = len(mechanism_to_id)
    sums = np.zeros((n, n))
    for distinction in generating:
        node_id = mechanism_to_id.get(tuple(distinction.mechanism))
        if node_id is not None:
            sums[node_id, node_id] = float(Relation([distinction]).phi)
    for members in _atom_groups(generating, mechanism_to_id).values():
        m = len(members)
        if m < 2:
            continue
        members.sort(key=operator.itemgetter(0))
        values = np.array([value for value, _ in members], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("a scaled sum requires finite values")
        # Single-pass O(m) prefix accumulation in exact integer arithmetic
        # aligned to 320 guard bits below the running maximum exponent
        # (matching ScaledSum's 256-bit guarantee on non-negative terms).
        mantissas, binary_exps = np.frexp(values)
        significands = np.ldexp(mantissas, 53).astype(np.int64).tolist()
        exps = binary_exps.tolist()
        shared = np.zeros(m)
        guard_bits = 320
        has_prefix = False
        prefix_int = 0
        prefix_top = 0
        prefix_low = 0
        for a in range(m - 1):
            sig = significands[a]
            if sig == 0:
                if prefix_int:
                    shared[a] = combinatorics.scaled_to_float(
                        *combinatorics._round_scaled(prefix_int, prefix_low)
                    )
                continue
            e_half = exps[a] + m - 3 - a
            if not has_prefix:
                has_prefix = True
                prefix_top = e_half
                prefix_low = e_half - guard_bits
                shared[a] = combinatorics.scaled_to_float(
                    float(mantissas[a]), e_half + 1
                )
                prefix_int = sig << (guard_bits - 53)
                if prefix_top > 1025:
                    shared[a + 1 : m - 1] = float("inf")
                    break
                continue
            if e_half > prefix_top:
                new_low = e_half - guard_bits
                shift = new_low - prefix_low
                prefix_int = (
                    prefix_int >> shift if shift < prefix_int.bit_length() else 0
                )
                prefix_top = e_half
                prefix_low = new_low
            offset = e_half - 53 - prefix_low
            if offset >= 0:
                term_int = sig << offset
            elif e_half > prefix_low:
                term_int = sig >> -offset
            else:
                term_int = 0
            shared[a] = combinatorics.scaled_to_float(
                *combinatorics._round_scaled(prefix_int + (term_int << 1), prefix_low)
            )
            prefix_int += term_int
            if prefix_top > 1025:
                shared[a + 1 : m - 1] = float("inf")
                break
        drawn = [
            (a, node_id) for a, (_, node_id) in enumerate(members) if node_id is not None
        ]
        ranks = [a for a, _ in drawn]
        ids = [node_id for _, node_id in drawn]
        k = len(ranks)
        upper = np.triu(np.broadcast_to(shared[ranks][:, None], (k, k)), k=1)
        sums[np.ix_(ids, ids)] += upper + upper.T
    return sums


def _pair_sum_phi(relations, mechanism_to_id) -> tuple[tuple[float, ...], ...]:
    """Σφ_r per pair of distinctions, over every relation of the structure.

    Entry ``[i][j]`` for ``i != j`` sums φ_r over the relations that contain
    both distinctions; entry ``[i][i]`` is the φ_r of the self-relation.
    """
    if _is_enumerable(relations):
        sums = _pair_sums_enumerated(relations, mechanism_to_id)
    else:
        sums = _pair_sums_closed_form(
            _generating_distinctions(relations), mechanism_to_id
        )
    return tuple(tuple(float(x) for x in row) for row in sums)


def _related(relations, mechanism_to_id) -> tuple[int, ...]:
    """Ids of the distinctions that share a relation with another one."""
    related: set[int] = set()
    if _is_enumerable(relations):
        for relation in relations:
            if len(relation) > 1:
                related.update(
                    mechanism_to_id[mechanism]
                    for mechanism in map(tuple, relation.mechanisms)
                    if mechanism in mechanism_to_id
                )
    else:
        # Two or more distinctions are related exactly when their purview
        # unions share an atom.
        groups = _atom_groups(_generating_distinctions(relations), mechanism_to_id)
        for members in groups.values():
            if len(members) > 1:
                related.update(node_id for _, node_id in members if node_id is not None)
    return tuple(sorted(related))


def _validated_max_relations(max_relations):
    if max_relations is None:
        return None
    if isinstance(max_relations, bool) or not isinstance(
        max_relations, (int, np.integer)
    ):
        raise TypeError(
            f"max_relations must be an integer or None, not {max_relations!r}"
        )
    if max_relations < 0:
        raise ValueError(f"max_relations must be 0 or more, not {max_relations}")
    return int(max_relations)


def project_ces(ces, unit_labels=None, max_relations=None) -> CESProjection:
    """Convert a cause-effect structure into plain numbers and labels, ready to be drawn.

    :func:`~pyphi.visualize.plot_ces` uses this. Call it to draw a structure in your own
    way.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.
    unit_labels : UnitLabels, optional
        Labels to use instead of those of the substrate.
    max_relations : int, optional
        How many relations to include in ``edges`` and ``faces``. If there are more,
        those with the highest φ_r are included. The default is 1000, unless the
        structure holds a list of its relations
        (:class:`~pyphi.relations.ConcreteRelations`), which are then all included. The
        sums in the result always cover every relation.

    Returns
    -------
    CESProjection
        The numbers and labels.

    Raises
    ------
    TypeError
        If ``ces`` is a Φ-fold, whose relations can contain distinctions outside it, or
        if ``max_relations`` is not an integer.
    ValueError
        If the structure has no distinctions, or ``max_relations`` is negative.

    Examples
    --------
    >>> from pyphi import examples
    >>> projection = project_ces(examples.grid3_system().ces())
    >>> [node.mechanism for node in projection.nodes]
    [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    """
    if not getattr(ces, "relation_closed", True):
        raise TypeError(
            "cannot project a view that is not relation-closed (e.g. a PhiFold, "
            "whose relations may reference distinctions outside it); project "
            "the parent structure or an induced substructure, or use "
            "highlight_phi_fold to visualize a fold"
        )
    max_relations = _validated_max_relations(max_relations)
    distinctions = list(ces.distinctions)
    if not distinctions:
        raise ValueError(
            "cannot plot a cause-effect structure with no distinctions "
            "(no mechanism specifies an irreducible cause and effect)"
        )
    if unit_labels is None:
        unit_labels = distinctions[0].unit_labels
    mechanism_to_id = {tuple(d.mechanism): i for i, d in enumerate(distinctions)}
    relations = ces.relations
    if max_relations is None and not _is_enumerable(relations):
        max_relations = DEFAULT_MAX_ANALYTICAL_RELATIONS
    # The strongest relations are selected once, when the edges or the faces
    # are first read, and shared by both.
    strongest = LazyTuple(lambda: relations.strongest(k=max_relations))
    mechanism_inclusion = _inclusion_order(
        tuple(frozenset(d.mechanism) for d in distinctions)
    )
    # Purview unions as index sets, from the purviews directly: the
    # projection needs only unit indices, and IIT 3.0 distinctions carry no
    # specified states for their purview units.
    unions = tuple(
        frozenset(d.cause_purview) | frozenset(d.effect_purview) for d in distinctions
    )
    purview_union_inclusion = _inclusion_order(unions)
    sums = relations.sum_phi_by_distinction(distinctions)
    included_ids = {b for cov in purview_union_inclusion.covers for b in cov}
    nodes = tuple(
        DistinctionNode(
            id=i,
            mechanism=tuple(d.mechanism),
            label=unit_labels.label_string(d.mechanism, d.mechanism_state),
            cause_purview=tuple(d.cause_purview),
            effect_purview=tuple(d.effect_purview),
            mechanism_state=tuple(d.mechanism_state),
            phi=float(d.phi),
            sum_phi_relations=sums[i],
            includes=bool(purview_union_inclusion.covers[i]),
            included=i in included_ids,
        )
        for i, d in enumerate(distinctions)
    )
    return CESProjection(
        nodes=nodes,
        edges=LazyTuple(lambda: _edges(strongest, mechanism_to_id)),
        mechanism_inclusion=mechanism_inclusion,
        purview_union_inclusion=purview_union_inclusion,
        unit_labels=unit_labels,
        endpoints=_endpoints(distinctions, unit_labels),
        faces=LazyTuple(lambda: _faces(strongest, mechanism_to_id)),
        degree_spectrum=relations.degree_spectrum(),
        pair_sum_phi=LazyTuple(lambda: _pair_sum_phi(relations, mechanism_to_id)),
        related=LazyTuple(lambda: _related(relations, mechanism_to_id)),
    )
