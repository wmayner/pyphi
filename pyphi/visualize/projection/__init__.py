"""Pure projection of IIT result objects into plot-ready data.

This package is the only part of :mod:`pyphi.visualize` that touches
result-object internals (:class:`Distinction`, :class:`Relation`). It imports
no plotting libraries; renderers consume the dataclasses defined here.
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
"""Relations rendered when ``max_relations`` is None and the relation set is
not enumerable (the analytical backend): the strongest this-many by φ_r."""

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
    """A read-only sequence whose items are computed on first use.

    Reading it in any way (indexing, iterating, taking its length, comparing
    it) calls ``factory`` once and keeps the resulting tuple. A projection
    carries its relation data in this form, so a view that never reads the
    relations never pays for them.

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
    """Plot-ready data for one distinction."""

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
    """Plot-ready data for one relation."""

    relata: tuple[int, ...]
    degree: int
    phi: float
    overlap: tuple[int, ...]


@dataclass(frozen=True)
class EndpointNode:
    """Plot-ready data for one side (cause or effect) of a distinction."""

    id: int
    distinction_id: int
    direction: str
    purview: tuple[int, ...]
    specified_state: tuple[int, ...] | None
    phi: float
    label: str


@dataclass(frozen=True)
class RelationFaceEdge:
    """Plot-ready data for one relation face (any degree)."""

    endpoints: tuple[int, ...]
    degree: int
    phi: float
    overlap: tuple[int, ...]


@dataclass(frozen=True)
class InclusionOrder:
    """An inclusion partial order over distinctions.

    ``covers[i]`` lists the node ids that node ``i`` directly down-includes
    (the transitive reduction); ``rank[i]`` is the length of the longest
    down-chain below ``i`` (minimal elements have rank 0, the "whole"
    distinction the maximum), so it is monotonic in the partial order and
    suitable as a vertical layout coordinate. ``size[i]`` is the cardinality
    of the underlying unit set, an alternative vertical coordinate that
    leaves gaps at sizes with no distinctions.
    """

    covers: tuple[tuple[int, ...], ...]
    rank: tuple[int, ...]
    size: tuple[int, ...]


@dataclass(frozen=True)
class CESProjection:
    """Everything a renderer needs to draw a cause-effect structure.

    Two inclusion orders are carried: ``mechanism_inclusion`` orders
    distinctions by strict subset relation on their mechanisms (the
    region/location order of Haun & Tononi 2019, Fig 9), and
    ``purview_union_inclusion`` by strict subset relation on the unions of
    their cause and effect purviews.

    ``endpoints`` carries one node per distinction side, interleaved so
    that ``endpoints[2 * d + 0]`` is distinction ``d``'s cause and
    ``endpoints[2 * d + 1]`` its effect. ``faces`` carries the relation
    faces at every degree present, referencing endpoints by id; renderers
    choose how to draw each degree.

    Two kinds of relation data are carried, and they answer different
    questions. ``edges`` and ``faces`` hold individual relations, and are
    limited to the strongest ``max_relations`` of :func:`project_ces`; only
    the hypergraph view draws them. ``sum_phi_relations`` on each node,
    ``degree_spectrum``, ``pair_sum_phi`` and ``related`` are totals over
    every relation of the structure, whatever that limit is.

    ``pair_sum_phi[i][j]`` is, for ``i != j``, the sum of φ_r over the
    relations that contain both distinction ``i`` and distinction ``j``, and
    ``pair_sum_phi[i][i]`` is the φ_r of distinction ``i``'s self-relation
    (0 if it has none). ``related`` lists the ids of the distinctions that
    share a relation with at least one other distinction. Both are None on a
    projection assembled by hand without them; the matrix and scatter views
    then derive them from ``edges``, taken to be every relation.

    :func:`project_ces` supplies ``edges``, ``faces``, ``pair_sum_phi`` and
    ``related`` as :class:`LazyTuple` instances, each computed when a
    renderer first reads it.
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
        """The number of relations in the whole structure, from the degree
        spectrum; None when the projection carries no spectrum."""
        if not self.degree_spectrum:
            return None
        return sum(count for count, _ in self.degree_spectrum.values())

    def inclusion(self, order: str) -> InclusionOrder:
        """The inclusion order named by ``order``.

        Parameters
        ----------
        order : str
            ``"mechanism"`` or ``"purview_union"``.

        Returns
        -------
        InclusionOrder

        Raises
        ------
        ValueError
            If ``order`` is neither ``"mechanism"`` nor ``"purview_union"``.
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
    """The unit labels of ``indices`` joined by the configured separator,
    with no state casing; the empty-set symbol for no units."""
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
    """Project a :class:`~pyphi.models.ces.CauseEffectStructure` into plot-ready data.

    Parameters
    ----------
    ces : CauseEffectStructure
        The cause-effect structure to project. Must be relation-closed.
    unit_labels : UnitLabels, optional
        Labels for substrate units. Defaults to the labels carried by the first
        distinction.
    max_relations : int, optional
        Carry only the ``max_relations`` strongest relations as ``edges`` (and
        their ``faces``), in descending φ_r order. If None, carry every
        relation when the set is enumerable; when it is not (the analytical
        backend), carry the strongest ``DEFAULT_MAX_ANALYTICAL_RELATIONS``.
        The limit applies to ``edges`` and ``faces`` only: node marker sizes,
        the degree spectrum, ``pair_sum_phi`` and ``related`` are always
        computed over the full structure.

    Returns
    -------
    CESProjection
        Its ``edges``, ``faces``, ``pair_sum_phi`` and ``related`` are
        computed when first read, so a view that does not draw them does not
        pay for them.

    Raises
    ------
    TypeError
        If ``ces`` is not relation-closed (e.g. a :class:`PhiFold`, whose
        relations may reference distinctions outside it), or if
        ``max_relations`` is not an integer.
    ValueError
        If the structure has no distinctions, or ``max_relations`` is
        negative.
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
