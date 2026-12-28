"""Convert a cause-effect structure into the numbers and labels that a figure needs.

:func:`~pyphi.visualize.plot_ces` calls :func:`project_ces` and draws the result, a
:class:`CESProjection`. Use these directly to draw a structure in your own way. No
plotting package is needed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import permutations
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

from pyphi import combinatorics
from pyphi.labels import UnitLabels
from pyphi.relations import AnalyticalRelations
from pyphi.relations import Relations

if TYPE_CHECKING:
    from pyphi.models.ces import CauseEffectStructure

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
    "RelationEdge",
    "RelationFaceEdge",
    "project_ces",
]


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

    :func:`project_ces` returns this. What depends on the relations can take long to
    compute, so it is computed when it is first used.

    Attributes
    ----------
    nodes : tuple of DistinctionNode
        The distinctions.
    endpoints : tuple of EndpointNode
        The cause and the effect of each distinction: those of distinction ``i`` are at
        positions ``2*i`` and ``2*i + 1``.
    unit_labels : UnitLabels
        Labels of the units.
    mechanism_inclusion : InclusionOrder
        Which distinctions include which others, comparing the units of their mechanisms.
    purview_union_inclusion : InclusionOrder
        The same, comparing the units of their cause and effect purviews combined.
    relations : pyphi.relations.Relations
        The relations of the structure.
    max_relations : int or None
        How many of them ``edges`` and ``faces`` have at most. Everything else covers all
        of them.
    """

    nodes: tuple[DistinctionNode, ...]
    endpoints: tuple[EndpointNode, ...]
    unit_labels: UnitLabels
    mechanism_inclusion: InclusionOrder
    purview_union_inclusion: InclusionOrder
    relations: Relations
    max_relations: int | None = None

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

    @cached_property
    def _ids(self) -> dict[tuple[int, ...], int]:
        return {node.mechanism: node.id for node in self.nodes}

    @cached_property
    def _strongest(self) -> tuple[Any, ...]:
        return tuple(self.relations.strongest(k=self.max_relations))

    @cached_property
    def edges(self) -> tuple[RelationEdge, ...]:
        """The relations, or the ``max_relations`` strongest of them."""
        return tuple(
            RelationEdge(
                relata=tuple(sorted(self._ids[tuple(m)] for m in relation.mechanisms)),
                degree=len(relation),
                phi=float(relation.phi),
                overlap=tuple(sorted(unit.index for unit in relation.purview)),
            )
            for relation in self._strongest
        )

    @cached_property
    def faces(self) -> tuple[RelationFaceEdge, ...]:
        """The faces of the relations in ``edges``."""
        faces = [
            RelationFaceEdge(
                endpoints=tuple(
                    sorted(
                        2 * self._ids[tuple(relatum.mechanism)]
                        + (relatum.direction.name == "EFFECT")
                        for relatum in face
                    )
                ),
                degree=len(face),
                phi=float(face.phi),
                overlap=tuple(sorted(face.overlap)),
            )
            for relation in self._strongest
            for face in relation.faces
        ]
        # numerics: exact — the key has no φ.
        return tuple(sorted(faces, key=lambda f: (f.degree, f.endpoints)))

    @property
    def num_relations(self) -> int:
        """The number of relations in the whole structure."""
        return self.relations.num_relations()

    @cached_property
    def degree_spectrum(self) -> dict[int, tuple[int, float]]:
        """For each degree, the number of relations and the sum of their φ_r."""
        return self.relations.degree_spectrum()

    @cached_property
    def pair_sum_phi(self) -> np.ndarray:
        """The sum of φ_r over the relations that contain two given distinctions.

        Entry ``[i, j]`` is that for distinctions ``i`` and ``j``. Entry ``[i, i]`` is
        the φ_r of the relation of distinction ``i`` with itself, or 0.
        """
        sums = np.zeros((len(self.nodes), len(self.nodes)))
        if isinstance(self.relations, AnalyticalRelations):
            for relation in self.relations.self_relations:
                (mechanism,) = relation.mechanisms
                sums[self._ids[tuple(mechanism)], self._ids[tuple(mechanism)]] = float(
                    relation.phi
                )
            for mechanisms, shared in _pair_sums_by_atom(self.relations.distinctions):
                ids = [self._ids[mechanism] for mechanism in mechanisms]
                sums[np.ix_(ids, ids)] += shared
        else:
            for relation in self.relations.materialize():
                ids = [self._ids[tuple(m)] for m in relation.mechanisms]
                for pair in permutations(ids, 2) if len(ids) > 1 else [ids * 2]:
                    sums[*pair] += float(relation.phi)
        return sums

    @cached_property
    def related(self) -> frozenset[int]:
        """The distinctions that have a relation with at least one other."""
        with_others = self.pair_sum_phi > 0
        np.fill_diagonal(with_others, False)
        return frozenset(np.flatnonzero(with_others.any(axis=1)).tolist())


def _inclusion_order(unit_sets: Sequence[frozenset[int]]) -> InclusionOrder:
    """Return which sets of units include which others."""
    n = len(unit_sets)
    # Sets as integers, with one bit for each unit.
    masks = [sum(1 << unit for unit in units) for units in unit_sets]
    by_size = sorted(range(n), key=lambda i: len(unit_sets[i]))
    covers: list[tuple[int, ...]] = [()] * n
    rank = [0] * n
    below = [0] * n  # everything that a set includes, with one bit for each set
    for position, a in enumerate(by_size):
        found: list[int] = []
        # The larger sets come first, so what lies below them is known when it is met.
        for b in reversed(by_size[:position]):
            if (
                masks[b] & ~masks[a] == 0
                and masks[b] != masks[a]
                and not below[a] >> b & 1
            ):
                found.append(b)
                below[a] |= 1 << b | below[b]
        covers[a] = tuple(sorted(found))
        rank[a] = max((rank[b] + 1 for b in found), default=0)
    return InclusionOrder(tuple(covers), tuple(rank), tuple(map(len, unit_sets)))


def _endpoints(
    distinctions: Iterable[Any], unit_labels: UnitLabels
) -> tuple[EndpointNode, ...]:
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
                    # Under IIT 3.0 there is no specified state to show.
                    label=unit_labels.label_string(purview, state),
                )
            )
    return tuple(endpoints)


def _pair_sums_by_atom(
    distinctions: Iterable[Any],
) -> Iterable[tuple[list[tuple[int, ...]], np.ndarray]]:
    """Return the sums of φ_r by pair of distinctions, without listing the relations.

    There is one item for each unit in a state that any distinction specifies: the
    mechanisms of these distinctions, and the part of the sums that is due to this unit.

    Notes
    -----
    A set of two or more distinctions is a relation if all of them specify the same state
    of at least one unit. Its φ_r is the number of these units times the lowest density
    among the distinctions, which is φ_d divided by the number of units in both purviews
    together (Albantakis et al. 2023, S3 Text). So each unit contributes to the sum for a
    pair the lowest density of every set of distinctions that contains the pair and
    specifies the unit.

    Take the densities of the m distinctions that specify a unit in ascending order, and
    let v_k be the one with k lower ones. The lowest density of a set is the sum of the
    steps v_k − v_(k − 1) up to it. A step is part of it if the set has only members from
    k on, and 2^(m − k − 2) such sets contain a given pair. The sum for a pair therefore
    has the steps up to its lower member, each times this number. It is computed exactly
    and rounded once.
    """
    groups: dict[Any, list[tuple[float, tuple[int, ...]]]] = defaultdict(list)
    for d in distinctions:
        for atom in d.purview_union:
            groups[atom].append(
                (float(d.phi) / len(d.purview_union), tuple(d.mechanism))
            )
    for members in groups.values():
        members.sort()
        m = len(members)
        shared, total, previous = np.zeros((m, m)), 0, 0
        for k, (density, _) in enumerate(members[:-1]):
            units = combinatorics._density_units(density)
            total += (units - previous) << (m - k - 2)
            previous = units
            shared[k, k + 1 :] = combinatorics._rounded_total(total, 1)
        yield [mechanism for _, mechanism in members], shared + shared.T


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


def project_ces(
    ces: CauseEffectStructure,
    unit_labels: UnitLabels | None = None,
    max_relations: int | None = None,
) -> CESProjection:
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
    if not ces.relation_closed:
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
        unit_labels = cast(UnitLabels, distinctions[0].unit_labels)
    if max_relations is None and isinstance(ces.relations, AnalyticalRelations):
        max_relations = DEFAULT_MAX_ANALYTICAL_RELATIONS
    # Not from ``purview_union``, whose units have states, which IIT 3.0 doesn't specify.
    purview_union_inclusion = _inclusion_order(
        [frozenset(d.cause_purview) | frozenset(d.effect_purview) for d in distinctions]
    )
    included = {b for covered in purview_union_inclusion.covers for b in covered}
    sums = ces.relations.sum_phi_by_distinction(distinctions)
    return CESProjection(
        nodes=tuple(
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
                included=i in included,
            )
            for i, d in enumerate(distinctions)
        ),
        endpoints=_endpoints(distinctions, unit_labels),
        unit_labels=unit_labels,
        mechanism_inclusion=_inclusion_order(
            [frozenset(d.mechanism) for d in distinctions]
        ),
        purview_union_inclusion=purview_union_inclusion,
        relations=ces.relations,
        max_relations=max_relations,
    )
