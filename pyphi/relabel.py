# relabel.py
"""Renumber the units in a result.

The functions here give each unit a new index everywhere in a result: in
mechanisms, purviews, partitions, states and repertoires. No value of φ
changes. This makes it possible to compare results whose units are numbered
differently, such as those of a substrate and of the same substrate with its
units in another order.

:meth:`CauseEffectStructure.relabel()
<pyphi.models.ces.CauseEffectStructure.relabel>` renumbers a whole structure.

Everything that ties with a result is renumbered, too, and listed in the order in
which an analysis with the new indices would list it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from numbers import Integral
from typing import overload

import numpy as np

from pyphi.models.ces import CauseEffectStructure
from pyphi.models.ces import StructureView
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.frozen import set_fields
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import Part
from pyphi.models.sia import NullSystemIrreducibilityAnalysis
from pyphi.models.sia import SystemIrreducibilityAnalysis
from pyphi.models.state_specification import StateSpecification
from pyphi.partition import joint_partition_place
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from pyphi.relations import NullRelations
from pyphi.relations import Relation
from pyphi.scope import AxisScope
from pyphi.scope import CESScope


def _argsorted_map(indices, mapping):
    """Return the new indices in ascending order, and the order that sorts them.

    The order also puts a state tuple aligned with ``indices`` in the new order.
    """
    mapped = [mapping[i] for i in indices]
    order = sorted(range(len(mapped)), key=lambda k: mapped[k])
    return tuple(mapped[k] for k in order), order


def _reorder(aligned, order):
    if aligned is None:
        return None
    return tuple(aligned[k] for k in order)


def _transpose(array, purview_order, mapping):
    """Return a repertoire with its axes in the order of the new indices.

    The array has an axis for each unit of the purview, of the system, or of the
    substrate, in ascending order of index. In the last case the axes of units
    outside the system have length 1. Scalars and ``None`` are returned as they
    are. ``mapping`` has exactly the units of the system.
    """
    if array is None:
        return None
    array = np.asarray(array)
    if array.ndim == 0:
        return array
    if array.ndim == len(purview_order):
        return np.transpose(array, axes=purview_order)
    if array.ndim == len(mapping):
        old_indices = sorted(mapping)
        axes = sorted(range(len(old_indices)), key=lambda k: mapping[old_indices[k]])
        return np.transpose(array, axes=axes)
    if (
        array.ndim > len(mapping)
        and all(0 <= i < array.ndim for i in (*mapping, *mapping.values()))
        and all(size == 1 or i in mapping for i, size in enumerate(array.shape))
    ):
        # Place each system axis at its new substrate index. The remaining
        # slots are interchangeable singleton axes for the background.
        return np.moveaxis(array, tuple(mapping), tuple(mapping.values()))
    raise NotImplementedError(
        f"cannot relabel an array of ndim {array.ndim} over a purview of "
        f"size {len(purview_order)} in a system of {len(mapping)} units"
    )


def _state_order(specification):
    """Return a key that orders the states of a purview as an analysis does."""
    return specification.state[::-1]


def _partition_order(ria):
    """Return a key that orders the partitions of a mechanism as an analysis does."""
    position = {unit: 1 << i for i, unit in enumerate(ria.purview)}
    kept = {
        unit: sum(position[other] for other in part.purview)
        for part in ria.partition
        for unit in part.mechanism
    }
    return joint_partition_place([kept[u] for u in ria.mechanism], len(ria.purview))


def _pair_order(sia):
    """Return a key that orders tied states of a system as an analysis does."""
    state = sia.system_state
    specified = () if state is None else (state.cause, state.effect)
    return [_state_order(spec) for spec in specified if spec is not None]


class _Renumbering:
    """The new index of each unit of a system, and the labels of these indices.

    The methods give a result and what ties with it the new indices. An object that
    several parts of a result have in common is renumbered only once.
    """

    def __init__(self, mapping, unit_labels):
        self.mapping = mapping
        self.unit_labels = unit_labels
        self._specifications = {}

    @classmethod
    def of(cls, part, mapping, unit_labels=None):
        """By default, each new index has the label that ``part`` has for it."""
        if unit_labels is None:
            unit_labels = _new_labels(mapping, part.unit_labels)
        return cls(mapping, unit_labels)

    def units(self, units):
        return tuple(sorted([self.mapping[unit] for unit in units]))

    # ---- specified states ----

    def specification(self, spec):
        if spec is None:
            return None
        if id(spec) not in self._specifications:
            ties = spec._ties or ()
            new = {id(tie): self._specification(tie) for tie in (spec, *ties)}
            tied = tuple(sorted((new[id(tie)] for tie in ties), key=_state_order))
            for each in new.values():
                # It is None if there are no ties, and empty if that isn't known.
                set_fields(each, _ties=tied if ties else spec._ties)
            self._specifications |= new
        return self._specifications[id(spec)]

    def _specification(self, spec):
        purview, order = _argsorted_map(spec.purview, self.mapping)
        return StateSpecification(
            direction=spec.direction,
            purview=purview,
            state=_reorder(spec.state, order),  # pyright: ignore[reportArgumentType]  # None only if input state is None
            intrinsic_specification=spec.intrinsic_specification,
            repertoire=_transpose(spec.repertoire, order, self.mapping),  # pyright: ignore[reportArgumentType]  # None only if input is None
            unconstrained_repertoire=_transpose(  # pyright: ignore[reportArgumentType]  # None only if input is None
                spec.unconstrained_repertoire, order, self.mapping
            ),
            runner_up_state=_reorder(spec.runner_up_state, order),
            runner_up_intrinsic_specification=spec.runner_up_intrinsic_specification,
            unit_labels=self.unit_labels,
        )

    def system_state(self, system_state):
        if system_state is None:
            return None
        return dataclasses.replace(
            system_state,
            cause=self.specification(system_state.cause),
            effect=self.specification(system_state.effect),
        )

    # ---- partitions ----

    def joint_partition(self, partition):
        parts = [
            Part(self.units(part.mechanism), self.units(part.purview), self.unit_labels)
            for part in partition
        ]
        if type(partition) is JointPartition:
            # The order of `pyphi.partition.all_joint_partitions`.
            parts.sort(key=lambda part: (not part.mechanism, part.mechanism[-1:]))
        return type(partition)(*parts, unit_labels=self.unit_labels)

    def partition(self, partition):
        """Renumber a partition of a system, or of a mechanism and purview."""
        if partition is None:
            return None
        if isinstance(partition, JointPartition):
            return self.joint_partition(partition)
        if isinstance(partition, NullCut):
            return NullCut(self.units(partition.indices), self.unit_labels)
        if hasattr(partition, "relabel"):
            indices = tuple(self.mapping[i] for i in partition.unit_indices)
            return partition.relabel(indices, self.unit_labels)
        raise NotImplementedError(
            f"cannot relabel a system partition of type {type(partition).__name__}"
        )

    # ---- mechanisms ----

    def analysis(self, ria):
        """Renumber an analysis, or a maximally irreducible cause or effect."""
        new = {}
        # The analyses that tie, by purview, then by state, then by partition.
        purviews = []
        for tied_purview in getattr(ria, "purview_ties", (ria,)):
            states = []
            for tied_state in tied_purview.state_ties:
                partitions = {
                    id(tie): self._analysis(tie) for tie in tied_state.partition_ties
                }
                new |= partitions
                states.append(_in_order(partitions.values(), _partition_order))
            purviews.append(
                _in_order(states, lambda tied: _state_order(tied[0].specified_state))
            )
        purviews = _in_order(
            purviews, lambda tied: (len(tied[0][0].purview), tied[0][0].purview)
        )
        # A search chooses the first of each.
        purview_ties = {"_purview_ties": _ties(tied[0][0] for tied in purviews)}
        if not hasattr(ria, "purview_ties"):
            purview_ties = {}
        for states in purviews:
            state_ties = _ties(partitions[0] for partitions in states)
            for partitions in states:
                partition_ties = _ties(partitions)
                for each in partitions:
                    set_fields(
                        each,
                        _state_ties=state_ties,
                        _partition_ties=partition_ties,
                        **purview_ties,
                    )
        return new[id(ria)]

    def _analysis(self, ria):
        mechanism, mechanism_order = _argsorted_map(ria.mechanism, self.mapping)
        purview, purview_order = _argsorted_map(ria.purview, self.mapping)
        return dataclasses.replace(
            ria,
            mechanism=mechanism,
            purview=purview,
            partition=self.partition(ria.partition),
            repertoire=_transpose(ria.repertoire, purview_order, self.mapping),
            partitioned_repertoire=_transpose(
                ria.partitioned_repertoire, purview_order, self.mapping
            ),
            specified_state=self.specification(ria.specified_state),
            mechanism_state=_reorder(ria.mechanism_state, mechanism_order),
            current_state=_reorder(ria.current_state, purview_order),
            unit_labels=self.unit_labels,
        )

    def distinction(self, distinction):
        return Distinction(
            mechanism=self.units(distinction.mechanism),
            cause=self.analysis(distinction.cause),
            effect=self.analysis(distinction.effect),
        )

    # ---- systems ----

    def system_analysis(self, sia):
        ties = getattr(sia, "_ties", ())
        new = {id(tie): self._system_analysis(tie) for tie in (sia, *ties)}
        tied = tuple(_in_order((new[id(tie)] for tie in ties), _pair_order))
        for each in new.values():
            each.set_ties(tied)
        return new[id(sia)]

    def _system_analysis(self, sia):
        unit_indices, order = _argsorted_map(sia.unit_indices, self.mapping)
        renumbered = {
            "state_tie": _relabel_state_tie(sia.state_tie, order),
            "system_state": self.system_state(sia.system_state),
            "system_fingerprint": sia.system_fingerprint
            if all(i == j for i, j in self.mapping.items())
            else None,
            "search_domain": sia.search_domain,
            "current_state": _reorder(sia.current_state, order),
            "unit_indices": unit_indices,
            "unit_labels": self.unit_labels,
        }
        if isinstance(sia, NullSystemIrreducibilityAnalysis):
            # The null constructor supplies its own cut and empty directions.
            return NullSystemIrreducibilityAnalysis(
                **renumbered,
                phi=sia.phi,
                reasons=sia.reasons,
                specified_state_certified=sia.specified_state_certified,
                pre_specificity_phi=sia.pre_specificity_phi,
                config=sia.config,
                provenance=sia.provenance,
            )
        runner_up = sia.runner_up
        if runner_up is not None:
            runner_up = dataclasses.replace(
                runner_up, partition=self.partition(runner_up.partition)
            )
        return dataclasses.replace(
            sia,
            phi=sia.signed_phi,
            normalized_phi=sia.signed_normalized_phi,
            signed_phi=sia.signed_phi,
            signed_normalized_phi=sia.signed_normalized_phi,
            partition=self.partition(sia.partition),
            cause=None if sia.cause is None else self.analysis(sia.cause),
            effect=None if sia.effect is None else self.analysis(sia.effect),
            runner_up=runner_up,
            **renumbered,
        )


def _in_order(ties, key):
    """Return a list of the ties in order. Only several of them need the key."""
    ties = list(ties)
    return sorted(ties, key=key) if len(ties) > 1 else ties


def _ties(ties):
    """Return the ties as an analysis records them: ``None`` if there is only one."""
    ties = tuple(ties)
    return ties if len(ties) > 1 else None


def _relabel_state_tie(tie, order):
    """Return the record of a tie between states of a system, in the new order."""
    if tie is None:
        return None

    def moved(pair):
        return _reorder(pair[0], order), _reorder(pair[1], order)

    def in_order(pairs):
        def key(pair):
            return [state[::-1] for state in pair if state is not None]

        return tuple(sorted(map(moved, pairs), key=key))

    return dataclasses.replace(
        tie,
        alternatives=in_order(tie.alternatives),
        maximizers=in_order(tie.maximizers),
        selected=moved(tie.selected) if tie.selected is not None else None,
    )


def relabel_state_specification(spec, mapping, unit_labels=None):
    """Return a specified state with its units renumbered.

    Parameters
    ----------
    spec : StateSpecification or None
        The specified state.
    mapping : Mapping[int, int]
        The new index of each unit of the system, keyed by its current index.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index.

    Returns
    -------
    StateSpecification or None
        The renumbered specified state, or ``None`` if ``spec`` is ``None``.
    """
    if spec is None:
        return None
    return _Renumbering.of(spec, mapping, unit_labels).specification(spec)


def relabel_system_state(system_state, mapping, unit_labels=None):
    """Return the specified states of a system with its units renumbered.

    Parameters
    ----------
    system_state : SystemStateSpecification or None
        The specified cause and effect states.
    mapping : Mapping[int, int]
        The new index of each unit of the system, keyed by its current index.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index.

    Returns
    -------
    SystemStateSpecification or None
        The renumbered specified states, or ``None`` if ``system_state`` is
        ``None``.
    """
    if system_state is None:
        return None
    specified = system_state.cause or system_state.effect
    return _Renumbering.of(specified, mapping, unit_labels).system_state(system_state)


def relabel_joint_partition(partition, mapping, unit_labels=None):
    """Return a partition of a mechanism and purview with its units renumbered.

    Parameters
    ----------
    partition : JointPartition or None
        The partition.
    mapping : Mapping[int, int]
        The new index of each unit in it, keyed by its current index.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index.

    Returns
    -------
    JointPartition or None
        The renumbered partition, of the same class, or ``None`` if ``partition``
        is ``None``.
    """
    if partition is None:
        return None
    return _Renumbering.of(partition, mapping, unit_labels).joint_partition(partition)


def relabel_ria(ria, mapping, unit_labels=None):
    """Return an analysis of a mechanism and purview with its units renumbered.

    Parameters
    ----------
    ria : RepertoireIrreducibilityAnalysis
        The analysis, which can also be a maximally irreducible cause or effect.
    mapping : Mapping[int, int]
        The new index of each unit of the system, keyed by its current index.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The renumbered analysis, of the same type and with the same φ.
    """
    return _Renumbering.of(ria, mapping, unit_labels).analysis(ria)


def relabel_distinction(distinction, mapping, unit_labels=None):
    """Return a distinction with its units renumbered.

    Parameters
    ----------
    distinction : Distinction
        The distinction.
    mapping : Mapping[int, int]
        The new index of each unit of the system, keyed by its current index.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index.

    Returns
    -------
    Distinction
        The renumbered distinction, with the same φ_d.
    """
    return _Renumbering.of(distinction, mapping, unit_labels).distinction(distinction)


def _relabel_relations(relations, new_by_old, distinctions):
    if isinstance(relations, NullRelations):
        return relations
    if isinstance(relations, ConcreteRelations):
        return ConcreteRelations(
            Relation(new_by_old[d] for d in relation) for relation in relations
        )
    if isinstance(relations, AnalyticalRelations):
        return AnalyticalRelations(distinctions)
    raise TypeError(f"cannot relabel relations of type {type(relations).__name__}")


def _coerce_mapping(mapping):
    """Return ``mapping`` as a dict from old index to new index.

    A sequence of indices is read as a permutation: entry ``i`` is the new
    index of old index ``i``. A sequence of pairs is read as mapping items.
    """
    if isinstance(mapping, Mapping):
        return dict(mapping)
    items = list(mapping)
    if items and all(isinstance(item, Integral) for item in items):
        return dict(enumerate(items))
    return dict(items)


def _validate_mapping(mapping, indices):
    """Return the mapping as a dictionary with only the units in ``indices``.

    Raises
    ------
    ValueError
        If the mapping leaves out one of them, or gives two units the same new
        index.
    """
    mapping = _coerce_mapping(mapping)
    if not set(mapping) >= set(indices):
        raise ValueError(f"mapping must cover all units, {tuple(indices)}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("mapping must be injective")
    # Restrict to the system's own indices so array-axis order is
    # well-defined for system-shaped repertoires.
    return {i: mapping[i] for i in indices}


def _new_labels(mapping, unit_labels):
    """Return the labels of the new indices in ``mapping``.

    Raises
    ------
    ValueError
        If one of them has no label.
    """
    if unit_labels is None:
        return None
    new = tuple(sorted(mapping.values()))
    missing = sorted(set(new) - set(unit_labels.unit_indices))
    if missing:
        raise ValueError(
            f"the new indices {missing} have no label; pass unit_labels= with a "
            "label for each new index"
        )
    return unit_labels._only(new)


def relabel_sia(sia, mapping, unit_labels=None):
    """Return a system irreducibility analysis with its units renumbered.

    Parameters
    ----------
    sia : SystemIrreducibilityAnalysis
        An analysis under IIT 4.0.
    mapping : Mapping[int, int] or Sequence[int]
        The new index of each unit, keyed by its current index, or a permutation
        whose entry ``i`` is the new index of unit ``i``. Units outside the
        system may be included, and are ignored.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index. They are needed if
        some new index has no label at present.

    Returns
    -------
    SystemIrreducibilityAnalysis
        The renumbered analysis, with the same φₛ.

    Raises
    ------
    NotImplementedError
        If ``sia`` is an analysis under IIT 3.0.
    ValueError
        If ``mapping`` leaves out a unit of the system, or gives two units the
        same new index, or a new index has no label.
    """
    if not isinstance(sia, SystemIrreducibilityAnalysis):
        raise NotImplementedError(
            "relabel supports IIT 4.0 system irreducibility analyses; got "
            f"{type(sia).__name__}"
        )
    mapping = _validate_mapping(mapping, sia.unit_indices)
    unit_labels = _new_labels(
        mapping, sia.unit_labels if unit_labels is None else unit_labels
    )
    return _Renumbering(mapping, unit_labels).system_analysis(sia)


def _relabel_axis_scope(axis, mapping):
    """Return the limit with its units renumbered.

    Units without a new index are outside the system. No mechanism or purview
    contains one, so a limit that leaves them out allows the same sets.
    """

    def renumber(units):
        return tuple(sorted(mapping[u] for u in units))

    known = mapping.keys()
    if axis.containing is not None and not known >= set(axis.containing):
        return AxisScope(explicit=())
    return AxisScope(
        explicit=(
            None
            if axis.explicit is None
            else tuple(renumber(units) for units in axis.explicit if known >= set(units))
        ),
        min_order=axis.min_order,
        max_order=axis.max_order,
        containing=None if axis.containing is None else renumber(axis.containing),
        within=(
            None
            if axis.within is None
            else renumber(u for u in axis.within if u in known)
        ),
    )


def _relabel_scope(scope, mapping):
    if scope is None:
        return None
    return CESScope(
        mechanisms=_relabel_axis_scope(scope.mechanisms, mapping),
        cause_purviews=_relabel_axis_scope(scope.cause_purviews, mapping),
        effect_purviews=_relabel_axis_scope(scope.effect_purviews, mapping),
        max_purview_order_by_mechanism_order=(
            scope.max_purview_order_by_mechanism_order
        ),
    )


def _relabel_composition(evidence, mapping):
    if evidence is None:
        return None

    def reading(item):
        purview, state = item
        indices, order = _argsorted_map(purview, mapping)
        return indices, _reorder(state, order)

    def pair(items):
        return reading(items[0]), reading(items[1])

    return dataclasses.replace(
        evidence,
        options=tuple(
            dataclasses.replace(
                row,
                mechanism=tuple(sorted(mapping[i] for i in row.mechanism)),
                groups=tuple(tuple(map(pair, group)) for group in row.groups),
            )
            for row in evidence.options
        ),
        distinct_witness=None
        if evidence.distinct_witness is None
        else tuple(map(pair, evidence.distinct_witness)),
    )


def _distinction_indices(distinctions, mapping):
    """Return the indices of the system's units, or of those that are known.

    Distinctions put together by hand may not record the system. The units in the
    distinctions and in ``mapping`` are then used.
    """
    if distinctions.resolution_state is not None:
        return tuple(i for i, _, _ in distinctions.resolution_state)
    # Keep any additional units that the caller supplied, since these may occur in
    # repertoires of the whole system.
    used = set(mapping)
    for d in distinctions:
        used.update(d.mechanism)
        used.update(d.cause.purview)
        used.update(d.effect.purview)
    return tuple(sorted(used))


@overload
def relabel_ces(
    ces: ResolvedDistinctions, mapping, unit_labels=None
) -> ResolvedDistinctions: ...


@overload
def relabel_ces(
    ces: CauseEffectStructure, mapping, unit_labels=None
) -> CauseEffectStructure: ...


def relabel_ces(
    ces: CauseEffectStructure | ResolvedDistinctions, mapping, unit_labels=None
) -> CauseEffectStructure | ResolvedDistinctions:
    """Return a cause-effect structure, or its distinctions, with units renumbered.

    Parameters
    ----------
    ces : CauseEffectStructure or ResolvedDistinctions
        A complete structure, or the distinctions of one, under IIT 4.0.
    mapping : Mapping[int, int] or Sequence[int]
        The new index of each unit, keyed by its current index, or a permutation
        whose entry ``i`` is the new index of unit ``i``. Units outside the
        system may be included, and are ignored.
    unit_labels : UnitLabels, optional
        The labels to use with the new indices. By default the current labels are
        kept, so that a unit takes the label of its new index. They are needed if
        some new index has no label at present.

    Returns
    -------
    CauseEffectStructure or ResolvedDistinctions
        The renumbered object, of the same type, with the same values of φ.

    Raises
    ------
    NotImplementedError
        If ``ces`` is a structure under IIT 3.0.
    TypeError
        If ``ces`` is neither a structure nor the distinctions of one, such as the
        unresolved distinctions of a system.
    ValueError
        If ``mapping`` leaves out a unit of the system or gives two units the
        same new index, if a new index has no label, or if ``ces`` is a part of a
        structure, such as a Φ-fold. Renumber the whole structure first, and then
        take the part again.
    """
    if isinstance(ces, StructureView):
        raise ValueError(
            "cannot relabel a structure view; relabel the parent structure "
            "and re-derive the view"
        )
    if not isinstance(ces, CauseEffectStructure | ResolvedDistinctions):
        raise TypeError(
            "expected a cause-effect structure or its resolved distinctions, got "
            f"{type(ces).__name__}"
        )
    mapping = _coerce_mapping(mapping)
    scope = _relabel_scope(ces.scope, mapping)
    if isinstance(ces, ResolvedDistinctions):
        source = ces
        indices = _distinction_indices(source, mapping)
        if unit_labels is None:
            unit_labels = source.unit_labels
    else:
        source = ces.distinctions
        indices = getattr(ces.sia, "unit_indices", None)
        if indices is None:
            raise ValueError("structure's SIA carries no unit indices")
        if unit_labels is None:
            unit_labels = ces.unit_labels

    mapping = _validate_mapping(mapping, indices)
    unit_labels = _new_labels(mapping, unit_labels)
    renumbering = _Renumbering(mapping, unit_labels)
    new_by_old = {d: renumbering.distinction(d) for d in source}
    state = source.resolution_state
    if state is not None:
        state = tuple(sorted((mapping[i], cause, effect) for i, cause, effect in state))
    distinctions = ResolvedDistinctions(
        new_by_old.values(),
        resolution_method=source.resolution_method,
        composition=_relabel_composition(source.composition, mapping),
        system_fingerprint=source.system_fingerprint
        if all(i == j for i, j in mapping.items())
        else None,
        scope=scope,
        config=source.config,
        resolution_state=state,
    )
    if isinstance(ces, ResolvedDistinctions):
        return distinctions
    return CauseEffectStructure(
        sia=relabel_sia(ces.sia, mapping, unit_labels),
        distinctions=distinctions,
        relations=_relabel_relations(ces.relations, new_by_old, distinctions),
        config=ces.config,
        provenance=ces.provenance,
        scope=scope,
        _scope_inherited=ces._scope_inherited,
    )
