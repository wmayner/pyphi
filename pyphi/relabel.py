# relabel.py
"""Relabel result objects through a node-index bijection.

Relabeling rewrites every node index in a result object through a
bijective mapping, reordering position-aligned state tuples and
transposing purview-shaped arrays to match the re-sorted index order.
No φ value changes: relabeling is an isomorphism of the frame, not a
recomputation.

Contract:

- Pass a complete structure or its resolved distinctions. Structure views
  (folds, induced substructures) raise — relabel the parent and
  re-derive the view. IIT 3.0 SIAs raise ``NotImplementedError``.
- Tie back-references are dropped: each relabeled object records only
  itself as its tie. Tie resolution is unaffected (the resolved member
  is what gets relabeled).
- ``unit_labels`` for the target coordinates may be passed; when
  omitted, the structure's existing labels are reused, so the label of
  index ``j`` after relabeling is whatever the original labeling assigns
  to ``j``.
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
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import Part
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.models.state_specification import StateSpecification
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from pyphi.relations import NullRelations
from pyphi.relations import Relation


def _argsorted_map(indices, mapping):
    """Map an index tuple, returning it re-sorted ascending together with
    the positional order that re-sorts any aligned tuple identically."""
    mapped = [mapping[i] for i in indices]
    order = sorted(range(len(mapped)), key=lambda k: mapped[k])
    return tuple(mapped[k] for k in order), order


def _reorder(aligned, order):
    if aligned is None:
        return None
    return tuple(aligned[k] for k in order)


def _transpose(array, purview_order, mapping):
    """Reorder the axes of a repertoire array to the re-sorted index order.

    Compact arrays use one axis per purview or system unit, in ascending
    index order. Substrate-shaped arrays retain a singleton axis for each
    background unit. Scalars and ``None`` pass through. ``mapping`` covers
    exactly the system's node indices.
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


def relabel_state_specification(spec, mapping, unit_labels=None):
    if spec is None:
        return None
    purview, order = _argsorted_map(spec.purview, mapping)
    return StateSpecification(
        direction=spec.direction,
        purview=purview,
        state=_reorder(spec.state, order),  # pyright: ignore[reportArgumentType]  # None only if input state is None
        intrinsic_specification=spec.intrinsic_specification,
        repertoire=_transpose(spec.repertoire, order, mapping),  # pyright: ignore[reportArgumentType]  # None only if input is None
        unconstrained_repertoire=_transpose(  # pyright: ignore[reportArgumentType]  # None only if input is None
            spec.unconstrained_repertoire, order, mapping
        ),
        runner_up_state=_reorder(spec.runner_up_state, order),
        runner_up_intrinsic_specification=spec.runner_up_intrinsic_specification,
        _unit_labels=unit_labels,
    )


def relabel_system_state(system_state, mapping, unit_labels=None):
    if system_state is None:
        return None
    return dataclasses.replace(
        system_state,
        cause=relabel_state_specification(system_state.cause, mapping, unit_labels),
        effect=relabel_state_specification(system_state.effect, mapping, unit_labels),
    )


def relabel_joint_partition(partition, mapping, unit_labels=None):
    if partition is None:
        return None
    parts = tuple(
        Part(
            mechanism=tuple(sorted(mapping[i] for i in part.mechanism)),
            purview=tuple(sorted(mapping[i] for i in part.purview)),
            unit_labels=unit_labels,
        )
        for part in partition
    )
    return type(partition)(*parts, unit_labels=unit_labels)


def _relabel_partition(partition, mapping, unit_labels=None):
    """Relabel either partition kind: mechanism-level ``JointPartition``
    (a sequence of ``Part`` blocks) or a system-level edge cut."""
    from pyphi.models.partitions import JointPartition

    if partition is None:
        return None
    if isinstance(partition, JointPartition):
        return relabel_joint_partition(partition, mapping, unit_labels)
    return _relabel_system_partition(partition, mapping, unit_labels)


def relabel_ria(ria, mapping, unit_labels=None):
    mechanism, mechanism_order = _argsorted_map(ria.mechanism, mapping)
    purview, purview_order = _argsorted_map(ria.purview, mapping)
    return RepertoireIrreducibilityAnalysis(
        phi=ria.signed_phi,
        direction=ria.direction,
        mechanism=mechanism,
        purview=purview,
        partition=_relabel_partition(ria.partition, mapping, unit_labels),  # pyright: ignore[reportArgumentType]  # preserves the input partition's kind
        repertoire=_transpose(ria.repertoire, purview_order, mapping),
        partitioned_repertoire=_transpose(
            ria.partitioned_repertoire, purview_order, mapping
        ),
        specified_state=relabel_state_specification(
            ria.specified_state, mapping, unit_labels
        ),
        mechanism_state=_reorder(ria.mechanism_state, mechanism_order),
        current_state=_reorder(ria.current_state, purview_order),
        unit_labels=unit_labels,
        selectivity=ria.selectivity,
        reasons=ria.reasons,
        signed_phi=ria.signed_phi,
        partition_margin=ria.partition_margin,
        signed_normalized_phi=ria.signed_normalized_phi,
        precision=ria.precision,
        _derive_normalization=False,
    )


def relabel_mice(mice, mapping, unit_labels=None):
    relabeled = type(mice)(relabel_ria(mice._ria, mapping, unit_labels))
    relabeled.purview_margin = mice.purview_margin
    return relabeled


def relabel_distinction(distinction, mapping, unit_labels=None):
    return Distinction(
        mechanism=tuple(sorted(mapping[i] for i in distinction.mechanism)),
        cause=relabel_mice(distinction.cause, mapping, unit_labels),
        effect=relabel_mice(distinction.effect, mapping, unit_labels),
    )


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


def _relabel_system_partition(partition, mapping, unit_labels=None):
    if partition is None:
        return None
    if isinstance(partition, NullCut):
        return NullCut(tuple(sorted(mapping[i] for i in partition.indices)), unit_labels)
    if hasattr(partition, "relabel"):
        return partition.relabel(
            tuple(mapping[i] for i in partition.unit_indices), unit_labels
        )
    raise NotImplementedError(
        f"cannot relabel a system partition of type {type(partition).__name__}"
    )


def _relabel_runner_up(runner_up, mapping, unit_labels=None):
    """Return a runner-up record with its partition rewritten through
    ``mapping``. Its φ values and gap are unchanged."""
    if runner_up is None:
        return None
    return dataclasses.replace(
        runner_up,
        partition=_relabel_system_partition(runner_up.partition, mapping, unit_labels),
    )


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
    """Validate that ``mapping`` is injective and covers ``indices``,
    returning the mapping restricted to ``indices``.

    ``mapping`` may be a mapping from old to new index, or a sequence
    permutation whose ``i``-th entry is the new index of old index ``i``.
    """
    mapping = _coerce_mapping(mapping)
    if not set(mapping) >= set(indices):
        raise ValueError(f"mapping must cover all node indices {tuple(indices)}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("mapping must be injective")
    # Restrict to the system's own indices so array-axis order is
    # well-defined for system-shaped repertoires.
    return {i: mapping[i] for i in indices}


def relabel_sia(sia, mapping, unit_labels=None):
    """Relabel an IIT 4.0 SIA by mapping each old unit index to its new index.

    Pass a mapping or a permutation whose entry at index i gives the new
    index of unit i. Extra indices are allowed for a subsystem.
    """
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis

    if not isinstance(sia, SystemIrreducibilityAnalysis):
        raise NotImplementedError(
            "relabel supports IIT 4.0 system irreducibility analyses; got "
            f"{type(sia).__name__}"
        )
    mapping = _validate_mapping(mapping, sia.unit_indices)
    if unit_labels is None:
        unit_labels = sia.unit_labels
    unit_indices, order = _argsorted_map(sia.unit_indices, mapping)
    tie = sia.state_tie
    if tie is not None:

        def remap(pair):
            return _reorder(pair[0], order), _reorder(pair[1], order)

        tie = dataclasses.replace(
            tie,
            alternatives=tuple(map(remap, tie.alternatives)),
            maximizers=tuple(map(remap, tie.maximizers)),
            selected=remap(tie.selected) if tie.selected is not None else None,
        )
    frame = {
        "state_tie": tie,
        "system_state": relabel_system_state(sia.system_state, mapping, unit_labels),
        "system_fingerprint": sia.system_fingerprint
        if all(i == j for i, j in mapping.items())
        else None,
        "search_domain": sia.search_domain,
        "current_state": _reorder(sia.current_state, order),
        "unit_indices": unit_indices,
        "unit_labels": unit_labels,
    }
    if isinstance(sia, NullSystemIrreducibilityAnalysis):
        # The null constructor supplies its own zero, cut and empty directions.
        return NullSystemIrreducibilityAnalysis(
            **frame,
            reasons=sia.reasons,
            specified_state_certified=sia.specified_state_certified,
            pre_specificity_phi=sia.pre_specificity_phi,
            config=sia.config,
            provenance=sia.provenance,
        )
    return dataclasses.replace(
        sia,
        phi=sia.signed_phi,
        normalized_phi=sia.signed_normalized_phi,
        signed_phi=sia.signed_phi,
        signed_normalized_phi=sia.signed_normalized_phi,
        partition=_relabel_system_partition(sia.partition, mapping, unit_labels),
        cause=(
            None if sia.cause is None else relabel_ria(sia.cause, mapping, unit_labels)
        ),
        effect=(
            None if sia.effect is None else relabel_ria(sia.effect, mapping, unit_labels)
        ),
        runner_up=_relabel_runner_up(sia.runner_up, mapping, unit_labels),
        **frame,
    )


def _relabel_axis_scope(axis, mapping):
    from pyphi.scope import AxisScope

    return AxisScope(
        explicit=(
            None
            if axis.explicit is None
            else tuple(
                tuple(sorted(mapping[u] for u in units)) for units in axis.explicit
            )
        ),
        min_order=axis.min_order,
        max_order=axis.max_order,
        containing=(
            None
            if axis.containing is None
            else tuple(sorted(mapping[u] for u in axis.containing))
        ),
        within=(
            None
            if axis.within is None
            else tuple(sorted(mapping[u] for u in axis.within))
        ),
    )


def _relabel_scope(scope, mapping):
    if scope is None:
        return None
    from pyphi.scope import CESScope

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
    """Use the recorded system frame, including units absent from the readings."""
    if distinctions.resolution_state is not None:
        return tuple(i for i, _, _ in distinctions.resolution_state)
    # Older files can lack a frame. Retain any additional axes supplied
    # by the caller, since these may occur in full-system repertoires.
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
    """Relabel a complete Φ-structure or its resolved distinctions.

    Pass an injective mapping covering the system, or a permutation whose
    entry at index i gives the new index of unit i. The result has the
    same kind as the input. See the module docstring for ties and labels.
    """
    from pyphi.condensation import _sia_unit_indices

    if isinstance(ces, StructureView):
        raise ValueError(
            "cannot relabel a structure view; relabel the parent structure "
            "and re-derive the view"
        )
    if isinstance(ces, ResolvedDistinctions):
        source = ces
        mapping = _coerce_mapping(mapping)
        indices = _distinction_indices(source, mapping)
        if unit_labels is None:
            unit_labels = source._unit_labels()
    else:
        source = ces.distinctions
        indices = _sia_unit_indices(ces.sia)
        if indices is None:
            raise ValueError("structure's SIA carries no unit indices")
        if unit_labels is None:
            unit_labels = getattr(ces.sia, "unit_labels", None)

    mapping = _validate_mapping(mapping, indices)
    new_by_old = {d: relabel_distinction(d, mapping, unit_labels) for d in source}
    scope = _relabel_scope(ces.scope, mapping)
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
