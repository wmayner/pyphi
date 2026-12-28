"""Divide a cause-effect analysis into tasks of limited cost.

:func:`plan_ces_shards` divides the search for distinctions, and divides each
part further only if it exceeds the cost allowed for one task:

1. Mechanisms, each with all its purviews. Several small ones share a task.
2. The purviews of one mechanism.
3. The partitions of one mechanism and purview. Task *i* of *k* takes partitions
   *i*, *i* + *k*, *i* + 2*k* and so on.

:func:`plan_sia_shards` plans the search for φₛ. It is divided only when it
evaluates the partitions of the system one by one. The faster methods, and IIT
3.0, run as a single task.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from dataclasses import replace
from itertools import islice
from typing import Any

from pyphi import connectivity
from pyphi.campaign.models import CESShardSpec
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PartitionStrideShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.campaign.models import ShardSpec
from pyphi.campaign.models import SIAShardSpec
from pyphi.conf import config
from pyphi.cost import AnalysisEstimate
from pyphi.cost import MechanismWorkload
from pyphi.cost import estimate_analysis
from pyphi.cost import mechanism_workloads
from pyphi.cost import pair_work_units
from pyphi.cost import partition_sweep_count
from pyphi.cost import round_memory_bytes
from pyphi.cost import shard_memory_bytes
from pyphi.cost import system_partition_stride_units
from pyphi.direction import Direction
from pyphi.parallel.chunking import cost_balanced_partition
from pyphi.partition import mechanism_partitions
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.warnings import PyPhiWarning

__all__ = [
    "CESShardSpec",
    "MechanismsShardSpec",
    "PartitionStrideShardSpec",
    "PurviewRangeShardSpec",
    "SIAShardSpec",
    "ShardSpec",
    "bottleneck_order",
    "cut_present_edges",
    "enumerate_partition_stride",
    "enumerate_system_partition_stride",
    "plan_ces_shards",
    "plan_sia_shards",
]


def enumerate_partition_stride(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any,
    i: int,
    k: int,
) -> tuple[list[Any], list[int]]:
    """Return every *k*-th partition of a mechanism and purview, starting from *i*.

    Parameters
    ----------
    mechanism, purview : tuple of int
        The unit indices.
    unit_labels : UnitLabels
        The labels to give the partitions.
    i, k : int
        The position of the first partition, and the step.

    Returns
    -------
    tuple of (list, list of int)
        The partitions and their positions among all the partitions.
    """
    parts = list(
        islice(mechanism_partitions(mechanism, purview, unit_labels), i, None, k)
    )
    return parts, [i + j * k for j in range(len(parts))]


def enumerate_system_partition_stride(
    system: Any, scheme: str, i: int, k: int
) -> tuple[list[Any], list[int]]:
    """Return every *k*-th partition of a system, starting from *i*.

    Parameters
    ----------
    system : System
        The system to partition.
    scheme : str
        The name of the system partition scheme.
    i, k : int
        The position of the first partition, and the step.

    Returns
    -------
    tuple of (list, list of int)
        The partitions and their positions among all the partitions.
    """
    filter_func = None
    if getattr(
        system_partition_types[scheme],
        "may_yield_non_disconnecting_cuts",
        False,
    ):

        def _is_disconnecting(partition: Any) -> bool:
            return (
                not connectivity.is_strong(system.apply_partition(partition).proper_cm)
            ) or len(system) == 1

        filter_func = _is_disconnecting

    generator = system_partitions(
        system.partition_indices,
        unit_labels=system.unit_labels,
        partition_scheme=scheme,
        filter_func=filter_func,
    )
    parts = list(islice(generator, i, None, k))
    return parts, [i + j * k for j in range(len(parts))]


def cut_present_edges(partition: Any, cm: Any, direction: Direction) -> int:
    """Count the existing connections that a mechanism partition cuts.

    Parameters
    ----------
    partition : JointPartition
        The partition.
    cm : numpy.ndarray
        The connectivity matrix.
    direction : Direction
        ``EFFECT`` for connections from the mechanism to the purview, or
        ``CAUSE`` for those from the purview to the mechanism.
    """
    parts = list(partition)
    count = 0
    for a, part_a in enumerate(parts):
        for b, part_b in enumerate(parts):
            if a == b:
                continue
            for m in part_a.mechanism:
                for p in part_b.purview:
                    src, dst = (m, p) if direction == Direction.EFFECT else (p, m)
                    if cm[src, dst]:
                        count += 1
    return count


def bottleneck_order(
    partitions: list[Any], indices: list[int], cm: Any, direction: Direction
) -> tuple[list[Any], list[int]]:
    """Sort partitions so that those that cut the fewest connections come first.

    These are the most likely to have φ = 0. Once one is found, the partitions
    that come after it in the original order don't have to be evaluated. The
    order of evaluation doesn't change the result, because the search is cut off
    at the same partition as in the original order before ties are resolved.

    Parameters
    ----------
    partitions : list
        The partitions.
    indices : list of int
        Their positions in the original order.
    cm : numpy.ndarray
        The connectivity matrix.
    direction : Direction
        The direction of the connections.

    Returns
    -------
    tuple of (list, list of int)
        The partitions and their positions, in the new order.
    """
    keyed = sorted(
        zip(partitions, indices, strict=True),
        key=lambda pair: cut_present_edges(pair[0], cm, direction),
    )
    return [p for p, _ in keyed], [i for _, i in keyed]


def _memory_class(cells: int, floor: int) -> int:
    """Return the memory to request for a task with arrays of ``cells`` values."""
    return max(floor, round_memory_bytes(shard_memory_bytes(cells)))


def _pack_mechanism_specs(
    items: list[MechanismsShardSpec], units_per_job: float
) -> list[MechanismsShardSpec]:
    """Combine small mechanism tasks that need the same memory, balancing their cost."""
    packed: list[MechanismsShardSpec] = []
    for memory in sorted({s.memory_bytes for s in items}):
        group = [s for s in items if s.memory_bytes == memory]
        weights = [s.units for s in group]
        total = sum(weights)
        jobs = (
            1
            if not math.isfinite(units_per_job) or total <= 0
            else max(1, math.ceil(total / units_per_job))
        )
        bins = cost_balanced_partition(weights, jobs)
        packed.extend(
            MechanismsShardSpec(
                mechanisms=tuple(m for i in indices for m in group[i].mechanisms),
                units=float(sum(group[i].units for i in indices)),
                memory_bytes=memory,
            )
            for indices in (sorted(b) for b in bins)
        )
    return packed


def plan_ces_shards(
    system: Any,
    scope: Any,
    units_per_job: float,
    limit: int = 10_000_000,
    workloads: dict[tuple[int, ...], MechanismWorkload] | None = None,
    memory_floor_bytes: int = 0,
) -> list[CESShardSpec]:
    """Divide the search for a system's distinctions into tasks.

    Parameters
    ----------
    system : System
        The system to analyze.
    scope : CESScope
        The mechanisms and purviews to evaluate.
    units_per_job : float
        The most work units in one task. A single partition can't be divided, so
        a smaller value than its cost gives a warning.
    limit : int, optional
        The most steps to spend counting the work.
    workloads : dict, optional
        The cost of each mechanism, if it has already been counted. Mechanisms
        that are missing from it are left out.
    memory_floor_bytes : int, optional
        The least memory to request for a task.

    Returns
    -------
    list of CESShardSpec
        The tasks, with their estimated cost and memory.
    """
    from pyphi.formalism.iit4._mechanism_mip import config_uses_fast_mechanism_kernel

    if workloads is None:
        workloads = mechanism_workloads(
            system.substrate, subset=system.unit_indices, scope=scope, limit=limit
        )
    fast_mech = config_uses_fast_mechanism_kernel()
    alphabet = system.substrate.factored_tpm.alphabet_sizes
    whole: list[MechanismsShardSpec] = []
    specs: list[CESShardSpec] = []
    for mechanism, workload in workloads.items():
        units = workload.units
        if units <= units_per_job:
            whole.append(
                MechanismsShardSpec(
                    mechanisms=(mechanism,),
                    units=float(units),
                    memory_bytes=_memory_class(
                        workload.max_repertoire_cells, memory_floor_bytes
                    ),
                )
            )
            continue
        # Rung 2: split this mechanism's (direction, purview) list.
        for direction in (Direction.CAUSE, Direction.EFFECT):
            axis = scope.purview_axis(direction, mechanism)
            purviews = axis.potential_purviews(system, direction, mechanism)
            if not purviews:
                continue
            triples = [
                (
                    p,
                    pair_work_units(
                        len(mechanism),
                        len(p),
                        direction,
                        fast_kernel_enabled=fast_mech,
                    ),
                    _memory_class(
                        math.prod(int(alphabet[u]) for u in p), memory_floor_bytes
                    ),
                )
                for p in purviews
            ]
            oversized = [(p, w, m) for p, w, m in triples if w > units_per_job]
            fitting = [(p, w, m) for p, w, m in triples if w <= units_per_job]
            for memory in sorted({m for _, _, m in fitting}):
                group = [(p, w) for p, w, m in fitting if m == memory]
                jobs = max(1, math.ceil(sum(w for _, w in group) / units_per_job))
                bins = cost_balanced_partition([float(w) for _, w in group], jobs)
                specs.extend(
                    PurviewRangeShardSpec(
                        mechanism=mechanism,
                        direction=direction.name,
                        purviews=tuple(group[i][0] for i in bin_indices),
                        units=float(sum(group[i][1] for i in bin_indices)),
                        memory_bytes=memory,
                    )
                    for bin_indices in (sorted(b) for b in bins)
                )
            # Rung 3: stride each oversized (mechanism, direction, purview).
            for purview, weight, memory in oversized:
                count = partition_sweep_count(len(mechanism), len(purview))
                k = max(1, min(math.ceil(weight / units_per_job), count))
                if weight / k > units_per_job:
                    warnings.warn(
                        f"budget units_per_job={units_per_job:.3g} is "
                        f"unreachable for mechanism {mechanism} purview "
                        f"{purview} ({count} partitions); one partition per "
                        "shard is the floor",
                        PyPhiWarning,
                        stacklevel=2,
                    )
                specs.extend(
                    PartitionStrideShardSpec(
                        mechanism=mechanism,
                        direction=direction.name,
                        purview=purview,
                        stride=(i, k),
                        units=float(weight / k),
                        memory_bytes=memory,
                    )
                    for i in range(k)
                )
    return [*_pack_mechanism_specs(whole, units_per_job), *specs]


@dataclass(frozen=True)
class _StateReserve:
    """The extra work that tied specified states can cause in one cell."""

    pairs: int = 1
    composition: int = 0
    capped: bool = False

    def extra_units(self, estimate: AnalysisEstimate) -> int:
        """Count one partition search for each extra pair and at most one full search."""
        return (self.pairs - 1) * (
            estimate.system_partition_units or 0
        ) + self.composition


def _state_reserve(
    system: Any, estimate: AnalysisEstimate, *, reuse: bool = False
) -> _StateReserve:
    """Look for tied intrinsic specifications in a small cell, without computing φ.

    Cells with more than 4,096 states are not checked, so that planning stays
    fast. A tie may be resolved by comparing φₛ alone. The unrestricted search
    for distinctions that it may otherwise need is counted once, unless the
    request already includes it.
    """
    from pyphi.formalism.iit4 import _has_no_cause_or_effect
    from pyphi.formalism.iit4 import _spec_candidates
    from pyphi.formalism.iit4 import system_intrinsic_specification
    from pyphi.measures.distribution import resolve_mechanism_measure

    if not estimate.conditional_composition or not system.unit_indices:
        return _StateReserve()
    if estimate.state_space_size > 4096:
        return _StateReserve(capped=True)
    spec = system_intrinsic_specification(
        system,
        specification_measure=resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        ),
    )
    if config.formalism.iit.shortcircuit_sia and _has_no_cause_or_effect(spec):
        return _StateReserve()
    pairs = len(_spec_candidates(spec.cause)) * len(_spec_candidates(spec.effect))
    if pairs <= 1 or reuse:
        return _StateReserve(max(1, pairs))
    full = estimate_analysis(
        system.substrate,
        subset=system.unit_indices,
        compute="distinctions",
        congruent=False,
    )
    return _StateReserve(pairs, full.distinction_units or 0, full.capped)


def _reserve_shards(
    specs: list[SIAShardSpec], reserve: _StateReserve
) -> list[SIAShardSpec]:
    # Strided SIAs resolve their joint state only in the collector.
    return [
        replace(
            spec,
            units=spec.units * reserve.pairs
            + (reserve.composition if spec.mode == "whole" else 0),
        )
        for spec in specs
    ]


def plan_sia_shards(
    system: Any,
    units_per_job: float,
    memory_floor_bytes: int = 0,
    *,
    force_strides: bool = False,
) -> list[SIAShardSpec]:
    """Plan the tasks that search for φₛ of one system.

    There is one task, which computes the system irreducibility analysis as
    usual, unless the configuration evaluates the partitions one by one and that
    costs more than ``units_per_job``.

    Parameters
    ----------
    system : System
        The system to analyze.
    units_per_job : float
        The most work units in one task.
    memory_floor_bytes : int, optional
        The least memory to request for a task.
    force_strides : bool, optional
        If True, evaluate the partitions one by one even if a faster method
        applies. Default False.

    Returns
    -------
    list of SIAShardSpec
        The tasks, with their estimated cost and memory.
    """
    est = estimate_analysis(system.substrate, subset=system.unit_indices, compute="sia")
    specs = _base_sia_shards(
        system, est, units_per_job, memory_floor_bytes, force_strides
    )
    return _reserve_shards(specs, _state_reserve(system, est))


def _base_sia_shards(
    system: Any,
    est: AnalysisEstimate,
    units_per_job: float,
    memory_floor_bytes: int,
    force_strides: bool = False,
) -> list[SIAShardSpec]:
    """Plan the search for φₛ before adding the work caused by tied states."""
    from pyphi.formalism.base import FORMALISM_REGISTRY

    alphabet = system.substrate.factored_tpm.alphabet_sizes
    if est.system_solver == "upper_bound_factored":
        # Factored solver never allocates a full joint repertoire array.
        est_cells = est.specified_state_evaluations or 0
    else:
        est_cells = math.prod(int(alphabet[u]) for u in system.unit_indices)
    memory = _memory_class(est_cells, memory_floor_bytes)

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    has_pins = bool(getattr(formalism, "has_state_pins", False))
    est_units = float(est.system_partition_units or 0)

    # Use a single whole-SIA task whenever fast non-enumerative solvers apply
    # (tabulated, DP, UPPER_BOUND), under IIT 3.0, or when the enumerated
    # sweep fits in 1 job.
    whole_spec = SIAShardSpec(
        mode="whole", stride=None, units=est_units, memory_bytes=memory
    )
    if not force_strides and (
        not has_pins
        or est.system_solver
        in ("tabulated", "dp", "upper_bound", "upper_bound_factored")
        or not math.isfinite(units_per_job)
        or est_units <= units_per_job
    ):
        return [whole_spec]

    total = est.system_partitions
    if total is None or total <= 0:
        return [whole_spec]

    k = (
        1
        if not math.isfinite(units_per_job)
        else max(1, min(math.ceil(est_units / units_per_job), total))
    )
    if k == 1 and not force_strides:
        return [whole_spec]
    return [
        SIAShardSpec(
            mode="stride",
            stride=(i, k),
            units=float(system_partition_stride_units(total, (i, k))),
            memory_bytes=memory,
        )
        for i in range(k)
    ]
