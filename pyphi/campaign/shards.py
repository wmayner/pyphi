"""Divide a cause-effect analysis into tasks of limited cost.

:func:`plan_ces_shards` divides the search for distinctions, and divides each
part further only if it exceeds the cost allowed for one task:

1. Mechanisms, each with all its purviews. Several small ones share a task.
2. The purviews of one mechanism.
3. The partitions of one mechanism and purview, if they are evaluated one by one.
   Each task takes a range of them.

:func:`plan_sia_shards` plans the search for φₛ. It is divided only when it
evaluates the partitions of the system one by one. The faster methods, and IIT
3.0, run as a single task.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from dataclasses import replace
from typing import Any

from pyphi.campaign.models import CESShardSpec
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PartitionRangeShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.conf import config
from pyphi.cost import AnalysisEstimate
from pyphi.cost import MechanismWorkload
from pyphi.cost import estimate_analysis
from pyphi.cost import mechanism_workloads
from pyphi.cost import pair_work_units
from pyphi.cost import partition_sweep_count
from pyphi.cost import round_memory_bytes
from pyphi.cost import shard_memory_bytes
from pyphi.direction import Direction
from pyphi.parallel.chunking import cost_balanced_partition
from pyphi.warnings import PyPhiWarning

__all__ = [
    "CESShardSpec",
    "MechanismsShardSpec",
    "PartitionRangeShardSpec",
    "PurviewRangeShardSpec",
    "SIAShardSpec",
    "plan_ces_shards",
    "plan_sia_shards",
]


@dataclass(frozen=True)
class SIAShardSpec:
    """The plan of one :class:`~pyphi.campaign.SIAShardTask`."""

    units: float
    memory_bytes: int
    partitions: tuple[int, int | None] | None = None


def _ranges(count: int, parts: int) -> list[tuple[int, int | None]]:
    """Divide ``count`` partitions into ranges of about the same size.

    The last one has no end, so that together they always cover every partition.
    """
    starts = [i * count // parts for i in range(parts)]
    return list(zip(starts, [*starts[1:], None], strict=True))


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
        The most work units in one task. A warning is given if a single partition,
        or a search that can't be divided, needs more.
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
    from pyphi.formalism.iit4._mechanism_mip import config_mechanism_solver
    from pyphi.formalism.iit4._mechanism_mip import config_uses_fast_mechanism_kernel

    if workloads is None:
        workloads = mechanism_workloads(
            system.substrate, subset=system.unit_indices, scope=scope, limit=limit
        )
    fast_mech = config_uses_fast_mechanism_kernel()
    alphabet = system.substrate.factored_tpm.alphabet_sizes
    whole: list[MechanismsShardSpec] = []
    specs: list[CESShardSpec] = []
    # The cost of the largest part that can't be divided further, and what it is for.
    largest = (0.0, "")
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
            undivided = []
            for purview, weight, memory in triples:
                parts = 1
                if (
                    weight > units_per_job
                    and config_mechanism_solver(
                        len(mechanism),
                        len(purview),
                        direction,
                        fast_kernel_enabled=fast_mech,
                    )
                    == "enumerated"
                ):
                    # Rung 3: divide the partitions of this purview.
                    count = partition_sweep_count(len(mechanism), len(purview))
                    parts = min(math.ceil(weight / units_per_job), count)
                    specs.extend(
                        PartitionRangeShardSpec(
                            mechanism=mechanism,
                            direction=direction.name,
                            purview=purview,
                            partitions=partitions,
                            units=float(weight / parts),
                            memory_bytes=memory,
                        )
                        for partitions in _ranges(count, parts)
                    )
                else:
                    undivided.append((purview, weight, memory))
                name = f"{direction.name.lower()} of {mechanism} over {purview}"
                largest = max(largest, (weight / parts, name))
            for memory in sorted({m for _, _, m in undivided}):
                group = [(p, w) for p, w, m in undivided if m == memory]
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
    units, name = largest
    if units > units_per_job:
        warnings.warn(
            f"units_per_job={units_per_job:.3g} is too small. The largest task that "
            f"can't be divided further, for the {name}, needs {units:.3g} units",
            PyPhiWarning,
            stacklevel=3,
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
    # The collector chooses among tied states if the search is divided.
    return [
        replace(
            spec,
            units=spec.units * reserve.pairs
            + (reserve.composition if spec.partitions is None else 0),
        )
        for spec in specs
    ]


def plan_sia_shards(
    system: Any,
    estimate: AnalysisEstimate,
    units_per_job: float,
    memory_floor_bytes: int = 0,
) -> list[SIAShardSpec]:
    """Plan the tasks that search for φₛ of one system.

    There is one task, which computes the system irreducibility analysis as
    usual, unless the configuration evaluates the partitions one by one and that
    costs more than ``units_per_job``.

    Parameters
    ----------
    system : System
        The system to analyze.
    estimate : AnalysisEstimate
        The cost of the search. The work caused by tied states isn't included.
    units_per_job : float
        The most work units in one task.
    memory_floor_bytes : int, optional
        The least memory to request for a task.

    Returns
    -------
    list of SIAShardSpec
        The tasks, with their estimated cost and memory.
    """
    if estimate.system_solver == "upper_bound_factored":
        # Factored solver never allocates a full joint repertoire array.
        cells = estimate.specified_state_evaluations or 0
    else:
        alphabet = system.substrate.factored_tpm.alphabet_sizes
        cells = math.prod(int(alphabet[u]) for u in system.unit_indices)
    memory = _memory_class(cells, memory_floor_bytes)
    units = float(estimate.system_partition_units or 0)
    if estimate.system_solver != "enumerated" or units <= units_per_job:
        return [SIAShardSpec(units=units, memory_bytes=memory)]
    count = estimate.system_partitions or 1
    parts = min(math.ceil(units / units_per_job), count)
    return [
        SIAShardSpec(units=units / parts, memory_bytes=memory, partitions=partitions)
        for partitions in _ranges(count, parts)
    ]
