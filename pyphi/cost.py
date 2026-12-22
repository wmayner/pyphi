"""Analytic workload counting for single-system analyses.

Counts the work a :func:`pyphi.analyze` call would perform — system
partitions swept by the system irreducibility analysis, candidate
mechanisms, connectivity-pruned purview evaluations, and mechanism
partitions per (mechanism, purview) pair — without computing any φ.
Built-in partition counts use exact combinatorial formulas. The connectivity
walk is budgeted and reports lower bounds when capped.

Counts are turned into work units by weighting each axis by its measured
relative cost, so a unit is the same amount of work whatever mix of
purview evaluations and partition sweeps produces it. One further
constant, :data:`SECONDS_PER_UNIT`, converts units to CPU seconds on
reference hardware; :func:`units_for_runtime` inverts it, which is how a
per-shard runtime target becomes a ``units_per_job`` budget.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import connectivity
from pyphi.combinatorics import bell_number
from pyphi.combinatorics import directed_set_partition_count
from pyphi.combinatorics import joint_bipartition_count as _joint_bipartitions
from pyphi.combinatorics import joint_partition_count as _joint_partitions
from pyphi.combinatorics import wedge_tripartition_count as _wedges
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin

if TYPE_CHECKING:
    from pyphi.substrate import Substrate

__all__ = [
    "AnalysisEstimate",
    "MechanismWorkload",
    "estimate_analysis",
    "mechanism_workloads",
    "pair_work_units",
    "partition_sweep_count",
    "round_memory_bytes",
    "runtime_seconds",
    "scoped_mechanism_count",
    "shard_cache_budget_bytes",
    "shard_memory_bytes",
    "system_partition_stride_units",
    "units_for_runtime",
]

_PARTITION_COUNT_CAP = 6

PURVIEW_EVALUATION_UNITS = 100
"""Work units one purview evaluation costs, taking one partition as the unit.

Before any partition is swept, a (mechanism, direction, purview) pair
computes its unpartitioned repertoire and searches the candidate specified
states. With the vectorized table-based mechanism partition search, each
partition sweep is much cheaper relative to per-purview setup than under the
earlier per-partition loop, so regressing shard CPU time against purview and
partition counts across whole-mechanism and purview-range shards puts the
per-purview setup weight at about 100 partition units (giving balanced
runtime per unit across shard forms, within ~1.4×).
"""

SECONDS_PER_UNIT = 4.4e-5
"""CPU seconds one work unit costs on reference hardware.

The reference is the arm64 machine running CPython 3.13.13 recorded in
``experiments/units_runtime_model/results/pair_cost_n14_r2_o3_m6_s3_seed1.json``.
Early stopping can reduce the number of evaluated partitions below the planned
count. Calibrated against per-shard CPU time over eleven shards spanning 16- and
21-unit Ising substrates, both payload kinds, 0.2 M to 20 M units, 1 to 66
distinct mechanisms packed, and cache ceilings from unlimited to fully
binding. Cost per unit held between 41 and 51 µs across all of them; the
widest departures are the largest shard (+15%, part of it plausibly
memory-bandwidth contention) and a starved cache (+12%).

Hardware differs, so treat this as the reference for
:func:`units_for_runtime` and re-derive it from a campaign's own recorded
metrics (``CampaignTaskOutput.metrics``) when planning against a hard
runtime deadline.
"""

SYSTEM_PARTITION_UNITS = 17
"""Approximate mechanism work units per evaluated system partition.

Applies to enumerated / strided system-partition sweeps (systems up to
``MAX_TABULATED_UNITS``, non-DP schemes, or IIT 3.0). The fig7 system sweep
took 5.07 s for 1,061 partitions on tononi-1 (Intel Xeon Gold 6138); at
286 µs per evaluated mechanism partition on that host, the ratio is about 17.
"""

_TABULATED_SIA_BASE_UNITS = 200
"""Fixed setup work units for vectorized tabulated IIT 4.0 SIA (``n <= 8``)."""

_TABULATED_SIA_DIVISOR = 120
"""Directed partitions per work unit for vectorized tabulated IIT 4.0 SIA."""

_DP_SIA_BASE_UNITS = 4500
"""Setup baseline for the exact Dinkelbach-DP system MIP solver (``n >= 9``)."""

_DP_SIA_UNITS_DIVISOR = 30
"""Scale factor turning ``3**n`` into mechanism work units for the exact
Dinkelbach-DP system MIP solver (calibrated against 9-16 unit Ising rings and
dense substrates: predicts ~0.23 s at 9u, ~7.2 s at 14u, ~63 s at 16u at
:data:`SECONDS_PER_UNIT`)."""

_UPPER_BOUND_SIA_UNITS_PER_N2 = 4
"""Approximate mechanism work units per ``n²`` for IIT 4.0 ``UPPER_BOUND``
sensitivity-guided local search (~0.06 s at 18u, ~1.8 s at 100u, ~7 s at 200u)."""

_SPECIFIED_STATE_UNITS_DIVISOR = 128
"""Candidate states scored per work unit in vectorized specified-state search."""

_TABULATED_PAIR_EXACT_CUTOFF = 250
"""Small tabulated pairs (up to 3-unit mechanisms/purviews) keep 1 unit/cut."""

_TABULATED_PAIR_DIVISOR = 40
"""Vectorized mechanism partitions per work unit above the small-pair cutoff."""

_IIT3_PER_CUT_STATE_SQUARED_FACTOR = 20
"""Fallback per-cut work multiplier when estimating IIT 3.0 SIA without a CES walk."""

REPERTOIRE_FACTOR = 4
"""Repertoires concurrently alive during a mechanism-partition sweep."""

BASE_MEMORY_BYTES = 1 << 30
"""Per-task overhead: interpreter, imports, substrate TPM, task payload."""

CACHE_HEADROOM_BYTES = 1 << 30
"""Memory a shard's request grants its repertoire caches.

A shard evaluates every mechanism it carries against one long-lived
``System``, whose cached repertoires are released only when that ``System``
is collected, so cache occupancy grows with the number of mechanisms packed
into a shard rather than with the size of any one repertoire. Granting the
allowance in the request and enforcing it during execution (see
:func:`shard_cache_budget_bytes`) bounds that growth whatever the shard
packs.
"""

_CACHE_RESERVE_BYTES = 256 * 1024**2

_MEMORY_STEP_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class MechanismWorkload:
    """One mechanism's scoped workload and peak-memory driver.

    ``units`` counts purview evaluations plus mechanism-partition sweeps;
    ``max_repertoire_cells`` is the state-space size of the largest scoped
    purview (the product of its units' state counts), which sets the
    mechanism's peak repertoire memory.
    """

    units: int
    max_repertoire_cells: int


def shard_memory_bytes(max_repertoire_cells: int) -> int:
    """Estimated peak memory of a shard from its largest repertoire.

    ``REPERTOIRE_FACTOR × 8 bytes × max_repertoire_cells +
    BASE_MEMORY_BYTES + CACHE_HEADROOM_BYTES``. The factor and base are
    calibration constants; the headroom is the cache allowance that
    :func:`shard_cache_budget_bytes` enforces during execution. Requests
    derived from this estimate are rounded with
    :func:`round_memory_bytes`.
    """
    return (
        REPERTOIRE_FACTOR * 8 * max_repertoire_cells
        + BASE_MEMORY_BYTES
        + CACHE_HEADROOM_BYTES
    )


def shard_cache_budget_bytes(memory_bytes: int) -> int:
    """Cache ceiling for a shard whose memory request is ``memory_bytes``.

    The request less a reserve for the allocations in flight when the
    ceiling is reached, since the caches stop storing at the ceiling but
    the computation continues to allocate above it.
    """
    return max(0, memory_bytes - _CACHE_RESERVE_BYTES)


def round_memory_bytes(n: int) -> int:
    """Round a byte count up to the next 512 MB request boundary."""
    return max(1, math.ceil(n / _MEMORY_STEP_BYTES)) * _MEMORY_STEP_BYTES


def system_partition_stride_units(total: int, stride: tuple[int, int] = (0, 1)) -> int:
    """Estimated work units for one strided slice of a system partition sweep.

    ``stride=(offset, step)`` selects the partition indices
    ``offset, offset + step, ...`` below ``total``. Each selected partition
    costs :data:`SYSTEM_PARTITION_UNITS` mechanism work units.
    """
    offset, step = stride
    if total < 0 or not 0 <= offset < step:
        raise ValueError("expected total >= 0 and 0 <= offset < step")
    count = (total + step - 1 - offset) // step
    return count * SYSTEM_PARTITION_UNITS


def runtime_seconds(units: float) -> float:
    """Estimated CPU seconds to compute ``units`` work units.

    Examples
    --------
    >>> round(runtime_seconds(1e6))
    44
    """
    return units * SECONDS_PER_UNIT


def units_for_runtime(seconds: float) -> float:
    """The ``units_per_job`` budget targeting ``seconds`` of CPU per shard.

    Pass the result to :func:`pyphi.campaign.prepare_ces` to plan shards
    against a runtime deadline rather than an abstract work count. The
    estimate depends on the hardware, early stopping, and cache hit rate.

    Examples
    --------
    >>> round(units_for_runtime(3600))  # a one-hour shard
    81818182
    """
    return seconds / SECONDS_PER_UNIT


class _LimitReached(Exception):
    """The counting walk exceeded its work budget.

    ``lower_bound`` is a known lower bound on the count being taken when the
    budget ran out, or ``None``.
    """

    def __init__(self, lower_bound: int | None = None) -> None:
        super().__init__(lower_bound)
        self.lower_bound = lower_bound


class _Counter:
    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.spent = 0

    def charge(self, amount: int) -> None:
        self.spent += amount
        if self.spent > self.limit:
            raise _LimitReached


def _enumerated_count(partitions: Any, counter: _Counter) -> int:
    """Budgeted fallback for an extension's partition generator."""
    count = 0
    for _ in partitions:
        count += 1
        if counter.spent >= counter.limit:
            raise _LimitReached(lower_bound=count)
        counter.charge(1)
    return count


def _system_scheme_is_closed_form() -> bool:
    """Whether the active system partition scheme has an O(n²) closed form."""
    from pyphi import partition
    from pyphi.conf import config

    scheme = partition.system_partition_types[
        config.formalism.iit.system_partition_scheme
    ]
    return scheme in (
        partition.directed_set_partitions,
        partition.directed_bipartitions,
        partition.directed_bipartitions_cut_one,
        partition.directed_bipartitions_sequential,
        partition.all_edge_cuts,
        partition.bidirectional_edge_cuts,
    )


def _partition_counts(ms) -> dict[int, int]:
    """System partition counts for the sizes covered by the macro estimator.

    Built-in schemes use exact closed-form formulas at every size; custom
    extension schemes that enumerate partitions remain capped at
    :data:`_PARTITION_COUNT_CAP`.
    """
    closed_form = _system_scheme_is_closed_form()
    return {
        m: _system_partition_count(m, _Counter(math.inf))
        for m in ms
        if closed_form or m <= _PARTITION_COUNT_CAP
    }


def _system_partition_count(
    n: int, counter: _Counter, indices: tuple[int, ...] | None = None
) -> int:
    """Count the active generator, including its singleton and total cuts."""
    from pyphi import partition
    from pyphi.conf import config

    iit = config.formalism.iit
    scheme = partition.system_partition_types[iit.system_partition_scheme]
    if scheme is partition.directed_set_partitions:
        return directed_set_partition_count(
            n, include_total=bool(iit.system_partition_include_total)
        )
    if scheme is partition.directed_bipartitions:
        return max(0, 2**n - 2)
    if scheme is partition.directed_bipartitions_cut_one:
        return 2 * n if n > 2 else max(0, 2 * n - 2)
    if scheme is partition.directed_bipartitions_sequential:
        return max(0, 2 * (n - 1))
    if scheme in (partition.all_edge_cuts, partition.bidirectional_edge_cuts):
        edges = n * (n - 1)
        if scheme is partition.bidirectional_edge_cuts:
            edges //= 2
        return 1 << edges
    return _enumerated_count(
        partition.system_partitions(tuple(range(n)) if indices is None else indices),
        counter,
    )


def _mechanism_scheme():
    from pyphi import partition
    from pyphi.conf import config

    return partition.partition_types[config.formalism.iit.mechanism_partition_scheme]


def _mechanism_formula(scheme):
    """Size-only count for a built-in generator, if applicable."""
    from pyphi import partition

    if scheme is partition.all_joint_partitions:
        return _joint_partitions
    if scheme is partition.joint_bipartitions:
        return _joint_bipartitions
    if scheme is partition.wedge_tripartitions:
        return _wedges
    return None


def _pair_count(scheme, formula, mechanism, purview, counter):
    if formula is not None:
        return formula(len(mechanism), len(purview))
    return _enumerated_count(scheme(mechanism, purview, None), counter)


def pair_work_units(
    mechanism_size: int,
    purview_size: int,
    direction: Any = None,
    *,
    raw_sweeps: int | None = None,
    fast_kernel_enabled: bool | None = None,
) -> int:
    """Solver-aware work units for one ``(mechanism, direction, purview)`` triple.

    Combines per-purview setup (:data:`PURVIEW_EVALUATION_UNITS`) with the
    partition search cost of the solver that actually executes for this pair:
    vectorized tabulated sweep, exact few-targets subset search, exact
    separable ratio search, ``UPPER_BOUND`` local search, or scalar
    enumeration. Shared by :func:`estimate_analysis`,
    :func:`mechanism_workloads`, and :mod:`pyphi.campaign.shards`.
    """
    from pyphi.direction import Direction
    from pyphi.formalism.iit4._mechanism_mip import config_mechanism_solver

    if raw_sweeps is None:
        raw_sweeps = partition_sweep_count(mechanism_size, purview_size)
    if raw_sweeps <= 0:
        return PURVIEW_EVALUATION_UNITS

    solver = config_mechanism_solver(
        mechanism_size,
        purview_size,
        direction,
        fast_kernel_enabled=fast_kernel_enabled,
    )
    if solver == "enumerated":
        part_units = raw_sweeps
    elif solver == "tabulated":
        if raw_sweeps <= _TABULATED_PAIR_EXACT_CUTOFF:
            part_units = raw_sweeps
        else:
            part_units = (
                _TABULATED_PAIR_EXACT_CUTOFF
                + (raw_sweeps - _TABULATED_PAIR_EXACT_CUTOFF) // _TABULATED_PAIR_DIVISOR
            )
    elif solver == "few_targets":
        if direction is None:
            sources = max(mechanism_size, purview_size)
        elif direction == Direction.EFFECT:
            sources = mechanism_size
        else:
            sources = purview_size
        part_units = min(raw_sweeps, 200 + (sources * (1 << sources)) // 20)
    elif solver == "separable":
        if direction is None:
            sources = max(mechanism_size, purview_size)
            targets = min(mechanism_size, purview_size)
        elif direction == Direction.EFFECT:
            sources, targets = mechanism_size, purview_size
        else:
            sources, targets = purview_size, mechanism_size
        part_units = min(raw_sweeps, 200 + (bell_number(sources) * targets) // 8)
    elif solver == "upper_bound":
        part_units = min(
            raw_sweeps,
            6 * (mechanism_size + purview_size) + 4 * mechanism_size * purview_size,
        )
    else:
        part_units = raw_sweeps
    return PURVIEW_EVALUATION_UNITS + part_units


def format_count(value: int) -> str:
    """Format a workload count, displaying huge values as a power of ten."""
    if value < 10**15:
        return f"{value:,}"
    return f"~10^{math.floor(math.log10(value))}"


@dataclass(frozen=True)
class AnalysisEstimate(Displayable, ToPandasMixin):
    """The workload of a single-system analysis, before running it.

    Work axes reflect the active partition schemes and connectivity. ``None``
    marks an axis outside the estimate's scope: excluded by ``compute``, not applicable
    under the active configuration, or not reached before the work budget
    (``capped=True``).

    Attributes
    ----------
    n_units : int
        Number of units in the candidate system.
    state_space_size : int
        Product of the candidate units' alphabet sizes — the scale of one
        repertoire evaluation. Reported as a weight, never multiplied into
        the counts.
    compute : str or None
        What the estimate covers, as the ``compute`` argument of
        :func:`pyphi.analyze` names it: ``None`` for the full analysis, or
        ``"sia"``, ``"ces"`` or ``"distinctions"``.
    system_partitions : int or None
        Partitions the system irreducibility analysis sweeps, under the
        active system partition scheme. Counted for a ``"ces"`` analysis,
        whose cause-effect structure embeds a system irreducibility
        analysis.
    specified_state_evaluations : int or None
        Work of the IIT 4.0 specified-state search. Dense searches score
        each state in both directions. Factored searches use an estimate
        of elimination table entries in both directions. If elimination
        exceeds its budget, the dense count indicates the size of the
        infeasible search. A distinctions-only analysis needs the specified
        state for congruence filtering unless ``congruent=False``.
    mechanisms : int or None
        Candidate mechanisms: 2ⁿ − 1 for n units.
    purview_evaluations : int or None
        Connectivity-pruned (mechanism, direction, purview) triples — the
        repertoire-computation axis.
    mechanism_partition_sweeps : int or None
        Mechanism partitions summed over all counted triples, under the
        active mechanism partition scheme — the dominant cost of unfolding
        a cause-effect structure.
    relations_closed_form : bool or None
        Whether the active relation backend computes relations in closed
        form (``ANALYTICAL``) rather than by enumeration (``CONCRETE``).
        ``None`` when relations are outside the estimate's scope.
    possible_distinctions : int or None
        Candidate distinctions (2ⁿ − 1) — the size ceiling of the
        cause-effect structure. Present only for binary units.
    possible_relations : int or None
        Candidate relations (2^(2ⁿ−1) − 1) — the size ceiling of the
        relation set, and the enumeration worst case when
        ``relations_closed_form`` is ``False``. Present only for binary
        units.
    capped : bool
        The counting walk hit its work budget; walked counts are lower
        bounds (rendered with a ``≥`` qualifier) and axes never reached
        are ``None``.

    system_solver : str or None
        Which system-partition solver handles the analysis: ``"tabulated"``
        (vectorized IIT 4.0 kernel, ``n <= 8``), ``"dp"`` (exact
        Dinkelbach-DP, ``n >= 9``), ``"upper_bound"`` (local search),
        ``"upper_bound_factored"`` (factored elimination + local search),
        ``"iit3"`` (per-cut IIT 3.0 CES), ``"enumerated"`` (scalar cut
        enumeration), or ``None`` when system partitions are outside scope.
    mechanism_solver : str or None
        Which mechanism-MIP solver regime handles the distinction axis:
        ``"fast"`` (vectorized tabulated / few-targets / separable kernels),
        ``"upper_bound"`` (heuristic local search), ``"enumerated"`` (scalar
        enumeration), or ``None`` when distinctions are outside scope.
    walk_capped : bool or None
        Whether the counting walk itself hit ``limit`` (independent of
        ``possible_relations`` representation capping).
    solver_distinction_units : int or None
        Solver-aware distinction work units accumulated across counted
        ``(mechanism, direction, purview)`` triples via
        :func:`pair_work_units`.

    Notes
    -----
    For an estimate made under an earlier version of IIT (see
    :doc:`/howto/earlier-versions`): IIT 3.0 has no specified state and no
    relations, so under it ``specified_state_evaluations``,
    ``relations_closed_form``, ``possible_distinctions``, and
    ``possible_relations`` are ``None``.
    """

    n_units: int
    state_space_size: int
    compute: str | None
    system_partitions: int | None
    specified_state_evaluations: int | None
    mechanisms: int | None
    purview_evaluations: int | None
    mechanism_partition_sweeps: int | None
    relations_closed_form: bool | None
    possible_distinctions: int | None
    possible_relations: int | None
    capped: bool
    system_solver: str | None = None
    walk_capped: bool | None = None
    mechanism_solver: str | None = None
    solver_distinction_units: int | None = None

    @property
    def distinction_units(self) -> int | None:
        """Solver-aware work units on the distinction axis, or ``None``.

        Matches the weighted sum :func:`mechanism_workloads` charges via
        :func:`pair_work_units`, so :func:`runtime_seconds` applies to it
        consistently across exact kernels, ``UPPER_BOUND``, and enumerated
        runs. The system-partition sweep has its own weight in
        :attr:`system_partition_units`.
        """
        if self.solver_distinction_units is not None:
            return self.solver_distinction_units
        if self.purview_evaluations is None or self.mechanism_partition_sweeps is None:
            return None
        return (
            PURVIEW_EVALUATION_UNITS * self.purview_evaluations
            + self.mechanism_partition_sweeps
        )

    @property
    def system_partition_units(self) -> int | None:
        """Estimated work units for the system partition search.

        Priced per active solver: ``"tabulated"`` prices vectorized IIT 4.0
        table evaluation (``n <= 8``); ``"dp"`` prices exact Dinkelbach-DP
        (``n >= 9``); ``"upper_bound"`` and ``"upper_bound_factored"`` price
        ``O(n²)`` sensitivity-guided local search; ``"iit3"`` prices one
        cause-effect structure per system cut; otherwise bills
        :data:`SYSTEM_PARTITION_UNITS` per enumerated partition.
        """
        if self.system_solver in ("upper_bound", "upper_bound_factored"):
            return max(1, _UPPER_BOUND_SIA_UNITS_PER_N2 * self.n_units * self.n_units)
        if self.system_partitions is None:
            return None
        if self.system_solver == "tabulated":
            return (
                0
                if self.system_partitions == 0
                else _TABULATED_SIA_BASE_UNITS
                + self.system_partitions // _TABULATED_SIA_DIVISOR
            )
        if self.system_solver == "dp":
            return _DP_SIA_BASE_UNITS + (3**self.n_units) // _DP_SIA_UNITS_DIVISOR
        if self.system_solver == "iit3":
            per_cut = (
                self.distinction_units
                if self.distinction_units is not None
                else max(
                    1, (1 << (2 * self.n_units)) * _IIT3_PER_CUT_STATE_SQUARED_FACTOR
                )
            )
            return (
                0
                if self.system_partitions == 0
                else max(1, self.system_partitions * max(1, per_cut))
            )
        return system_partition_stride_units(self.system_partitions)

    @property
    def specified_state_units(self) -> int | None:
        """Estimated work units for the IIT 4.0 specified-state search."""
        if self.specified_state_evaluations is None:
            return None
        if self.specified_state_evaluations == 0:
            return 0
        return max(
            1,
            self.specified_state_evaluations // _SPECIFIED_STATE_UNITS_DIVISOR,
        )

    @property
    def total_units(self) -> int:
        """Total estimated work units across all active axes."""
        return (
            (self.system_partition_units or 0)
            + (self.specified_state_units or 0)
            + (self.distinction_units or 0)
        )

    @property
    def estimated_seconds(self) -> float:
        """Estimated single-core CPU seconds on reference hardware.

        Converts :attr:`total_units` using :func:`runtime_seconds`.
        """
        return runtime_seconds(self.total_units)

    def _qualifier(self) -> str:
        walk_capped = self.capped if self.walk_capped is None else self.walk_capped
        return "≥" if walk_capped else "="

    def _pandas_record(self) -> dict:
        return {
            "n_units": self.n_units,
            "state_space_size": self.state_space_size,
            "compute": self.compute,
            "system_partitions": self.system_partitions,
            "system_solver": self.system_solver,
            "mechanism_solver": self.mechanism_solver,
            "specified_state_evaluations": self.specified_state_evaluations,
            "mechanisms": self.mechanisms,
            "purview_evaluations": self.purview_evaluations,
            "mechanism_partition_sweeps": self.mechanism_partition_sweeps,
            "relations_closed_form": self.relations_closed_form,
            "possible_distinctions": self.possible_distinctions,
            "possible_relations": self.possible_relations,
            "total_units": self.total_units,
            "estimated_seconds": self.estimated_seconds,
            "capped": self.capped,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        q = self._qualifier()
        rows = [
            Row("Units", str(self.n_units)),
            Row("State space", format_count(self.state_space_size)),
        ]
        if self.system_partitions is not None:
            rows.append(
                Row("System partitions", f"{q} {format_count(self.system_partitions)}")
            )
        if self.system_solver == "tabulated":
            rows.append(Row("System solver", "tabulated (vectorized)"))
        elif self.system_solver == "dp":
            rows.append(Row("System solver", "exact DP (no enumeration)"))
        elif self.system_solver == "upper_bound":
            rows.append(Row("System solver", "upper bound (local search)"))
        elif self.system_solver == "upper_bound_factored":
            rows.append(Row("System solver", "upper bound (factored elimination)"))
        elif self.system_solver == "iit3":
            rows.append(Row("System solver", "IIT 3.0 (per-cut CES)"))
        if self.specified_state_evaluations is not None:
            rows.append(
                Row(
                    "Specified-state evaluations",
                    format_count(self.specified_state_evaluations),
                )
            )
        if self.mechanisms is not None:
            rows.append(Row("Mechanisms", format_count(self.mechanisms)))
        if self.mechanism_solver == "upper_bound":
            rows.append(Row("Mechanism solver", "upper bound (local search)"))
        if self.purview_evaluations is not None:
            rows.append(
                Row(
                    "Purview evaluations",
                    f"{q} {format_count(self.purview_evaluations)}",
                )
            )
        if self.mechanism_partition_sweeps is not None:
            rows.append(
                Row(
                    "Mechanism partition sweeps",
                    f"{q} {format_count(self.mechanism_partition_sweeps)}",
                )
            )
        if self.relations_closed_form is not None:
            rows.append(
                Row(
                    "Relations",
                    "closed form" if self.relations_closed_form else "enumerated",
                )
            )
        if self.possible_distinctions is not None:
            rows.append(
                Row("Possible distinctions", format_count(self.possible_distinctions))
            )
        if self.possible_relations is not None:
            rows.append(Row("Possible relations", format_count(self.possible_relations)))
        rows.append(Row("Capped", self.capped))
        return Description(
            title="AnalysisEstimate",
            subtitle=f"{self.n_units} units, {self.compute or 'full analysis'}",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"AnalysisEstimate(n_units={self.n_units}, compute={self.compute!r})"
            ),
        )


def estimate_analysis(
    substrate: Substrate,
    state: Any = None,
    *,
    subset: Any = None,
    formalism: str | None = None,
    compute: str | None = None,
    congruent: bool = True,
    grains: Any = None,
    limit: int = 1_000_000,
    scope: Any | None = None,
) -> Any:
    """Count the workload of an analysis or grain search, without running it.

    Counts the system partitions, connectivity-pruned purviews, and mechanism
    partitions considered under the active configuration or ``formalism``. Each
    count is state-independent. When ``grains`` is ``True`` or a
    :class:`~pyphi.macro.SearchBounds`, mirrors :func:`pyphi.analyze` by
    delegating to :func:`pyphi.macro.estimate.estimate_search`.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    state : optional
        Accepted so the call can mirror ``analyze(substrate, state)``. The
        counts do not depend on it; it is only checked to have one entry per
        unit (or a valid micro-state history when ``grains`` raises the
        update grain).
    subset : optional
        Node indices (or labels) of the candidate system; ``None`` uses
        the whole substrate. Incompatible with ``grains``.
    formalism : str or None, optional
        Leave unset to count under the active configuration. A version name
        counts the analysis that ``analyze(..., formalism=...)`` would run;
        it applies to this call only.
    compute : str or None, optional
        ``None`` and ``"full"`` estimate the full analysis. ``"sia"``
        includes the system search, ``"distinctions"`` skips system
        partitions, and ``"ces"`` includes both the system search and
        distinctions. To estimate a callable, name the computation it runs.
        Incompatible with ``grains``.
    congruent : bool, optional
        As in :func:`~pyphi.analyze`. Under IIT 4.0 a distinctions-only
        analysis includes the specified-state search by default. Pass
        ``False`` with ``compute="distinctions"`` to estimate unfiltered
        distinctions without this search.
    grains : bool or SearchBounds or None, optional
        ``None`` or ``False`` estimates a single-system analysis. ``True``
        or a :class:`~pyphi.macro.SearchBounds` instance estimates the
        bounded grain search via :func:`pyphi.macro.estimate.estimate_search`
        and returns a :class:`~pyphi.macro.estimate.SearchEstimate`.
    limit : int, optional
        Candidate mechanisms, candidate purviews (including rejected ones),
        and partitions enumerated by extension schemes each cost one unit.
        Built-in partition counts and dense, unscoped counts are analytical.
        When an unscoped connectivity walk exceeds the budget, singleton
        mechanisms and the whole-system pair give lower bounds. The relation
        ceiling is omitted when its integer representation alone requires more
        than ``limit`` Python integer digits.
    scope : :class:`~pyphi.scope.CESScope`, optional
        Restrict the counted mechanisms and purviews to the scope's
        feasibility surface. Affects only the distinction axis; the
        system-partition count and the structural ceilings
        (``possible_distinctions``, ``possible_relations``) are properties
        of the full system. Incompatible with ``grains``.

    Returns
    -------
    AnalysisEstimate or SearchEstimate
        The counted workload.

    Raises
    ------
    ValueError
        If the computation is unknown, is a callable, or conflicts with
        ``scope``, ``congruent``, or ``grains``. Also raised for an unknown
        formalism or a state with the wrong shape.

    Examples
    --------
    >>> from pyphi import examples
    >>> est = estimate_analysis(examples.basic_substrate())
    >>> est.mechanisms
    7
    >>> est.system_partitions
    22
    """
    from pyphi.analysis import _validate_congruent
    from pyphi.analysis import _validate_scope
    from pyphi.substrate import Substrate as _Substrate
    from pyphi.system import System as _System

    if not isinstance(substrate, _Substrate):
        hint = (
            "to estimate a System, pass its parts: pyphi.estimate_analysis("
            "system.substrate, system.state, subset=system.unit_indices)"
            if isinstance(substrate, _System)
            else "build one with pyphi.Substrate(tpm, cm=cm)"
        )
        raise TypeError(f"expected a Substrate, got {type(substrate).__name__}; {hint}")
    if callable(compute):
        raise ValueError(
            "estimate_analysis cannot price a callable compute, since its cost "
            "is whatever the callable does; estimate the computation it runs "
            "('sia', 'ces' or 'distinctions') instead"
        )
    if compute == "full":
        compute = None
    if compute not in (None, "sia", "ces", "distinctions"):
        raise ValueError(
            f"unknown compute: {compute!r}; expected 'sia', 'ces', "
            "'distinctions', 'full', or None for the full analysis"
        )
    _validate_scope(scope, compute)
    _validate_congruent(congruent, compute)

    if grains is not None and grains is not False:
        from pyphi.macro.estimate import estimate_search
        from pyphi.macro.search import SearchBounds

        if subset is not None:
            raise ValueError(
                "grains cannot be combined with subset: the grain search "
                "assembles candidate systems over the whole universe"
            )
        if compute is not None:
            raise ValueError(
                "grains cannot be combined with compute: the grain search "
                "estimates its candidate-system sweep"
            )
        if scope is not None:
            raise ValueError(
                "grains cannot be combined with scope: the grain search "
                "evaluates candidate systems at the SIA level"
            )
        if grains is True:
            bounds = SearchBounds()
        elif isinstance(grains, SearchBounds):
            bounds = grains
        else:
            raise ValueError(
                f"grains must be True, False, or a SearchBounds instance; got {grains!r}"
            )
        if state is not None:
            if bounds.max_micro_grain == 1:
                if len(state) != substrate.size:
                    raise ValueError(
                        f"state {state!r} has {len(state)} entries but the substrate "
                        f"has {substrate.size} units"
                    )
            else:
                valid_history = len(state) == bounds.max_micro_grain and all(
                    hasattr(entry, "__len__") and len(entry) == substrate.size
                    for entry in state
                )
                if not valid_history:
                    raise ValueError(
                        f"state must be a sequence of {bounds.max_micro_grain} micro "
                        f"states of length {substrate.size} for bounds with "
                        f"max_micro_grain={bounds.max_micro_grain}"
                    )
        return estimate_search(
            substrate, bounds=bounds, formalism=formalism, limit=limit
        )

    if state is not None and len(state) != substrate.size:
        raise ValueError(
            f"state {state!r} has {len(state)} entries but the substrate has "
            f"{substrate.size} units; to estimate a candidate system, pass "
            "its units as subset="
        )
    from pyphi.conf import presets

    with presets.use(formalism):
        return _estimate_analysis(
            substrate, subset, compute, limit, scope, congruent=congruent
        )


def _axis_candidates(indices, axis, counter):
    """Charge each candidate visited, generating explicit sets directly."""
    from pyphi import utils

    explicit = axis is not None and axis.explicit is not None
    if explicit:
        candidates = utils.explicit_subsets(indices, axis.explicit)
    else:
        candidates = utils.powerset(
            indices, nonempty=True, max_size=axis.order_bound() if axis else None
        )
    for candidate in candidates:
        counter.charge(1)
        if axis is None or explicit or axis.admits(candidate):
            yield candidate


def _reachable_purview_units(
    rows: list[int],
    bits: list[int],
    indices: tuple[int, ...],
    direction: Any,
    mechanism: tuple[int, ...],
) -> tuple[int, ...]:
    """Units in ``indices`` directly connected to ``mechanism`` in ``direction``."""
    from pyphi.direction import Direction

    if direction == Direction.EFFECT:
        mech_out = 0
        for i in mechanism:
            mech_out |= rows[i]
        return tuple(j for j in indices if mech_out & bits[j])
    mech_mask = 0
    for i in mechanism:
        mech_mask |= bits[i]
    return tuple(j for j in indices if rows[j] & mech_mask)


_DEFAULT_BLOCK_REDUCIBLE = connectivity.block_reducible


def _purviews(substrate, indices, direction, mechanism, scope, counter, cm_masks=None):
    axis = scope.purview_axis(direction, mechanism) if scope else None
    rows, bits = (
        cm_masks if cm_masks is not None else connectivity._cm_masks(substrate.cm)
    )
    reachable = _reachable_purview_units(rows, bits, indices, direction, mechanism)
    if not reachable:
        return
    if len(mechanism) > 1 and connectivity._block_reducible_masks(
        rows, bits, *direction.order(mechanism, reachable)
    ):
        return
    if (
        axis is not None
        and axis.containing is not None
        and not frozenset(axis.containing) <= frozenset(reachable)
    ):
        return
    use_masks = connectivity.block_reducible is _DEFAULT_BLOCK_REDUCIBLE
    for purview in _axis_candidates(reachable, axis, counter):
        src, dst = direction.order(mechanism, purview)
        reducible = (
            connectivity._block_reducible_masks(rows, bits, src, dst)
            if use_masks
            else connectivity.block_reducible(substrate.cm, src, dst)
        )
        if not reducible:
            yield purview


def scoped_mechanism_count(indices: tuple[int, ...], mech_axis: Any) -> int:
    """Exact count of candidate mechanisms admitted by ``mech_axis`` over ``indices``."""
    idx_set = frozenset(indices)
    if mech_axis.explicit is not None:
        return sum(1 for m in mech_axis.explicit if m and idx_set.issuperset(m))
    within_set = None if mech_axis.within is None else frozenset(mech_axis.within)
    pool_size = sum(1 for u in indices if within_set is None or u in within_set)
    req = (
        () if mech_axis.containing is None else tuple(sorted(set(mech_axis.containing)))
    )
    if req and (
        not frozenset(req) <= idx_set
        or (within_set is not None and not frozenset(req) <= within_set)
    ):
        return 0
    lo = max(1, mech_axis.min_order or 1, len(req))
    hi = (
        pool_size if mech_axis.max_order is None else min(pool_size, mech_axis.max_order)
    )
    if lo > hi:
        return 0
    extra_pool = pool_size - len(req)
    return sum(math.comb(extra_pool, k - len(req)) for k in range(lo, hi + 1))


_scoped_mechanism_count = scoped_mechanism_count


def _classify_system_solver(
    substrate: Substrate,
    indices: tuple[int, ...],
    state_space_size: int,
) -> tuple[str, int | None]:
    """Return ``(system_solver, factored_spec_entries)`` for active IIT config."""
    from pyphi.conf import config
    from pyphi.formalism.iit4._system_mip import config_uses_dp
    from pyphi.formalism.iit4._system_mip import config_uses_tabulated
    from pyphi.formalism.iit4._upper_bound_mip import DENSE_STATE_LIMIT
    from pyphi.formalism.iit4._upper_bound_mip import config_uses_upper_bound
    from pyphi.formalism.iit4._upper_bound_mip import estimate_factored_spec_entries

    if config.formalism.iit.version == "IIT_3_0":
        return "iit3", None
    m = len(indices)
    if config_uses_upper_bound(m):
        factored_entries = (
            estimate_factored_spec_entries(substrate, indices)
            if state_space_size > DENSE_STATE_LIMIT
            else None
        )
        solver = (
            "upper_bound_factored" if factored_entries is not None else "upper_bound"
        )
        return solver, factored_entries
    if config_uses_dp(m):
        return "dp", None
    if config_uses_tabulated(m):
        return "tabulated", None
    return "enumerated", None


def _weakly_connected_components(cm: np.ndarray) -> list[tuple[int, ...]]:
    """Partition ``range(len(cm))`` into weakly connected components."""
    n = cm.shape[0]
    cm_bool = np.asarray(cm, dtype=bool)
    undirected = cm_bool | cm_bool.T
    visited = [False] * n
    components: list[tuple[int, ...]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(undirected[u]):
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    stack.append(vi)
        comp.sort()
        components.append(tuple(comp))
    return components


def _dense_pair_totals(size: int, formula: Any, fast_mech: bool) -> tuple[int, int, int]:
    """Return ``(purview_evaluations, sweeps, work_units)`` for a dense component."""
    from pyphi.direction import Direction

    nsets = (1 << size) - 1
    sweeps = 0
    work_units = 0
    for a in range(1, size + 1):
        ca = math.comb(size, a)
        for b in range(1, size + 1):
            mult = ca * math.comb(size, b)
            raw = formula(a, b)
            sweeps += 2 * mult * raw
            work_units += mult * (
                pair_work_units(
                    a,
                    b,
                    Direction.CAUSE,
                    raw_sweeps=raw,
                    fast_kernel_enabled=fast_mech,
                )
                + pair_work_units(
                    a,
                    b,
                    Direction.EFFECT,
                    raw_sweeps=raw,
                    fast_kernel_enabled=fast_mech,
                )
            )
    return 2 * nsets**2, sweeps, work_units


def _count_scoped_distinctions(
    substrate: Substrate,
    indices: tuple[int, ...],
    unit_scope: Any,
    scheme: Any,
    formula: Any,
    counter: _Counter,
    *,
    fast_mech: bool,
) -> tuple[int, int, int, int]:
    """Count ``(mechanisms, purview_evaluations, sweeps, work_units)`` under scope."""
    from pyphi.direction import Direction
    from pyphi.scope import enumerate_scoped_mechanisms_from_cm

    cm_masks = connectivity._cm_masks(substrate.cm)
    mechanisms = _scoped_mechanism_count(indices, unit_scope.mechanisms)
    purview_evaluations = 0
    sweeps = 0
    work_units = 0
    for direction in (Direction.CAUSE, Direction.EFFECT):
        for mechanism in enumerate_scoped_mechanisms_from_cm(
            substrate.cm,
            indices,
            unit_scope,
            directions=(direction,),
            only_positive_phi=True,
            on_step=lambda: counter.charge(1),
        ):
            for purview in _purviews(
                substrate,
                indices,
                direction,
                mechanism,
                unit_scope,
                counter,
                cm_masks=cm_masks,
            ):
                purview_evaluations += 1
                raw = _pair_count(scheme, formula, mechanism, purview, counter)
                sweeps += raw
                work_units += pair_work_units(
                    len(mechanism),
                    len(purview),
                    direction,
                    raw_sweeps=raw,
                    fast_kernel_enabled=fast_mech,
                )
    return mechanisms, purview_evaluations, sweeps, work_units


def _count_unscoped_distinctions(
    substrate: Substrate,
    indices: tuple[int, ...],
    scheme: Any,
    formula: Any,
    counter: _Counter,
    *,
    fast_mech: bool,
) -> tuple[int, int, int, int, bool]:
    """Count ``(mechanisms, purview_evaluations, sweeps, work_units, walk_capped)``."""
    from pyphi.direction import Direction

    m = len(indices)
    nsets = (1 << m) - 1
    cm = substrate.cm[np.ix_(indices, indices)]
    if formula is not None and cm.all():
        purview_evaluations, sweeps, work_units = _dense_pair_totals(
            m, formula, fast_mech
        )
        return nsets, purview_evaluations, sweeps, work_units, False
    if formula is not None and nsets * (1 + 2 * nsets) > counter.limit:
        # Irreducible (mechanism, purview) pairs lie within a single weakly
        # connected component of ``cm``. Modular or disconnected substrates can
        # therefore be counted exactly even when ``2^m`` exceeds ``limit``.
        components = _weakly_connected_components(cm)
        sparse_work = 0
        dense_flags: list[bool] = []
        for comp in components:
            k = len(comp)
            if k == 1:
                dense_flags.append(bool(cm[comp[0], comp[0]]))
                continue
            is_dense = bool(cm[np.ix_(comp, comp)].all())
            dense_flags.append(is_dense)
            if not is_dense:
                c_nsets = (1 << k) - 1
                sparse_work += c_nsets * (1 + 2 * c_nsets)
        if sparse_work <= counter.limit:
            purview_evaluations = 0
            sweeps = 0
            work_units = 0
            cm_masks = connectivity._cm_masks(substrate.cm)
            for comp, is_dense in zip(components, dense_flags, strict=True):
                k = len(comp)
                if k == 1:
                    if is_dense:
                        pe, sw, wu = _dense_pair_totals(1, formula, fast_mech)
                        purview_evaluations += pe
                        sweeps += sw
                        work_units += wu
                    continue
                if is_dense:
                    pe, sw, wu = _dense_pair_totals(k, formula, fast_mech)
                    purview_evaluations += pe
                    sweeps += sw
                    work_units += wu
                    continue
                comp_indices = tuple(indices[i] for i in comp)
                for mechanism in _axis_candidates(comp_indices, None, counter):
                    for direction in (Direction.CAUSE, Direction.EFFECT):
                        for purview in _purviews(
                            substrate,
                            comp_indices,
                            direction,
                            mechanism,
                            None,
                            counter,
                            cm_masks=cm_masks,
                        ):
                            purview_evaluations += 1
                            raw = _pair_count(
                                scheme, formula, mechanism, purview, counter
                            )
                            sweeps += raw
                            work_units += pair_work_units(
                                len(mechanism),
                                len(purview),
                                direction,
                                raw_sweeps=raw,
                                fast_kernel_enabled=fast_mech,
                            )
            return nsets, purview_evaluations, sweeps, work_units, False

        purview_evaluations = 0
        sweeps = 0
        work_units = 0
        for direction, degrees in (
            (Direction.CAUSE, cm.sum(axis=0)),
            (Direction.EFFECT, cm.sum(axis=1)),
        ):
            for degree in degrees:
                for p in range(1, int(degree) + 1):
                    count = math.comb(int(degree), p)
                    raw = formula(1, p)
                    sweeps += count * raw
                    purview_evaluations += count
                    work_units += count * pair_work_units(
                        1,
                        p,
                        direction,
                        raw_sweeps=raw,
                        fast_kernel_enabled=fast_mech,
                    )
        walk_capped = m > 1 and bool(cm.any())
        if walk_capped and counter.spent < counter.limit:
            counter.charge(1)
            if not connectivity.block_reducible(substrate.cm, indices, indices):
                raw_full = formula(m, m)
                purview_evaluations += 2
                sweeps += 2 * raw_full
                work_units += pair_work_units(
                    m,
                    m,
                    Direction.CAUSE,
                    raw_sweeps=raw_full,
                    fast_kernel_enabled=fast_mech,
                ) + pair_work_units(
                    m,
                    m,
                    Direction.EFFECT,
                    raw_sweeps=raw_full,
                    fast_kernel_enabled=fast_mech,
                )
        return nsets, purview_evaluations, sweeps, work_units, walk_capped

    mechanisms = 0
    purview_evaluations = 0
    sweeps = 0
    work_units = 0
    cm_masks = connectivity._cm_masks(substrate.cm)
    for mechanism in _axis_candidates(indices, None, counter):
        mechanisms += 1
        for direction in (Direction.CAUSE, Direction.EFFECT):
            for purview in _purviews(
                substrate,
                indices,
                direction,
                mechanism,
                None,
                counter,
                cm_masks=cm_masks,
            ):
                purview_evaluations += 1
                raw = _pair_count(scheme, formula, mechanism, purview, counter)
                sweeps += raw
                work_units += pair_work_units(
                    len(mechanism),
                    len(purview),
                    direction,
                    raw_sweeps=raw,
                    fast_kernel_enabled=fast_mech,
                )
    return mechanisms, purview_evaluations, sweeps, work_units, False


def _estimate_analysis(
    substrate: Substrate,
    subset: Any,
    compute: str | None,
    limit: int,
    scope: Any | None,
    *,
    congruent: bool,
) -> AnalysisEstimate:
    """Count the workload of one analysis under the active configuration."""
    from pyphi.conf import config
    from pyphi.formalism.iit4._mechanism_mip import config_uses_fast_mechanism_kernel
    from pyphi.scope import _normalize_scope

    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    m = len(indices)
    alphabet = substrate.factored_tpm.alphabet_sizes
    state_space_size = 1
    for i in indices:
        state_space_size *= int(alphabet[i])
    unit_scope = _normalize_scope(scope, substrate.unit_labels)
    scope = "full" if compute is None else compute
    version = config.formalism.iit.version

    # A cause-effect structure embeds its own system irreducibility analysis
    # (Eq. 58), so it pays the system-partition axis too. Only
    # ``"distinctions"`` skips that axis.
    counts_system_partitions = scope in ("full", "sia", "ces")
    counts_distinctions = scope in ("full", "ces", "distinctions")

    # Classify the active system MIP solver before running the walk so
    # tabulated, DP, upper-bound, and IIT 3.0 regimes price the work run.
    system_solver: str | None = None
    factored_spec_entries: int | None = None
    if counts_system_partitions:
        system_solver, factored_spec_entries = _classify_system_solver(
            substrate, indices, state_space_size
        )

    mechanism_solver: str | None = None
    fast_mech = False
    if counts_distinctions:
        fast_mech = config_uses_fast_mechanism_kernel()
        if fast_mech and config.formalism.iit.mip_search == "UPPER_BOUND":
            mechanism_solver = "upper_bound"
        elif fast_mech:
            mechanism_solver = "fast"
        else:
            mechanism_solver = "enumerated"

    # Congruence needs the system state even without a partition search.
    # The distinctions path can use elimination independently of mip_search.
    if version.startswith("IIT_4_0") and congruent:
        if not counts_system_partitions:
            from pyphi.formalism.iit4 import _requires_factored_specification
            from pyphi.formalism.iit4._upper_bound_mip import (
                estimate_factored_spec_entries,
            )

            if _requires_factored_specification(m, state_space_size):
                factored_spec_entries = estimate_factored_spec_entries(
                    substrate, indices
                )
        specified_state_evaluations: int | None = (
            2 * factored_spec_entries
            if factored_spec_entries is not None
            else 2 * state_space_size
        )
    else:
        specified_state_evaluations = None

    counter = _Counter(limit)
    walk_capped = False
    system_partition_count = None
    mechanisms = None
    purview_evaluations = None
    sweeps = None
    distinction_work_units: int | None = None
    try:
        if counts_system_partitions and (
            system_solver not in ("upper_bound", "upper_bound_factored") or m <= 64
        ):
            system_partition_count = _system_partition_count(m, counter, indices)
        if counts_distinctions:
            mechanisms = purview_evaluations = sweeps = distinction_work_units = 0
            scheme = _mechanism_scheme()
            formula = _mechanism_formula(scheme)
            if unit_scope is not None:
                (
                    mechanisms,
                    purview_evaluations,
                    sweeps,
                    distinction_work_units,
                ) = _count_scoped_distinctions(
                    substrate,
                    indices,
                    unit_scope,
                    scheme,
                    formula,
                    counter,
                    fast_mech=fast_mech,
                )
            else:
                (
                    mechanisms,
                    purview_evaluations,
                    sweeps,
                    distinction_work_units,
                    walk_capped,
                ) = _count_unscoped_distinctions(
                    substrate,
                    indices,
                    scheme,
                    formula,
                    counter,
                    fast_mech=fast_mech,
                )
    except _LimitReached as reached:
        walk_capped = True
        if counts_system_partitions and system_partition_count is None:
            system_partition_count = reached.lower_bound

    capped = walk_capped
    relations_closed_form = None
    possible_distinctions = None
    possible_relations = None
    if version.startswith("IIT_4_0") and counts_distinctions:
        from pyphi.formalism.iit4 import bounds

        # A ``"distinctions"`` analysis stops before relations.
        unfolds_relations = scope != "distinctions"
        if unfolds_relations:
            relations_closed_form = (
                config.formalism.iit.relation_computation == "ANALYTICAL"
            )
        if all(int(alphabet[i]) == 2 for i in indices):
            possible_distinctions = bounds.number_of_possible_distinctions(m)
            if unfolds_relations:
                # Writing the exact integer takes one bit per distinction.
                # On a 40-unit substrate the result alone would need 128 GiB.
                if possible_distinctions <= max(1, limit) * sys.int_info.bits_per_digit:
                    possible_relations = bounds.number_of_possible_relations(m)
                else:
                    capped = True

    return AnalysisEstimate(
        n_units=m,
        state_space_size=state_space_size,
        compute=compute,
        system_partitions=system_partition_count,
        specified_state_evaluations=specified_state_evaluations,
        mechanisms=mechanisms,
        purview_evaluations=purview_evaluations,
        mechanism_partition_sweeps=sweeps,
        relations_closed_form=relations_closed_form,
        possible_distinctions=possible_distinctions,
        possible_relations=possible_relations,
        capped=capped,
        system_solver=system_solver,
        walk_capped=walk_capped,
        mechanism_solver=mechanism_solver,
        solver_distinction_units=distinction_work_units,
    )


def partition_sweep_count(mechanism_size: int, purview_size: int) -> int:
    """Memoized mechanism-partition count for one (mechanism, purview) pair
    under the active mechanism partition scheme."""
    scheme = _mechanism_scheme()
    formula = _mechanism_formula(scheme)
    if formula is not None:
        return formula(mechanism_size, purview_size)
    return _enumerated_count(
        scheme(
            tuple(range(mechanism_size)),
            tuple(range(mechanism_size, mechanism_size + purview_size)),
            None,
        ),
        _Counter(math.inf),
    )


def mechanism_workloads(
    substrate: Substrate,
    subset: Any = None,
    scope: Any | None = None,
    limit: int = 10_000_000,
) -> dict[tuple[int, ...], MechanismWorkload]:
    """Per-mechanism workload under a scope, keyed by mechanism.

    Each mechanism's :class:`MechanismWorkload` prices its scoped
    ``(direction, purview)`` triples using :func:`pair_work_units`, and
    records the state-space size of its largest scoped purview. Summed over
    all mechanisms, the units equal the scoped
    :attr:`AnalysisEstimate.distinction_units`.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    subset : optional
        Node indices (or labels) of the candidate system; ``None`` uses
        the whole substrate.
    scope : :class:`~pyphi.scope.CESScope`, optional
        Restrict the counted mechanisms and purviews.
    limit : int, optional
        Work budget for the counting walk.

    Raises
    ------
    ValueError
        If the counting walk exceeds ``limit`` — the workload is then too
        large to plan; narrow the scope or raise the limit.
    """
    from pyphi.direction import Direction
    from pyphi.formalism.iit4._mechanism_mip import config_uses_fast_mechanism_kernel
    from pyphi.scope import CESScope
    from pyphi.scope import _normalize_scope
    from pyphi.scope import enumerate_scoped_mechanisms_from_cm

    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    alphabet = substrate.factored_tpm.alphabet_sizes
    counter = _Counter(limit)
    scheme = _mechanism_scheme()
    formula = _mechanism_formula(scheme)
    fast_mech = config_uses_fast_mechanism_kernel()
    cm_masks = connectivity._cm_masks(substrate.cm)
    resolved_scope = _normalize_scope(scope, substrate.unit_labels)
    workloads_acc: dict[tuple[int, ...], list[int]] = {}

    def _accumulate(mechanism: tuple[int, ...], direction: Any) -> tuple[int, int]:
        units = 0
        max_cells = 0
        for purview in _purviews(
            substrate,
            indices,
            direction,
            mechanism,
            resolved_scope,
            counter,
            cm_masks=cm_masks,
        ):
            raw = _pair_count(scheme, formula, mechanism, purview, counter)
            units += pair_work_units(
                len(mechanism),
                len(purview),
                direction,
                raw_sweeps=raw,
                fast_kernel_enabled=fast_mech,
            )
            max_cells = max(max_cells, math.prod(int(alphabet[u]) for u in purview))
        return units, max_cells

    try:
        if resolved_scope is not None and resolved_scope.mechanisms.explicit is not None:
            for mechanism in _axis_candidates(
                indices, resolved_scope.mechanisms, counter
            ):
                units = 0
                max_cells = 0
                for direction in (Direction.CAUSE, Direction.EFFECT):
                    d_units, d_cells = _accumulate(mechanism, direction)
                    units += d_units
                    max_cells = max(max_cells, d_cells)
                workloads_acc[tuple(mechanism)] = [units, max_cells]
        else:
            walk_scope = resolved_scope if resolved_scope is not None else CESScope()
            for direction in (Direction.CAUSE, Direction.EFFECT):
                for mechanism in enumerate_scoped_mechanisms_from_cm(
                    substrate.cm,
                    indices,
                    walk_scope,
                    directions=(direction,),
                    only_positive_phi=True,
                    on_step=lambda: counter.charge(1),
                ):
                    units, max_cells = _accumulate(mechanism, direction)
                    if units:
                        slot = workloads_acc.get(mechanism)
                        if slot is None:
                            workloads_acc[mechanism] = [units, max_cells]
                        else:
                            slot[0] += units
                            slot[1] = max(slot[1], max_cells)
    except _LimitReached:
        raise ValueError(
            f"mechanism workload walk exceeded limit={limit}; narrow the "
            "scope or raise the limit"
        ) from None
    return {
        mechanism: MechanismWorkload(units=pair[0], max_repertoire_cells=pair[1])
        for mechanism, pair in sorted(
            workloads_acc.items(), key=lambda item: (len(item[0]), item[0])
        )
    }
