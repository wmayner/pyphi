"""Estimate the work of an analysis before running it.

:func:`estimate_analysis` counts what :func:`pyphi.analyze` would have to
evaluate for one system: its partitions, its mechanisms and their purviews, and
the partitions of each mechanism. It computes no φ and usually takes a few
seconds at most. The work grows faster than exponentially with the number of
units, so make an estimate before analyzing more than a handful of them. See
:doc:`/howto/estimate-cost`.

To add up different kinds of work, the counts are converted to *work units*.
One work unit is about the work of evaluating one partition of a mechanism.
:func:`runtime_seconds` converts work units to CPU seconds and
:func:`units_for_runtime` converts back, both approximately. The remaining
functions help to divide a large analysis into the tasks of a
:mod:`pyphi.campaign`.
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
    from pyphi.analysis import AnalysisRequest
    from pyphi.analysis import Product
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
"""Work units for evaluating a mechanism over one purview in one direction.

This covers the repertoire and the search for the specified state, which take
about as long as evaluating 100 partitions. The partitions of the mechanism are
counted separately.
"""

SECONDS_PER_UNIT = 4.4e-5
"""CPU seconds per work unit on the reference processor.

The value describes large tasks of campaigns. Other processors differ, and a
system of a few units can take much less time per work unit. To measure the
value on another machine, run some tasks of a campaign there and call
:meth:`Campaign.calibrate <pyphi.campaign.Campaign.calibrate>`.
"""

SYSTEM_PARTITION_UNITS = 17
"""Work units for evaluating one system partition, if they are evaluated singly.

The searches that IIT 4.0 uses by default need much less work for each
partition. See ``system_solver`` in :class:`AnalysisEstimate`.
"""

_TABULATED_SIA_BASE_UNITS = 200
"""Fixed setup work units for vectorized tabulated IIT 4.0 SIA (``n <= 8``)."""

_TABULATED_SIA_DIVISOR = 120
"""Directed partitions per work unit for vectorized tabulated IIT 4.0 SIA."""

_DP_SIA_BASE_UNITS = 4500
"""Setup baseline for the exact Dinkelbach-DP system MIP solver (``n >= 9``)."""

_DP_SIA_UNITS_DIVISOR = 30
"""Number by which ``3**n`` is divided to give the work units of the exact
Dinkelbach-DP system MIP solver, besides :data:`_DP_SIA_BASE_UNITS`. Fitted to
systems of 9 to 16 units.
"""

_UPPER_BOUND_SIA_UNITS_PER_N2 = 4
"""Approximate work units per ``n²`` for the IIT 4.0 ``UPPER_BOUND`` local search
over system partitions.
"""

_SPECIFIED_STATE_UNITS_DIVISOR = 128
"""Candidate states scored per work unit in vectorized specified-state search."""

_TABULATED_PAIR_EXACT_CUTOFF = 250
"""Number of tabulated mechanism partitions that count as one work unit each."""

_TABULATED_PAIR_DIVISOR = 40
"""Tabulated mechanism partitions per work unit above that number."""

_IIT3_PER_CUT_STATE_SQUARED_FACTOR = 20
"""Fallback per-cut work multiplier when estimating IIT 3.0 SIA without a CES walk."""

REPERTOIRE_FACTOR = 4
"""Number of repertoires held in memory while the partitions of a mechanism are
evaluated.
"""

BASE_MEMORY_BYTES = 1 << 30
"""Memory allowed for each campaign task apart from repertoires, in bytes.

This is for Python, the imported packages, the substrate and the inputs of the
task.
"""

CACHE_HEADROOM_BYTES = 1 << 30
"""Memory allowed for the repertoires that a campaign task caches, in bytes.

A task keeps the repertoires of all its mechanisms, so its caches grow with the
number of mechanisms. :func:`shard_cache_budget_bytes` gives the size at which
they stop growing.
"""

_CACHE_RESERVE_BYTES = 256 * 1024**2

_MEMORY_STEP_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class MechanismWorkload:
    """The work and memory needed to evaluate one mechanism.

    Returned by :func:`mechanism_workloads`.

    Attributes
    ----------
    units : int
        Work units for all the purviews of the mechanism, in both directions.
    max_repertoire_cells : int
        The number of states of the largest purview, which is the size of the
        largest repertoire. :func:`shard_memory_bytes` converts it to bytes.
    """

    units: int
    max_repertoire_cells: int


def shard_memory_bytes(max_repertoire_cells: int) -> int:
    """Estimate the memory that one campaign task needs.

    Parameters
    ----------
    max_repertoire_cells : int
        The number of states in the largest repertoire of the task, as given by
        :class:`MechanismWorkload`.

    Returns
    -------
    int
        The memory in bytes. This is the size of four such repertoires, plus 1 GiB
        for cached repertoires and 1 GiB for everything else.
    """
    return (
        REPERTOIRE_FACTOR * 8 * max_repertoire_cells
        + BASE_MEMORY_BYTES
        + CACHE_HEADROOM_BYTES
    )


def shard_cache_budget_bytes(memory_bytes: int) -> int:
    """Return the size at which the caches of one campaign task stop growing.

    It is 256 MiB less than the memory of the task, because the task continues to
    allocate memory for its computations after the caches are full.

    Parameters
    ----------
    memory_bytes : int
        The memory requested for the task, in bytes.

    Returns
    -------
    int
        The size in bytes, at least 0.
    """
    return max(0, memory_bytes - _CACHE_RESERVE_BYTES)


def round_memory_bytes(n: int) -> int:
    """Round a number of bytes up to a multiple of 512 MiB.

    Parameters
    ----------
    n : int
        The number of bytes.

    Returns
    -------
    int
        The rounded number, at least 512 MiB.
    """
    return max(1, math.ceil(n / _MEMORY_STEP_BYTES)) * _MEMORY_STEP_BYTES


def system_partition_stride_units(total: int, stride: tuple[int, int] = (0, 1)) -> int:
    """Estimate the work of evaluating system partitions singly.

    The partitions can be divided among several tasks by giving each task every
    ``step``-th partition, from a different ``offset``.

    Parameters
    ----------
    total : int
        The number of system partitions.
    stride : tuple of int, optional
        ``(offset, step)`` for the partitions ``offset``, ``offset + step`` and so
        on. By default, all of them.

    Returns
    -------
    int
        Work units: :data:`SYSTEM_PARTITION_UNITS` for each partition.

    Raises
    ------
    ValueError
        If ``total`` is negative, or ``offset`` is not between 0 and ``step - 1``.
    """
    offset, step = stride
    if total < 0 or not 0 <= offset < step:
        raise ValueError("expected total >= 0 and 0 <= offset < step")
    count = (total + step - 1 - offset) // step
    return count * SYSTEM_PARTITION_UNITS


def runtime_seconds(units: float) -> float:
    """Convert work units to CPU seconds on the reference processor.

    Parameters
    ----------
    units : float
        The number of work units, such as :attr:`AnalysisEstimate.total_units`.

    Returns
    -------
    float
        The approximate time on one core. See :data:`SECONDS_PER_UNIT`.

    Examples
    --------
    >>> round(runtime_seconds(1e6))
    44
    """
    return units * SECONDS_PER_UNIT


def units_for_runtime(seconds: float) -> float:
    """Convert CPU seconds on the reference processor to work units.

    Use the result as ``units_per_job`` in :func:`pyphi.campaign.prepare_ces` to
    get tasks of about this length. When some tasks have run, the method of the
    same name on the result of :meth:`Campaign.calibrate
    <pyphi.campaign.Campaign.calibrate>` converts for the machine that ran them.

    Parameters
    ----------
    seconds : float
        The running time on one core.

    Returns
    -------
    float
        The approximate number of work units.

    Examples
    --------
    >>> round(units_for_runtime(3600))
    81818182
    """
    return seconds / SECONDS_PER_UNIT


class _LimitReached(Exception):
    """Counting needed more steps than the limit.

    ``lower_bound`` is a known lower bound on the count being taken at that point,
    or ``None``.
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
    """Count the partitions of a custom scheme by generating them, within the limit."""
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
    """The number of system partitions for each size in ``ms``.

    Built-in schemes have formulas, so every size is included. A custom scheme has
    to be enumerated, so sizes above :data:`_PARTITION_COUNT_CAP` are left out.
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
    """Estimate the work of evaluating a mechanism over one purview in one direction.

    The number depends on the method that the active configuration uses to find the
    minimum partition at these sizes.

    Parameters
    ----------
    mechanism_size, purview_size : int
        The number of units in the mechanism and in the purview.
    direction : Direction, optional
        The direction. The work can differ between causes and effects. By default,
        the larger of the two is returned.
    raw_sweeps : int, optional
        The number of mechanism partitions, if already counted.
    fast_kernel_enabled : bool, optional
        Whether the configuration allows the vectorized methods, if already known.

    Returns
    -------
    int
        Work units, including :data:`PURVIEW_EVALUATION_UNITS`.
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
    """Format a count for display, as a power of ten from 10¹⁵ upward.

    Parameters
    ----------
    value : int
        The count.

    Returns
    -------
    str
        The text, such as ``"1,061"`` or ``"~10^22"``.
    """
    if value < 10**15:
        return f"{value:,}"
    return f"~10^{math.floor(math.log10(value))}"


@dataclass(frozen=True)
class AnalysisEstimate(Displayable, ToPandasMixin):
    """The amount of work in an analysis, returned by :func:`estimate_analysis`.

    Every count is for one system. A count is ``None`` if the analysis has no such
    step, or if counting stopped before reaching it.

    Attributes
    ----------
    n_units : int
        The number of units in the system.
    state_space_size : int
        The number of states of the system, which is the size of its repertoires.
    compute : str or None
        The analysis that was counted: ``"sia"``, ``"ces"``, ``"distinctions"`` or,
        for the full analysis, ``None``.
    system_partitions : int or None
        The number of partitions of the system to compare. ``None`` also for the
        heuristic search over more than 64 units.
    specified_state_evaluations : int or None
        The size of the search for the system's specified state: the number of
        states, counted once for causes and once for effects. If the system has too
        many states to list, it is the number of table entries that the search
        computes instead.
    mechanisms : int or None
        The number of candidate mechanisms: 2ⁿ − 1 for n units, unless a ``scope``
        restricts them.
    purview_evaluations : int or None
        The number of combinations of a mechanism, a purview and a direction to
        evaluate. Combinations that the connections alone rule out are left out.
    mechanism_partition_sweeps : int or None
        The number of mechanism partitions to compare, added up over these
        combinations.
    relations_closed_form : bool or None
        Whether the sum of φ over the relations is computed with a formula
        (``True``, the default) or by listing the relations.
    possible_distinctions : int or None
        The largest number of distinctions that the system could have, 2ⁿ − 1.
        ``None`` if a unit has more than two states.
    possible_relations : int or None
        The largest number of relations that it could have. ``None`` if a unit has
        more than two states, or if the number is too long to write out.
    capped : bool
        Whether a count is incomplete, because of ``walk_capped`` or because
        ``possible_relations`` is too long to write out.
    walk_capped : bool or None
        Whether counting stopped at ``limit``. The counts are then lower bounds
        that can be far too low (see Notes).
    system_solver : str or None
        How the minimum partition of the system is found:

        - ``"tabulated"``: all partitions are evaluated together (up to 8 units).
        - ``"dp"``: an exact search that does not list the partitions (9 to 20
          units).
        - ``"upper_bound"`` and ``"upper_bound_factored"``: the heuristic search
          chosen with ``mip_search="UPPER_BOUND"``.
        - ``"iit3"``: under IIT 3.0, the cause-effect structure is computed again
          for every partition.
        - ``"enumerated"``: the partitions are evaluated one by one.
    mechanism_solver : str or None
        How the minimum partitions of the mechanisms are found: ``"fast"`` (exact
        vectorized methods), ``"upper_bound"`` (the heuristic search) or
        ``"enumerated"`` (one by one).
    solver_distinction_units : int or None
        The work units for the mechanisms. Use :attr:`distinction_units`.
    iit3_per_cut_units : int or None
        Under IIT 3.0, the work units for each partition of the system.

    Notes
    -----
    If ``walk_capped`` is ``True``, the work for mechanisms includes only the
    mechanisms of one unit, and the mechanism of all units over the purview of all
    units. With a ``scope`` or a custom partition scheme, it is what was counted
    before the limit. A small ``total_units`` or ``estimated_seconds`` then does not
    mean that the analysis is feasible. Estimate again with a larger ``limit``.

    IIT 3.0 has no specified state of the system and no relations, so the counts
    for them are ``None``, as are ``possible_distinctions`` and
    ``possible_relations``.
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
    iit3_per_cut_units: int | None = None

    @property
    def conditional_composition(self) -> bool:
        """Whether a tie between specified states could add work that is not counted.

        If specified states of the system tie with φₛ > 0, their Φ decides between
        them. This takes the distinctions and relations of the system, even for
        ``compute="sia"``. Ties depend on the state, which is not part of the estimate,
        so this is ``True`` whenever φₛ is computed under IIT 4.0. To see how much work
        it could be, estimate ``compute="distinctions"`` with ``congruent=False``.
        """
        return self.system_solver not in (None, "iit3")

    @property
    def distinction_units(self) -> int | None:
        """Work units for the mechanisms, or ``None`` if they are not evaluated.

        This is the sum of the work units given by :func:`mechanism_workloads`.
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
        """Work units for finding the minimum partition of the system, or ``None``.

        They depend on the method (``system_solver``), and are not proportional to the
        number of partitions for every method.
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
                self.iit3_per_cut_units
                if self.iit3_per_cut_units is not None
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
        """Work units for finding the specified state of the system, or ``None``."""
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
        """The work units of all the steps together."""
        return (
            (self.system_partition_units or 0)
            + (self.specified_state_units or 0)
            + (self.distinction_units or 0)
        )

    @property
    def estimated_seconds(self) -> float:
        """The approximate running time on one core, in CPU seconds.

        This is :attr:`total_units` converted by :func:`runtime_seconds`. Use it to
        tell seconds from days, not to predict a running time. See
        :data:`SECONDS_PER_UNIT`.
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
            "system_partition_units": self.system_partition_units,
            "conditional_composition": self.conditional_composition,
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
        if self.conditional_composition and self.compute in ("sia", "ces", None):
            rows.append(Row("If system states tie", "Full distinctions may be required"))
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
    compute: Product | None = None,
    congruent: bool = True,
    grains: Any = None,
    limit: int = 1_000_000,
    scope: Any | None = None,
) -> Any:
    """Count the work of an analysis without running it.

    Give the arguments that :func:`pyphi.analyze` would take. If the estimate is too
    large, analyze fewer units (``subset``), compute less (``compute="sia"``) or
    restrict the mechanisms and purviews (``scope``).

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    state : sequence, optional
        The state. The counts do not depend on it, and only its length is checked.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    compute : {"sia", "ces", "distinctions", "full"} or None, optional
        The analysis to estimate. ``None`` and ``"full"`` stand for the full
        analysis. A function cannot be estimated.
    congruent : bool, optional
        Whether ``compute="distinctions"`` keeps only the distinctions congruent
        with the system's specified state (the default). If ``False``, the search
        for the specified state is left out.
    grains : bool or SearchBounds, optional
        ``True`` or a :class:`~pyphi.macro.SearchBounds` to estimate the search over
        grains instead of the analysis of one system. It cannot be combined with
        ``subset``, ``compute`` or ``scope``.
    limit : int, optional
        The largest number of mechanisms and purviews to go through while counting,
        10⁶ by default. If a system needs more, counting stops, and the result has
        ``walk_capped`` set and is too low. Fully connected systems are counted
        with a formula unless there is a ``scope``, so the limit does not affect
        them.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate. By default, all of them.

    Returns
    -------
    AnalysisEstimate or SearchEstimate
        The counts, their total in work units (``total_units``) and an approximate
        running time (``estimated_seconds``). With ``grains``, a
        :class:`~pyphi.macro.estimate.SearchEstimate`.

    Raises
    ------
    TypeError
        If ``substrate`` is not a :class:`~pyphi.substrate.Substrate`, or ``scope``
        is not a :class:`~pyphi.scope.CESScope`.
    ValueError
        If ``compute`` or ``formalism`` is unknown, ``compute`` is a function,
        arguments that exclude each other are combined, or ``state`` or ``subset``
        does not fit the substrate.

    Notes
    -----
    The counts follow from the connections, the numbers of states and the
    configuration. The transition probabilities can change the work in ways that
    are not counted. A search may stop early at a partition with φ = 0, and some
    purviews are ruled out before they are evaluated. A tie between specified
    states adds work (see :attr:`AnalysisEstimate.conditional_composition`). Memory,
    and the time saved by caching or by parallel processes, are not estimated.

    Examples
    --------
    >>> from pyphi import examples
    >>> estimate = estimate_analysis(examples.basic_substrate())
    >>> estimate.system_partitions, estimate.mechanisms
    (22, 7)
    >>> estimate.walk_capped
    False
    """
    from pyphi.analysis import AnalysisRequest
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
    request = AnalysisRequest.resolve(
        compute, scope=scope, congruent=congruent, grains=grains, subset=subset
    )
    if request.bounds is not None:
        from pyphi.macro.estimate import estimate_search

        bounds = request.bounds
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
        return _estimate_analysis(substrate, subset, request, limit)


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
    """Count the mechanisms of a system that a scope allows.

    Parameters
    ----------
    indices : tuple of int
        The units of the system.
    mech_axis : AxisScope
        The restriction on mechanisms, with units given as indices.

    Returns
    -------
    int
        The number of mechanisms.
    """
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
) -> tuple[int, int, int, int, bool]:
    """Count ``(mechanisms, purview_evaluations, sweeps, work_units, walk_capped)``
    under a scope.
    """
    from pyphi.direction import Direction
    from pyphi.scope import enumerate_scoped_mechanisms_from_cm

    cm_masks = connectivity._cm_masks(substrate.cm)
    mechanisms = _scoped_mechanism_count(indices, unit_scope.mechanisms)
    purview_evaluations = 0
    sweeps = 0
    work_units = 0
    try:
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
    except _LimitReached:
        return mechanisms, purview_evaluations, sweeps, work_units, True
    return mechanisms, purview_evaluations, sweeps, work_units, False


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

    purview_evaluations = 0
    sweeps = 0
    work_units = 0
    cm_masks = connectivity._cm_masks(substrate.cm)
    try:
        for mechanism in _axis_candidates(indices, None, counter):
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
    except _LimitReached:
        return nsets, purview_evaluations, sweeps, work_units, True
    return nsets, purview_evaluations, sweeps, work_units, False


def _estimate_analysis(
    substrate: Substrate,
    subset: Any,
    request: AnalysisRequest,
    limit: int,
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
    compute, congruent = request.compute, request.congruent
    assert not callable(compute)
    unit_scope = _normalize_scope(request.scope, substrate.unit_labels)
    scope = "full" if compute is None else compute
    version = config.formalism.iit.version

    counts_system_partitions = request.needs_system_search
    counts_distinctions = request.needs_distinctions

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
    iit3_per_cut_units = None
    try:
        if counts_system_partitions and (
            system_solver not in ("upper_bound", "upper_bound_factored") or m <= 64
        ):
            system_partition_count = _system_partition_count(m, counter, indices)
        if counts_distinctions:
            scheme = _mechanism_scheme()
            formula = _mechanism_formula(scheme)
            if unit_scope is not None:
                (
                    mechanisms,
                    purview_evaluations,
                    sweeps,
                    distinction_work_units,
                    walk_capped,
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
        if system_solver == "iit3":
            # Every cut evaluates unrestricted concepts even if only a
            # scoped structure (or just the SIA) was requested.
            if counts_distinctions and unit_scope is None:
                iit3_per_cut_units = distinction_work_units
            elif not walk_capped:
                scheme = _mechanism_scheme()
                _, _, _, iit3_per_cut_units, walk_capped = _count_unscoped_distinctions(
                    substrate,
                    indices,
                    scheme,
                    _mechanism_formula(scheme),
                    counter,
                    fast_mech=False,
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
        iit3_per_cut_units=iit3_per_cut_units,
    )


def partition_sweep_count(mechanism_size: int, purview_size: int) -> int:
    """Count the partitions of a mechanism over one purview.

    The count is for the active ``mechanism_partition_scheme``.

    Parameters
    ----------
    mechanism_size, purview_size : int
        The number of units in the mechanism and in the purview.

    Returns
    -------
    int
        The number of partitions.
    """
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
    """Estimate the work and memory of each mechanism of a system.

    Use this to see which mechanisms are expensive, or to divide a cause-effect
    structure among the tasks of a campaign.

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate. By default, all of them.
    limit : int, optional
        The largest number of mechanisms and purviews to go through while counting,
        10⁷ by default.

    Returns
    -------
    dict of tuple of int to MechanismWorkload
        The estimate for each mechanism, given by its unit indices, from small to
        large. Mechanisms whose purviews are all reducible because of the
        connections are left out, unless ``scope`` lists them explicitly.

    Raises
    ------
    ValueError
        If counting needs more than ``limit`` steps. Raise the limit or narrow the
        scope.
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
