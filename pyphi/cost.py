"""Estimate the work of an analysis before running it.

:func:`estimate_analysis` counts what :func:`pyphi.analyze` would have to
evaluate for one system: its partitions, its mechanisms and their purviews, and
the partitions of each mechanism. It computes no φ and usually takes a few
seconds at most. The work grows faster than exponentially with the number of
units, so make an estimate before analyzing more than a handful of them. See
:doc:`/howto/estimate-cost`.

The counts are converted to CPU seconds with times that were measured on one computer.
To compare them with another one, run some tasks of a :mod:`pyphi.campaign` there and
call :meth:`Campaign.calibrate <pyphi.campaign.Campaign.calibrate>`. The remaining
functions help to divide a large analysis into such tasks.
"""

from __future__ import annotations

import functools
import math
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

from pyphi import _symmetry
from pyphi import connectivity
from pyphi import partition
from pyphi import utils
from pyphi.combinatorics import directed_set_partition_count
from pyphi.combinatorics import joint_bipartition_count as _joint_bipartitions
from pyphi.combinatorics import joint_partition_count as _joint_partitions
from pyphi.combinatorics import wedge_tripartition_count as _wedges
from pyphi.conf import config
from pyphi.core._mean_product import multiplications
from pyphi.core.tpm.marginalization import averaging_entries
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_duration
from pyphi.models.pandas import ToPandasMixin
from pyphi.scope import CESScope
from pyphi.scope import _iter_scoped_mechanisms
from pyphi.scope import _normalize_scope

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyphi.analysis import AnalysisRequest
    from pyphi.analysis import Product
    from pyphi.substrate import Substrate

__all__ = [
    "AnalysisEstimate",
    "MechanismWorkload",
    "estimate_analysis",
    "mechanism_workloads",
    "partition_sweep_count",
    "round_memory_bytes",
    "scoped_mechanism_count",
    "shard_memory_bytes",
]

_PARTITION_COUNT_CAP = 6

SECONDS_PER_SYSTEM_PARTITION = 1.5e-3
"""CPU seconds to evaluate one partition of a system by itself, under IIT 4.0."""

REPERTOIRE_FACTOR = 4
"""Number of repertoires held in memory while the partitions of a mechanism are
evaluated.
"""

BASE_MEMORY_BYTES = 1 << 30
"""Memory allowed for each campaign task apart from repertoires, in bytes.

This is for Python, the imported packages, the substrate, and the inputs of the
task.
"""

CACHE_HEADROOM_BYTES = 1 << 30
"""Memory allowed for the repertoires that a campaign task caches, in bytes.

A task keeps the repertoires of all its mechanisms, so its caches grow with the
number of mechanisms.
"""

_MEMORY_STEP_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class MechanismWorkload:
    """The time and memory needed to evaluate one mechanism.

    Returned by :func:`mechanism_workloads`.

    Attributes
    ----------
    seconds : float
        The approximate time for all the purviews of the mechanism, in both
        directions, in seconds on one core.
    max_repertoire_cells : int
        The number of states of the largest purview, which is the size of the
        largest repertoire. :func:`shard_memory_bytes` converts it to bytes.
    """

    seconds: float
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
    scheme = partition.system_partition_types[config.system_partition_scheme]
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
    scheme = partition.system_partition_types[config.system_partition_scheme]
    if scheme is partition.directed_set_partitions:
        return directed_set_partition_count(
            n, include_total=bool(config.system_partition_include_total)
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
    return partition.partition_types[config.mechanism_partition_scheme]


def _mechanism_formula(scheme):
    """Size-only count for a built-in generator, if applicable."""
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


# ---- times ----
#
# CPU seconds on one core of an Intel Xeon Gold 6138 (2 GHz), fitted to analyses of
# random networks of 2 to 20 units.


def _seconds(count: int, each: float) -> float:
    """Return the time for a number of steps, which can exceed the largest float."""
    return min(count, 10**300) * each


def _pair_seconds(
    mechanism_size: int,
    purview_size: int,
    direction: Direction,
    partitions: int | None = None,
) -> float:
    """Estimate the time to evaluate a mechanism over one purview in one direction.

    It depends on the method that the active configuration uses to find the minimum
    partition at these sizes. If the partitions do not have to be evaluated one by one,
    an upper bound of φ rules out most purviews first, so that the number of partitions
    hardly matters. ``partitions`` is this number, if it is known.
    """
    from pyphi.formalism.iit4 import _mechanism_mip

    if _mechanism_mip.solver(mechanism_size, purview_size, direction) != "enumerated":
        return 5e-4 * min(mechanism_size, purview_size)
    if partitions is None:
        partitions = partition_sweep_count(mechanism_size, purview_size)
    return 1e-3 + _seconds(partitions, 2e-4)


def _specified_state_work(
    substrate: Substrate, units: tuple[int, ...]
) -> tuple[int, float]:
    """Estimate the work of finding the states that a system specifies.

    Returns the number of states to evaluate, counted for causes and for effects, along
    with the estimated time. If there are too many states to list, the number is that of
    the table entries to compute instead, if the connections allow this.
    """
    from pyphi.formalism.iit4 import _large_systems

    sizes = [int(substrate.tpm.alphabet_sizes[u]) for u in units]
    states = math.prod(sizes)
    products = None
    entries = _large_systems.elimination_entries(substrate, units)
    if entries is None and not _large_systems.too_large(substrate, units):
        # The effect is compared with the average over all states of the system. Inputs
        # that only one unit has are averaged over beforehand.
        connected = substrate.cm[np.ix_(units, units)] != 0
        connected &= connected.sum(axis=1, keepdims=True) > 1
        inputs = [tuple(np.flatnonzero(column).tolist()) for column in connected.T]
        products = multiplications(inputs, sizes, dict(enumerate(sizes)))
    count = 2 * (states if entries is None else entries)
    seconds = 5e-4 * len(units) + _seconds(count, 3e-7) + _seconds(products or 0, 2e-10)
    return count, seconds


def _system_search_seconds(
    solver: str, substrate: Substrate, units: tuple[int, ...], partitions: int | None
) -> float:
    """Estimate the time to find the minimum partition of a system under IIT 4.0.

    How long an exact search takes depends on the probabilities. The value here is
    typical for sigmoid units with random weights, and others can take a sixtieth of it
    or twenty times as much.
    """
    if solver == "searched":
        return 0.03 + 5e-8 * 3 ** len(units)
    if solver == "tabulated":
        return 0.01 + 2e-7 * (partitions or 0)
    if solver == "enumerated":
        return _seconds(partitions or 0, SECONDS_PER_SYSTEM_PARTITION)
    # The faster search needs a unit's probabilities for every set of its inputs.
    connected = substrate.cm[np.ix_(units, units)]
    entries = np.exp2(connected.sum(axis=0)).sum()
    return 0.3 + 1e-4 * len(units) ** 2 + _seconds(entries, 2.5e-7)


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
        The analysis that was counted, such as ``"sia"``, or ``None`` for the full
        analysis.
    system_partitions : int or None
        The number of partitions of the system to compare. It is 0 if φₛ is zero
        because of the connections alone, for example if the system is not strongly
        connected. Also ``None`` for the heuristic search over more than 64 units.
    specified_state_evaluations : int or None
        The size of the search for the system's specified state: the number of
        states, counted once for causes and once for effects. If the system has too
        many states to list, it is the number of table entries that the search
        computes instead. It is 0 if only φₛ is computed and is zero because of the
        connections.
    mechanisms : int or None
        The number of candidate mechanisms: 2ⁿ − 1 for n units, unless a ``scope``
        restricts them.
    equivalent_mechanisms : int or None
        The number of these that need no search, because a symmetry of the system maps
        another mechanism to them. In a ring of equal units that are all in the same
        state, for example, one mechanism stands for all its rotations and reflections.
        The other counts include them, but not the time. A mechanism that needs no
        search anyway, because its connections make φ zero, is not included. This is 0
        if no ``state`` was given, because it depends on the state.
    purview_evaluations : int or None
        The number of combinations of a mechanism, a purview, and a direction to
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
    walk_capped : bool
        Whether counting stopped at ``limit``. The counts are then lower bounds
        that can be far too low (see Notes).
    system_solver : str or None
        How the minimum partition of the system is found, or ``None`` if there is no
        partition to compare:

        - ``"tabulated"``: all partitions are evaluated together, from tables of
          probabilities (up to 7 units).
        - ``"searched"``: an exact search that leaves most partitions out (8 to 20
          units).
        - ``"upper_bound"``: the faster search chosen with
          ``mip_search="UPPER_BOUND"``, which can miss the minimum partition.
        - ``"iit3"``: under IIT 3.0, the cause-effect structure is computed again
          for every partition.
        - ``"enumerated"``: the partitions are evaluated one by one.
    mechanism_solver : str or None
        How the minimum partitions of the mechanisms are found: ``"fast"`` (together,
        from tables of probabilities) or ``"enumerated"`` (one by one).
    system_partition_seconds : float or None
        The time to find the minimum partition of the system. It depends on the method
        (``system_solver``) and need not be proportional to the number of partitions.
    specified_state_seconds : float or None
        The time to find the specified state of the system.
    background_seconds : float or None
        The time to average over the previous states of the units outside the system,
        which the probabilities of causes under IIT 4.0 take. It is small if each unit
        has few inputs, even in a large network. ``None`` if these units are held in
        their current states, as in IIT 3.0.
    distinction_seconds : float or None
        The time to evaluate the mechanisms.

    Notes
    -----
    If ``walk_capped`` is ``True``, the work for mechanisms is what was counted
    before the limit. A small ``estimated_seconds`` then does not mean that the analysis
    is feasible. Estimate again with a larger ``limit``.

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
    equivalent_mechanisms: int | None
    purview_evaluations: int | None
    mechanism_partition_sweeps: int | None
    relations_closed_form: bool | None
    possible_distinctions: int | None
    possible_relations: int | None
    walk_capped: bool
    system_solver: str | None = None
    mechanism_solver: str | None = None
    system_partition_seconds: float | None = None
    specified_state_seconds: float | None = None
    background_seconds: float | None = None
    distinction_seconds: float | None = None

    @property
    def conditional_composition(self) -> bool:
        """Whether a tie between specified states could add work that is not counted.

        If specified states of the system tie with φₛ > 0, their Φ decides between
        them. This takes the distinctions and relations of the system, even for
        ``compute="sia"``. Ties depend on the state, which is not part of the estimate,
        so this is ``True`` whenever φₛ is computed under IIT 4.0. To see how much work
        it could be, estimate ``compute="all_distinctions"``.
        """
        return self.system_solver not in (None, "iit3")

    @property
    def estimated_seconds(self) -> float:
        """The approximate running time on one core, in CPU seconds.

        This is the sum of the times of all steps. Use it to tell minutes from days, not
        to predict when an analysis will finish.
        """
        return (
            (self.system_partition_seconds or 0.0)
            + (self.specified_state_seconds or 0.0)
            + (self.background_seconds or 0.0)
            + (self.distinction_seconds or 0.0)
        )

    def _pandas_record(self) -> dict:
        return {
            "n_units": self.n_units,
            "state_space_size": self.state_space_size,
            "compute": self.compute,
            "system_partitions": self.system_partitions,
            "system_solver": self.system_solver,
            "conditional_composition": self.conditional_composition,
            "mechanism_solver": self.mechanism_solver,
            "specified_state_evaluations": self.specified_state_evaluations,
            "mechanisms": self.mechanisms,
            "equivalent_mechanisms": self.equivalent_mechanisms,
            "purview_evaluations": self.purview_evaluations,
            "mechanism_partition_sweeps": self.mechanism_partition_sweeps,
            "relations_closed_form": self.relations_closed_form,
            "possible_distinctions": self.possible_distinctions,
            "possible_relations": self.possible_relations,
            "system_partition_seconds": self.system_partition_seconds,
            "specified_state_seconds": self.specified_state_seconds,
            "background_seconds": self.background_seconds,
            "distinction_seconds": self.distinction_seconds,
            "estimated_seconds": self.estimated_seconds,
            "walk_capped": self.walk_capped,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        stopped = self.walk_capped
        at_least = "≥ " if stopped else ""
        rows = [
            Row("Units", str(self.n_units)),
            Row("State space", format_count(self.state_space_size)),
        ]
        if self.system_partitions is not None:
            partitions = f"{at_least}{format_count(self.system_partitions)}"
            rows.append(Row("System partitions", partitions))
        if self.system_solver == "tabulated":
            rows.append(Row("System solver", "all partitions together"))
        elif self.system_solver == "searched":
            rows.append(Row("System solver", "exact search (most partitions left out)"))
        elif self.system_solver == "upper_bound":
            rows.append(Row("System solver", "faster search (can miss the minimum)"))
        elif self.system_solver == "iit3":
            rows.append(Row("System solver", "IIT 3.0 (a structure per partition)"))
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
        if self.equivalent_mechanisms:
            equivalent = format_count(self.equivalent_mechanisms)
            rows.append(Row("Equivalent to others", f"{equivalent} (not searched)"))
        if self.purview_evaluations is not None:
            rows.append(
                Row(
                    "Purview evaluations",
                    f"{at_least}{format_count(self.purview_evaluations)}",
                )
            )
        if self.mechanism_partition_sweeps is not None:
            rows.append(
                Row(
                    "Mechanism partition sweeps",
                    f"{at_least}{format_count(self.mechanism_partition_sweeps)}",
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
        about = "at least" if stopped else "about"
        rows.append(
            Row("Estimated time", f"{about} {format_duration(self.estimated_seconds)}")
        )
        if stopped:
            text = "the numbers with ≥ can be far too low"
            rows.append(Row("Counting stopped early", text))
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
    grains: Any = None,
    limit: int = 1_000_000,
    scope: Any | None = None,
    mip_search: str | None = None,
) -> Any:
    """Count the work of an analysis without running it.

    Give the arguments that :func:`pyphi.analyze` would take. If the estimate is too
    large, analyze fewer units (``subset``), compute less (``compute="sia"``), or
    restrict the mechanisms and purviews (``scope``).

    Parameters
    ----------
    substrate : Substrate
        The substrate to analyze.
    state : sequence, optional
        The state. If the system has symmetries in this state, the time takes into
        account that some of its mechanisms are equivalent
        (:attr:`AnalysisEstimate.equivalent_mechanisms`). The other counts do not depend
        on it.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. With ``grains``, restricts the
        candidate systems of the search to units in ``subset`` while keeping the rest
        as background. By default, the whole substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    compute : {"sia", "ces", "distinctions", "all_distinctions", "full"}, optional
        The analysis to estimate, as in :func:`pyphi.analyze`. By default, the full
        analysis (``None`` or ``"full"``). A function cannot be estimated.
    grains : bool or SearchBounds, optional
        ``True`` or a :class:`~pyphi.macro.SearchBounds` to estimate the search over
        grains instead of the analysis of one system. Combine with ``subset`` to
        estimate a search restricted to a subset of units. It cannot be combined with
        ``compute`` or ``scope``.
    limit : int, optional
        The largest number of steps to spend on counting, 10⁶ by default, which take
        a few seconds. If a system needs more, counting stops, and the result has
        ``walk_capped`` set and is too low. Without a ``scope``, only sparsely
        connected systems of more than about 12 units need more. With one, every
        mechanism and purview in the scope takes a step. With ``grains``, it has
        no effect.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate. By default, all of them.
    mip_search : {"EXACT", "UPPER_BOUND"}, optional
        How to search for the minimum partition of the system under IIT 4.0, as in
        :func:`pyphi.analyze`. By default, the active configuration decides.

    Returns
    -------
    AnalysisEstimate or SearchEstimate
        The counts and an approximate running time (``estimated_seconds``). With
        ``grains``, a :class:`~pyphi.macro.estimate.SearchEstimate`.

    Raises
    ------
    TypeError
        If ``substrate`` is not a :class:`~pyphi.substrate.Substrate`, or ``scope``
        is not a :class:`~pyphi.scope.CESScope`.
    ValueError
        If ``compute`` or ``formalism`` is unknown, ``compute`` is a function,
        arguments that exclude each other are combined, or ``state`` or ``subset``
        does not fit the substrate.
    IntractableCauseInversionError
        If the analysis would raise it, because the units outside the system are too
        densely connected.

    Notes
    -----
    The counts follow from the connections, the numbers of states, and the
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

    return AnalysisRequest(
        substrate,
        state,
        subset=subset,
        formalism=formalism,
        compute=compute,
        scope=scope,
        grains=grains,
        mip_search=mip_search,
    ).estimate(limit)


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


def _system_solver(n_units: int) -> str:
    """Name the method that finds the minimum partition, given the configuration."""
    from pyphi.formalism.iit4 import _system_mip
    from pyphi.formalism.iit4 import _upper_bound_mip

    if config.iit_version == "IIT_3_0":
        return "iit3"
    if _upper_bound_mip.applies(n_units):
        return "upper_bound"
    return _system_mip.solver(n_units)


def _walk(
    substrate: Substrate,
    indices: tuple[int, ...],
    scope: CESScope | None,
    counter: _Counter,
) -> Iterator[tuple[tuple[int, ...], Direction, tuple[int, ...]]]:
    """Yield each mechanism, direction, and purview that the connections leave.

    One step is charged for every mechanism and every purview visited.
    """
    cm = substrate.cm
    scope = scope or CESScope()
    for direction in Direction.both():
        for mechanism in _iter_scoped_mechanisms(
            cm,
            indices,
            scope,
            directions=(direction,),
            on_step=lambda: counter.charge(1),
        ):
            irreducible = connectivity.irreducibility_test(cm, direction, mechanism)
            connected = connectivity.reachable_units(cm, direction, mechanism, indices)
            # If φ is zero over all the connected units, it is zero over every purview.
            if not irreducible(connected):
                continue
            axis = scope.purview_axis(direction, mechanism)
            for purview in axis._purviews(indices, connected):
                counter.charge(1)
                if irreducible(purview):
                    yield mechanism, direction, purview


def _linked_groups(
    cm: NDArray[Any], counter: _Counter
) -> Iterator[tuple[int, int, int, int]]:
    """Find the groups of inputs and outputs that are linked by connections.

    The units at one time are the inputs, and the units at the next time are the
    outputs. If connections link some inputs and some outputs into one group, the
    outputs are an effect purview of the inputs, and the inputs are a cause purview
    of the outputs. For every other mechanism and purview, φ is zero, or no larger
    than without some unit of the purview.

    Each group is grown from its first input along the connections, as in Wernicke's
    (2006) enumeration of connected subgraphs. A unit that links the group to nothing
    new can be added or left out without other consequences. Such units are not tried
    one by one, so a fully connected system takes only a few steps.

    Yields
    ------
    tuple of int
        The number of inputs and outputs in a group, and the number of further inputs
        and outputs of which any can be added.
    """
    n = len(cm)
    to_outputs, _ = connectivity._cm_masks(cm)
    to_inputs, _ = connectivity._cm_masks(np.asarray(cm).T)
    # Bits 0 to n - 1 stand for the inputs and bits n to 2n - 1 for the outputs.
    links = [outputs << n for outputs in to_outputs] + to_inputs
    all_inputs = (1 << n) - 1
    for first in range(n):
        later = -1 << (first + 1)
        stack = [(1, 0, links[first], 0, links[first])]
        while stack:
            inputs, outputs, border, optional, seen = stack.pop()
            counter.charge(1)
            leading_on = []
            while border:
                bit = border & -border
                border ^= bit
                new = links[bit.bit_length() - 1] & later & ~seen
                if new:
                    leading_on.append((bit, new))
                else:
                    optional |= bit
            yield (
                inputs,
                outputs,
                (optional & all_inputs).bit_count(),
                (optional >> n).bit_count(),
            )
            # A group is found once: with its first unit that leads on, and without
            # those before it.
            untried = 0
            for bit, new in reversed(leading_on):
                is_input = bit <= all_inputs
                stack.append(
                    (
                        inputs + is_input,
                        outputs + (not is_input),
                        untried | new,
                        optional,
                        seen | new,
                    )
                )
                untried |= bit


def _equivalent_mechanisms(
    request: AnalysisRequest, limit: int
) -> tuple[int, dict[int, float]]:
    """Count the mechanisms of a system that symmetries make it unnecessary to search.

    Returns their number and, for each size, the share of the mechanisms of this size
    that remain. If counting takes more than ``limit`` steps, none are left out.
    """
    scope = request.scope or CESScope()
    if request.state is None or any(
        axis.names_units for axis in (scope.cause_purviews, scope.effect_purviews)
    ):
        return 0, {}
    substrate, indices = request.substrate, request.subset
    symmetries = _symmetry.of_substrate(substrate, request.state, indices)
    if not symmetries:
        return 0, {}
    counter = _Counter(limit)
    known: set[tuple[int, ...]] = set()
    every: Counter[int] = Counter()
    remaining: Counter[int] = Counter()
    try:
        for mechanism in _iter_scoped_mechanisms(
            substrate.cm, indices, scope, on_step=lambda: counter.charge(1)
        ):
            every[len(mechanism)] += 1
            if mechanism not in known:
                remaining[len(mechanism)] += 1
                orbit = _symmetry.orbit(mechanism, symmetries, _symmetry.assigned_units)
                counter.charge(len(orbit) * len(symmetries))
                known.update(orbit)
    except _LimitReached:
        return 0, {}
    shares = {size: remaining[size] / count for size, count in every.items()}
    return every.total() - remaining.total(), shares


def _count_distinctions(
    substrate: Substrate,
    indices: tuple[int, ...],
    scope: CESScope | None,
    counter: _Counter,
) -> tuple[int, int, dict[int, float], bool]:
    """Count the work of evaluating the mechanisms of a system.

    Returns the number of purview evaluations, the number of mechanism partitions, the
    time for all mechanisms of each size, and whether counting stopped at the limit.
    """
    scheme = _mechanism_scheme()
    formula = _mechanism_formula(scheme)
    # Evaluations with the same sizes, direction and number of partitions cost the same.
    evaluations: Counter[tuple[int, Direction, int, int]] = Counter()
    groups: Counter[tuple[int, int, int, int]] = Counter()
    capped = False
    try:
        if scope is None and formula is not None:
            cm = substrate.cm[np.ix_(indices, indices)]
            groups.update(_linked_groups(cm, counter))
        else:
            for mechanism, direction, purview in _walk(
                substrate, indices, scope, counter
            ):
                partitions = _pair_count(scheme, formula, mechanism, purview, counter)
                evaluations[len(mechanism), direction, len(purview), partitions] += 1
    except _LimitReached:
        capped = True
    sizes: Counter[tuple[int, int]] = Counter()
    for (inputs, outputs, more_inputs, more_outputs), count in groups.items():
        for i in range(more_inputs + 1):
            for j in range(more_outputs + 1):
                sizes[inputs + i, outputs + j] += (
                    count * math.comb(more_inputs, i) * math.comb(more_outputs, j)
                )
    for (inputs, outputs), count in sizes.items():
        # A single input without an output is not a pair.
        if outputs and formula is not None:
            m, p = inputs, outputs
            evaluations[m, Direction.EFFECT, p, formula(m, p)] += count
            evaluations[p, Direction.CAUSE, m, formula(p, m)] += count
    seconds: dict[int, float] = {}
    for (m, direction, p, partitions), count in evaluations.items():
        each = _pair_seconds(m, p, direction, partitions)
        seconds[m] = seconds.get(m, 0.0) + _seconds(count, each)
    return (
        evaluations.total(),
        sum(count * partitions for (_, _, _, partitions), count in evaluations.items()),
        seconds,
        capped,
    )


def _estimate_analysis(request: AnalysisRequest, limit: int) -> AnalysisEstimate:
    """Count the work of one analysis under the active configuration."""
    from pyphi.formalism._zero_phi import reason_for_zero_phi
    from pyphi.formalism.iit4 import _mechanism_mip

    substrate, indices = request.substrate, request.subset
    m = len(indices)
    alphabet = substrate.tpm.alphabet_sizes
    compute = request.compute
    assert not callable(compute)
    iit4 = config.iit_version.startswith("IIT_4_0")

    # For some systems, φₛ is zero because of their connections, without a search.
    compares_partitions = request.needs_system_search and (
        reason_for_zero_phi(substrate.cm, indices) is None
    )
    counts_distinctions = request.needs_distinctions

    states: int | None = None
    states_seconds: float | None = None
    if iit4 and compute != "all_distinctions":
        states, states_seconds = 0, 0.0
        if compares_partitions or counts_distinctions:
            states, states_seconds = _specified_state_work(substrate, indices)

    background_seconds: float | None = None
    if config.background_conditioning != "CONDITION_CURRENT_STATE":
        background_seconds = 0.0
        if compares_partitions or counts_distinctions:
            entries = averaging_entries(substrate.tpm, indices)
            background_seconds = _seconds(entries, 2.5e-8)

    counter = _Counter(limit)
    walk_capped = False
    system_solver: str | None = None
    system_partitions = 0 if request.needs_system_search else None
    if compares_partitions:
        system_solver = _system_solver(m)
        try:
            system_partitions = (
                None
                if system_solver == "upper_bound" and m > 64
                else _system_partition_count(m, counter, indices)
            )
        except _LimitReached as reached:
            walk_capped = True
            system_partitions = reached.lower_bound

    mechanisms = equivalent = purview_evaluations = sweeps = None
    distinction_seconds: float | None = None
    by_size: dict[int, float] | None = None
    if counts_distinctions and not walk_capped:
        mechanisms = (
            (1 << m) - 1
            if request.scope is None
            else scoped_mechanism_count(indices, request.scope.mechanisms)
        )
        purview_evaluations, sweeps, by_size, walk_capped = _count_distinctions(
            substrate, indices, request.scope, counter
        )
        equivalent, shares = _equivalent_mechanisms(request, limit)
        distinction_seconds = math.fsum(
            seconds * shares.get(size, 1.0) for size, seconds in by_size.items()
        )

    partition_seconds = 0.0 if request.needs_system_search else None
    if system_solver == "iit3":
        # Every partition is compared by all distinctions of the system, also if a scope
        # restricts those in the result. They take about half as long as those of the
        # unpartitioned system: some causes and effects don't change, and the others have
        # fewer purviews with a connection to the mechanism. Most partitions leave no
        # symmetries.
        if (by_size is None or request.scope is not None) and not walk_capped:
            _, _, by_size, walk_capped = _count_distinctions(
                substrate, indices, None, counter
            )
        elif request.scope is not None:
            by_size = None
        partition_seconds = (
            None
            if by_size is None
            else _seconds(system_partitions or 0, math.fsum(by_size.values()) / 2)
        )
    elif system_solver is not None:
        partition_seconds = _system_search_seconds(
            system_solver, substrate, indices, system_partitions
        )

    relations_closed_form = None
    possible_distinctions = None
    possible_relations = None
    if iit4 and counts_distinctions:
        from pyphi.formalism.iit4 import bounds

        # An analysis of the distinctions alone stops before relations.
        unfolds_relations = compute in (None, "ces")
        if unfolds_relations:
            relations_closed_form = config.relation_computation == "ANALYTICAL"
        if indices and all(int(alphabet[i]) == 2 for i in indices):
            possible_distinctions = bounds.number_of_possible_distinctions(m)
            # Writing the exact integer takes one bit per distinction. For 40 units, the
            # result alone would need 128 GiB.
            longest = max(1, limit) * sys.int_info.bits_per_digit
            if unfolds_relations and possible_distinctions <= longest:
                possible_relations = bounds.number_of_possible_relations(m)

    return AnalysisEstimate(
        n_units=m,
        state_space_size=math.prod(int(alphabet[i]) for i in indices),
        compute=compute,
        system_partitions=system_partitions,
        specified_state_evaluations=states,
        mechanisms=mechanisms,
        equivalent_mechanisms=equivalent,
        purview_evaluations=purview_evaluations,
        mechanism_partition_sweeps=sweeps,
        relations_closed_form=relations_closed_form,
        possible_distinctions=possible_distinctions,
        possible_relations=possible_relations,
        walk_capped=walk_capped,
        system_solver=system_solver,
        mechanism_solver=(
            None
            if not counts_distinctions
            else "fast"
            if _mechanism_mip.applies()
            else "enumerated"
        ),
        system_partition_seconds=partition_seconds,
        specified_state_seconds=states_seconds,
        background_seconds=background_seconds,
        distinction_seconds=distinction_seconds,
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
    """Estimate the time and memory that each mechanism of a system needs.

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
        The largest number of mechanisms and purviews to visit while counting,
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
    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    resolved_scope = _normalize_scope(scope, substrate.unit_labels)
    explicit = resolved_scope.mechanisms.explicit if resolved_scope else None
    # A mechanism that the scope lists is in the result even if it needs no work.
    listed = utils.explicit_subsets(indices, cast(Any, explicit or ()))
    alphabet = substrate.tpm.alphabet_sizes
    counter = _Counter(limit)
    scheme = _mechanism_scheme()
    formula = _mechanism_formula(scheme)
    seconds_of = functools.cache(_pair_seconds)
    seconds = dict.fromkeys(listed, 0.0)
    cells = dict.fromkeys(listed, 0)
    try:
        for mechanism, direction, purview in _walk(
            substrate, indices, resolved_scope, counter
        ):
            partitions = _pair_count(scheme, formula, mechanism, purview, counter)
            seconds[mechanism] = seconds.get(mechanism, 0.0) + seconds_of(
                len(mechanism), len(purview), direction, partitions
            )
            cells[mechanism] = max(
                cells.get(mechanism, 0), math.prod(int(alphabet[u]) for u in purview)
            )
    except _LimitReached:
        raise ValueError(
            f"mechanism workload walk exceeded limit={limit}; narrow the "
            "scope or raise the limit"
        ) from None
    return {
        mechanism: MechanismWorkload(seconds[mechanism], cells[mechanism])
        for mechanism in sorted(seconds, key=lambda m: (len(m), m))
    }
