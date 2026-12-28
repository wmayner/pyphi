# pyright: strict
"""Limits on the work of an analysis in the server, and the scope in its JSON form."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from pyphi import _work
from pyphi.cost import format_count

# Soft guards against accidentally starting an hours-long run, not hard limits
# on what PyPhi can compute. The guard counts the requested analysis's workload
# with pyphi.cost.estimate_analysis, so the partition schemes, connectivity,
# and alphabet all inform the refusal. Each limit governs one work axis, and
# every axis the requested analysis walks is checked: a cause-effect structure
# under IIT 4.0 computes a system irreducibility analysis before unfolding
# distinctions, so it answers to both.
#
# SIA_PARTITION_LIMIT is the DIRECTED_SET_PARTITION count for 8 fully
# connected binary units — the largest enumerated system-level analysis
# admitted without confirmation (e.g. IIT 3.0, custom measures, or non-DP
# partition schemes). For DP-eligible IIT 4.0 systems (9-20 units under
# DIRECTED_SET_PARTITION + GID/II), the exact Dinkelbach-DP solver avoids
# enumerating B_n(3) partitions and is instead gated by SIA_DP_UNIT_LIMIT
# (~1.5M work units, admitting up to 16 units in ~1 minute) alongside
# SPECIFIED_STATE_LIMIT (524,288 = 2 * 2^18). CES_SWEEP_LIMIT admits a fully
# connected 6-unit binary cause-effect structure under JOINT_PARTITION_ALL
# (31,938,830 sweeps) and refuses the 7-unit one (1,450,456,298 sweeps).
# COMPOSITION_WORK_LIMIT allows about six seconds for choosing among tied causes and
# effects.
#
# GUARD_COUNT_BUDGET is the number of steps that the guard spends on counting,
# which take about five seconds. An analysis that needs more is refused: a
# workload too large to count cheaply is treated as too large to run unconfirmed.
# SPECIFIED_STATE_LIMIT admits an 18-unit binary system — matching the
# kernel's own ``_MAX_FORWARD_SWEEP_STATES`` (chunked split-purview BLAS,
# ~16 MiB working buffer, ~20 s at 18u dense) — and refuses larger ones,
# where the axis grows fourfold per added unit while the partition axes above
# may still look modest over sparse connectivity. The guard's contribution is
# to say so before any work rather than partway through the first sweep.
SIA_PARTITION_LIMIT = 510_313
SIA_DP_UNIT_LIMIT = 1_500_000
CES_SWEEP_LIMIT = 100_000_000
CES_UPPER_BOUND_UNIT_LIMIT = 25_000_000
SPECIFIED_STATE_LIMIT = 524_288
COMPOSITION_WORK_LIMIT = 4_000_000
GUARD_COUNT_BUDGET = 1_000_000


def scope_from_json(scope: dict[str, Any] | None, substrate: Any) -> Any:
    """Return the :class:`~pyphi.scope.CESScope` for a tool's ``scope`` argument.

    The keys are the fields of ``CESScope``, and the keys of each limit are the fields of
    :class:`~pyphi.scope.AxisScope`. Units can be labels or indices. The result has
    indices, and is ``None`` if there are no limits.

    Raises
    ------
    ValueError
        If a key is not one of those fields.
    """
    if scope is None:
        return None
    from pyphi.scope import CESScope
    from pyphi.scope import resolve_scope

    built = CESScope.from_dict(scope)
    return (
        None if built.is_unconstrained else resolve_scope(built, substrate.unit_labels)
    )


# Allow for a lazy relation, its container and cached purview and φ.
# This is a planning allowance, not a bound on Python allocator overhead.
RELATION_BYTES = 2048
RELATION_LIMIT = 250_000


def runtime_budget(
    estimate: Any, *, partition_limit: int, solver_limit: int
) -> _work.Budget:
    """Return the limits on work that only becomes necessary while an analysis runs.

    They apply to the comparison of tied specified states, to the choice among tied
    causes and effects, and to the number of relations that are listed one by one.
    """
    from pyphi.cache.cache_utils import memory_limit_bytes

    if estimate.system_solver in (
        "dp",
        "tabulated",
        "upper_bound",
        "upper_bound_factored",
    ):
        pairs = solver_limit // max(1, estimate.system_partition_units or 0)
    else:
        pairs = partition_limit // max(1, estimate.system_partitions or 0)
    return _work.Budget(
        {
            "specified-state pairs": pairs,
            "Composition work units": COMPOSITION_WORK_LIMIT,
            "concrete relations": min(
                RELATION_LIMIT, memory_limit_bytes() // (4 * RELATION_BYTES)
            ),
        }
    )


def refuse_if_large(
    estimate: Any,
    compute: str,
    n_units: int,
    *,
    sia_partition_limit: int = SIA_PARTITION_LIMIT,
    sia_dp_unit_limit: int = SIA_DP_UNIT_LIMIT,
    ces_sweep_limit: int = CES_SWEEP_LIMIT,
    ces_upper_bound_unit_limit: int = CES_UPPER_BOUND_UNIT_LIMIT,
    specified_state_limit: int = SPECIFIED_STATE_LIMIT,
) -> None:
    """Raise an error if an analysis is estimated to need more work than a limit allows.

    There is a separate limit for the partitions of the system, for the partitions of the
    mechanisms, and for the search for the system's specified state. An analysis is
    checked against the limit of every step that it includes. Under IIT 4.0, that is all
    of them for a cause-effect structure, since it needs the minimum partition and the
    specified state of the system. In a sparse substrate, these can take far more work
    than the distinctions.

    Steps that were not counted are not checked. The work for the specified state is
    known even if counting stopped early. If counting stopped early and no limit is
    exceeded, the analysis is refused too.
    """
    # (name, count, limit, exact) — ``exact`` marks an axis whose count does
    # not depend on the counting walk, so capping never makes it a lower bound.
    solver = getattr(estimate, "system_solver", None)
    if solver in ("dp", "upper_bound", "upper_bound_factored"):
        axis_label = (
            "system DP work units" if solver == "dp" else "upper-bound system work units"
        )
        sia_axis: tuple[str, int | None, int, bool] = (
            axis_label,
            estimate.system_partition_units,
            sia_dp_unit_limit,
            True,
        )
    else:
        sia_axis = (
            "system partitions",
            estimate.system_partitions,
            sia_partition_limit,
            False,
        )
    mech_solver = getattr(estimate, "mechanism_solver", None)
    if mech_solver == "upper_bound":
        ces_axis: tuple[str, int | None, int, bool] = (
            "upper-bound distinction work units",
            estimate.distinction_units,
            ces_upper_bound_unit_limit,
            False,
        )
    else:
        ces_axis = (
            "mechanism-partition sweeps",
            estimate.mechanism_partition_sweeps,
            ces_sweep_limit,
            False,
        )
    axes: tuple[tuple[str, int | None, int, bool], ...] = (
        sia_axis,
        ces_axis,
        (
            "specified-state evaluations",
            estimate.specified_state_evaluations,
            specified_state_limit,
            True,
        ),
    )
    if solver == "iit3":
        axes += (
            (
                "IIT 3.0 per-cut concept work units",
                estimate.system_partition_units,
                ces_sweep_limit,
                False,
            ),
        )
    # Unfiltered distinctions skip both system searches.
    system_level = (
        "system partitions",
        "system DP work units",
        "IIT 3.0 per-cut concept work units",
        "upper-bound system work units",
        "specified-state evaluations",
    )
    walk_capped = (
        estimate.capped
        if getattr(estimate, "walk_capped", None) is None
        else estimate.walk_capped
    )
    over = [
        (axis, count, limit, exact)
        for axis, count, limit, exact in axes
        if count is not None and count > limit
    ]
    if over:
        # Compare ratios without converting a large state space to float.
        axis, count, limit, exact = max(
            over, key=lambda item: Fraction(item[1], item[2])
        )
        qualifier = "" if exact or not walk_capped else "at least "
        estimated = f"{qualifier}{format_count(count)} {axis} (soft limit {limit:,})"
        blames_sia = axis in system_level
    elif walk_capped or (estimate.capped and estimate.relations_closed_form is False):
        estimated = "more work than the guard's own counting budget could measure"
        # The walk counts system partitions first, so a cap that left the
        # distinction axis uncounted was reached on the system-level axis.
        blames_sia = estimate.mechanism_partition_sweeps is None
        if blames_sia and estimate.system_partitions is not None:
            estimated += f" (at least {estimate.system_partitions:,} system partitions)"
    else:
        return

    if blames_sia and compute != "sia":
        cheaper = (
            ", or use compute='distinctions', congruent=False for unfiltered "
            "distinctions without the system-level searches"
        )
    elif compute in ("full", "ces") and solver != "iit3":
        cheaper = ", or use compute='sia' for a cheaper system-level result"
    else:
        # Already the cheapest analysis the tool offers.
        cheaper = ""
    raise ValueError(
        f"A '{compute}' analysis of this {n_units}-unit substrate is "
        f"estimated to require {estimated}; it may run for a very long time "
        "and outlive the tool call. Pass confirm_large=true to proceed "
        "anyway, use the estimate_cost tool to inspect the workload, or "
        "prepare it as a campaign that runs outside the server "
        f"(prepare_ces_campaign or prepare_campaign){cheaper}."
    )
