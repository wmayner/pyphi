# pyright: strict
"""The limit on the time of an analysis in the server, and the scope in its JSON form."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pyphi import _work
from pyphi.analysis import AnalysisRequest
from pyphi.cache.cache_utils import memory_limit_bytes
from pyphi.cost import SYSTEM_PARTITION_UNITS
from pyphi.cost import AnalysisEstimate
from pyphi.cost import runtime_seconds
from pyphi.cost import units_for_runtime
from pyphi.display.numbers import format_duration
from pyphi.formalism.iit4 import _escalation
from pyphi.scope import CESScope
from pyphi.scope import resolve_scope

#: The longest time that an analysis may take without ``confirm_large``, estimated for
#: one core.
LIMIT_SECONDS = 120

#: The most steps for counting the work, which take about five seconds.
COUNTING_STEPS = 1_000_000

#: The most work for choosing among tied causes and effects. It takes about six seconds.
COMPOSITION_WORK_LIMIT = 4_000_000

#: Memory for one relation, its container and its cached purview and φ. This is an
#: allowance for planning, not a bound.
RELATION_BYTES = 2048

#: The most relations to list one by one.
RELATION_LIMIT = 250_000


def scope_from_json(scope: dict[str, Any] | None, substrate: Any) -> CESScope | None:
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
    built = CESScope.from_dict(scope)
    return (
        None if built.is_unconstrained else resolve_scope(built, substrate.unit_labels)
    )


def run(request: AnalysisRequest, confirm_large: bool) -> Any:
    """Run an analysis, or raise an error if it would take too long.

    ``confirm_large`` lifts the limits.
    """
    if confirm_large:
        return request.run()
    estimate = request.estimate(COUNTING_STEPS)
    refuse_if_long(estimate)

    def check_structure() -> None:
        if request.compute in (None, "ces") and request.scope is None:
            return  # The estimate includes it.
        full = replace(request, compute="ces", scope=None).estimate(COUNTING_STEPS)
        more = runtime_seconds(full.distinction_units or 0)
        seconds = estimate.estimated_seconds + more
        if full.walk_capped or seconds > LIMIT_SECONDS:
            raise ValueError(
                "The system specifies several states equally well, and only the Φ of "
                "the complete structure for each of them can decide between them. This "
                f"{_time(full.walk_capped, seconds)}. Pass confirm_large=true to "
                "compute it anyway."
            )

    with _work.using(_budget(estimate)), _escalation.guard(check_structure):
        return request.run()


def refuse_if_long(estimate: AnalysisEstimate) -> None:
    """Raise an error if an analysis is estimated to take longer than the limit.

    It is also refused if counting stopped early, because the estimate is then too low.
    """
    if not estimate.walk_capped and estimate.estimated_seconds <= LIMIT_SECONDS:
        return
    smaller = "subset" if estimate.compute == "sia" else "subset or a scope"
    choices = [
        "confirm_large=true runs it anyway. Ask the user first.",
        *_shorter_analyses(estimate),
        f"A smaller {smaller} takes less time. See estimate_cost.",
        "prepare_ces_campaign (for one system) and prepare_campaign (for many) divide "
        "the work into jobs that run outside the server.",
    ]
    time = _time(estimate.walk_capped, estimate.estimated_seconds)
    raise ValueError(
        f"This analysis of {estimate.n_units} units "
        f"(compute={estimate.compute or 'full'!r}) {time}. Choices:\n- "
        + "\n- ".join(choices)
    )


def _shorter_analyses(estimate: AnalysisEstimate) -> list[str]:
    """Describe the analyses of the same system that would stay within the limit."""
    structure = estimate.compute in (None, "ces")
    total, distinctions = estimate.total_units, estimate.distinction_units
    without_partitions = total - (estimate.system_partition_units or 0)
    units: dict[str, int] = {}
    if structure and distinctions is not None:
        units["compute='sia' gives φₛ alone"] = total - distinctions
    if not estimate.walk_capped:
        if structure:
            units["compute='distinctions' leaves out φₛ"] = without_partitions
        if estimate.system_solver in ("searched", "enumerated"):
            units["mip_search='UPPER_BOUND' can miss the minimum partition"] = (
                without_partitions
            )
        if distinctions is not None and estimate.specified_state_units:
            units[
                "compute='all_distinctions' leaves out φₛ and the state that the system "
                "specifies"
            ] = distinctions
    return [
        f"{text}, and takes {format_duration(runtime_seconds(work))}."
        for text, work in units.items()
        if runtime_seconds(work) <= LIMIT_SECONDS
    ]


def _time(capped: bool | None, seconds: float) -> str:
    """Return the end of a sentence about an estimated time above the limit."""
    if capped:
        return (
            f"has too much work to count in {COUNTING_STEPS:,} steps, so it could take "
            "hours or far longer"
        )
    return (
        f"would take about {format_duration(seconds)} on one core, and the limit is "
        f"{format_duration(LIMIT_SECONDS)}"
    )


def _budget(estimate: AnalysisEstimate) -> _work.Budget:
    """Return the limits on work that only becomes necessary while an analysis runs.

    They apply to the comparison of tied specified states, to the partitions that are
    evaluated one at a time if a faster search gives no answer, to the choice among tied
    causes and effects, and to the number of relations that are listed one by one.
    """
    units = int(units_for_runtime(LIMIT_SECONDS))
    per_pair = max(1, estimate.system_partition_units or 0)
    return _work.Budget(
        {
            "specified-state pairs": units // per_pair,
            "system partitions": units // SYSTEM_PARTITION_UNITS,
            "Composition work units": COMPOSITION_WORK_LIMIT,
            "concrete relations": min(
                RELATION_LIMIT, memory_limit_bytes() // (4 * RELATION_BYTES)
            ),
        }
    )
