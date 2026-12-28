# pyright: strict
"""The PyPhi server for the Model Context Protocol, and its tools.

An AI assistant calls these functions as tools, to build and analyze substrates, to
inspect, explain, compare and plot the results, and to prepare campaigns. The docstring
of each function is the description that the assistant receives. To set the server up,
see :doc:`/howto/mcp-server`.

The server keeps substrates and results in memory and refers to each by a short handle,
so a transition probability matrix has to be sent only once. A repeated call returns the
handle that it returned before. The number of substrates and results is limited. When a
limit is reached, the one that was used least recently is dropped. The error for its
handle then says which call creates it again.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import fields
from importlib import metadata
from typing import Annotated
from typing import Any

import anyio.to_thread
import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from pydantic import Field

import pyphi
from pyphi import examples
from pyphi import serialize
from pyphi.analysis import AnalysisRequest
from pyphi.conf._helpers import ANALYSIS_PARALLEL_LEVELS
from pyphi.conf._helpers import DEFAULT_PARALLEL_LEVELS
from pyphi.conf._helpers import PARALLEL_LEVELS
from pyphi.conf._helpers import parallel_overrides
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.display.numbers import format_count

from . import _guard
from . import _worker
from . import content
from . import prompts
from ._campaign import campaign_errors
from ._campaign import campaign_metrics
from ._campaign import campaign_status
from ._campaign import collect_campaign
from ._campaign import prepare_campaign
from ._campaign import prepare_ces_campaign
from ._inspect import diff_results
from ._inspect import explain
from ._inspect import inspect
from ._plot import plot
from ._state import UnitIndex
from ._state import Units
from ._state import call_text
from ._state import get_substrate
from ._state import rectangular
from ._state import results
from ._state import scope_from_json
from ._state import substrates
from ._summaries import one_line
from ._summaries import result_summary
from ._summaries import substrate_summary
from .registry import FORGOTTEN

#: The largest number of entries that the tables of a generated substrate may have
#: together. 18 units with all connections fit.
_GENERATED_TABLES_LIMIT = 5_000_000


# --- Substrates -----------------------------------------------------------


def list_examples() -> dict[str, str]:
    """List the built-in example substrates, with a short description of each.

    Returns
    -------
    dict[str, str]
        The description of each example, by its name. Pass the name to ``load_example``.
        Many of them come from the papers on IIT.
    """
    return {
        name: info.description for name, info in examples.catalog("substrate").items()
    }


def _describe(substrate: Any, call: str) -> dict[str, Any]:
    """Return the handle and the description of a substrate, and store it if it is new.

    ``call`` is the tool call that makes it, for the message that says how to get it back
    after it was dropped.
    """
    labels = tuple(map(str, substrate.unit_labels))
    # Substrates are equal if they have the same probabilities and connections.
    key = (substrate, labels)
    handle = substrates.find(key)
    reused = handle is not None
    if handle is None:
        origin = f"{call} ({substrate.size} units: {', '.join(labels)})"
        # The call that computes a stored result again needs its substrate.
        needed = {
            entry.info["substrate"]
            for _, entry in results.items()
            if "substrate" in entry.info
        }
        handle = substrates.add(substrate, origin, key, pinned=needed)
    return {"handle": handle, "reused": reused, **substrate_summary(substrate)}


def load_example(name: str) -> dict[str, Any]:
    """Load a built-in example substrate and return its handle.

    Parameters
    ----------
    name : str
        A name from ``list_examples``, such as ``"basic"``.

    Returns
    -------
    dict
        ``handle``, which the other tools take, with the substrate's units, connectivity
        matrix and TPM. ``state`` is the state in which PyPhi defines the example, or
        null if it defines none. Then choose a state to which another state can lead.
        ``subset`` is present if the example's system is only a part of the substrate.
        Pass both to ``analyze``. ``reused`` is true if the server already had the
        substrate.
    """
    info = examples.example_info(name)
    substrate = info.factory()
    reply = _describe(substrate, call_text("load_example", name=name))
    reply["state"] = None
    if info.has_system:
        system = examples.example_info(name, category="system").factory()
        reply["state"] = [int(value) for value in system.state]
        if len(system.unit_indices) < substrate.size:
            labels = substrate.unit_labels
            reply["subset"] = [str(labels[i]) for i in system.unit_indices]
    return reply


def build_substrate(
    tpm: list[Any],
    cm: list[Any] | None = None,
    unit_labels: list[str] | None = None,
    alphabet: list[int] | None = None,
) -> dict[str, Any]:
    """Build a substrate from its transition probability matrix (TPM).

    For a large network in which each unit has few inputs, use
    ``build_sparse_substrate``. For units that follow a built-in rule, such as a logic
    gate or a sigmoid function, use ``generate_substrate``.

    Parameters
    ----------
    tpm : list
        For binary units, a row for each state of the substrate and a column for each
        unit, with the probability that the unit is ON at the next step. The state of the
        first unit changes fastest from row to row (little-endian): with 3 units, state
        (0, 0, 1) is row 4, not row 1, counting from 0. For units with more states, an
        array of shape ``(*alphabet, n_units, max_alphabet)``, in which
        ``[s_1, ..., s_n, i, k]`` is the probability that unit i is in state k at the
        next step, given the current state (s_1, ..., s_n), and is 0 if unit i has no
        state k.
    cm : list, optional
        The connectivity matrix: ``cm[i][j]`` is 1 if unit i is an input to unit j, and
        otherwise 0. If the TPM implies a connection that ``cm`` lacks, the call fails,
        and the error names the connection. If you are unsure, leave ``cm`` out. The
        results are the same, because PyPhi finds the connections in the probabilities.
    unit_labels : list of str, optional
        A name for each unit. By default, u0, u1 and so on.
    alphabet : list of int, optional
        The number of states of each unit, if any unit has more than two.

    Returns
    -------
    dict
        ``handle``, which the other tools take, with the substrate's units, connectivity
        matrix and TPM. ``reused`` is true if the server already had the substrate.
    """
    substrate = pyphi.Substrate(
        rectangular(tpm, "TPM"),
        cm=None if cm is None else rectangular(cm, "connectivity matrix"),
        unit_labels=unit_labels,
        alphabet=alphabet,
    )
    return _describe(substrate, "build_substrate with the same arguments")


def build_sparse_substrate(
    factors: Annotated[list[Any], Field(min_length=1)],
    parents: list[list[UnitIndex]],
    unit_labels: list[str] | None = None,
    alphabet: list[int] | None = None,
) -> dict[str, Any]:
    """Build a substrate from a table for each unit that covers only the unit's inputs.

    Use this for a large network in which each unit has few inputs. It can have hundreds
    of units, while a TPM of the whole network would need a row for every state.

    Parameters
    ----------
    factors : list
        The table of each unit: an array with an axis for the current state of each
        input, in the order of ``parents``, and a last axis for the unit's own next
        state. The entries are the probabilities of the next states and add up to 1 along
        the last axis.
    parents : list of list of int
        The inputs of each unit, as unit indices, in the order of the axes of its table.
        ``[]`` if it has none.
    unit_labels : list of str, optional
        A name for each unit. By default, u0, u1 and so on.
    alphabet : list of int, optional
        The number of states of each unit. By default, the length of the last axis of its
        table.

    Returns
    -------
    dict
        As for ``build_substrate``. The TPM is left out if there are more than 256
        states.
    """
    substrate = pyphi.Substrate.from_factors(
        [rectangular(table, f"table of unit {i}") for i, table in enumerate(factors)],
        parents,
        alphabet=alphabet,
        unit_labels=unit_labels,
    )
    return _describe(substrate, "build_sparse_substrate with the same arguments")


def generate_substrate(
    unit_functions: str | list[str],
    weights: list[list[float]],
    unit_labels: list[str] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a substrate of binary units from connection weights and built-in functions.

    A unit's function gives the probability that it is ON at the next step, from the
    current states and the weights of its inputs.

    Parameters
    ----------
    unit_functions : str or list of str
        One function for all units, or a list with one for each. Among them are
        ``"and"``, ``"or"``, ``"xor"`` (exactly two inputs), ``"parity"``,
        ``"majority"``, ``"ising"``, ``"sigmoid"``, ``"gaussian"`` and
        ``"naka_rushton"``. The error for an unknown name lists all of them.
    weights : list of list of float
        ``weights[i][j]`` is the weight of the connection from unit i to unit j, or 0 if
        there is none. Logic gates ignore the size of the weights. A unit with k inputs
        needs a table of 2^k entries. Together, the tables can have 5 million, enough for
        18 units with all connections.
    unit_labels : list of str, optional
        A name for each unit. By default, A, B, C and so on, or u0, u1 and so on if there
        are more than 26 units.
    params : dict, optional
        Settings that are passed to every function that takes them, such as
        ``{"temperature": 1.0, "field": 0.0}`` for ``"ising"`` or
        ``{"determinism": 5.0, "threshold": 0.0}`` for ``"sigmoid"``. These values are
        the defaults.

    Returns
    -------
    dict
        As for ``build_substrate``. The TPM is left out if there are more than 256
        states.
    """
    weight_array = rectangular(weights, "weight matrix")
    entries = sum(1 << int(k) for k in np.count_nonzero(weight_array, axis=0))
    if entries > _GENERATED_TABLES_LIMIT:
        raise ValueError(
            f"with these weights, the tables of the units have {format_count(entries)} "
            f"entries, and the limit is {_GENERATED_TABLES_LIMIT:,}. A unit with k "
            "inputs needs 2^k entries. Set the weight to 0 where there is no "
            "connection, or build the substrate in a script with "
            "pyphi.substrate_generator.build_substrate."
        )
    from pyphi import substrate_generator

    generator: Any = substrate_generator
    substrate = generator.build_substrate(
        unit_functions, weight_array, unit_labels=unit_labels, **(params or {})
    )
    return _describe(substrate, "generate_substrate with the same arguments")


def describe_substrate(handle: str) -> dict[str, Any]:
    """Return the units, the connectivity matrix and the TPM of a substrate.

    Parameters
    ----------
    handle : str
        The handle of a substrate.

    Returns
    -------
    dict
        The unit labels, the number of states, the connectivity matrix, and the TPM with
        a row for each state, which is left out if there are more than 256.
        ``pyphi_version`` is the version of PyPhi that the server uses.
    """
    substrate = get_substrate(handle)
    labels = list(map(str, substrate.unit_labels))
    example = (1,) + (0,) * (len(labels) - 1)
    binary = all(int(k) == 2 for k in substrate.factored_tpm.alphabet_sizes)
    reading = ", ".join(
        f"{label} {('off', 'on')[value]}" if binary else f"{label} = {value}"
        for label, value in zip(labels, example, strict=True)
    )
    return {
        "handle": handle,
        "pyphi_version": metadata.version("pyphi"),
        **substrate_summary(substrate),
        "state_convention": (
            "States are little-endian: the first unit is the "
            "least-significant bit. A state is a tuple of unit states in unit "
            f"order, e.g. {example} means {reading}."
        ),
    }


# --- Analysis & cost estimation -------------------------------------------


def analyze(
    handle: str,
    state: list[int],
    subset: Units | None = None,
    formalism: str | None = None,
    compute: str = "full",
    scope: dict[str, Any] | None = None,
    mip_search: str | None = None,
    detail: str = "summary",
    confirm_large: bool = False,
    parallel: bool | list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Analyze a system, which is a set of units in a state, and return its φₛ and Φ.

    Parameters
    ----------
    handle : str
        The handle of a substrate.
    state : list of int
        The current state of every unit of the substrate, in the order of the units: 0
        for OFF and 1 for ON, or a higher number for a unit with more states.
    subset : list of int or str, optional
        The units of the system, as indices or labels. The other units are its
        background. By default, the system is the whole substrate.
    formalism : str, optional
        Leave this out for IIT as it is now. ``"IIT_4_0_2023"`` and ``"IIT_3_0"`` are
        earlier versions, for reproducing published results. Read
        ``get_iit_reference("configuration")`` before you use one.
    compute : str
        What to compute:

        - ``"full"``, the default: φₛ, and the cause-effect structure with its Φ.
        - ``"sia"``: only φₛ, which is much faster.
        - ``"ces"``: the same quantities as ``"full"``, returned as a cause-effect
          structure.
        - ``"distinctions"``: only the distinctions of the cause-effect structure,
          without φₛ. If several states tie for the state that the system specifies,
          the result is that of ``"all_distinctions"``.
        - ``"all_distinctions"``: also those that are not congruent with the state that
          the system specifies, and are therefore not part of the structure. Their
          number and their sum of φ are only upper bounds. Use this if the system is
          too large to compute that state.
    scope : dict, optional
        Limits on the mechanisms and purviews, in the form that ``estimate_cost``
        describes, such as ``{"mechanisms": {"max_order": 2}}``. Φ then covers only a
        part of the structure. ``certified_lower_bound`` in the summary tells whether it
        is certain not to exceed the Φ of the complete structure for the same specified
        state. Not for ``compute="sia"``.
    mip_search : str, optional
        ``"EXACT"``, the default, or ``"UPPER_BOUND"``, a heuristic search for IIT 4.0
        systems that are too large for the exact one. It can miss the minimum partition,
        and its φₛ is not a bound in either direction.
    detail : str
        ``"summary"``, the default, or ``"full"``, which adds the complete result as
        JSON. That can be megabytes. ``inspect`` reads a part of it.
    confirm_large : bool
        Whether to run an analysis that is estimated to take more than two minutes on
        one core. Otherwise it is refused. With all connections, this begins at 9 units
        for a full analysis, at 17 for ``compute="sia"``, and at 5 under IIT 3.0.
    parallel : bool or list of str, optional
        Whether this call uses several cores. True divides the work at the levels
        ``"partitions"``, ``"purviews"`` and ``"distinctions"``. A list names the levels.
        By default, the settings of ``configure_parallel`` apply. The result is the same
        either way, and small amounts of work are not divided.
    workers : int, optional
        The number of processes for this call, or -1 for one per core. By default, the
        setting of ``configure_parallel``.

    Returns
    -------
    dict
        ``card``, the result as text; ``summary``, the main quantities by name, with φₛ
        as ``system_phi`` and Φ as ``big_phi``; and ``result_ref``, the handle of the
        result for ``inspect``, ``explain``, ``diff_results`` and ``plot``. ``reused`` is
        true if the server already had the result of the same analysis.

        If φₛ is 0, the summary helps to tell why. ``null_reason`` is present if no
        search over partitions was needed, or if tied specified states lead to different
        structures. In the second case, ``pre_specificity_phi`` is the φₛ of those
        states. ``requirement_binding`` is not null if the intrinsic information of the
        specified state limits φₛ, and says which term of it does.

        If the sum of φ over the relations is too large for a floating-point number,
        ``sum_phi_relations`` and ``big_phi`` are ``"inf"``, and
        ``log2_sum_phi_relations`` is the base-2 logarithm of the sum.
    """
    if detail not in ("summary", "full"):
        raise ValueError(f"unknown detail: {detail!r}; expected 'summary' or 'full'")
    substrate = get_substrate(handle)
    request = AnalysisRequest(
        substrate,
        tuple(state),
        subset=subset,
        formalism=formalism,
        compute=compute,
        scope=scope_from_json(scope),
        mip_search=mip_search,
    )
    parallel_settings = _parallel_settings(parallel, workers)
    with pyphi.config.override(**parallel_settings), request.settings():
        # The result doesn't depend on the settings for parallel work.
        key = (
            "analyze",
            handle,
            request.state,
            request.subset,
            request.compute,
            request.scope,
            pyphi.config.formalism,
            pyphi.config.numerics,
        )
        ref = results.find(key)
        reused = ref is not None
        if ref is None:
            result = _worker.run(_guard.run, request, confirm_large)
            summary = result_summary(result, pyphi.config.formalism.iit.version)
            summary["subset"] = subset
            if request.scope is not None:
                summary["scope"] = request.scope.summary()
            origin = call_text(
                "analyze",
                handle=handle,
                state=state,
                subset=subset,
                formalism=request.formalism,
                compute=request.compute,
                scope=scope,
                mip_search=mip_search,
            )
            ref = results.add(result, origin, key, substrate=handle, summary=summary)
    entry = results.entry(ref)
    out: dict[str, Any] = {
        "result_ref": ref,
        "reused": reused,
        "card": str(entry.value),
        "summary": dict(entry.info["summary"]),
    }
    if detail == "full":
        out["serialized"] = serialize.dumps(entry.value).decode("utf-8")
    return out


def estimate_cost(
    handle: str,
    subset: Units | None = None,
    compute: str = "full",
    formalism: str | None = None,
    scope: dict[str, Any] | None = None,
    mip_search: str | None = None,
) -> dict[str, Any]:
    """Count the work of an analysis without running it.

    Use this to see whether an analysis is feasible, and to find a ``subset`` or
    ``scope`` that makes it so. It takes a few seconds and computes no φ.

    Parameters
    ----------
    handle : str
        The handle of a substrate.
    subset, compute, formalism, mip_search : optional
        As for ``analyze``.
    scope : dict, optional
        The mechanisms and purviews to count. By default, all of them. The keys
        ``"mechanisms"``, ``"cause_purviews"`` and ``"effect_purviews"`` each take a dict
        that limits the sets of units: ``"min_order"`` and ``"max_order"`` are the
        smallest and the largest number of units, ``"containing"`` lists units that every
        set must include, and ``"within"`` lists the only units that a set may include.
        Instead of these, ``"explicit"`` lists the sets themselves. The key
        ``"max_purview_order_by_mechanism_order"`` takes pairs of the size of a mechanism
        and the largest size of its purviews. Units are indices or labels. For example:
        ``{"mechanisms": {"max_order": 2, "containing": ["A"]}, "cause_purviews":
        {"within": ["A", "B"]}}``.

    Returns
    -------
    dict
        ``card``, the estimate as text, and ``estimate``, the counts by name, such as
        ``system_partitions``, ``mechanisms``, ``purview_evaluations`` and
        ``mechanism_partition_sweeps``. If ``walk_capped`` in it is true, counting
        stopped early, and the counts are lower bounds that can be far too low.

        ``estimated_seconds`` is the approximate time of the whole analysis on one core.
        Use it to tell seconds from days. For a cause-effect structure it is usually
        right within a factor of three. For φₛ alone it is the time of the slowest
        networks, and many others take only a small part of it.
    """
    substrate = get_substrate(handle)
    estimate = AnalysisRequest(
        substrate,
        subset=subset,
        formalism=formalism,
        compute=compute,
        scope=scope_from_json(scope),
        mip_search=mip_search,
    ).estimate()
    return {
        "card": str(estimate),
        # The tool's own spelling of the full analysis, as its argument takes it.
        "estimate": {
            **asdict(estimate),
            "compute": estimate.compute or "full",
            "conditional_composition": estimate.conditional_composition,
            "system_partition_units": estimate.system_partition_units,
        },
        "estimated_seconds": estimate.estimated_seconds,
    }


# --- Settings and stored objects ------------------------------------------


def _parallel_settings(
    parallel: bool | list[str] | None,
    workers: int | None,
    default_levels: tuple[str, ...] = ANALYSIS_PARALLEL_LEVELS,
) -> dict[str, Any]:
    """Return the options that a tool's arguments about parallel work stand for."""
    settings = parallel_overrides(parallel, default_levels=default_levels)
    if workers is not None:
        settings["parallel_workers"] = workers
    return settings


def configure_parallel(
    enable: bool | None = None,
    levels: list[str] | None = None,
    workers: int | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Report how the server uses several cores, or change it for all later calls.

    Without arguments, nothing is changed. To use several cores for one analysis only,
    pass ``parallel`` to ``analyze``. Results are the same with any of these settings.

    Parameters
    ----------
    enable : bool, optional
        True divides work among processes at the ``levels``, and at no others. False
        turns this off at every level.
    levels : list of str, optional
        Where to divide work: ``"partitions"``, ``"purviews"``, ``"distinctions"``,
        ``"complexes"``, ``"mechanism_partitions"``, ``"relations"`` and
        ``"macro_systems"``. A list implies ``enable=true``. By default, all but
        ``"mechanism_partitions"`` and ``"relations"``. Read
        ``get_iit_reference("parallelization")`` to choose.
    workers : int, optional
        The number of processes, or -1 for one per core. Given alone, it does not turn
        parallel work on.
    reset : bool
        Whether to restore PyPhi's defaults, with parallel work off, and to ignore the
        other arguments.

    Returns
    -------
    dict
        ``parallel``, whether work is divided at all; ``workers``; ``backend``; and
        ``levels``, with the setting of each level and the smallest amount of work that
        is divided there (``sequential_threshold``).
    """
    if reset:
        defaults = InfrastructureConfig()
        settings = {
            field.name: getattr(defaults, field.name)
            for field in fields(defaults)
            if field.name.startswith("parallel")
        }
    else:
        spec = levels if levels is not None and enable is not False else enable
        settings = _parallel_settings(spec, workers, DEFAULT_PARALLEL_LEVELS)
    # The settings change together or, if one of them is not valid, not at all.
    with pyphi.config.override(**settings):
        snapshot = pyphi.config.snapshot()
    pyphi.config.install_snapshot(snapshot)

    now = pyphi.config.infrastructure
    return {
        "parallel": now.parallel,
        "workers": now.parallel_workers,
        "backend": now.parallel_backend,
        "levels": {
            level: {
                key: getattr(now, option)[key]
                for key in ("parallel", "sequential_threshold")
            }
            for level, option in PARALLEL_LEVELS.items()
        },
        "note": (
            "Work is divided at a level if 'parallel' is true, the 'parallel' of the "
            "level is true, and there is at least as much work as its "
            "sequential_threshold. See get_iit_reference('parallelization')."
        ),
    }


def list_results() -> dict[str, Any]:
    """List the results and substrates that the server holds.

    Returns
    -------
    dict
        ``results`` and ``substrates``, the most recently used first, each with its
        handle, the call that created it (``from``) and a short description; and
        ``limits``, the largest number of each. When a limit is reached, the one that was
        used least recently is dropped. If you use its handle, the error gives the call
        that creates it again. The environment variables ``PYPHI_MCP_MAX_RESULTS`` and
        ``PYPHI_MCP_MAX_SUBSTRATES`` set the limits when the server starts.
    """
    return {
        "results": [
            {
                "result_ref": ref,
                "type": type(entry.value).__name__,
                "from": entry.origin,
                "summary": one_line(entry.info.get("summary")),
            }
            for ref, entry in results.items()
        ],
        "substrates": [
            {
                "handle": handle,
                "from": entry.origin,
                "num_units": entry.value.size,
                "unit_labels": list(map(str, entry.value.unit_labels)),
            }
            for handle, entry in substrates.items()
        ],
        "limits": {"results": results.limit, "substrates": substrates.limit},
    }


def forget(refs: list[str] | None = None, all_results: bool = False) -> dict[str, Any]:
    """Drop stored results or substrates to free memory.

    Parameters
    ----------
    refs : list of str, optional
        The handles of the results and substrates to drop.
    all_results : bool
        Whether to drop every result. Substrates are dropped only if ``refs`` lists them.

    Returns
    -------
    dict
        ``forgotten``, the handles that were dropped; ``not_held``, those that the server
        did not have; and ``remaining``, those that it still has.
    """
    if not refs and not all_results:
        raise ValueError(
            "name the handles to drop in refs, or pass all_results=true to "
            "drop every result"
        )
    forgotten: list[str] = []
    not_held: list[str] = []
    for ref in refs or []:
        registry = substrates if ref in substrates else results
        (forgotten if registry.drop(ref, FORGOTTEN) else not_held).append(ref)
    if all_results:
        for ref in reversed(results.handles()):
            results.drop(ref, FORGOTTEN)
            forgotten.append(ref)
    return {
        "forgotten": forgotten,
        "not_held": not_held,
        "remaining": {
            "results": results.handles(),
            "substrates": substrates.handles(),
        },
    }


def get_iit_reference(topic: str = "") -> str:
    """Read the reference on IIT and PyPhi that comes with the server.

    Read the relevant topic before you build a substrate or interpret φₛ and Φ.

    Parameters
    ----------
    topic : str
        The topic, such as ``"theory"``. Leave it empty for a list of the topics.

    Returns
    -------
    str
        The document, in Markdown, or the topics with a description of each.
    """
    if topic:
        return content.load(topic)
    topics = "\n".join(f"- {name}: {text}" for name, text in content.topics().items())
    return (
        f"Available IIT reference topics:\n\n{topics}\n\n"
        "Call get_iit_reference(topic) to read one."
    )


# --- The server -----------------------------------------------------------

#: The tools, in the order in which an assistant sees them.
TOOLS: tuple[Callable[..., Any], ...] = (
    list_examples,
    load_example,
    build_substrate,
    build_sparse_substrate,
    generate_substrate,
    describe_substrate,
    analyze,
    estimate_cost,
    prepare_ces_campaign,
    prepare_campaign,
    campaign_status,
    campaign_errors,
    campaign_metrics,
    collect_campaign,
    inspect,
    explain,
    diff_results,
    configure_parallel,
    plot,
    list_results,
    forget,
    get_iit_reference,
)


def _in_thread(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return a tool that calls the function in a thread.

    FastMCP would call it on its event loop. The server could then not answer any other
    request, or cancel this one, before the function returns.
    """

    @functools.wraps(function)
    async def call(**arguments: Any) -> Any:
        return await anyio.to_thread.run_sync(
            functools.partial(function, **arguments), abandon_on_cancel=True
        )

    return call


def _tool(function: Callable[..., Any]) -> Tool:
    """Return the tool for a function, which rejects arguments that it does not have.

    FastMCP would ignore them. A call with a misspelled argument, such as ``subsets`` for
    ``subset``, would then use the default value and return a wrong result.
    """
    # Matplotlib can't draw in several threads at a time.
    tool = Tool.from_function(function if function is plot else _in_thread(function))
    model = tool.fn_metadata.arg_model
    model.model_config["extra"] = "forbid"
    model.model_rebuild(force=True)
    tool.parameters = model.model_json_schema(by_alias=True)
    return tool


# Claude Code keeps only the first 4,096 characters of the instructions, so they have the
# common mistakes in one line each. An advice to read about them elsewhere would be
# skipped when a task looks easy, which is when they are made.
mcp = FastMCP(
    "pyphi",
    instructions=content.load("primer"),
    tools=[_tool(function) for function in TOOLS],
)
for _prompt in prompts.PROMPTS:
    mcp.prompt()(_prompt)
for _topic, _description in content.topics().items():
    mcp.resource(
        f"pyphi://theory/{_topic}",
        name=f"IIT reference: {_topic}",
        description=_description,
        mime_type="text/markdown",
    )(functools.partial(content.load, _topic))


def main(argv: list[str] | None = None) -> int:
    """Run the ``pyphi-mcp`` command, which starts the server or sets it up.

    Without a subcommand, the server runs and communicates through standard input and
    output. ``install`` and ``uninstall`` add it to a project or remove it; see
    :mod:`pyphi.mcp.install`.

    Parameters
    ----------
    argv : list of str, optional
        The command-line arguments. By default, those of the current process.

    Returns
    -------
    int
        The exit status: 0 for success and 1 for failure.
    """
    from . import install as install_module

    args = install_module.build_parser().parse_args(argv)
    if args.command is None:
        mcp.run()
        return 0
    return install_module.run(args)
