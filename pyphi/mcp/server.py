"""The PyPhi Model Context Protocol server.

Defines the FastMCP application, the tools that wrap PyPhi's public API, and the
``main`` entry point for the ``pyphi-mcp`` console script. The teaching
resources and prompts are registered from :mod:`pyphi.mcp.resources` and
:mod:`pyphi.mcp.prompts`.

The server holds built substrates and analysis results in in-process
registries keyed by short handles, so a substrate is built once and then
explored across many states and subsets without resending its transition
probability matrix. The registries are bounded (see
:mod:`pyphi.mcp.registry`): each keeps its most recently used entries, answers
a repeated call with the handle it gave before, and tells a caller who asks
for a dropped handle how to get the object back.
"""

from __future__ import annotations

import atexit
import difflib
import hashlib
import math
import os
import re
import shutil
import tempfile
import time
import types
import uuid
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Annotated
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP
from pydantic import BeforeValidator

import pyphi
from pyphi import examples
from pyphi import serialize
from pyphi.conf import presets
from pyphi.conf._helpers import PARALLEL_LEVELS
from pyphi.conf._helpers import parallel_overrides
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.cost import _fmt as _format_count
from pyphi.cost import estimate_analysis
from pyphi.cost import runtime_seconds
from pyphi.formalism.iit4 import _system_mip
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinctions import Distinctions
from pyphi.relations import NullRelations

from . import content
from .registry import FORGOTTEN
from .registry import Registry
from .registry import limit_from_environment

# Soft guards against accidentally starting an hours-long run, not hard limits
# on what PyPhi can compute. The guard counts the requested analysis's workload
# with pyphi.cost.estimate_analysis, so the partition schemes, connectivity,
# and alphabet all inform the refusal. Each limit governs one work axis, and
# every axis the requested analysis walks is checked: a cause-effect structure
# under IIT 4.0 computes a system irreducibility analysis before unfolding
# distinctions, so it answers to both.
#
# _SIA_PARTITION_LIMIT is the DIRECTED_SET_PARTITION count for 8 fully
# connected binary units — the largest enumerated system-level analysis
# admitted without confirmation (e.g. IIT 3.0, custom measures, or non-DP
# partition schemes). For DP-eligible IIT 4.0 systems (9-20 units under
# DIRECTED_SET_PARTITION + GID/II), the exact Dinkelbach-DP solver avoids
# enumerating B_n(3) partitions and is instead gated by _SIA_DP_UNIT_LIMIT
# (~1.5M work units, admitting up to 16 units in ~1 minute) alongside
# _SPECIFIED_STATE_LIMIT (524,288 = 2 * 2^18). _CES_SWEEP_LIMIT admits a fully
# connected 6-unit binary cause-effect structure under JOINT_PARTITION_ALL
# (31,938,830 sweeps) and refuses the 7-unit one (1,450,456,298 sweeps).
#
# _GUARD_COUNT_BUDGET bounds the guard's own counting work (purview
# evaluations plus fresh partition enumerations; memoized counts are free).
# A walk that exceeds it is refused conservatively: a workload too large to
# count cheaply is treated as too large to run unconfirmed.
# _SPECIFIED_STATE_LIMIT admits an 18-unit binary system — matching the
# kernel's own ``_MAX_FORWARD_SWEEP_STATES`` (chunked split-purview BLAS,
# ~16 MiB working buffer, ~20 s at 18u dense) — and refuses larger ones,
# where the axis grows fourfold per added unit while the partition axes above
# may still look modest over sparse connectivity. The guard's contribution is
# to say so before any work rather than partway through the first sweep.
_SIA_PARTITION_LIMIT = 510_313
_SIA_DP_UNIT_LIMIT = 1_500_000
_CES_SWEEP_LIMIT = 100_000_000
_CES_UPPER_BOUND_UNIT_LIMIT = 25_000_000
_SPECIFIED_STATE_LIMIT = 524_288
_GUARD_COUNT_BUDGET = 3_000_000


def _parallel_overrides(
    parallel: bool | list[str] | None,
    workers: int | None = None,
    *,
    default_levels: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Build ``pyphi.config`` option values from tool-level parallel arguments.

    Declarative: an explicit level selection determines the full enabled set,
    switching the named levels on and every other level off. ``None`` leaves
    the current configuration untouched (except ``parallel_workers`` when
    ``workers`` is given); ``False`` closes the global gate, which forces
    every level sequential.
    """
    kwargs = {"default_levels": default_levels} if default_levels is not None else {}
    overrides = parallel_overrides(parallel, **kwargs)
    if workers is not None:
        overrides["parallel_workers"] = workers
    return overrides


def _parallel_state() -> dict[str, Any]:
    """Summarize the current parallelization configuration."""
    infra = pyphi.config.infrastructure
    return {
        "parallel": infra.parallel,
        "workers": infra.parallel_workers,
        "backend": infra.parallel_backend,
        "levels": {
            name: {
                "parallel": dict(getattr(infra, option))["parallel"],
                "sequential_threshold": dict(getattr(infra, option))[
                    "sequential_threshold"
                ],
            }
            for name, option in PARALLEL_LEVELS.items()
        },
        "note": (
            "A level runs in parallel only when the global 'parallel' gate "
            "is on AND the level's own flag is on AND the workload meets "
            "its sequential_threshold. See "
            "get_iit_reference('parallelization')."
        ),
    }


# The gotchas are loaded rather than linked. They are the list of mistakes that
# produce wrong results — reporting φₛ as Φ, reading a state as big-endian — and
# an instruction to go read them is skipped exactly when the task feels small
# enough not to need theory. The remaining topics stay behind
# ``get_iit_reference``; only this one has to be present before the first tool
# call. It costs roughly 1,900 tokens.
_INSTRUCTIONS = f"{content.load('primer')}\n\n{content.load('gotchas')}"

mcp = FastMCP("pyphi", instructions=_INSTRUCTIONS)

#: Environment variables that set how many results and substrates the server
#: holds, and the limits when they are unset.
MAX_RESULTS_VARIABLE = "PYPHI_MCP_MAX_RESULTS"
MAX_SUBSTRATES_VARIABLE = "PYPHI_MCP_MAX_SUBSTRATES"
DEFAULT_MAX_RESULTS = 64
DEFAULT_MAX_SUBSTRATES = 128

_substrates = Registry(
    prefix="sub",
    noun="substrate",
    argument="substrate handle",
    hint="Build or load one first.",
    recover="Get it back with",
    limit=limit_from_environment(MAX_SUBSTRATES_VARIABLE, DEFAULT_MAX_SUBSTRATES),
    variable=MAX_SUBSTRATES_VARIABLE,
)
_results = Registry(
    prefix="res",
    noun="result",
    argument="result_ref",
    hint="Run analyze first.",
    recover="Recompute it with",
    limit=limit_from_environment(MAX_RESULTS_VARIABLE, DEFAULT_MAX_RESULTS),
    variable=MAX_RESULTS_VARIABLE,
)


def _register_substrate(substrate: Any, origin: str, key: Any = None) -> str:
    """Hold a substrate and return its handle.

    A substrate that a held result was computed from is not dropped to make
    room, so the call that recomputes the result stays usable.
    """
    pinned = {
        handle
        for _, entry in _results.items()
        if (handle := entry.info.get("substrate")) is not None
    }
    return _substrates.add(substrate, origin, key, pinned=pinned)


def _register_result(
    result: Any,
    origin: str,
    key: Any = None,
    substrate: str | None = None,
    summary: dict[str, Any] | None = None,
) -> str:
    """Hold a result and return its ``result_ref``.

    ``summary`` is the summary the result was reported with, for ``inspect``:
    a bare distinctions result does not record the formalism that computed
    it. ``substrate`` is the handle the result was computed from.
    """
    return _results.add(result, origin, key, substrate=substrate, summary=summary)


def _get_substrate(handle: str) -> Any:
    return _substrates.entry(handle).value


def _call_text(tool: str, **arguments: Any) -> str:
    """A tool call as a caller would write it, leaving out unset arguments."""
    given = ", ".join(
        f"{name}={value!r}" for name, value in arguments.items() if value is not None
    )
    return f"{tool}({given})"


#: Largest state count for which a substrate summary carries its TPM as text.
TPM_MAX_STATES = 256

#: Largest state count whose state-by-state TPM ``plot(kind="tpm")`` draws:
#: 4,096 states (12 binary units) is a 16.8-million-cell image. Equal to
#: ``pyphi.visualize.connectivity.MAX_TPM_STATES``, and held here as well so
#: that a substrate summary can name it without the ``visualize`` extra.
TPM_PLOT_MAX_STATES = 4096


def _tpm_rows(substrate: Any) -> dict[str, Any]:
    """The substrate's TPM in state-by-node form, as JSON-ready rows.

    One row per current state, in little-endian order (the first unit varies
    fastest). For binary units each row carries ``p_on``, the probability
    that each unit is on at the next step; otherwise ``p_next``, each unit's
    distribution over its own alphabet. Substrates with more than
    ``TPM_MAX_STATES`` states get a note instead of the rows.
    """
    factored = substrate.factored_tpm
    sizes = tuple(int(k) for k in factored.alphabet_sizes)
    num_states = int(np.prod(sizes))
    if num_states > TPM_MAX_STATES:
        if num_states <= TPM_PLOT_MAX_STATES:
            instead = (
                "plot(kind='tpm') draws the state-by-state matrix, and a "
                "script can read the substrate's TPM directly."
            )
        else:
            instead = (
                "that is also more than the "
                f"{TPM_PLOT_MAX_STATES:,} states plot(kind='tpm') draws, so "
                "read the connectivity matrix here and work with the TPM in "
                "a script."
            )
        return {
            "omitted": (
                f"{num_states:,} states exceeds the {TPM_MAX_STATES}-state "
                f"limit for listing the TPM as text; {instead}"
            )
        }
    binary = all(k == 2 for k in sizes)
    rows = []
    for state in pyphi.utils.all_states(sizes):
        dists = [
            np.asarray(factored._factor_at(i, state), dtype=float)
            for i in range(len(sizes))
        ]
        row: dict[str, Any] = {"state": list(state)}
        if binary:
            row["p_on"] = [round(float(d[1]), 6) for d in dists]
        else:
            row["p_next"] = [[round(float(x), 6) for x in d] for d in dists]
        rows.append(row)
    return {
        "form": "state-by-node",
        "units": list(map(str, substrate.node_labels)),
        "alphabet_sizes": list(sizes),
        "rows": rows,
        "note": (
            "Each row is a current state (little-endian: the first unit varies "
            "fastest) and, per unit, "
            + (
                "the probability that the unit is on at the next step."
                if binary
                else "the distribution over that unit's next state."
            )
        ),
    }


def _substrate_summary(substrate: Any) -> dict[str, Any]:
    return {
        "num_nodes": substrate.size,
        "node_labels": list(map(str, substrate.node_labels)),
        "num_states": int(np.prod(substrate.tpm.shape[:-1]))
        if hasattr(substrate, "tpm")
        else None,
        "connectivity_matrix": np.asarray(substrate.cm).astype(int).tolist(),
        "tpm": _tpm_rows(substrate),
    }


def _requirement_binding(sia: Any) -> tuple[float, dict[str, str] | None] | None:
    """The intrinsic information ii(s) of a system irreducibility analysis
    and, when the intrinsic-information requirement set φₛ, the term and
    direction that did. ``None`` when the result's formalism does not apply
    the requirement (IIT 3.0, IIT 4.0 as published in 2023) and for bare
    distinctions, so the summary omits ii(s) where the analysis card does."""
    ii = getattr(sia, "intrinsic_information", None)
    applies_requirement = getattr(sia, "_applies_requirement", None)
    if ii is None or applies_requirement is None or not applies_requirement():
        return None
    finding = next(
        (f for f in sia.explain().findings if f.kind == "requirement_binding"),
        None,
    )
    if finding is None:
        return float(ii), None
    return float(ii), {
        "term": finding.value,
        "direction": dict(finding.detail)["direction"],
    }


def _result_summary(
    result: Any,
    formalism: str | None = None,
    *,
    congruent: bool = True,
) -> dict[str, Any]:
    """Build a compact, JSON-safe summary of an analysis result.

    Reads only the scalar fields (φ, φₛ, counts) so the summary stays small
    even when the underlying result serializes to megabytes. Tolerant of the
    different result types ``analyze`` can return (a full analysis, a system
    irreducibility analysis, a cause-effect structure, or bare distinctions)
    across all three formalism versions.

    ``formalism`` names the version that produced ``result``, for results
    that carry no configuration snapshot of their own; a full analysis and a
    system irreducibility analysis both report their own.

    Notes
    -----
    ``system_phi`` and ``big_phi`` are different quantities and must not be
    reported as one another. ``system_phi`` is φₛ, the system integrated
    information, which decides whether the system exists as one whole (it is
    IIT 3.0's Φ under that formalism). ``big_phi`` is IIT 4.0's Φ, the
    structure integrated information: the sum of φ over the Φ-structure's
    distinctions and relations. The ``formalism`` key says which version
    produced them.

    A bare distinctions result whose congruence is unresolved reports its
    count and φ sum under ``_upper_bound`` key names, because congruence
    filtering only ever removes distinctions — sometimes all of them.
    """
    summary: dict[str, Any] = {"type": type(result).__name__}

    if isinstance(result, Distinctions):
        if formalism is not None:
            summary["formalism"] = formalism
        summary.update(_distinctions_summary(result, formalism, congruent=congruent))
        return summary

    def add_float(key: str, obj: Any, attr: str) -> None:
        value = getattr(obj, attr, None)
        if value is not None:
            summary[key] = float(value)

    sia = getattr(result, "sia", result)
    version = getattr(
        getattr(getattr(sia, "config", None), "formalism", None), "iit", None
    )
    if version is not None:
        summary["formalism"] = version.version
        if version.mip_search == "UPPER_BOUND":
            summary["mip_search"] = version.mip_search
            summary["specified_state_certified"] = sia.specified_state_certified
            add_float("partition_score", sia, "partition_score")
            if sia.partition_score is not None:
                summary["bound_target"] = (
                    "minimum pre-cap partition score for the reported s*"
                )
    add_float("system_phi", sia, "phi")
    add_float("cause_phi", getattr(sia, "cause", None), "phi")
    add_float("effect_phi", getattr(sia, "effect", None), "phi")
    if getattr(sia, "partition", None) is not None:
        from pyphi.models.partitions import concise_partition

        summary["mip"] = concise_partition(sia.partition)
    reasons = getattr(sia, "reasons", None)
    if reasons:
        summary["null_reason"] = "; ".join(reason.description for reason in reasons)
    add_float("pre_specificity_phi", sia, "pre_specificity_phi")
    binding = _requirement_binding(sia)
    if binding is not None:
        summary["intrinsic_information"], summary["requirement_binding"] = binding

    # A full analysis carries its cause-effect structure on ``.ces``; a bare
    # cause-effect structure result is one itself.
    ces = getattr(result, "ces", None)
    if ces is None and isinstance(result, CauseEffectStructure):
        ces = result
    if ces is not None:
        add_float("sum_phi_distinctions", ces, "sum_phi_distinctions")
        summary["num_distinctions"] = len(ces.distinctions)
        if ces.distinctions.resolution_method in ("greedy", "exact"):
            summary["reading_selection"] = ces.distinctions.resolution_method
        if ces.scope is not None:
            summary["scope"] = ces.scope.summary()
            summary["certified_lower_bound"] = ces.big_phi_is_lower_bound
        # IIT 3.0 has no relations, so its structure has no Φ; the sum of
        # distinction φ is not that formalism's big phi.
        if not isinstance(ces.relations, NullRelations):
            add_float("big_phi", ces, "big_phi")
            add_float("sum_phi_relations", ces, "sum_phi_relations")
            summary["num_relations"] = ces.relations.num_relations()
            _report_saturation(summary, ces.relations)
    return summary


#: The summary keys that Σφ_r enters, which leave float range when it does.
_SATURATING_KEYS = ("sum_phi_relations", "big_phi")


def _report_saturation(summary: dict[str, Any], relations: Any) -> None:
    """Report a Σφ_r beyond float range by its base-2 logarithm.

    Σφ_r grows doubly exponentially with the number of units. Past the
    largest 64-bit float, ``relations.sum_phi()`` returns ``inf``, and Φ with
    it. An infinite float says nothing about the size of the sum and is not
    valid JSON, so each saturated key is set to the string ``"inf"`` and
    ``log2_sum_phi_relations`` carries log₂ Σφ_r, which stays finite.
    """
    saturated = [
        key
        for key in _SATURATING_KEYS
        if isinstance(summary.get(key), float) and math.isinf(summary[key])
    ]
    if not saturated:
        return
    for key in saturated:
        summary[key] = "inf"
    summary["log2_sum_phi_relations"] = float(relations.log2_sum_phi())
    summary["saturated"] = (
        "Σφ_r exceeds the largest 64-bit float (about 1.8e308), so "
        f"{' and '.join(saturated)} are reported as 'inf'. "
        "log2_sum_phi_relations is log₂ Σφ_r, from relations.log2_sum_phi(); "
        "relations.sum_phi_scaled() gives the sum itself as a mantissa and a "
        "base-2 exponent."
    )


def _distinctions_summary(
    distinctions: Any,
    formalism: str | None = None,
    *,
    congruent: bool = True,
) -> dict[str, Any]:
    """Summarize a bare distinctions result, flagging unresolved congruence.

    An IIT 4.0 cause-effect structure keeps only the distinctions congruent
    with the system's specified state. Distinctions that have not been
    through that filter are reported under ``_upper_bound`` key names, so
    their count and φ sum cannot be read as the structure's — filtering can
    remove any number of them, including all. IIT 3.0 has no congruence
    filter, so its distinctions are always the structure's.
    """
    from pyphi.models.distinctions import UnresolvedDistinctions

    count = len(distinctions)
    total = float(distinctions.sum_phi())
    if formalism == "IIT_3_0":
        return {"num_distinctions": count, "sum_phi_distinctions": total}
    if isinstance(distinctions, UnresolvedDistinctions):
        note = (
            "Congruence filtering was skipped (congruent=False), so the "
            "system-level specified state was not computed. These "
            "distinctions have not been filtered for congruence, so the count "
            "and φ sum are upper bounds on the cause-effect structure's — "
            "filtering can remove any number of them, including all."
            if not congruent
            else (
                "The system's specified state is tied, and the tie is broken "
                "by the φₛ cascade over the tied cause/effect pairs, which "
                "needs the system-partition search. These distinctions have "
                "not been filtered for congruence, so the count and φ sum are "
                "upper bounds on the cause-effect structure's — filtering can "
                "remove any number of them, including all. Run "
                "compute='ces' for the congruent set."
            )
        )
        return {
            "congruence": "unresolved",
            "num_distinctions_upper_bound": count,
            "sum_phi_distinctions_upper_bound": total,
            "note": note,
        }
    summary = {
        "congruence": "resolved",
        "num_distinctions": count,
        "sum_phi_distinctions": total,
    }
    if getattr(distinctions, "resolution_method", None) in ("greedy", "exact"):
        summary["reading_selection"] = distinctions.resolution_method
    return summary


@mcp.tool()
def list_examples() -> dict[str, str]:
    """List the built-in example substrates that ``load_example`` can load.

    Returns a mapping from each example's name to a description: the first
    paragraph of its documentation, on one line. These are the standard networks
    from the IIT literature (XOR, the basic 3-node logic-gate system, the IIT
    4.0 paper figures, and more).
    """
    import inspect

    out = {}
    for name, func in sorted(examples.EXAMPLES["substrate"].items()):
        paragraph = inspect.cleandoc(func.__doc__ or "").split("\n\n")[0]
        out[name] = " ".join(paragraph.replace("``", "").split()) or "(no description)"
    return out


def _current_example_name(name: str) -> str | None:
    """The name ``load_example`` knows an example by, for an earlier name of
    it or for the name of its function in ``pyphi.examples``; None if there
    is no such example."""
    candidate = name
    # ``*_network`` and ``*_subsystem`` became ``*_substrate`` and ``*_system``.
    for old, new in (("_network", "_substrate"), ("_subsystem", "_system")):
        if candidate.endswith(old):
            candidate = candidate.removesuffix(old) + new
    candidate = getattr(examples, "_RENAMED", {}).get(candidate, candidate)
    for suffix in ("_substrate", "_system"):
        candidate = candidate.removesuffix(suffix)
    if candidate != name and candidate in examples.EXAMPLES["substrate"]:
        return candidate
    return None


def _unknown_example(name: str) -> str:
    """The message for an example name ``load_example`` does not know."""
    known = sorted(examples.EXAMPLES["substrate"])
    message = f"Unknown example {name!r}."
    current = _current_example_name(name) if isinstance(name, str) else None
    if current is not None:
        message += f" load_example knows it as {current!r}."
    else:
        close = difflib.get_close_matches(str(name), known, n=3)
        if close:
            message += f" Did you mean {' or '.join(map(repr, close))}?"
    return f"{message} Available: {', '.join(known)}."


def _example_state(name: str, substrate: Any) -> dict[str, Any]:
    """The state an example is defined in, for ``load_example``'s reply.

    ``pyphi.examples`` pairs many example substrates with a system: the
    substrate in the state its source analyzes, with the units of the
    candidate system. The reply carries that state, and the candidate system
    when it is not the whole substrate. An example with no such system gets
    a note saying so.
    """
    function = examples.EXAMPLES["system"].get(name)
    system = function() if function is not None else None
    if system is None or system.substrate != substrate:
        return {
            "state": None,
            "state_note": (
                "pyphi.examples defines no state for this substrate. Choose "
                "one it can be in: analyze reports an error for a state that "
                "no earlier state leads to."
            ),
        }
    out: dict[str, Any] = {"state": [int(value) for value in system.state]}
    if tuple(system.node_indices) != tuple(range(substrate.size)):
        out["subset"] = [str(substrate.node_labels[i]) for i in system.node_indices]
    out["state_note"] = f"The state of pyphi.examples.{name}_system(), in node order" + (
        "; 'subset' is its candidate system. Pass both to analyze."
        if "subset" in out
        else ". Pass it to analyze as 'state'."
    )
    return out


@mcp.tool()
def load_example(name: str) -> dict[str, Any]:
    """Load a built-in example substrate and return a handle for it.

    Parameters
    ----------
    name : str
        An example name from ``list_examples`` (e.g. ``"basic"``, ``"xor"``).

    Returns
    -------
    dict
        The substrate ``handle`` (pass it to ``analyze``/``describe_substrate``),
        a summary of its nodes, connectivity, and TPM, and ``state``: the
        state the example is defined in, or null when the example defines
        none (``state_note`` says which; ``subset`` is present when the
        example's candidate system is not the whole substrate). Loading an
        example that is still held returns the same handle, with
        ``reused`` true.
    """
    try:
        func = examples.EXAMPLES["substrate"][name]
    except (KeyError, TypeError):
        raise KeyError(_unknown_example(name)) from None
    key = ("example", name)
    handle = _substrates.find(key)
    reused = handle is not None
    if handle is None:
        handle = _register_substrate(func(), _call_text("load_example", name=name), key)
    substrate = _get_substrate(handle)
    return {
        "handle": handle,
        "reused": reused,
        **_substrate_summary(substrate),
        **_example_state(name, substrate),
    }


@mcp.tool()
def build_substrate(
    tpm: list,
    cm: list | None = None,
    node_labels: list[str] | None = None,
    alphabet: list[int] | None = None,
) -> dict[str, Any]:
    """Build a substrate from a transition probability matrix and return a handle.

    Parameters
    ----------
    tpm : list
        The transition probability matrix, as nested lists. For binary units,
        state-by-node form (one row per system state, one column per node,
        giving each node's probability of turning on) is the usual input.
        States are ordered little-endian: the FIRST node is the
        least-significant bit, so state (0, 0, 1) is row index 4 in a 3-node
        system, not row 1. For multi-valued units, pass the joint array of
        shape ``(*alphabet, n_units, max_alphabet)``: entry
        ``[s_1, ..., s_n, i, k]`` is the probability that unit i is in state
        k at the next step given current state (s_1, ..., s_n), with zeros
        past a unit's own alphabet size.
    cm : list, optional
        The connectivity matrix (``cm[i][j] == 1`` means node i is an input to
        node j). If omitted, full connectivity is assumed — always correct, but
        slower. Extra connections are harmless. A matrix that omits a
        connection the TPM implies is an error: PyPhi checks the matrix
        against the TPM and raises, naming the missing connections. Omit it
        when unsure rather than guessing.
    node_labels : list of str, optional
        Labels for the nodes; defaults to n0, n1, n2, ….
    alphabet : list of int, optional
        The number of states per node, for multi-valued (k-ary) units, with
        ``tpm`` in the joint form above. Defaults to binary. Note that more
        states does not necessarily mean more Φ.

    Returns
    -------
    dict
        The substrate ``handle`` and a summary of its nodes and connectivity.
        Building a substrate that is still held, from the same arguments,
        returns the same handle, with ``reused`` true.
    """
    kwargs: dict[str, Any] = {}
    if cm is not None:
        _rectangular(cm, "connectivity matrix")
        kwargs["cm"] = np.asarray(cm)
    if node_labels is not None:
        kwargs["node_labels"] = node_labels
    array = _rectangular(tpm, "TPM")
    key = _substrate_key(array, kwargs.get("cm"), node_labels, alphabet)
    handle = _substrates.find(key)
    if handle is not None:
        return {
            "handle": handle,
            "reused": True,
            **_substrate_summary(_get_substrate(handle)),
        }
    if alphabet is not None:
        if array.ndim == 2 and any(k > 2 for k in alphabet):
            raise ValueError(
                "a 2-D TPM describes binary units, but alphabet gives a unit "
                "more than two states. For multi-valued units pass the joint "
                "array of shape (*alphabet, n_units, max_alphabet); see the "
                "tpm parameter."
            )
        kwargs["state_space"] = tuple(tuple(range(k)) for k in alphabet)
    substrate = pyphi.Substrate(array, **kwargs)
    labels = ", ".join(map(str, substrate.node_labels))
    origin = (
        "build_substrate, passing the same arguments again "
        f"({substrate.size} units: {labels})"
    )
    handle = _register_substrate(substrate, origin, key)
    return {"handle": handle, "reused": False, **_substrate_summary(substrate)}


def _rectangular(values: Any, what: str) -> np.ndarray:
    """A nested list of numbers as a float array.

    Raises
    ------
    ValueError
        If the lists are ragged, hold something other than numbers, or are
        empty; the message names ``what``.
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"the {what} must be a rectangular array of numbers: every row "
            "needs the same length, and every entry must be a number"
        ) from None
    if array.size == 0:
        raise ValueError(f"the {what} is empty")
    return array


def _substrate_key(
    tpm: np.ndarray,
    cm: np.ndarray | None,
    node_labels: list[str] | None,
    alphabet: list[int] | None,
) -> tuple[Any, ...]:
    """What identifies the arguments of a ``build_substrate`` call: a digest
    of the two arrays, and the labels and alphabet as given."""
    digest = hashlib.sha256()
    for array in (tpm, cm):
        if array is None:
            digest.update(b"none")
        else:
            digest.update(repr(array.shape).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return (
        "built",
        digest.hexdigest(),
        None if node_labels is None else tuple(map(str, node_labels)),
        None if alphabet is None else tuple(int(k) for k in alphabet),
    )


@mcp.tool()
def describe_substrate(handle: str) -> dict[str, Any]:
    """Describe a substrate previously loaded or built.

    Parameters
    ----------
    handle : str
        A substrate handle from ``load_example`` or ``build_substrate``.

    Returns
    -------
    dict
        The substrate's nodes, labels, connectivity, state count, its TPM
        as state-by-node rows (omitted above ``TPM_MAX_STATES`` states), the
        installed PyPhi version, and a reminder of the little-endian
        state-index convention.
    """
    substrate = _get_substrate(handle)
    labels = list(map(str, substrate.node_labels))
    example = (1,) + (0,) * (len(labels) - 1)
    binary = all(int(k) == 2 for k in substrate.factored_tpm.alphabet_sizes)
    reading = ", ".join(
        f"{label} {('off', 'on')[value]}" if binary else f"{label} = {value}"
        for label, value in zip(labels, example, strict=True)
    )
    return {
        "handle": handle,
        "pyphi_version": metadata.version("pyphi"),
        **_substrate_summary(substrate),
        "state_convention": (
            "States are little-endian: the first node is the "
            "least-significant bit. A state is a tuple of node states in node "
            f"order, e.g. {example} means {reading}."
        ),
    }


def _compute_arg(compute: str) -> str | None:
    """The ``compute`` argument of ``pyphi.analyze`` for a tool's ``compute``
    value: ``"full"`` is the full analysis, which the library calls ``None``."""
    if compute not in ("full", "sia", "ces", "distinctions"):
        raise ValueError(
            f"unknown compute: {compute!r}; expected 'full', 'sia', 'ces' or "
            "'distinctions'"
        )
    return None if compute == "full" else compute


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("a unit is an index or a label, not a boolean")
    return value


UnitIndex = Annotated[int, BeforeValidator(_reject_bool)]
"""A unit index from JSON: an integer, or a float with no fractional part
(some clients send ``1.0``); a boolean is rejected, since a mask such as
``[false, true]`` would otherwise be read as the indices 0 and 1."""


def _subset_indices(substrate: Any, subset: list[UnitIndex | str] | None) -> Any:
    """Node indices for a tool's ``subset`` (indices or labels), or ``None``."""
    if subset is None:
        return None
    if len(subset) == 0:
        raise ValueError(
            "subset must name at least one unit; leave it out to analyze the "
            "whole substrate"
        )
    return tuple(substrate.node_labels.coerce_to_indices(subset))


def _refuse_if_large(estimate: Any, compute: str, n_nodes: int) -> None:
    """Raise when an analysis's estimated workload exceeds a soft limit.

    Every axis the analysis actually walks is checked against its own limit.
    Under IIT 4.0 a cause-effect structure computes a system irreducibility
    analysis before unfolding distinctions, so it is charged on both the
    system-partition axis and the mechanism-partition axis; over a sparse
    substrate the first can dominate the second by orders of magnitude. An
    axis the estimate left uncounted is not checked.

    The specified-state axis is independent of the counting walk. It
    remains available when that walk reaches its budget, including for
    a distinctions-only analysis that filters for congruence.
    """
    # (name, count, limit, exact) — ``exact`` marks an axis whose count does
    # not depend on the counting walk, so capping never makes it a lower bound.
    solver = getattr(estimate, "system_solver", None)
    if solver in ("dp", "upper_bound", "upper_bound_factored"):
        axis_label = (
            "system DP work units" if solver == "dp" else "upper-bound system work units"
        )
        sia_axis = (
            axis_label,
            estimate.system_partition_units,
            _SIA_DP_UNIT_LIMIT,
            True,
        )
    else:
        sia_axis = (
            "system partitions",
            estimate.system_partitions,
            _SIA_PARTITION_LIMIT,
            False,
        )
    mech_solver = getattr(estimate, "mechanism_solver", None)
    if mech_solver == "upper_bound":
        ces_axis = (
            "upper-bound distinction work units",
            estimate.distinction_units,
            _CES_UPPER_BOUND_UNIT_LIMIT,
            False,
        )
    else:
        ces_axis = (
            "mechanism-partition sweeps",
            estimate.mechanism_partition_sweeps,
            _CES_SWEEP_LIMIT,
            False,
        )
    axes = (
        sia_axis,
        ces_axis,
        (
            "specified-state evaluations",
            estimate.specified_state_evaluations,
            _SPECIFIED_STATE_LIMIT,
            True,
        ),
    )
    # Unfiltered distinctions skip both system searches.
    system_level = (
        "system partitions",
        "system DP work units",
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
        from fractions import Fraction

        axis, count, limit, exact = max(
            over, key=lambda item: Fraction(item[1], item[2])
        )
        qualifier = "" if exact or not walk_capped else "at least "
        estimated = f"{qualifier}{_format_count(count)} {axis} (soft limit {limit:,})"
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
    elif compute in ("full", "ces"):
        cheaper = ", or use compute='sia' for a cheaper system-level result"
    else:
        # Already the cheapest analysis the tool offers.
        cheaper = ""
    raise ValueError(
        f"A '{compute}' analysis of this {n_nodes}-node substrate is "
        f"estimated to require {estimated}; it may run for a very long time "
        "and outlive the tool call. Pass confirm_large=true to proceed "
        "anyway, use the estimate_cost tool to inspect the workload, or "
        "prepare it as a campaign that runs outside the server "
        f"(prepare_ces_campaign or prepare_campaign){cheaper}."
    )


@mcp.tool()
def analyze(
    handle: str,
    state: list[int],
    subset: list[UnitIndex | str] | None = None,
    formalism: str | None = None,
    compute: str = "full",
    scope: dict[str, Any] | None = None,
    congruent: bool = True,
    mip_search: str | None = None,
    detail: str = "summary",
    confirm_large: bool = False,
    parallel: bool | list[str] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run an IIT analysis of a substrate in a state.

    Parameters
    ----------
    handle : str
        A substrate handle from ``load_example`` or ``build_substrate``.
    state : list of int
        The current state, one entry per node, in node order (little-endian).
    subset : list of int or str, optional
        The candidate system: node indices or labels. Default analyzes the
        whole substrate. Units outside the subset are the background, causally
        marginalized conditional on the current state (Albantakis et al.
        2023, Eqs. 3-4); see ``get_iit_reference("theory")``.
    formalism : str, optional
        Leave unset for IIT. Pass an earlier version (``"IIT_4_0_2023"`` or
        ``"IIT_3_0"``) only to reproduce published results; read
        ``get_iit_reference("configuration")`` first.
    compute : str
        ``"full"`` (default: system integrated information φₛ *and* the full
        Φ-structure), ``"sia"`` (φₛ only), ``"ces"`` (the cause-effect
        structure), or ``"distinctions"`` (the distinctions alone).

        ``"distinctions"`` is the only one that skips the system-partition
        search, which a cause-effect structure otherwise runs before
        unfolding anything; over a sparse substrate that search is
        almost the entire cost. It reports ``congruence`` in the summary:
        ``"resolved"`` means the distinctions are exactly the Φ-structure's,
        while ``"unresolved"`` means the system's specified state is tied and
        the congruent subset is undetermined — the counts then come back
        under ``_upper_bound`` names and must not be reported as the
        structure's.
    scope : dict, optional
        Declarative mechanism/purview scope using the same JSON shape as
        ``estimate_cost`` (e.g. ``{"mechanisms": {"max_order": 2}}``).
        Incompatible with ``compute="sia"``. A scoped structure reports
        ``certified_lower_bound`` when its purviews are unrestricted, mechanism
        MIPs are exact, and adding mechanisms preserves the contributions
        of the included readings at the same specified state.
    congruent : bool, optional
        Only used with ``compute="distinctions"`` (default ``True``). Pass
        ``False`` to skip system-level specified-state congruence filtering
        and return unfiltered distinctions — useful past the exact
        system-specified-state treewidth ceiling (for example, 15×15 to 20×20 2D
        grids with ``scope``). Passing ``False`` with any other ``compute``
        raises ``ValueError``.
    mip_search : str, optional
        IIT 4.0 accepts ``"EXACT"`` (default) or ``"UPPER_BOUND"``.
        The latter uses heuristic partition searches. For the reported
        specified state, ``partition_score`` bounds the minimum normalized
        score before the intrinsic-information cap from above. The guarantee
        does not extend to ``system_phi``. ``None`` uses the active configuration.
    detail : str
        ``"summary"`` (default: a readable card plus scalar values) or
        ``"full"`` (also embeds the complete serialized result, which can be
        megabytes for a Φ-structure — prefer ``inspect`` to drill in instead).
    confirm_large : bool
        An analysis whose estimated workload exceeds a soft limit is refused
        unless this is set, to avoid accidentally starting an hours-long
        computation. The workload is counted by the same machinery as the
        ``estimate_cost`` tool, so the partition schemes, connectivity, and
        alphabet all inform the guard. If dynamic programming falls back
        to enumeration, the system-partition limit also applies during
        the call. Confirmation lifts both checks. Parallelism leaves
        these limits unchanged.
    parallel : bool or list of str, optional
        Parallelism for this call only. ``None`` (default) uses the server's
        current configuration (see ``configure_parallel``); ``true`` runs on
        multiple cores at the recommended levels (``"partitions"``,
        ``"purviews"``, ``"distinctions"``); a list of level names picks the
        levels explicitly; ``false`` forces the call fully sequential.
        Parallelism never changes the result, and workloads below a level's
        sequential threshold run sequentially regardless. Read
        ``get_iit_reference("parallelization")`` for which levels pay off.
    workers : int, optional
        Worker-process count for this call. Default uses the server's
        configuration (-1 = all cores).

    Returns
    -------
    dict
        A ``card`` (human-readable text), a ``summary`` of scalar quantities,
        and a ``result_ref`` for ``inspect``. φₛ = 0 means the system does
        not exist as one whole, not that it has no structure: either some
        partition makes no difference (the system is *reducible*), or the
        system provides itself no repertoire of alternatives (ii(s) = 0; see
        ``requirement_binding``).

        ``reused`` is true when the same analysis (substrate, state, subset,
        ``compute``, ``scope`` and formalism, under the same configuration) is
        still held: the call then returns the earlier ``result_ref`` without
        computing anything. When Σφ_r is too large for a float, the summary
        reports ``sum_phi_relations`` and ``big_phi`` as ``"inf"`` and adds
        ``log2_sum_phi_relations``.
    """
    if detail not in ("summary", "full"):
        raise ValueError(f"unknown detail: {detail!r}; expected 'summary' or 'full'")
    compute_arg = _compute_arg(compute)
    from pyphi.analysis import _validate_congruent

    congruent = _validate_congruent(congruent, compute_arg)
    substrate = _get_substrate(handle)
    indices = _subset_indices(substrate, subset)
    formalism = presets.canonical(formalism)
    resolved_scope = _scope_from_json(scope, substrate)
    state = [int(value) for value in state]
    formalism_overrides: dict[str, Any] = (
        dict(presets.by_name[formalism]) if formalism else {}
    )
    if mip_search is not None:
        formalism_overrides["mip_search"] = mip_search
    # Parallelism never changes a result, so it is no part of what identifies
    # one; the formalism and numerics settings in force are.
    with pyphi.config.override(**formalism_overrides):
        key = (
            "analyze",
            handle,
            tuple(state),
            indices,
            compute,
            formalism,
            resolved_scope,
            congruent,
            pyphi.config.formalism,
            pyphi.config.numerics,
        )
        ref = _results.find(key)
        reused = ref is not None
        if ref is None:
            fallback_rows = None
            if not confirm_large:
                estimate = estimate_analysis(
                    substrate,
                    subset=indices,
                    compute=compute_arg,
                    scope=resolved_scope,
                    congruent=congruent,
                    limit=_GUARD_COUNT_BUDGET,
                )
                _refuse_if_large(
                    estimate,
                    compute,
                    substrate.size if indices is None else len(indices),
                )
                if estimate.system_solver == "dp":
                    fallback_rows = _SIA_PARTITION_LIMIT

            try:
                with (
                    pyphi.config.override(**_parallel_overrides(parallel, workers)),
                    _system_mip.fallback_limit(fallback_rows),
                ):
                    result = pyphi.analyze(
                        substrate,
                        tuple(state),
                        subset=indices,
                        compute=compute_arg,
                        scope=resolved_scope,
                        congruent=congruent,
                    )
            except _system_mip.FallbackLimitReached as exc:
                raise ValueError(
                    "Dynamic programming fell back to enumerating system partitions. "
                    f"This exceeds the soft limit of {_SIA_PARTITION_LIMIT:,} "
                    "fallback rows. Pass confirm_large=true to allow the additional "
                    "work, which may take a long time and exhaust memory."
                ) from exc
            summary = _result_summary(
                result,
                formalism or pyphi.config.formalism.iit.version,
                congruent=congruent,
            )
            summary["subset"] = None if subset is None else list(subset)
            if resolved_scope is not None:
                summary["scope"] = resolved_scope.summary()
            origin = _call_text(
                "analyze",
                handle=handle,
                state=state,
                subset=None if subset is None else list(subset),
                formalism=formalism,
                compute=None if compute == "full" else compute,
                scope=scope,
                congruent=None if congruent else False,
                mip_search=mip_search,
            )
            ref = _register_result(
                result, origin, key, substrate=handle, summary=summary
            )
    entry = _results.entry(ref)
    result = entry.value

    out: dict[str, Any] = {
        "result_ref": ref,
        "reused": reused,
        "card": str(result),
        "summary": dict(entry.info["summary"]),
    }
    if detail == "full":
        target = getattr(result, "ces", result)
        out["serialized"] = serialize.dumps(target).decode("utf-8")
    return out


@mcp.tool()
def estimate_cost(
    handle: str,
    subset: list[UnitIndex | str] | None = None,
    compute: str = "full",
    formalism: str | None = None,
    scope: dict[str, Any] | None = None,
    mip_search: str | None = None,
    congruent: bool = True,
) -> dict[str, Any]:
    """Count the workload of an analysis before running it.

    Reports what ``analyze`` would evaluate — system partitions, candidate
    mechanisms, connectivity-pruned purview evaluations, and
    mechanism-partition sweeps — without computing any φ. The counts
    reflect the partition schemes, connectivity, and alphabet under the
    requested formalism.

    ``estimated_cpu_seconds`` converts the distinction axis to time at
    ``pyphi.cost.SECONDS_PER_UNIT``. That constant is calibrated on campaign
    shards over 16- and 21-unit substrates, on reference hardware, and holds
    to roughly 20% there. It is not calibrated for the analysis of a system
    of a few units inside the server, which can finish far sooner than the
    figure says, so read it as a guide for planning a campaign and not as
    the running time of ``analyze``. It excludes the system-partition axis,
    whose cost per partition is not calibrated against the same unit, and it
    is ``None`` when the distinction axis was not counted.

    Parameters
    ----------
    handle : str
        A substrate handle from ``load_example`` or ``build_substrate``.
    subset : list of int or str, optional
        The candidate system, as in ``analyze``. Default prices the whole
        substrate.
    compute : str
        ``"full"`` (default), ``"sia"``, ``"ces"``, or ``"distinctions"`` —
        the analysis whose workload to estimate, as in ``analyze``. Under
        IIT 4.0, ``"ces"`` is charged on the system-partition axis too,
        since unfolding a cause-effect structure computes a system
        irreducibility analysis first.
    formalism : str, optional
        As in ``analyze``.
    scope : dict, optional
        Restricts the counted mechanisms and purviews, matching the ``scope``
        argument of ``analyze`` and scoped campaigns; it affects only the
        distinction axis. Keys: ``"mechanisms"``,
        ``"cause_purviews"`` and ``"effect_purviews"``, each a mapping with
        any of ``"explicit"`` (a list of unit lists, which cannot combine
        with the other keys), ``"min_order"``, ``"max_order"``,
        ``"containing"`` (units every admitted set contains) and
        ``"within"`` (units every admitted set lies within); and
        ``"max_purview_order_by_mechanism_order"``, a list of
        ``[mechanism order, max purview order]`` pairs applied to both
        purview directions. Units may be labels or indices. An unknown key
        raises an error. Example: ``{"mechanisms": {"max_order": 2,
        "containing": ["A"]}, "cause_purviews": {"within": ["A", "B"]}}``.
    mip_search : str, optional
        As in ``analyze`` (``"EXACT"`` or ``"UPPER_BOUND"``).
    congruent : bool, optional
        Pass ``False`` with ``compute="distinctions"`` to estimate the
        unfiltered distinctions. The default includes the system-level
        specified-state search under IIT 4.0.

    Returns
    -------
    dict
        A ``card`` (human-readable text), an ``estimate`` mapping with the
        counts, and ``estimated_cpu_seconds`` with a note on what it covers:
        the distinction axis only, so a ``"sia"`` estimate has no seconds and
        a ``"full"`` estimate leaves the system-partition axis out.
        ``capped=true`` marks counts
        that are lower bounds: the count stops at a fixed work budget,
        which it reaches within seconds.
    """
    compute_arg = _compute_arg(compute)
    substrate = _get_substrate(handle)
    formalism = presets.canonical(formalism)
    overrides: dict[str, Any] = (
        dict(presets.by_name[formalism]) if formalism is not None else {}
    )
    if mip_search is not None:
        overrides["mip_search"] = mip_search
    with pyphi.config.override(**overrides):
        estimate = estimate_analysis(
            substrate,
            subset=_subset_indices(substrate, subset),
            compute=compute_arg,
            congruent=congruent,
            scope=_scope_from_json(scope, substrate),
        )
    units = estimate.distinction_units
    return {
        "card": str(estimate),
        # The tool's own spelling of the full analysis, as its argument takes it.
        "estimate": {**asdict(estimate), "compute": estimate.compute or "full"},
        "estimated_cpu_seconds": (None if units is None else runtime_seconds(units)),
        "total_estimated_cpu_seconds": estimate.estimated_seconds,
        "estimated_cpu_seconds_covers": (
            "the distinction axis only (mechanisms, purviews, mechanism "
            "partitions); the system-partition axis is not calibrated to "
            "seconds and is excluded, so a 'sia' estimate has no seconds and "
            "a 'full' estimate leaves that axis out. The conversion to "
            "seconds is calibrated on campaign shards over 16- and 21-unit "
            "substrates; analyze on a system of a few units can finish far "
            "sooner, so this is a figure for planning a campaign, not the "
            "running time of analyze"
        ),
    }


def _scope_from_json(scope: dict[str, Any] | None, substrate: Any) -> Any:
    """Build a resolved CESScope from the tools' JSON scope shape.

    The keys are the fields of :class:`~pyphi.scope.CESScope`, and each
    axis's keys are the fields of :class:`~pyphi.scope.AxisScope`;
    ``estimate_cost`` documents the shape. Units may be labels or indices.

    Raises
    ------
    ValueError
        If a key, at either level, is not one of those fields.
    """
    if scope is None:
        return None
    from pyphi.scope import CESScope
    from pyphi.scope import resolve_scope

    built = CESScope.from_dict(scope)
    return (
        None if built.is_unconstrained else resolve_scope(built, substrate.node_labels)
    )


def _campaign_directory(directory: str, existing: bool = False) -> str:
    """Check a campaign tool's ``directory`` and return it with ``~`` expanded.

    Parameters
    ----------
    directory : str
        The path as the caller gave it.
    existing : bool
        Whether the tool reads a campaign that must already be there.

    Raises
    ------
    ValueError
        If the path is relative. The server's working directory is wherever
        its client started it, so a relative path lands somewhere the caller
        did not choose.
    FileNotFoundError
        If ``existing`` is set and the directory holds no campaign.
    """
    path = Path(directory).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"directory must be an absolute path, but got {directory!r}. A "
            "relative path would be resolved against the server's working "
            f"directory ({Path.cwd()}), which is rarely the one meant."
        )
    if existing and not (path / "manifest.json").is_file():
        raise FileNotFoundError(
            f"no campaign found in {path}; create one with prepare_campaign "
            "or prepare_ces_campaign"
        )
    return str(path)


@mcp.tool()
def prepare_ces_campaign(
    handle: str,
    state: list[int],
    directory: str,
    units_per_job: float | None = None,
    subset: list[UnitIndex | str] | None = None,
    scope: dict[str, Any] | None = None,
    formalism: str | None = None,
    sia_ref: str | None = None,
    ordering: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Materialize one system's scoped CES analysis as an HTCondor campaign.

    Plans shards for the scoped distinction computation (and the system
    irreducibility analysis, unless ``sia_ref`` supplies a precomputed
    one), descending mechanism → purview-range → partition-stride to meet
    the per-job budget. Each shard requests memory sized to its largest
    purview repertoire. Submit the directory with ``condor_submit
    pyphi.sub``; monitor with ``campaign_status``; reassemble with
    ``collect_campaign``. See the ``campaigns`` reference topic. Sweeps
    over many states or substrates under one scope are a library-level
    feature of ``pyphi.campaign.prepare_ces``.

    Parameters
    ----------
    handle : str
        A substrate handle from ``load_example`` or ``build_substrate``.
    state : list of int
        The system state.
    directory : str
        Target campaign directory, as an absolute path; must not already
        exist.
    units_per_job : float, optional
        Target work units per shard. Omitted, the structure is one task and,
        under IIT 4.0, the system analysis another.
    subset : list of int or str, optional
        The candidate system, as in ``analyze``; the whole substrate when
        omitted.
    scope : dict, optional
        The feasibility surface: per-axis constraint objects as documented
        on ``estimate_cost``.
    formalism : str, optional
        As in ``analyze``.
    sia_ref : str, optional
        A result handle holding a precomputed system irreducibility
        analysis; suppresses SIA shards.
    ordering : str, optional
        ``"bottleneck_first"`` tries mechanism partitions that sever the
        fewest present connections first. Under IIT 4.0, reordered
        strides run in full to preserve the original stopping point.
    limit : int, optional
        Work budget for the planning walk; raise it for large scoped
        systems whose walk exceeds the default.

    Returns
    -------
    dict
        A ``card`` and a ``status`` mapping with the task ledger.
    """
    from pyphi import campaign

    substrate = _get_substrate(handle)
    kwargs: dict[str, Any] = {}
    if limit is not None:
        kwargs["limit"] = limit
    indices = _subset_indices(substrate, subset)
    camp = campaign.prepare_ces(
        substrate,
        states=tuple(state),
        subsets="full" if indices is None else [indices],
        scope=_scope_from_json(scope, substrate),
        directory=_campaign_directory(directory),
        units_per_job=units_per_job,
        formalisms=formalism,
        sia=None if sia_ref is None else _get_result(sia_ref),
        ordering=ordering,
        **kwargs,
    )
    st = camp.status()
    return {"card": str(st), "status": asdict(st)}


@mcp.tool()
def prepare_campaign(
    handles: list[str],
    directory: str,
    states: Any = "all",
    subsets: Any = "full",
    formalisms: list[str] | None = None,
    compute: str = "sia",
    jobs: int | None = None,
    units_per_job: float | None = None,
) -> dict[str, Any]:
    """Materialize a sweep as an HTCondor campaign directory.

    Enumerates the sweep cells over the given substrate handles, packs them
    into cost-balanced condor tasks, and writes a self-contained campaign
    directory (task files, substrates, submit file). The user submits it
    with ``condor_submit pyphi.sub``; monitor with ``campaign_status`` and
    reassemble results with ``collect_campaign``. See the ``campaigns``
    reference topic for the workflow.

    Parameters
    ----------
    handles : list of str
        Substrate handles from ``load_example`` or ``build_substrate``; the
        handle strings become the substrate labels in the result.
    directory : str
        Target campaign directory, as an absolute path; must not already
        exist.
    states, subsets, formalisms
        Sweep axes: ``"all"`` / ``"full"``, one state or subset as a flat
        list, or a list of them.
    compute : str
        ``"sia"`` (default), ``"full"``, ``"ces"`` or ``"distinctions"``,
        as in ``analyze``.
    jobs : int, optional
        Pack into exactly this many cost-balanced tasks.
    units_per_job : float, optional
        Target work units per task (mutually exclusive with ``jobs``).

    Returns
    -------
    dict
        A ``card`` (human-readable summary) and a ``status`` mapping with
        the task ledger.
    """
    from pyphi import campaign

    substrates = {handle: _get_substrate(handle) for handle in handles}
    camp = campaign.prepare(
        substrates,
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        compute=_compute_arg(compute),
        directory=_campaign_directory(directory),
        jobs=jobs,
        units_per_job=units_per_job,
    )
    st = camp.status()
    return {"card": str(st), "status": asdict(st)}


@mcp.tool()
def campaign_status(directory: str, sync: bool = False) -> dict[str, Any]:
    """Report a campaign's task ledger (read-only by default).

    Classifies every task from the campaign directory's output files — done,
    failed, pending, and unsynced incoming transfers. Pass ``sync=true`` to
    promote completed incoming transfers into ``outputs/`` and atomically
    rewrite ``remaining.txt`` for resubmission.

    Parameters
    ----------
    directory : str
        A campaign directory written by ``prepare_campaign`` or
        ``prepare_ces_campaign``, as an absolute path.
    sync : bool, optional
        When true, promote incoming transfers and refresh ``remaining.txt``
        before reporting status (default: false, strictly read-only).

    Returns
    -------
    dict
        A ``card`` and a ``status`` mapping with the task ledger.
    """
    from pyphi import campaign

    path = _campaign_directory(directory, existing=True)
    result = campaign.sync(path) if sync else campaign.status(path)
    return {"card": str(result), "status": asdict(result)}


@mcp.tool()
def campaign_errors(directory: str) -> dict[str, Any]:
    """Return structured failure records and tracebacks for a campaign's failed tasks.

    Parameters
    ----------
    directory : str
        A campaign directory as an absolute path.

    Returns
    -------
    dict
        ``n_errors`` and a list of ``errors`` (each with ``task_id``,
        ``entry_index``, ``kind``, ``summary``, and ``traceback``).
    """
    from pyphi import campaign

    path = _campaign_directory(directory, existing=True)
    errs = campaign.errors(path)
    return {
        "n_errors": len(errs),
        "errors": [{**asdict(err), "summary": err.summary_line} for err in errs],
    }


@mcp.tool()
def campaign_metrics(directory: str) -> dict[str, Any]:
    """Return per-task execution metrics and empirical calibration for a campaign.

    Parameters
    ----------
    directory : str
        A campaign directory as an absolute path.

    Returns
    -------
    dict
        ``n_outputs``, per-task ``tasks`` records (wall/CPU time, work units,
        memory, cache counts), and empirical ``calibration`` when completed
        tasks with positive work units exist.
    """
    from pyphi import campaign

    path = _campaign_directory(directory, existing=True)
    camp = campaign.open(path)
    df = camp.metrics()
    try:
        cal = asdict(camp.calibrate())
    except ValueError:
        cal = None
    return {
        "n_outputs": len(df),
        "tasks": df.to_dict(orient="records"),
        "calibration": cal,
    }


@mcp.tool()
def collect_campaign(directory: str, partial: bool = False) -> dict[str, Any]:
    """Reassemble a campaign's outputs into a sweep or structure result.

    Returns the identical result a local run over the same axes would
    produce, registered as a result handle for ``inspect``.

    Parameters
    ----------
    directory : str
        A campaign directory whose tasks have been executed, as an absolute
        path.
    partial : bool
        Return the result built from completed tasks even when some are
        missing or failed (default: raise with a per-task summary).

    Returns
    -------
    dict
        The ``result_ref`` handle plus campaign-kind summary fields
        (``rows``/``skipped`` for sweeps, ``type``/``summary``/``scope_report``
        for single-cell CES campaigns, ``scope_reports`` for multi-cell CES
        campaigns, or ``items`` for map campaigns).
    """
    from pyphi import campaign
    from pyphi.sweeps import SweepResult

    directory = _campaign_directory(directory, existing=True)
    camp = campaign.open(directory)
    if camp.kind == "ces" and camp.n_cells == 1:
        result = camp.collect_one(partial=partial)
    else:
        result = camp.collect(partial=partial)
    # A campaign's outputs change as its tasks finish, so a repeated call
    # collects again and is given a new ref.
    summary = (
        None if isinstance(result, (SweepResult, list)) else _result_summary(result)
    )
    ref = _register_result(
        result,
        _call_text("collect_campaign", directory=directory, partial=partial or None),
        summary=summary,
    )
    if isinstance(result, SweepResult):
        payload: dict[str, Any] = {
            "result_ref": ref,
            "rows": len(result.df),
            "skipped": len(result.skipped),
        }
        if camp.kind == "ces":
            payload["scope_reports"] = {
                str(cell): asdict(report)
                for cell, report in camp.scope_reports().items()
            }
        return payload
    if isinstance(result, list):
        return {
            "result_ref": ref,
            "type": "list",
            "items": len(result),
        }
    return {
        "result_ref": ref,
        "type": type(result).__name__,
        "summary": summary,
        "scope_report": asdict(camp.scope_report()),
    }


@mcp.tool()
def configure_parallel(
    enable: bool | None = None,
    levels: list[str] | None = None,
    workers: int | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Read or set the server's parallelization configuration.

    Settings persist for the life of the server process; a per-call
    ``analyze(parallel=...)`` argument takes precedence for that call. With no
    arguments, reports the current state without changing anything.

    Parameters
    ----------
    enable : bool, optional
        ``true`` opens the global switch and enables ``levels`` (or PyPhi's
        default levels — ``"partitions"``, ``"purviews"``, ``"distinctions"``,
        ``"complexes"``, ``"macro_systems"`` — when ``levels`` is omitted),
        switching every other level off. ``false`` closes the global switch,
        which disables all parallelism regardless of the per-level flags.
    levels : list of str, optional
        The levels to switch on: ``"partitions"``, ``"purviews"``,
        ``"distinctions"``, ``"complexes"``, ``"mechanism_partitions"``,
        ``"relations"``, ``"macro_systems"``. Implies ``enable=true``. Read
        ``get_iit_reference("parallelization")`` for which levels pay off for
        which workloads.
    workers : int, optional
        Worker-process count (-1 = all cores). On its own, changes only the
        worker count.
    reset : bool
        Restore every parallelization option to PyPhi's defaults (global switch
        off, recommended levels ready), ignoring the other arguments.

    Returns
    -------
    dict
        The resulting configuration: the global gate, worker count, backend,
        and each level's flag and sequential threshold.
    """
    from pyphi.conf._helpers import DEFAULT_PARALLEL_LEVELS

    if reset:
        defaults = InfrastructureConfig()
        pyphi.config.parallel = defaults.parallel
        pyphi.config.parallel_workers = defaults.parallel_workers
        pyphi.config.parallel_backend = defaults.parallel_backend
        for option in PARALLEL_LEVELS.values():
            setattr(pyphi.config, option, dict(getattr(defaults, option)))
    else:
        spec: bool | list[str] | None
        if enable is False:
            spec = False
        elif levels is not None:
            spec = levels
        else:
            spec = enable
        overrides = _parallel_overrides(
            spec, workers, default_levels=DEFAULT_PARALLEL_LEVELS
        )
        before = pyphi.config.snapshot()
        try:
            for option, value in overrides.items():
                setattr(pyphi.config, option, value)
        except Exception:
            pyphi.config.install_snapshot(before)  # all of the change or none
            raise
    return _parallel_state()


#: Paths ``inspect`` lists for a result, where the result has them.
_INSPECT_PATHS = (
    "sia",
    "sia.cause",
    "sia.effect",
    "sia.partition",
    "ces",
    "ces.relations",
    "cause",
    "effect",
    "partition",
    "relations",
)

#: Sequences ``inspect`` lists with their lengths, to be indexed as ``path[i]``.
_INSPECT_SEQUENCES = ("ces.distinctions", "distinctions", "results")

#: The ``repr`` and the serialization in an ``inspect`` reply are each held
#: to this many characters.
_INSPECT_MAX_CHARS = 50_000

#: One dot-separated step of an ``inspect`` path: an attribute name, integer
#: indices in brackets, or both.
_PATH_STEP = re.compile(r"(?P<name>[a-z][a-z0-9_]*)?(?P<indices>(?:\[-?[0-9]+\])*)")

_PATH_GRAMMAR = (
    "A path is attribute names joined by dots, each optionally followed by "
    "integer indices in brackets, for example 'sia', 'ces.distinctions[0]' "
    "or 'ces.distinctions[0].cause'. A name starts with a lowercase letter "
    "and holds only lowercase letters, digits and underscores."
)


class _PathError(ValueError):
    """An ``inspect`` path that cannot be read or does not lead anywhere."""


def _parse_path(path: str) -> list[tuple[str | None, tuple[int, ...]]]:
    """Split an ``inspect`` path into steps of a name and its indices.

    Only the first step may consist of indices alone, which index the result
    itself.

    Raises
    ------
    _PathError
        If the path does not follow the grammar. Names that begin with an
        underscore do not, so no path reaches a private or special attribute.
    """
    steps = []
    for position, step in enumerate(path.split(".")):
        match = _PATH_STEP.fullmatch(step)
        if not step or match is None or (match["name"] is None and position > 0):
            raise _PathError(f"cannot read the path {path!r}. {_PATH_GRAMMAR}")
        indices = tuple(int(i) for i in re.findall(r"-?[0-9]+", match["indices"]))
        steps.append((match["name"], indices))
    return steps


@mcp.tool()
def inspect(result_ref: str, path: str = "") -> dict[str, Any]:
    """Inspect a stored result, or one part of it.

    Parameters
    ----------
    result_ref : str
        A ``result_ref`` returned by ``analyze``.
    path : str
        Which part to inspect. Empty (the default) returns the result's
        summary and the paths that can be inspected. Otherwise a dotted,
        optionally indexed path into the result, e.g. ``"sia"``, ``"ces"``,
        ``"ces.distinctions[0]"``, ``"ces.distinctions[0].cause"``,
        ``"ces.relations"``. A path reads data attributes and indexes
        sequences by position; it cannot name a method, or an attribute
        whose name begins with an underscore.

    Returns
    -------
    dict
        With no path: the result's type, compact repr and ``summary`` (as
        ``analyze`` returns it), the inspectable ``paths``, and ``indexed``,
        mapping each sequence's path to its length (inspect
        ``"<path>[i]"``; an empty path is the result itself). With a path:
        the compact repr of the selected object and, when it supports it,
        its serialization, unless that is longer than 50,000 characters. A
        repr longer than 50,000 characters is cut there, with
        ``repr_truncated`` true. Relation aggregates (counts, Σφ_r) come
        from PyPhi's analytical path, which does not enumerate every
        relation.
    """
    entry = _results.entry(result_ref)
    result = entry.value
    obj = _resolve_path(result, path) if path else result
    out: dict[str, Any] = {"path": path or "(root)", "type": type(obj).__name__}
    notes = []
    compact = getattr(obj, "_compact_repr", None)
    text = str(compact()) if callable(compact) else repr(obj)
    if len(text) > _INSPECT_MAX_CHARS:
        out["repr"] = text[:_INSPECT_MAX_CHARS]
        out["repr_truncated"] = True
        notes.append(
            f"The repr is {len(text):,} characters; the first "
            f"{_INSPECT_MAX_CHARS:,} are returned. Inspect a narrower path."
        )
    else:
        out["repr"] = text
    if not path:
        out["summary"] = entry.info.get("summary") or _result_summary(result)
        out["paths"], out["indexed"] = _inspectable(result)
        if notes:
            out["note"] = " ".join(notes)
        return out
    try:
        serialized = serialize.dumps(obj).decode("utf-8")
    except TypeError:
        out["serialized"] = None
        notes.append("This object has no full serialization; see 'repr'.")
    else:
        if len(serialized) > _INSPECT_MAX_CHARS:
            out["serialized"] = None
            notes.append(
                f"The serialization is {len(serialized):,} characters, too "
                "large to return. Inspect a narrower path, or call analyze "
                "with detail='full' for the whole result."
            )
        else:
            out["serialized"] = serialized
    if notes:
        out["note"] = " ".join(notes)
    return out


def _inspectable(result: Any) -> tuple[list[str], dict[str, int]]:
    """The paths of ``result`` that ``inspect`` can read, and its sequences
    with their lengths."""

    def resolves(path: str) -> bool:
        try:
            return _resolve_path(result, path) is not None
        except _PathError:
            return False

    paths = [path for path in _INSPECT_PATHS if resolves(path)]
    indexed = {
        path: len(_resolve_path(result, path))
        for path in _INSPECT_SEQUENCES
        if resolves(path)
    }
    if isinstance(result, Distinctions):
        indexed[""] = len(result)
    return paths, indexed


def _resolve_path(obj: Any, path: str) -> Any:
    """Follow a dotted, optionally indexed path into a result object.

    Each step reads one data attribute or indexes by position. Nothing is
    called: a step that names a method, a class or a module is refused.

    Raises
    ------
    _PathError
        If the path does not follow the grammar, names an attribute the
        object lacks, names something callable, or indexes out of range or
        into something that is not a sequence.
    """
    where = ""
    for name, indices in _parse_path(path):
        if name is not None:
            here = f"{where}.{name}" if where else name
            holder = f"{where!r} (a {type(obj).__name__})" if where else "the result"
            try:
                value = getattr(obj, name)
            except AttributeError as error:
                if hasattr(type(obj), name):
                    # The attribute exists and declined to give a value.
                    raise _PathError(f"cannot read {here!r}: {error}") from None
                public = [n for n in dir(obj) if n[:1].islower()]
                close = difflib.get_close_matches(name, public, n=3)
                hint = f" Did you mean {' or '.join(map(repr, close))}?" if close else ""
                raise _PathError(
                    f"{holder} has no attribute {name!r}.{hint} Call inspect "
                    "with an empty path to list what can be inspected."
                ) from None
            if callable(value) or isinstance(value, types.ModuleType):
                raise _PathError(
                    f"{here!r} is a method or another callable, not data. "
                    "inspect reads attributes and indexes sequences; it does "
                    "not call anything."
                )
            obj, where = value, here
        for index in indices:
            shown = f"{where!r}" if where else "the result"
            try:
                value = obj[index]
            except IndexError:
                raise _PathError(
                    f"index {index} is out of range; {shown} has {len(obj)} items"
                ) from None
            except (TypeError, KeyError):
                raise _PathError(
                    f"{shown} is a {type(obj).__name__}, which cannot be "
                    "indexed by position"
                ) from None
            obj, where = value, f"{where}[{index}]"
    return obj


# The visualizations PyPhi already provides, and what each one needs.
_PLOT_KINDS = {
    "ces": "the cause-effect structure (Φ-structure) — needs a result_ref",
    "repertoires": "the cause and effect repertoires — needs a result_ref",
    "sweep": "a collected campaign sweep — needs a result_ref from collect_campaign",
    "connectivity": "the substrate's causal connectivity graph — needs a handle",
    "tpm": "the state-by-state transition probability matrix — needs a handle",
}

# The views plot_ces offers; keep in sync with pyphi.visualize.plot_ces.
_CES_VIEWS = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")


def _get_result(result_ref: str) -> Any:
    return _results.entry(result_ref).value


def _check_tpm_plot_size(substrate: Any) -> None:
    """Raise unless the substrate's state-by-state TPM is small enough to draw."""
    sizes = tuple(int(k) for k in substrate.factored_tpm.alphabet_sizes)
    num_states = math.prod(sizes)
    if num_states > TPM_PLOT_MAX_STATES:
        raise ValueError(
            f"The state-by-state TPM of this {len(sizes)}-unit substrate has "
            f"{num_states:,} states and {num_states**2:,} cells, more than "
            f"the {TPM_PLOT_MAX_STATES:,} states plot(kind='tpm') draws; an "
            "image that large is not readable, and the matrix may not fit in "
            "memory. Use describe_substrate for the connectivity, or build "
            "the matrix for a smaller substrate."
        )


def _state_by_state(substrate: Any) -> Any:
    """Return a substrate's 2-D state-by-state transition probability matrix.

    Valid for any per-unit alphabet: the (current, next) entry is the product
    over units of each unit's next-state probability given the current joint
    state, with states enumerated in little-endian mixed-radix order
    (``pyphi.utils.all_states``). The matrix is built by
    :func:`pyphi.visualize.connectivity.state_by_state`, which needs the
    ``visualize`` extra.

    Raises
    ------
    ValueError
        If the substrate has more than ``TPM_PLOT_MAX_STATES`` states.
    """
    from pyphi.visualize.connectivity import state_by_state

    _check_tpm_plot_size(substrate)
    return state_by_state(substrate, max_states=TPM_PLOT_MAX_STATES)


def _require_agg_pyplot() -> Any:
    """Import Matplotlib with the headless Agg backend for static figures."""
    import matplotlib

    from pyphi.visualize._deps import require_matplotlib

    matplotlib.use("Agg", force=True)
    return require_matplotlib()


@mcp.tool()
def plot(
    target: str,
    kind: str = "ces",
    view: str = "lattice",
    max_relations: int | None = None,
) -> Any:
    """Render one of PyPhi's built-in visualizations.

    Requires the ``visualize`` extra (``pip install pyphi[visualize]``). Each
    figure is written to a temporary file, in a folder that belongs to this
    server process and is removed when the server exits. Interactive plots
    (``"ces"`` and ``"sweep"``) are returned as the path to an HTML file to
    open in a browser (they cannot be shown inline); the file loads
    ``plotly.min.js`` from the same folder, so keeping a plot means copying
    both. Static figures are returned as a PNG path and an inline preview.

    Parameters
    ----------
    target : str
        A ``result_ref`` from ``analyze`` for ``"ces"`` and ``"repertoires"``,
        a ``result_ref`` from ``collect_campaign`` for ``"sweep"``, or a
        substrate handle for ``"connectivity"`` and ``"tpm"``.
    kind : str
        ``"ces"`` — the cause-effect structure (Φ-structure), interactive;
        needs a result from ``compute="full"`` or ``"ces"``.
        ``"repertoires"`` — the forward repertoires of the system,
        unpartitioned and partitioned, drawn under the configuration the
        result was computed with; needs a ``compute="full"`` result of an
        IIT 4.0 formalism (IIT 3.0 has no such comparison).
        ``"sweep"`` — a collected sweep result (bar, line, or heatmap),
        interactive; needs a ``SweepResult`` from ``collect_campaign``.
        ``"connectivity"`` — the substrate's causal connectivity graph.
        ``"tpm"`` — the state-by-state transition probability matrix, for a
        substrate of at most 4,096 states (12 binary units).
    view : str
        For ``kind="ces"`` only, which of the five views to draw: ``"lattice"``
        (default, the inclusion Hasse diagram), ``"hypergraph"`` (the 3-D cause
        and effect purviews with relation faces), ``"scatter"``, ``"matrix"``,
        or ``"spectrum"``. (``"barycentric"`` is a *layout*, not a view.)
    max_relations : int, optional
        For ``kind="ces"`` only, draw just the strongest this-many relations by
        φ_r in the ``"hypergraph"`` view, whose title then says how many of
        the relations it shows. When the structure's relations are computed
        analytically (``relation_computation="ANALYTICAL"``), whose relation
        set cannot be enumerated, ``None`` draws the strongest 1000. With
        enumerable (``"CONCRETE"``) relations, ``None`` draws every relation.
        The other four views show totals over every relation whatever the
        limit. For the full direct-Python surface see
        ``get_iit_reference("visualization")``.

    Returns
    -------
    For ``"ces"`` and ``"sweep"``, a message with the path to the interactive
    HTML file. For static figures, a message with the PNG path plus an inline
    preview.
    """
    from pyphi.exceptions import MissingOptionalDependenciesError

    if kind != "ces" and (view != "lattice" or max_relations is not None):
        raise ValueError("view and max_relations apply only to kind='ces'.")

    if kind not in _PLOT_KINDS:
        kinds = ", ".join(_PLOT_KINDS)
        raise ValueError(f"Unknown plot kind {kind!r}; use one of: {kinds}.")

    if kind == "ces" and view not in _CES_VIEWS:
        views = ", ".join(_CES_VIEWS)
        raise ValueError(f"Unknown view {view!r}; use one of: {views}.")

    try:
        from pyphi import visualize

        plt = None
        if kind == "ces":
            result = _get_result(target)
            ces = getattr(result, "ces", result)
            if not isinstance(ces, CauseEffectStructure):
                raise ValueError(
                    f"kind='ces' needs a cause-effect structure, but {target} is a "
                    f"{type(result).__name__}; rerun analyze with compute='full' "
                    "or compute='ces'."
                )
            fig = visualize.plot_ces(ces, view=view, max_relations=max_relations)
        elif kind == "sweep":
            from pyphi.sweeps import SweepResult

            result = _get_result(target)
            if not isinstance(result, SweepResult):
                raise ValueError(
                    f"kind='sweep' needs a SweepResult, but {target} is a "
                    f"{type(result).__name__}; collect a multi-cell campaign first."
                )
            fig = visualize.plot_sweep(result)
        elif kind == "repertoires":
            result = _get_result(target)
            if not isinstance(result, pyphi.Analysis):
                raise ValueError(
                    f"kind='repertoires' needs a full analysis, but {target} is a "
                    f"{type(result).__name__}; rerun analyze with compute='full'."
                )
            plt = _require_agg_pyplot()
            fig = _plot_repertoires(result, target)
        elif kind == "connectivity":
            substrate = _get_substrate(target)
            plt = _require_agg_pyplot()
            fig, _ = visualize.plot_graph(substrate.to_networkx(), ax=plt.figure().gca())
        elif kind == "tpm":
            substrate = _get_substrate(target)
            _check_tpm_plot_size(substrate)
            plt = _require_agg_pyplot()
            fig = visualize.plot_tpm(substrate, max_states=TPM_PLOT_MAX_STATES)[0]
        else:  # pragma: no cover — checked above
            raise AssertionError(f"unhandled plot kind {kind!r}")
    except (ImportError, MissingOptionalDependenciesError) as error:
        return (
            "Visualization requires the optional dependency. Install it with "
            f"'pip install pyphi[visualize]'. ({error})"
        )

    return _render_figure(fig, kind, plt)


def _plot_repertoires(result: pyphi.Analysis, target: str) -> Any:
    """Draw a full analysis's repertoire comparison under its own configuration.

    The partition in a result is the one found under the formalism that
    computed it, so the repertoires are evaluated under that same
    configuration, not the one in force when the plot is requested.

    Raises
    ------
    ValueError
        If the result was computed under a formalism with no forward
        repertoires to compare (IIT 3.0).
    """
    if result.formalism == "IIT_3_0":
        raise ValueError(
            "kind='repertoires' compares the forward repertoires of IIT "
            "4.0 with and without the minimum information partition. "
            f"{target} was computed under {result.formalism}, which has no such "
            "comparison, so there is nothing to draw. Run analyze under "
            "an IIT 4.0 formalism (leave formalism unset) to plot repertoires."
        )
    return result.system.plot(sia=result)[0]


#: Plot folders are named with this prefix, the server's process id, and a
#: random suffix.
_PLOT_DIRECTORY_PREFIX = "pyphi-mcp-"

#: How long after its last plot a folder left by a server that no longer runs
#: is removed by the next server to plot, in seconds.
_STALE_PLOT_SECONDS = 24 * 60 * 60

#: The plot folder of each process that has made one, by process id. A
#: worker process forked from the server inherits the server's entry and,
#: should it ever plot, makes a folder of its own.
_plot_directories: dict[int, Path] = {}


def _process_is_running(pid: int) -> bool:
    """Whether a process with this id exists.

    False on a platform where asking is not safe: only POSIX defines signal
    0 as a probe that delivers nothing.
    """
    if os.name != "posix":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _remove_stale_plot_directories(root: Path, now: float | None = None) -> list[Path]:
    """Remove the plot folders that servers which no longer run left in ``root``.

    A server removes its own folder when it exits, which a killed server
    does not get to do. A folder is removed here when it is a real directory
    with a plot-folder name, belongs to the current user, was last written
    more than a day ago, and names a process that no longer runs.

    Returns
    -------
    list of Path
        The folders removed.
    """
    now = time.time() if now is None else now
    name = re.compile(rf"{re.escape(_PLOT_DIRECTORY_PREFIX)}([0-9]+)-.+")
    removed = []
    for path in root.glob(f"{_PLOT_DIRECTORY_PREFIX}*"):
        match = name.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            continue
        try:
            info = path.stat()
        except OSError:
            continue
        getuid = getattr(os, "getuid", None)
        if getuid is not None and info.st_uid != getuid():
            continue
        if now - info.st_mtime < _STALE_PLOT_SECONDS:
            continue
        if _process_is_running(int(match[1])):
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def _remove_plot_directory(path: Path, owner: int) -> None:
    """Remove a plot folder at exit, in the process that created it only: a
    worker process forked from the server must not remove the server's."""
    if os.getpid() == owner:
        shutil.rmtree(path, ignore_errors=True)


def _plot_directory() -> Path:
    """Return this server process's folder for plot files.

    The folder is created on first use, under the system's temporary
    directory and readable by the current user only, and removed when the
    process exits. Creating it also removes the folders that servers which
    no longer run left behind (see :func:`_remove_stale_plot_directories`).
    """
    pid = os.getpid()
    path = _plot_directories.get(pid)
    if path is None or not path.is_dir():
        root = Path(tempfile.gettempdir())
        if path is None:
            _remove_stale_plot_directories(root)
        path = Path(tempfile.mkdtemp(prefix=f"{_PLOT_DIRECTORY_PREFIX}{pid}-", dir=root))
        atexit.register(_remove_plot_directory, path, pid)
        _plot_directories[pid] = path
    return path


def _render_figure(fig: Any, kind: str, plt: Any = None) -> Any:
    """Write a plotly or matplotlib figure to disk and return it for the client.

    Interactive (plotly) figures are returned as an HTML path only, with no
    inline image. Static (matplotlib) figures are returned as an inline PNG.

    Notes
    -----
    An HTML figure refers to one copy of ``plotly.min.js`` in its folder,
    shared by every figure there, so a figure takes kilobytes on disk where
    a self-contained one takes several megabytes.
    """
    from mcp.server.fastmcp import Image

    out_dir = _plot_directory()
    stem = f"{kind}-{uuid.uuid4().hex[:8]}"

    if hasattr(fig, "write_html"):  # plotly: interactive, HTML only
        html_path = out_dir / f"{stem}.html"
        fig.write_html(str(html_path), include_plotlyjs="directory")
        detail = (
            "you rotate, zoom, and hover over its distinctions and relations"
            if kind == "ces"
            else "you can zoom, pan, and hover over its values"
        )
        return (
            f"The {kind} plot is interactive — {detail} — so it cannot be "
            "shown inline. "
            f"Open this file in a browser to explore it:\n{html_path}\n"
            "The file is temporary: it is removed when the PyPhi server "
            "exits. It loads plotly.min.js from the same folder, so to keep "
            "the plot, copy both files."
        )

    # matplotlib: a static PNG, previewed inline
    png_path = out_dir / f"{stem}.png"
    fig.savefig(str(png_path), dpi=120, bbox_inches="tight")
    data = png_path.read_bytes()
    if plt is not None:
        plt.close(fig)
    return [
        f"Plot written to {png_path} (a temporary file, removed when the "
        "PyPhi server exits).",
        Image(data=data, format="png"),
    ]


def _one_line(summary: dict[str, Any] | None) -> str:
    """A result's summary on one line, for ``list_results``."""
    if not summary:
        return ""
    parts = []
    if summary.get("formalism"):
        parts.append(str(summary["formalism"]))
    for key, symbol in (("system_phi", "φₛ"), ("big_phi", "Φ")):
        value = summary.get(key)
        if isinstance(value, float):
            parts.append(f"{symbol} = {value:.6g}")
        elif value is not None:
            parts.append(f"{symbol} = {value}")
    for key, singular, plural in (
        ("num_distinctions", "distinction", "distinctions"),
        ("num_distinctions_upper_bound", "distinction at most", "distinctions at most"),
        ("num_relations", "relation", "relations"),
    ):
        count = summary.get(key)
        if count is not None:
            parts.append(f"{count} {singular if count == 1 else plural}")
    return ", ".join(parts)


@mcp.tool()
def list_results() -> dict[str, Any]:
    """List the results and substrates the server holds.

    The server keeps the most recently used results and substrates, up to a
    limit of each, and drops the least recently used to make room. A dropped
    handle is not lost for good: asking for it gives the call that recreates
    it. Listing does not count as use.

    Returns
    -------
    dict
        ``results`` and ``substrates``, each most recently used first, with
        the handle, the tool call it came from, and a one-line description;
        and ``limits``, the most of each the server holds (set with the
        environment variables ``PYPHI_MCP_MAX_RESULTS`` and
        ``PYPHI_MCP_MAX_SUBSTRATES`` when the server starts).
    """
    return {
        "results": [
            {
                "result_ref": ref,
                "type": type(entry.value).__name__,
                "from": entry.origin,
                "summary": _one_line(entry.info.get("summary")),
            }
            for ref, entry in _results.items()
        ],
        "substrates": [
            {
                "handle": handle,
                "from": entry.origin,
                "num_nodes": entry.value.size,
                "node_labels": list(map(str, entry.value.node_labels)),
            }
            for handle, entry in _substrates.items()
        ],
        "limits": {"results": _results.limit, "substrates": _substrates.limit},
    }


@mcp.tool()
def forget(refs: list[str] | None = None, all_results: bool = False) -> dict[str, Any]:
    """Drop stored results or substrates to free memory.

    Parameters
    ----------
    refs : list of str, optional
        The handles to drop: ``result_ref`` values from ``analyze`` or
        ``collect_campaign``, or substrate handles.
    all_results : bool
        Drop every result. Substrates are kept unless ``refs`` names them.

    Returns
    -------
    dict
        ``forgotten``, the handles dropped; ``not_held``, the handles in
        ``refs`` that were not held; and ``remaining``, the result refs and
        substrate handles still held. A dropped handle can be recreated:
        asking for it gives the call that does so.
    """
    if not refs and not all_results:
        raise ValueError(
            "name the handles to drop in refs, or pass all_results=true to "
            "drop every result"
        )
    forgotten, not_held = [], []
    for ref in refs or []:
        registry = _substrates if ref in _substrates else _results
        (forgotten if registry.drop(ref, FORGOTTEN) else not_held).append(ref)
    if all_results:
        for ref in reversed(_results.handles()):
            _results.drop(ref, FORGOTTEN)
            forgotten.append(ref)
    return {
        "forgotten": forgotten,
        "not_held": not_held,
        "remaining": {
            "results": _results.handles(),
            "substrates": _substrates.handles(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """The ``pyphi-mcp`` entry point.

    With no subcommand, runs the server over stdio. ``install`` and
    ``uninstall`` set the server up in a project instead; see
    :mod:`pyphi.mcp.install`.
    """
    from . import install as install_module

    args = install_module.build_parser().parse_args(argv)
    if args.command is None:
        mcp.run()
        return 0
    return install_module.run(args)


# Assemble the rest of the application. These modules receive ``mcp`` through
# ``register`` rather than importing it, so there is no import cycle.
from . import prompts as _prompts  # noqa: E402
from . import resources as _resources  # noqa: E402

_resources.register(mcp)
_prompts.register(mcp)


def _forbid_unknown_arguments(server: FastMCP) -> None:
    """Make every tool of ``server`` reject arguments it does not define.

    FastMCP's argument models ignore unknown keys, so a misspelt argument
    (``subsets`` for ``subset``, ``formalsim`` for ``formalism``) would
    silently run with its default. Forbidding extra keys turns that into a
    validation error that names the key, and the advertised input schemas say
    ``additionalProperties: false``.
    """
    # ponytail: FastMCP has no public switch for this; _tool_manager is the
    # only route to the argument models.
    for tool in server._tool_manager.list_tools():
        model = tool.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        tool.parameters = model.model_json_schema(by_alias=True)


_forbid_unknown_arguments(mcp)


if __name__ == "__main__":
    main()
