# pyright: strict
"""The PyPhi Model Context Protocol server.

Defines the FastMCP application, the tools that wrap PyPhi's public API, and the
``main`` entry point for the ``pyphi-mcp`` console script. Internal tool logic
lives in focused sibling modules (``_state``, ``_guard``, ``_summaries``,
``_inspect``, ``_plot``, ``_campaign``), while teaching resources and prompts
are registered from :mod:`pyphi.mcp.resources` and :mod:`pyphi.mcp.prompts`.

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
from dataclasses import asdict
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP

import pyphi
from pyphi import examples
from pyphi import serialize
from pyphi.conf._helpers import PARALLEL_LEVELS
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.cost import estimate_analysis
from pyphi.cost import runtime_seconds
from pyphi.formalism.iit4 import _escalation
from pyphi.formalism.iit4 import _system_mip

from . import _campaign
from . import _guard
from . import _inspect
from . import _plot
from . import content
from ._state import DEFAULT_MAX_RESULTS
from ._state import DEFAULT_MAX_SUBSTRATES
from ._state import MAX_RESULTS_VARIABLE
from ._state import MAX_SUBSTRATES_VARIABLE
from ._state import StateValue
from ._state import UnitIndex
from ._state import call_text as _call_text
from ._state import coerce_state as _coerce_state
from ._state import compute_arg as _compute_arg
from ._state import formalism_overrides as _formalism_overrides
from ._state import generated_substrate_key as _generated_substrate_key
from ._state import get_result as _get_result
from ._state import get_substrate as _get_substrate
from ._state import parallel_overrides_for_tool as _parallel_overrides
from ._state import parallel_state as _parallel_state
from ._state import rectangular as _rectangular
from ._state import register_result as _register_result
from ._state import register_substrate as _register_substrate
from ._state import results as _results
from ._state import sparse_substrate_key as _sparse_substrate_key
from ._state import subset_indices as _subset_indices
from ._state import substrate_key as _substrate_key
from ._state import substrates as _substrates
from ._summaries import TPM_MAX_STATES
from ._summaries import TPM_PLOT_MAX_STATES
from ._summaries import diff_payload as _diff_payload
from ._summaries import diff_summary as _diff_summary
from ._summaries import explain_payload as _explain_payload
from ._summaries import one_line as _one_line
from ._summaries import result_summary as _result_summary
from ._summaries import substrate_summary as _substrate_summary
from .registry import FORGOTTEN

# Module-level guard and inspection knobs (kept here so tests can monkeypatch
# them on ``pyphi.mcp.server`` without coupling to internal helper modules).
_SIA_PARTITION_LIMIT = _guard.SIA_PARTITION_LIMIT
_SIA_DP_UNIT_LIMIT = _guard.SIA_DP_UNIT_LIMIT
_CES_SWEEP_LIMIT = _guard.CES_SWEEP_LIMIT
_CES_UPPER_BOUND_UNIT_LIMIT = _guard.CES_UPPER_BOUND_UNIT_LIMIT
_SPECIFIED_STATE_LIMIT = _guard.SPECIFIED_STATE_LIMIT
_GUARD_COUNT_BUDGET = _guard.GUARD_COUNT_BUDGET
_INSPECT_MAX_CHARS = _inspect.INSPECT_MAX_CHARS

# Plot folder state (kept here so test fixtures can isolate per-test dirs).
_plot_directories: dict[int, Path] = {}
_remove_plot_directory = _plot.remove_plot_directory
_remove_stale_plot_directories = _plot.remove_stale_plot_directories
_require_agg_pyplot = _plot.require_agg_pyplot
_state_by_state = _plot.state_by_state


def _refuse_if_large(estimate: Any, compute: str, n_units: int) -> None:
    """Delegate to :func:`_guard.refuse_if_large` using this module's limits."""
    _guard.refuse_if_large(
        estimate,
        compute,
        n_units,
        sia_partition_limit=_SIA_PARTITION_LIMIT,
        sia_dp_unit_limit=_SIA_DP_UNIT_LIMIT,
        ces_sweep_limit=_CES_SWEEP_LIMIT,
        ces_upper_bound_unit_limit=_CES_UPPER_BOUND_UNIT_LIMIT,
        specified_state_limit=_SPECIFIED_STATE_LIMIT,
    )


def _plot_directory() -> Path:
    """Return this server process's temporary folder for plot files."""
    return _plot.plot_directory(
        _plot_directories,
        cleanup_stale=_remove_stale_plot_directories,
        register_exit=atexit.register,
        on_exit=_remove_plot_directory,
    )


# The gotchas are loaded rather than linked. They are the list of mistakes that
# produce wrong results — reporting φₛ as Φ, reading a state as big-endian — and
# an instruction to go read them is skipped exactly when the task feels small
# enough not to need theory. The remaining topics stay behind
# ``get_iit_reference``; only this one has to be present before the first tool
# call. It costs roughly 1,900 tokens.
_INSTRUCTIONS = f"{content.load('primer')}\n\n{content.load('gotchas')}"

mcp = FastMCP("pyphi", instructions=_INSTRUCTIONS)


# --- Substrates -----------------------------------------------------------


@mcp.tool()
def list_examples() -> dict[str, str]:
    """List the built-in example substrates that ``load_example`` can load.

    Returns a mapping from each example's name to a description: the first
    paragraph of its documentation, on one line. These are the standard
    substrates from the IIT literature (XOR, the basic 3-unit logic-gate
    system, the IIT 4.0 paper figures, and more).
    """
    return {
        name: info.description for name, info in examples.catalog("substrate").items()
    }


def _current_example_name(name: str) -> str | None:
    """The name ``load_example`` knows an example by, for an earlier name of
    it or for the name of its function in ``pyphi.examples``; None if there
    is no such example."""
    resolved = examples.resolve_example_name(name, category="substrate")
    return resolved if resolved is not None and resolved != name else None


def _unknown_example(name: Any) -> str:
    """The message for an example name ``load_example`` does not know."""
    known = list(examples.catalog("substrate"))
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
    """The state an example is defined in, for ``load_example``'s reply."""
    info = examples.example_info(name, category="substrate")
    system = (
        examples.example_info(name, category="system").factory()
        if info.has_system
        else None
    )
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
    if tuple(system.unit_indices) != tuple(range(substrate.size)):
        out["subset"] = [str(substrate.unit_labels[i]) for i in system.unit_indices]
    out["state_note"] = f"The state of pyphi.examples.{name}_system(), in unit order" + (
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
        a summary of its units, connectivity, and TPM, and ``state``: the
        state the example is defined in, or null when the example defines
        none (``state_note`` says which; ``subset`` is present when the
        example's candidate system is not the whole substrate). Loading an
        example that is still held returns the same handle, with
        ``reused`` true.
    """
    try:
        info = examples.example_info(name, category="substrate")
    except KeyError:
        raise KeyError(_unknown_example(name)) from None
    key = ("example", name)
    handle = _substrates.find(key)
    reused = handle is not None
    if handle is None:
        handle = _register_substrate(
            info.factory(), _call_text("load_example", name=name), key
        )
    substrate = _get_substrate(handle)
    return {
        "handle": handle,
        "reused": reused,
        **_substrate_summary(substrate),
        **_example_state(name, substrate),
    }


@mcp.tool()
def build_substrate(
    tpm: list[Any],
    cm: list[Any] | None = None,
    unit_labels: list[str] | None = None,
    alphabet: list[int] | None = None,
) -> dict[str, Any]:
    """Build a substrate from a dense transition probability matrix.

    Parameters
    ----------
    tpm : list
        The transition probability matrix, as nested lists. For binary units,
        state-by-unit form (one row per system state, one column per unit,
        giving each unit's probability of turning on) is the usual input.
        States are ordered little-endian: the FIRST unit is the
        least-significant bit, so state (0, 0, 1) is row index 4 in a 3-unit
        system, not row 1. For multi-valued units, pass the joint array of
        shape ``(*alphabet, n_units, max_alphabet)``: entry
        ``[s_1, ..., s_n, i, k]`` is the probability that unit i is in state
        k at the next step given current state (s_1, ..., s_n), with zeros
        past a unit's own alphabet size.
    cm : list, optional
        The connectivity matrix (``cm[i][j] == 1`` means unit i is an input to
        unit j). If omitted, full connectivity is assumed — always correct, but
        slower. Extra connections are harmless. A matrix that omits a
        connection the TPM implies is an error: PyPhi checks the matrix
        against the TPM and raises, naming the missing connections. Omit it
        when unsure rather than guessing.
    unit_labels : list of str, optional
        Labels for the units; defaults to u0, u1, u2, ….
    alphabet : list of int, optional
        The number of states per unit, for multi-valued (k-ary) units, with
        ``tpm`` in the joint form above. Defaults to binary. Note that more
        states does not necessarily mean more Φ.

    Returns
    -------
    dict
        The substrate ``handle`` and a summary of its units and connectivity.
        Building a substrate that is still held, from the same arguments,
        returns the same handle, with ``reused`` true.
    """
    kwargs: dict[str, Any] = {}
    if cm is not None:
        _rectangular(cm, "connectivity matrix")
        kwargs["cm"] = np.asarray(cm)
    if unit_labels is not None:
        kwargs["unit_labels"] = unit_labels
    array = _rectangular(tpm, "TPM")
    key = _substrate_key(array, kwargs.get("cm"), unit_labels, alphabet)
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
    labels = ", ".join(map(str, substrate.unit_labels))
    origin = (
        "build_substrate, passing the same arguments again "
        f"({substrate.size} units: {labels})"
    )
    handle = _register_substrate(substrate, origin, key)
    return {"handle": handle, "reused": False, **_substrate_summary(substrate)}


@mcp.tool()
def build_sparse_substrate(
    factors: list[Any],
    parents: list[list[UnitIndex]],
    unit_labels: list[str] | None = None,
    alphabet: list[int] | None = None,
) -> dict[str, Any]:
    """Build a sparse factored substrate without materializing a dense 2^N TPM.

    Wraps :meth:`pyphi.Substrate.from_factors`. Use this for sparse systems of
    any size (including >12-unit and >63-unit rings, strips, and grids for
    ``mip_search="UPPER_BOUND"`` or scoped CES/distinctions analyses) as well
    as sparse multi-valued (k-ary) substrates.

    Parameters
    ----------
    factors : list
        One conditional probability table per unit. Factor ``i`` has shape
        ``(*parent_alphabets, k_i)``, where ``parent_alphabets`` matches
        ``parents[i]`` in order and the trailing axis is the probability
        distribution over unit ``i``'s next state.
    parents : list of list of int
        ``parents[i]`` lists the indices of unit ``i``'s input parents, in the
        same axis order as ``factors[i]``. Use ``[]`` for a unit with no inputs.
    unit_labels : list of str, optional
        Labels for the units; defaults to u0, u1, u2, ….
    alphabet : list of int, optional
        Number of states per unit (inferred from each factor's last axis when
        omitted).

    Returns
    -------
    dict
        The substrate ``handle``, ``reused`` flag, and substrate summary.
    """
    if not factors:
        raise ValueError("factors must contain at least one unit factor")
    if len(factors) != len(parents):
        raise ValueError(
            f"factors has {len(factors)} entries but parents has {len(parents)}; "
            "provide one parent list per unit"
        )
    factor_arrays = [
        _rectangular(factor, f"factor {i}") for i, factor in enumerate(factors)
    ]
    parent_tuples: list[tuple[int, ...]] = []
    for i, parent_list in enumerate(parents):
        cleaned: list[int] = []
        for idx in parent_list:
            if isinstance(idx, bool):
                raise ValueError(
                    f"parents[{i}] must hold integer unit indices, not booleans"
                )
            cleaned.append(int(idx))
        parent_tuples.append(tuple(cleaned))

    key = _sparse_substrate_key(factor_arrays, parent_tuples, unit_labels, alphabet)
    handle = _substrates.find(key)
    if handle is not None:
        return {
            "handle": handle,
            "reused": True,
            **_substrate_summary(_get_substrate(handle)),
        }
    substrate = pyphi.Substrate.from_factors(
        factor_arrays,
        parent_tuples,
        alphabet=alphabet,
        unit_labels=unit_labels,
    )
    labels = ", ".join(map(str, substrate.unit_labels))
    origin = (
        "build_sparse_substrate, passing the same arguments again "
        f"({substrate.size} units: {labels})"
    )
    handle = _register_substrate(substrate, origin, key)
    return {"handle": handle, "reused": False, **_substrate_summary(substrate)}


@mcp.tool()
def generate_substrate(
    unit_functions: str | list[str],
    weights: list[list[float]],
    unit_labels: list[str] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a substrate from built-in unit mechanisms and a weight matrix.

    Wraps :func:`pyphi.substrate_generator.build_substrate`. When ``weights``
    is sparse and the unit functions are local built-ins (such as ``"ising"``,
    ``"sigmoid"``, ``"or"``, ``"and"``, ``"xor"``, ``"majority"``,
    ``"naka_rushton"``), PyPhi constructs a compact sparse ``FactoredTPM``
    directly without allocating a dense 2^N TPM.

    Parameters
    ----------
    unit_functions : str or list of str
        Either one mechanism name applied to every unit or a list of one name
        per unit, chosen from ``pyphi.substrate_generator.UNIT_FUNCTIONS``
        (e.g. ``"ising"``, ``"sigmoid"``, ``"majority"``, ``"or"``, ``"and"``,
        ``"xor"``, ``"parity"``, ``"naka_rushton"``, ``"gaussian"``).
    weights : list of list of float
        Square ``N × N`` weight matrix (``weights[i][j]`` is the weight from
        unit ``i`` to unit ``j``; zero entries indicate no connection).
    unit_labels : list of str, optional
        Labels for the units; defaults to A, B, C, … (or u0, u1, … past 26).
    params : dict, optional
        Keyword parameters forwarded to the unit functions (e.g.
        ``{"temperature": 1.0, "field": 0.0}`` for ``"ising"``, or
        ``{"determinism": 5.0, "threshold": 0.0}`` for ``"sigmoid"``).

    Returns
    -------
    dict
        The substrate ``handle``, ``reused`` flag, and substrate summary.
    """
    from pyphi import substrate_generator as sg

    weight_array = _rectangular(weights, "weight matrix")
    if weight_array.ndim != 2 or weight_array.shape[0] != weight_array.shape[1]:
        raise ValueError(
            f"weights must be a square 2-D matrix, got shape {weight_array.shape}"
        )
    sg_mod: Any = sg
    names = [unit_functions] if isinstance(unit_functions, str) else list(unit_functions)
    unit_funcs: dict[str, Any] = sg_mod.UNIT_FUNCTIONS
    known = sorted(unit_funcs)
    for name in names:
        if name not in unit_funcs:
            close = difflib.get_close_matches(name, known, n=3)
            hint = f" Did you mean {' or '.join(map(repr, close))}?" if close else ""
            raise ValueError(
                f"Unknown unit function {name!r}.{hint} Available: {', '.join(known)}."
            )

    key = _generated_substrate_key(unit_functions, weight_array, unit_labels, params)
    handle = _substrates.find(key)
    if handle is not None:
        return {
            "handle": handle,
            "reused": True,
            **_substrate_summary(_get_substrate(handle)),
        }
    labels_arg = (
        pyphi.UnitLabels(unit_labels, range(weight_array.shape[0]))
        if unit_labels is not None
        else None
    )
    substrate = sg_mod.build_substrate(
        unit_functions,
        weight_array,
        unit_labels=labels_arg,
        **(params or {}),
    )
    labels = ", ".join(map(str, substrate.unit_labels))
    origin = (
        "generate_substrate, passing the same arguments again "
        f"({substrate.size} units: {labels})"
    )
    handle = _register_substrate(substrate, origin, key)
    return {"handle": handle, "reused": False, **_substrate_summary(substrate)}


@mcp.tool()
def describe_substrate(handle: str) -> dict[str, Any]:
    """Describe a substrate previously loaded or built.

    Parameters
    ----------
    handle : str
        A substrate handle from ``load_example``, ``build_substrate``,
        ``build_sparse_substrate``, or ``generate_substrate``.

    Returns
    -------
    dict
        The substrate's units, labels, connectivity, state count, its TPM
        as state-by-unit rows (omitted above ``TPM_MAX_STATES`` states), the
        installed PyPhi version, and a reminder of the little-endian
        state-index convention.
    """
    substrate = _get_substrate(handle)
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
        **_substrate_summary(substrate),
        "state_convention": (
            "States are little-endian: the first unit is the "
            "least-significant bit. A state is a tuple of unit states in unit "
            f"order, e.g. {example} means {reading}."
        ),
    }


# --- Analysis & cost estimation -------------------------------------------


@mcp.tool()
def analyze(
    handle: str,
    state: list[StateValue],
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
        A substrate handle from ``load_example``, ``build_substrate``,
        ``build_sparse_substrate``, or ``generate_substrate``.
    state : list of int
        The current state, one entry per unit, in unit order (little-endian).
    subset : list of int or str, optional
        The candidate system: unit indices or labels. Default analyzes the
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
        and a ``result_ref`` for ``inspect``, ``explain``, and ``diff_results``.
        Under IIT 4.0, a system with φₛ = 0 can still have structure.
        Check ``null_reason`` for structural reducibility or tied specified
        states. In the latter case, ``pre_specificity_phi`` gives the positive
        value before specificity. For a scored partition, inspect the loss on
        each side and ``requirement_binding`` when intrinsic information
        limits φₛ.

        ``reused`` is true when the same analysis (substrate, state, subset,
        ``compute``, ``scope`` and effective configuration) is still held:
        the call then returns the earlier ``result_ref`` without computing
        anything. When Σφ_r is too large for a float, the summary reports
        ``sum_phi_relations`` and ``big_phi`` as ``"inf"`` and adds
        ``log2_sum_phi_relations``.
    """
    if detail not in ("summary", "full"):
        raise ValueError(f"unknown detail: {detail!r}; expected 'summary' or 'full'")
    compute_arg = _compute_arg(compute)
    from pyphi.analysis import AnalysisRequest

    substrate = _get_substrate(handle)
    indices = _subset_indices(substrate, subset)
    canonical_formalism, formalism_overrides = _formalism_overrides(
        formalism, mip_search
    )
    resolved_scope = _guard.scope_from_json(scope, substrate)
    request = AnalysisRequest.resolve(
        compute_arg, scope=resolved_scope, congruent=congruent
    )
    congruent = request.congruent
    coerced_state = _coerce_state(state)

    # Parallelism never changes a result, so it is no part of what identifies
    # one; the effective formalism and numerics settings in force are.
    with pyphi.config.override(**formalism_overrides):
        key = (
            "analyze",
            handle,
            tuple(coerced_state),
            indices,
            compute,
            resolved_scope,
            congruent,
            pyphi.config.formalism,
            pyphi.config.numerics,
        )
        ref = _results.find(key)
        reused = ref is not None
        if ref is None:

            def check_composition() -> None:
                # Scope governs the requested output. The preceding state
                # selection always compares full candidate structures.
                if request.compute in (None, "ces") and resolved_scope is None:
                    return  # Already priced, with the same unrestricted sweep.
                full = estimate_analysis(
                    substrate, subset=indices, compute="ces", limit=_GUARD_COUNT_BUDGET
                )
                if resolved_scope is not None:
                    # The scoped sweep is independent of the full sweep.
                    full = replace(
                        full,
                        mechanism_partition_sweeps=(full.mechanism_partition_sweeps or 0)
                        + (estimate.mechanism_partition_sweeps or 0),
                        solver_distinction_units=(full.distinction_units or 0)
                        + (estimate.distinction_units or 0),
                    )
                try:
                    _refuse_if_large(full, "sia", full.n_units)
                except ValueError as exc:
                    raise ValueError(
                        f"A specified-state tie requires unrestricted Composition. {exc}"
                    ) from exc

            from pyphi import _work

            budget = None
            fallback_rows: int | None = None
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
                budget = _guard.runtime_budget(
                    estimate,
                    partition_limit=_SIA_PARTITION_LIMIT,
                    solver_limit=_SIA_DP_UNIT_LIMIT,
                )
                if estimate.system_solver == "dp":
                    fallback_rows = _SIA_PARTITION_LIMIT

            try:
                with (
                    pyphi.config.override(**_parallel_overrides(parallel, workers)),
                    _system_mip.fallback_limit(fallback_rows),
                    _work.using(budget),
                    _escalation.guard(None if confirm_large else check_composition),
                ):
                    result = pyphi.analyze(
                        substrate,
                        tuple(coerced_state),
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
                canonical_formalism or pyphi.config.formalism.iit.version,
                congruent=congruent,
            )
            summary["subset"] = None if subset is None else list(subset)
            if resolved_scope is not None:
                summary["scope"] = resolved_scope.summary()
            origin = _call_text(
                "analyze",
                handle=handle,
                state=coerced_state,
                subset=None if subset is None else list(subset),
                formalism=canonical_formalism,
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
        A substrate handle from ``load_example``, ``build_substrate``,
        ``build_sparse_substrate``, or ``generate_substrate``.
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
        ``capped=true`` marks counts that are lower bounds: the count stops
        at a fixed work budget, which it reaches within seconds.
    """
    compute_arg = _compute_arg(compute)
    substrate = _get_substrate(handle)
    _, overrides = _formalism_overrides(formalism, mip_search)
    with pyphi.config.override(**overrides):
        estimate = estimate_analysis(
            substrate,
            subset=_subset_indices(substrate, subset),
            compute=compute_arg,
            congruent=congruent,
            scope=_guard.scope_from_json(scope, substrate),
        )
    units = estimate.distinction_units
    return {
        "card": str(estimate),
        # The tool's own spelling of the full analysis, as its argument takes it.
        "estimate": {
            **asdict(estimate),
            "compute": estimate.compute or "full",
            "conditional_composition": estimate.conditional_composition,
            "system_partition_units": estimate.system_partition_units,
        },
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


# --- Inspection, explanation, and comparison ------------------------------


@mcp.tool()
def inspect(result_ref: str, path: str = "") -> dict[str, Any]:
    """Inspect a stored result, or one part of it.

    Parameters
    ----------
    result_ref : str
        A ``result_ref`` returned by ``analyze``, ``diff_results``, or
        ``collect_campaign``.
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
    return _inspect.inspect_result(result_ref, path, max_chars=_INSPECT_MAX_CHARS)


@mcp.tool()
def explain(result_ref: str, path: str = "") -> dict[str, Any]:
    """Return a structured explanation of why a result came out as it did.

    Calls ``.explain()`` on a stored result (or a sub-object named by ``path``,
    such as ``"sia"``, ``"ces.distinctions[0]"``, or
    ``"ces.distinctions[0].cause"``). Surfaces the winning partition,
    runner-up partition and gap, binding direction, intrinsic-information
    requirement binding, tie count, and null-result reasons without having
    to infer them from raw fields.

    Parameters
    ----------
    result_ref : str
        A ``result_ref`` returned by ``analyze`` or ``collect_campaign``.
    path : str, optional
        Dotted/indexed path to a sub-object (same grammar as ``inspect``).
        Leave empty to explain the stored result itself.

    Returns
    -------
    dict
        ``path``, ``type``, ``subject``, ``level``, structured ``findings``
        (each with ``kind``, ``label``, ``value``, ``detail``, and optional
        ``tone``), and a human-readable ``card``.
    """
    result = _get_result(result_ref)
    obj = _inspect.resolve_path(result, path) if path else result
    return _explain_payload(obj, path)


@mcp.tool()
def diff_results(ref_a: str, ref_b: str, path: str = "") -> dict[str, Any]:
    """Compare two stored results and return a structured delta.

    Calls ``a.diff(b)`` on two stored results (or matching sub-paths, e.g.
    ``"sia"`` or ``"ces"``). Reports signed Δφₛ / ΔΦ, whether the MIP
    genuinely changed (ignoring co-optimal tie reshuffles), binding-direction
    changes, gained/lost/changed distinctions and relations, and config
    differences. Registers the resulting :class:`~pyphi.models.diff.ResultDiff`
    under a new ``result_ref`` that can be inspected or plotted with
    ``plot(result_ref, kind="diff")``.

    Parameters
    ----------
    ref_a : str
        Baseline ``result_ref``.
    ref_b : str
        Comparison ``result_ref`` (deltas are ``b - a``).
    path : str, optional
        Dotted/indexed sub-path applied to both results (same grammar as
        ``inspect``). Leave empty to diff the stored results directly.

    Returns
    -------
    dict
        ``result_ref``, ``reused``, ``subject``, ``level``, ``delta_phi``,
        ``delta_phi_symbol``, ``delta_big_phi``, ``mip_changed``,
        ``binding_direction_changed``, ``substrate_note``, ``changes``,
        ``config_diff``, and a human-readable ``card``.
    """
    key = ("diff", ref_a, ref_b, path)
    ref = _results.find(key)
    reused = ref is not None
    if ref is None:
        raw_a = _get_result(ref_a)
        raw_b = _get_result(ref_b)
        obj_a = _inspect.resolve_path(raw_a, path) if path else raw_a
        obj_b = _inspect.resolve_path(raw_b, path) if path else raw_b
        diff_fn = getattr(obj_a, "diff", None)
        if not callable(diff_fn):
            where = f"{path!r} of {ref_a}" if path else ref_a
            raise ValueError(
                f"{where} (a {type(obj_a).__name__}) does not support diff(); "
                "compare Analysis, SystemIrreducibilityAnalysis, "
                "CauseEffectStructure, Distinction, or MICE results."
            )
        delta: Any = diff_fn(obj_b)
        origin = _call_text("diff_results", ref_a=ref_a, ref_b=ref_b, path=path or None)
        ref = _register_result(delta, origin, key, summary=_diff_summary(delta))
    delta = _results.entry(ref).value
    return _diff_payload(delta, result_ref=ref, reused=reused, path=path)


# --- Campaigns ------------------------------------------------------------


@mcp.tool()
def prepare_ces_campaign(
    handle: str,
    state: list[StateValue],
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
        A substrate handle from ``load_example``, ``build_substrate``,
        ``build_sparse_substrate``, or ``generate_substrate``.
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
    return _campaign.run_prepare_ces_campaign(
        handle=handle,
        state=state,
        directory=directory,
        units_per_job=units_per_job,
        subset=subset,
        scope=scope,
        formalism=formalism,
        sia_ref=sia_ref,
        ordering=ordering,
        limit=limit,
    )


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
        Substrate handles; the handle strings become the substrate labels in
        the result.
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
    return _campaign.run_prepare_campaign(
        handles=handles,
        directory=directory,
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        compute=compute,
        jobs=jobs,
        units_per_job=units_per_job,
    )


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
    return _campaign.run_campaign_status(directory=directory, sync=sync)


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
    return _campaign.run_campaign_errors(directory=directory)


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
    return _campaign.run_campaign_metrics(directory=directory)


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
    return _campaign.run_collect_campaign(directory=directory, partial=partial)


# --- Parallelism & visualization ------------------------------------------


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
    (``"ces"``, ``"sweep"``, and ``"diff"``) are returned as the path to an
    HTML file to open in a browser (they cannot be shown inline); the file
    loads ``plotly.min.js`` from the same folder, so keeping a plot means
    copying both. Static figures are returned as a PNG path and an inline
    preview.

    Parameters
    ----------
    target : str
        A ``result_ref`` from ``analyze`` for ``"ces"`` and ``"repertoires"``,
        a ``result_ref`` from ``collect_campaign`` for ``"sweep"``, a
        ``result_ref`` from ``diff_results`` for ``"diff"``, or a substrate
        handle for ``"connectivity"`` and ``"tpm"``.
    kind : str
        ``"ces"`` — the cause-effect structure (Φ-structure), interactive;
        needs a result from ``compute="full"`` or ``"ces"``.
        ``"repertoires"`` — the forward repertoires of the system,
        unpartitioned and partitioned, drawn under the configuration the
        result was computed with; needs a ``compute="full"`` result of an
        IIT 4.0 formalism (IIT 3.0 has no such comparison).
        ``"sweep"`` — a collected sweep result (bar, line, or heatmap),
        interactive; needs a ``SweepResult`` from ``collect_campaign``.
        ``"diff"`` — diverging bar chart of element-level changes between two
        results, interactive; needs a ``ResultDiff`` from ``diff_results``.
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
    For ``"ces"``, ``"sweep"``, and ``"diff"``, a message with the path to the
    interactive HTML file. For static figures, a message with the PNG path
    plus an inline preview.
    """
    return _plot.render_plot(
        target=target,
        kind=kind,
        view=view,
        max_relations=max_relations,
        get_plot_dir=_plot_directory,
        require_pyplot=_require_agg_pyplot,
    )


# --- Registry management --------------------------------------------------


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
                "num_units": entry.value.size,
                "unit_labels": list(map(str, entry.value.unit_labels)),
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
        The handles to drop: ``result_ref`` values from ``analyze``,
        ``diff_results``, or ``collect_campaign``, or substrate handles.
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
    forgotten: list[str] = []
    not_held: list[str] = []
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


# --- Entry point & FastMCP assembly ---------------------------------------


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
    # FastMCP exposes the argument models through its private tool manager.
    tool_manager: Any = getattr(server, "_tool_manager")  # noqa: B009
    for tool in tool_manager.list_tools():
        model = tool.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        tool.parameters = model.model_json_schema(by_alias=True)


_forbid_unknown_arguments(mcp)

__all__ = [
    "DEFAULT_MAX_RESULTS",
    "DEFAULT_MAX_SUBSTRATES",
    "MAX_RESULTS_VARIABLE",
    "MAX_SUBSTRATES_VARIABLE",
    "TPM_MAX_STATES",
    "TPM_PLOT_MAX_STATES",
    "analyze",
    "build_sparse_substrate",
    "build_substrate",
    "campaign_errors",
    "campaign_metrics",
    "campaign_status",
    "collect_campaign",
    "configure_parallel",
    "describe_substrate",
    "diff_results",
    "estimate_cost",
    "explain",
    "forget",
    "generate_substrate",
    "inspect",
    "list_examples",
    "list_results",
    "load_example",
    "main",
    "mcp",
    "plot",
    "prepare_campaign",
    "prepare_ces_campaign",
]

if __name__ == "__main__":
    main()
