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
from pyphi.cost import format_count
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

# The largest number of entries that the tables of a generated substrate may have
# together. 18 units with all connections fit, the largest binary system whose
# specified state `analyze` computes without a confirmation.
_GENERATED_TABLES_LIMIT = 5_000_000

# Plot folder state (kept here so test fixtures can isolate per-test dirs).
_plot_directories: dict[int, Path] = {}
_remove_plot_directory = _plot.remove_plot_directory
_remove_stale_plot_directories = _plot.remove_stale_plot_directories
_require_agg_pyplot = _plot.require_agg_pyplot
_state_by_state = _plot.state_by_state


def _refuse_if_large(estimate: Any, compute: str, n_units: int) -> None:
    """Raise an error if an analysis is estimated to need too much work.

    This is :func:`_guard.refuse_if_large` with the limits that are set in this module.
    """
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
    """Return the temporary folder in which this server process saves its plots."""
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


def _current_example_name(name: str) -> str | None:
    """Return the name under which ``load_example`` knows an example, or None.

    ``name`` can be an earlier name of the example or the name of its function in
    ``pyphi.examples``. The result is None if there is no such example, or if ``name``
    already is the right name.
    """
    resolved = examples.resolve_example_name(name, category="substrate")
    return resolved if resolved is not None and resolved != name else None


def _unknown_example(name: Any) -> str:
    """Return the error message for a name that ``load_example`` does not know."""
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
    """Return the entries about an example's state in the reply of ``load_example``."""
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
        null if it defines none. ``subset`` is present if the example's system is only a
        part of the substrate. Pass both to ``analyze``. ``reused`` is true if the server
        already had the substrate.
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
        and the error names the connection. If you are unsure, leave ``cm`` out. Every
        connection is then considered possible, which is slower but gives the same φₛ.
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
        there is none. Use a weight of 1 for the inputs of a logic gate. With other
        weights, ``"and"``, ``"or"`` and ``"parity"`` compute something else. A unit with
        k inputs needs a table of 2^k entries. Together, the tables can have 5 million,
        enough for 18 units with all connections.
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
    entries = sum(1 << int(k) for k in np.count_nonzero(weight_array, axis=0))
    if entries > _GENERATED_TABLES_LIMIT:
        raise ValueError(
            f"with these weights, the tables of the units have {format_count(entries)} "
            f"entries, and the limit is {_GENERATED_TABLES_LIMIT:,}. A unit with k "
            "inputs needs 2^k entries. Set the weight to 0 where there is no "
            "connection, or build the substrate in a script with "
            "pyphi.substrate_generator.build_substrate."
        )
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
        - ``"distinctions"``: only the distinctions. This leaves out the search for the
          minimum partition of the system. If ``congruence`` in the summary is
          ``"unresolved"``, they include distinctions that may not be part of the
          cause-effect structure, so their number and their sum of φ are only upper
          bounds.
    scope : dict, optional
        Limits on the mechanisms and purviews, in the form that ``estimate_cost``
        describes, such as ``{"mechanisms": {"max_order": 2}}``. Φ then covers only a
        part of the structure. ``certified_lower_bound`` in the summary tells whether it
        is certain not to exceed the Φ of the complete structure for the same specified
        state. Not for ``compute="sia"``.
    congruent : bool
        Only for ``compute="distinctions"``. If false, the state that the system
        specifies is not computed, and distinctions that are not congruent with it are
        included. Use this if the system is too large for that computation.
    mip_search : str, optional
        ``"EXACT"``, the default, or ``"UPPER_BOUND"``, a heuristic search for IIT 4.0
        systems that are too large for the exact one. It can miss the minimum partition.
        ``partition_score`` in the summary is then an upper bound on the smallest
        normalized φ of any partition, for the reported specified state and before the
        intrinsic-information requirement. ``system_phi`` is not a bound.
    detail : str
        ``"summary"``, the default, or ``"full"``, which adds the complete result as
        JSON. That can be megabytes. To read a part of the result, use ``inspect``
        instead.
    confirm_large : bool
        Whether to run an analysis that is otherwise refused because it needs too much
        work and could take hours. This applies from about 7 binary units for a full
        analysis, and from 17 for ``compute="sia"`` (7 under IIT 3.0). Using several
        cores does not change these limits.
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
    """Count the work of an analysis without running it.

    Use this to see whether an analysis is feasible, and to find a ``subset`` or
    ``scope`` that makes it so. It takes a few seconds and computes no φ.

    Parameters
    ----------
    handle : str
        The handle of a substrate.
    subset, compute, formalism, mip_search, congruent : optional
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

        ``total_estimated_cpu_seconds`` is the approximate time on one core. The part of
        it for the distinctions is ``estimated_cpu_seconds``, or null if there is none.
        Use these numbers to tell seconds from days. They describe the tasks of large
        campaigns, and a system of a few units can take much less time.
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
    """Read one part of a stored result, or list the parts that it has.

    Parameters
    ----------
    result_ref : str
        The handle of a result from ``analyze``, ``diff_results`` or
        ``collect_campaign``.
    path : str
        The part to read, as names of attributes joined by dots, with positions in
        brackets: ``"sia"``, ``"ces.relations"`` or ``"ces.distinctions[0].cause"``. It
        cannot name a method or a private attribute. Leave it empty to list the parts.

    Returns
    -------
    dict
        Without a path: ``summary``, as returned by ``analyze``; ``paths``, the parts
        that can be read; and ``indexed``, the length of each sequence by its path, which
        is empty if the result itself is a sequence. Read an item of a sequence as
        ``"<path>[i]"``.

        With a path: ``repr``, the part in a short form, and ``serialized``, the complete
        part as JSON, or null if that would be longer than 50,000 characters. ``repr`` is
        cut at that length.
    """
    return _inspect.inspect_result(result_ref, path, max_chars=_INSPECT_MAX_CHARS)


@mcp.tool()
def explain(result_ref: str, path: str = "") -> dict[str, Any]:
    """Explain what determined the φ of a result, or of one part of it.

    Parameters
    ----------
    result_ref : str
        The handle of a result from ``analyze`` or ``collect_campaign``.
    path : str
        The part to explain, written as for ``inspect``, such as ``"sia"``,
        ``"ces.distinctions[0]"`` or ``"ces.distinctions[0].cause"``. Leave it empty for
        the whole result. If that consists only of distinctions, name one of them, as in
        ``"[0]"``.

    Returns
    -------
    dict
        ``card``, the explanation as text, and ``findings``, the same as a list. The
        findings include the minimum partition, the next best partition and the
        difference between them, whether the cause side or the effect side has the
        smaller φ, whether intrinsic information limits φₛ, which choices are tied, and
        why φ is 0 if no search was needed.
    """
    result = _get_result(result_ref)
    obj = _inspect.resolve_path(result, path) if path else result
    return _explain_payload(obj, path)


@mcp.tool()
def diff_results(ref_a: str, ref_b: str, path: str = "") -> dict[str, Any]:
    """Compare two stored results and return what changes from the first to the second.

    Parameters
    ----------
    ref_a, ref_b : str
        The handles of two results of the same type. A difference is the value in
        ``ref_b`` minus the value in ``ref_a``.
    path : str
        The part of both results to compare, written as for ``inspect``, such as
        ``"sia"``. Leave it empty to compare the whole results.

    Returns
    -------
    dict
        ``delta_phi``, the difference in the φ that ``delta_phi_symbol`` names;
        ``delta_big_phi``, the difference in Φ; ``mip_changed``, which is false if the
        minimum partitions differ only because of a tie or if both results are
        reducible; ``changes``, the distinctions and relations that were gained, lost
        or changed, and the specified states and purviews that changed;
        ``config_diff``, the settings that differ; and ``card``, the comparison as
        text. ``result_ref`` is the handle of the comparison for ``inspect`` and for
        ``plot`` with ``kind="diff"``.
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
    """Divide the analysis of one large system into tasks for an HTCondor cluster.

    Use this if the cause-effect structure of one system in one state is too much work
    for one job. For many smaller analyses, use ``prepare_campaign``. Read
    ``get_iit_reference("campaigns")`` first.

    This only writes the tasks to a new directory. The user then submits them from there
    with ``condor_submit pyphi.sub``, or runs them on one machine with
    ``pyphi-campaign run-remaining <directory>``. ``campaign_status`` reports their
    progress, and ``collect_campaign`` combines their outputs.

    Parameters
    ----------
    handle, state, subset, formalism
        As for ``analyze``.
    directory : str
        The directory to create, as an absolute path. It must not exist.
    units_per_job : float, optional
        The most work that one task should do, in work units. ``campaign_metrics`` tells
        how many seconds a unit takes on the machines that ran an earlier campaign. By
        default, the distinctions are one task and the search for φₛ another.
    scope : dict, optional
        The mechanisms and purviews to evaluate, in the form that ``estimate_cost``
        describes. By default, all of them.
    sia_ref : str, optional
        The handle of a result of ``analyze`` with ``compute="sia"`` for the same system.
        The campaign then leaves out the search for φₛ.
    ordering : str, optional
        ``"bottleneck_first"`` first tries the partitions that cut the fewest
        connections. This can find a partition with φ = 0 sooner, but it can also
        increase the work.
    limit : int, optional
        The most steps to spend on counting the work. Raise it if the call fails because
        the limit was exceeded. By default, 10⁸.

    Returns
    -------
    dict
        As for ``campaign_status``.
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
    """Divide a sweep into tasks for an HTCondor cluster.

    A sweep analyzes each combination of a substrate, a version of IIT, a system and a
    state. To divide the analysis of a single large system, use ``prepare_ces_campaign``.
    Read ``get_iit_reference("campaigns")`` first.

    This only writes the tasks to a new directory. The user then submits them from there
    with ``condor_submit pyphi.sub``, or runs them on one machine with
    ``pyphi-campaign run-remaining <directory>``. ``campaign_status`` reports their
    progress, and ``collect_campaign`` combines their outputs.

    Parameters
    ----------
    handles : list of str
        The handles of the substrates. They label the substrates in the results.
    directory : str
        The directory to create, as an absolute path. It must not exist.
    states : str or list
        ``"all"``, the default, for every state of each substrate, or one state, or a
        list of states.
    subsets : str or list
        The systems, as unit indices or labels: ``"full"``, the default, for the whole
        substrate, ``"all"`` for every nonempty subset of its units, one subset, or a
        list of subsets.
    formalisms : list of str, optional
        The versions of IIT, as for ``analyze``.
    compute : str
        What to compute, as for ``analyze``. The default is ``"sia"``, only φₛ.
    jobs : int, optional
        The largest number of tasks. Their estimated work is similar.
    units_per_job : float, optional
        About how much work each task should do, in work units. Pass this or ``jobs``,
        not both. By default, each analysis is one task.

    Returns
    -------
    dict
        As for ``campaign_status``.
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
    """Report which tasks of a campaign are done, failed or pending.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.
    sync : bool
        Whether to also update the list of tasks that the next submission runs. Do this
        before the user submits the campaign again. By default, nothing in the directory
        is changed.

    Returns
    -------
    dict
        ``card``, the report as text, and ``status``, with the numbers of the tasks that
        are ``done``, ``failed`` and ``pending``. ``total_units`` is the estimated work
        of all the tasks.
    """
    return _campaign.run_campaign_status(directory=directory, sync=sync)


@mcp.tool()
def campaign_errors(directory: str) -> dict[str, Any]:
    """Return the traceback of each failed analysis in a campaign.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.

    Returns
    -------
    dict
        ``n_errors``, and ``errors``, a list with the number of the task (``task_id``),
        the position of the analysis in the task (``entry_index``), the ``kind`` of task,
        the last line of the error (``summary``) and its full ``traceback``.
    """
    return _campaign.run_campaign_errors(directory=directory)


@mcp.tool()
def campaign_metrics(directory: str) -> dict[str, Any]:
    """Return the running time, estimated work and cache use of a campaign's tasks.

    Use ``calibration`` to choose ``units_per_job`` for the next campaign on the same
    machines: divide the seconds that a task should take by ``seconds_per_unit``.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.

    Returns
    -------
    dict
        ``n_outputs``, the number of tasks that have run; ``tasks``, a record for each of
        them, with the elapsed time (``wall_s``) and the CPU time (``cpu_s``) in seconds
        and the estimated work (``units``); and ``calibration``, the CPU time for each
        work unit over all the completed tasks, or null if there are none.
    """
    return _campaign.run_campaign_metrics(directory=directory)


@mcp.tool()
def collect_campaign(directory: str, partial: bool = False) -> dict[str, Any]:
    """Combine the outputs of a campaign's tasks into one result.

    The result is the same as if PyPhi had computed it without a campaign. The server
    stores it, as it does the results of ``analyze``.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.
    partial : bool
        Whether to combine what has been completed if some tasks failed or are pending.
        By default, that is an error, which says what is missing.

    Returns
    -------
    dict
        ``result_ref``, the handle of the result. For a sweep, also the number of
        ``rows`` in its table and the number of analyses that were ``skipped`` because
        the substrate cannot reach the state. For one cause-effect structure, also its
        ``summary`` and the ``scope_report``, which says how much of the structure was
        computed and which bounds on it follow. For several structures, ``scope_reports``
        has one for each. For a campaign that applied a function to a list, the number of
        ``items``.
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
    """Draw a result or a substrate, and save the figure to a temporary file.

    This needs the ``visualize`` extra (``pip install "pyphi[visualize]"``) in the
    server's environment.

    Parameters
    ----------
    target : str
        The handle of a result, or of a substrate for ``"connectivity"`` and ``"tpm"``.
    kind : str
        What to draw:

        - ``"ces"``, the default: a cause-effect structure, from ``analyze`` with
          ``compute="full"`` or ``"ces"``.
        - ``"repertoires"``: the cause and effect probabilities of a system with and
          without its minimum partition, from ``analyze`` with ``compute="full"`` under
          IIT 4.0.
        - ``"sweep"``: the φ values of a sweep, from ``collect_campaign``.
        - ``"diff"``: the differences between two results, from ``diff_results``.
        - ``"connectivity"``: the units of a substrate and the connections between them.
        - ``"tpm"``: the probability of going from each state to each other state, for a
          substrate with at most 4,096 states (12 binary units).
    view : str
        For ``"ces"`` only. ``"lattice"``, the default, shows which distinctions include
        which others. ``"hypergraph"`` shows causes, effects and relations in three
        dimensions. ``"scatter"`` puts distinctions with similar mechanisms and purviews
        near each other. ``"matrix"`` shows how strongly each pair of distinctions is
        related. ``"spectrum"`` shows how the φ of the relations is distributed over the
        number of distinctions that they join.
    max_relations : int, optional
        For the ``"hypergraph"`` view only: the largest number of relations to draw,
        starting with the highest φ. By default, 1000, or all of them if the result lists
        its relations (``relation_computation="CONCRETE"``).

    Returns
    -------
    str or list
        A message with the path of the file. ``"ces"``, ``"sweep"`` and ``"diff"`` are
        interactive HTML pages to open in a browser. They load ``plotly.min.js`` from the
        same folder, so copy both files to keep one. The others are PNG images, which are
        also returned for display. The folder is removed when the server exits.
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


# Assemble the rest of the application. These modules receive ``mcp`` through
# ``register`` rather than importing it, so there is no import cycle.
from . import prompts as _prompts  # noqa: E402
from . import resources as _resources  # noqa: E402

_resources.register(mcp)
_prompts.register(mcp)


def _forbid_unknown_arguments(server: FastMCP) -> None:
    """Make every tool of ``server`` reject arguments that it does not have.

    Otherwise FastMCP ignores them, so that a call with a misspelled argument
    (``subsets`` for ``subset``) would run with the default value and give a wrong
    result. The error names the argument. The input schemas that the server sends then
    have ``additionalProperties: false``.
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
