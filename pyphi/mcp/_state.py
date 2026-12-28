# pyright: strict
"""The stored substrates and results of the server, and checks of tool arguments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Annotated
from typing import Any
from typing import cast

import numpy as np
from pydantic import BeforeValidator

import pyphi
from pyphi.analysis import Product
from pyphi.conf import presets
from pyphi.conf._helpers import PARALLEL_LEVELS
from pyphi.conf._helpers import parallel_overrides

from .registry import Registry
from .registry import limit_from_environment

#: Environment variables that set how many results and substrates the server
#: holds, and the limits when they are unset.
MAX_RESULTS_VARIABLE = "PYPHI_MCP_MAX_RESULTS"
MAX_SUBSTRATES_VARIABLE = "PYPHI_MCP_MAX_SUBSTRATES"
DEFAULT_MAX_RESULTS = 64
DEFAULT_MAX_SUBSTRATES = 128

substrates = Registry(
    prefix="sub",
    noun="substrate",
    argument="substrate handle",
    hint="Build or load one first.",
    recover="Get it back with",
    limit=limit_from_environment(MAX_SUBSTRATES_VARIABLE, DEFAULT_MAX_SUBSTRATES),
    variable=MAX_SUBSTRATES_VARIABLE,
)
results = Registry(
    prefix="res",
    noun="result",
    argument="result_ref",
    hint="Run analyze first.",
    recover="Recompute it with",
    limit=limit_from_environment(MAX_RESULTS_VARIABLE, DEFAULT_MAX_RESULTS),
    variable=MAX_RESULTS_VARIABLE,
)


def register_substrate(substrate: Any, origin: str, key: Any = None) -> str:
    """Store a substrate and return its handle.

    If a stored result was computed from a substrate, that substrate is not dropped to
    make room, so that the call that computes the result again keeps working.
    """
    pinned = {
        handle
        for _, entry in results.items()
        if (handle := entry.info.get("substrate")) is not None
    }
    return substrates.add(substrate, origin, key, pinned=pinned)


def register_result(
    result: Any,
    origin: str,
    key: Any = None,
    substrate: str | None = None,
    summary: dict[str, Any] | None = None,
) -> str:
    """Store a result and return its handle.

    ``substrate`` is the handle of the substrate that it was computed from. ``summary``
    is the summary that was returned with the result. It is stored for ``inspect``,
    because it cannot always be made again from the result. For example, distinctions do
    not record the version of IIT they were computed with.
    """
    return results.add(result, origin, key, substrate=substrate, summary=summary)


def get_substrate(handle: str) -> Any:
    """Return the substrate with this handle, and count it as used."""
    return substrates.entry(handle).value


def get_result(result_ref: str) -> Any:
    """Return the result with this handle, and count it as used."""
    return results.entry(result_ref).value


def call_text(tool: str, **arguments: Any) -> str:
    """Return a tool call as text, without the arguments that are ``None``."""
    given = ", ".join(
        f"{name}={value!r}" for name, value in arguments.items() if value is not None
    )
    return f"{tool}({given})"


def parallel_overrides_for_tool(
    parallel: bool | list[str] | None,
    workers: int | None = None,
    *,
    default_levels: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Return the configuration options for a tool's arguments about parallel work.

    Naming levels turns those on and all others off. ``None`` changes nothing, except the
    number of processes if ``workers`` is given. ``False`` turns parallel work off at
    every level.
    """
    overrides: dict[str, Any] = (
        parallel_overrides(parallel, default_levels=default_levels)
        if default_levels is not None
        else parallel_overrides(parallel)
    )
    if workers is not None:
        overrides["parallel_workers"] = workers
    return overrides


def parallel_state() -> dict[str, Any]:
    """Return the current settings for parallel work."""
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


def formalism_overrides(
    formalism: str | None, mip_search: str | None = None
) -> tuple[str | None, dict[str, Any]]:
    """Return the full name of a version of IIT, and the options that select it.

    The options include ``mip_search`` if it is given.
    """
    canonical = presets.canonical(formalism)
    overrides: dict[str, Any] = (
        dict(presets.by_name[canonical]) if canonical is not None else {}
    )
    if mip_search is not None:
        overrides["mip_search"] = mip_search
    return canonical, overrides


def compute_arg(compute: str) -> Product | None:
    """Return the value of ``compute`` in :func:`pyphi.analyze` for that of a tool."""
    if compute not in ("full", "sia", "ces", "distinctions"):
        raise ValueError(
            f"unknown compute: {compute!r}; expected 'full', 'sia', 'ces' or "
            "'distinctions'"
        )
    return None if compute == "full" else cast(Product, compute)


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("a unit is an index or a label, not a boolean")
    return value


def _reject_bool_state(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("a state entry must be an integer, not a boolean")
    return value


UnitIndex = Annotated[int, BeforeValidator(_reject_bool)]
"""The index of a unit, as a client sends it.

This is an integer, or a float without a fractional part, since some clients send
``1.0``. A boolean is rejected. Otherwise a mask such as ``[false, true]`` would be read
as the indices 0 and 1.
"""

StateValue = Annotated[int, BeforeValidator(_reject_bool_state)]
"""The state of a unit, as a client sends it.

This is an integer, or a float without a fractional part. A boolean is rejected.
"""


def coerce_state(state: Sequence[Any]) -> list[int]:
    """Return a state as a list of integers, and reject truth values."""
    result: list[int] = []
    for value in state:
        if isinstance(value, bool):
            raise ValueError("a state entry must be an integer, not a boolean")
        result.append(int(value))
    return result


def subset_indices(
    substrate: Any, subset: list[UnitIndex | str] | None
) -> tuple[int, ...] | None:
    """Return the unit indices for a tool's ``subset``, or ``None`` if there is none."""
    if subset is None:
        return None
    if len(subset) == 0:
        raise ValueError(
            "subset must name at least one unit; leave it out to analyze the "
            "whole substrate"
        )
    return tuple(substrate.unit_labels.coerce_to_indices(subset))


def rectangular(values: Any, what: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Return nested lists of numbers as an array.

    Raises
    ------
    ValueError
        If the lists are empty, have different lengths, or contain anything but numbers.
        The message calls them ``what``.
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


def substrate_key(
    tpm: np.ndarray[Any, Any],
    cm: np.ndarray[Any, Any] | None,
    unit_labels: list[str] | None,
    alphabet: list[int] | None,
) -> tuple[Any, ...]:
    """Return what identifies a call of ``build_substrate``."""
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
        None if unit_labels is None else tuple(map(str, unit_labels)),
        None if alphabet is None else tuple(int(k) for k in alphabet),
    )


def sparse_substrate_key(
    factors: Sequence[np.ndarray[Any, Any]],
    parents: Sequence[tuple[int, ...]],
    unit_labels: list[str] | None,
    alphabet: list[int] | None,
) -> tuple[Any, ...]:
    """Return what identifies a call of ``build_sparse_substrate``."""
    digest = hashlib.sha256()
    for factor in factors:
        digest.update(repr(factor.shape).encode())
        digest.update(np.ascontiguousarray(factor).tobytes())
    return (
        "sparse",
        digest.hexdigest(),
        tuple(parents),
        None if unit_labels is None else tuple(map(str, unit_labels)),
        None if alphabet is None else tuple(int(k) for k in alphabet),
    )


def generated_substrate_key(
    unit_functions: str | list[str],
    weights: np.ndarray[Any, Any],
    unit_labels: list[str] | None,
    params: dict[str, Any] | None,
) -> tuple[Any, ...]:
    """Return what identifies a call of ``generate_substrate``."""
    digest = hashlib.sha256()
    digest.update(repr(weights.shape).encode())
    digest.update(np.ascontiguousarray(weights).tobytes())
    funcs_key: str | tuple[str, ...] = (
        unit_functions if isinstance(unit_functions, str) else tuple(unit_functions)
    )
    params_key = (
        json.dumps(params, sort_keys=True, separators=(",", ":"))
        if params is not None
        else None
    )
    return (
        "generated",
        funcs_key,
        digest.hexdigest(),
        None if unit_labels is None else tuple(map(str, unit_labels)),
        params_key,
    )
