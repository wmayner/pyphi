# pyright: strict
"""The stored substrates and results of the server, and checks of tool arguments."""

from __future__ import annotations

from typing import Annotated
from typing import Any

import numpy as np
from pydantic import BeforeValidator
from pydantic import Field

from pyphi.scope import CESScope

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


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("a unit is an index or a label, not a boolean")
    return value


UnitIndex = Annotated[int, BeforeValidator(_reject_bool)]
"""The index of a unit, as a client sends it.

This is an integer, or a float without a fractional part, since some clients send
``1.0``. A boolean is rejected. Otherwise a mask such as ``[false, true]`` would be read
as the indices 0 and 1.
"""

Units = Annotated[list[UnitIndex | str], Field(min_length=1)]
"""The units of a system, as indices or labels. There is at least one."""


def scope_from_json(scope: dict[str, Any] | None) -> CESScope | None:
    """Return the scope that a tool's ``scope`` argument describes, or None if empty."""
    return CESScope.from_dict(scope) if scope else None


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
