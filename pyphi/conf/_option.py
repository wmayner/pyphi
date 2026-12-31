"""How an option is declared, and how a value for it is checked.

:class:`~pyphi.conf.settings.Settings` declares each option with :func:`option` or
:func:`level`, which record what the option accepts in the metadata of its field.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import Field
from dataclasses import field
from enum import Enum
from typing import Any

import numpy as np

from pyphi.data_structures import FrozenMap
from pyphi.exceptions import ConfigurationError

type Registries = tuple[tuple[str, str], ...]

_TYPES: dict[str, Any] = {
    "bool": bool,
    "int": int,
    "int | None": int | None,
    "str": str,
    "str | None": str | None,
    "str | Sequence[str]": str | tuple,
}
"""The classes that an option accepts, by its annotation. Lists become tuples first."""

LEVEL_KEYS: dict[str, tuple[str, dict[str, Any]]] = {
    "parallel": ("bool", {}),
    "sequential_threshold": ("int", {"at_least": 0}),
    "chunksize": ("int", {"at_least": 1}),
    "progress": ("bool", {}),
}
"""The type and the limits of each entry in the option for a level of parallel work."""


def option(
    default: Any,
    *,
    affects_results: bool = True,
    registries: Registries = (),
    accepted_in: str | None = None,
    **limits: Any,
) -> Any:
    """Declare an option of :class:`~pyphi.conf.settings.Settings`.

    Parameters
    ----------
    default : object
        The default value.
    affects_results : bool, optional
        Whether the option can change a result (default ``True``). If not, results
        computed with different values of it are treated as computed with the same
        settings, and the cache on disk does not distinguish them.
    registries : tuple, optional
        Where the names that the option accepts are registered, each as a module and
        the name of the registry in it.
    accepted_in : str, optional
        The attribute in which a version of IIT lists the values that it accepts.
    **limits
        Additional constraints on accepted values: ``at_least``, ``at_most``, or
        ``one_of``.
    """
    return field(
        default=default,
        metadata={
            "affects_results": affects_results,
            "registries": registries,
            "accepted_in": accepted_in,
            "limits": limits,
        },
    )


def level(
    sequential_threshold: int,
    chunksize: int,
    *,
    parallel: bool = True,
    progress: bool = True,
) -> Any:
    """Declare the option for a level of parallel work. The arguments are its default."""
    settings = {
        "parallel": parallel,
        "sequential_threshold": sequential_threshold,
        "chunksize": chunksize,
        "progress": progress,
    }
    return option(FrozenMap(settings), affects_results=False)


def _plain(value: Any) -> Any:
    """Return the Python value of a NumPy number or of a member of an enumeration."""
    if isinstance(value, np.generic):
        return value.item()
    return value.value if isinstance(value, Enum) else value


def _checked(
    name: str,
    kind: str,
    value: Any,
    at_least: int | None = None,
    at_most: int | None = None,
    one_of: Sequence[str] | None = None,
) -> Any:
    """Return a value in its stored form, or raise an error if it is not accepted."""
    value = _plain(value)
    if isinstance(value, (list, tuple)):
        value = tuple(map(_plain, value))
    if not isinstance(value, _TYPES[kind]) or (
        isinstance(value, bool) and kind != "bool"
    ):
        raise ConfigurationError(f"{name} must be {kind}; got {type(value).__name__}")
    if one_of is not None and value not in one_of:
        raise ConfigurationError(f"{name}={value!r} is not one of {sorted(one_of)}")
    if value is not None and not (
        (at_least is None or value >= at_least) and (at_most is None or value <= at_most)
    ):
        limits = f"at least {at_least}" + (
            "" if at_most is None else f" and at most {at_most}"
        )
        raise ConfigurationError(f"{name} must be {limits}; got {value}")
    return value


def checked_value(option: Field[Any], value: Any) -> Any:
    """Return a value for an option in the form in which it is stored.

    NumPy numbers and members of enumerations become plain values, and a list becomes a
    tuple. In the option for a level of parallel work, omitted entries receive their
    defaults.

    Raises
    ------
    ConfigurationError
        If the value has the wrong type, or if the option does not accept it.
    """
    name = option.name
    if not isinstance(option.default, FrozenMap):
        return _checked(name, str(option.type), value, **option.metadata["limits"])
    if not isinstance(value, Mapping):
        raise ConfigurationError(
            f"{name} takes a mapping, such as {{'parallel': False}}; got {value!r}"
        )
    if unknown := value.keys() - LEVEL_KEYS.keys():
        raise ConfigurationError(
            f"{name} has unknown key(s) {sorted(unknown, key=repr)}; "
            f"valid keys: {sorted(LEVEL_KEYS)}"
        )
    settings = {**option.default, **value}
    return FrozenMap(
        {
            key: _checked(f"{name}[{key!r}]", kind, settings[key], **limits)
            for key, (kind, limits) in LEVEL_KEYS.items()
        }
    )
