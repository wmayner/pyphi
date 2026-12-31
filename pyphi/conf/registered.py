"""The functions and objects that options name.

Measures, partition schemes, rules for ties, and versions of IIT are entries of
registries, to which users can add their own. The name is enough while one process
runs. A worker process also needs the functions themselves, and the cache on
disk must know whether the function behind a name has changed since a result
was saved.
"""

from __future__ import annotations

import functools
import importlib
import os
import sys
import uuid
from collections.abc import Iterator
from types import FunctionType
from typing import Any
from typing import NamedTuple

from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings

REGISTRIES: dict[str, tuple[tuple[str, str], ...]] = {
    name: option.metadata["registries"]
    for name, option in OPTIONS.items()
    if option.metadata["registries"]
}
"""The registries in which each option looks up its value, as (module, attribute)."""

_IMPORT_ID = uuid.uuid4().hex


@functools.cache
def load_registry(module: str, attribute: str) -> Any:
    """Return a registry of :data:`REGISTRIES`, given its module and attribute."""
    return getattr(importlib.import_module(module), attribute)


class RegisteredEntry(NamedTuple):
    """An entry of a registry that an option names."""

    option: str
    """The option, such as ``iit_version``."""
    registry: tuple[str, str]
    """The module and the attribute that hold the registry."""
    name: str
    """The name of the entry."""
    entry: Any
    """The function or object."""


def registered_entries(settings: Settings) -> Iterator[RegisteredEntry]:
    """Yield every registry entry that the options name.

    A name that is not registered is skipped.
    """
    for option, registries in REGISTRIES.items():
        value = getattr(settings, option)
        for name in (value,) if isinstance(value, str) else value:
            for path in registries:
                registry = load_registry(*path)
                if name in registry:
                    yield RegisteredEntry(option, path, name, registry[name])


def _this_process() -> tuple[str, int]:
    """Return a value unique to this process, even across different machines."""
    return _IMPORT_ID, os.getpid()


def entries_to_send(settings: Settings) -> tuple[Any, ...]:
    """Return the entries that the options name, for :func:`install_entries`.

    PyPhi's own are included, so that they replace those of an earlier
    computation.
    """
    entries: list[tuple[Any, ...]] = []
    for _, registry, name, entry in registered_entries(settings):
        # Pickle sends only the name of a function that is defined in a module,
        # without the properties that `register` stored on it.
        properties = dict(vars(entry)) if isinstance(entry, FunctionType) else {}
        entries.append((registry, name, entry, properties))
    return _this_process(), entries


def install_entries(sent: tuple[Any, ...]) -> None:
    """Put the entries from another process into the registries of this one."""
    process, entries = sent
    if process == _this_process():
        return  # The workers of a Dask cluster can be threads of the caller.
    for registry, name, entry, properties in entries:
        if properties:
            vars(entry).update(properties)
        load_registry(*registry).store[name] = entry


def is_part_of_pyphi(entry: Any) -> bool:
    """Whether PyPhi itself defines a registered function or object.

    A user-defined function derived from one of PyPhi's, such as by wrapping it
    or fixing some of its arguments, is not part of PyPhi.
    """
    module = sys.modules.get(entry.__module__)
    if module is None or not module.__name__.startswith("pyphi."):
        return False
    # `functools.wraps` copies the module and the name of the wrapped function,
    # so these do not show where a function comes from.
    if isinstance(entry, FunctionType):
        return vars(module).get(entry.__name__) is entry
    return vars(module).get(type(entry).__name__) is type(entry) and not vars(entry)
