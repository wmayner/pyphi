"""The functions and objects that the options in ``formalism`` name.

Each of these options holds the name of an entry of a registry, to which users
can add their own functions and objects. The name is enough while one process
runs. A worker process also needs the functions themselves, and the cache on
disk has to know whether the function behind a name has changed since a result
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

from pyphi.conf.formalism import FormalismConfig

type _Registries = tuple[tuple[str, str], ...]

_MEASURES: _Registries = (
    ("pyphi.measures.distribution", "composite_measures"),
    ("pyphi.measures.distribution", "state_aware_measures"),
    ("pyphi.measures.distribution", "stateful_distribution_measures"),
    ("pyphi.measures.distribution", "distribution_measures"),
)
_MECHANISM_PARTITIONS: _Registries = (("pyphi.partition", "partition_types"),)
_TIE_RULES: _Registries = (
    ("pyphi.resolve_ties", "phi_object_tie_resolution_strategies"),
)

REGISTRIES: dict[str, dict[str, _Registries]] = {
    "iit": {
        "version": (("pyphi.formalism.base", "FORMALISM_REGISTRY"),),
        "mechanism_phi_measure": _MEASURES,
        "system_phi_measure": _MEASURES,
        "specification_measure": _MEASURES,
        "ces_measure": (("pyphi.measures.ces", "measures"),),
        "mechanism_partition_scheme": _MECHANISM_PARTITIONS,
        "system_partition_scheme": (("pyphi.partition", "system_partition_types"),),
        "distinction_phi_normalization": (
            ("pyphi.models.state_specification", "distinction_phi_normalizations"),
        ),
        "relation_computation": (("pyphi.relations", "relation_computations"),),
        "state_tie_resolution": _TIE_RULES,
        "mip_tie_resolution": _TIE_RULES,
        "purview_tie_resolution": _TIE_RULES,
        "sia_tie_resolution": _TIE_RULES,
    },
    "actual_causation": {
        "version": (("pyphi.formalism.base", "ACTUAL_CAUSATION_FORMALISM_REGISTRY"),),
        "alpha_measure": (("pyphi.measures.distribution", "actual_causation_measures"),),
        "mechanism_partition_scheme": _MECHANISM_PARTITIONS,
        "partitioned_repertoire_scheme": (
            (
                "pyphi.formalism.actual_causation.compute",
                "partitioned_repertoire_schemes",
            ),
        ),
    },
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
    """The option, such as ``iit.version``."""
    registry: tuple[str, str]
    """The module and the attribute that hold the registry."""
    name: str
    """The name of the entry."""
    entry: Any
    """The function or object."""


def registered_entries(formalism: FormalismConfig) -> Iterator[RegisteredEntry]:
    """Yield every registry entry that the options in ``formalism`` name.

    A name that is not registered is skipped.
    """
    for section, options in REGISTRIES.items():
        for option, registries in options.items():
            value = getattr(getattr(formalism, section), option)
            for name in (value,) if isinstance(value, str) else value:
                for path in registries:
                    registry = load_registry(*path)
                    if name in registry:
                        yield RegisteredEntry(
                            f"{section}.{option}", path, name, registry[name]
                        )


def _this_process() -> tuple[str, int]:
    """Return a value that no other process has, also on another computer."""
    return _IMPORT_ID, os.getpid()


def entries_to_send(formalism: FormalismConfig) -> tuple[Any, ...]:
    """Return the entries that ``formalism`` names, for :func:`install_entries`.

    PyPhi's own are included, so that they replace those of an earlier
    computation.
    """
    entries: list[tuple[Any, ...]] = []
    for _, registry, name, entry in registered_entries(formalism):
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

    A function that somebody else made from one of PyPhi's, by wrapping it or
    fixing some of its arguments, is not part of PyPhi.
    """
    module = sys.modules.get(entry.__module__)
    if module is None or not module.__name__.startswith("pyphi."):
        return False
    # `functools.wraps` copies the module and the name of the wrapped function,
    # so these do not show where a function comes from.
    if any(value is entry for value in vars(module).values()):
        return True
    if isinstance(entry, FunctionType):
        # Some of PyPhi's functions have no name of their own in their module.
        return entry.__globals__ is vars(module) and not entry.__closure__
    return vars(module).get(type(entry).__name__) is type(entry) and not vars(entry)
