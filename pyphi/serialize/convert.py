"""Convert PyPhi's objects to the plain data in a file, and back.

The data has the value that was saved, ``root``, and a list of the ``objects`` in it.
An object has the name of its class and those attributes that are not None::

    {"type": "RunnerUp", "partition": {"ref": 7}, "phi": 0.5, "gap": 0.25}

Other objects refer to it by its position in the list, as in ``{"ref": 8}``. An object
that several others share is stored once, and they share it again after loading. The
relations in :class:`~pyphi.relations.ConcreteRelations` are an exception: they are
stored as rows of bits, and made anew. An object comes after those that it refers to,
except that tied objects refer to each other.

Other values are stored as follows:

- None, booleans, text, and ordinary numbers, stored directly. A NumPy number becomes
  the Python number with the same value.
- A tuple, as a list.
- Anything else, as an object with a single key identifying its type, such as
  ``{"list": [1, 2]}``, ``{"dict": [["a", 1]]}``, ``{"float": "nan"}``, or
  ``{"Direction": "CAUSE"}``.

Loading makes objects only of the classes in :data:`CLASSES`, and sets only the
attributes that belong to them. A file therefore cannot make PyPhi run code.

Notes
-----
To make objects of another class savable, add it to :data:`CLASSES` and declare the
types of its attributes in the class.

Later versions of PyPhi must be able to read the files of this one:

- A class or an attribute that is renamed in the code keeps its name in files. One that
  is removed from the code must still be read. No name gets another meaning.
- A new attribute must allow None, which is its value after loading an older file.
- ``FORMAT_VERSION`` changes only if the description above does. New classes and
  attributes do not change it, so an older version of PyPhi can still read files that
  do not have them.
"""

from __future__ import annotations

import base64
import functools
import importlib
import inspect
import math
import types
import typing
import warnings
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import is_dataclass
from decimal import Decimal
from enum import Enum
from itertools import chain
from itertools import islice
from typing import Any
from typing import Literal

import msgspec
import numpy as np

from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.factored import _factored_tpm_from_compact
from pyphi.data_structures.frozen_map import FrozenMap
from pyphi.labels import UnitLabels
from pyphi.measures.distribution import DistanceResult
from pyphi.models.actual_causation import CausalLink
from pyphi.models.complex import Complex
from pyphi.models.complex import Complexes
from pyphi.models.complex import ExcludedCandidate
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import Distinctions
from pyphi.provenance import _EstimatorRecord
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relation
from pyphi.relations import Relations
from pyphi.substrate import Substrate
from pyphi.types import UnitIndices
from pyphi.warnings import PyPhiWarning

if typing.TYPE_CHECKING:
    import pandas as pd

CLASSES = {
    "numpy": "ndarray",
    "pandas": "DataFrame",
    "pyphi._composition_evidence": "CompositionEvidence ReadingOptions StateTieEvidence",
    "pyphi.actual": "Transition",
    "pyphi.analysis": "Analysis TrajectoryAnalysis",
    "pyphi.campaign.models": (
        "CESShardTask CampaignTaskOutput CellOutput MapSharedPayload MapTask"
        " MechanismsShardSpec MissingResult PartitionRangeShardSpec"
        " PurviewRangeShardSpec SIAShardSpec SweepTask"
    ),
    "pyphi.conf.settings": "Settings",
    "pyphi.core.tpm.factored": "FactoredTPM",
    "pyphi.cost": "AnalysisEstimate",
    "pyphi.data_structures.frozen_map": "FrozenMap",
    "pyphi.direction": "Direction",
    "pyphi.inference": "CoverageReport PhiPosterior SubstratePosterior",
    "pyphi.labels": "UnitLabels",
    "pyphi.landscape": "LandscapeSection Perturbation",
    "pyphi.macro.criteria": "Reason UnitVerdict",
    "pyphi.macro.search": (
        "ComplexesResult DecompositionVerdict EvaluationRecord IntrinsicUnitsResult"
    ),
    "pyphi.macro.system": "MacroSystem",
    "pyphi.macro.units": "MacroUnit",
    "pyphi.matching.differentiation": "Differentiation",
    "pyphi.matching.matching": "MatchingAnalysis MatchingResult",
    "pyphi.matching.perception": "Perception",
    "pyphi.matching.system": "PerceptualSystem",
    "pyphi.matching.triggered_tpm": "TriggeredTPM",
    "pyphi.matching.triggering": "TriggeringCoefficient",
    "pyphi.measures.distribution": "DistanceResult",
    "pyphi.models.actual_causation": (
        "AcRepertoireIrreducibilityAnalysis AcSystemIrreducibilityAnalysis Account"
        " CausalLink DirectedAccount Event"
    ),
    "pyphi.models.ces": "CauseEffectStructure",
    "pyphi.models.complex": "Complex Complexes ExcludedCandidate",
    "pyphi.models.distinction": "Distinction",
    "pyphi.models.distinctions": (
        "Distinctions ResolvedDistinctions UnresolvedDistinctions"
    ),
    "pyphi.models.explanation": "NullResultReason RunnerUp",
    "pyphi.models.mice": (
        "MaximallyIrreducibleCause MaximallyIrreducibleCauseOrEffect"
        " MaximallyIrreducibleEffect"
    ),
    "pyphi.models.partitions": (
        "DirectedBipartition DirectedJointPartition DirectedSetPartition EdgeCut"
        " JointBipartition JointPartition JointTripartition NullCut Part TotalCut"
    ),
    "pyphi.models.ria": "RepertoireIrreducibilityAnalysis",
    "pyphi.models.sia": (
        "IIT3SystemIrreducibilityAnalysis NullSystemIrreducibilityAnalysis"
        " SystemIrreducibilityAnalysis"
    ),
    "pyphi.models.state_specification": "StateSpecification SystemStateSpecification",
    "pyphi.optimization": "OptimizationResult",
    "pyphi.provenance": "Provenance _EstimatorRecord",
    "pyphi.relations": ("AnalyticalRelations ConcreteRelations NullRelations Relation"),
    "pyphi.scope": "AxisScope CESScope",
    "pyphi.substrate": "Substrate",
    "pyphi.sweeps": "SweepResult",
    "pyphi.system": "System",
}
"""The classes whose objects can be saved, by module. Their names must differ."""

_MODULES = {name: module for module, names in CLASSES.items() for name in names.split()}

_CACHES = {
    "EdgeCut": {"_hash"},
    "FactoredTPM": {"_essential_tpm", "_is_essential"},
    "JointPartition": {"_mechanism", "_purview"},
}
"""Attributes that are not saved, because they follow from the others.

They are None after loading.
"""

_OPTIONAL: dict[str, dict[str, Any]] = {
    "System": {"_checked_conditioning": str | None},
    "SystemIrreducibilityAnalysis": {"_ties": tuple | list | None},
}
"""Attributes that an object can lack, so its class does not declare them.

They are lacking after loading if they are not in the file.
"""

_KEYS: dict[str, Callable[[Any], Any]] = {
    "Settings": lambda x: msgspec.msgpack.encode(x, enc_hook=dict),
    "UnitLabels": lambda x: (x.labels, x.unit_indices),
}
"""For classes whose equal objects are stored once, what must be equal."""


# ---- Classes whose objects are made in a way of their own ----

_CALLED: dict[str, dict[str, Any]] = {
    "Account": {"causal_links": tuple[CausalLink, ...]},
    "AnalyticalRelations": {"distinctions": Distinctions},
    "DirectedAccount": {"causal_links": tuple[CausalLink, ...]},
    "Event": {"actual_cause": CausalLink, "actual_effect": CausalLink},
    "NullRelations": {},
    "UnitLabels": {"labels": tuple[str, ...], "unit_indices": tuple[int, ...]},
}
"""Classes that are called with these attributes to make an object."""

_MADE: dict[str, tuple[Callable[[Any], dict[str, Any]], Callable[..., Any]]] = {}
"""For other classes, a pair of functions to decompose and reconstruct an object."""


def _made_from[F: Callable[..., Any]](
    name: str, save: Callable[[Any], dict[str, Any]]
) -> Callable[[F], F]:
    """Declare how objects of a class are made from the values that ``save`` returns."""

    def register(make: F) -> F:
        _MADE[name] = save, make
        return make

    return register


@_made_from("Settings", lambda x: {"options": msgspec.to_builtins(x, enc_hook=dict)})
def _settings(options: dict[str, Any]) -> Settings:
    # The version of PyPhi that saved them can have other options.
    return Settings(**{name: x for name, x in options.items() if name in OPTIONS})


def _tables(tpm: FactoredTPM) -> dict[str, Any]:
    """Return the parts of a TPM, with half of a binary unit's table if that is enough.

    This is the case if the probability of OFF is exactly 1 minus that of ON, in floating
    point. The table then has a single column.
    """
    tables = tuple(
        t[..., 1:]
        if t.shape[-1] == 2 and np.array_equal(t[..., 0], 1.0 - t[..., 1])
        else t
        for t in tpm._compact
    )
    return {
        "tables": tables,
        "parents": tpm._parents,
        "state_space": tpm.state_space,
        "unit_labels": tpm._unit_labels,
    }


@_made_from("FactoredTPM", _tables)
def _tpm(
    tables: tuple[np.ndarray, ...],
    parents: tuple[tuple[int, ...], ...],
    state_space: tuple[tuple[Any, ...], ...],
    unit_labels: tuple[str, ...] | None,
) -> FactoredTPM:
    full = tuple(
        np.concatenate([1.0 - t, t], axis=-1) if t.shape[-1] == 1 < len(states) else t
        for t, states in zip(tables, state_space, strict=True)
    )
    # They were checked when the TPM was made, perhaps at another precision than now.
    return _factored_tpm_from_compact(full, parents, state_space, unit_labels)


@_made_from(
    "Substrate",
    lambda x: {
        "tpm": x.tpm,
        "unit_labels": x.unit_labels,
    },
)
def _substrate(tpm: FactoredTPM, unit_labels: UnitLabels) -> Substrate:
    return Substrate(tpm, unit_labels=unit_labels)


@_made_from(
    "Relation",
    lambda x: {"distinctions": tuple(sorted(x, key=lambda d: d.mechanism))},
)
def _relation(distinctions: tuple[Distinction, ...]) -> Relation:
    return Relation(distinctions)


def _memberships(relations: ConcreteRelations) -> dict[str, Any]:
    """Return every distinction once, and a row of bits for each relation.

    Bit ``j`` of byte ``i`` of a row, counted from the least significant bit, indicates
    whether the relation includes distinction ``8 * i + j``.
    """
    members = list(chain.from_iterable(relations))
    ids = np.fromiter(map(id, members), np.intp, len(members))
    _, first, column = np.unique(ids, return_index=True, return_inverse=True)
    distinctions = [members[i] for i in first.tolist()]
    order = sorted(range(len(first)), key=lambda i: distinctions[i].mechanism)
    bits = np.zeros((len(relations), len(order)), bool)
    bits[np.repeat(np.arange(len(relations)), list(map(len, relations))), column] = True
    rows = np.packbits(bits[:, order], axis=1, bitorder="little")
    return {
        "distinctions": tuple(distinctions[i] for i in order),
        "members": rows[np.lexsort(rows.T)] if len(rows) else rows,
    }


@_made_from("ConcreteRelations", _memberships)
def _concrete_relations(
    distinctions: tuple[Distinction, ...], members: np.ndarray
) -> ConcreteRelations:
    bits = np.unpackbits(members, axis=1, count=len(distinctions), bitorder="little")
    positions = iter(np.nonzero(bits)[1].tolist())
    return ConcreteRelations(
        Relation([distinctions[i] for i in islice(positions, degree)])
        for degree in bits.sum(axis=1).tolist()
    )


@_made_from("Complexes", lambda x: {"complexes": tuple(x), "ties": x.ties})
def _complexes(
    complexes: tuple[Complex, ...], ties: tuple[tuple[ExcludedCandidate, ...], ...]
) -> Complexes:
    return Complexes(complexes, ties=ties)


@_made_from(
    "DistanceResult",
    lambda x: {"value": float(x), "metadata": x._public_aux_data()},
)
def _distance_result(value: float, metadata: dict[str, Any]) -> DistanceResult:
    return DistanceResult(value, **metadata)


@_made_from("FrozenMap", lambda x: {"items": dict(x)})
def _frozen_map(items: dict[Any, Any]) -> FrozenMap[Any, Any]:
    return FrozenMap(items)


@_made_from("_EstimatorRecord", lambda x: {"items": dict(x)})
def _estimator_record(items: dict[str, Any]) -> _EstimatorRecord:
    return _EstimatorRecord(items)


_ARRAY_TYPES = {np.dtype(code).newbyteorder("<").str for code in "?bhilqBHILQefdFD"}


def _array_parts(array: np.ndarray) -> dict[str, Any]:
    kind = array.dtype.newbyteorder("<")
    if kind.str not in _ARRAY_TYPES:
        raise TypeError(
            f"an array of dtype {array.dtype} can't be saved, only arrays of booleans "
            "and ordinary numbers. Text can be saved as a list, with array.tolist()"
        )
    fortran = array.flags.f_contiguous and not array.flags.c_contiguous
    return {
        "dtype": kind.str,
        "shape": array.shape,
        "data": array.astype(kind, copy=False).tobytes("F" if fortran else "C"),
        "order": "F" if fortran else None,
        "writeable": True if array.flags.writeable else None,
    }


@_made_from("ndarray", _array_parts)
def _array(
    dtype: str,
    shape: tuple[int, ...],
    data: bytes,
    order: Literal["F"] | None,
    writeable: bool | None,
) -> np.ndarray:
    if dtype not in _ARRAY_TYPES:
        raise ValueError(f"{dtype!r} is not a type of array that PyPhi saves")
    array = np.frombuffer(data, dtype).reshape(shape, order=order or "C")
    return array.copy(order="K") if writeable else array


type _Column = tuple[str, np.ndarray | list[Any]]
"""The type and the values of a column of a table, or of a level of its index."""


def _column(values: pd.Series | pd.Index, name: Any) -> _Column:
    import pandas as pd

    dtype = values.dtype
    if isinstance(values, pd.RangeIndex):
        return "range", [values.start, values.stop, values.step]
    if dtype in (np.dtype(object), pd.Series(dtype="str").dtype):
        return str(dtype), values.tolist()
    if not isinstance(dtype, np.dtype):
        raise TypeError(
            f"the column {name!r} of a table has the type {dtype}, which can't be "
            "saved. Convert it with DataFrame.astype to numbers, text or objects"
        )
    # A date is stored as an integer, the time since 1970 in the unit of its type.
    array = values.to_numpy().view("i8" if dtype.kind in "mM" else dtype)
    array.flags.writeable = False  # The loaded table has a copy.
    return str(dtype), array


def _series(column: _Column, rows: pd.Index | None = None) -> pd.Series:
    import pandas as pd

    dtype, values = column
    if isinstance(values, np.ndarray) and dtype.startswith(("datetime", "timedelta")):
        values = values.view(dtype)
    return pd.Series(values, rows, dtype=dtype)


def _levels(index: pd.Index) -> tuple[_Column, ...]:
    return tuple(
        _column(index.get_level_values(i), name) for i, name in enumerate(index.names)
    )


def _index(levels: tuple[_Column, ...], names: tuple[Any, ...]) -> pd.Index:
    import pandas as pd

    parts = [
        pd.RangeIndex(*level[1])
        if level[0] == "range"
        else pd.Index(_series(level), dtype=level[0], tupleize_cols=False)
        for level in levels
    ]
    if len(parts) > 1:
        return pd.MultiIndex.from_arrays(parts, names=names)
    return parts[0].rename(names[0])


@_made_from(
    "DataFrame",
    lambda x: {
        "data": tuple(_column(values, name) for name, values in x.items()),
        "index": _levels(x.index),
        "index_names": tuple(x.index.names),
        "columns": _levels(x.columns),
        "columns_names": tuple(x.columns.names),
        "attrs": x.attrs or None,
    },
)
def _table(
    data: tuple[_Column, ...],
    index: tuple[_Column, ...],
    index_names: tuple[Any, ...],
    columns: tuple[_Column, ...],
    columns_names: tuple[Any, ...],
    attrs: dict[Any, Any] | None,
) -> pd.DataFrame:
    import pandas as pd

    rows = _index(index, index_names)
    df = pd.DataFrame({i: _series(column, rows) for i, column in enumerate(data)}, rows)
    df.columns = _index(columns, columns_names)
    df.attrs = attrs or {}
    return df


# ---- What is known about each class ----


def _class(name: str) -> Any:
    """Import a class, given its name in files."""
    module = _MODULES[name]
    # A thread that imports a package and one that begins with a module of the same
    # package can wait for each other. So this one begins with the package, too.
    importlib.import_module(module.rpartition(".")[0] or module)
    return getattr(importlib.import_module(module), name)


def _declared_types(obj: Any, **names: Any) -> dict[str, Any]:
    """Return the types in the annotations of a class or a function."""
    names |= {"Mapping": Mapping, "Relations": Relations, "UnitIndices": UnitIndices}
    while True:
        try:
            return typing.get_type_hints(obj, localns=names)
        except NameError as error:
            name = str(error.name)
        # The module of `obj` imports this name only for type checkers.
        if name == "pd":
            names[name] = importlib.import_module("pandas")
        else:
            names[name] = _class(name)


def _checker(annotation: Any) -> Callable[[Any], bool]:  # noqa: PLR0911
    """Return a predicate indicating whether a value conforms to an annotation."""
    if isinstance(annotation, typing.TypeAliasType):
        return _checker(annotation.__value__)
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if isinstance(origin, typing.TypeAliasType):  # such as NDArray since NumPy 2.5
        return _checker(origin.__value__[args])
    if annotation is Any:
        return lambda _: True
    if annotation is float:  # as for type checkers, an integer is a float
        return lambda x: isinstance(x, float) or type(x) is int
    if annotation is int:
        return lambda x: isinstance(x, int) and not isinstance(x, bool)
    if origin is None:
        return lambda x: isinstance(x, annotation)
    if origin is Literal:
        return lambda x: x in args
    if origin is np.ndarray:
        return lambda x: isinstance(x, np.ndarray)
    if origin is tuple and Ellipsis not in args:
        each = [_checker(arg) for arg in args]
        return lambda x: (
            isinstance(x, tuple)
            and len(x) == len(each)
            and all(fits(item) for fits, item in zip(each, x, strict=True))
        )
    first, *rest = (_checker(arg) for arg in args if arg is not Ellipsis)
    if origin in (typing.Union, types.UnionType):
        return lambda x: first(x) or any(fits(x) for fits in rest)
    if rest:  # a mapping
        return lambda x: (
            isinstance(x, origin)
            and all(map(first, x))
            and all(map(rest[0], x.values()))
        )
    return lambda x: isinstance(x, origin) and all(map(first, x))


@dataclass(frozen=True)
class _Kind:
    """How the objects of a class are saved."""

    name: str
    cls: type
    types: dict[str, Any]
    save: Callable[[Any], dict[str, Any]]
    make: Callable[..., Any]
    ties: dict[str, str]  # the attributes that refer to tied objects
    key: Callable[[Any], Any]  # objects with the same key are stored once

    @functools.cached_property
    def checkers(self) -> dict[str, Callable[[Any], bool]]:
        return {name: _checker(annotation) for name, annotation in self.types.items()}


def _attributes(cls: type) -> dict[str, Any]:
    """Return the attributes that a class declares, with their types."""
    declared = _declared_types(cls, Self=cls)
    if is_dataclass(cls):
        return {field.name: declared[field.name] for field in fields(cls)}
    return {
        name: annotation
        for name, annotation in declared.items()
        if isinstance(  # not what the class itself defines, such as a property
            inspect.getattr_static(cls, name, None),
            (types.NoneType, types.MemberDescriptorType),
        )
    }


@functools.cache
def _kind(name: str) -> _Kind:
    """Return how the objects of a class are saved, given its name in files."""
    cls = _class(name)
    if name in _MADE:
        save, make = _MADE[name]
        parameters = _declared_types(make)
        del parameters["return"]
        return _Kind(name, cls, parameters, save, make, {}, _KEYS.get(name, id))

    declared = _CALLED[name] if name in _CALLED else _attributes(cls)
    caches: set[str] = set()
    optional: dict[str, Any] = {}
    for base in cls.__mro__:
        caches |= _CACHES.get(base.__name__, set())
        optional |= _OPTIONAL.get(base.__name__, {})
    declared = {a: t for a, t in declared.items() if a not in caches} | optional
    attributes = {attribute.lstrip("_"): attribute for attribute in declared}

    def make_unchecked(**values: Any) -> Any:
        obj = cls.__new__(cls)
        for key, item in values.items():
            attribute = attributes[key]
            if item is not None or attribute not in optional:
                object.__setattr__(obj, attribute, item)
        for attribute in caches:
            object.__setattr__(obj, attribute, None)
        return obj

    return _Kind(
        name,
        cls,
        {key: declared[attribute] for key, attribute in attributes.items()},
        lambda x: {key: getattr(x, a, None) for key, a in attributes.items()},
        cls if name in _CALLED else make_unchecked,
        {key: a for key, a in attributes.items() if a.endswith("_ties")},
        _KEYS.get(name, id),
    )


@functools.cache
def _kind_of(cls: type) -> _Kind | None:
    """Return how objects of a class are saved, or None if they cannot be."""
    kind = _kind(cls.__name__) if cls.__name__ in _MODULES else None
    return kind if kind is not None and kind.cls is cls else None


# ---- The converter ----


def encode(root: Any) -> dict[str, Any]:
    """Convert a value and all the objects in it to plain data.

    Parameters
    ----------
    root : object
        The value.

    Returns
    -------
    dict
        The data. The module's docstring describes it.

    Raises
    ------
    TypeError
        If the value contains an object that cannot be saved.
    NotImplementedError
        If it has a part of a cause-effect structure, such as a Φ-fold.
    """
    objects: list[Any] = []
    positions: dict[Any, int] = {}
    alive: list[Any] = []  # an id can be used again once its object is gone
    open_ties: list[tuple[dict[str, Any], str, Any]] = []

    forms: dict[type, Callable[[Any], Any]] = {
        types.NoneType: lambda x: x,
        bool: lambda x: x,
        str: lambda x: x,
        int: lambda x: x if -(2**63) <= x < 2**63 else {"int": hex(x)},
        float: lambda x: x if math.isfinite(x) else {"float": repr(x)},
        tuple: lambda x: [value(item) for item in x],
        list: lambda x: {"list": [value(item) for item in x]},
        set: lambda x: {"set": sorted(map(value, x), key=repr)},
        frozenset: lambda x: {"frozenset": sorted(map(value, x), key=repr)},
        bytes: lambda x: {"bytes": x},
        complex: lambda x: {"complex": [value(x.real), value(x.imag)]},
        Decimal: lambda x: {"decimal": str(x)},
    }

    def value(x: Any) -> Any:
        cls = type(x)
        form = forms.get(cls)
        if form is not None:
            return form(x)
        kind = _kind_of(cls)
        if kind is not None:
            return {kind.name: x.name} if isinstance(x, Enum) else reference(x, kind)
        if hasattr(x, "_not_serializable_message"):
            raise NotImplementedError(x._not_serializable_message())
        if isinstance(x, Mapping):
            return {"dict": [[value(key), value(item)] for key, item in x.items()]}
        if isinstance(x, np.generic) and type(x.item()) in forms:
            return value(x.item())
        raise TypeError(
            f"an object of type {cls.__name__} can't be saved. pyphi.save takes PyPhi's "
            "objects and results, numbers, text, NumPy arrays and pandas DataFrames, "
            "and lists, tuples, sets and dictionaries of these"
        )

    def reference(x: Any, kind: _Kind) -> dict[str, int]:
        key = kind.key(x)
        if key not in positions:
            row: dict[str, Any] = {"type": kind.name}
            for name, item in kind.save(x).items():
                if item is None:
                    continue
                if name in kind.ties and item:
                    open_ties.append((row, name, item))
                else:
                    row[name] = value(item)
            positions[key] = len(objects)
            objects.append(row)
            alive.append(x)
        return {"ref": positions[key]}

    data = value(root)
    # Tied objects refer to each other, so a group comes after its members and is filled
    # in last. The members usually share the group, which is stored once.
    while open_ties:
        row, name, group = open_ties.pop()
        key = (type(group), *map(id, group))
        if key not in positions:
            members = value(group)
            positions[key] = len(objects)
            objects.append(members)
        row[name] = {"ref": positions[key]}
    return {"root": data, "objects": objects}


class UnknownNameError(ValueError):
    """The data names a class or attribute not present in this version of PyPhi."""


def decode(content: dict[str, Any], unit_labels: UnitLabels | None = None) -> Any:
    """Convert the data made by :func:`encode` back to a value.

    Parameters
    ----------
    content : dict
        The data.
    unit_labels : UnitLabels, optional
        Labels to use instead of the saved ones for the same units.

    Returns
    -------
    object
        The value.

    Raises
    ------
    UnknownNameError
        If the data contains a class or an attribute that this version of PyPhi does
        not have.

    Warns
    -----
    PyPhiWarning
        If an attribute has a type different from what the class declares for it.
    """
    made: list[Any] = []
    open_ties: list[tuple[int, _Kind, str, Any]] = []

    def value(x: Any) -> Any:
        cls = type(x)
        if cls is list:
            return tuple([value(i) if type(i) in (list, dict) else i for i in x])
        if cls is not dict:
            return x
        ((mark, data),) = x.items()
        if mark == "ref":
            return made[data]
        if mark in marks:
            return marks[mark](data)
        members = known(mark).cls.__members__
        if data not in members:
            raise UnknownNameError(f"a {mark} called {data!r}")
        return members[data]

    def known(name: Any) -> _Kind:
        if name not in _MODULES:
            raise UnknownNameError(f"objects of the type {name!r}")
        return _kind(name)

    def check(kind: _Kind, name: str, item: Any) -> None:
        if not kind.checkers[name](item):
            warnings.warn(
                f"In this file, the {name} of a {kind.name} is a {type(item).__name__} "
                f"that does not fit the type {kind.types[name]}. If PyPhi wrote the "
                "file, please report this.",
                PyPhiWarning,
                stacklevel=2,
            )

    marks: dict[str, Callable[[Any], Any]] = {
        "list": lambda data: [value(item) for item in data],
        "dict": lambda data: {value(key): value(item) for key, item in data},
        "set": lambda data: {value(item) for item in data},
        "frozenset": lambda data: frozenset([value(item) for item in data]),
        "int": lambda data: int(data, 16),
        "float": float,
        "decimal": Decimal,
        "complex": lambda data: complex(*map(value, data)),
        "bytes": lambda data: base64.b64decode(data) if type(data) is str else data,
    }

    for row in content["objects"]:
        if type(row) is not dict or "type" not in row:
            made.append(value(row))  # a group of tied objects
            continue
        kind = known(row.pop("type"))
        values = {}
        for name in kind.types:
            data = row.pop(name, None)
            if data and name in kind.ties:
                open_ties.append((len(made), kind, name, data))
            else:
                values[name] = value(data)
                check(kind, name, values[name])
        if row:
            raise UnknownNameError(
                f"{kind.name} objects with the attribute {min(row)!r}"
            )
        obj = kind.make(**values)
        if (
            type(obj) is UnitLabels
            and unit_labels is not None
            and unit_labels.unit_indices == obj.unit_indices
        ):
            obj = unit_labels
        made.append(obj)
    for position, kind, name, data in open_ties:
        group = value(data)
        check(kind, name, group)
        object.__setattr__(made[position], kind.ties[name], group)
    return value(content["root"])
