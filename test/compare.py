"""Compare two objects completely, including what their ``==`` leaves out."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import fields
from dataclasses import is_dataclass
from decimal import Decimal
from enum import Enum
from itertools import chain
from typing import Any

import numpy as np
import pandas as pd

from pyphi import serialize
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.labels import UnitLabels
from pyphi.serialize import convert

_UNSHARED = {tuple, list, dict, set, frozenset, float, ConfigSnapshot, UnitLabels}
_ATOMS = (type(None), bool, int, str, bytes, complex, Decimal, Enum, np.generic)

# Attributes that an object fills in when they are needed.
_LAZY = {
    "_canonical_hash",
    "_inferred_cm",
    "_num_relations_cached",
    "_sum_phi_cached",
    "_sum_phi_scaled_cached",
    "_views",
}.union(*convert._CACHES.values())


def _attributes(x: Any) -> dict[str, Any]:
    """Return an object's attributes, without those that follow from the others."""
    names = set(getattr(x, "__dict__", ()))
    if is_dataclass(x):
        names |= {field.name for field in fields(x)}
    for cls in type(x).__mro__:
        slots = vars(cls).get("__slots__", ())
        names |= {slots} if isinstance(slots, str) else set(slots)
    return {
        name: getattr(x, name)
        for name in sorted(names - _LAZY)
        if not name.startswith("__")
        and hasattr(x, name)
        and not isinstance(
            inspect.getattr_static(type(x), name, None), functools.cached_property
        )
    }


def _parts(x: Any) -> dict[str, Any]:
    """Return what an object consists of, with a name for each part."""
    if isinstance(x, np.ndarray):
        flags = {name: x.flags[name] for name in ("F_CONTIGUOUS", "WRITEABLE")}
        return {"dtype": x.dtype.str, "shape": x.shape, "data": x.tobytes(), **flags}
    if isinstance(x, pd.DataFrame):
        types = {"types": list(map(str, x.dtypes)), "names": list(x.index.names)}
        return x.to_dict("split") | types
    if isinstance(x, ConfigSnapshot):
        return asdict(x)
    parts = _attributes(x)
    items: Any = ()
    if isinstance(x, float):
        parts["value"] = float.__repr__(x)
    elif isinstance(x, Mapping):
        items = chain.from_iterable(x.items())
    elif isinstance(x, (set, frozenset)):
        items = sorted(x, key=serialize.dumps)
    elif isinstance(x, (list, tuple)):
        items = x
    return parts | {f"[{i}]": item for i, item in enumerate(items)}


def differences(
    a: Any, b: Any, *, sharing: bool = True, path: str = "it", _seen: Any = None
) -> Iterator[str]:
    """Describe each difference between two objects.

    Types, every bit of numbers and arrays, the order of dictionaries, ties, settings
    and all other attributes are compared.

    Parameters
    ----------
    a, b : object
        The objects.
    sharing : bool, optional
        Whether one object that occurs several times in ``a`` must also be one object
        in ``b``. Lists, dictionaries, sets, settings and labels are exempt.
    path : str, optional
        The name of the objects in the descriptions.
    """
    seen = {} if _seen is None else _seen
    if type(a) is not type(b):
        yield f"{path}: {type(a).__name__} and {type(b).__name__}"
    elif isinstance(a, _ATOMS):
        if repr(a) != repr(b):
            yield f"{path}: {a!r} and {b!r}"
    elif id(a) in seen:
        if sharing and seen[id(a)][1] is not b:
            yield f"{path}: the same object as before, and another one"
    else:
        if type(a) not in _UNSHARED:
            seen[id(a)] = a, b
        left, right = _parts(a), _parts(b)
        if left.keys() != right.keys():
            yield f"{path}: only one of them has {sorted(left.keys() ^ right.keys())}"
        for name in left.keys() & right.keys():
            inner = f"{path}{'' if name.startswith('[') else '.'}{name}"
            yield from differences(
                left[name], right[name], sharing=sharing, path=inner, _seen=seen
            )
