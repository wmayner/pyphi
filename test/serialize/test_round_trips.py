"""Everything that PyPhi can save is the same after loading."""

from __future__ import annotations

import gzip
import importlib
import json
import pkgutil
import typing
import warnings
from collections.abc import Iterator
from contextlib import suppress
from enum import Enum
from itertools import chain
from pathlib import Path
from typing import Any

import pytest

import pyphi
from pyphi import serialize
from pyphi.serializable import Serializable
from pyphi.serialize import convert
from test.compare import differences
from test.serialize import samples

pytestmark = pytest.mark.usefixtures("parquet")

STORED = sorted((Path(__file__).parents[1] / "data/serialize").iterdir())


def check(obj: Any) -> None:
    """Save and load an object in both formats, and compare it with what was loaded."""
    for format in ("json", "msgpack"):
        data = serialize.dumps(obj, format=format)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no value has another type than declared
            loaded = serialize.loads(data, format=format)
        assert list(differences(obj, loaded)) == []
        assert serialize.dumps(loaded, format=format) == data


@pytest.mark.parametrize("compute", samples.COMPUTED, ids=lambda f: f.__name__)
def test_computed_results_are_the_same_after_loading(compute):
    for result in compute():
        check(result)


def test_every_attribute_of_every_class_is_the_same_after_loading():
    check(samples.one_of_each())


# ---- The table of classes ----


def classes_in(annotation: Any) -> set[type]:
    """Return the classes that a type annotation names."""
    if isinstance(annotation, typing.TypeAliasType):
        return classes_in(annotation.__value__)
    if isinstance(annotation, type) and not typing.get_args(annotation):
        return {annotation}
    return set().union(*map(classes_in, typing.get_args(annotation)))


def subclasses(cls: type) -> set[type]:
    return {cls}.union(*map(subclasses, cls.__subclasses__()))


def test_every_class_of_results_can_be_saved():
    for module in pkgutil.walk_packages(pyphi.__path__, "pyphi."):
        if not module.name.endswith("__main__"):
            with suppress(ImportError):  # an optional package is not installed
                importlib.import_module(module.name)
    kinds = list(map(convert._kind, convert._MODULES))
    needed = subclasses(Serializable).union(
        *(classes_in(annotation) for kind in kinds for annotation in kind.types.values())
    )
    needed = {cls for cls in needed if cls.__module__.startswith("pyphi.")}
    missing = {cls.__name__ for cls in needed - {kind.cls for kind in kinds}}
    abstract = {"Relations", "Serializable"}
    parts = {
        "AnalyticalFoldRelations",
        "InducedSubstructure",
        "PhiFold",
        "StructureView",
    }
    assert missing == abstract | parts


# ---- Files written by earlier versions ----


def content(path: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(path.read_bytes()))["content"]


def canonical(content: dict[str, Any]) -> tuple[Any, list[Any]]:
    """Return stored data in a form that every version of PyPhi gives.

    The objects are numbered in the order in which they are found if the attributes of
    each are read alphabetically. Tables are left out, because their bytes depend on the
    version of pyarrow, and so are settings, which later versions can have more of.
    """
    numbers: dict[int, int] = {}
    objects: list[Any] = []

    def visit(data: Any) -> Any:
        if isinstance(data, list):
            return list(map(visit, data))
        if not isinstance(data, dict):
            return data
        if data.keys() != {"ref"}:
            names = sorted(data.keys() - {"parquet", "options"})
            return {name: visit(data[name]) for name in names}
        old = data["ref"]
        if old not in numbers:
            new = numbers[old] = len(objects)
            objects.append(None)
            objects[new] = visit(content["objects"][old])
        return {"ref": numbers[old]}

    return visit(content["root"]), objects


def settings(content: dict[str, Any]) -> set[str]:
    """Return each stored setting with its value, as text."""

    def lines(data: Any, path: str) -> Iterator[str]:
        if isinstance(data, dict) and "dict" in data:
            for name, value in data["dict"]:
                yield from lines(value, f"{path}.{name}")
        else:
            yield f"{path} = {json.dumps(data)}"

    rows = [row for row in content["objects"] if "options" in row]
    return set(chain.from_iterable(lines(row["options"], "config") for row in rows))


@pytest.mark.parametrize("path", STORED, ids=lambda path: path.name)
def test_stored_files_lose_nothing(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = serialize.load(path)
    before, after = content(path), json.loads(serialize.dumps(loaded))["content"]
    assert canonical(before) == canonical(after)
    assert settings(before) <= settings(after)
    table = samples.one_of_each()["DataFrame"]
    assert list(differences(table, loaded["DataFrame"])) == []


def test_stored_files_have_every_class_and_attribute():
    """``samples.py`` says how to store new classes and attributes."""
    stored: dict[str, set[str]] = {name: set() for name in convert._MODULES}
    text = ""
    for path in STORED:
        for row in content(path)["objects"]:
            if isinstance(row, dict) and "type" in row:
                stored[row["type"]] |= row.keys()
        text += json.dumps(content(path))
    for kind in map(convert._kind, convert._MODULES):
        if issubclass(kind.cls, Enum):
            new = {
                x.name for x in kind.cls if json.dumps({kind.name: x.name}) not in text
            }
        else:
            new = kind.types.keys() - stored[kind.name]
        assert not new, (
            f"{kind.name} has {new}, which no stored file has; see samples.py"
        )
