"""The docstrings of the package describe the parameters that its functions take."""

import importlib
import inspect
import pkgutil
import re
import types

import pyphi

SECTION = re.compile(r"^Parameters\n-+\n(.*?)(?=^\w[^\n]*\n-{3,}\n|\Z)", re.M | re.S)
# The constructor of a frozenset takes its elements by position, under any name.
SETS = {"Relation", "ConcreteRelations"}


def public_callables():
    """Yield the public functions, classes and methods that PyPhi defines."""
    for info in pkgutil.walk_packages(pyphi.__path__, "pyphi."):
        if info.name.endswith("__main__"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ModuleNotFoundError:  # It needs an optional package.
            continue
        for name, value in vars(module).items():
            if name.startswith("_") or getattr(value, "__module__", "") != info.name:
                continue
            if isinstance(value, types.FunctionType | type):
                yield f"{info.name}.{name}", value
            if isinstance(value, type):
                for attribute, method in vars(value).items():
                    if not attribute.startswith("_") and inspect.isfunction(method):
                        yield f"{info.name}.{name}.{attribute}", method


def documented_parameters(value):
    section = SECTION.search(inspect.getdoc(value) or "")
    lines = re.findall(r"^\S.*$", section[1], re.M) if section else []
    names = (name for line in lines for name in line.partition(" : ")[0].split(","))
    return {name.strip().lstrip("*") for name in names}


def test_a_docstring_describes_the_parameters_of_the_signature():
    wrong = {}
    for name, value in public_callables():
        documented = documented_parameters(value)
        if documented and name.rpartition(".")[2] not in SETS:
            parameters = inspect.signature(value).parameters
            required = set(parameters) - {"self", "args", "kwargs"}
            if documented - set(parameters) or required - documented:
                wrong[name] = documented ^ required
    assert wrong == {}
