"""``repr`` and ``str`` of a ``Displayable`` are the same card.

``@dataclass`` generates a field-listing ``__repr__`` unless told not to,
which would replace the card for ``repr()`` only. ``Displayable`` guards
against that for every subclass, whether or not the decorator is given
``repr=False``.
"""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil

import pytest

import pyphi
from pyphi.display import Displayable
from pyphi.display.description import Description
from pyphi.display.description import Row
from pyphi.display.description import Section

# Subpackages that need optional dependencies (plotting, the MCP server).
_OPTIONAL = ("pyphi.visualize", "pyphi.mcp")

# Classes that define ``__repr__`` themselves. Each inherits from a builtin
# whose ``__repr__`` precedes ``Displayable``'s in the method resolution
# order, and delegates to ``Displayable.__repr__`` explicitly.
_DELEGATING = {
    ("pyphi.relations", "RelationFace"),
    ("pyphi.relations", "ConcreteRelations"),
}


def _import_library():
    for module in pkgutil.walk_packages(pyphi.__path__, "pyphi."):
        if module.name.startswith(_OPTIONAL) or module.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(module.name)
        except ImportError:
            # A module behind an optional dependency that is not installed.
            continue


def _all_subclasses(cls):
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _all_subclasses(subclass)


def _library_displayables():
    _import_library()
    return sorted(
        {
            cls
            for cls in _all_subclasses(Displayable)
            if cls.__module__.startswith("pyphi.")
        },
        key=lambda cls: (cls.__module__, cls.__qualname__),
    )


def test_every_displayable_uses_the_card_for_repr_and_str():
    classes = _library_displayables()
    # The classes whose ``repr`` was the dataclass field listing.
    names = {cls.__qualname__ for cls in classes}
    assert {
        "AnalysisEstimate",
        "SearchEstimate",
        "MacroSystem",
        "ResultDiff",
        "Explanation",
        "CampaignStatus",
        "ScopeReport",
    } <= names
    overriding = set()
    for cls in classes:
        if (
            cls.__repr__ is not Displayable.__repr__
            or cls.__str__ is not Displayable.__str__
        ):
            overriding.add((cls.__module__, cls.__qualname__))
    assert overriding == _DELEGATING


def _description(title):
    section = Section(rows=(Row("x", 1),))
    return Description(title=title, compact=title, sections=(section,))


def test_dataclass_without_repr_false_keeps_the_card():
    @dataclasses.dataclass(frozen=True)
    class Plain(Displayable):
        x: int = 1

        def _describe(self, verbosity):  # noqa: ARG002
            return _description("Plain")

    obj = Plain()
    assert Plain.__repr__ is Displayable.__repr__
    assert repr(obj) == str(obj)
    assert repr(obj).startswith("╭─ Plain")
    assert "Plain(x=1)" not in repr(obj)


def test_slotted_dataclass_keeps_the_card():
    @dataclasses.dataclass(frozen=True, slots=True)
    class Slotted(Displayable):
        x: int = 1

        def _describe(self, verbosity):  # noqa: ARG002
            return _description("Slotted")

    assert Slotted.__repr__ is Displayable.__repr__
    assert repr(Slotted()).startswith("╭─ Slotted")


def test_subclass_of_a_displayable_dataclass_keeps_the_card():
    @dataclasses.dataclass(frozen=True)
    class Parent(Displayable):
        x: int = 1

        def _describe(self, verbosity):  # noqa: ARG002
            return _description(type(self).__name__)

    @dataclasses.dataclass(frozen=True)
    class Child(Parent):
        y: int = 2

    assert Child.__repr__ is Displayable.__repr__
    assert repr(Child()).startswith("╭─ Child")


def test_own_repr_is_kept():
    @dataclasses.dataclass
    class Own(Displayable):
        x: int = 1

        def __repr__(self):
            return "own repr"

        def _describe(self, verbosity):  # noqa: ARG002
            return _description("Own")

    assert repr(Own()) == "own repr"
    # ``__str__`` was not overridden, so it remains the card.
    assert str(Own()).startswith("╭─ Own")
    # Nothing is placed in the namespace of a class with its own ``__repr__``.
    assert "_repr_pretty_" not in Own.__dict__


def test_repr_inherited_from_another_base_is_kept():
    class Other:
        def __repr__(self):
            return "other repr"

    class Mixed(Other, Displayable):
        def _describe(self, verbosity):  # noqa: ARG002
            return _description("Mixed")

    assert "__repr__" not in Mixed.__dict__
    assert repr(Mixed()) == "other repr"


def test_ipython_pretty_printer_reaches_repr_pretty_of_a_dataclass():
    """IPython uses the first class in the MRO whose namespace has
    ``_repr_pretty_`` or ``__repr__``; a ``__repr__`` placed in the subclass
    namespace must not hide the inherited ``_repr_pretty_``."""
    pretty = pytest.importorskip("IPython.lib.pretty").pretty

    @dataclasses.dataclass(frozen=True)
    class Plain(Displayable):
        x: int = 1

        def _describe(self, verbosity):  # noqa: ARG002
            return Description(
                title="Plain",
                sections=(Section(rows=(Row("x", self.x),)),),
                compact="Plain(compact)",
            )

    obj = Plain()
    assert Plain.__dict__["_repr_pretty_"] is Displayable._repr_pretty_
    assert pretty(obj).startswith("╭─ Plain")
    assert pretty([obj, obj]) == "[Plain(compact), Plain(compact)]"


def test_ipython_pretty_prints_explanations_compactly_inside_containers():
    pretty = pytest.importorskip("IPython.lib.pretty").pretty

    explanation = pyphi.examples.basic_system().sia().explain()
    assert pretty(explanation).startswith("╭─")
    listed = pretty([explanation, explanation])
    assert "╭" not in listed
    assert listed.count(explanation._compact_repr()) == 2


def _self_diff():
    sia = pyphi.examples.basic_system().sia()
    return sia.diff(sia)


@pytest.mark.parametrize(
    "build",
    [
        lambda: pyphi.estimate_analysis(pyphi.examples.basic_substrate()),
        lambda: pyphi.examples.basic_system().sia().explain(),
        _self_diff,
    ],
    ids=["AnalysisEstimate", "Explanation", "ResultDiff"],
)
def test_formerly_field_listing_reprs_are_cards(build):
    obj = build()
    assert repr(obj) == str(obj)
    assert repr(obj).startswith("╭─")
    assert not repr(obj).startswith(type(obj).__name__ + "(")
