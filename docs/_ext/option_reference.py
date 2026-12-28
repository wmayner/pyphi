"""Show PyPhi's configuration options with their defaults and descriptions.

The page of configuration options runs this file in a hidden cell::

    %run ../_ext/option_reference.py

:func:`options` then shows options of one configuration class. Each description is the
string below the option in the source code of its class. :func:`check_complete` fails the
build if the page leaves out an option.
"""

import ast
import dataclasses
import inspect
import re
from itertools import pairwise

from IPython.display import Markdown
from IPython.display import display

from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig

_CLASSES = (IITConfig, ActualCausationConfig, InfrastructureConfig, NumericsConfig)

_shown = set()


def descriptions(cls):
    """Return the string below each field of a dataclass, by the field's name."""
    body = ast.parse(inspect.getsource(cls)).body[0].body
    return {
        field.target.id: ast.literal_eval(text.value)
        for field, text in pairwise(body)
        if isinstance(field, ast.AnnAssign) and isinstance(text, ast.Expr)
    }


def markdown(text):
    """Convert the roles and code of a reStructuredText paragraph to MyST Markdown."""
    text = " ".join(text.split())
    text = re.sub(r":(\w+):`([^`]+)`", r"{\1}`\2`", text)
    return re.sub(r"``([^`]+)``", r"`\1`", text)


def options(cls, *names):
    """Show the options ``names`` of a configuration class, or all of them."""
    defaults = cls()
    text = descriptions(cls)
    items = []
    for name in names or [field.name for field in dataclasses.fields(cls)]:
        default = repr(getattr(defaults, name)).replace("'", '"')
        items.append(f"`{name}` `{default}`\n: {markdown(text[name])}\n")
        _shown.add((cls, name))
    display(Markdown("\n".join(items)))


def check_complete():
    """Raise an error if the page leaves out an option."""
    fields = {(cls, field.name) for cls in _CLASSES for field in dataclasses.fields(cls)}
    missing = sorted(name for _, name in fields - _shown)
    if missing:
        raise RuntimeError(f"options missing from the page: {missing}")
