"""Show PyPhi's configuration options with their defaults and descriptions.

The page of configuration options runs this file in a hidden cell::

    %run ../_ext/option_reference.py

:func:`options` then shows the options with the given names. Each description is the
string below the option in the source code of :class:`~pyphi.conf.settings.Settings`.
:func:`check_complete` fails the build if the page leaves out an option.
"""

import ast
import inspect
import re
from collections.abc import Mapping
from itertools import pairwise

from IPython.display import Markdown
from IPython.display import display

from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings

_shown = set()


def descriptions():
    """Return the string below each option, by the option's name."""
    body = ast.parse(inspect.getsource(Settings)).body[0].body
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


def options(*names):
    """Show the options with these names."""
    text = descriptions()
    items = []
    for name in names:
        default = OPTIONS[name].default
        if isinstance(default, Mapping):
            default = dict(default)
        shown = repr(default).replace("'", '"')
        items.append(f"`{name}` `{shown}`\n: {markdown(text[name])}\n")
    _shown.update(names)
    display(Markdown("\n".join(items)))


def check_complete():
    """Raise an error if the page leaves out an option."""
    if missing := OPTIONS.keys() - _shown:
        raise RuntimeError(f"options missing from the page: {sorted(missing)}")
