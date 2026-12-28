# pyright: strict
"""Conversion of a description of a result to text or HTML."""

from pyphi.display.description import Description
from pyphi.display.render import ascii as _ascii
from pyphi.display.render import html as _html

_BACKENDS = {"ascii": _ascii.render, "html": _html.render}


def render(description: Description, backend: str = "ascii", verbosity: int = 2) -> str:
    """Return a description as text or HTML.

    Parameters
    ----------
    description : Description
        What to show.
    backend : str, optional
        ``"ascii"`` for text or ``"html"`` for HTML.
    verbosity : int, optional
        The level of detail for which the description was made. Neither backend
        uses it.

    Returns
    -------
    str
        The text or HTML.
    """
    return _BACKENDS[backend](description, verbosity)
