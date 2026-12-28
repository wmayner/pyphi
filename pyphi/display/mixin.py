"""The base class of everything that PyPhi displays, and the levels of detail."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pyphi.conf import config
from pyphi.display.description import Description
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.render import render

LOW = 0
MEDIUM = 1
HIGH = 2
FULL = 3  # HIGH plus all mathematical content (e.g. RIA/MICE cut grids)
PROVENANCE = 4  # FULL plus how the result was computed


def _verbosity() -> int:
    return config.infrastructure.repr_verbosity


class Displayable:
    """Base class of objects that are printed as a summary in a box.

    ``config.infrastructure.repr_verbosity`` sets how much is shown:

    - ``LOW`` (0): one line, if the class has a one-line form.
    - ``MEDIUM`` (1): the summary, without large tables such as a transition
      probability matrix.
    - ``HIGH`` (2, the default): the full summary.
    - ``FULL`` (3): also details, such as the margin of each choice and the
      connections that the partition of a mechanism cuts.
    - ``PROVENANCE`` (4): also when, how and with which versions of the software
      the result was computed.

    A notebook shows the same content as HTML. In IPython, an object that is
    inside a list or another container is shown on one line.

    Notes
    -----
    A subclass implements ``_describe(verbosity)``, which returns a
    :class:`~pyphi.display.description.Description`. At ``LOW`` it should set only
    the title and the one-line form, and leave out anything slow to compute. The
    provenance is added here for every class with an attribute ``provenance``.

    ``__repr__`` and ``_repr_pretty_`` are copied into each subclass when it is
    created. Without this, the :func:`~dataclasses.dataclass` decorator would
    replace ``__repr__``, and IPython would ignore ``_repr_pretty_``. A subclass
    that defines or inherits another ``__repr__`` keeps it.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        namespace = cls.__dict__
        if "__repr__" in namespace or cls.__repr__ is not Displayable.__repr__:
            return
        cls.__repr__ = Displayable.__repr__
        if (
            "_repr_pretty_" not in namespace
            and cls._repr_pretty_ is Displayable._repr_pretty_
        ):
            cls._repr_pretty_ = Displayable._repr_pretty_

    def _describe(self, verbosity: int) -> Description:
        raise NotImplementedError

    def _card(self, verbosity: int) -> Description:
        """Return the description to show at a level of detail."""
        description = self._describe(verbosity)
        provenance = getattr(self, "provenance", None)
        if verbosity < PROVENANCE or provenance is None:
            return description
        rows = tuple(Row(label, value) for label, value in provenance.display_rows())
        section = Section(label="Provenance", rows=rows)
        return replace(description, sections=(*description.sections, section))

    def __repr__(self) -> str:
        verbosity = _verbosity()
        description = self._card(verbosity)
        if verbosity == LOW and description.compact is not None:
            return description.compact
        return render(description, backend="ascii", verbosity=verbosity)

    __str__ = __repr__

    def _compact_repr(self) -> str:
        """Return a one-line summary, to show the object inside another one."""
        description = self._describe(LOW)
        return (
            description.compact if description.compact is not None else description.title
        )

    def _repr_html_(self) -> str:
        verbosity = _verbosity()
        description = self._card(verbosity)
        if verbosity == LOW and description.compact is not None:
            # Match __repr__: a compact leaf, not a full card, at LOW.
            description = Description(
                title=description.title, compact=description.compact
            )
        return render(description, backend="html", verbosity=verbosity)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """Print the object in IPython: on one line if it is inside a container."""
        if cycle or len(p.stack) > 1:
            p.text(self._compact_repr())
        else:
            p.text(repr(self))

    def _repr_mimebundle_(self, **kwargs) -> dict[str, str]:  # noqa: ARG002
        return {"text/plain": str(self), "text/html": self._repr_html_()}
