"""The Displayable mixin: the single site that reads repr_verbosity."""

from __future__ import annotations

from typing import Any

from pyphi.conf import config
from pyphi.display.description import Description
from pyphi.display.render import render

LOW = 0
MEDIUM = 1
HIGH = 2
FULL = 3  # HIGH plus all mathematical content (e.g. RIA/MICE cut grids)
PROVENANCE = 4  # FULL plus the provenance metadata section


def _verbosity() -> int:
    return config.infrastructure.repr_verbosity


class Displayable:
    """Provides ``repr`` / ``str`` / HTML from a subclass ``_describe()`` hook.

    Verbosity policy (read from ``config.infrastructure.repr_verbosity``):

    - ``LOW`` (0): the one-line compact form only.
    - ``MEDIUM`` (1): the full card minus expensive embedded TPM grids
      (e.g. a ``Substrate``'s TPM, a ``System``'s conditioned cause/effect
      TPMs — which require computing marginals).
    - ``HIGH`` (2, the default): everything in the standard card.
    - ``FULL`` (3): the card plus all mathematical content (e.g. the
      cut-matrix grid for an RIA/MICE partition).
    - ``PROVENANCE`` (4): ``FULL`` plus a provenance section recording how,
      when, and by what code the result was computed.

    ``_describe(verbosity)`` honors this: it returns a compact-only
    ``Description`` at ``LOW`` (so no heavy sections are built) and gates
    embedded TPM grids behind ``HIGH``.

    Notes
    -----
    ``repr`` and ``str`` of a subclass are the same card, including when the
    subclass is a dataclass declared without ``repr=False``. The
    :func:`~dataclasses.dataclass` decorator generates a ``__repr__`` that
    lists the fields unless the class body already defines one, so a
    subclass that inherits ``__repr__`` from this class has it placed in its
    own namespace when it is created, before the decorator runs. A subclass
    that defines ``__repr__`` itself, or inherits it from another class,
    keeps its own.

    IPython's pretty printer uses the first class in the method resolution
    order whose namespace holds ``_repr_pretty_`` or ``__repr__``, so
    ``_repr_pretty_`` is placed in the subclass namespace together with
    ``__repr__``; otherwise the latter would hide the former.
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

    def __repr__(self) -> str:
        verbosity = _verbosity()
        description = self._describe(verbosity)
        if verbosity == LOW and description.compact is not None:
            return description.compact
        return render(description, backend="ascii", verbosity=verbosity)

    __str__ = __repr__

    def _compact_repr(self) -> str:
        """A one-line summary suitable for embedding in another object's repr.

        Describes at ``LOW`` so the compact form is produced without building
        the (potentially expensive) full card. Returns the description's
        ``compact`` form when defined, otherwise the title.
        """
        description = self._describe(LOW)
        return (
            description.compact if description.compact is not None else description.title
        )

    def _repr_html_(self) -> str:
        verbosity = _verbosity()
        description = self._describe(verbosity)
        if verbosity == LOW and description.compact is not None:
            # Match __repr__: a compact leaf, not a full card, at LOW.
            description = Description(
                title=description.title, compact=description.compact
            )
        return render(description, backend="html", verbosity=verbosity)

    def _repr_pretty_(self, p, cycle: bool) -> None:
        """IPython's pretty printer: the card on its own, the compact form
        inside a container, so a list of results prints one line per item.
        """
        if cycle or len(p.stack) > 1:
            p.text(self._compact_repr())
        else:
            p.text(repr(self))

    def _repr_mimebundle_(self, **kwargs) -> dict[str, str]:  # noqa: ARG002
        return {"text/plain": str(self), "text/html": self._repr_html_()}
