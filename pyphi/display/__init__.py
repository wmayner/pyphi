# pyright: strict
"""How results are shown when they are printed or displayed in a notebook.

Each result class describes itself as a
:class:`~pyphi.display.description.Description`, which is then turned into text
or HTML. To choose how much is shown, set
``config.infrastructure.repr_verbosity`` to one of the levels ``LOW``,
``MEDIUM``, ``HIGH``, ``FULL`` or ``PROVENANCE``; see
:class:`~pyphi.display.mixin.Displayable`.
"""

from pyphi.display.description import Description
from pyphi.display.description import Inline
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.description import capped_table
from pyphi.display.description import system_phi_label
from pyphi.display.description import tone_of
from pyphi.display.mixin import FULL
from pyphi.display.mixin import HIGH
from pyphi.display.mixin import LOW
from pyphi.display.mixin import MEDIUM
from pyphi.display.mixin import PROVENANCE
from pyphi.display.mixin import Displayable

__all__ = [
    "FULL",
    "HIGH",
    "LOW",
    "MEDIUM",
    "PROVENANCE",
    "Description",
    "Displayable",
    "Inline",
    "Row",
    "Section",
    "Table",
    "capped_table",
    "system_phi_label",
    "tone_of",
]
