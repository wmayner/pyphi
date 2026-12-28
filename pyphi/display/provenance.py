# pyright: strict
"""How the provenance of a result is shown."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyphi.display.description import Row
from pyphi.display.description import Section

if TYPE_CHECKING:
    from pyphi.provenance import Provenance


def provenance_section(prov: Provenance) -> Section:
    """Return a section with the versions, time and other provenance of a result.

    Parameters
    ----------
    prov : Provenance
        The provenance recorded in the result.

    Returns
    -------
    Section
        A section with a row for each recorded item.
    """
    return Section(
        label="Provenance",
        rows=tuple(Row(label, value) for label, value in prov.display_rows()),
    )
