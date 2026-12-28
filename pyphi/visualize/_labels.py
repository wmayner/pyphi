"""How figures name units, states and quantities."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Mapping
from numbers import Real
from typing import Any

from pyphi.display.numbers import format_count
from pyphi.display.render.html import subscripts

# The columns of result tables, with the symbols of the cards. ``φ_s`` stands for the
# integrated information of a system, which IIT 3.0 calls ``Φ``.
_QUANTITIES = {
    "phi": "φ_s",
    "signed_phi": "signed φ_s",
    "normalized_phi": "normalized φ_s",
    "signed_normalized_phi": "signed normalized φ_s",
    "cause_phi": "φ_c",
    "effect_phi": "φ_e",
    "intrinsic_information": "ii(s)",
    "big_phi": "Φ",
    "n_distinctions": "number of distinctions",
    "sum_phi_d": "Σφ_d",
    "sum_phi_r": "Σφ_r",
    "partition_margin": "partition margin",
    "cause_state_margin": "cause-state margin",
    "effect_state_margin": "effect-state margin",
}


def quantity_label(column: str, system_phi: str = "φ_s") -> str:
    """Return the name of a quantity, for an axis, a legend or a hover text.

    Parameters
    ----------
    column : str
        A column of a table of results. A name that PyPhi doesn't use stays as it is.
    system_phi : str, optional
        The symbol of the integrated information of a system: ``"φ_s"``, or ``"Φ"``
        under IIT 3.0.

    Returns
    -------
    str
        The name, with its subscripts as HTML.
    """
    return subscripts(_QUANTITIES.get(column, column).replace("φ_s", system_phi))


def system_phi_of(df: Any) -> str:
    """Return the symbol of the integrated information of the systems in a table.

    It is ``"φ_s or Φ"`` if the table has results of IIT 4.0 and of IIT 3.0.
    """
    if "system_phi_symbol" not in df:
        return "φ_s"
    symbols = sorted(df["system_phi_symbol"].dropna().unique(), reverse=True)
    return " or ".join(symbols).replace("φₛ", "φ_s") or "φ_s"


def hover_text(heading: str, values: Mapping[str, Any]) -> str:
    """Return a heading, and a line for each value that isn't missing, as HTML."""
    lines = [f"<b>{heading}</b>"]
    for symbol, value in values.items():
        name = subscripts(symbol)
        if isinstance(value, Real):
            if not math.isnan(value):
                lines.append(f"{name} = {value:.4g}")
        elif value is not None:
            lines.append(f"{name}: {value}")
    return "<br>".join(lines)


def count(n: int, noun: str = "", plural: str | None = None) -> str:
    """Return a number of things as text, such as ``"1 state"`` or ``"2,000 states"``.

    From 10¹² on, it is rounded.
    """
    noun = noun if n == 1 or not noun else plural or f"{noun}s"
    return f"{format_count(n)} {noun}".rstrip()


def number(value: float, sign: str = "-") -> str:
    """Return a number with three significant figures, such as ``"−0.0188"``.

    With ``sign="+"``, a positive number has a plus sign.
    """
    # Adding 0 turns -0.0 into 0.0.
    return f"{value + 0.0:{sign}.3g}".replace("-", "−")


def state_labels(states: Iterable[Iterable[Any]]) -> list[str]:
    """Return states as text for an axis, such as ``"011"``, with the first unit first.

    Commas separate the units if the state of one of them has several characters.
    """
    names = [[str(value) for value in state] for state in states]
    separator = "," if any(len(name) > 1 for state in names for name in state) else ""
    return [separator.join(state) for state in names]


def unit_labels_of(result: Any) -> Any:
    """Return the labels of the units that a result is about, or None if it has none."""
    structure = getattr(result, "ces", None) or result
    for owner in (getattr(structure, "sia", None), structure):
        labels = getattr(owner, "unit_labels", None)
        if labels is not None:
            return labels
    find = getattr(getattr(structure, "distinctions", structure), "_unit_labels", None)
    return find() if callable(find) else None
