"""How figures name units, states and quantities."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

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


def quantity_label(column: str, df: Any = None) -> str:
    """Return the name of a quantity, for an axis, a legend or a hover text.

    Parameters
    ----------
    column : str
        A column of a table of results. A name that PyPhi doesn't use stays as it is.
    df : pandas.DataFrame, optional
        The table. Its column ``system_phi_symbol`` says whether the integrated
        information of a system is called φₛ or, under IIT 3.0, Φ.

    Returns
    -------
    str
        The name, with its subscripts as HTML.
    """
    label = _QUANTITIES.get(column, str(column))
    if df is not None and "φ_s" in label and "system_phi_symbol" in df:
        used = set(df["system_phi_symbol"].dropna())
        symbols = [
            name for name, symbol in (("φ_s", "φₛ"), ("Φ", "Φ")) if symbol in used
        ]
        label = label.replace("φ_s", " or ".join(symbols) or "φ_s")
    return subscripts(label)


def count(n: int, noun: str) -> str:
    """Return a number of things as text, such as ``"1 state"`` or ``"2 states"``."""
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def state_labels(states: Iterable[Sequence[int]]) -> list[str]:
    """Return states as text for an axis, such as ``"011"``, with the first unit first.

    Commas separate the units if one of them is in a state of two digits.
    """
    states = [tuple(int(value) for value in state) for state in states]
    separator = "," if any(value > 9 for state in states for value in state) else ""
    return [separator.join(map(str, state)) for state in states]


def unit_labels_of(result: Any) -> Any:
    """Return the labels of the units that a result is about, or None if it has none."""
    structure = getattr(result, "ces", None) or result
    for owner in (getattr(structure, "sia", None), structure):
        labels = getattr(owner, "unit_labels", None)
        if labels is not None:
            return labels
    find = getattr(getattr(structure, "distinctions", structure), "_unit_labels", None)
    return find() if callable(find) else None
