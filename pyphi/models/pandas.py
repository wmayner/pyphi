# models/pandas.py
"""Conversion of results to pandas tables and dictionaries."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import fields
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy as np

from pyphi import distribution
from pyphi.direction import Direction
from pyphi.utils import all_states

if TYPE_CHECKING:
    import pandas as pd

    from pyphi.labels import UnitLabels


def try_to_dict(obj: object) -> dict[str, Any] | object:
    """Return ``obj.to_dict()`` if the object has that method, otherwise ``obj``."""
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return obj


class ToDictMixin:
    """Base class that adds ``to_dict()`` to a data class.

    The dictionary has the public fields and the properties that are listed in
    ``_dict_properties``.
    """

    _dict_properties: ClassVar[tuple[str, ...]] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the attributes of the object as a dictionary.

        Attributes that have a ``to_dict()`` method are converted too.
        """
        names = [f.name for f in fields(self) if not f.name.startswith("_")]  # pyright: ignore[reportArgumentType]
        return {
            name: try_to_dict(getattr(self, name))
            for name in (*names, *self._dict_properties)
        }


def unit_names(
    units: Iterable[int] | None, unit_labels: UnitLabels | None
) -> tuple[int | str, ...] | None:
    """Return the labels of some units, or their indices if they have no labels.

    Returns ``None`` if ``units`` is ``None``.
    """
    if units is None:
        return None
    return tuple(units) if unit_labels is None else unit_labels.coerce_to_labels(units)


_BUILT_IN = frozenset({str, bool, int, float, type(None)})


def _plain(value: Any) -> Any:
    if type(value) in _BUILT_IN:
        return value
    if isinstance(value, Direction):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, (tuple, list, np.ndarray)):
        return tuple(map(_plain, value))
    return value


def plain_record(**values: Any) -> dict[str, Any]:
    """Return a row of a table with values of built-in types, so that it can be saved.

    φ values and NumPy's numbers become Python numbers, directions become strings, and
    lists and arrays become tuples.
    """
    return {name: _plain(value) for name, value in values.items()}


_DISTRIBUTION_COLUMNS = ["direction", "kind", "purview", "state", "probability"]

_SIDE_NUMBERS = (
    "phi",
    "state_margin",
    "intrinsic_specification",
    "intrinsic_differentiation",
)
# The columns with numbers that can be missing.
NUMERIC_COLUMNS = frozenset(
    {
        *_SIDE_NUMBERS,
        *(f"{side}_{name}" for side in ("cause", "effect") for name in _SIDE_NUMBERS),
        "normalized_phi",
        "signed_phi",
        "signed_normalized_phi",
        "pre_specificity_phi",
        "intrinsic_information",
        "integrated_fraction",
        "partition_margin",
        "purview_margin",
        "exclusion_margin",
        "big_phi",
        "n_distinctions",
        "sum_phi_d",
        "sum_phi_r",
        "composition_gap_upper_bound",
        "composition_search_nodes",
        "composition_search_work",
    }
)


def records_to_frame(
    rows: Iterable[Mapping[str, Any]],
    index: str | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Return a table with one row for each record.

    A missing number is recorded as NaN, even if its column has no other numeric
    values. Tables from different results therefore share the same column dtypes
    and can be concatenated.

    Parameters
    ----------
    rows : Iterable[Mapping[str, Any]]
        The records, each a mapping from column name to value.
    index : str, optional
        A column to use as the index. By default the rows are numbered.
    columns : list[str], optional
        The columns, in order. Give them so that a table without rows still has
        its columns. By default they are taken from the records.

    Returns
    -------
    pandas.DataFrame
        The table.
    """
    import pandas as pd

    frame = pd.DataFrame(
        list(rows), columns=None if columns is None else pd.Index(columns)
    )
    for name in NUMERIC_COLUMNS.intersection(frame.columns):
        if frame[name].dtype == object:
            frame[name] = frame[name].astype(float)
    if index is not None:
        frame = frame.set_index(index)
    return frame


def state_multiindex(unit_labels, indices, alphabet=None) -> pd.MultiIndex:
    """Return an index of all the states of some units, with a level for each unit.

    Parameters
    ----------
    unit_labels : UnitLabels
        The labels of the units, which name the levels.
    indices : tuple[int, ...]
        The indices of the units.
    alphabet : Sequence[int], optional
        The number of states of each of them. By default, two.

    Returns
    -------
    pandas.MultiIndex
        The states, in little-endian order: the state of the first unit changes
        fastest.
    """
    import pandas as pd

    spec = alphabet if alphabet is not None else len(indices)
    states = list(all_states(spec))
    names = list(unit_labels.coerce_to_labels(indices))
    return pd.MultiIndex.from_tuples(states, names=names)


def distribution_rows(
    direction, kind, purview, repertoire, unit_labels=None
) -> list[dict[str, Any]]:
    """Return one record for each state of a repertoire, with its probability.

    Parameters
    ----------
    direction : Direction
        The direction of the repertoire.
    kind : str
        A name for the repertoire, such as ``"repertoire"`` or
        ``"unconstrained"``.
    purview : tuple[int, ...]
        The indices of the units in the purview.
    repertoire : numpy.ndarray or None
        The repertoire.
    unit_labels : UnitLabels, optional
        Labels to give the purview by. By default it is given by unit index.

    Returns
    -------
    list[dict[str, Any]]
        Records with the keys ``direction``, ``kind``, ``purview``, ``state``,
        and ``probability``. The list is empty if ``repertoire`` is ``None`` or
        a single number.
    """
    if repertoire is None:
        return []
    repertoire = np.asarray(repertoire)
    if repertoire.ndim == 0:
        return []
    if repertoire.ndim == len(purview):
        alphabet = list(repertoire.shape)
    else:
        alphabet = [repertoire.shape[i] for i in purview]
    flat = distribution.flatten(repertoire)
    assert flat is not None
    states = list(all_states(alphabet)) if alphabet else [()]
    names = unit_names(purview, unit_labels)
    direction_label = str(direction)
    return [
        {
            "direction": direction_label,
            "kind": kind,
            "purview": names,
            "state": tuple(state),
            "probability": float(prob),
        }
        for state, prob in zip(states, flat, strict=True)
    ]


class ToPandasMixin:
    """Base class of results that can be converted to a pandas table.

    Subclasses implement ``_pandas_record()``, which returns the row of a single
    object, or ``_to_pandas()``, which returns the table of a collection or a
    distribution.
    """

    def to_pandas(self) -> pd.DataFrame:
        """Return the result as a table.

        Returns
        -------
        pandas.DataFrame
            One row for a single object, so that the tables of several can be
            joined with :func:`pandas.concat`. For a collection or a distribution,
            one row for each element or state. Mechanisms, purviews, and systems
            (``subset``) are tuples of unit labels. ``unit_indices`` has the
            indices of the units instead.
        """
        return self._to_pandas()

    def _to_pandas(self) -> pd.DataFrame:
        return records_to_frame([self._pandas_record()])

    def _pandas_record(self) -> Mapping[str, Any]:
        raise NotImplementedError(type(self).__name__)
