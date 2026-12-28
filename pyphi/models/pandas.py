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

if TYPE_CHECKING:
    import pandas as pd


def try_to_dict(obj: object) -> dict[str, Any] | object:
    """Return ``obj.to_dict()`` if the object has that method, otherwise ``obj``."""
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return obj


class ToDictFromExplicitAttrsMixin:
    """Base class that adds ``to_dict()``, for the attributes in ``_dict_attrs``."""

    _dict_attrs: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return the main attributes of the object as a dictionary.

        Attributes that have a ``to_dict()`` method are converted too.
        """
        if hasattr(self, "_dict_attrs"):
            return {attr: try_to_dict(getattr(self, attr)) for attr in self._dict_attrs}
        raise NotImplementedError("no `_dict_attrs` attribute")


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


_DISTRIBUTION_COLUMNS = ["direction", "kind", "purview", "state", "probability"]


def records_to_frame(
    rows: Iterable[Mapping[str, Any]],
    index: str | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Return a table with one row for each record.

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

    from pyphi.utils import all_states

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
        Records with the keys ``direction``, ``kind``, ``purview``, ``state`` and
        ``probability``. The list is empty if ``repertoire`` is ``None`` or a
        single number.
    """
    from pyphi import distribution
    from pyphi.utils import all_states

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
    if unit_labels is None:
        purview_labels: tuple[Any, ...] = tuple(purview)
    else:
        purview_labels = tuple(unit_labels.coerce_to_labels(purview))
    direction_label = str(direction)
    return [
        {
            "direction": direction_label,
            "kind": kind,
            "purview": purview_labels,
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
            one row for each element or state. Mechanisms and purviews are tuples
            of labels. Systems, in the columns ``subset`` and ``unit_indices``,
            are tuples of unit indices.
        """
        return self._to_pandas()

    def _to_pandas(self) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame([dict(self._pandas_record())])

    def _pandas_record(self) -> Mapping[str, Any]:
        raise NotImplementedError(type(self).__name__)
