"""Convert pandas DataFrames to parquet, the form in which files store them, and back.

This needs the ``pyarrow`` package. Parquet has no row index and turns tuples into lists,
so the names of the index levels and of the columns with tuples are stored beside it.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.exceptions import MissingOptionalDependenciesError

if TYPE_CHECKING:
    import pandas as pd


def require_pyarrow() -> Any:
    """Return the ``pyarrow`` module, which reads and writes parquet.

    Raises
    ------
    MissingOptionalDependenciesError
        If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow
    except ModuleNotFoundError as error:
        raise MissingOptionalDependenciesError(
            MissingOptionalDependenciesError.MSG.format(dependencies="parquet")
        ) from error
    return pyarrow


def table_parts(df: pd.DataFrame) -> dict[str, Any]:
    """Convert a table to what a file stores.

    Parameters
    ----------
    df : pandas.DataFrame
        The table. Its index must be the default one or have names for all its levels.

    Returns
    -------
    dict
        The parameters of :func:`table`.

    Raises
    ------
    ValueError
        If part of the index has no name.
    MissingOptionalDependenciesError
        If ``pyarrow`` is not installed.
    """
    import pandas as pd

    require_pyarrow()
    names = list(df.index.names)
    if names == [None] and isinstance(df.index, pd.RangeIndex):
        names = []
    elif None in names:
        raise ValueError(
            "a DataFrame can't be saved if its index has no name; use df.reset_index() "
            "or df.rename_axis(...)"
        )
    else:
        df = df.reset_index()
    buffer = io.BytesIO()
    df.to_parquet(buffer, engine="pyarrow", index=False)
    return {
        "parquet": buffer.getvalue(),
        "index_columns": tuple(map(str, names)),
        "tuple_columns": tuple(
            str(column)
            for column in df.columns
            if df[column].dtype == object
            and any(isinstance(item, tuple) for item in df[column])
        ),
    }


def _as_tuple(item: Any) -> tuple[Any, ...] | None:
    if item is None:
        return None
    return tuple(x.item() if isinstance(x, np.generic) else x for x in item)


def table(
    parquet: bytes, index_columns: tuple[str, ...], tuple_columns: tuple[str, ...]
) -> pd.DataFrame:
    """Convert what a file stores back to a table.

    Parameters
    ----------
    parquet : bytes
        The table as parquet, without an index.
    index_columns : tuple[str, ...]
        The columns that are levels of the index.
    tuple_columns : tuple[str, ...]
        The columns that hold tuples.

    Returns
    -------
    pandas.DataFrame
        The table, with its original index and column types.

    Raises
    ------
    ValueError
        If the stored table is damaged.
    MissingOptionalDependenciesError
        If ``pyarrow`` is not installed.
    """
    import pandas as pd

    pyarrow = require_pyarrow()
    try:
        df = pd.read_parquet(io.BytesIO(parquet), engine="pyarrow")
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        pyarrow.ArrowException,
    ) as error:
        raise ValueError(
            f"a table in the file is damaged ({type(error).__name__}: {error})"
        ) from error
    for column in tuple_columns:
        df[column] = [_as_tuple(item) for item in df[column]]
    if index_columns:
        df = df.set_index(list(index_columns))
        if len(index_columns) == 1:
            df.index = pd.Index(df.index, name=index_columns[0], tupleize_cols=False)
    return df
