"""Convert pandas DataFrames to the form in which files store them, and back.

A table is stored as parquet, which needs the ``pyarrow`` package. Parquet has
no row index and turns tuples into lists, so the names of the index levels and
of the columns with tuples are stored with it.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np

from pyphi.exceptions import MissingOptionalDependenciesError

from . import schema

if TYPE_CHECKING:
    import pandas as pd


def dataframe_to_schema(df: pd.DataFrame) -> schema.DataFrameSchema:
    """Convert a DataFrame to its stored form.

    Parameters
    ----------
    df : pandas.DataFrame
        The table. Its index must be the default one or have names for all its
        levels.

    Returns
    -------
    DataFrameSchema
        The table as parquet, with the names of its index levels and tuple
        columns.

    Raises
    ------
    ValueError
        If part of the index has no name.
    MissingOptionalDependenciesError
        If ``pyarrow`` is not installed.
    """
    import pandas as pd

    names = list(df.index.names)
    if names == [None]:
        if not isinstance(df.index, pd.RangeIndex):
            raise ValueError(
                "cannot serialize a DataFrame with an unnamed, non-default index"
            )
        reset = df
        index_columns: tuple[str, ...] = ()
    else:
        if any(name is None for name in names):
            raise ValueError("cannot serialize a DataFrame with unnamed index levels")
        reset = df.reset_index()
        index_columns = tuple(str(name) for name in names)
    tuple_columns = tuple(
        str(column)
        for column in reset.columns
        if reset[column].dtype == object
        and any(isinstance(value, tuple) for value in reset[column])
    )
    require_pyarrow()
    buffer = io.BytesIO()
    reset.to_parquet(buffer, engine="pyarrow", index=False)
    return schema.DataFrameSchema(
        parquet=buffer.getvalue(),
        index_columns=index_columns,
        tuple_columns=tuple_columns,
    )


def require_pyarrow():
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


def _as_tuple(value):
    if value is None:
        return None
    return tuple(x.item() if isinstance(x, np.generic) else x for x in value)


def schema_to_dataframe(struct: schema.DataFrameSchema) -> pd.DataFrame:
    """Convert the stored form of a table back to a DataFrame.

    Parameters
    ----------
    struct : DataFrameSchema
        The stored table.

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
        df = pd.read_parquet(io.BytesIO(struct.parquet), engine="pyarrow")
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        pyarrow.ArrowException,
    ) as error:
        raise ValueError(
            f"a saved table is corrupt ({type(error).__name__}: {error})"
        ) from error
    for column in struct.tuple_columns:
        df[column] = [_as_tuple(value) for value in df[column]]
    if struct.index_columns:
        df = df.set_index(list(struct.index_columns))
        if len(struct.index_columns) == 1:
            df.index = pd.Index(
                df.index, name=struct.index_columns[0], tupleize_cols=False
            )
    return df
