Sweeps and other results with a table can be saved without the extra `parquet`. Only
`pyphi.provenance.save_data(..., format="parquet")` needs it.

`pyphi.save` keeps pandas tables as they are, including the index of a part of a table, names
that aren't text, and columns with nested tuples, sets or arrays. For a column of a type that it
can't keep, such as `category`, it raises an error with the name of the column.
