The extra `parquet` no longer installs `pyarrow` 25.0.0. With that version, Python crashes if one
thread uses `pandas` or `pyarrow` for the first time and ends, and another thread then saves or
loads a table, such as the result of a sweep. If you have this version, update `pyarrow`.
