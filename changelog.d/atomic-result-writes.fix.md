`pyphi.save` now replaces a checkpoint only after the new file is complete.
Concurrent experiment writers in `pyphi.provenance` publish distinct files on
filesystems supporting hard links. Experiment JSON data and metadata reject
NaN and infinities. Use NPZ or Parquet for nonfinite array or table values.
NPZ files exclude pickled objects on every supported NumPy version.
