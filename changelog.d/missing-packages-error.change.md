Every function that needs an optional package raises a
`pyphi.exceptions.MissingOptionalDependenciesError` if it is not installed. `to_xarray()`,
the Dask backends and the earth mover's distance used to raise a plain `ImportError` or
`ModuleNotFoundError`. The new error is a kind of both.
