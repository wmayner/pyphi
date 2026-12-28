All of PyPhi's exceptions are in `pyphi.exceptions`. `ConfigurationError`,
`UnregisteredValueError`, `MeasureNotCompatibleError` and `BoundViolationError` used to be
in the modules that raise them. `ConfigurationError` can still be imported from
`pyphi.conf`. A `MeasureNotCompatibleError` is now a `ValueError`, like the other errors
about arguments.
