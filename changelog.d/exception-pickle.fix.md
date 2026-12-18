`NotAComplex` and `BoundViolationError` keep their class, message, and
attributes when pickled, copied, or raised across a `ProcessPoolExecutor`
worker boundary.
