# pyright: strict
# warnings.py
"""The warnings that PyPhi gives.

Most of them are a :class:`PyPhiWarning`, so one filter hides them::

    import warnings

    warnings.filterwarnings("ignore", category=pyphi.warnings.PyPhiWarning)

The others use one of Python's own categories, such as the ``FutureWarning`` for
an option name from PyPhi 1.x.

:doc:`/reference/errors` says what each one means.
"""

from . import exceptions


class PyPhiWarning(UserWarning):
    """Something about a result or a request that needs attention.

    The message says what. Examples are an approximate choice between ties,
    candidate systems that a search left out, and states that were never
    observed when a substrate was estimated from data. The other classes here
    are subclasses.
    """


class MechanismFallbackWarning(PyPhiWarning):
    """The minimum partition of a mechanism is found by evaluating every partition.

    This happens if a faster search cannot prove its answer. The result is still
    exact, but it can take much longer. Nothing needs to be done.
    """


class StateTieFallbackWarning(PyPhiWarning):
    """A choice between tied states of a system depends on the order of its units.

    PyPhi normally compares tied states in a way that does not depend on the
    order. If more than 5,040 orders of the units are equivalent, or the TPM is
    too large, it uses a simpler comparison. This warning means that the simpler
    comparison could not tell the states apart, so PyPhi took the first. The
    choice can change Φ. Repeat the analysis with the units in another order
    before relying on the result.
    """


class MissingOptionalDependenciesWarning(PyPhiWarning):
    """An optional package is not installed.

    PyPhi does not use this warning. It raises
    :class:`~pyphi.exceptions.MissingOptionalDependenciesError` instead.
    """

    MSG = exceptions.MissingOptionalDependenciesError.MSG
