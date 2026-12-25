# pyright: strict
# warnings.py
"""PyPhi warnings."""

from . import exceptions


class PyPhiWarning(UserWarning):
    """Class for PyPhi warnings."""


class MechanismFallbackWarning(PyPhiWarning):
    """An exact mechanism MIP search is falling back to partition enumeration."""


class MissingOptionalDependenciesWarning(PyPhiWarning):
    """Warn about missing dependencies."""

    MSG = exceptions.MissingOptionalDependenciesError.MSG
