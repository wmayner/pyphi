# pyright: strict
# warnings.py
"""The warnings that PyPhi gives.

Most of them are a :class:`PyPhiWarning`, so one filter hides them::

    import warnings

    warnings.filterwarnings("ignore", category=pyphi.warnings.PyPhiWarning)

The others use one of Python's own categories, such as the ``RuntimeWarning`` for
two ways to compute the same value that disagree.

:doc:`/reference/errors` explains what each one means.
"""


class PyPhiWarning(UserWarning):
    """Something about a result or a request that needs attention.

    The message explains the issue. Examples include candidate systems excluded
    by a search and states never observed when estimating a substrate from data.
    """
