# pyright: strict
# warnings.py
"""The warnings that PyPhi gives.

Most of them are a :class:`PyPhiWarning`, so one filter hides them::

    import warnings

    warnings.filterwarnings("ignore", category=pyphi.warnings.PyPhiWarning)

The others use one of Python's own categories, such as the ``RuntimeWarning`` for
two ways to compute the same value that disagree.

:doc:`/reference/errors` says what each one means.
"""


class PyPhiWarning(UserWarning):
    """Something about a result or a request that needs attention.

    The message says what. Examples are candidate systems that a search left out,
    and states that were never observed when a substrate was estimated from data.
    """
