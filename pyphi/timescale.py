# timescale.py
"""Transition probabilities and connections over more than one time step.

A TPM describes one step. As a state-by-state matrix, its power Tᵗ describes ``t`` steps
of the same units. For the TPMs of macro units, which combine several units or several
steps into one, see :mod:`pyphi.macro`.
"""

from numbers import Integral

import numpy as np
from scipy.sparse import csc_array
from scipy.sparse.linalg import matrix_power

from . import convert
from . import exceptions
from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import checked_on_probabilities


def _validate_time_scale(time_scale: int) -> int:
    """Return a number of steps as an integer, or raise an error if it is not valid."""
    if isinstance(time_scale, bool) or not isinstance(time_scale, Integral):
        raise ValueError("time_scale must be a nonnegative integer")
    steps = int(time_scale)
    if steps < 0:
        raise ValueError("time_scale must be a nonnegative integer")
    return steps


def sparse(matrix, threshold=0.1):
    """Return whether a matrix has few enough positive entries for sparse arithmetic.

    :func:`run_tpm` uses this to choose between :func:`sparse_time` and
    :func:`dense_time`.

    Parameters
    ----------
    matrix : array_like
        A matrix of nonnegative numbers.
    threshold : float, optional
        The largest fraction of entries that can be positive. The default is 0.1.

    Returns
    -------
    bool
        Whether the fraction of positive entries is at most ``threshold``.
    """
    arr = np.asarray(matrix)
    if arr.size == 0:
        return True
    return bool(np.sum(arr > 0) / arr.size <= threshold)


def sparse_time(tpm, time_scale):
    """Return a state-by-state TPM over several time steps, using sparse arithmetic.

    Parameters
    ----------
    tpm : array_like
        The state-by-state TPM: a square matrix whose entry ``[i, j]`` is the
        probability of going from state ``i`` to state ``j`` in one step.
    time_scale : int
        The number of steps. Must be a nonnegative integer.

    Returns
    -------
    numpy.ndarray
        The matrix of the same shape for ``time_scale`` steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer.
    """
    steps = _validate_time_scale(time_scale)
    power = matrix_power(csc_array(tpm), steps)
    return power.toarray()  # pyright: ignore[reportAttributeAccessIssue]


def dense_time(tpm, time_scale):
    """Return a state-by-state TPM over several time steps, using ordinary arithmetic.

    Parameters
    ----------
    tpm : array_like
        The state-by-state TPM: a square matrix whose entry ``[i, j]`` is the
        probability of going from state ``i`` to state ``j`` in one step.
    time_scale : int
        The number of steps. Must be a nonnegative integer.

    Returns
    -------
    numpy.ndarray
        The matrix of the same shape for ``time_scale`` steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer.
    """
    steps = _validate_time_scale(time_scale)
    return np.linalg.matrix_power(tpm, steps)


def run_tpm(tpm, time_scale):
    """Return the state-by-unit TPM of binary units over several time steps.

    Parameters
    ----------
    tpm : array_like or FactoredTPM
        The TPM for one step. An array has shape ``(2**n, n)`` or ``(2,) * n + (n,)`` for
        ``n`` units.
    time_scale : int
        The number of steps. With 0 steps, every unit stays in its state.

    Returns
    -------
    numpy.ndarray
        The TPM for ``time_scale`` steps, with shape ``(2,) * n + (n,)``. The first ``n``
        axes are the units' current states. The last axis gives each unit's probability
        of being in state 1 after the steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer, or if the TPM does not have one
        of these shapes or has a unit with more than two states.
    pyphi.exceptions.ConditionallyDependentError
        If the units' states after the steps are not independent given the current state.
        No state-by-unit TPM can describe them then.
    FloatingPointError
        If a positive probability is rounded to 0.

    Notes
    -----
    Units that share an input are independent after one step, because the current state
    of that input is given. After two steps they usually are not, if the input's state in
    between is random. In this case, use the state-by-state TPM instead:
    ``dense_time(convert.state_by_unit2state_by_state(tpm), time_scale)``.
    """
    steps = _validate_time_scale(time_scale)
    if isinstance(tpm, FactoredTPM) and any(size != 2 for size in tpm.alphabet_sizes):
        raise ValueError("run_tpm requires a binary state-by-unit TPM")
    if isinstance(tpm, FactoredTPM) and not steps:
        return np.moveaxis(
            np.indices(tpm.alphabet_sizes, dtype=np.float64), 0, -1
        ).copy()
    tpm = np.asarray(tpm)
    if tpm.ndim < 2:
        raise ValueError("run_tpm requires a binary state-by-unit TPM")
    n = tpm.shape[-1]
    if tpm.shape != (2**n, n) and tpm.shape != (2,) * n + (n,):
        raise ValueError("run_tpm requires a binary state-by-unit TPM")
    if steps == 1:
        return np.array(convert.to_multidimensional(tpm), dtype=np.float64, copy=True)
    if steps == 0:
        return np.moveaxis(np.indices((2,) * n, dtype=np.float64), 0, -1).copy()
    sbs_tpm = convert.state_by_unit2state_by_state(tpm)
    power = sparse_time if sparse(sbs_tpm) else dense_time
    iterated = power(sbs_tpm, steps)
    if np.any(iterated == 0) and not np.array_equal(
        iterated > 0, power(sbs_tpm > 0, steps)
    ):
        raise FloatingPointError("Markov power lost positive transition probabilities")
    try:
        factors = convert._binary_marginals(iterated, check_independence=True)
    except exceptions.ConditionallyDependentError as exc:
        raise exceptions.ConditionallyDependentError(
            f"the TPM iterated by {steps} steps is not conditionally "
            "independent, so it cannot be expressed in state-by-unit form. "
            "Use the state-by-state form instead: "
            "dense_time(convert.state_by_unit2state_by_state(tpm), time_scale)."
        ) from exc
    return checked_on_probabilities(factors)


def run_cm(cm, time_scale):
    """Return which units are connected by paths of a given number of connections.

    Parameters
    ----------
    cm : array_like
        The connectivity matrix.
    time_scale : int
        The number of connections in a path, which is the number of time steps.

    Returns
    -------
    numpy.ndarray
        A matrix whose entry ``[i, j]`` is 1 if a path of exactly ``time_scale``
        connections leads from unit ``i`` to unit ``j``, and 0 if not. A path can pass
        through a unit more than once. The matrix has the data type of ``cm``. With 0
        steps it is the identity matrix.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer or the matrix is not square.
    """
    steps = _validate_time_scale(time_scale)
    cm = np.asarray(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("connectivity matrix must be square")
    # NumPy uses boolean matrix multiplication for boolean operands, and
    # matrix_power uses repeated squaring.
    return np.linalg.matrix_power(cm.astype(bool), steps).astype(cm.dtype)
