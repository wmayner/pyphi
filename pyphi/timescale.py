# timescale.py
"""Markov powers of micro TPMs and their connectivity matrices.

The power Tᵗ advances dynamics on the same micro state space.
See :mod:`pyphi.macro` for the coarse-grained TPMs of Marshall et al.
"""

from numbers import Integral

import numpy as np
from scipy.sparse import csc_matrix

from . import convert
from . import exceptions
from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import checked_on_probabilities
from .core.tpm.factored import probability_tolerance


def _validate_time_scale(time_scale: int) -> int:
    """Validate that ``time_scale`` is a nonnegative integer (not bool)."""
    if isinstance(time_scale, bool) or not isinstance(time_scale, Integral):
        raise ValueError("time_scale must be a nonnegative integer")
    steps = int(time_scale)
    if steps < 0:
        raise ValueError("time_scale must be a nonnegative integer")
    return steps


def sparse(matrix, threshold=0.1):
    """Return whether ``matrix`` is sparse enough to benefit from a
    scipy sparse matrix power: at most ``threshold`` of its entries are
    nonzero."""
    arr = np.asarray(matrix)
    if arr.size == 0:
        return True
    return bool(np.sum(arr > 0) / arr.size <= threshold)


def sparse_time(tpm, time_scale):
    """Raise a sparse state-by-state TPM to ``time_scale``.

    Parameters
    ----------
    tpm : array-like
        A state-by-state TPM.
    time_scale : int
        The number of steps. Must be a nonnegative integer.

    Returns
    -------
    np.ndarray
        The TPM advanced by ``time_scale`` steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer.
    """
    steps = _validate_time_scale(time_scale)
    sparse_tpm = csc_matrix(tpm)
    return csc_matrix(sparse_tpm**steps).toarray()


def dense_time(tpm, time_scale):
    """Raise a dense state-by-state TPM to ``time_scale``.

    Parameters
    ----------
    tpm : array-like
        A state-by-state TPM.
    time_scale : int
        The number of steps. Must be a nonnegative integer.

    Returns
    -------
    np.ndarray
        The TPM advanced by ``time_scale`` steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer.
    """
    steps = _validate_time_scale(time_scale)
    return np.linalg.matrix_power(tpm, steps)


def run_tpm(tpm, time_scale):
    """Compute a Markov power on the same binary micro state space.

    Parameters
    ----------
    tpm : np.ndarray or FactoredTPM
        A binary state-by-unit TPM with shape ``(2**n, n)`` or
        ``(2, ..., 2, n)`` for n nodes.
    time_scale : int
        The number of steps to run the TPM.

    Returns
    -------
    np.ndarray
        The state-by-unit TPM advanced by ``time_scale`` steps.

    Raises
    ------
    ValueError
        If ``time_scale`` is not a nonnegative integer or the input does not
        have a binary state-by-unit shape.
    pyphi.exceptions.ConditionallyDependentError
        If the iterated dynamics are not conditionally independent, so
        no state-by-unit TPM can represent them. Iterating typically
        introduces conditional dependence between nodes that share inputs,
        even though the single-step TPM is conditionally independent by
        construction.

    Notes
    -----
    The TPM is converted to state-by-state form and raised to the
    ``time_scale`` power there, then converted back. A scipy sparse matrix
    power (:func:`sparse_time`) is used when the :func:`sparse` heuristic,
    evaluated on the state-by-state matrix actually being raised to a power,
    returns true — i.e. when at most 10% of its entries are nonzero — and a
    dense power (:func:`dense_time`) otherwise.

    See :mod:`pyphi.macro` for the coarse-grained TPMs of Marshall et al.
    """
    steps = _validate_time_scale(time_scale)
    if isinstance(tpm, FactoredTPM) and any(size != 2 for size in tpm.alphabet_sizes):
        raise ValueError("run_tpm requires a binary state-by-unit TPM")
    tol = probability_tolerance()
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
        factors = convert._binary_marginals(iterated, tolerance=tol)
    except exceptions.ConditionallyDependentError as exc:
        raise exceptions.ConditionallyDependentError(
            f"the TPM iterated by {steps} steps is not conditionally "
            "independent, so it cannot be expressed in state-by-unit form. "
            "Use the state-by-state form instead: "
            "dense_time(convert.state_by_unit2state_by_state(tpm), time_scale)."
        ) from exc
    return checked_on_probabilities(factors)


def run_cm(cm, time_scale):
    """Iterate a connectivity matrix the specified number of steps.

    Boolean matrix multiplication tracks whether a directed path of exactly
    ``time_scale`` steps exists between each pair of micro nodes.

    Parameters
    ----------
    cm : np.ndarray
        A connectivity matrix.
    time_scale : int
        The nonnegative number of steps to run.

    Returns
    -------
    np.ndarray
        The connectivity matrix at the new timescale, with the input dtype.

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
