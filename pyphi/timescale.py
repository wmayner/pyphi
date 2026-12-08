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


def sparse(matrix, threshold=0.1):
    """Return whether ``matrix`` is sparse enough to benefit from a
    scipy sparse matrix power: at most ``threshold`` of its entries are
    nonzero."""
    return np.sum(matrix > 0) / matrix.size <= threshold


def sparse_time(tpm, time_scale):
    sparse_tpm = csc_matrix(tpm)
    return (sparse_tpm**time_scale).toarray()


def dense_time(tpm, time_scale):
    return np.linalg.matrix_power(tpm, time_scale)


def run_tpm(tpm, time_scale):
    """Compute a Markov power on the same binary micro state space.

    Parameters
    ----------
    tpm : np.ndarray or FactoredTPM
        A binary state-by-node TPM with shape ``(2**n, n)`` or
        ``(2, ..., 2, n)`` for n nodes.
    time_scale : int
        The number of steps to run the TPM.

    Returns
    -------
    np.ndarray
        The state-by-node TPM advanced by ``time_scale`` steps.

    Raises
    ------
    ValueError
        If the input does not have a binary state-by-node shape.
    pyphi.exceptions.ConditionallyDependentError
        If the iterated dynamics are not conditionally independent, so
        no state-by-node TPM can represent them. Iterating typically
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
    if isinstance(tpm, FactoredTPM) and any(size != 2 for size in tpm.alphabet_sizes):
        raise ValueError("run_tpm requires a binary state-by-node TPM")
    tpm = np.asarray(tpm)
    if tpm.ndim < 2:
        raise ValueError("run_tpm requires a binary state-by-node TPM")
    n = tpm.shape[-1]
    if tpm.shape != (2**n, n) and tpm.shape != (2,) * n + (n,):
        raise ValueError("run_tpm requires a binary state-by-node TPM")
    sbs_tpm = convert.state_by_node2state_by_state(tpm)
    if sparse(sbs_tpm):
        iterated = sparse_time(sbs_tpm, time_scale)
    else:
        iterated = dense_time(sbs_tpm, time_scale)
    sbn_tpm = convert.state_by_state2state_by_node(iterated)
    # Converting back to state-by-node form assumes conditional independence;
    # verify the round trip so conditional dependence introduced by iteration
    # is never silently discarded.
    if not np.allclose(convert.state_by_node2state_by_state(sbn_tpm), iterated):
        raise exceptions.ConditionallyDependentError(
            f"the TPM iterated by {time_scale} steps is not conditionally "
            "independent, so it cannot be expressed in state-by-node form. "
            "Use the state-by-state form instead: "
            "dense_time(convert.state_by_node2state_by_state(tpm), time_scale)."
        )
    return sbn_tpm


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
    if isinstance(time_scale, bool) or not isinstance(time_scale, Integral):
        raise ValueError("time_scale must be a nonnegative integer")
    steps = int(time_scale)
    if steps < 0:
        raise ValueError("time_scale must be a nonnegative integer")
    cm = np.asarray(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("connectivity matrix must be square")
    # NumPy uses boolean matrix multiplication for boolean operands, and
    # matrix_power uses repeated squaring.
    return np.linalg.matrix_power(cm.astype(bool), steps).astype(cm.dtype)
