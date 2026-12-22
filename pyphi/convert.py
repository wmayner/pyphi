# convert.py
"""Conversion functions.

See the documentation on PyPhi :ref:`tpm-conventions` for information on the
different representations that these functions convert between.
"""

import logging
from math import log2

import numpy as np

from .utils import assume_integer

# Create a logger for this module.
log = logging.getLogger(__name__)


def reverse_bits(i, n):
    """Reverse the bits of the ``n``-bit decimal number ``i``.

    Examples
    --------
    >>> reverse_bits(12, 7)
    24
    >>> reverse_bits(0, 1)
    0
    >>> reverse_bits(1, 2)
    2
    """
    if n < 0:
        raise ValueError(f"bit width n must be non-negative; got {n}")
    result = 0
    for _ in range(n):
        result = (result << 1) | (i & 1)
        i >>= 1
    return result


def be2le(i, n):
    """Convert between big-endian and little-endian for indices in
    ``range(n)``.
    """
    return reverse_bits(i, n)


le2be = be2le


def units2indices(nodes):
    """Convert nodes to a tuple of their indices."""
    return tuple(n.index for n in nodes) if nodes else ()


def units2state(nodes):
    """Convert nodes to a tuple of their states."""
    return tuple(n.state for n in nodes) if nodes else ()


def state2be_index(state):
    """Convert a PyPhi state-tuple to a decimal index using the big-endian
    convention.

    Parameters
    ----------
    state : tuple[int]
        A state-tuple where the *i*-th element gives the state of the *i*-th
        node.

    Returns
    -------
    int
        A decimal integer corresponding to a substrate state under the
        big-endian convention.

    Examples
    --------
    >>> state2be_index((1, 0, 0, 0, 0))
    16
    >>> state2be_index((1, 1, 1, 0, 0, 0, 0, 0))
    224
    """
    index = 0
    for node_state in state:
        bit = int(node_state)
        if bit not in (0, 1):
            raise ValueError(
                f"state entries must be binary (0 or 1); got {node_state!r}"
            )
        index = (index << 1) | bit
    return index


def state2le_index(state):
    """Convert a PyPhi state-tuple to a decimal index using the little-endian
    convention.

    Parameters
    ----------
    state : tuple[int]
        A state-tuple where the *i*-th element gives the state of the *i*-th
        node.

    Returns
    -------
    int
        A decimal integer corresponding to a substrate state under the
        little-endian convention.

    Examples
    --------
    >>> state2le_index((1, 0, 0, 0, 0))
    1
    >>> state2le_index((1, 1, 1, 0, 0, 0, 0, 0))
    7
    """
    index = 0
    for shift, node_state in enumerate(state):
        bit = int(node_state)
        if bit not in (0, 1):
            raise ValueError(
                f"state entries must be binary (0 or 1); got {node_state!r}"
            )
        index |= bit << shift
    return index


def le_index2state(i, number_of_nodes):
    """Convert a decimal integer to a PyPhi state-tuple using the little-endian
    convention.

    The output is the reverse of :func:`be_index2state`.

    Parameters
    ----------
    i : int
        A decimal integer corresponding to a substrate state under the
        little-endian convention.
    number_of_nodes : int
        The number of nodes in the system.

    Returns
    -------
    tuple[int]
        A state-tuple where the *i*-th element gives the state of the *i*-th
        node.

    Examples
    --------
    >>> number_of_nodes = 5
    >>> le_index2state(1, number_of_nodes)
    (1, 0, 0, 0, 0)
    >>> number_of_nodes = 8
    >>> le_index2state(7, number_of_nodes)
    (1, 1, 1, 0, 0, 0, 0, 0)
    """
    return tuple((i >> n) & 1 for n in range(number_of_nodes))


def be_index2state(i, number_of_nodes):
    """Convert a decimal integer to a PyPhi state-tuple using the big-endian
    convention, in which the most-significant bit corresponds to the
    lowest-index node.

    The output is the reverse of :func:`le_index2state`.

    Parameters
    ----------
    i : int
        A decimal integer corresponding to a substrate state under the
        big-endian convention.
    number_of_nodes : int
        The number of nodes in the system.

    Returns
    -------
    tuple[int]
        A state-tuple where the *i*-th element gives the state of the *i*-th
        node.

    Examples
    --------
    >>> number_of_nodes = 5
    >>> be_index2state(1, number_of_nodes)
    (0, 0, 0, 0, 1)
    >>> number_of_nodes = 8
    >>> be_index2state(7, number_of_nodes)
    (0, 0, 0, 0, 0, 1, 1, 1)
    """
    return le_index2state(i, number_of_nodes)[::-1]


def be2le_state_by_state(tpm):
    """Convert a state-by-state TPM from big-endian to little-endian or vice
    versa.

    Parameters
    ----------
    tpm : np.ndarray
        A state-by-state TPM.

    Returns
    -------
    np.ndarray
        The state-by-state TPM in the other indexing format.

    Examples
    --------
    >>> tpm = np.arange(16).reshape([4, 4])
    >>> be2le_state_by_state(tpm)
    array([[ 0,  2,  1,  3],
           [ 8, 10,  9, 11],
           [ 4,  6,  5,  7],
           [12, 14, 13, 15]])
    """
    tpm = np.asarray(tpm)
    if tpm.ndim != 2 or tpm.shape[0] != tpm.shape[1]:
        raise ValueError(
            f"state-by-state TPM must be a 2-D square array; got shape {tpm.shape}"
        )
    N = tpm.shape[0]
    n = assume_integer(log2(N))
    perm = np.arange(N, dtype=np.intp)
    rev = np.zeros(N, dtype=np.intp)
    for _ in range(n):
        rev = (rev << 1) | (perm & 1)
        perm >>= 1
    return tpm[np.ix_(rev, rev)]


le2be_state_by_state = be2le_state_by_state


def to_multidimensional(tpm):
    """Reshape a state-by-unit TPM to the multidimensional form.

    See documentation for the :class:`~pyphi.substrate.Substrate` object for
    more information on TPM formats.
    """
    # Cast to float np.array
    tpm = np.array(tpm, dtype=float)
    # Get the number of nodes in the previous state
    n_prev = assume_integer(log2(np.prod(tpm.shape[:-1])))
    # Get the number of nodes in the next state
    n_next = tpm.shape[-1]
    # Reshape. We use Fortran ordering here so that the rows use the
    # little-endian convention (least-significant bits correspond to low-index
    # nodes). Note that this does not change the actual memory layout (C- or
    # Fortran-contiguous), so there is no performance loss.
    return tpm.reshape([2] * n_prev + [n_next], order="F")


def to_2dimensional(tpm):
    """Reshape a state-by-unit TPM to the 2-dimensional form.

    See :ref:`tpm-conventions` and documentation for the
    :class:`~pyphi.substrate.Substrate` object for more information on TPM
    representations.
    """
    # Cast to float np.array
    tpm = np.array(tpm, dtype=float)
    # Get the number of previous states
    S = int(np.prod(tpm.shape[:-1]))
    # Get the number of next states
    N = int(tpm.shape[-1])
    # Reshape
    return tpm.reshape([S, N], order="F")


def state_by_state2state_by_unit(tpm):
    """Convert a state-by-state TPM to a state-by-unit TPM.

    .. danger::
        A single state-by-unit TPM can represent many distinct
        nondeterministic state-by-state TPMs. The mapping is made one-to-one by
        assuming that the state-by-state TPM is conditionally independent, as
        this function does. **If the given TPM is not conditionally
        independent, the conditional dependencies are silently lost.**

    .. note::
        The rows and columns of the state-by-state TPM are assumed to follow
        the little-endian convention, and the rows of the resulting
        state-by-unit TPM also follow the little-endian convention. See the
        PyPhi documentation on :ref:`tpm-conventions` for more information.

    Parameters
    ----------
    tpm : list[list] or np.ndarray
        A square state-by-state TPM with row and column indices following the
        little-endian convention.

    Returns
    -------
    np.ndarray
        A state-by-unit TPM, with row indices following the little-endian
        convention.

    Examples
    --------
    >>> tpm = np.array([[0.5, 0.5, 0.0, 0.0],
    ...                 [0.0, 1.0, 0.0, 0.0],
    ...                 [0.0, 0.2, 0.0, 0.8],
    ...                 [0.0, 0.3, 0.7, 0.0]])
    >>> state_by_state2state_by_unit(tpm)
    array([[[0.5, 0. ],
            [1. , 0.8]],
    <BLANKLINE>
           [[1. , 0. ],
            [0.3, 0.7]]])
    """
    # Cast to float np.ndarray.
    tpm = np.asarray(tpm, dtype=float)
    if tpm.ndim != 2 or tpm.shape[0] != tpm.shape[1]:
        raise ValueError(
            f"state-by-state TPM must be a 2-D square array; got shape {tpm.shape}"
        )
    # Get the number of states from the length of one side of the TPM.
    S = tpm.shape[-1]
    # Get the number of nodes from the number of states.
    N = assume_integer(log2(S))
    if N == 0:
        return np.empty((0,), dtype=float)
    # Column n has 1 in rows corresponding to next states where node n is ON
    # under the little-endian convention.
    node_on = (
        (np.arange(S, dtype=np.intp)[:, None] >> np.arange(N, dtype=np.intp)) & 1
    ).astype(float)
    # Sum probabilities over next states where each node is ON via a single
    # matrix multiply, then reshape into multidimensional little-endian form.
    sbn_2d = tpm @ node_on
    return sbn_2d.reshape((2,) * N + (N,), order="F")


def state_by_unit2state_by_state(sbn):
    """Convert a state-by-unit TPM to a state-by-state TPM.

    .. important::
        A nondeterministic state-by-unit TPM can have more than one
        representation as a state-by-state TPM. The mapping is made one-to-one
        by assuming the TPMs to be conditionally independent, so **this
        function returns the corresponding conditionally independent
        state-by-state TPM.**

    .. note::
        The rows of the state-by-unit TPM are assumed to follow the
        little-endian convention. The rows and columns of the resulting
        state-by-state TPM both follow the little-endian convention. See the
        PyPhi documentation on :ref:`tpm-conventions` for more information.

    Parameters
    ----------
    sbn : list[list] or np.ndarray
        A state-by-unit TPM with row indices following the little-endian
        convention.

    Returns
    -------
    np.ndarray
        A state-by-state TPM, with both row and column indices following the
        little-endian convention.

    Examples
    --------
    >>> tpm = np.array([[1, 1, 0],
    ...                 [0, 0, 1],
    ...                 [0, 1, 1],
    ...                 [1, 0, 0],
    ...                 [0, 0, 1],
    ...                 [1, 0, 0],
    ...                 [1, 1, 1],
    ...                 [1, 0, 1]])
    >>> state_by_unit2state_by_state(tpm)
    array([[0., 0., 0., 1., 0., 0., 0., 0.],
           [0., 0., 0., 0., 1., 0., 0., 0.],
           [0., 0., 0., 0., 0., 0., 1., 0.],
           [0., 1., 0., 0., 0., 0., 0., 0.],
           [0., 0., 0., 0., 1., 0., 0., 0.],
           [0., 1., 0., 0., 0., 0., 0., 0.],
           [0., 0., 0., 0., 0., 0., 0., 1.],
           [0., 0., 0., 0., 0., 1., 0., 0.]])
    >>> tpm = np.array([[0.1, 0.3, 0.7],
    ...                 [0.3, 0.9, 0.2],
    ...                 [0.3, 0.9, 0.1],
    ...                 [0.2, 0.8, 0.5],
    ...                 [0.1, 0.7, 0.4],
    ...                 [0.4, 0.3, 0.6],
    ...                 [0.4, 0.3, 0.1],
    ...                 [0.5, 0.2, 0.1]])
    >>> state_by_unit2state_by_state(tpm)
    array([[0.189, 0.021, 0.081, 0.009, 0.441, 0.049, 0.189, 0.021],
           [0.056, 0.024, 0.504, 0.216, 0.014, 0.006, 0.126, 0.054],
           [0.063, 0.027, 0.567, 0.243, 0.007, 0.003, 0.063, 0.027],
           [0.08 , 0.02 , 0.32 , 0.08 , 0.08 , 0.02 , 0.32 , 0.08 ],
           [0.162, 0.018, 0.378, 0.042, 0.108, 0.012, 0.252, 0.028],
           [0.168, 0.112, 0.072, 0.048, 0.252, 0.168, 0.108, 0.072],
           [0.378, 0.252, 0.162, 0.108, 0.042, 0.028, 0.018, 0.012],
           [0.36 , 0.36 , 0.09 , 0.09 , 0.04 , 0.04 , 0.01 , 0.01 ]])
    >>> tpm = np.array([[1],
    ...                 [0]])
    >>> state_by_unit2state_by_state(tpm)
    array([[0., 1.],
           [1., 0.]])
    >>> tpm = np.array([[[[0.5, 0.5]]]])
    >>> state_by_unit2state_by_state(tpm)
    array([[0.25, 0.25, 0.25, 0.25]])
    """
    # First convert to multidimensional form
    sbn = to_multidimensional(sbn)

    # Squeeze all but the last axis (i.e., the node axis), since for a
    # single-node system that axis will be a singleton but we want to keep
    # it.
    squeeze_axes = tuple(i for i in range(sbn.ndim - 1) if sbn.shape[i] == 1)
    sbn = sbn.squeeze(axis=squeeze_axes)

    # Get the number of previous and next nodes
    n_prev = sbn.ndim - 1
    n_next = sbn.shape[-1]

    # Reshape rows in little-endian (Fortran) order: shape (2**n_prev, n_next).
    sbn_2d = sbn.reshape((1 << n_prev, n_next), order="F")

    # Build the conditional joint distribution across next-state nodes
    # incrementally in little-endian column order (node 0 varies fastest).
    sbs = np.ones((1 << n_prev, 1), dtype=sbn_2d.dtype)
    for i in range(n_next):
        p_on = sbn_2d[:, i : i + 1]
        sbs = np.concatenate((sbs * (1.0 - p_on), sbs * p_on), axis=1)

    return sbs


# The short names PyPhi 1.x defined for these functions.
_SHORT_NAMES = {
    "b2l": "be2le",
    "l2b": "le2be",
    "l2s": "le_index2state",
    "b2s": "be_index2state",
    "s2l": "state2le_index",
    "s2b": "state2be_index",
    "b2l_sbs": "be2le_state_by_state",
    "l2b_sbs": "le2be_state_by_state",
    "to_md": "to_multidimensional",
    "to_2d": "to_2dimensional",
    "sbn2sbs": "state_by_unit2state_by_state",
    "sbs2sbn": "state_by_state2state_by_unit",
}


def __getattr__(name: str):
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _SHORT_NAMES:
        message += f". PyPhi 2.0 replaced it with `{_SHORT_NAMES[name]}`"
    raise AttributeError(message)
