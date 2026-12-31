# convert.py
"""Conversion functions.

See the documentation on PyPhi :ref:`tpm-conventions` for information on the
different representations that these functions convert between.
"""

import logging
from functools import lru_cache
from math import log2
from numbers import Integral

import numpy as np

from .cache.policy import _FunctoolsCacheAdapter
from .cache.registry import register as _register_cache
from .numerics import relatively_close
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

    Raises
    ------
    ValueError
        If ``i`` or ``number_of_nodes`` is not a nonnegative integer, or if
        ``i`` is outside the range of states for ``number_of_nodes`` binary
        units.

    Examples
    --------
    >>> number_of_nodes = 5
    >>> le_index2state(1, number_of_nodes)
    (1, 0, 0, 0, 0)
    >>> number_of_nodes = 8
    >>> le_index2state(7, number_of_nodes)
    (1, 1, 1, 0, 0, 0, 0, 0)
    """
    if isinstance(number_of_nodes, bool) or not isinstance(number_of_nodes, Integral):
        raise ValueError(
            f"number_of_nodes must be a nonnegative integer; got {number_of_nodes!r}"
        )
    n_units = int(number_of_nodes)
    if n_units < 0:
        raise ValueError(
            f"number_of_nodes must be a nonnegative integer; got {number_of_nodes!r}"
        )
    if isinstance(i, bool) or not isinstance(i, Integral):
        raise ValueError(f"state index must be a nonnegative integer; got {i!r}")
    idx = int(i)
    limit = 1 << n_units
    if not 0 <= idx < limit:
        raise ValueError(
            f"the states of {n_units} binary units have the numbers 0 to "
            f"{limit - 1}; got {idx}"
        )
    return tuple((idx >> n) & 1 for n in range(n_units))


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

    Raises
    ------
    ValueError
        If ``i`` or ``number_of_nodes`` is not a nonnegative integer, or if
        ``i`` is outside the range of states for ``number_of_nodes`` binary
        units.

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


def _letter_sums(rows):
    """Sum each row of a state-by-state table over the states of each letter.

    Parameters
    ----------
    rows : np.ndarray
        A C-contiguous float64 array of shape ``(r, 2**n)`` with columns in
        little-endian order.

    Returns
    -------
    np.ndarray
        A complex array of shape ``(n, r)``. For each unit and row, the real
        part is the probability of OFF and the imaginary part that of ON.

    Notes
    -----
    Neighboring columns differ only in the lowest unit, so adding them in
    pairs sums that unit out. All units share these partial sums, which takes
    about ``3 * 2**n`` additions per row where separate sums take
    ``n * 2**n``. Viewing a pair as one complex number keeps its two letters
    apart while the units above are summed out of both.

    Every result is a balanced sum of nonnegative terms. No entry takes part
    in more than ``n - 1`` additions, each rounded once, so to first order the
    relative error is at most ``(n - 1) * 2**-53``. A letter is zero only if
    all its entries are. The depth matters most for nearly deterministic
    units: the error of the common letter counts the roundings of its one
    dominant entry, and is compared with the rare letter in
    :func:`~pyphi.core.tpm.factored.checked_on_probabilities`.

    Each step adds two strided views of whole tables. NumPy runs these as a
    single inner loop. Reducing or gathering row by row costs a separate
    inner loop per row and unit, which takes longer than the additions.
    """
    table = rows
    pairs = rows.view(complex)[np.newaxis]
    while pairs.shape[-1] > 1:
        units, count, width = pairs.shape
        halved = np.empty((units + 1, count, width // 2), dtype=complex)
        np.add(pairs[..., ::2], pairs[..., 1::2], out=halved[:units])
        # The table without its lowest unit supplies the next unit's pairs.
        table = np.add(table[:, ::2], table[:, 1::2], out=halved[units].view(np.float64))
        pairs = halved
    return pairs[..., 0]


def _is_independent(rows, letters, rtol):
    """Whether each row is the product of its letters' probabilities.

    The support of a nonnegative row is contained in the Cartesian product
    of its projections. Equal cardinalities therefore establish equality
    of support, even where multiplying positive entries would underflow.
    """
    count = len(rows)
    letters = letters.view(np.float64).reshape(-1, count, 2).transpose(0, 2, 1)
    support = np.count_nonzero(letters, axis=1).prod(axis=0)
    joint = np.ones((1, count))
    with np.errstate(under="ignore"):
        for letter in letters:
            joint = (letter[:, np.newaxis] * joint).reshape(-1, count)
        close = relatively_close(joint.T, rows, rtol).all(axis=1)
    return close & (support == np.count_nonzero(rows, axis=1))


def _binary_marginals(tpm, *, tolerance=None):
    """Sum both letters directly and optionally check independence.

    Parameters
    ----------
    tpm : np.ndarray
        A square state-by-state TPM in little-endian order.
    tolerance : float, optional
        Require every row to equal the product of its marginals, in support
        and within this relative tolerance.

    Returns
    -------
    np.ndarray
        The probabilities of both letters, with shape ``(2,) * n + (n, 2)``.

    Raises
    ------
    pyphi.exceptions.ConditionallyDependentError
        If a ``tolerance`` is given and a row fails the comparison.
    """
    states = tpm.shape[0]
    n = states.bit_length() - 1
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    factors = np.empty((n, states, 2))
    pairs = factors.view(complex)[..., 0]
    # Bound the working set independently of the number of rows.
    batch = max(1, (1 << 18) // states)
    for start in range(0, states, batch):
        rows = np.ascontiguousarray(tpm[start : start + batch], dtype=np.float64)
        letters = _letter_sums(rows)
        pairs[:, start : start + batch] = letters
        if tolerance is None:
            continue
        independent = _is_independent(
            rows, letters, max(tolerance, n * np.finfo(float).eps)
        )
        if not independent.all():
            from .exceptions import ConditionallyDependentError

            row = start + int(independent.argmin())
            raise ConditionallyDependentError(
                f"the state-by-state TPM is not conditionally independent "
                f"at row {row} (input state {le_index2state(row, n)}): "
                "the product of the marginals changes the support or relative "
                "probability of a next state. Keep the joint transition law "
                "or model the common cause explicitly. See "
                "https://pyphi.readthedocs.io/en/latest/theory/conditional-independence.html"
            )
    return factors.transpose(1, 0, 2).reshape((2,) * n + (n, 2), order="F")


@lru_cache(maxsize=4)
def _binary_projection(n):
    """Columns for the row total followed by each little-endian ON sum."""
    states = np.arange(1 << n)[:, None]
    projection = np.ones((1 << n, n + 1))
    projection[:, 1:] = (states >> np.arange(n)) & 1
    projection.setflags(write=False)
    return projection


_register_cache(_FunctoolsCacheAdapter("convert.binary_projection", _binary_projection))


def _exact_binary_projection(tpm, n):
    """Project exactly normalized fixed-point rows, or decline the whole table.

    Adding one and subtracting it again preserves a probability exactly
    when it is a multiple of 2⁻⁵². Every nonnegative partial sum on this
    grid is exact up to two. A sum that exceeds one cannot round back to
    one, so an exact row total of one certifies every subset sum in any
    addition order. In particular 1 − ON recovers OFF exactly, including
    zero. Other tables need both letters summed independently.
    """
    # Reject ordinary floating-point rows before allocating a large temporary.
    first = tpm[0]
    if not ((first + 1.0) - 1.0 == first).all():
        return None
    rounded = tpm + 1.0
    rounded -= 1.0
    if not (rounded == tpm).all() or tpm.min() < 0:
        return None
    result = tpm @ _binary_projection(n)
    if not (result[:, 0] == 1.0).all():
        return None
    return result[:, 1:]


def state_by_state2state_by_unit(tpm):
    """Convert a state-by-state TPM to a state-by-unit TPM.

    .. danger::
        A single state-by-unit TPM can represent many distinct
        nondeterministic state-by-state TPMs. The mapping is made one-to-one by
        assuming that the state-by-state TPM is conditionally independent, as
        this function does. **If the given TPM is not conditionally
        independent, the conditional dependencies are silently lost.**
        A small OFF tail that an ON-only array would distort raises a
        ``ValueError``. Pass the original
        square array directly to ``Substrate`` to check independence and
        retain both letters.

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
    # Above eight units the grid check spills out of cache and dense
    # matrix multiplication can cost more than the balanced reduction.
    if 5 <= N <= 8:
        exact = _exact_binary_projection(tpm, N)
        if exact is not None:
            return exact.reshape((2,) * N + (N,), order="F")
    from .core.tpm.factored import checked_on_probabilities

    return checked_on_probabilities(_binary_marginals(tpm))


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

    # Nondeterministic binary factors double the number of reachable
    # states. Detect underflow even when the rounded row still sums to 1.
    expected = 1 << np.count_nonzero((sbn_2d > 0) & (sbn_2d < 1), axis=1)
    if not np.array_equal(np.count_nonzero(sbs, axis=1), expected):
        raise FloatingPointError(
            "Joint conversion lost positive transition probabilities"
        )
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
