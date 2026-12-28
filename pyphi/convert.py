# convert.py
"""Conversions between the forms of a TPM, and between states and row numbers.

The transition probability matrix (TPM) of ``n`` binary units can be written in
three forms:

- *State-by-unit*, with shape ``(2**n, n)``. Entry ``[i, j]`` is the probability
  that unit ``j`` is in state 1 next when the substrate is in state number
  ``i``.
- *Multidimensional state-by-unit*, with shape ``(2,) * n + (n,)``. These are the
  same probabilities, indexed by the current state itself: ``tpm[1, 0]`` is the
  row for the state ``(1, 0)``.
- *State-by-state*, with shape ``(2**n, 2**n)``. Entry ``[i, j]`` is the
  probability that the substrate goes from state number ``i`` to state number
  ``j``.

States are numbered in little-endian order: the first unit is the least
significant bit, so its state changes fastest from row to row. For two units the
order is ``(0, 0)``, ``(1, 0)``, ``(0, 1)``, ``(1, 1)``. In big-endian order, which
some other software uses, the last unit changes fastest.

:class:`~pyphi.substrate.Substrate` accepts all three forms, so converting a TPM
first is not necessary. See :ref:`tpm-conventions` for more on these forms and
for units with more than two states.
"""

from math import floor
from math import log2
from math import log10

import numpy as np

from .cache import cache
from .core.tpm.factored import checked_on_probabilities
from .core.tpm.factored import checked_state_by_state
from .core.tpm.factored import first_improbable_entry
from .core.tpm.factored import probability_tolerance
from .exceptions import ConditionallyDependentError
from .exceptions import InvalidTPM
from .numerics import relatively_close
from .utils import assume_integer


def reverse_bits(i, n):
    """Reverse the order of the lowest ``n`` bits of an integer.

    Parameters
    ----------
    i : int
        The integer. Bits above the lowest ``n`` are dropped.
    n : int
        The number of bits.

    Returns
    -------
    int
        The integer whose binary digits are those of ``i`` in reverse.

    Raises
    ------
    ValueError
        If ``n`` is negative.

    Examples
    --------
    >>> reverse_bits(12, 7)
    24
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
    """Convert a state's number between big-endian and little-endian order.

    The conversion is its own inverse, so ``be2le`` and ``le2be`` are the same
    function.

    Parameters
    ----------
    i : int
        The number of a state in one order, in ``range(2**n)``.
    n : int
        The number of units.

    Returns
    -------
    int
        The number of the same state in the other order.
    """
    return reverse_bits(i, n)


le2be = be2le


def state2be_index(state):
    """Return the number of a state of binary units in big-endian order.

    In this order the last unit's state changes fastest from one state to the
    next. PyPhi's TPMs use the other order: see :func:`state2le_index`.

    Parameters
    ----------
    state : sequence of int
        The state of each unit, 0 or 1.

    Returns
    -------
    int
        The state's number, counting from 0.

    Raises
    ------
    ValueError
        If an entry of ``state`` is not 0 or 1.

    Examples
    --------
    >>> state2be_index((1, 0, 0, 0, 0))
    16
    >>> state2be_index((1, 1, 1, 0, 0, 0, 0, 0))
    224
    """
    index = 0
    for unit_state in state:
        bit = int(unit_state)
        if bit not in (0, 1):
            raise ValueError(
                f"state entries must be binary (0 or 1); got {unit_state!r}"
            )
        index = (index << 1) | bit
    return index


def state2le_index(state):
    """Return the number of a state of binary units in little-endian order.

    This is the row of the state in PyPhi's state-by-unit and state-by-state TPMs.
    The first unit's state changes fastest from one row to the next.

    Parameters
    ----------
    state : sequence of int
        The state of each unit, 0 or 1.

    Returns
    -------
    int
        The state's number, counting from 0.

    Raises
    ------
    ValueError
        If an entry of ``state`` is not 0 or 1. For units with other numbers of
        states, use ``numpy.ravel_multi_index(state, alphabet_sizes, order="F")``.

    Examples
    --------
    >>> state2le_index((1, 0, 0, 0, 0))
    1
    >>> state2le_index((1, 1, 1, 0, 0, 0, 0, 0))
    7
    """
    index = 0
    for shift, unit_state in enumerate(state):
        if unit_state not in (0, 1):
            raise ValueError(
                f"state entries must be binary (0 or 1); got {unit_state!r}"
            )
        index |= int(unit_state) << shift
    return index


def le_index2state(i, n_units):
    """Return the state of binary units that has a given number in little-endian order.

    This is the state for a given row of PyPhi's state-by-unit and state-by-state
    TPMs, and the inverse of :func:`state2le_index`.

    Parameters
    ----------
    i : int
        The state's number, counting from 0.
    n_units : int
        The number of units.

    Returns
    -------
    tuple of int
        The state of each unit, 0 or 1.

    Raises
    ------
    ValueError
        If the units have no state with this number.

    Examples
    --------
    >>> le_index2state(1, 5)
    (1, 0, 0, 0, 0)
    >>> le_index2state(7, 8)
    (1, 1, 1, 0, 0, 0, 0, 0)
    """
    if not 0 <= i < 2**n_units:
        raise ValueError(
            f"the states of {n_units} binary units have the numbers 0 to "
            f"{2**n_units - 1}; got {i}"
        )
    return tuple(int(i >> n) & 1 for n in range(n_units))


def be_index2state(i, n_units):
    """Return the state of binary units that has a given number in big-endian order.

    This is the inverse of :func:`state2be_index`. PyPhi's TPMs use the other
    order: see :func:`le_index2state`.

    Parameters
    ----------
    i : int
        The state's number, counting from 0.
    n_units : int
        The number of units.

    Returns
    -------
    tuple of int
        The state of each unit, 0 or 1.

    Examples
    --------
    >>> be_index2state(1, 5)
    (0, 0, 0, 0, 1)
    >>> be_index2state(7, 8)
    (0, 0, 0, 0, 0, 1, 1, 1)
    """
    return le_index2state(i, n_units)[::-1]


def be2le_state_by_state(tpm):
    """Reorder a state-by-state TPM between big-endian and little-endian order.

    Use this on a TPM of binary units whose states are in big-endian order, with
    the last unit changing fastest, before giving it to PyPhi. The conversion is
    its own inverse, so ``be2le_state_by_state`` and ``le2be_state_by_state`` are
    the same function.

    Parameters
    ----------
    tpm : array_like
        A state-by-state TPM of ``n`` binary units, with shape ``(2**n, 2**n)``.

    Returns
    -------
    numpy.ndarray
        The same TPM with its rows and columns in the other order.

    Raises
    ------
    ValueError
        If ``tpm`` is not square or its size is not a power of two.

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
    """Convert a state-by-unit TPM to its multidimensional form.

    Parameters
    ----------
    tpm : array_like
        A state-by-unit TPM of ``n`` binary units, with shape ``(2**n, n)`` and
        its rows in little-endian order. An array that is already
        multidimensional keeps its shape.

    Returns
    -------
    numpy.ndarray
        A new array of shape ``(2,) * n + (n,)``. Indexing it with a current state
        gives each unit's probability of being in state 1 next.

    Raises
    ------
    ValueError
        If the number of rows is not a power of two, or if an axis for a unit's current
        state does not have size 2.

    Notes
    -----
    If the rows are in big-endian order, with the last unit changing fastest, use
    ``np.reshape(tpm, (2,) * n + (n,))`` instead.

    Examples
    --------
    Two units that copy each other with probability 0.9:

    >>> tpm = np.array([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]])
    >>> to_multidimensional(tpm)[1, 0]
    array([0.1, 0.9])
    """
    # Cast to float np.array
    tpm = np.array(tpm, dtype=float)
    if tpm.ndim != 2 and tpm.shape[:-1] != (2,) * (tpm.ndim - 1):
        raise ValueError(
            "a state-by-unit TPM of binary units has a row for each state or an axis of "
            f"size 2 for each unit; got shape {tpm.shape}"
        )
    # Get the number of units in the previous state
    n_prev = assume_integer(log2(np.prod(tpm.shape[:-1])))
    # Get the number of units in the next state
    n_next = tpm.shape[-1]
    # Reshape. We use Fortran ordering here so that the rows use the
    # little-endian convention (least-significant bits correspond to low-index
    # units). Note that this does not change the actual memory layout (C- or
    # Fortran-contiguous), so there is no performance loss.
    return tpm.reshape([2] * n_prev + [n_next], order="F")


def to_2dimensional(tpm):
    """Convert a multidimensional state-by-unit TPM to its two-dimensional form.

    Parameters
    ----------
    tpm : array_like
        A state-by-unit TPM of ``n`` binary units, with shape
        ``(2,) * n + (n,)``.

    Returns
    -------
    numpy.ndarray
        A new array of shape ``(2**n, n)``, with one row per current state in
        little-endian order and one column per unit.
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
    """Return each unit's probabilities of OFF and ON next, from state-by-state rows.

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
    ``n * 2**n``. Viewing a pair as one complex number keeps the OFF and ON
    probabilities apart while the units above are summed out of both.

    Every result is a balanced sum of nonnegative terms. No entry takes part
    in more than ``n - 1`` additions, each rounded once, so to first order the
    relative error is at most ``(n - 1) * 2**-53``. A probability is zero only
    if all its entries are.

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


def _product(letters):
    """Return state-by-state rows in which the units are independent of each other.

    ``letters`` holds each unit's probabilities of OFF and ON as returned by
    :func:`_letter_sums`.
    """
    count = letters.shape[1]
    letters = letters.view(np.float64).reshape(-1, count, 2).transpose(0, 2, 1)
    joint = np.ones((1, count))
    with np.errstate(under="ignore"):
        for letter in letters:
            joint = (letter[:, np.newaxis] * joint).reshape(-1, count)
    return joint.T


def _is_independent(rows, letters, rtol):
    """Return whether each state-by-state row is a product of its units' probabilities.

    ``letters`` holds each unit's probabilities of OFF and ON as returned by
    :func:`_letter_sums`. A row's positive entries all lie in the product of the
    states that its units can take, so equal numbers of positive entries establish
    that they coincide, even where a product of small probabilities would
    underflow.
    """
    pairs = letters.view(np.float64).reshape(*letters.shape, 2)
    support = np.count_nonzero(pairs, axis=-1).prod(axis=0)
    with np.errstate(under="ignore"):
        close = relatively_close(_product(letters), rows, rtol).all(axis=1)
    return close & (support == np.count_nonzero(rows, axis=1))


def _dependence_message(tpm, row, batch):
    """Say that a state-by-state TPM has dependent units, and what can be done."""
    largest = 0.0
    for start in range(0, len(tpm), batch):
        rows = np.ascontiguousarray(tpm[start : start + batch], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            fractions = np.abs(_product(_letter_sums(rows)) - rows) / rows
        largest = max(largest, float(np.nanmax(fractions)))
    cause = "a common cause of these units is missing from the model"
    if 0 < largest < 1e-3:
        digits = floor(-log10(largest))
        cause = (
            f" (the largest difference is a fraction of {largest:.1g}). If the entries "
            "are only rounded, allow for that with "
            f"pyphi.config.override(precision={digits}). Otherwise, {cause}"
        )
    else:
        cause = f". Usually {cause}"
    state = le_index2state(row, len(tpm).bit_length() - 1)
    return (
        f"the state-by-state TPM is not conditionally independent at row {row} (input "
        f"state {state}): the probability of a next state is not the product of the "
        f"units' own probabilities{cause}. See "
        "https://pyphi.readthedocs.io/en/latest/theory/conditional-independence.html"
    )


def _remove_rounding(factors, rtol):
    """Make a unit's probabilities equal where they differ only by rounding.

    ``factors`` has the shape that :func:`_binary_marginals` returns and is changed in
    place. If neither probability of a unit changes by more than a fraction ``rtol`` when
    another unit goes from state 0 to state 1, whatever the states of the rest, the
    probabilities for state 1 are replaced by those for state 0.
    """
    n = factors.ndim - 2
    for source in range(n):
        first, second = np.moveaxis(factors, source, 0)
        same = relatively_close(second, first, rtol).all(axis=(*range(n - 1), -1))
        second[..., same, :] = first[..., same, :]


def _binary_marginals(tpm, *, check_independence=False):
    """Return each unit's probabilities of OFF and ON next, from a state-by-state TPM.

    Parameters
    ----------
    tpm : np.ndarray
        A square state-by-state TPM in little-endian order.
    check_independence : bool, optional
        Require every row to equal the product of its units' probabilities, within
        a fraction :func:`~pyphi.core.tpm.factored.probability_tolerance` and with the
        same entries positive.

    Returns
    -------
    np.ndarray
        The probabilities of OFF and ON, with shape ``(2,) * n + (n, 2)``.

    Raises
    ------
    pyphi.exceptions.ConditionallyDependentError
        If a row fails this comparison.

    Notes
    -----
    A probability is a sum of entries, which are rounded products. Where it is the same
    for two states of another unit, the two sums can differ in their last digits, and it
    would seem to depend on that unit. Such differences are removed, within the tolerance
    of the comparison above. This changes φ by about as little, because the ratio of two
    probabilities that agree to a fraction ``ε`` has a logarithm of about ``ε``.
    """
    states = tpm.shape[0]
    n = states.bit_length() - 1
    # The entries are products of n rounded factors, and each sum has n - 1 roundings.
    tolerance = max(probability_tolerance(), 4 * n * np.finfo(float).eps)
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
        if not check_independence:
            continue
        independent = _is_independent(rows, letters, tolerance)
        if not independent.all():
            row = start + int(independent.argmin())
            raise ConditionallyDependentError(_dependence_message(tpm, row, batch))
    factors = factors.transpose(1, 0, 2).reshape((2,) * n + (n, 2), order="F")
    _remove_rounding(factors, tolerance)
    return factors


@cache(maxsize=4)
def _binary_projection(n):
    """Return a matrix whose columns give a state-by-state row's total and ON sums.

    Column 0 gives the total of a row, and column ``i + 1`` the probability that unit
    ``i`` is ON.
    """
    states = np.arange(1 << n)[:, None]
    projection = np.ones((1 << n, n + 1))
    projection[:, 1:] = (states >> np.arange(n)) & 1
    projection.setflags(write=False)
    return projection


def _exact_binary_projection(tpm, n):
    """Return each unit's probability of being ON next, if it can be computed exactly.

    Returns ``None`` when it cannot, and the OFF and ON probabilities must then be
    summed separately.

    Notes
    -----
    Adding one and subtracting it again preserves a probability exactly when it is
    a multiple of 2⁻⁵². Every nonnegative partial sum of such values is exact up to
    two. A sum that exceeds one cannot round back to one, so a row total of exactly
    one shows that every subset sum is exact in any order of addition. In
    particular 1 − ON recovers OFF exactly, including zero.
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

    A unit's probability of being in state 1 next is the sum of the row's entries
    over the next states in which that unit is in state 1.

    Parameters
    ----------
    tpm : array_like
        A state-by-state TPM of ``n`` binary units, with shape ``(2**n, 2**n)``.
        Entry ``[i, j]`` is the probability of going from state number ``i`` to
        state number ``j``, both in little-endian order.

    Returns
    -------
    numpy.ndarray
        The TPM in multidimensional state-by-unit form, with shape
        ``(2,) * n + (n,)``. :func:`to_2dimensional` converts it to shape
        ``(2**n, n)``.

    Raises
    ------
    ValueError
        If ``tpm`` is not square, its size is not a power of two, or the probability of
        a unit's state 0 is too small to recover as 1 minus the probability of its
        state 1.
    pyphi.exceptions.InvalidTPM
        If an entry is not a probability or a row does not sum to 1.

    Warnings
    --------
    A state-by-unit TPM describes units that update independently of each other
    given the current state. If the state-by-state TPM has any dependence between
    the units' next states, that dependence is lost without an error. To have it
    checked, give the state-by-state TPM to :class:`~pyphi.substrate.Substrate`
    instead. See :ref:`conditional-independence`.

    Examples
    --------
    Two units that copy each other with probability 0.9:

    >>> tpm = np.array([[0.81, 0.09, 0.09, 0.01],
    ...                 [0.09, 0.01, 0.81, 0.09],
    ...                 [0.09, 0.81, 0.01, 0.09],
    ...                 [0.01, 0.09, 0.09, 0.81]])
    >>> to_2dimensional(state_by_state2state_by_unit(tpm))
    array([[0.1, 0.1],
           [0.1, 0.9],
           [0.9, 0.1],
           [0.9, 0.9]])
    """
    # Cast to float np.ndarray.
    tpm = np.asarray(tpm, dtype=float)
    if tpm.ndim != 2 or tpm.shape[0] != tpm.shape[1]:
        raise ValueError(
            f"state-by-state TPM must be a 2-D square array; got shape {tpm.shape}"
        )
    # Get the number of states from the length of one side of the TPM.
    S = tpm.shape[-1]
    # Get the number of units from the number of states.
    N = assume_integer(log2(S))
    if N == 0:
        return np.empty((0,), dtype=float)
    # Above eight units the grid check spills out of cache and dense
    # matrix multiplication can cost more than the balanced reduction.
    if 5 <= N <= 8:
        exact = _exact_binary_projection(tpm, N)
        if exact is not None:
            return exact.reshape((2,) * N + (N,), order="F")

    return checked_on_probabilities(_binary_marginals(checked_state_by_state(tpm)))


def state_by_unit2state_by_state(sbn):
    """Convert a state-by-unit TPM to a state-by-state TPM.

    The probability of each next state is the product of its units' probabilities.
    This is the only state-by-state TPM with these unit probabilities in which the
    units update independently of each other given the current state.

    Parameters
    ----------
    sbn : array_like
        A state-by-unit TPM of ``n`` binary units, either with shape ``(2**n, n)``
        and its rows in little-endian order or with shape ``(2,) * n + (n,)``.

    Returns
    -------
    numpy.ndarray
        The state-by-state TPM, with shape ``(2**n, 2**n)`` and both its rows and
        its columns in little-endian order.

    Raises
    ------
    pyphi.exceptions.InvalidTPM
        If an entry is not a probability.
    FloatingPointError
        If a positive transition probability is too small to represent.

    Notes
    -----
    The number of columns may differ from the number ``n`` of input units. With
    ``m`` columns, the result has shape ``(2**n, 2**m)``.

    Examples
    --------
    Two units that copy each other with probability 0.9:

    >>> tpm = np.array([[0.1, 0.1],
    ...                 [0.1, 0.9],
    ...                 [0.9, 0.1],
    ...                 [0.9, 0.9]])
    >>> state_by_unit2state_by_state(tpm)
    array([[0.81, 0.09, 0.09, 0.01],
           [0.09, 0.01, 0.81, 0.09],
           [0.09, 0.81, 0.01, 0.09],
           [0.01, 0.09, 0.09, 0.81]])
    """

    # First convert to multidimensional form
    sbn = to_multidimensional(sbn)

    # Squeeze all but the last axis (i.e., the unit axis), since for a
    # single-unit system that axis will be a singleton but we want to keep
    # it.
    squeeze_axes = tuple(i for i in range(sbn.ndim - 1) if sbn.shape[i] == 1)
    sbn = sbn.squeeze(axis=squeeze_axes)

    # Get the number of previous and next units
    n_prev = sbn.ndim - 1
    n_next = sbn.shape[-1]

    # Reshape rows in little-endian (Fortran) order: shape (2**n_prev, n_next).
    sbn_2d = sbn.reshape((1 << n_prev, n_next), order="F")
    bad = first_improbable_entry(sbn_2d, probability_tolerance())
    if bad is not None:
        row, unit = bad
        raise InvalidTPM(
            f"unit {unit} at input state {le_index2state(row, n_prev)}: "
            f"P(unit {unit} = 1) = {float(sbn_2d[bad])}, which is not a probability "
            "in [0, 1]"
        )
    # An entry can be outside [0, 1] by rounding error.
    sbn_2d = np.clip(sbn_2d, 0.0, 1.0)

    # Build the conditional joint distribution across next-state units
    # incrementally in little-endian column order (unit 0 varies fastest).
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
