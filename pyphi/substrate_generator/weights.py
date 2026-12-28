# substrate_generator/weights.py
"""Weight matrices for common patterns of connections, and operations on them.

In every matrix ``W``, ``W[i, j]`` is the weight from unit ``i`` to unit ``j``, as
:func:`~pyphi.substrate_generator.build_substrate` takes it.
"""

import functools

import numpy as np

# A sum of weights counts as zero when it is this small relative to the sum of
# their magnitudes: the weights cancel, and dividing by what is left of the sum
# would return rounding error scaled up by many orders of magnitude.
_CANCELLATION_TOLERANCE = 1e-12


def _normalize(W, axis):
    """Divide each line of ``W`` along ``axis`` by its sum."""
    W = np.asarray(W, dtype=float)
    total = W.sum(axis=axis, keepdims=True)
    magnitude = np.abs(W).sum(axis=axis, keepdims=True)
    cancels = np.abs(total) <= _CANCELLATION_TOLERANCE * magnitude
    if np.any(cancels & (magnitude > 0)):
        which = "column" if axis == 0 else "row"
        indices = np.flatnonzero((cancels & (magnitude > 0)).ravel()).tolist()
        raise ValueError(
            f"cannot normalize {which}(s) {indices}: the weights are not all "
            "zero but sum to zero"
        )
    return np.divide(W, total, out=np.zeros_like(W), where=~cancels)


def normalize_inputs(W):
    """Scale each unit's input weights (a column of ``W``) to sum to 1.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix; ``W[i, j]`` is the weight from unit ``i`` to unit ``j``.

    Returns
    -------
    numpy.ndarray
        ``W`` with every column divided by its sum. A column of zeros (a unit
        without inputs) stays zero.

    Raises
    ------
    ValueError
        If a column has nonzero weights that sum to zero, for which no
        normalization exists.

    Notes
    -----
    The divisor is the signed sum, so a column whose sum is negative has the
    sign of every weight reversed.
    """
    return _normalize(W, axis=0)


def normalize_outputs(W):
    """Scale each unit's output weights (a row of ``W``) to sum to 1.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix; ``W[i, j]`` is the weight from unit ``i`` to unit ``j``.

    Returns
    -------
    numpy.ndarray
        ``W`` with every row divided by its sum. A row of zeros stays zero, and a row
        whose sum is negative has the sign of every weight reversed.

    Raises
    ------
    ValueError
        If a row has nonzero weights that sum to zero.
    """
    return _normalize(W, axis=1)


def _optionally_normalize_inputs(func):
    @functools.wraps(func)
    def wrapper(*args, normalize_input_weights=False, **kwargs):
        W = func(*args, **kwargs)
        if normalize_input_weights:
            W = normalize_inputs(W)
        return W

    return wrapper


def pareto_distribution(n, alpha=1.0):
    """Return the weights ``1 / dᵅ`` for the distances ``d = 1, …, n``.

    Parameters
    ----------
    n : int
        The largest distance, at least 1.
    alpha : float, optional
        The exponent ``α``. The larger it is, the faster the weights fall off.
        Default 1.

    Returns
    -------
    numpy.ndarray
        The ``n`` weights, nearest first.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1; got {n}")
    return np.ones(n) / np.arange(1, n + 1) ** alpha


@_optionally_normalize_inputs
def nearest_neighbor(
    size,
    weights,
    k=1,
    periodic=False,
    **kwargs,
):
    """Return a weight matrix that connects units up to a distance ``k`` apart.

    The units are arranged in a line, or in a ring if ``periodic`` is True.

    Parameters
    ----------
    size : int
        Number of units, at least 1.
    weights : float or Sequence[float]
        The weight at each distance from 0 (from a unit to itself) to ``k``: a
        sequence of ``k + 1`` numbers, or one number for all of them.
    k : int, optional
        The largest distance that is connected. Default 1, only adjacent units. It
        must be less than ``size``, or than ``(size + 1) / 2`` for a ring.
    periodic : bool, optional
        If True, the last unit is next to the first. Default False.
    normalize_input_weights : bool, optional
        If True, scale the result with :func:`normalize_inputs`. Default False.
    **kwargs : Any
        Ignored.

    Returns
    -------
    numpy.ndarray
        The ``size × size`` weight matrix.

    Raises
    ------
    ValueError
        If ``size`` or ``k`` is out of range.
    """
    if size < 1:
        raise ValueError(f"size must be >= 1; got {size}")
    if k < 0:
        raise ValueError(f"k must be >= 0; got {k}")
    if periodic:
        k_limit = (size + 1) / 2
    else:
        k_limit = size
    if k >= k_limit:
        raise ValueError(f"k must be < {k_limit} (n={size}, periodic={periodic})")

    weights = np.ones(k + 1) * weights
    # Self loops
    W = weights[0] * np.eye(size)
    # Laterals
    for i in range(1, k + 1):
        for j in [-1, 1]:
            W += weights[i] * np.eye(size, k=j * i)
            # Don't double-weight farthest laterals if periodic
            if periodic and i < (size / 2):
                W += weights[i] * np.eye(size, k=j * (size - i))
    return W


@_optionally_normalize_inputs
def pareto(size, alpha=1.0, periodic=False):
    """Return a weight matrix that connects all units, more weakly with distance.

    The weight between units a distance ``d`` apart is ``1 / (1 + d)ᵅ``, so the weight
    from a unit to itself is 1. The units are arranged in a line, or in a ring if
    ``periodic`` is True.

    Parameters
    ----------
    size : int
        Number of units, at least 1.
    alpha : float, optional
        The exponent ``α``. The larger it is, the faster the weights fall off.
        Default 1.
    periodic : bool, optional
        If True, the last unit is next to the first, and distance is measured the
        shorter way around the ring. Default False.
    normalize_input_weights : bool, optional
        If True, scale the result with :func:`normalize_inputs`. Default False.

    Returns
    -------
    numpy.ndarray
        The ``size × size`` weight matrix.
    """
    W = np.zeros([size, size])
    p = pareto_distribution(size, alpha=alpha)
    if periodic:
        middle = size // 2
        if size % 2:
            # Odd
            p = np.concatenate([p[: middle + 1], np.flip(p[1 : middle + 1])])
        else:
            # Even
            p = np.concatenate([p[: middle + 1], np.flip(p[1:middle])])
    for k, w in zip(range(size), p, strict=False):
        W += np.eye(size, k=k) * w
        if k:
            W += np.eye(size, k=-k) * w
    return W


def potentiate_self(W, node_indicator, amount=0.0):
    """Return ``W`` with ``amount`` added to the self-weights of the indicated units.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    node_indicator : Sequence[int]
        One entry per unit: 1 for a unit to change, 0 for any other.
    amount : float, optional
        What to add. Default 0.
    """
    potentiation = np.eye(len(W)) * node_indicator * amount
    return W + potentiation


def potentiate_laterals(W, node_indicator, amount=0.0):
    """Return ``W`` with ``amount`` added to every weight between two groups of units.

    Weights in both directions change, including those that are 0, which adds
    connections. Weights within a group do not change.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix, with floating-point entries.
    node_indicator : Sequence[int]
        The group of each unit; units with the same entry are in the same group.
    amount : float, optional
        What to add. Default 0.
    """
    W = np.array(W, copy=True)
    ind = np.asarray(node_indicator)
    mask = ind[:, None] != ind[None, :]
    W[mask] += amount
    return W


def lateral_indices_from(W):
    """Return the row and column indices of the off-diagonal entries of ``W``.

    ``W[lateral_indices_from(W)]`` is the list of weights between different units, row
    by row.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix. Only its size matters.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The row indices and the column indices.
    """
    n = len(W)
    idx = list(range(n))
    rows = np.repeat(idx, n - 1)
    cols = np.concatenate([idx[:i] + idx[i + 1 :] for i in idx])
    return rows, cols


def get_laterals(W):
    """Return ``W`` with its diagonal set to 0: only the weights between different units.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    """
    return W * (1 - np.eye(len(W)))


def separate_weights(W, node_indicator):
    """Split ``W`` into the weights within groups of units and those between groups.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    node_indicator : Sequence[int]
        The group of each unit; units with the same entry are in the same group.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Two matrices of the same shape as ``W`` that add up to it: the weights
        within groups, and the weights between groups.
    """
    W = np.asarray(W, dtype=float)
    ind = np.asarray(node_indicator)
    same = ind[:, None] == ind[None, :]
    hom = np.where(same, W, 0.0)
    het = np.where(same, 0.0, W)
    return hom, het


def on_weights(W, node_indicator):
    """Return ``W`` with only the weights among the indicated units, and 0 elsewhere.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    node_indicator : Sequence[int]
        One entry per unit: 1 for an indicated unit, 0 for any other.
    """
    weights = np.zeros(W.shape)
    nodes = np.arange(len(node_indicator))[np.array(node_indicator, dtype=bool)]
    ix = np.ix_(nodes, nodes)
    weights[ix] = W[ix]
    return weights


def get_cross_laterals(W, node_indicator):
    """Split the weights between different units into those within and between groups.

    This is :func:`separate_weights` without the self-weights.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    node_indicator : Sequence[int]
        The group of each unit; units with the same entry are in the same group.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The weights within groups, with 0 on the diagonal, and the weights between
        groups.
    """
    return separate_weights(get_laterals(W), node_indicator)


def symmetric_triu(W):
    """Return a symmetric matrix with the upper triangle and diagonal of ``W``.

    Parameters
    ----------
    W : numpy.ndarray
        A square matrix.
    """
    return np.triu(W) + np.tril(W.T, k=-1)


def compensatory_potentiation(W, node_indicator, self_amount=0.0, lateral_amount=0.0):
    """Strengthen the weights among some units, keeping every unit's total input fixed.

    Parameters
    ----------
    W : numpy.ndarray
        Weight matrix.
    node_indicator : Sequence[int]
        One entry per unit: 1 for a unit whose weights are strengthened, 0 for any
        other.
    self_amount : float, optional
        What to add to the self-weight of each indicated unit. Default 0.
    lateral_amount : float, optional
        What to distribute over each indicated unit's weights to the other
        indicated units. Default 0.

    Returns
    -------
    numpy.ndarray
        The new weight matrix. Every column has the same sum as in ``W``.

    Notes
    -----
    The changes are made in this order:

    1. ``self_amount`` is added to the self-weights of the indicated units.
    2. ``lateral_amount`` is divided among each indicated unit's weights to the other
       indicated units, in proportion to those weights.
    3. ``self_amount + lateral_amount`` is subtracted in the same way from the weights
       between indicated units and the others.
    4. Every self-weight is adjusted so that the sum of the unit's input weights is
       unchanged.

    In steps 2 and 3 the change is made symmetric: a pair of units gets, in both
    directions, the change computed for the outputs of the unit with the lower index.
    """
    node_indicator = np.array(node_indicator)
    self_potentiation = self_amount * np.eye(len(W)) * node_indicator

    _, het = separate_weights(W, node_indicator)
    het_laterals = get_laterals(het)
    on_laterals = get_laterals(on_weights(W, node_indicator))

    # Adjust ON-laterals proportionally to output
    on_proportion = normalize_outputs(on_laterals)
    # Make lateral potentiation symmetric
    on_proportion = symmetric_triu(on_proportion)
    on_potentiation = lateral_amount * on_proportion

    # Compensate heterogeneous laterals proportionally to output
    het_proportion = normalize_outputs(het_laterals)
    # Make lateral potentiation symmetric
    het_proportion = symmetric_triu(het_proportion)
    het_potentiation = -1 * (self_amount + lateral_amount) * het_proportion

    potentiation = self_potentiation + on_potentiation + het_potentiation

    # Potentiate self loops to offset reduction in input
    compensatory_self_potentiation = (
        -1 * np.eye(len(W)) * potentiation.sum(axis=0, keepdims=True)
    )
    return W + potentiation + compensatory_self_potentiation


def compensatory_pareto(
    size,
    alpha,
    periodic,
    normalize_input_weights,
    w_self_potentiation,
    w_lateral_potentiation,
    layer_state,
    **kwargs,
):
    """Return distance-dependent weights that are stronger among the indicated units.

    This applies :func:`compensatory_potentiation` to the matrix that :func:`pareto`
    returns.

    Parameters
    ----------
    size : int
        Number of units.
    alpha : float
        Exponent with which the weights fall off with distance.
    periodic : bool
        Whether the units form a ring rather than a line.
    normalize_input_weights : bool
        Whether to scale each unit's input weights to sum to 1 before strengthening.
    w_self_potentiation : float
        What to add to the self-weight of each indicated unit.
    w_lateral_potentiation : float
        What to distribute over each indicated unit's weights to the other
        indicated units.
    layer_state : Sequence[int]
        One entry per unit: 1 for an indicated unit, 0 for any other.
    **kwargs : Any
        Ignored.
    """
    return compensatory_potentiation(
        pareto(
            size,
            alpha=alpha,
            periodic=periodic,
            normalize_input_weights=normalize_input_weights,  # pyright: ignore[reportCallIssue] - Added by @_optionally_normalize_inputs decorator
        ),
        node_indicator=layer_state,
        self_amount=w_self_potentiation,
        lateral_amount=w_lateral_potentiation,
    )


@_optionally_normalize_inputs
def join_weights(weights_1, weights_2, weights_feedforward, weights_feedback):
    """Combine the weight matrices of two groups of units into one.

    The units of the first group come first in the result.

    Parameters
    ----------
    weights_1 : numpy.ndarray
        ``N × N`` weight matrix of the first group.
    weights_2 : numpy.ndarray
        ``M × M`` weight matrix of the second group.
    weights_feedforward : numpy.ndarray or float
        ``N × M`` matrix of the weights from the first group to the second, or one
        weight for all of them.
    weights_feedback : numpy.ndarray or float
        ``M × N`` matrix of the weights from the second group to the first, or one
        weight for all of them.
    normalize_input_weights : bool, optional
        If True, scale the result with :func:`normalize_inputs`. Default False.

    Returns
    -------
    numpy.ndarray
        The ``(N + M) × (N + M)`` weight matrix.
    """
    N, M = weights_1.shape[0], weights_2.shape[0]
    W = np.zeros([N + M] * 2)
    W[:N, :N] = weights_1
    W[N:, N:] = weights_2
    W[:N, N:] = weights_feedforward
    W[N:, :N] = weights_feedback
    return W


@_optionally_normalize_inputs
def bridge(weights1, weights2, w_forward=1, w_back=0.0):
    """Combine the weight matrices of two groups connected only by their first units.

    Parameters
    ----------
    weights1 : numpy.ndarray
        Weight matrix of the first group.
    weights2 : numpy.ndarray
        Weight matrix of the second group.
    w_forward : float, optional
        Weight from the first unit of the first group to the first unit of the
        second. Default 1.
    w_back : float, optional
        Weight in the opposite direction. Default 0, no connection.
    normalize_input_weights : bool, optional
        If True, scale the result with :func:`normalize_inputs`. Default False.

    Returns
    -------
    numpy.ndarray
        The combined weight matrix, with the units of the first group first.
    """
    N, M = weights1.shape[0], weights2.shape[0]
    feedforward = np.zeros([N, M])
    feedforward[0, 0] = w_forward
    feedback = np.zeros([M, N])
    feedback[0, 0] = w_back
    return join_weights(weights1, weights2, feedforward, feedback)


def copy_loop(size):
    """Return the weights of a ring in which each unit is the only input of the next.

    Every weight is 1. The connections run from unit ``i`` to unit ``i + 1``, and from
    the last unit to unit 0.

    Parameters
    ----------
    size : int
        Number of units, at least 1. A single unit is connected to itself.

    Raises
    ------
    ValueError
        If ``size`` is less than 1.
    """
    if size < 1:
        raise ValueError(f"size must be >= 1; got {size}")
    W = np.eye(size, size, k=1)
    W[-1, 0] = 1.0
    return W
