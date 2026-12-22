# substrate_generator/weights.py
"""Generate different weight matrices."""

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
        Weight matrix; ``W[i, j]`` couples input ``i`` to unit ``j``.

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

    The counterpart of :func:`normalize_inputs` for rows: a row of zeros
    stays zero, a row of nonzero weights that sum to zero raises
    ``ValueError``, and a row with a negative sum has its signs reversed.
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
    """Power-law decay ``1 / d^α`` for distances ``d = 1, ..., n``."""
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
    """Build a ``size × size`` weight matrix coupling neighbors up to distance ``k``."""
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
    """Add ``amount`` to self-loop weights for units selected by ``node_indicator``."""
    potentiation = np.eye(len(W)) * node_indicator * amount
    return W + potentiation


def potentiate_laterals(W, node_indicator, amount=0.0):
    """Add ``amount`` to weights between units with differing ``node_indicator``."""
    W = np.array(W, copy=True)
    ind = np.asarray(node_indicator)
    mask = ind[:, None] != ind[None, :]
    W[mask] += amount
    return W


def lateral_indices_from(W):
    """Return ``(rows, cols)`` arrays indexing all off-diagonal entries of ``W``."""
    n = len(W)
    idx = list(range(n))
    rows = np.repeat(idx, n - 1)
    cols = np.concatenate([idx[:i] + idx[i + 1 :] for i in idx])
    return rows, cols


def get_laterals(W):
    """Return ``W`` with its diagonal zeroed."""
    return W * (1 - np.eye(len(W)))


def separate_weights(W, node_indicator):
    """Split ``W`` into same-group and cross-group weight matrices."""
    W = np.asarray(W, dtype=float)
    ind = np.asarray(node_indicator)
    same = ind[:, None] == ind[None, :]
    hom = np.where(same, W, 0.0)
    het = np.where(same, 0.0, W)
    return hom, het


def on_weights(W, node_indicator):
    weights = np.zeros(W.shape)
    nodes = np.arange(len(node_indicator))[np.array(node_indicator, dtype=bool)]
    ix = np.ix_(nodes, nodes)
    weights[ix] = W[ix]
    return weights


def get_cross_laterals(W, node_indicator):
    return separate_weights(get_laterals(W), node_indicator)


def symmetric_triu(W):
    return np.triu(W) + np.tril(W.T, k=-1)


def compensatory_potentiation(W, node_indicator, self_amount=0.0, lateral_amount=0.0):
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
    N, M = weights_1.shape[0], weights_2.shape[0]
    W = np.zeros([N + M] * 2)
    W[:N, :N] = weights_1
    W[N:, N:] = weights_2
    W[:N, N:] = weights_feedforward
    W[N:, :N] = weights_feedback
    return W


@_optionally_normalize_inputs
def bridge(weights1, weights2, w_forward=1, w_back=0.0):
    N, M = weights1.shape[0], weights2.shape[0]
    feedforward = np.zeros([N, M])
    feedforward[0, 0] = w_forward
    feedback = np.zeros([M, N])
    feedback[0, 0] = w_back
    return join_weights(weights1, weights2, feedforward, feedback)


def copy_loop(size):
    """Build a directed ring of ``size`` copy connections ``i -> (i + 1) % size``."""
    if size < 1:
        raise ValueError(f"size must be >= 1; got {size}")
    W = np.eye(size, size, k=1)
    W[-1, 0] = 1.0
    return W
