# substrate_generator/utils.py
"""Functions of a unit's inputs and weights, used to define unit functions."""

import functools
import math

import numpy as np
from scipy.special import expit

from pyphi.core.tpm import _dyadic


def _number_for_one_state(function):
    """Let a function of arrays return a Python number when its result has no axes."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        result = np.asarray(function(*args, **kwargs))
        return result if result.ndim else result.item()

    return wrapper


def _adding_up_to_one(function):
    """Let the probabilities of OFF and ON that a function returns add up to exactly 1.

    The smaller one stays as it is, because it would lose its digits if it were what the
    other lacks to 1. The larger one becomes what the smaller one lacks to 1.
    """

    @functools.wraps(function)
    def off_and_on(*args, **kwargs):
        off, on = function(*args, **kwargs)
        return np.where(off < on, (off, 1 - off), (1 - on, on))

    return off_and_on


def _probability_of_on(function):
    """Let a function that returns the probabilities of OFF and ON return that of ON.

    Its attribute ``off_and_on`` is a function that returns both.
    """
    off_and_on = _adding_up_to_one(function)

    @_number_for_one_state
    @functools.wraps(function)
    def on(*args, **kwargs):
        return off_and_on(*args, **kwargs)[1]

    on.off_and_on = off_and_on  # pyright: ignore[reportAttributeAccessIssue]
    return on


def _unwrap(function):
    """Return a function without its :func:`functools.partial`, and what that bound."""
    if isinstance(function, functools.partial) and not function.args:
        return function.func, function.keywords
    return function, {}


def _off_and_on(function, *args):
    """Return the probabilities of OFF and ON that one of PyPhi's functions gives.

    A function that can give very small probabilities calculates both. For the others,
    the probability of OFF is what that of ON lacks to 1.
    """
    base, parameters = _unwrap(function)
    both = getattr(base, "off_and_on", None)
    if both is not None:
        return both(*args, **parameters)
    on = base(*args, **parameters)
    return 1 - on, on


def _logistic(logits, floor=0.0, ceiling=1.0):
    """Return the probabilities that a logistic unit is OFF and ON."""
    span = ceiling - floor
    return (1 - ceiling) + span * expit(-logits), floor + span * expit(logits)


def inputs(element, weights, state):
    """Return the weights and the states of the unit's inputs.

    Only inputs with a nonzero weight are included. They are listed by index, starting
    from the unit's own index and continuing from 0 after the last unit. For unit 1 of
    three units, with inputs 0 and 2, unit 2 comes first.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate, 0 or 1, or an array of states with
        the units on its last axis.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The weights and the states.
    """
    weights = np.roll(input_weights(element, weights), -element)
    state = np.roll(state, -element, axis=-1)
    present = np.flatnonzero(weights)
    return weights[present], state[..., present]


def _weighted_sum(weights, states):
    """Return ``Σᵢ weights[i] · states[..., i]``, where the states are −1, 0 or 1.

    The sum is exact and rounded once. Otherwise it would depend on the order of the
    inputs, and units with the same rule and the same weights could differ.
    """
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError("weights must be finite numbers")
    with np.errstate(over="ignore"):
        if not np.isfinite(np.abs(weights).sum()):
            raise ValueError("the weights are too large to be added")
    # The weights are integers divided by a common power of two.
    integers, divisor = _dyadic.integers(weights)
    exponent = 1 - divisor.bit_length()
    if sum(map(abs, integers)) < 1 << 63:
        total = states @ integers.astype(np.int64)
        return np.ldexp(total.astype(float), exponent)
    # Add their digits in parts, so short that floats can hold the sums.
    bits = 53 - len(weights).bit_length()
    integers, parts = np.abs(integers), []
    while integers.any():
        parts.append(np.sign(weights) * (integers % (1 << bits)).astype(float))
        integers >>= bits
    exponents = exponent + bits * np.arange(len(parts))
    sums = np.ldexp(states @ np.transpose(parts), exponents)
    if len(parts) == 2:
        return sums.sum(axis=-1)
    totals = [math.fsum(row) for row in sums.reshape(-1, len(parts)).tolist()]
    return np.reshape(totals, sums.shape[:-1])


def total_weighted_input(element, weights, state):
    """Return the unit's weighted input, ``Σᵢ weights[i, element] · state[i]``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate, 0 or 1 (or −1 and +1), or an array
        of states with the units on its last axis.
    """
    return _weighted_sum(weights[:, element], np.asarray(state))


def input_weights(element, weights):
    """Return the unit's input weights, its column of the weight matrix.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    """
    return weights[:, element]


def sigmoid(energy, temperature=1.0, field=0.0):
    """Return the logistic function ``σ((energy − field) / temperature)``.

    Parameters
    ----------
    energy : float or numpy.ndarray
        The weighted input.
    temperature : float, optional
        The larger it is, the more gradual the function. Default 1.
    field : float, optional
        Weighted input at which the function is 0.5. Default 0.
    """
    return expit((energy - field) / temperature)


def map_to_floor_and_ceil(y, floor, ceiling):
    """Rescale a number from the range 0 to 1 to the range ``floor`` to ``ceiling``.

    Parameters
    ----------
    y : float or numpy.ndarray
        The number.
    floor, ceiling : float
        The values that 0 and 1 are mapped to.
    """
    return floor + (ceiling - floor) * y


def binary2spin(binary_state):
    """Return a binary state with every 0 replaced by −1, as in the Ising model.

    Parameters
    ----------
    binary_state : array_like
        The state, or an array of states, with entries 0 and 1.
    """
    return 2 * np.asarray(binary_state, dtype=np.int8) - 1
