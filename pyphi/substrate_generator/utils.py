# substrate_generator/utils.py
"""Functions of a unit's inputs and weights, used to define unit functions."""

import functools

import numpy as np
from scipy.special import expit


def _number_for_one_state(function):
    """Let a function of arrays return a Python number when its result has no axes."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        result = np.asarray(function(*args, **kwargs))
        return result if result.ndim else result.item()

    return wrapper


def _probability_of_on(function):
    """Let a function that returns the probabilities of OFF and ON return that of ON.

    The function itself stays available as the attribute ``off_and_on``.
    """

    @functools.wraps(function)
    def probability(*args, **kwargs):
        return function(*args, **kwargs)[1]

    on = _number_for_one_state(probability)
    on.off_and_on = function  # pyright: ignore[reportAttributeAccessIssue]
    return on


def _logistic(logits, floor=0.0, ceiling=1.0):
    """Return the probabilities that a logistic unit is OFF and ON.

    The smaller one is computed directly, because it would lose its digits if it were
    what the other lacks to 1.
    """
    smaller = expit(-np.abs(logits))
    larger = 1 - smaller
    span = ceiling - floor
    off = (1 - ceiling) + span * np.where(logits > 0, smaller, larger)
    on = floor + span * np.where(logits > 0, larger, smaller)
    return off, on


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
    return np.dot(state, weights[:, element])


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


def inverse_sigmoid(p, sum_w, field):
    """Return the inverse temperature at which the logistic function equals ``p``.

    This is ``1 / T`` for the ``T`` that solves ``σ((sum_w − field) / T) = p``. Use it to
    choose the temperature at which a unit is ON with probability ``p`` when its
    weighted input is ``sum_w``.

    Parameters
    ----------
    p : float
        The probability, between 0 and 1.
    sum_w : float
        The weighted input.
    field : float
        The external field.
    """
    return np.log(p / (1 - p)) / (sum_w - field)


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
