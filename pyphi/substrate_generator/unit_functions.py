# substrate_generator/unit_functions.py
"""Unit functions that take the inputs of a unit from a matrix of weights.

:func:`~pyphi.substrate_generator.build_substrate` takes them by name: each returns
the probability that unit ``element`` is ON at the next step when the current state of
the substrate is ``state``. The weighted input of a unit is the sum of the weights of
its inputs that are ON. :mod:`pyphi.substrate_generator.mechanisms` provides the
functions accepted by both builders, including the logic gates.
"""

import numpy as np

from . import utils
from .mechanisms import _matches


@utils._number_for_one_state
def logical_or_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input is at least 1.

    With input weights of 1, this is an OR gate. An input with a weight below 1 turns the
    unit ON only together with others, and one with a negative weight inhibits it. For a
    gate that ignores the size of the weights, use
    :func:`~pyphi.substrate_generator.mechanisms.or_gate`. The name of this function in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"logical_or"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate (0 or 1), or an array of states
        with the units on its last axis.
    **kwargs : Any
        Ignored.
    """
    return utils.total_weighted_input(element, weights, state) >= 1


@utils._number_for_one_state
def logical_and_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input reaches its number of positive weights.

    With input weights of 1, this is an AND gate, and a unit without inputs is always ON.
    With larger weights, fewer inputs are enough. With smaller ones, the unit can remain
    OFF even when all inputs are ON. An input with a negative weight inhibits it. For a
    gate that ignores the size of the weights, use
    :func:`~pyphi.substrate_generator.mechanisms.and_gate`. The name of this function in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"logical_and"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate (0 or 1), or an array of states
        with the units on its last axis.
    **kwargs : Any
        Ignored.
    """
    n_positive = (weights[:, element] > 0).sum()
    return utils.total_weighted_input(element, weights, state) >= n_positive


@utils._probability_of_on
def naka_rushton(element, weights, state, exponent=2.0, threshold=1.0, **kwargs):
    """Return the Naka-Rushton response to the unit's weighted input.

    The probability of being ON is ``xᵉ / (xᵉ + θ)``, where ``x`` is the weighted
    input, ``e`` is the ``exponent``, and ``θ`` is the ``threshold``. For positive
    weights it rises from 0 without input toward 1 for strong input. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"naka_rushton"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate (0 or 1), or an array of states
        with the units on its last axis.
    exponent : float, optional
        Exponent of the weighted input. The larger it is, the steeper the
        response. Default 2.
    threshold : float, optional
        Value of ``xᵉ`` at which the probability is 0.5. Default 1.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``x`` is negative and ``exponent`` is not an integer, or if
        ``xᵉ + θ`` is 0.
    """
    x = np.asarray(utils.total_weighted_input(element, weights, state), dtype=float)
    if np.any(x < 0) and not float(exponent).is_integer():
        raise ValueError(
            f"naka_rushton received negative weighted input {x.min()} with "
            f"non-integer exponent {exponent}"
        )
    response = x**exponent
    total = response + threshold
    if np.any(total == 0):
        raise ValueError("naka_rushton denominator x**exponent + threshold is 0")
    return threshold / total, response / total


@utils._number_for_one_state
def boolean_function(element, weights, state, on_inputs=(), **kwargs):
    """Return True when the states of the unit's inputs are one of the given patterns.

    With this function a unit can compute any Boolean function of its inputs. Its name
    in :func:`~pyphi.substrate_generator.build_substrate` is ``"boolean"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix with entries 0 and 1; ``weights[i, j]`` is 1 when unit
        ``i`` is an input to unit ``j``.
    state : array_like
        Current state of every unit in the substrate (0 or 1), or an array of states
        with the units on its last axis.
    on_inputs : Collection[Sequence[int]], optional
        The input patterns for which the unit is ON, each with one state (0 or 1)
        per input. With none (the default) the unit is always OFF.
    **kwargs : Any
        Ignored.

    Raises
    ------
    NotImplementedError
        If a weight is neither 0 nor 1.
    ValueError
        If a pattern does not have one state for each input.

    Notes
    -----
    A pattern lists the inputs by index, starting from the unit's own index and
    continuing from 0 after the last unit. For unit 1 of three units, with inputs 0
    and 2, a pattern is ``(state of unit 2, state of unit 0)``.
    """
    if np.any((weights != 1) & (weights != 0)):
        raise NotImplementedError("weights must be 0 or 1")
    _, states = utils.inputs(element, weights, state)
    return _matches("boolean", states, on_inputs)


def gauss(x, mu, sigma):
    """Return the Gaussian ``exp(−½ ((x − μ) / σ)²)``, which is 1 at ``x = μ``.

    Parameters
    ----------
    x : float or numpy.ndarray
        Point or array of points at which to evaluate the Gaussian.
    mu : float
        The center, ``μ``.
    sigma : float
        The width, ``σ``.

    Raises
    ------
    ValueError
        If ``sigma`` is 0.
    """
    if sigma == 0:
        raise ValueError("sigma must be nonzero")
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


@utils._number_for_one_state
def gaussian(
    element,
    weights,
    state,
    mu=0.0,
    sigma=0.5,
    **kwargs,
):
    """Return a Gaussian function of the unit's weighted input.

    The probability of being ON is ``exp(−½ ((Σᵢ wᵢ xᵢ − μ) / σ)²)``, where ``wᵢ`` is
    the weight of input ``i`` and ``xᵢ`` its state as −1 or +1. The unit is certainly ON
    when the sum equals ``μ``. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"gaussian"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate (0 or 1), or an array of states
        with the units on its last axis.
    mu : float, optional
        The center ``μ``. Default 0.
    sigma : float, optional
        The width ``σ``. Default 0.5.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``sigma`` is 0.
    """
    x = utils.total_weighted_input(element, weights, utils.binary2spin(state))
    # The probability of OFF isn't calculated as well. If a rounding error keeps the sum
    # from being μ, it would be positive, although the unit is certainly ON.
    return gauss(x, mu, sigma)
