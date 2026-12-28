# substrate_generator/unit_functions.py
"""Logic gates for any number of inputs, and other functions of the weighted input.

These are unit functions, which :func:`~pyphi.substrate_generator.build_substrate`
takes by name: each returns the probability that unit ``element`` is ON at the
next step when the current state of the substrate is ``state``. The weighted input
of a unit is the sum of the weights of its inputs that are ON.
:mod:`pyphi.substrate_generator.mechanisms` has more unit functions.
"""

import numpy as np

from . import utils


def logical_or_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input is at least 1.

    With input weights of 1, this is an OR gate with any number of inputs. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"or"`` or
    ``"logical_or"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    return bool(utils.total_weighted_input(element, weights, state) >= 1)


def logical_and_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input reaches its number of positive weights.

    With input weights of 1, this is an AND gate with any number of inputs. A unit
    without inputs is always ON. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"and"`` or
    ``"logical_and"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    # Convention: i,j means i -> j
    num_inputs = (weights[:, element] > 0).sum()
    return bool(utils.total_weighted_input(element, weights, state) >= num_inputs)


def logical_parity_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input, modulo 2, is at least 1.

    With input weights of 1, the unit is ON when an odd number of inputs are ON; with
    two inputs this is an XOR gate. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"parity"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    return bool(utils.total_weighted_input(element, weights, state) % 2 >= 1)


def logical_nor_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input is less than 1.

    The negation of :func:`logical_or_function`. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"nor"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    return not logical_or_function(element, weights, state)


def logical_nand_function(element, weights, state, **kwargs):
    """Return True when the weighted input is less than the number of positive weights.

    The negation of :func:`logical_and_function`. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"nand"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    return not logical_and_function(element, weights, state)


def logical_nparity_function(element, weights, state, **kwargs):
    """Return True when the unit's weighted input, modulo 2, is less than 1.

    The negation of :func:`logical_parity_function`: with input weights of 1, the unit
    is ON when an even number of inputs, or none, are ON. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"nparity"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    **kwargs : Any
        Ignored.
    """
    return not logical_parity_function(element, weights, state)


def naka_rushton(element, weights, state, exponent=2.0, threshold=1.0, **kwargs):
    """Return the Naka-Rushton response to the unit's weighted input.

    The probability of being ON is ``xᵉ / (xᵉ + θ)``, where ``x`` is the weighted
    input, ``e`` the ``exponent`` and ``θ`` the ``threshold``. For positive weights it
    rises from 0 without input toward 1 for strong input. Its name in
    :func:`~pyphi.substrate_generator.build_substrate` is ``"naka_rushton"``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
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
    twi = float(utils.total_weighted_input(element, weights, state))
    if twi < 0 and not float(exponent).is_integer():
        raise ValueError(
            f"naka_rushton received negative weighted input {twi} with "
            f"non-integer exponent {exponent}"
        )
    x = twi**exponent
    denom = x + threshold
    if denom == 0:
        raise ValueError(
            "naka_rushton denominator x**exponent + threshold is 0 "
            f"(x={x}, threshold={threshold})"
        )
    return float(x / denom)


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
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    on_inputs : Iterable[Sequence[int]], optional
        The input patterns for which the unit is ON, each with one state (0 or 1)
        per input. With none (the default) the unit is always OFF.
    **kwargs : Any
        Ignored.

    Raises
    ------
    NotImplementedError
        If a weight is neither 0 nor 1.
    ValueError
        If the length of a pattern is not the number of inputs.

    Notes
    -----
    A pattern lists the inputs by index, starting from the unit's own index and
    continuing from 0 after the last unit. For unit 1 of three units, with inputs 0
    and 2, a pattern is ``(state of unit 2, state of unit 0)``.
    """
    if np.any((weights != 1) & (weights != 0)):
        raise NotImplementedError("weights must be 0 or 1")
    patterns = (
        on_inputs
        if isinstance(on_inputs, frozenset)
        else frozenset(tuple(pattern) for pattern in on_inputs)
    )
    lengths = {len(pattern) for pattern in patterns}
    if len(lengths) > 1:
        raise ValueError("on_inputs must all be the same length")

    inputs = tuple(utils.weighted_inputs(element, weights, state))

    if patterns and len(inputs) != next(iter(lengths)):
        raise ValueError("nonzero input weights and on_input lengths must match")

    return inputs in patterns


def gauss(x, mu, sigma):
    """Return the Gaussian ``exp(−½ ((x − μ) / σ)²)``, which is 1 at ``x = μ``.

    Parameters
    ----------
    x : float
        Where to evaluate it.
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
    return float(np.exp(-0.5 * (((x - mu) / sigma) ** 2)))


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
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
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
    state = utils.binary2spin(state)
    x = utils.total_weighted_input(element, weights, state)
    return gauss(x, mu, sigma)
