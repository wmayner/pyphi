# substrate_generator/utils.py
"""Functions of a unit's inputs and weights, used to define unit functions."""

import numpy as np
from scipy.special import expit


def weighted_inputs(element, weights, state):
    """Return the state of each of the unit's inputs, multiplied by its weight.

    The inputs are in the order of :func:`inputs`.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    """
    weights, state = inputs(element, weights, state)
    return weights * state


def inputs(element, weights, state, ordering="topological", layers=None):
    """Return the weights and the states of the unit's inputs.

    Only inputs with a nonzero weight are included.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    ordering : str, optional
        With ``"topological"`` (the default), inputs are listed by index starting
        from the unit's own index and continuing from 0 after the last unit. For
        unit 1 of three units, with inputs 0 and 2, unit 2 comes first. Any other
        value lists them in index order.
    layers : Sequence[Sequence[int]], optional
        Groups of units to order in this way one after another, for
        ``"topological"``; see :func:`to_topological_ordering`. By default, all
        units are one group.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The weights and the states.
    """
    state = np.array(state)
    _input_weights = input_weights(element, weights)
    if layers is None:
        layers = [list(range(weights.shape[0]))]
    if ordering == "topological":
        _input_weights, state = to_topological_ordering(
            element, _input_weights, state, layers
        )
    idx = np.nonzero(_input_weights)
    return _input_weights[idx], state[idx]


def to_topological_ordering(element, weights, state, layers):
    """Reorder a unit's input weights and states to start from the unit's position.

    Each layer is rotated so that its entry number ``element`` comes first and the
    entries before it follow the last one. The layers are then put one after another.

    Parameters
    ----------
    element : int
        Index of the unit, taken modulo the size of a layer.
    weights : numpy.ndarray
        The unit's input weights, one per unit in the substrate.
    state : numpy.ndarray
        Current state of every unit in the substrate.
    layers : Sequence[Sequence[int]]
        The indices of the units in each layer.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The reordered weights and states.

    Raises
    ------
    NotImplementedError
        If the layers do not all have the same size.
    """
    topo_input_weights = []
    topo_state = []
    layer_sizes = set()
    for layer in layers:
        layer_sizes.add(len(layer))
        if len(layer_sizes) > 1:
            raise NotImplementedError(
                "cannot use topological ordering with different layer sizes"
            )
        sorted_layer = sorted(layer)
        layer_input_weights = weights[sorted_layer]
        layer_state = state[sorted_layer]
        topo_input_weights.extend(np.roll(layer_input_weights, -element))
        topo_state.extend(np.roll(layer_state, -element))
    return np.array(topo_input_weights), np.array(topo_state)


def total_weighted_input(element, weights, state):
    """Return the unit's weighted input, ``Σᵢ weights[i, element] · state[i]``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1 (or −1 and +1).
    """
    return np.dot(state, weights[:, element])


def total_input_weight(element, weights):
    """Return the sum of the unit's input weights.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    """
    return np.sum(weights[:, element])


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
    binary_state : Sequence[int]
        The state, with entries 0 and 1.
    """
    state = np.array(binary_state)
    state[np.where(state == 0)] = -1
    return state
