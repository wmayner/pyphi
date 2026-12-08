# substrate_generator/utils.py
"""Utilities for creating systems."""

import numpy as np
from scipy.special import expit


def weighted_inputs(element, weights, state):
    weights, state = inputs(element, weights, state)
    return weights * state


def inputs(element, weights, state, ordering="topological", layers=None):
    """Return the weights and states of the inputs to the given element.

    Only inputs with a nonzero weight are returned, in the order specified by
    ``ordering``. Topological ordering (the default) rotates the unit indices
    so that the element comes first: inputs are listed by index starting from
    the element's own index and wrapping around past the last unit. For
    element 1 of three units with inputs 0 and 2, the order is unit 2, then
    unit 0. Any other ``ordering`` keeps ascending index order.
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
    """Return the amount of weighted input being sent to the given element."""
    return np.dot(state, weights[:, element])


def total_input_weight(element, weights):
    """Return the sum of connection weights being sent to the given element."""
    return np.sum(weights[:, element])


def input_weights(element, weights):
    """Return the connection weights being sent to the given element."""
    return weights[:, element]


def sigmoid(energy, temperature=1.0, field=0.0):
    """The logistic function ``σ((energy − field) / temperature)``.

    Saturates at exactly 0 and 1 for arguments of large magnitude.
    """
    return expit((energy - field) / temperature)


def inverse_sigmoid(p, sum_w, field):
    """The inverse temperature at which :func:`sigmoid` returns ``p``.

    Solves ``σ((sum_w − field) / T) = p`` for ``1 / T``, which is
    ``logit(p) / (sum_w − field)``: the inverse temperature at which a unit
    whose energy is ``sum_w`` is ON with probability ``p``.
    """
    return np.log(p / (1 - p)) / (sum_w - field)


def map_to_floor_and_ceil(y, floor, ceiling):
    """Rescale an activation probability ``y`` in [0, 1] to [floor, ceiling]."""
    return floor + (ceiling - floor) * y


def binary2spin(binary_state):
    """Return the Ising spin state corresponding to the given binary state.

    This just replaces 0 with -1.
    """
    state = np.array(binary_state)
    state[np.where(state == 0)] = -1
    return state
