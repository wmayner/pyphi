# substrate_generator/ising.py
"""Units that follow the Ising model: ON with a probability set by the local field.

:func:`probability` is the unit function called ``"ising"`` in
:func:`~pyphi.substrate_generator.build_substrate`.
"""

import math

import numpy as np
from scipy.special import expit

from pyphi.core.tpm import _dyadic

from . import utils


@utils._number_for_one_state
def energy(element, weights, state):
    """Return the local field on a unit, ``Σᵢ weights[i, element] · state[i]``.

    The larger it is, the more probable it is that the unit is ON.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : array_like
        Current state of every unit in the substrate, as −1 or +1, or an array of states
        with the units on its last axis.

    Notes
    -----
    The sum is exact and rounded once. Otherwise, the order of inputs with equal weights
    could change it, and with it a minimum partition.
    """
    state = np.asarray(state)
    inputs = np.flatnonzero(weights[:, element])
    if not len(inputs):
        return np.zeros(state.shape[:-1])
    # The weights are integers divided by a common power of two.
    integers, divisor = _dyadic.integers(weights[inputs, element])
    if sum(map(abs, integers)) >= 1 << 63:
        return np.asarray(state[..., inputs] @ integers / divisor, dtype=float)
    coefficients = np.zeros(len(weights), dtype=np.int64)
    coefficients[inputs] = integers
    total = state @ coefficients
    return np.ldexp(total.astype(float), 1 - divisor.bit_length())


def _probabilities(
    element,
    weights,
    state,
    temperature=1.0,
    field=0.0,
    constant_log_odds=False,
    **_kwargs,
):
    """Return the probabilities of OFF and ON, computing the smaller one directly."""
    if temperature == 0:
        raise ValueError("temperature must be nonzero")
    if constant_log_odds:
        temperature *= math.fsum(weights[:, element]) or 1
    logits = (energy(element, weights, utils.binary2spin(state)) - field) / temperature
    tail = expit(-np.abs(logits))
    return np.where(logits > 0, tail, 1 - tail), np.where(logits > 0, 1 - tail, tail)


@utils._number_for_one_state
def probability(
    element,
    weights,
    state,
    temperature=1.0,
    field=0.0,
    constant_log_odds=False,
    **kwargs,
):
    """Return the probability that an Ising unit is ON at the next step.

    The probability is ``σ((Σᵢ wᵢ xᵢ − field) / temperature)``, where ``wᵢ`` is the
    weight of input ``i``, ``xᵢ`` its state as −1 or +1, and ``σ`` the logistic
    function. It equals :func:`~pyphi.substrate_generator.mechanisms.sigmoid` with
    ``determinism = 1 / temperature`` and ``threshold = field``.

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
    temperature : float, optional
        How random the unit is: the higher the temperature, the closer the
        probability is to 0.5. Must not be 0. Default 1.
    field : float, optional
        External field, subtracted from the weighted input. Default 0.
    constant_log_odds : bool, optional
        If True, multiply the temperature by the unit's total input weight
        ``Σᵢ wᵢ`` (unless this is 0). With no external field, the odds of ON
        when all inputs are ON then do not depend on the total weight. Default
        False.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``temperature`` is 0.
    """
    return _probabilities(
        element, weights, state, temperature, field, constant_log_odds
    )[1]
