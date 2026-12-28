# substrate_generator/ising.py
"""Units that follow the Ising model: ON with a probability set by the local field.

:func:`probability` is the unit function called ``"ising"`` in
:func:`~pyphi.substrate_generator.build_substrate`.
"""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from . import utils


def _temperature(
    weights: NDArray[np.float64], temperature: float, constant_log_odds: bool
) -> float:
    if temperature == 0:
        raise ValueError("temperature must be nonzero")
    if constant_log_odds:
        total = math.fsum(weights)
        if total:
            return temperature * total
    return temperature


def _probabilities(
    logits: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the probabilities of OFF and ON, computing the smaller one directly."""
    tail = expit(-np.abs(logits))
    return np.where(logits > 0, tail, 1 - tail), np.where(logits > 0, 1 - tail, tail)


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
    state : Sequence[int]
        Current state of every unit in the substrate, as −1 or +1.
    """
    return math.fsum(weights[:, element] * state)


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
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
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
    temperature = _temperature(weights[:, element], temperature, constant_log_odds)
    state = utils.binary2spin(state)
    E = energy(element, weights, state)
    return float(_probabilities(np.asarray((E - field) / temperature))[1])
