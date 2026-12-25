# substrate_generator/ising.py
"""Utilities for implementing the Ising model."""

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
    """Compute both letters symmetrically, preserving the smaller tail."""
    tail = expit(-np.abs(logits))
    return np.where(logits > 0, tail, 1 - tail), np.where(logits > 0, 1 - tail, tail)


def energy(element, weights, state):
    """Return the local field acting on the given spin.

    This is the weighted sum of the spin's inputs, ``Σ_i w_iⱼ sᵢ`` for
    element ``j``; larger values bias the spin toward the ON (+1) state.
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
    """Return the probability that the given spin is ON (+1) at the next step.

    The binary ``state`` is first mapped to spins (0 → -1) and the local field
    ``E`` is passed through a logistic function, giving the Glauber-style
    activation probability ``σ((E - field) / temperature)``.

    Parameters
    ----------
    element : int
        Index of the spin whose activation probability is computed.
    weights : numpy.ndarray
        Connection weight matrix; ``weights[i, j]`` couples input ``i`` to
        element ``j``.
    state : Sequence[int]
        Binary state of the substrate (entries in ``{0, 1}``).
    temperature : float, optional
        Logistic temperature. Higher values flatten the response toward 0.5.
        Must be nonzero.
    field : float, optional
        External field subtracted from the energy before the logistic.
    constant_log_odds : bool, optional
        When ``True``, the temperature is scaled by the total input weight to
        ``element`` (``Σ_i weights[i, element]``), so that the log-odds ratio of
        ON to OFF when every input is ON does not depend on the total weight.
    **kwargs : Any
        Ignored. Accepted so that
        :func:`~pyphi.substrate_generator.build_tpm` can pass one set of
        keywords to every unit function.

    Returns
    -------
    float
        The activation probability in [0, 1].

    Raises
    ------
    ValueError
        If ``temperature`` is 0.
    """
    temperature = _temperature(weights[:, element], temperature, constant_log_odds)
    state = utils.binary2spin(state)
    E = energy(element, weights, state)
    return float(_probabilities(np.asarray((E - field) / temperature))[1])
