"""The extent to which a stimulus caused the state of a mechanism."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, repr=False)
class TriggeringCoefficient(Displayable, ToPandasMixin, Serializable):
    """The extent to which a stimulus caused the state of a mechanism, from 0 to 1.

    Attributes
    ----------
    value : float
        The triggering coefficient t(x, m), which is the connectedness divided by
        its largest possible value (Mayner, Juel & Tononi 2024, Eq. 7). It is 1
        when the stimulus was sufficient to cause the state, and 0 when it had no
        role in bringing it about.
    connectedness : float
        The connectedness c(x, m) in bits (Eq. 5): log₂(p / q) when the stimulus
        raised the probability of the state, and 0 otherwise. It is at most
        log₂(1 / q), the self-information of the state (Eq. 6).
    p : float
        The probability of the mechanism's state given the stimulus.
    q : float
        The probability of the mechanism's state averaged over all stimuli with
        equal weight.
    """

    value: float
    connectedness: float
    p: float
    q: float

    def _to_pandas(self) -> pd.DataFrame:
        return records_to_frame(
            [
                {
                    "value": float(self.value),
                    "connectedness": float(self.connectedness),
                    "p": float(self.p),
                    "q": float(self.q),
                }
            ]
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = (
            Row("t(x, m)", self.value),
            Row("Connectedness c(x, m)", self.connectedness),
            Row("Conditional p", self.p),
            Row("Marginal q", self.q),
        )
        return Description(
            title="TriggeringCoefficient",
            sections=(Section(rows=rows),),
            compact=f"TriggeringCoefficient(t={format_value(self.value)})",
        )


def triggering_coefficient(triggered_tpm, mechanism, state, stimulus):
    """The triggering coefficient t(x, m) of a stimulus x for a mechanism state m.

    :attr:`.Perception.triggering_coefficients` gives the coefficients for all the
    distinctions of a structure.

    Parameters
    ----------
    triggered_tpm : TriggeredTPM
        The probability of each response of the system to each stimulus.
    mechanism : tuple of int or str
        The mechanism's units, as indices or labels.
    state : tuple[int, ...]
        The state of each unit in ``mechanism``, in the same order.
    stimulus : tuple[int, ...]
        The state of each unit of the sensory interface.

    Returns
    -------
    TriggeringCoefficient
        The coefficient, the connectedness, and the probabilities p and q.

    Notes
    -----
    The coefficient is log₂(p / q) / log₂(1 / q) when p > q, and 0 otherwise
    (Mayner, Juel & Tononi 2024, Eqs. 5 and 7). Two details are conventions of
    this implementation:

    - p counts as greater than q only when their relative difference exceeds
      ``10**-config.precision``. Otherwise rounding error could give a
      positive coefficient to a mechanism that the stimulus cannot influence.
    - When q = 1 the state is certain and the equation reads 0 / 0. The
      coefficient is then 0.
    """
    p = _clip_probability(
        triggered_tpm.conditional_probability(mechanism, state, stimulus)
    )
    q = _clip_probability(triggered_tpm.marginal_probability(mechanism, state))
    # Connectedness is the positive PMI: zero unless the stimulus raised the
    # probability of the mechanism state (Eq. 5). The comparison is relative, so a
    # difference at the level of rounding error does not count as a rise.
    if q <= 0.0 or not numerics.probability_increase(p, q):
        return TriggeringCoefficient(value=0.0, connectedness=0.0, p=p, q=q)
    # Here q < p <= 1 beyond tolerance, so the self-information is positive.
    information = _self_information(q)
    # Eq. 6: the connectedness is at most the self-information, and equals
    # it when the stimulus makes the state certain.
    log_ratio = information if p >= 1.0 else min(_log_ratio(p, q), information)
    # Normalize by the mechanism state's self-information (Eq. 7).
    value = min(1.0, max(0.0, log_ratio / information))
    return TriggeringCoefficient(
        value=value, connectedness=log_ratio / math.log(2), p=p, q=q
    )


def _clip_probability(probability: float) -> float:
    """Clip a computed probability into [0, 1]."""
    return min(1.0, max(0.0, float(probability)))


def _log_ratio(p: float, q: float) -> float:
    """Natural logarithm of ``p / q`` for ``0 < q < p``, without cancellation."""
    if p <= 2.0 * q:
        # p − q is exact for floats this close (Sterbenz lemma).
        return math.log1p((p - q) / q)
    return math.log(p) - math.log(q)


def _self_information(q: float) -> float:
    """``−ln q`` for ``0 < q < 1``, accurate when ``q`` is near 1."""
    if q >= 0.5:
        # 1 − q is exact for q in [0.5, 1].
        return -math.log1p(q - 1.0)
    return -math.log(q)
