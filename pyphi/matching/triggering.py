"""Triggering coefficients: how much a stimulus caused a mechanism's state."""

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
    """The extent to which a stimulus caused a mechanism's state (Eq. 7).

    Attributes
    ----------
    value : float
        The triggering coefficient t(x, m) ∈ [0, 1], the connectedness
        normalized by the mechanism state's self-information (Eq. 7). It is 1
        when the stimulus determines the mechanism state and 0 when the
        stimulus had no role in bringing it about.
    connectedness : float
        The connectedness c(x, m), the positive pointwise mutual information
        of the mechanism state given the stimulus (Eq. 5): log₂(p / q) when the
        stimulus raised the probability of the state, else 0. It is at most
        the state's self-information, log₂(1 / q) (Eq. 6).
    p : float
        Pr(M = m | ∂S = x), the conditional probability of the mechanism state
        given the stimulus, clipped to [0, 1].
    q : float
        Pr(M = m), the marginal probability of the mechanism state under a
        uniform prior over stimuli, clipped to [0, 1].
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
    """Compute the triggering coefficient of a mechanism state given a stimulus.

    Parameters
    ----------
    triggered_tpm : TriggeredTPM
        The system's fixed-lag response distribution.
    mechanism : tuple of int
        The system units composing the mechanism.
    state : tuple of int
        The mechanism state whose triggering is measured.
    stimulus : tuple of int
        The sensory-interface state acting as the trigger.

    Returns
    -------
    TriggeringCoefficient
        The coefficient together with its intermediate quantities.

    Notes
    -----
    Eqs. 5 and 7 give t = log₂(p / q) / log₂(1 / q) when p ≥ q > 0, with p
    the conditional and q the marginal probability of the mechanism state,
    and t = 0 otherwise. Two points of the evaluation are conventions of this
    implementation.

    *When the stimulus did not raise the probability.* p and q come from
    matrix powers and sums and carry rounding errors of order 1e-16, so p
    counts as larger only when the relative difference exceeds
    ``10**-config.numerics.precision``. This preserves meaningful likelihood
    ratios even when both probabilities are smaller than that tolerance.
    Without this, a mechanism the stimulus cannot influence (p = q in exact
    arithmetic) would get a coefficient made of rounding error.

    *When the mechanism state is certain.* At q = 1 the equation reads 0 / 0,
    which the paper leaves undefined; the coefficient is 0 there. Because
    p ≤ 1, the rule above extends this to every q within the numerical
    tolerance of 1: a state whose self-information is zero at the working
    precision has coefficient 0. Eq. 7 is discontinuous at this point (along
    p = 1 it equals 1 for every q < 1), so no convention is continuous.

    Away from those cases the ratio is evaluated without cancellation. At
    p = 1 the numerator and the denominator are the same number and the
    coefficient is exactly 1. Otherwise the numerator is log1p((p − q) / q)
    when p and q are close and log p − log q when they are not, and the
    denominator is −log1p(q − 1) when q is near 1. Evaluating log₂(p / q)
    directly rounds the ratio before the logarithm is taken and can return a
    coefficient near 2 when q is within a few units in the last place of 1.
    The result is clipped to [0, 1].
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
