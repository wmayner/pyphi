"""The computation of actual causation as defined by Albantakis et al. (2019).

Use :mod:`pyphi.actual` to analyze a transition. This package holds what it is
built on, such as the rules for the repertoire of a partitioned occurrence
(``partitioned_repertoire_schemes``) and the functions that compare two
probabilities or two causal accounts.
"""

from __future__ import annotations

from .compute import account_distance
from .compute import partitioned_repertoire_schemes
from .compute import probability_distance

__all__ = [
    "account_distance",
    "partitioned_repertoire_schemes",
    "probability_distance",
]
