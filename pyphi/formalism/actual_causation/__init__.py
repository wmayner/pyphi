"""The computation of actual causation as defined by Albantakis et al. (2019).

Use :mod:`pyphi.actual` to analyze a transition. This package holds what it is
built on: the version of actual causation that can be selected in the
configuration (:class:`AC2019Formalism`), the rules for the repertoire of a
partitioned occurrence (``partitioned_repertoire_schemes``), and the functions
that compare two probabilities or two causal accounts.
"""

from __future__ import annotations

from pyphi.formalism.base import ACTUAL_CAUSATION_FORMALISM_REGISTRY

from .compute import account_distance
from .compute import partitioned_repertoire_schemes
from .compute import probability_distance
from .formalism import AC2019Formalism

ACTUAL_CAUSATION_FORMALISM_REGISTRY.register("AC_2019", AC2019Formalism())

__all__ = [
    "AC2019Formalism",
    "account_distance",
    "partitioned_repertoire_schemes",
    "probability_distance",
]
