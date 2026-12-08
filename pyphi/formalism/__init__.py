# pyright: strict
"""Phi formalisms — strategies for computing integrated information.

A *formalism* is a version of IIT expressed as a strategy object: it bundles
the version's partition scheme, distance measure, and the algorithms that
combine them into mechanism-level RIAs, system-level SIAs, and Φ-structures.
The :class:`pyphi.formalism.base.PhiFormalism` Protocol declares the contract.
:mod:`pyphi.formalism.iit4` implements IIT; :mod:`pyphi.formalism.iit3`
implements IIT 3.0, to reproduce published results (see
:doc:`/howto/earlier-versions`). The configuration field
``config.formalism.iit.version`` holds the name of the version in use.
"""

from . import actual_causation as actual_causation
from .actual_causation import AC2019Formalism
from .base import ACTUAL_CAUSATION_FORMALISM_REGISTRY
from .base import FORMALISM_REGISTRY
from .base import ApproximateFormalism
from .base import ErrorInfo
from .base import ExactFormalism
from .base import FormalismRegistry
from .base import MeasureNotCompatibleError
from .base import PhiFormalism
from .base import check_measure_compatible
from .base import check_sia_tie_strategy_compatible
from .iit3.formalism import IIT3Formalism
from .iit4.formalism import IIT4_2023Formalism
from .iit4.formalism import IIT4_2026Formalism
from .queries import all_distinctions
from .queries import cause_mip
from .queries import distinction
from .queries import effect_mip
from .queries import evaluate_partition
from .queries import find_mice
from .queries import find_mip
from .queries import mic
from .queries import mie
from .queries import phi
from .queries import phi_cause_mip
from .queries import phi_effect_mip
from .queries import phi_max
from .queries import sia

# Register the concrete formalisms. The string keys match the values
# ``config.formalism.iit.version`` holds at runtime.
FORMALISM_REGISTRY.register("IIT_3_0", IIT3Formalism())
FORMALISM_REGISTRY.register("IIT_4_0_2023", IIT4_2023Formalism())
FORMALISM_REGISTRY.register("IIT_4_0_2026", IIT4_2026Formalism())

__all__ = [
    "ACTUAL_CAUSATION_FORMALISM_REGISTRY",
    "FORMALISM_REGISTRY",
    "AC2019Formalism",
    "ApproximateFormalism",
    "ErrorInfo",
    "ExactFormalism",
    "FormalismRegistry",
    "IIT3Formalism",
    "IIT4_2023Formalism",
    "IIT4_2026Formalism",
    "MeasureNotCompatibleError",
    "PhiFormalism",
    "all_distinctions",
    "cause_mip",
    "check_measure_compatible",
    "check_sia_tie_strategy_compatible",
    "distinction",
    "effect_mip",
    "evaluate_partition",
    "find_mice",
    "find_mip",
    "mic",
    "mie",
    "phi",
    "phi_cause_mip",
    "phi_effect_mip",
    "phi_max",
    "sia",
]
