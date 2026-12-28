# pyright: strict
"""The versions of IIT, and the calculations that differ between them.

- :mod:`pyphi.formalism.iit4` implements IIT 4.0, as in Albantakis et al. (2023)
  or with the intrinsic-information requirement of Mayner et al. (2026).
- :mod:`pyphi.formalism.iit3` implements IIT 3.0 (Oizumi et al. 2014).
- :mod:`pyphi.formalism.actual_causation` implements the analysis of actual
  causation (Albantakis et al. 2019), which :mod:`pyphi.actual` provides to users.

Choose a version of IIT with the ``formalism=`` argument of
:func:`pyphi.analyze`, or with a preset such as ``pyphi.iit3``. Both also set the
measures and partitions that the version needs; see
:doc:`/howto/earlier-versions`. To add a version, see
:class:`~pyphi.formalism.base.FormalismRegistry`.

The functions :func:`find_mice`, :func:`distinction`, :func:`sia` and others are
also methods of :class:`~pyphi.system.System`, which is the usual way to call
them.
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
