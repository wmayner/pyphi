# models/__init__.py
"""The classes of the results that PyPhi returns.

:func:`pyphi.analyze`, the methods of a :class:`~pyphi.system.System` and the
functions of :mod:`pyphi.actual` return instances of these. Most of them have
the methods ``to_pandas()``, which gives a table, ``save()``, ``explain()``,
which says what determined the result, and ``diff()``, which compares it with
another. All can be imported from here, as in
``from pyphi.models import Distinction``.

- :class:`~pyphi.models.ces.CauseEffectStructure`: the distinctions that a
  system specifies and the relations among them. It is called a Φ-structure if
  the system is a complex.
- :class:`~pyphi.models.distinctions.Distinctions`: a collection of
  distinctions, without relations.
- :class:`~pyphi.models.distinction.Distinction`: a mechanism with its cause
  and its effect.
- :class:`~pyphi.models.mice.MaximallyIrreducibleCause` and
  :class:`~pyphi.models.mice.MaximallyIrreducibleEffect`: the cause and the
  effect of a distinction.
- :class:`~pyphi.models.ria.RepertoireIrreducibilityAnalysis`: the φ of a
  mechanism over one purview.
- :class:`~pyphi.models.state_specification.StateSpecification`: the state of
  a purview that a mechanism or system specifies.
- :class:`~pyphi.models.complex.Complex`: a maximally irreducible system.
- :mod:`~pyphi.models.partitions`: the partitions over which irreducibility is
  measured.
- :class:`~pyphi.models.explanation.Explanation` and
  :class:`~pyphi.models.diff.ResultDiff`: what ``explain()`` and ``diff()``
  return.
- :mod:`~pyphi.models.actual_causation`: causal links, accounts and other
  results of actual causation.

The analysis that gives φₛ is
:class:`pyphi.formalism.iit4.SystemIrreducibilityAnalysis`.
:class:`~pyphi.models.sia.IIT3SystemIrreducibilityAnalysis` gives the Φ of IIT
3.0.
"""

from .actual_causation import Account
from .actual_causation import AcRepertoireIrreducibilityAnalysis
from .actual_causation import AcSystemIrreducibilityAnalysis
from .actual_causation import CausalLink
from .actual_causation import DirectedAccount
from .actual_causation import Event
from .actual_causation import _null_ac_ria as _null_ac_ria
from .actual_causation import _null_ac_sia as _null_ac_sia
from .ces import CauseEffectStructure
from .complex import Complex
from .complex import Complexes
from .complex import ExcludedCandidate
from .diff import Change
from .diff import ResultDiff
from .distinction import Distinction
from .distinctions import Distinctions
from .distinctions import ResolvedDistinctions
from .distinctions import UnresolvedDistinctions
from .distinctions import _null_ces as _null_ces
from .explanation import Explanation
from .explanation import Finding
from .explanation import NullResultReason
from .mice import MaximallyIrreducibleCause
from .mice import MaximallyIrreducibleCauseOrEffect
from .mice import MaximallyIrreducibleEffect
from .partitions import DirectedBipartition
from .partitions import DirectedJointPartition
from .partitions import DirectedSetPartition
from .partitions import EdgeCut
from .partitions import JointBipartition
from .partitions import JointPartition
from .partitions import JointTripartition
from .partitions import NullCut
from .partitions import Part
from .partitions import TotalCut
from .protocols import AcSIAInterface
from .protocols import CauseEffectStructureInterface
from .protocols import SIAInterface
from .ria import RepertoireIrreducibilityAnalysis
from .ria import _null_ria as _null_ria
from .sia import IIT3SystemIrreducibilityAnalysis
from .sia import _null_sia as _null_sia
from .state_specification import (
    DistinctionPhiNormalizationRegistry as DistinctionPhiNormalizationRegistry,
)
from .state_specification import StateSpecification
from .state_specification import SystemStateSpecification
from .state_specification import UnitState
from .state_specification import (
    distinction_phi_normalizations as distinction_phi_normalizations,
)
from .state_specification import normalization_factor

__all__ = [
    "AcRepertoireIrreducibilityAnalysis",
    "AcSIAInterface",
    "AcSystemIrreducibilityAnalysis",
    "Account",
    "CausalLink",
    "CauseEffectStructure",
    "CauseEffectStructureInterface",
    "Change",
    "Complex",
    "Complexes",
    "DirectedAccount",
    "DirectedBipartition",
    "DirectedJointPartition",
    "DirectedSetPartition",
    "Distinction",
    "Distinctions",
    "EdgeCut",
    "Event",
    "ExcludedCandidate",
    "Explanation",
    "Finding",
    "IIT3SystemIrreducibilityAnalysis",
    "JointBipartition",
    "JointPartition",
    "JointTripartition",
    "MaximallyIrreducibleCause",
    "MaximallyIrreducibleCauseOrEffect",
    "MaximallyIrreducibleEffect",
    "NullCut",
    "NullResultReason",
    "Part",
    "RepertoireIrreducibilityAnalysis",
    "ResolvedDistinctions",
    "ResultDiff",
    "SIAInterface",
    "StateSpecification",
    "SystemStateSpecification",
    "TotalCut",
    "UnitState",
    "UnresolvedDistinctions",
    "normalization_factor",
]


# PyPhi 1.x and IIT 4.0-branch names of ``pyphi.models``, with their 2.0
# replacements.
_REPLACED = {
    "Concept": "renamed it `Distinction`",
    "Cut": (
        "replaced it with `DirectedBipartition(direction, from_units, to_units)`, "
        "applied with `System(..., partition=)`"
    ),
    "ActualCut": (
        "replaced it with `DirectedBipartition`, applied with "
        "`Transition(..., partition=)` or `transition.apply_partition`"
    ),
    "KCut": "replaced it with `DirectedJointPartition(direction, partition)`",
    "Bipartition": "renamed it `JointBipartition`",
    "Tripartition": "renamed it `JointTripartition`",
    "KPartition": "renamed it `JointPartition`",
    "SystemIrreducibilityAnalysis": (
        "moved it: the IIT 4.0 result is "
        "`pyphi.formalism.iit4.SystemIrreducibilityAnalysis` and the IIT 3.0 "
        "result is `pyphi.models.IIT3SystemIrreducibilityAnalysis`"
    ),
    "PhiStructure": "replaced it with `CauseEffectStructure`",
}


def __getattr__(name: str):
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _REPLACED:
        message += f". PyPhi 2.0 {_REPLACED[name]}"
    raise AttributeError(message)
