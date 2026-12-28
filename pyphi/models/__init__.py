# models/__init__.py
"""Result and value types, gathered from the submodules that define them.

Each name below is the object of the same name in the submodule given,
where its documentation is.

Attributes
----------
AcRepertoireIrreducibilityAnalysis
    Alias for
    :class:`pyphi.models.actual_causation.AcRepertoireIrreducibilityAnalysis` — the
    irreducibility analysis of an actual cause or effect.
AcSIAInterface
    Alias for :class:`pyphi.models.protocols.AcSIAInterface` — the interface of an
    actual-causation system irreducibility analysis.
AcSystemIrreducibilityAnalysis
    Alias for :class:`pyphi.models.actual_causation.AcSystemIrreducibilityAnalysis` —
    the analysis of the irreducibility of a transition (𝒜).
Account
    Alias for :class:`pyphi.models.actual_causation.Account` — the causal links of a
    transition with α > 0, actual causes and actual effects together.
CausalLink
    Alias for :class:`pyphi.models.actual_causation.CausalLink` — a maximally
    irreducible actual cause or effect.
CauseEffectStructure
    Alias for :class:`pyphi.models.ces.CauseEffectStructure` — the
    distinctions-plus-relations object specified by any candidate system (Albantakis
    et al. 2023). When the candidate is a complex, this is what the IIT 4.0 paper
    calls a *Φ-structure*.
CauseEffectStructureInterface
    Alias for :class:`pyphi.models.protocols.CauseEffectStructureInterface` — the
    interface of a cause-effect structure that every formalism provides.
Change
    Alias for :class:`pyphi.models.diff.Change` — one element-level difference
    between two results.
Complex
    Alias for :class:`pyphi.models.complex.Complex` — an irreducible system accepted
    as a complex by recursive exclusion.
DirectedAccount
    Alias for :class:`pyphi.models.actual_causation.DirectedAccount` — the causal
    links of one direction of a transition with α > 0.
DirectedBipartition
    Alias for :class:`pyphi.models.partitions.DirectedBipartition` — a directed
    bipartition of an index set.
DirectedJointPartition
    Alias for :class:`pyphi.models.partitions.DirectedJointPartition` — a joint
    partition with a causal direction.
DirectedSetPartition
    Alias for :class:`pyphi.models.partitions.DirectedSetPartition` — a set partition
    of the units with a direction of severed connections for each part.
Distinction
    Alias for :class:`pyphi.models.distinction.Distinction` — the maximally
    irreducible cause and effect specified by a mechanism.
Distinctions
    Alias for :class:`pyphi.models.distinctions.Distinctions` — the base class of a
    collection of distinctions, without relations.
EdgeCut
    Alias for :class:`pyphi.models.partitions.EdgeCut` — a cut given by an explicit
    binary matrix of severed connections.
Event
    Alias for :class:`pyphi.models.actual_causation.Event` — a mechanism that has
    both an actual cause and an actual effect.
ExcludedCandidate
    Alias for :class:`pyphi.models.complex.ExcludedCandidate` — a candidate system
    that overlaps a complex and is not itself a complex.
Explanation
    Alias for :class:`pyphi.models.explanation.Explanation` — a typed account of why
    a result came out as it did.
Finding
    Alias for :class:`pyphi.models.explanation.Finding` — one element of an
    explanation.
IIT3SystemIrreducibilityAnalysis
    Alias for :class:`pyphi.models.sia.IIT3SystemIrreducibilityAnalysis` — the IIT
    3.0 result type, used to reproduce published results. The system irreducibility
    analysis of IIT is ``SystemIrreducibilityAnalysis`` in
    :mod:`pyphi.formalism.iit4`.
JointBipartition
    Alias for :class:`pyphi.models.partitions.JointBipartition` — a joint partition
    with exactly two parts.
JointPartition
    Alias for :class:`pyphi.models.partitions.JointPartition` — a joint partition of
    a mechanism and purview into matched parts.
JointTripartition
    Alias for :class:`pyphi.models.partitions.JointTripartition` — a joint partition
    with exactly three parts.
MaximallyIrreducibleCause
    Alias for :class:`pyphi.models.mice.MaximallyIrreducibleCause` — a maximally
    irreducible cause (MIC).
MaximallyIrreducibleCauseOrEffect
    Alias for :class:`pyphi.models.mice.MaximallyIrreducibleCauseOrEffect` — a
    maximally irreducible cause or effect (MICE).
MaximallyIrreducibleEffect
    Alias for :class:`pyphi.models.mice.MaximallyIrreducibleEffect` — a maximally
    irreducible effect (MIE).
NullCut
    Alias for :class:`pyphi.models.partitions.NullCut` — the cut that severs no
    connection.
NullResultReason
    Alias for :class:`pyphi.models.explanation.NullResultReason` — a condition under
    which an analysis returns a null result.
Part
    Alias for :class:`pyphi.models.partitions.Part` — one part of a joint partition.
RepertoireIrreducibilityAnalysis
    Alias for :class:`pyphi.models.ria.RepertoireIrreducibilityAnalysis` — the
    analysis of the irreducibility (φ) of a mechanism over a purview, for a given
    partition, in one direction.
ResolvedDistinctions
    Alias for :class:`pyphi.models.distinctions.ResolvedDistinctions` — distinctions
    whose tied states have been resolved.
ResultDiff
    Alias for :class:`pyphi.models.diff.ResultDiff` — the differences between two
    results, as ``a.diff(b)`` returns them.
SIAInterface
    Alias for :class:`pyphi.models.protocols.SIAInterface` — the interface of a
    system irreducibility analysis that every formalism provides.
StateSpecification
    Alias for :class:`pyphi.models.state_specification.StateSpecification` — the
    state of a purview that a mechanism or system specifies in one direction, with
    its intrinsic specification.
SystemStateSpecification
    Alias for :class:`pyphi.models.state_specification.SystemStateSpecification` —
    the cause and effect state specifications of a system.
TotalCut
    Alias for :class:`pyphi.models.partitions.TotalCut` — the cut that severs every
    connection, self-loops included.
UnitState
    Alias for :class:`pyphi.models.state_specification.UnitState` — a unit together
    with its state.
UnresolvedDistinctions
    Alias for :class:`pyphi.models.distinctions.UnresolvedDistinctions` —
    distinctions whose tied states have not been resolved.
normalization_factor
    Alias for :func:`pyphi.models.state_specification.normalization_factor` — the
    factor by which the φ of a distinction is normalized for a partition, under the
    configured ``distinction_phi_normalization``.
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
