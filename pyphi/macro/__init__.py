"""Macro units, and the grain at which a system's φₛ is highest.

Implements Marshall et al. (2026). The units of a substrate are its *micro
units*. A *macro unit* is made of micro units, and its state, 0 or 1, is a
function of their states over one or more updates. The *grain* of a unit is
which micro units it is made of, and how many of their updates make up one of
its own. A system of macro units can have a higher φₛ than the system of the
micro units that they are made of. The units of a complex are the ones, at
whatever grain, that make its φₛ highest. The paper calls them *intrinsic
units*.

To find the complexes of a substrate across grains, use
``pyphi.analyze(substrate, state, grains=True)`` or :func:`complexes`. A
:class:`SearchBounds` says which macro units to consider, and
:func:`estimate_search` counts the candidate systems before you start.

To analyze macro units of your own choice, create each one as a
:class:`MacroUnit`, with a mapping from :func:`coarse_grain` or
:func:`blackbox`, and combine them with :meth:`MacroSystem.from_micro`. The
result can be analyzed like any other system. :func:`is_intrinsic_unit` checks
whether a macro unit meets the requirements for a unit of a complex.

Equation numbers in this package refer to the published article. Some of them
differ from those in the 2024 preprint.

Marshall W, Findlay G, Albantakis L, Tononi G (2026). Intrinsic units:
identifying a system's causal grain. *Neuroscience of Consciousness* 2026(1):
niag013.
"""

from pyphi.constants import MIGRATION_GUIDE_URL
from pyphi.macro.criteria import Reason
from pyphi.macro.criteria import UnitVerdict
from pyphi.macro.criteria import constituent_system
from pyphi.macro.criteria import judge_candidate
from pyphi.macro.criteria import unit_integration
from pyphi.macro.estimate import SearchEstimate
from pyphi.macro.estimate import estimate_search
from pyphi.macro.search import ComplexesResult
from pyphi.macro.search import DecompositionVerdict
from pyphi.macro.search import EvaluationRecord
from pyphi.macro.search import IntrinsicUnitsResult
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import candidate_mappings
from pyphi.macro.search import competing_systems
from pyphi.macro.search import complexes
from pyphi.macro.search import intrinsic_units
from pyphi.macro.search import is_intrinsic_unit
from pyphi.macro.search import valid_systems
from pyphi.macro.system import MacroSystem
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit

__all__ = [
    "ComplexesResult",
    "DecompositionVerdict",
    "EvaluationRecord",
    "IntrinsicUnitsResult",
    "MacroSystem",
    "MacroUnit",
    "Reason",
    "SearchBounds",
    "SearchEstimate",
    "UnitVerdict",
    "blackbox",
    "candidate_mappings",
    "coarse_grain",
    "competing_systems",
    "complexes",
    "constituent_system",
    "estimate_search",
    "intrinsic_units",
    "is_intrinsic_unit",
    "judge_candidate",
    "macro_tpms",
    "micro_unit",
    "unit_integration",
    "valid_systems",
]

_SEARCH = "`pyphi.analyze(substrate, state, grains=True)` or `pyphi.macro.complexes`"
# Names from PyPhi 1.x, and what to use instead of each.
_REPLACEMENTS = {
    "MacroSubsystem": "`MacroSystem.from_micro`",
    "CoarseGrain": "a `MacroUnit` with the mapping `coarse_grain(...)` for each group",
    "Blackbox": "a `MacroUnit` with the mapping `blackbox(...)` for each box",
    "all_coarse_grains": _SEARCH,
    "all_blackboxes": _SEARCH,
    "all_macro_systems": _SEARCH,
    "emergence": _SEARCH,
    "phi_by_grain": _SEARCH,
}


def __getattr__(name: str):
    message = f"module {__name__!r} has no attribute {name!r}"
    if name in _REPLACEMENTS:
        message += (
            f". PyPhi 2.0 replaced it with {_REPLACEMENTS[name]}; see the migration "
            f"guide: {MIGRATION_GUIDE_URL}"
        )
    raise AttributeError(message)
