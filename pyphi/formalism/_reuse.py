"""Checks that a result computed earlier can be used in the analysis of a system.

``system.ces(sia=..., distinctions=...)`` accepts such results. The checks compare
what was recorded with them, such as the units, the state and the settings, with
those of the analysis.
"""

from __future__ import annotations

from dataclasses import fields
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any

from pyphi import utils
from pyphi import validate
from pyphi.conf import config
from pyphi.conf.formalism import IITConfig
from pyphi.direction import Direction
from pyphi.models.distinctions import Distinctions
from pyphi.models.state_specification import SystemStateSpecification

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.relations import Relations
    from pyphi.system import System


# A campaign can deliberately combine an upper-bound system search with
# exact distinctions. Each result retains its own search settings.
_SEPARATE_OPTIONS = {"mip_search", "relation_computation", "shortcircuit_distinctions"}
_SIA_FIELDS = tuple(f.name for f in fields(IITConfig) if f.name not in _SEPARATE_OPTIONS)
# The two IIT 4.0 variants compute the same mechanisms. For collections
# filtered for congruence, resolve_congruence also checks the actual states.
_MECHANISM_FIELDS = (
    "mechanism_phi_measure",
    "specification_measure",
    "mechanism_partition_scheme",
    "distinction_phi_normalization",
    "background_conditioning",
    "shortcircuit_sia",
    "state_tie_resolution",
    "mip_tie_resolution",
    "purview_tie_resolution",
)


def _check_settings(
    argument: str,
    snapshot: ConfigSnapshot | None,
    *,
    keys: tuple[str, ...] = _SIA_FIELDS,
) -> None:
    """Raise a ``ValueError`` if a result was computed with other settings.

    Only the options in ``keys`` and the numerical precision are compared.
    ``argument`` is the name of the result in the message.
    """
    if snapshot is None:
        return
    source = snapshot.formalism.iit
    target = config.formalism.iit
    if source is not target:
        for key in keys:
            previous, requested = getattr(source, key), getattr(target, key)
            if previous == requested:
                continue
            if key == "specification_measure" and {previous, requested} == {
                "GENERALIZED_INTRINSIC_DIFFERENCE",
                "INTRINSIC_SPECIFICATION",
            }:
                continue
            raise ValueError(
                f"Precomputed {argument} used {key}={previous!r}, but this "
                f"analysis uses {key}={requested!r}. Select the matching settings "
                f"or recompute {argument}."
            )
    if snapshot.numerics != config.numerics:
        raise ValueError(
            f"Precomputed {argument} used precision={snapshot.numerics.precision}, "
            f"but this analysis uses precision={config.numerics.precision}. "
            f"Use the same precision or recompute {argument}."
        )


def prepare_system_state(
    system: System,
    state: SystemStateSpecification,
    directions: tuple[Direction, ...],
) -> SystemStateSpecification:
    """Check a specified state that the caller supplied, and return it.

    Parameters
    ----------
    system : System
        The system.
    state : SystemStateSpecification
        The specified cause and effect states.
    directions : tuple[Direction, ...]
        The directions that will be evaluated.

    Returns
    -------
    SystemStateSpecification
        The same states, without those of any other direction.

    Raises
    ------
    TypeError
        If ``state`` is not a ``SystemStateSpecification``.
    ValueError
        If a direction is missing, or a state does not fit the system's units.
    """
    if not isinstance(state, SystemStateSpecification):
        raise TypeError("system_state must be a SystemStateSpecification")
    state_space = system.substrate.state_space
    for direction in directions:
        spec = state[direction]
        if spec is None:
            raise ValueError(f"system_state is missing the {direction} direction")
        for candidate in chain((spec,), (tie for tie in spec.ties if tie is not spec)):
            if candidate.direction != direction:
                raise ValueError(f"system_state has the wrong direction for {direction}")
            if tuple(candidate.purview) != system.unit_indices:
                raise ValueError(
                    f"system_state specifies units {candidate.purview}, "
                    f"expected {system.unit_indices}"
                )
            validate._coerce_state(candidate.state, state_space, system.unit_indices)
    # A supplied second direction would enter the state-tie search even
    # though only the requested direction is evaluated over partitions.
    if Direction.CAUSE not in directions and state.cause is not None:
        return replace(state, cause=None)
    if Direction.EFFECT not in directions and state.effect is not None:
        return replace(state, effect=None)
    return state


def record_search(system: System, result: Any, domain: str = "configured") -> Any:
    """Record on an analysis which system it describes and what was searched.

    Parameters
    ----------
    system : System
        The system that was analyzed.
    result : SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis
        The analysis. The analyses that tie with it get the same record.
    domain : str, optional
        ``"configured"``, the default, for a complete search. Otherwise, how it was
        restricted.

    Returns
    -------
    SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis
        ``result``.
    """
    fingerprint = system.fingerprint
    for peer in (result, *getattr(result, "_ties", ())):
        object.__setattr__(peer, "system_fingerprint", fingerprint)
        object.__setattr__(peer, "search_domain", domain)
    return result


def _check_identity(system: System, name: str, result: Any) -> None:
    """Raise a ``ValueError`` if a result is known to belong to another system."""
    fingerprint = getattr(result, "system_fingerprint", None)
    if fingerprint is not None and fingerprint != system.fingerprint:
        raise ValueError(
            f"Precomputed {name} came from different dynamics, "
            "background_conditioning, background state, partition or grain. "
            "Recompute it for this system."
        )


def check_sia(system: System, sia: Any, *, for_ces: bool = True) -> None:
    """Raise an error if an analysis does not belong to a system.

    Parameters
    ----------
    system : System
        The system.
    sia : SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis
        The analysis.
    for_ces : bool, optional
        Whether the analysis is to be part of a cause-effect structure (True by
        default). If so, the version of IIT, the settings and the specified states
        are checked too.

    Raises
    ------
    TypeError
        If ``sia`` is not the analysis of a system.
    ValueError
        If it was computed for another system or state, or with other settings.
    """
    family = getattr(sia, "_formalism_family", None)
    if family is None:
        raise TypeError(
            f"sia must be a system irreducibility analysis, got {type(sia).__name__}"
        )
    units = sia.unit_indices
    if units is not None and tuple(units) != system.unit_indices:
        raise ValueError(
            f"sia was computed for units {tuple(units)}, not this "
            f"system's units {system.unit_indices}"
        )
    state = sia.current_state
    # Older IIT 3.0 analyses stored the whole substrate's state.
    if state is not None and tuple(state) not in (system.proper_state, system.state):
        raise ValueError(
            f"sia was computed in state {tuple(state)}, not this "
            f"system's state {system.proper_state}"
        )
    if not for_ces:
        _check_identity(system, "sia", sia)
        return
    version = config.formalism.iit.version
    if (family == "IIT_3_0") != (version == "IIT_3_0"):
        raise ValueError(
            f"sia belongs to {family}, but this analysis uses {version}. "
            "Select the matching formalism or recompute the SIA."
        )
    _check_settings("sia", sia.config)
    specified = getattr(sia, "system_state", None)
    if family != "IIT_3_0" and (
        (specified is not None and (specified.cause is None or specified.effect is None))
        or (sia.cause is None) != (sia.effect is None)
    ):
        raise ValueError(
            "sia must specify both cause and effect for a cause-effect structure. "
            "Recompute the SIA without a directions restriction."
        )
    if specified is not None:
        prepare_system_state(system, specified, Direction.both())
    _check_identity(system, "sia", sia)


def check_distinctions(system: System, distinctions: Distinctions) -> None:
    """Raise an error if distinctions do not belong to a system.

    Parameters
    ----------
    system : System
        The system.
    distinctions : Distinctions
        The distinctions.

    Raises
    ------
    TypeError
        If ``distinctions`` is not a :class:`~pyphi.models.Distinctions` object.
    ValueError
        If they were computed for another system or state, or with other settings.
    """
    if not isinstance(distinctions, Distinctions):
        raise TypeError(
            f"distinctions must be a Distinctions collection, "
            f"got {type(distinctions).__name__}"
        )
    version = config.formalism.iit.version
    source = distinctions.config
    if source is not None:
        previous = source.formalism.iit.version
        if (previous == "IIT_3_0") != (version == "IIT_3_0"):
            raise ValueError(
                f"distinctions were computed under {previous}, "
                f"but this analysis uses {version}."
            )
        _check_settings("distinctions", source, keys=_MECHANISM_FIELDS)
    units = set(system.unit_indices)
    for distinction in distinctions:
        mechanism = tuple(distinction.mechanism)
        purviews = (distinction.cause_purview, distinction.effect_purview)
        if not units.issuperset(mechanism) or any(
            p is not None and not units.issuperset(p) for p in purviews
        ):
            raise ValueError(
                f"the distinction of mechanism {mechanism} lies outside "
                f"this system's units {system.unit_indices}"
            )
        expected = utils.state_of(mechanism, system.state)
        for side in (distinction.cause, distinction.effect):
            mechanism_state = getattr(side, "mechanism_state", None)
            if mechanism_state is not None and tuple(mechanism_state) != expected:
                raise ValueError(
                    f"the distinction of mechanism {mechanism} was computed "
                    f"in mechanism state {tuple(mechanism_state)}, not this "
                    f"system's {expected}"
                )
            # Collections put together by hand have no snapshot of the settings.
            # Only irreducible IIT 4.0 distinctions always carry specified states.
            if (
                source is None
                and side
                and (side.specified_state is None) != (version == "IIT_3_0")
            ):
                raise ValueError(
                    f"distinctions of mechanism {mechanism} do not match {version}. "
                    "Check the formalism of the supplied distinctions."
                )

    _check_identity(system, "distinctions", distinctions)


def check_relations(distinctions: ResolvedDistinctions, relations: Relations) -> None:
    """Raise an error if relations do not belong to a set of distinctions.

    Parameters
    ----------
    distinctions : ResolvedDistinctions
        The distinctions.
    relations : Relations
        The relations.

    Raises
    ------
    TypeError
        If ``relations`` is not a :class:`~pyphi.relations.Relations` object.
    ValueError
        If they relate other distinctions, or are of the class
        ``AnalyticalFoldRelations`` or ``NullRelations``.
    """
    from pyphi.relations import AnalyticalFoldRelations
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import ConcreteRelations
    from pyphi.relations import NullRelations
    from pyphi.relations import Relations

    if not isinstance(relations, Relations):
        raise TypeError(
            f"relations must be a Relations collection, got {type(relations).__name__}"
        )
    if isinstance(relations, (AnalyticalFoldRelations, NullRelations)):
        raise ValueError("relations must describe the IIT 4.0 structure's distinctions")
    if isinstance(relations, AnalyticalRelations):
        # Saved structures reconstruct the summary from this same collection.
        if relations.distinctions != distinctions:
            raise ValueError("analytical relations use different resolved distinctions")
    elif isinstance(relations, ConcreteRelations):
        # An explicit degree cap can select a subset of the relations.
        members = set(distinctions)
        if any(not members.issuperset(relation) for relation in relations):
            raise ValueError("concrete relations refer to absent resolved distinctions")
