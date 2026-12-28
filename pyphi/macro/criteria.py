"""The requirements that a macro unit must meet to be a unit of a complex.

Take the system whose units are the constituents of a macro unit. Its φₛ must be
positive (Marshall et al. 2026, Eq. 16). It must also be higher than the φₛ of
every other system that can be built from the same micro units and the same
apportioned background units, out of units whose micro grain is no longer than
that of the macro unit (Eq. 17). The paper calls such a unit *maximally
irreducible within*. If some of the constituents are macro units, they must meet
the same requirements (Fig. 3).

The mapping of the macro unit does not matter, and micro units are exempt.

:func:`~pyphi.macro.search.is_intrinsic_unit` checks all of this for one macro
unit. The functions in this module do parts of it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from pyphi import exceptions
from pyphi import numerics
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate


class Reason(Enum):
    """Why a macro unit meets the requirements for a unit of a complex, or does not.

    Attributes
    ----------
    VALID
        It meets them.
    NOT_INTEGRATED
        φₛ of the system of its constituents is 0 (Marshall et al. 2026, Eq. 16).
    NOT_MAXIMAL
        A competing system has a higher φₛ (Eq. 17).
    TIED
        No competing system has a higher φₛ, but at least one has the same φₛ (Eq. 17).
    INVALID_CONSTITUENT
        One of its constituents is a macro unit that does not meet them.
    """

    VALID = "VALID"
    NOT_INTEGRATED = "NOT_INTEGRATED"
    NOT_MAXIMAL = "NOT_MAXIMAL"
    TIED = "TIED"
    INVALID_CONSTITUENT = "INVALID_CONSTITUENT"


@dataclass(frozen=True)
class UnitVerdict:
    """Whether a macro unit meets the requirements for a unit of a complex, and why.

    :func:`~pyphi.macro.search.is_intrinsic_unit` returns one.

    Attributes
    ----------
    valid : bool
        Whether it meets all the requirements that were checked.
    reason : Reason
        The first requirement that it fails, or ``Reason.VALID``.
    phi : float
        φₛ of the system of its constituents.
    witness : MacroSystem or None
        If the reason is ``NOT_MAXIMAL`` or ``TIED``, the competing system with the
        highest φₛ.
    witness_phi : float or None
        φₛ of ``witness``.
    num_competitors : int
        The number of competing systems, including those whose φₛ was not computed
        because an upper bound showed that it is lower.
    failed_constituent : tuple[MacroUnit, UnitVerdict] or None
        If the reason is ``INVALID_CONSTITUENT``, the first constituent that does not
        meet the requirements, and its own verdict.
    """

    valid: bool
    reason: Reason
    phi: float
    witness: MacroSystem | None
    witness_phi: float | None
    num_competitors: int
    failed_constituent: tuple[MacroUnit, UnitVerdict] | None = None


def judge_candidate(
    phi: float,
    competitors: Iterable[tuple[MacroSystem, float]],
    *,
    num_gated: int = 0,
) -> UnitVerdict:
    """Compare the φₛ of a macro unit's constituents with that of its competitors.

    This applies Marshall et al. (2026), Eqs. 16 and 17, to values that have already
    been computed. :func:`~pyphi.macro.search.is_intrinsic_unit` computes them, and also
    checks the constituents.

    Parameters
    ----------
    phi : float
        φₛ of the system of the macro unit's constituents.
    competitors : iterable of tuple[MacroSystem, float]
        The competing systems, each with its φₛ.
    num_gated : int, optional
        The number of other competing systems, whose φₛ is known to be lower without
        having been computed. They are only counted. The default is 0.

    Returns
    -------
    UnitVerdict
        Valid if ``phi`` is positive and higher than that of every competitor. A value
        that is equal at ``config.numerics.precision`` is a tie, which is not valid.
    """
    competitors = tuple(competitors)
    if not numerics.strictly_positive(phi):
        return UnitVerdict(
            valid=False,
            reason=Reason.NOT_INTEGRATED,
            phi=phi,
            witness=None,
            witness_phi=None,
            num_competitors=len(competitors) + num_gated,
        )
    best_system: MacroSystem | None = None
    best_phi = float("-inf")
    for system, competitor_phi in competitors:
        if best_system is None or competitor_phi > best_phi:
            best_system = system
            best_phi = competitor_phi
    if best_system is not None:
        if numerics.strictly_positive(best_phi) and numerics.eq(phi, best_phi):
            return UnitVerdict(
                valid=False,
                reason=Reason.TIED,
                phi=phi,
                witness=best_system,
                witness_phi=best_phi,
                num_competitors=len(competitors) + num_gated,
            )
        if numerics.lt(phi, best_phi):
            return UnitVerdict(
                valid=False,
                reason=Reason.NOT_MAXIMAL,
                phi=phi,
                witness=best_system,
                witness_phi=best_phi,
                num_competitors=len(competitors) + num_gated,
            )
    return UnitVerdict(
        valid=True,
        reason=Reason.VALID,
        phi=phi,
        witness=None,
        witness_phi=None,
        num_competitors=len(competitors) + num_gated,
    )


def _as_unit(constituent: MacroUnit | int) -> MacroUnit:
    """A constituent as a unit: micro indices become identity units."""
    if isinstance(constituent, MacroUnit):
        return constituent
    return micro_unit(constituent)


def canonical_units(units: Iterable[MacroUnit]) -> tuple[MacroUnit, ...]:
    """Sort the units of a system, so that their order does not matter.

    Systems with the same units then compare equal and have the same hash.

    Parameters
    ----------
    units : iterable of MacroUnit
        The units of the system.

    Returns
    -------
    tuple[MacroUnit, ...]
        The units in order of their micro constituents, then of their micro grain,
        mapping and background apportionment.
    """
    return tuple(
        sorted(
            units,
            key=lambda unit: (
                unit.micro_constituents,
                unit.micro_grain,
                unit.mapping,
                unit.background_apportionment,
            ),
        )
    )


def constituent_system(
    substrate: Substrate,
    constituents: Iterable[MacroUnit | int],
    micro_history,
) -> MacroSystem:
    """Create the system whose units are the constituents of a macro unit.

    A macro unit meets the requirements for a unit of a complex only if this system has
    φₛ > 0 (Marshall et al. 2026, Eq. 16). All the other micro units are its background.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units.
    constituents : iterable of int or MacroUnit
        The constituents of the macro unit.
    micro_history : sequence
        The states of the whole substrate, as for
        :meth:`MacroSystem.from_micro() <pyphi.macro.system.MacroSystem.from_micro>`,
        which also describes the errors that can be raised.

    Returns
    -------
    MacroSystem
        The system.
    """
    units = canonical_units(_as_unit(c) for c in constituents)
    return MacroSystem.from_micro(substrate, units, micro_history)


def unit_integration(
    substrate: Substrate,
    constituents: Iterable[MacroUnit | int],
    micro_history,
) -> float:
    """Compute φₛ of the system whose units are the constituents of a macro unit.

    A macro unit meets the requirements for a unit of a complex only if this is positive
    (Marshall et al. 2026, Eq. 16).

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units.
    constituents : iterable of int or MacroUnit
        The constituents of the macro unit.
    micro_history : sequence
        The states of the whole substrate, as for
        :meth:`MacroSystem.from_micro() <pyphi.macro.system.MacroSystem.from_micro>`.

    Returns
    -------
    float
        φₛ. It is 0 if no earlier state could have led to the current state of the
        constituents.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If a state in ``micro_history`` cannot follow the one before it.
    """
    try:
        system = constituent_system(substrate, constituents, micro_history)
    except exceptions.TransitionUnreachableError:
        raise
    except exceptions.StateUnreachableError:
        return 0.0
    return float(system.sia().phi)
