"""Intrinsic-unit criteria (Marshall et al. 2026, Eqs. 16-17).

A candidate macro unit J with direct constituents ``V^J`` exists as one
unit only if its constituent system -- the system of the elements of
``V^J`` over the full universe, with everything else as background --
is integrated (Eq. 16) and strictly more irreducible than every
competing system that can be built within the unit's footprint from
units whose update grain, in micro updates, is at most the candidate's
own τ_J (Eq. 17). The candidate's mapping enters neither criterion, so
mapped variants of one decomposition at one update grain share a
verdict.

This module holds the pure criteria logic. The competitor set
``f(U^J, W^J, τ_J)`` is materialized by :mod:`pyphi.macro.search`.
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
    """Why a candidate unit is valid or invalid."""

    VALID = "VALID"
    NOT_INTEGRATED = "NOT_INTEGRATED"
    NOT_MAXIMAL = "NOT_MAXIMAL"
    TIED = "TIED"
    INVALID_CONSTITUENT = "INVALID_CONSTITUENT"


@dataclass(frozen=True)
class UnitVerdict:
    """The outcome of checking Eqs. 16-17 for one candidate decomposition.

    Attributes
    ----------
    valid : bool
        Whether the candidate passed the checks performed.
    reason : Reason
        ``VALID``, or which criterion failed: ``NOT_INTEGRATED``
        (Eq. 16), ``NOT_MAXIMAL`` or ``TIED`` (Eq. 17). A candidate
        that passes locally can still have an ``INVALID_CONSTITUENT``.
    phi : float
        φₛ(v^J), the constituent system's integrated information.
    witness : MacroSystem or None
        The competitor that beat or tied the candidate, if any.
    witness_phi : float or None
        The witness's φₛ.
    num_competitors : int
        Size of the competitor set ``f(U^J, W^J, τ_J)``.
    failed_constituent : tuple[MacroUnit, UnitVerdict] or None
        For ``INVALID_CONSTITUENT``, the first rejected direct constituent
        in canonical order and its own verdict. The other fields describe
        the candidate's local comparison.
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
    """Eqs. 16-17 given φₛ(v^J) and the evaluated competitor set.

    The caller supplies the competitors and checks the eligibility of
    the constituents separately. A positive φₛ satisfies integration.
    Compare positive competitors at ``config.numerics.precision``.
    A candidate that ties its strongest
    competitor is invalid with reason ``TIED``.

    Parameters
    ----------
    phi : float
        The candidate's φₛ(v^J).
    competitors : Iterable[tuple[MacroSystem, float]]
        ``(system, φₛ)`` pairs for ``f(U^J, W^J, τ_J)``.
    num_gated : int
        Competitors certified — by a φₛ upper bound
        strictly below ``phi`` — unable to beat or tie the candidate;
        counted in ``num_competitors`` but never evaluated.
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
    """The units of a system in canonical order.

    Sorting makes systems that differ only in unit order compare and
    hash equal, so memoized evaluations are shared.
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
    """The system of a unit's direct constituents (Eq. 16).

    Each element of ``V^J`` participates with its full definition: a
    micro index becomes an identity micro unit; a meso constituent
    keeps its mapping, grain, and apportionment. The system spans the
    full universe, with all remaining micro units as background.

    ``micro_history`` (oldest first; a bare state is accepted when the
    constituents have micro grain 1) may be longer than the
    constituents require; only the trailing window is used.
    """
    units = canonical_units(_as_unit(c) for c in constituents)
    return MacroSystem.from_micro(substrate, units, micro_history)


def unit_integration(
    substrate: Substrate,
    constituents: Iterable[MacroUnit | int],
    micro_history,
) -> float:
    """φₛ(v^J): the constituent system's integrated information (Eq. 16).

    A constituent system whose state is unreachable specifies no cause
    and cannot exist; its integration is zero.

    Raises
    ------
    pyphi.exceptions.TransitionUnreachableError
        If consecutive micro states have zero transition probability.
    """
    try:
        system = constituent_system(substrate, constituents, micro_history)
    except exceptions.TransitionUnreachableError:
        raise
    except exceptions.StateUnreachableError:
        return 0.0
    return float(system.sia().phi)
