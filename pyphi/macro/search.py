"""The search for intrinsic units, and for complexes, across grains.

:func:`complexes` runs the whole search. ``pyphi.analyze(..., grains=True)``
calls it. :func:`intrinsic_units` and :func:`valid_systems` return its
intermediate results, and :func:`is_intrinsic_unit` checks a single macro unit.

The search starts from the micro units and builds macro units out of them, one
level at a time. It keeps a macro unit if the system of its constituents has φₛ
> 0, and a higher φₛ than every competing system (Marshall et al. 2026, Eqs. 16
and 17). The candidate systems are all the combinations of the units it kept in
which no micro unit is used twice (Eq. 19). The candidate with the highest φₛ is
a complex and excludes the candidates that share micro units with it, and this
is repeated among the rest (Eq. 20).

There are far too many possible macro units to try them all.
:class:`SearchBounds` says which ones are considered, so a search with other
bounds can find other complexes.

A candidate in a state that no earlier state could have led to specifies no
cause, so it is left out. A warning says how many were.
"""

from __future__ import annotations

import itertools
import math
import operator
import os
import warnings
from collections import Counter
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import numpy as np

from pyphi import exceptions
from pyphi import numerics
from pyphi.condensation import Candidate
from pyphi.condensation import find_complexes
from pyphi.conf import ConfigurationError
from pyphi.conf import config
from pyphi.conf import parallel_kwargs
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.core.tpm._support import has_predecessor
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import capped_table
from pyphi.display.numbers import format_value
from pyphi.formalism._zero_phi import reason_for_zero_phi
from pyphi.formalism.iit4 import bounds as iit4_bounds
from pyphi.formalism.iit4 import system_intrinsic_specification
from pyphi.macro.criteria import Reason
from pyphi.macro.criteria import UnitVerdict
from pyphi.macro.criteria import _as_unit
from pyphi.macro.criteria import canonical_units
from pyphi.macro.criteria import judge_candidate
from pyphi.macro.system import MacroSystem
from pyphi.macro.system import _require_marginalized_background
from pyphi.macro.tpm import _normalized_history
from pyphi.macro.tpm import _system_micro_indices
from pyphi.macro.tpm import _validate_units
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import _canonical_table
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models import fmt
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.parallel import map_reduce
from pyphi.provenance import _recorded_formalism
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.macro.estimate import SearchEstimate

_MAPPING_POLICIES = ("FAMILIES", "EXHAUSTIVE")
_APPORTIONMENT_POLICIES = ("NONE", "ENUMERATE")
_PACKAGE_PREFIX = f"{Path(__file__).parents[1]}{os.sep}"


def _require_macro_formalism() -> None:
    """Raise an error unless macro units are defined for the configuration.

    They are defined for IIT 4.0, with a background that is causally marginalized on the
    cause side.
    """
    version = config.formalism.iit.version
    if version == "IIT_3_0":
        raise ValueError(
            "the intrinsic-units macro framework is not defined for "
            f"IIT_3_0; got config.formalism.iit.version={version!r}"
        )
    _require_marginalized_background()


_INT_BOUNDS = (
    "max_micro_units",
    "max_update_grain",
    "max_depth",
    "exhaustive_cap",
    "max_background",
)


@dataclass(frozen=True)
class SearchBounds:
    """Which macro units a search across grains considers.

    Pass it as the ``grains`` argument of :func:`pyphi.analyze`, or as the ``bounds``
    argument of the functions of this package. With the defaults, a search considers
    macro units made of two to four micro units, over a single update.

    A search finds the complexes among the systems within its bounds, so changing the
    bounds can change the result. With wider bounds, the number of candidates grows very
    fast. :meth:`estimate` counts them.

    Parameters
    ----------
    max_micro_units : int
        The largest number of micro units that one macro unit can be made of. The
        default is 4.
    max_update_grain : int
        The largest update grain, which is the number of updates of its constituents
        that make up one update of a macro unit. The default is 1. A search with a
        higher value needs the states of the substrate at several updates (see
        :attr:`max_micro_grain`).
    max_depth : int
        The number of levels of macro units. With 1, the default, macro units are made
        only of micro units. With 2, they can also be made of macro units of the first
        level, and so on. With 0, there are only micro units.
    mappings : {"FAMILIES", "EXHAUSTIVE"}
        Which mappings to try from the states of the constituents to that of the macro
        unit. ``"FAMILIES"``, the default, tries those of
        :func:`~pyphi.macro.units.coarse_grain` (for an update grain of 1) and
        :func:`~pyphi.macro.units.blackbox`. ``"EXHAUSTIVE"`` tries every mapping.
    exhaustive_cap : int
        The largest number of sequences of constituent states for which ``"EXHAUSTIVE"``
        can be used. The search raises an error if it needs the mappings of a unit with
        more. A unit with n constituents and an update grain of τ′ has N = 2^(n·τ′)
        sequences and 2^(N−1) − 1 mappings, not counting those that only exchange its
        two states. The default, 8, is enough for three constituents with an update
        grain of 1.
    apportionment : {"NONE", "ENUMERATE"}
        Whether to try macro units with a background apportionment (see
        :class:`~pyphi.macro.units.MacroUnit`). ``"NONE"``, the default, tries none.
        ``"ENUMERATE"`` tries every one that ``max_background`` allows. Micro units are
        always tried without one.
    max_background : int
        The largest number of background units that can be apportioned in one system. It
        must be 0, the default, with ``"NONE"``, and at least 1 with ``"ENUMERATE"``.

    Raises
    ------
    TypeError
        If one of the numbers is not an integer.
    ValueError
        If a value is out of range, or ``apportionment`` and ``max_background`` do not
        agree.

    Notes
    -----
    A macro unit counts once, even if it can be divided into constituents in several
    ways. What matters is which micro units it is made of, over how many micro updates,
    and what state it has for each sequence of their states.

    In the same way, systems count as one if they differ only in their background
    apportionment and have the same TPMs. The search keeps the one with the fewest
    apportioned background units, or the first of them if there are several. If no unit
    can take more than one micro update, the apportionment never matters (see
    :class:`~pyphi.macro.units.MacroUnit`), so none is tried.

    Examples
    --------
    Macro units over one or two updates, instead of only one:

    >>> bounds = SearchBounds(max_update_grain=2)
    >>> bounds.max_micro_grain
    2
    """

    max_micro_units: int = 4
    max_update_grain: int = 1
    max_depth: int = 1
    mappings: str = "FAMILIES"
    exhaustive_cap: int = 8
    apportionment: str = "NONE"
    max_background: int = 0

    def __post_init__(self) -> None:
        for name in _INT_BOUNDS:
            value = getattr(self, name)
            if isinstance(value, np.integer):
                value = value.item()
                object.__setattr__(self, name, value)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer; got {value!r}")
        if self.max_micro_units < 1:
            raise ValueError(f"max_micro_units must be >= 1; got {self.max_micro_units}")
        if self.max_update_grain < 1:
            raise ValueError(
                f"max_update_grain must be >= 1; got {self.max_update_grain}"
            )
        if self.max_depth < 0:
            raise ValueError(f"max_depth must be >= 0; got {self.max_depth}")
        if self.mappings not in _MAPPING_POLICIES:
            raise ValueError(
                f"unknown mappings policy {self.mappings!r}; "
                f"expected one of {_MAPPING_POLICIES}"
            )
        if self.apportionment not in _APPORTIONMENT_POLICIES:
            raise ValueError(
                f"unknown apportionment policy {self.apportionment!r}; "
                f"expected one of {_APPORTIONMENT_POLICIES}"
            )
        if self.max_background < 0:
            raise ValueError(f"max_background must be >= 0; got {self.max_background}")
        if self.apportionment == "ENUMERATE" and self.max_background == 0:
            raise ValueError('apportionment="ENUMERATE" requires max_background >= 1')
        if self.apportionment == "NONE" and self.max_background > 0:
            raise ValueError(
                'max_background > 0 requires apportionment="ENUMERATE" '
                f"(got apportionment={self.apportionment!r}, "
                f"max_background={self.max_background})"
            )

    @property
    def max_micro_grain(self) -> int:
        """The largest number of micro updates that one update of a unit can take.

        Update grains multiply from level to level, so it is
        ``max_update_grain ** max_depth``. A search needs the states of the substrate at
        this many successive updates.
        """
        return self.max_update_grain**self.max_depth

    def estimate(
        self,
        substrate,
        *,
        formalism: str | None = None,
    ) -> SearchEstimate:
        """Count the candidate systems within these bounds, without running the search.

        It is the same as
        :func:`pyphi.macro.estimate_search <pyphi.macro.estimate.estimate_search>` with
        these bounds.

        Parameters
        ----------
        substrate : Substrate
            The substrate to search. Only its number of units matters.
        formalism : str, optional
            The version of IIT to count for, such as ``"IIT_4_0_2023"``. By default, the
            configuration decides.

        Returns
        -------
        SearchEstimate
            The counts.
        """
        from pyphi.macro.estimate import estimate_search

        return estimate_search(substrate, bounds=self, formalism=formalism)


_DEFAULT_BOUNDS = SearchBounds()


def candidate_mappings(
    num_constituents: int, update_grain: int, bounds: SearchBounds
) -> tuple[tuple[int, ...], ...]:
    """List the mappings that a search tries for a macro unit of a given shape.

    Exchanging the two states of a macro unit does not change the analysis. So of a
    mapping and its opposite only one is listed, the one that gives 0 when every
    constituent is 0 at every update.

    Parameters
    ----------
    num_constituents : int
        The number of constituents of the unit.
    update_grain : int
        The update grain of the unit.
    bounds : SearchBounds
        The bounds of the search, of which ``mappings`` and ``exhaustive_cap`` matter
        here.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The mappings, each in the form that :class:`~pyphi.macro.units.MacroUnit` takes.

    Raises
    ------
    ValueError
        If ``bounds.mappings`` is ``"EXHAUSTIVE"`` and there are more than
        ``bounds.exhaustive_cap`` sequences of constituent states.
    """
    num_constituents = operator.index(num_constituents)
    update_grain = operator.index(update_grain)
    tables: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def add(table: tuple[int, ...]) -> None:
        table = _canonical_table(table)
        if table not in seen:
            seen.add(table)
            tables.append(table)

    if bounds.mappings == "FAMILIES":
        if update_grain == 1:
            counts = tuple(range(num_constituents + 1))
            for size in range(1, len(counts)):
                for on_counts in itertools.combinations(counts, size):
                    add(coarse_grain(num_constituents, on_counts))
        for size in range(1, num_constituents + 1):
            for outputs in itertools.combinations(range(num_constituents), size):
                add(blackbox(num_constituents, update_grain, outputs))
    else:  # EXHAUSTIVE
        num_states = _num_sequences(num_constituents, update_grain, bounds)
        for index in range(1, 2**num_states - 1):
            add(tuple((index >> k) & 1 for k in range(num_states)))
    return tuple(tables)


def _num_sequences(
    num_constituents: int, update_grain: int, bounds: SearchBounds
) -> int:
    """Return the number of sequences of constituent states over one update of a unit.

    Raises a ``ValueError`` if it is above ``bounds.exhaustive_cap``.
    """
    number = 2 ** (num_constituents * update_grain)
    if number > bounds.exhaustive_cap:
        raise ValueError(
            f"EXHAUSTIVE mappings for {num_constituents} constituents "
            f"at update grain {update_grain} require {number} "
            f"sequence-states, above exhaustive_cap={bounds.exhaustive_cap}"
        )
    return number


def _build(units, substrate, micro_history) -> MacroSystem | None:
    """Return the system of some units, or None if no earlier state leads to its state.

    Such a system specifies no cause, so it cannot exist.
    """
    window = micro_history[-max(unit.micro_grain for unit in units) :]
    try:
        system = MacroSystem.from_micro(substrate, units, window)
    except exceptions.StateUnreachableError:
        return None
    # The system keeps this hash of its TPMs, so a worker can compute it.
    _ = system._fingerprint
    return system


def _compute_phi(system, state=None) -> float:
    """Return φₛ of a system. If its specified states are known, they are used."""
    return float(system.sia(system_state=state).phi)


def _requires_intrinsic_information() -> bool:
    """Whether intrinsic information is an upper bound on φₛ.

    It is if the configured measure of φₛ includes the requirement of Mayner et al.
    (2026), Eq. 23.
    """
    measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
    return bool(getattr(measure, "applies_intrinsic_information_requirement", False))


def _resolve_prune(prune: str | None) -> str:
    """Return the value of ``prune`` to use, ``"certified"`` or ``"off"``.

    Raises a :class:`~pyphi.conf.ConfigurationError` if ``"certified"`` is asked for and
    there is no upper bound on φₛ for the active configuration.
    """
    if prune not in (None, "certified", "off"):
        raise ValueError(f"prune must be 'certified', 'off', or None; got {prune!r}")
    if prune == "off":
        return "off"
    supported = _requires_intrinsic_information() or (
        numerics.tolerance() < 0.5 and iit4_bounds._effect_perturbation_applicable()
    )
    if prune == "certified" and not supported:
        raise ConfigurationError(
            "prune='certified' requires either the intrinsic-information "
            "requirement (system_phi_measure='INTRINSIC_INFORMATION') or "
            "IIT 4.0 with DIRECTED_SET_PARTITION and a minimizing "
            "NORMALIZED_PHI/PHI tie strategy; neither holds under "
            f"(version={config.formalism.iit.version!r}, "
            f"system_phi_measure={config.formalism.iit.system_phi_measure!r}, "
            f"system_partition_scheme={config.formalism.iit.system_partition_scheme!r})"
        )
    return "certified" if supported else "off"


def _ii_ceiling(system) -> tuple[float, Any]:
    """Return the intrinsic information of a system's states, and these states.

    It is the lower of the values for cause and effect. If several states tie in one
    direction, the highest of their values counts, so that this is an upper bound on φₛ
    whichever is chosen. In a direction without a specified state it is 0. The states can
    be passed to ``sia``, which otherwise computes them again.
    """
    state = system_intrinsic_specification(
        system,
        specification_measure=resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        ),
    )
    ceilings = (
        # numerics: exact — certified upper bound across tied states, not tie selection.
        max(float(tie.intrinsic_specification) for tie in (spec, *spec.ties))
        if spec is not None
        else 0.0
        for spec in (state.cause, state.effect)
    )
    return max(0.0, min(ceilings)), state


def _certified_ceiling(system) -> tuple[float, Any]:
    """Return an upper bound on φₛ of a system, and its specified states if computed.

    There are two bounds, and the lower one is returned. One comes from the effects of
    single units and is quick to compute. The other is the intrinsic information of the
    specified states, which holds only for some measures. Both take longer than the
    check that ``sia`` starts with, so a system for which that gives 0 is not analyzed.
    """
    if reason_for_zero_phi(system._effective_cm, system.unit_indices) is not None:
        return 0.0, None
    ceiling = iit4_bounds._effect_perturbation_gating_ceiling(system)
    if ceiling is None:
        ceiling = math.inf
    if ceiling == 0 or not _requires_intrinsic_information():
        return ceiling, None
    ii, state = _ii_ceiling(system)
    return min(ceiling, ii), state


def _as_constituent(unit: MacroUnit) -> MacroUnit | int:
    """A pool unit as a constituent: identity micro units become bare
    indices, so derived units compare equal to hand-built ones."""
    if (
        len(unit.constituents) == 1
        and not isinstance(unit.constituents[0], MacroUnit)
        and unit.micro_grain == 1
        and unit.mapping == (0, 1)
        and not unit.background_apportionment
    ):
        return unit.constituents[0]
    return unit


def _canonical_labels(unit: MacroUnit) -> MacroUnit:
    """The unit, with its two states exchanged if it is 1 when all its micro units were
    0 throughout. The units that the search makes are never 1 then."""
    quiet = ((0,) * len(unit.micro_constituents),) * unit.micro_grain
    if unit.state_from(quiet) == 0:
        return unit
    return replace(unit, mapping=tuple(1 - state for state in unit.mapping))


def _same_system(a: MacroSystem, b: MacroSystem) -> bool:
    """Whether two systems are the same up to how their units are described.

    The units are the same in micro terms, except for their background apportionment,
    which makes no difference to the TPMs beyond rounding error.
    """

    def windows(system):
        return [(u.micro_constituents, u.micro_grain) for u in system.macro_units]

    # The mappings come last because one over a long window takes long to compose.
    return (
        windows(a) == windows(b)
        and all(
            np.allclose(x.factor(i), y.factor(i), rtol=0.0, atol=numerics.tolerance())
            for x, y in (
                (a.cause_marginal, b.cause_marginal),
                (a.effect_marginal, b.effect_marginal),
            )
            for i in range(len(a.macro_units))
        )
        and all(
            u._micro_terms == v._micro_terms
            for u, v in zip(a.macro_units, b.macro_units, strict=True)
        )
    )


def _other_systems(own: MacroSystem | None, systems) -> list[MacroSystem]:
    """The systems that are not the same as ``own``, up to how it is described."""
    return [s for s in systems if own is None or not _same_system(s, own)]


def _assemble_systems(pool, background_cap: int):
    """The sets of units of a pool that can form a system (Eq. 19).

    No two units of a set have a micro constituent or an apportioned background unit in
    common, and at most ``background_cap`` background units are apportioned in all.
    """
    out: list[tuple[MacroUnit, ...]] = []

    def extend(start, partial, claimed, apportioned):
        for k in range(start, len(pool)):
            unit = pool[k]
            stake = set(unit.micro_constituents) | set(unit.background_apportionment)
            if claimed & stake:
                continue
            total = apportioned + len(unit.background_apportionment)
            if total > background_cap:
                continue
            current = (*partial, unit)
            out.append(current)
            extend(k + 1, current, claimed | stake, total)

    extend(0, (), set(), 0)
    return out


def _decompositions(footprint, pool, *, allow_singleton: bool):
    """Sets of pool units with disjoint footprints whose union is
    ``footprint``, all sharing one micro grain."""
    remaining_all = set(footprint)
    candidates = [
        unit
        for unit in pool
        if set(unit.micro_constituents) <= remaining_all
        and remaining_all.isdisjoint(unit.background_apportionment)
    ]
    out: list[tuple[MacroUnit, ...]] = []

    def extend(partial, remaining, apportioned):
        if not remaining:
            if len(partial) == 1 and not allow_singleton:
                return
            if len({unit.micro_grain for unit in partial}) == 1:
                out.append(tuple(partial))
            return
        first = min(remaining)
        for unit in candidates:
            fp = set(unit.micro_constituents)
            if (
                first in fp
                and fp <= remaining
                and apportioned.isdisjoint(unit.background_apportionment)
            ):
                extend(
                    (*partial, unit),
                    remaining - fp,
                    apportioned.union(unit.background_apportionment),
                )

    extend((), remaining_all, set())
    return out


def _apportionments(n, footprint, inherited, bounds: SearchBounds):
    """Candidate ``W^J`` sets for a footprint.

    Always contains the union of the constituents' apportionments
    (Eq. 13). Under ENUMERATE, extends it with subsets of the remaining
    background up to ``max_background`` total, unless no unit can take more
    than one micro update. Apportionment makes no difference then.
    """
    inherited = tuple(sorted(inherited))
    if bounds.apportionment == "NONE" or bounds.max_micro_grain == 1:
        return (inherited,)
    if len(inherited) > bounds.max_background:
        return ()
    available = sorted(set(range(n)) - set(footprint) - set(inherited))
    return tuple(
        tuple(sorted((*inherited, *extra)))
        for size in range(bounds.max_background - len(inherited) + 1)
        for extra in itertools.combinations(available, size)
    )


def _competitor_members(pool, footprint, W, tau):
    """The pool units that can belong to a system in ``f(U^J, W^J, τ_J)``
    (Eq. 17): units over a strict subset of the footprint, with
    apportionments inside ``W^J`` and micro grain at most ``τ_J``."""
    fp = set(footprint)
    allowed = set(W)
    return [
        unit
        for unit in pool
        if set(unit.micro_constituents) < fp
        and set(unit.background_apportionment) <= allowed
        and unit.micro_grain <= tau
    ]


def _update_grains(num_constituents: int, bounds: SearchBounds) -> range:
    """The update grains to try for a unit with some number of constituents.

    A unit with a single constituent and an update grain of 1 would be that constituent.
    """
    return range(2 if num_constituents == 1 else 1, bounds.max_update_grain + 1)


def _variants(V, W, bounds: SearchBounds, update_grain: int) -> list[MacroUnit]:
    """The mapped unit variants of a valid decomposition at one update grain."""
    constituents = tuple(_as_constituent(u) for u in canonical_units(V))
    return [
        MacroUnit(constituents, update_grain, mapping, W)
        for mapping in candidate_mappings(len(V), update_grain, bounds)
    ]


def _trivial_verdict(phi) -> UnitVerdict:
    return UnitVerdict(
        valid=True,
        reason=Reason.VALID,
        phi=phi,
        witness=None,
        witness_phi=None,
        num_competitors=0,
    )


def _is_micro(unit: MacroUnit) -> bool:
    """Whether a unit is a micro unit, which does not have to meet Eqs. 16 and 17."""
    return len(unit.micro_constituents) == 1 and unit.micro_grain == 1


class _Decomposition(NamedTuple):
    """What a macro unit is, apart from its mapping.

    The requirements for a unit of a complex do not depend on the mapping.
    """

    constituents: tuple[MacroUnit, ...]
    background_apportionment: tuple[int, ...]
    update_grain: int

    @property
    def scope(self) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        """Uᴶ, Wᴶ and τ_J, on which the competing systems depend (Eq. 17)."""
        return (
            _system_micro_indices(self.constituents),
            self.background_apportionment,
            self.update_grain * self.constituents[0].micro_grain,
        )


def _decomposition_of(unit: MacroUnit) -> _Decomposition:
    """The decomposition of a given unit, described in the same way as in a search."""
    return _Decomposition(
        canonical_units(_canonical_labels(_as_unit(c)) for c in unit.constituents),
        unit.background_apportionment,
        unit.update_grain,
    )


def _candidates(footprint, pool, n: int, bounds: SearchBounds):
    """The decompositions of macro units over ``footprint`` into units of a pool."""
    temporal = bounds.max_update_grain > 1
    for V in _decompositions(footprint, pool, allow_singleton=temporal):
        inherited = set().union(*(unit.background_apportionment for unit in V))
        for W in _apportionments(n, footprint, inherited, bounds):
            for update_grain in _update_grains(len(V), bounds):
                yield _Decomposition(V, W, update_grain)


@dataclass(frozen=True)
class DecompositionVerdict:
    """Whether macro units with given constituents meet the requirements, and why.

    The requirements do not depend on the mapping, so one verdict applies to all the
    macro units that differ only in their mapping.

    Attributes
    ----------
    constituents : tuple[MacroUnit | int, ...]
        The constituents, each of which is a macro unit or the index of a micro unit.
    background_apportionment : tuple[int, ...]
        The indices of the background units apportioned to the macro units.
    micro_grain : int
        The number of micro updates in one update of the macro units.
    verdict : UnitVerdict
        The verdict.
    """

    constituents: tuple[MacroUnit | int, ...]
    background_apportionment: tuple[int, ...]
    micro_grain: int
    verdict: UnitVerdict


# What _certified_ceiling would return if it had no upper bound.
_NO_CEILING = (math.inf, None)


class _Search:
    """One search, with the systems that it has built and what it knows of their φₛ.

    The parameters are those of :func:`complexes`. Each system is built once. Systems
    with the same TPMs in the same state have the same φₛ, which is computed once.

    The work is done in batches, because a batch can be divided among workers. Results
    do not depend on how it is divided.
    """

    def __init__(self, substrate, micro_history, bounds, parallel, prune, progress):
        self.options = {
            "parallel": check_parallel_flag(parallel),
            "progress": check_progress_flag(progress),
        }
        _require_macro_formalism()
        self.certified = _resolve_prune(prune) == "certified"
        self.substrate = substrate
        self.micro_history = _normalized_history(
            substrate, micro_history, bounds.max_micro_grain
        )
        first = self.micro_history[0]
        if bounds.max_micro_grain == 1 and not has_predecessor(
            substrate.factored_tpm, first
        ):
            # Every candidate would be left out, as if none were irreducible.
            raise exceptions.StateUnreachableForwardsError(first)
        self.bounds = bounds
        # The systems by their units, with None for those in an unreachable state.
        self._systems: dict[tuple[MacroUnit, ...], MacroSystem | None] = {}
        # φₛ, and the results of _certified_ceiling, by the TPMs and the state.
        self._phis: dict[bytes, float] = {}
        self._ceilings: dict[bytes, tuple[float, Any]] = {}

    def _map(self, description: str, function, items, *more_items) -> list:
        """Apply a function to each item, in workers if the configuration says so."""
        if not items:
            return []
        options = parallel_kwargs(
            config.infrastructure.parallel_macro_system_evaluation, **self.options
        )
        return map_reduce(function, items, *more_items, desc=description, **options)

    def systems(self, unit_sets) -> list[MacroSystem | None]:
        """Return the system of each set of units, or None for an unreachable state."""
        keys = [canonical_units(units) for units in unit_sets]
        new = [key for key in dict.fromkeys(keys) if key not in self._systems]
        build = partial(
            _build, substrate=self.substrate, micro_history=self.micro_history
        )
        systems = self._map("Building macro systems", build, new)
        self._systems.update(zip(new, systems, strict=True))
        return [self._systems[key] for key in keys]

    def distinct_systems(self, unit_sets) -> list[MacroSystem]:
        """Return the systems of some sets of units, each once.

        Of the systems that are the same (see :func:`_same_system`), one with the fewest
        apportioned background units is kept. Those in an unreachable state are left out.
        """
        systems = [system for system in self.systems(unit_sets) if system is not None]

        def background(system):
            return sum(len(u.background_apportionment) for u in system.macro_units)

        # No two units of a pool are the same, so without background no systems are.
        if not any(map(background, systems)):
            return systems
        kept: dict[tuple, list[MacroSystem]] = {}
        for system in sorted(systems, key=background):
            same_units = kept.setdefault(
                tuple(unit._micro_terms for unit in system.macro_units), []
            )
            if not any(_same_system(system, other) for other in same_units):
                same_units.append(system)
        chosen = set(itertools.chain.from_iterable(kept.values()))
        return [system for system in systems if system in chosen]

    def phi(self, system: MacroSystem | None) -> float | None:
        """Return φₛ of a system, or None if it has not been computed."""
        return 0.0 if system is None else self._phis.get(system._fingerprint)

    def ceiling(self, system: MacroSystem) -> float:
        """Return an upper bound on φₛ of a system, infinite if none was computed."""
        return self._ceilings.get(system._fingerprint, _NO_CEILING)[0]

    def evaluate(self, systems) -> list[float]:
        """Return φₛ of each system, which is computed if it is not known."""
        systems = list(systems)
        new: dict[bytes, MacroSystem] = {}
        for system in systems:
            if self.phi(system) is None:
                new.setdefault(system._fingerprint, system)
        states = [self._ceilings.get(key, _NO_CEILING)[1] for key in new]
        phis = self._map(
            "Evaluating macro systems", _compute_phi, list(new.values()), states
        )
        self._phis.update(zip(new, phis, strict=True))
        return [
            0.0 if system is None else self._phis[system._fingerprint]
            for system in systems
        ]

    def bound(self, systems) -> None:
        """Compute an upper bound on φₛ of the systems of which nothing is known."""
        new = {
            system._fingerprint: system
            for system in systems
            if self.phi(system) is None and system._fingerprint not in self._ceilings
        }
        ceilings = self._map(
            "Computing upper bounds on φₛ", _certified_ceiling, list(new.values())
        )
        self._ceilings.update(zip(new, ceilings, strict=True))
        self._phis.update((key, 0.0) for key in new if self._ceilings[key][0] == 0)

    def judge(self, candidates, pool) -> list[UnitVerdict]:
        """Decide for each :class:`_Decomposition` whether it meets Eqs. 16 and 17.

        ``pool`` has all the intrinsic units over fewer micro units. With certified
        pruning, φₛ of a competing system is not computed if an upper bound shows that it
        is lower than that of every candidate with which it competes.
        """
        constituents = [candidate.constituents for candidate in candidates]
        scopes = [candidate.scope for candidate in candidates]
        rivals = {
            scope: _assemble_systems(
                _competitor_members(pool, *scope), self.bounds.max_background
            )
            for scope in dict.fromkeys(scopes)
        }
        # All of them are built here, in one batch. After that they are only looked up.
        self.systems(itertools.chain(constituents, *rivals.values()))
        own = self.systems(constituents)
        competitors = {
            scope: self.distinct_systems(unit_sets)
            for scope, unit_sets in rivals.items()
        }
        phis = self.evaluate(own)
        # The lowest φₛ that a competitor could reach or exceed. A candidate with φₛ = 0
        # does not count, because it fails whatever its competitors are.
        lowest: dict[tuple, float] = {}
        for scope, phi in zip(scopes, phis, strict=True):
            if numerics.strictly_positive(phi):
                # numerics: exact — a lower value only means that more is computed.
                lowest[scope] = min(phi, lowest.get(scope, math.inf))
        floors: dict[MacroSystem, float] = {}
        for scope, floor in lowest.items():
            for system in competitors[scope]:
                floors[system] = min(floor, floors.get(system, math.inf))
        if self.certified:
            self.bound(floors)
        self.evaluate(
            system
            for system, floor in floors.items()
            if not numerics.lt(self.ceiling(system), floor)
        )
        return [
            self._verdict(phi, _other_systems(system, competitors[scope]))
            for phi, system, scope in zip(phis, own, scopes, strict=True)
        ]

    def _verdict(self, phi: float, competitors: list[MacroSystem]) -> UnitVerdict:
        """Compare φₛ of a candidate's constituents with what is known of the others."""
        known = [
            (system, other)
            for system in competitors
            if (other := self.phi(system)) is not None
        ]
        return judge_candidate(phi, known, num_gated=len(competitors) - len(known))

    def units(self, within=None, *, proper=False):
        """Find the intrinsic units within the bounds, level by level.

        This is the recursion of Marshall et al. (2026), "Applying the postulates to
        units". Level 0 is the micro units. All the levels are completed for units of one
        size (their number of micro constituents) before the next size begins, because
        the competitors of a unit are made of smaller units.

        A unit that can be divided into constituents in several ways enters the pool
        once, with the first of them that meets the requirements. That is one with the
        fewest levels.

        ``within`` limits the search to some micro units. If ``proper`` is true, no unit
        has all of them. Returns ``(pool, verdicts)``.
        """
        bounds = self.bounds
        indices = tuple(range(self.substrate.size)) if within is None else within
        pool = [micro_unit(index) for index in indices]
        phis = self.evaluate(self.systems((unit,) for unit in pool))
        verdicts = [
            DecompositionVerdict((index,), (), 1, _trivial_verdict(phi))
            for index, phi in zip(indices, phis, strict=True)
        ]
        level_of = dict.fromkeys(pool, 0)
        known: set[tuple] = {(unit._micro_terms, ()) for unit in pool}
        smallest = 1 if bounds.max_update_grain > 1 else 2
        largest = min(len(indices) - proper, bounds.max_micro_units)
        for size in range(smallest, largest + 1):
            for level in range(1, bounds.max_depth + 1):
                lower = [unit for unit in pool if level_of[unit] < level]
                # Candidates made only of units from lower levels have been judged.
                candidates = [
                    candidate
                    for footprint in itertools.combinations(indices, size)
                    for candidate in _candidates(
                        footprint, lower, self.substrate.size, bounds
                    )
                    if max(level_of[u] for u in candidate.constituents) == level - 1
                ]
                found = self.judge(candidates, pool)
                for candidate, verdict in zip(candidates, found, strict=True):
                    V, W, update_grain = candidate
                    _, _, micro_grain = candidate.scope
                    verdicts.append(
                        DecompositionVerdict(
                            constituents=tuple(map(_as_constituent, V)),
                            background_apportionment=W,
                            micro_grain=micro_grain,
                            verdict=verdict,
                        )
                    )
                    if not verdict.valid:
                        continue
                    for unit in _variants(V, W, bounds, update_grain):
                        if (unit._micro_terms, W) not in known:
                            known.add((unit._micro_terms, W))
                            pool.append(unit)
                            level_of[unit] = level
        return tuple(pool), tuple(verdicts)

    def warn_dropped(self) -> None:
        """Say how many candidates were left out because their state is unreachable."""
        dropped = Counter(
            max(unit.micro_grain for unit in units)
            for units, system in self._systems.items()
            if system is None
        )
        if not dropped:
            return
        counts = ", ".join(
            f"{count} with longest micro grain {grain}"
            for grain, count in sorted(dropped.items())
        )
        warnings.warn(
            f"{dropped.total()} candidate systems were dropped from the search "
            f"because their state is unreachable under their own TPM ({counts}). "
            "The result covers only the remaining candidates.",
            PyPhiWarning,
            skip_file_prefixes=(_PACKAGE_PREFIX,),
        )


def _check_unit(substrate, unit: MacroUnit, bounds: SearchBounds) -> None:
    """Raise an error if a unit cannot be in the substrate or needs a longer history."""
    _validate_units(substrate, (unit,))
    if unit.micro_grain > bounds.max_micro_grain:
        raise ValueError(
            f"unit micro_grain {unit.micro_grain} exceeds bounds.max_micro_grain "
            f"{bounds.max_micro_grain}; increase max_update_grain or max_depth"
        )


def competing_systems(
    substrate: Substrate,
    unit: MacroUnit,
    micro_history,
    *,
    bounds: SearchBounds = _DEFAULT_BOUNDS,
    parallel: bool | None = None,
    prune: str | None = None,
    progress: bool | None = None,
) -> tuple[MacroSystem, ...]:
    """List the systems that a macro unit must exceed in φₛ to be an intrinsic unit.

    They are the set f(Uᴶ, Wᴶ, τ_J) of Marshall et al. (2026), Eq. 17, within
    ``bounds``. They consist of intrinsic units that use only the micro constituents of
    ``unit`` and the background units apportioned to it, and whose micro grain is no
    longer than its own. :func:`is_intrinsic_unit` does the comparison.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    unit : MacroUnit
        The macro unit. A micro unit has no competing systems.
    micro_history : sequence
        The states of the substrate, as for :func:`complexes`.
    bounds : SearchBounds, optional
        Which macro units the competing systems can have. By default,
        ``SearchBounds()``.
    parallel : bool, optional
        As for :func:`complexes`.
    prune : {"certified", "off"}, optional
        As for :func:`complexes`. It does not change the result.
    progress : bool, optional
        As for :func:`complexes`.

    Returns
    -------
    tuple[MacroSystem, ...]
        The competing systems, without those in a state that no earlier state could have
        led to.

    Raises
    ------
    ValueError
        If the micro grain of ``unit`` is above ``bounds.max_micro_grain``, or ``unit``
        cannot be a unit of a system in ``substrate``. The errors for ``substrate`` and
        ``micro_history`` are those of :func:`complexes`.

    Notes
    -----
    The system of the constituents of ``unit`` is not its own competitor, even if the
    search describes it differently: with its units in another order, with their states 0
    and 1 exchanged, or with their micro units divided in another way (see
    :class:`SearchBounds`). A system made of all the micro constituents of ``unit``
    competes only if it divides them among several units.
    """
    search = _Search(substrate, micro_history, bounds, parallel, prune, progress)
    _check_unit(substrate, unit, bounds)
    if _is_micro(unit):
        return ()
    pool, _ = search.units(unit.micro_constituents, proper=True)
    candidate = _decomposition_of(unit)
    (own,) = search.systems([candidate.constituents])
    members = _competitor_members(pool, *candidate.scope)
    systems = search.distinct_systems(_assemble_systems(members, bounds.max_background))
    return tuple(_other_systems(own, systems))


def is_intrinsic_unit(
    substrate: Substrate,
    unit: MacroUnit,
    micro_history,
    *,
    bounds: SearchBounds = _DEFAULT_BOUNDS,
    parallel: bool | None = None,
    prune: str | None = None,
    progress: bool | None = None,
) -> UnitVerdict:
    """Check whether a macro unit meets the requirements for a unit of a complex.

    The system of its constituents must have φₛ > 0 (Marshall et al. 2026, Eq. 16), and
    a higher φₛ than every competing system (Eq. 17; see :func:`competing_systems`). If
    some of its constituents are macro units, they must meet the same requirements (Fig.
    3). The mapping of the unit does not matter. A micro unit always meets the
    requirements.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    unit : MacroUnit
        The unit to check.
    micro_history : sequence
        The states of the substrate, as for :func:`complexes`.
    bounds : SearchBounds, optional
        Which macro units the competing systems can have. By default,
        ``SearchBounds()``.
    parallel : bool, optional
        As for :func:`complexes`.
    prune : {"certified", "off"}, optional
        As for :func:`complexes`. It does not change the result.
    progress : bool, optional
        As for :func:`complexes`.

    Returns
    -------
    UnitVerdict
        Whether the unit meets the requirements (``valid``), and if not, the reason and
        the strongest competing system.

    Raises
    ------
    ValueError
        If the micro grain of ``unit`` is above ``bounds.max_micro_grain``, or ``unit``
        cannot be a unit of a system in ``substrate``. The errors for ``substrate`` and
        ``micro_history`` are those of :func:`complexes`.

    Notes
    -----
    Apart from its micro grain, ``unit`` does not have to be within ``bounds``. So a
    unit can meet the requirements although a search with the same bounds would not
    consider it.

    The verdict is about the constituents that are given. If the same unit can be
    divided into constituents in several ways, a search keeps it if one of them meets
    the requirements.
    """
    search = _Search(substrate, micro_history, bounds, parallel, prune, progress)
    _check_unit(substrate, unit, bounds)
    if _is_micro(unit):
        (phi,) = search.evaluate(search.systems([(unit,)]))
        return _trivial_verdict(phi)
    # This also contains all the competitors of the constituents of the unit.
    pool, _ = search.units(unit.micro_constituents, proper=True)

    def check(candidate: MacroUnit) -> UnitVerdict:
        (verdict,) = search.judge([_decomposition_of(candidate)], pool)
        if not verdict.valid:
            return verdict
        for child in canonical_units(_as_unit(c) for c in candidate.constituents):
            # Membership proves admission. Absence does not disprove it.
            # A temporal parent may have the very same footprint, and
            # hand-supplied mappings need not be generated by the search.
            if _is_micro(child) or child in pool:
                continue
            result = check(child)
            if not result.valid:
                return replace(
                    verdict,
                    valid=False,
                    reason=Reason.INVALID_CONSTITUENT,
                    failed_constituent=(child, result),
                )
        return verdict

    return check(unit)


@dataclass(frozen=True, repr=False)
class IntrinsicUnitsResult(Displayable, ToPandasMixin):
    """The intrinsic units that a search found, and the verdict on every candidate.

    :func:`intrinsic_units` returns one. ``to_pandas()`` makes a table of the units.

    Attributes
    ----------
    units : tuple[MacroUnit, ...]
        The intrinsic units, including the micro units, in order of their number of
        micro constituents.
    verdicts : tuple[DecompositionVerdict, ...]
        A verdict for every micro unit, and for every combination of constituents,
        background apportionment and micro grain that the search tried.
    """

    units: tuple[MacroUnit, ...]
    verdicts: tuple[DecompositionVerdict, ...]

    def units_by_footprint(self) -> dict[tuple[int, ...], tuple[MacroUnit, ...]]:
        """Group the units by the micro units that they are made of.

        Returns
        -------
        dict[tuple[int, ...], tuple[MacroUnit, ...]]
            For each set of micro units, the units made of exactly those.
        """
        grouped: dict[tuple[int, ...], list[MacroUnit]] = {}
        for unit in self.units:
            grouped.setdefault(unit.micro_constituents, []).append(unit)
        return {k: tuple(v) for k, v in grouped.items()}

    def _to_pandas(self):
        """One row per intrinsic unit: micro footprint, grains, mapping, and
        background apportionment."""
        rows = [
            {
                "micro_constituents": unit.micro_constituents,
                "update_grain": unit.update_grain,
                "micro_grain": unit.micro_grain,
                "mapping": unit.mapping,
                "background_apportionment": unit.background_apportionment,
            }
            for unit in self.units
        ]
        columns = [
            "micro_constituents",
            "update_grain",
            "micro_grain",
            "mapping",
            "background_apportionment",
        ]
        return records_to_frame(rows, columns=columns)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        n_micro = sum(map(_is_micro, self.units))
        n_derived = len(self.units) - n_micro
        n_valid = sum(v.verdict.valid for v in self.verdicts)
        rows = (
            Row("Units", f"{len(self.units)} ({n_micro} micro, {n_derived} derived)"),
            Row("Verdicts", f"{len(self.verdicts)} ({n_valid} valid)"),
        )
        sections = [Section(rows=rows)]
        if self.units:
            sections.append(
                Section(
                    label="Intrinsic units",
                    body=(
                        capped_table(
                            ("Footprint", "Grain", "Mapping"),
                            self.units,
                            lambda u: (
                                fmt.fmt_units(u.micro_constituents),
                                u.micro_grain,
                                "".join(map(str, u.mapping)),
                            ),
                            total=len(self.units),
                        ),
                    ),
                )
            )
        return Description(
            title="IntrinsicUnitsResult",
            sections=tuple(sections),
            compact=(
                f"IntrinsicUnitsResult({len(self.units)} units,"
                f" {len(self.verdicts)} verdicts)"
            ),
        )


def intrinsic_units(
    substrate: Substrate,
    micro_history,
    *,
    bounds: SearchBounds = _DEFAULT_BOUNDS,
    parallel: bool | None = None,
    prune: str | None = None,
    progress: bool | None = None,
) -> IntrinsicUnitsResult:
    """Find the units of a substrate that meet the requirements for units of a complex.

    They are the micro units, and the macro units within ``bounds`` that
    :func:`is_intrinsic_unit` accepts. :func:`complexes` goes on to find out which of
    them are the units of a complex. The errors and the warning are the same as for that
    function.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    micro_history : sequence
        The states of the substrate, as for :func:`complexes`.
    bounds : SearchBounds, optional
        Which macro units to consider. By default, ``SearchBounds()``.
    parallel : bool, optional
        As for :func:`complexes`.
    prune : {"certified", "off"}, optional
        As for :func:`complexes`. It does not change the result.
    progress : bool, optional
        As for :func:`complexes`.

    Returns
    -------
    IntrinsicUnitsResult
        The units, and the verdict on every candidate.
    """
    search = _Search(substrate, micro_history, bounds, parallel, prune, progress)
    units, verdicts = search.units()
    search.warn_dropped()
    return IntrinsicUnitsResult(units=units, verdicts=verdicts)


def valid_systems(
    substrate: Substrate,
    micro_history,
    *,
    bounds: SearchBounds = _DEFAULT_BOUNDS,
    parallel: bool | None = None,
    prune: str | None = None,
    progress: bool | None = None,
) -> tuple[MacroSystem, ...]:
    """List the systems that can be formed from the intrinsic units of a substrate.

    They are the set P(u) of Marshall et al. (2026), Eq. 20, within ``bounds``. No two
    units of a system have a micro constituent or an apportioned background unit in
    common (Eq. 19). :func:`complexes` goes on to compute the φₛ of these systems. The
    errors and the warning are the same as for that function.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    micro_history : sequence
        The states of the substrate, as for :func:`complexes`.
    bounds : SearchBounds, optional
        Which macro units to consider. By default, ``SearchBounds()``.
    parallel : bool, optional
        As for :func:`complexes`.
    prune : {"certified", "off"}, optional
        As for :func:`complexes`. It does not change the result.
    progress : bool, optional
        As for :func:`complexes`.

    Returns
    -------
    tuple[MacroSystem, ...]
        The systems, without those in a state that no earlier state could have led to.
    """
    search = _Search(substrate, micro_history, bounds, parallel, prune, progress)
    units, _ = search.units()
    systems = search.distinct_systems(_assemble_systems(units, bounds.max_background))
    search.warn_dropped()
    return tuple(systems)


@dataclass(frozen=True)
class EvaluationRecord:
    """A candidate system of a search, with its φₛ or an upper bound on it.

    Attributes
    ----------
    system : MacroSystem
        The candidate system.
    phi : float or None
        φₛ, or ``None`` if ``gated`` is true.
    ii_ceiling : float or None
        An upper bound on φₛ, if the search computed one.
    gated : bool
        Whether φₛ was not computed, because its upper bound is below the φₛ of an
        overlapping complex.
    """

    system: MacroSystem
    phi: float | None
    ii_ceiling: float | None = None
    gated: bool = False


@dataclass(frozen=True, repr=False)
class ComplexesResult(Displayable, ToPandasMixin, Serializable):
    """The complexes that a search across grains found.

    :func:`complexes` returns one, and so does :func:`pyphi.analyze` with ``grains``. It
    is a sequence of its complexes, so ``len(result)``, ``result[0]`` and iteration
    work. ``to_pandas()`` makes a table of them, and ``save()`` writes the result to a
    file.

    Attributes
    ----------
    complexes : tuple[Complex, ...]
        The complexes, from the highest φₛ to the lowest. No two share a micro unit. The
        ``macro_units`` of each one are its units, and its ``excluded`` are the
        candidates that overlap it.
    records : tuple[EvaluationRecord, ...]
        All the candidate systems.
    ties : tuple[tuple[MacroSystem, ...], ...]
        Groups of overlapping candidates that have the same φₛ and also the same Φ, so
        that none of them is a complex.
    """

    complexes: tuple[Any, ...]
    records: tuple[EvaluationRecord, ...]
    ties: tuple[tuple[MacroSystem, ...], ...]

    @property
    def maximal_complex(self):
        """The complex with the highest φₛ.

        If there is no complex, this is a :class:`~pyphi.models.complex.Complex` without
        units, which is false in a boolean test.
        """
        if self.complexes:
            return self.complexes[0]
        from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
        from pyphi.models.complex import Complex

        substrate = self.records[0].system.micro_substrate if self.records else None
        return Complex(
            sia=NullSystemIrreducibilityAnalysis(),
            substrate=substrate,
            unit_indices=(),
            is_maximal=True,
            macro_units=(),
        )

    def __len__(self) -> int:
        return len(self.complexes)

    def __iter__(self):
        return iter(self.complexes)

    def __getitem__(self, index: Any) -> Any:
        return self.complexes[index]

    def plot(self, **kwargs: Any) -> Any:
        """Plot the complexes with :func:`pyphi.visualize.plot_complexes`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_complexes`.

        Returns
        -------
        Any
            The Plotly figure.
        """
        from pyphi.visualize import plot_complexes

        return plot_complexes(self, **kwargs)

    def _to_pandas(self):
        """One row per complex: its micro footprint, each unit's micro
        constituents and micro grain, and the complex's own record."""
        rows = []
        for complex_ in self.complexes:
            macro_units, grains = _complex_units(complex_)
            rows.append(
                {
                    "unit_indices": complex_.unit_indices,
                    "macro_units": macro_units,
                    "grains": grains,
                    **complex_._pandas_record(),
                }
            )
        # With no complex, the null complex's record supplies the columns.
        columns = (
            None
            if rows
            else [
                "unit_indices",
                "macro_units",
                "grains",
                *(
                    column
                    for column in self.maximal_complex._pandas_record()
                    if column != "unit_indices"
                ),
            ]
        )
        return records_to_frame(rows, columns=columns)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        from pyphi.conf.formalism import IITConfig

        cls = type(self).__name__
        n_gated = sum(record.gated for record in self.records)
        rows = [
            Row("Complexes", len(self.complexes)),
            Row("Candidate systems", len(self.records)),
        ]
        if n_gated:
            rows.append(Row("Ruled out by a bound on φ_s", n_gated))
        rows.append(Row("Unresolved ties", len(self.ties)))
        # As on an Analysis card, the version of IIT is shown only when it is
        # not the default. It is read from the complexes' analyses, so a
        # result with no complex has none to show.
        if self.complexes:
            formalism = _recorded_formalism(self.complexes[0].sia)
            if formalism != IITConfig.version:
                rows.append(Row("Formalism", formalism))
        sections = [Section(rows=tuple(rows))]
        if self.complexes:
            sections.append(
                Section(
                    label="Complexes",
                    body=(
                        capped_table(
                            ("φ_s", "Units", "Macro units", "Grains"),
                            self.complexes,
                            _complex_row,
                            total=len(self.complexes),
                        ),
                    ),
                )
            )
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=(
                f"{cls}({len(self.complexes)} complexes,"
                f" {len(self.records)} candidate systems)"
            ),
        )


def _complex_units(complex_) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Each unit's micro constituents and each unit's micro grain."""
    units = complex_.macro_units or ()
    return (
        tuple(unit.micro_constituents for unit in units),
        tuple(unit.micro_grain for unit in units),
    )


def _complex_row(complex_) -> tuple[str, str, str, str]:
    """One table row of a :class:`ComplexesResult` card: φₛ, the micro
    footprint, each unit's micro constituents, and each unit's micro grain."""
    units, grains = _complex_units(complex_)
    return (
        format_value(complex_.phi),
        complex_._units(),
        fmt.fmt_groups(units, getattr(complex_.substrate, "unit_labels", None)),
        " ".join(map(str, grains)),
    )


def complexes(
    substrate: Substrate,
    micro_history,
    *,
    bounds: SearchBounds = _DEFAULT_BOUNDS,
    parallel: bool | None = None,
    prune: str | None = None,
    progress: bool | None = None,
) -> ComplexesResult:
    """Find the complexes of a substrate across grains.

    The candidates are the systems of intrinsic units within ``bounds`` (see
    :func:`valid_systems`). The one with the highest φₛ is a complex. Every candidate
    that shares micro units with it is excluded, and the rule is repeated among the rest
    (Marshall et al. 2026, Eq. 20).

    ``pyphi.analyze(substrate, state, grains=True)`` calls this function. For micro
    units alone, use
    :meth:`Substrate.complexes() <pyphi.substrate.Substrate.complexes>`.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    micro_history : sequence
        The current state of the whole substrate. If ``bounds`` allows update grains
        above 1, it must be a sequence of states at successive updates, oldest first and
        ending with the current one. At least ``bounds.max_micro_grain`` of them are
        needed.
    bounds : SearchBounds, optional
        Which macro units to consider. By default, ``SearchBounds()``, which considers
        those made of up to four micro units, over a single update.
    parallel : bool, optional
        Whether to evaluate the candidate systems in parallel. By default,
        ``config.infrastructure.parallel_macro_system_evaluation`` decides.
    prune : {"certified", "off"}, optional
        ``"certified"`` does not compute the φₛ of a candidate if an upper bound shows
        that it cannot change which systems are complexes. ``"off"`` computes all of
        them. The complexes are the same either way. The default is ``"certified"`` if
        there is such a bound for the configured version of IIT, and otherwise
        ``"off"``.
    progress : bool, optional
        Whether to show a progress bar. By default, the configuration decides.

    Returns
    -------
    ComplexesResult
        The complexes, all the candidates and any ties.

    Raises
    ------
    ValueError
        If the substrate is not binary, ``micro_history`` is too short or has an invalid
        state, or macro units are not defined for the configuration, as under IIT 3.0.
    pyphi.exceptions.StateUnreachableError
        If a state in ``micro_history`` cannot follow the one before it, or if nothing
        leads to the current state and ``bounds`` allows no unit with several updates.
    pyphi.conf.ConfigurationError
        If ``prune`` is ``"certified"`` and there is no upper bound for the configured
        version of IIT.

    Warns
    -----
    PyPhiWarning
        If candidates were left out because no earlier state could have led to their
        current state.

    Notes
    -----
    If overlapping candidates have the same φₛ, the one with the higher Φ is the
    complex. If Φ is the same too, none of them is, and they are listed in ``ties``.

    If ``prune`` is ``"certified"``, the candidates in ``records``, and in the
    ``excluded`` of a complex, include some whose φₛ was not computed. They have
    ``gated=True`` and an upper bound, and their φₛ might be 0.

    The number of candidates grows extremely fast with the size of the substrate. Count
    them first with :func:`~pyphi.macro.estimate.estimate_search`.

    Examples
    --------
    Two units that are rarely 1 unless both were 1 before. The complex is not the system
    of the two units, but a single macro unit that is 1 when at least one of them is:

    >>> from pyphi import examples
    >>> substrate = examples.marshall_2026_fig4_substrate()
    >>> result = complexes(substrate, (0, 0))
    >>> [round(float(found.phi), 3) for found in result]
    [0.148]
    >>> unit = result[0].macro_units[0]
    >>> unit.micro_constituents, unit.mapping
    ((0, 1), (0, 1, 1, 1))
    """
    search = _Search(substrate, micro_history, bounds, parallel, prune, progress)
    units, _ = search.units()
    systems = search.distinct_systems(_assemble_systems(units, bounds.max_background))
    if search.certified:
        search.bound(systems)

    def candidate(system):
        return Candidate(
            footprint=frozenset(_system_micro_indices(system.macro_units)),
            phi=search.phi(system),
            sia_provider=system.sia,
            system_provider=lambda: system,
            macro_units=system.macro_units,
            ceiling=search.ceiling(system),
        )

    def evaluate(batch):
        return search.evaluate(candidate.system_provider() for candidate in batch)

    candidates = [candidate(system) for system in systems]
    found, ties = find_complexes(substrate, candidates, evaluate)
    search.warn_dropped()
    return ComplexesResult(
        complexes=found,
        records=tuple(
            EvaluationRecord(
                system=system,
                phi=candidate.phi,
                ii_ceiling=None if candidate.ceiling == math.inf else candidate.ceiling,
                gated=candidate.phi is None,
            )
            for candidate, system in zip(candidates, systems, strict=True)
        ),
        ties=tuple(tuple(c.system_provider() for c in tied) for tied in ties),
    )
