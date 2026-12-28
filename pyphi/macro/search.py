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
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import exceptions
from pyphi import numerics
from pyphi import validate
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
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
from pyphi.models import fmt
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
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
    from pyphi.conf import config as _config

    version = _config.formalism.iit.version
    if version == "IIT_3_0":
        raise ValueError(
            "the intrinsic-units macro framework is not defined for "
            f"IIT_3_0; got config.formalism.iit.version={version!r}"
        )
    _require_marginalized_background()


_INT_BOUNDS = (
    "max_constituents",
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
    max_constituents : int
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

    max_constituents: int = 4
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
        if self.max_constituents < 1:
            raise ValueError(
                f"max_constituents must be >= 1; got {self.max_constituents}"
            )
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
        limit: int = 1_000_000,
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
        limit : int, optional
            Stop counting soon after this many candidates. The default is 1,000,000.

        Returns
        -------
        SearchEstimate
            The counts.
        """
        from pyphi.macro.estimate import estimate_search

        return estimate_search(substrate, bounds=self, formalism=formalism, limit=limit)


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
        num_states = (2**num_constituents) ** update_grain
        if num_states > bounds.exhaustive_cap:
            raise ValueError(
                f"EXHAUSTIVE mappings for {num_constituents} constituents "
                f"at update grain {update_grain} require {num_states} "
                f"sequence-states, above exhaustive_cap={bounds.exhaustive_cap}"
            )
        for index in range(1, 2**num_states - 1):
            add(tuple((index >> k) & 1 for k in range(num_states)))
    return tuple(tables)


def _system_of(substrate, units, micro_history) -> MacroSystem | None:
    """The system of ``units`` over the full universe, or None.

    Returns None when the system's state is unreachable under its own
    TPM: such a system specifies no cause and cannot exist (φₛ = 0).
    """
    units = canonical_units(units)
    needed = max(unit.micro_grain for unit in units)
    window = micro_history[len(micro_history) - needed :]
    try:
        return MacroSystem.from_micro(substrate, units, window)
    except exceptions.StateUnreachableError:
        return None


def _system_of_cached(substrate, units, micro_history, system_cache):
    """``_system_of`` memoized on canonical unit order for one run.

    Sharing constructions between the collect and judge phases avoids
    rebuilding the same macro TPMs twice.
    """
    key = canonical_units(units)
    if key not in system_cache:
        system_cache[key] = _system_of(substrate, units, micro_history)
    return system_cache[key]


def _warn_dropped(system_cache) -> None:
    """Issue one warning for the unreachable candidates of a finished run.

    ``system_cache`` maps each candidate's units to its system, or to None
    when the candidate was dropped (see :func:`_system_of`).
    """
    dropped = Counter(
        max(unit.micro_grain for unit in units)
        for units, system in system_cache.items()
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


class _PhiMemo(dict):
    """φₛ of the systems evaluated in one search.

    Maps each evaluated :class:`~pyphi.macro.system.MacroSystem` to its
    φₛ, in evaluation order.

    Attributes
    ----------
    by_kernel : dict
        The same φₛ values keyed on :func:`_kernel_key`. A system whose
        key is present takes its φₛ from here, with no analysis of its
        own.

    Notes
    -----
    Systems built from different units can have the same macro TPMs in
    the same state: two mappings over one pair of exchangeable micro
    units that each read out one of the pair, for example. Such systems
    are distinct keys of the mapping, because they differ in their units,
    and one key of ``by_kernel``. Equality is of the stored bytes, so
    systems whose TPMs agree only up to rounding are analyzed separately.

    Sharing is exact. The system irreducibility analysis reads a macro
    system only through what the kernel fingerprint digests (the effect
    TPM and connectivity of the macro substrate, the cause TPM, the
    state, the unit indices and the partition) and through the active
    configuration, which is fixed for the duration of a run, so two
    systems with equal fingerprints undergo the same computation on the
    same numbers.
    """

    __slots__ = ("by_kernel",)

    def __init__(self) -> None:
        super().__init__()
        self.by_kernel: dict[Any, float] = {}


def _kernel_key(system: MacroSystem) -> Any:
    """The key under which a system's φₛ is shared: its kernel
    fingerprint (:attr:`~pyphi.macro.system.MacroSystem._fingerprint`)."""
    return system._fingerprint


def _kernel_phis(memo) -> dict[Any, float]:
    """The φₛ-by-kernel table that goes with ``memo``.

    A plain mapping carries none, and sharing is then confined to the
    systems of one call.
    """
    return memo.by_kernel if isinstance(memo, _PhiMemo) else {}


def _phi(substrate, units, micro_history, memo, system_cache):
    """Memoized ``(system, φₛ)`` of the system of ``units``."""
    system = _system_of_cached(substrate, units, micro_history, system_cache)
    if system is None:
        return None, None
    if system not in memo:
        kernel_phis = _kernel_phis(memo)
        key = _kernel_key(system)
        if key not in kernel_phis:
            kernel_phis[key] = float(system.sia().phi)
        memo[system] = kernel_phis[key]
    return system, memo[system]


def _evaluate_one(item) -> float:
    """Worker entry: φₛ of one ``(system, system_state)`` pair.

    ``system_state`` may be ``None``; when given, it is the precomputed
    intrinsic-information state specification, forwarded to ``sia`` so
    it is not recomputed. The inner ``sia`` runs sequentially: the
    dispatcher enters ``config.override(parallel=False)`` around the
    ``map_reduce`` call (see :func:`_evaluate_systems`), so process
    workers inherit it via the config snapshot and thread workers see
    the parent's single override. The worker body opens no override of its
    own.
    """
    system, system_state = item
    kwargs = {} if system_state is None else {"system_state": system_state}
    return float(system.sia(**kwargs).phi)


def _evaluate_systems(systems, memo, parallel_kwargs=None, system_states=None) -> None:
    """Evaluate ``systems`` and merge φₛ into ``memo`` in order.

    Systems already in the memo, duplicates within the batch, and
    ``None`` (unreachable) entries are skipped. Of the surviving
    systems, one per kernel not yet analyzed in this run (the first, in
    dispatch order) is evaluated -- in parallel when the macro option is
    enabled, otherwise in-process under the ambient config -- and the
    others take the φₛ of their kernel (see :class:`_PhiMemo`). Every
    surviving system is inserted into the memo in dispatch order, so a
    parallel run's memo (and every result derived from it) is identical
    to a sequential one's. ``system_states`` optionally maps systems to
    precomputed intrinsic-information state specifications, forwarded
    to each ``sia`` call.
    """
    from pyphi import conf as _conf
    from pyphi.conf import config as _config
    from pyphi.parallel import map_reduce

    pending: list[MacroSystem] = []
    seen: set[MacroSystem] = set()
    for system in systems:
        if system is None or system in memo or system in seen:
            continue
        seen.add(system)
        pending.append(system)
    if not pending:
        return
    states = system_states or {}
    kernel_phis = _kernel_phis(memo)
    keys = [_kernel_key(system) for system in pending]
    # The first system of each kernel that has no φₛ yet, in dispatch order.
    representatives: dict[Any, MacroSystem] = {}
    for system, key in zip(pending, keys, strict=True):
        if key not in kernel_phis:
            representatives.setdefault(key, system)
    to_evaluate = list(representatives.values())
    pkwargs = _conf.parallel_kwargs(
        _config.infrastructure.parallel_macro_system_evaluation,
        **(parallel_kwargs or {}),
    )
    if not to_evaluate:
        phis = []
    elif pkwargs.get("parallel"):
        pkwargs["ordered"] = True
        pkwargs["total"] = len(to_evaluate)
        pkwargs.setdefault("desc", "Evaluating macro systems")
        # Force the inner ``sia`` calls sequential so search-level
        # parallelism stays one pool deep (nested pools merely
        # oversubscribe). The override is entered once here, after the
        # dispatch decision: process workers inherit it through the
        # config snapshot captured at dispatch, and thread workers read
        # the parent's live config directly. Opening the override inside
        # each worker body instead would interleave enter/exit pairs on
        # the shared global under the thread backend.
        with _config.override(parallel=False):
            phis = map_reduce(
                _evaluate_one,
                [(system, states.get(system)) for system in to_evaluate],
                **pkwargs,
            )
    else:
        phis = []
        for system in to_evaluate:
            state = states.get(system)
            kwargs = {} if state is None else {"system_state": state}
            phis.append(float(system.sia(**kwargs).phi))
    kernel_phis.update(zip(representatives, phis, strict=True))
    for system, key in zip(pending, keys, strict=True):
        memo[system] = kernel_phis[key]


def _certified_ceiling_modes() -> tuple[bool, bool]:
    """Return ``(use_ii, use_perturbation)`` for the active configuration.

    ``use_ii`` holds when the active system measure applies the
    intrinsic-information requirement (φₛ ≤ ii, Mayner et al. 2026, Eq. 23).
    ``use_perturbation`` holds when the single-sender effect-perturbation
    chord bound certifies φₛ for binary systems under the active partition
    scheme and tie-resolution rule (both IIT 4.0 2023 and 2026).
    """
    from pyphi.conf import config as _config
    from pyphi.formalism.iit4 import bounds as _bounds
    from pyphi.measures.distribution import resolve_system_measure

    measure = resolve_system_measure(_config.formalism.iit.system_phi_measure)
    use_ii = bool(getattr(measure, "applies_intrinsic_information_requirement", False))
    tol = 10.0 ** (-int(_config.numerics.precision))
    use_perturbation = tol < 0.5 and _bounds._effect_perturbation_applicable()
    return use_ii, use_perturbation


def _resolve_prune(prune: str | None) -> str:
    """Resolve the ``prune`` mode against the active formalism configuration.

    ``None`` selects ``"certified"`` whenever at least one certified φₛ
    ceiling applies (the intrinsic-information requirement and/or the
    single-sender effect-perturbation bound), and ``"off"`` otherwise.
    Requesting ``"certified"`` when no certified ceiling applies raises
    :class:`~pyphi.conf.ConfigurationError`.
    """
    from pyphi.conf import ConfigurationError
    from pyphi.conf import config as _config

    if prune not in (None, "certified", "off"):
        raise ValueError(f"prune must be 'certified', 'off', or None; got {prune!r}")
    if prune == "off":
        return "off"
    use_ii, use_perturbation = _certified_ceiling_modes()
    supported = use_ii or use_perturbation
    if prune == "certified" and not supported:
        raise ConfigurationError(
            "prune='certified' requires either the intrinsic-information "
            "requirement (system_phi_measure='INTRINSIC_INFORMATION') or "
            "IIT 4.0 with DIRECTED_SET_PARTITION and a minimizing "
            "NORMALIZED_PHI/PHI tie strategy; neither holds under "
            f"(version={_config.formalism.iit.version!r}, "
            f"system_phi_measure={_config.formalism.iit.system_phi_measure!r}, "
            f"system_partition_scheme={_config.formalism.iit.system_partition_scheme!r})"
        )
    return "certified" if supported else "off"


def _strictly_below(x: float, y: float) -> bool:
    """True when ``x < y`` beyond ``config.numerics.precision``."""
    from pyphi import numerics as _numerics

    return x < y and not _numerics.eq(x, y)


def _ii_ceiling(system):
    """``(ceiling, system_state)``: the intrinsic-information φₛ upper bound.

    The ceiling is the minimum across directions of the maximum
    intrinsic specification among the retained states in each direction,
    bounded below by zero.
    It bounds ii(s), and through Eq. 23 also φₛ.
    The returned state specification is the same object ``sia`` computes
    before its partition sweep, so callers can pass it back to ``sia``
    to avoid recomputation. A missing direction contributes 0.0 (no
    specified cause or effect certifies φₛ = 0).
    """
    from pyphi.conf import config as _config
    from pyphi.formalism.iit4 import system_intrinsic_specification
    from pyphi.measures.distribution import resolve_mechanism_measure

    state = system_intrinsic_specification(
        system,
        specification_measure=resolve_mechanism_measure(
            _config.formalism.iit.specification_measure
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


def _certified_ceiling(system, *, floor_phi: float | None = None):
    """``(ceiling, system_state)``: tightest active certified φₛ upper bound.

    Combines :func:`_ii_ceiling` (when the intrinsic-information requirement
    applies) with the O(m²) single-sender effect-perturbation ceiling (when
    applicable). Under IIT 4.0 (2023) without the requirement, or whenever
    the perturbation ceiling alone certifies ``φₛ = 0`` or ``φₛ < floor_phi``,
    returns the perturbation ceiling with ``system_state=None`` without
    computing repertoires or specified states.
    """
    from pyphi import numerics as _numerics
    from pyphi.formalism.iit4 import bounds as _bounds

    use_ii, use_perturbation = _certified_ceiling_modes()
    pert = (
        _bounds._effect_perturbation_gating_ceiling(system) if use_perturbation else None
    )
    if not use_ii:
        return (math.inf if pert is None else pert), None
    if pert is not None and (
        pert == 0.0
        or (
            floor_phi is not None
            and _numerics.strictly_positive(floor_phi)
            and _strictly_below(pert, floor_phi)
        )
    ):
        return pert, None
    ii, state = _ii_ceiling(system)
    ceiling = min(ii, pert) if pert is not None else ii
    return ceiling, state


def _compute_ceilings(systems, ceilings, parallel_kwargs=None, *, floors=None) -> None:
    """Merge ``(ceiling, system_state)`` for ``systems`` into
    ``ceilings`` in dispatch order, skipping entries already present,
    duplicates, and ``None`` systems (mirrors
    :func:`_evaluate_systems`).

    When ``floors`` maps a system to a positive incumbent φₛ and the cheap
    effect-perturbation bound already certifies ``φₛ < floor_phi``, the
    perturbation ceiling is recorded directly without invoking
    :func:`_ii_ceiling`.
    """
    from pyphi import conf as _conf
    from pyphi import numerics as _numerics
    from pyphi.conf import config as _config
    from pyphi.formalism.iit4 import bounds as _bounds
    from pyphi.parallel import map_reduce

    pending = []
    seen = set()
    for system in systems:
        if system is None or system in ceilings or system in seen:
            continue
        seen.add(system)
        pending.append(system)
    if not pending:
        return
    use_ii, use_perturbation = _certified_ceiling_modes()
    results: list[tuple[float, Any] | None] = [None] * len(pending)
    need_ii: list[tuple[int, MacroSystem, float | None]] = []
    for i, system in enumerate(pending):
        pert = (
            _bounds._effect_perturbation_gating_ceiling(system)
            if use_perturbation
            else None
        )
        if not use_ii:
            results[i] = (math.inf if pert is None else pert, None)
            continue
        floor_phi = floors.get(system) if floors is not None else None
        if pert is not None and (
            pert == 0.0
            or (
                floor_phi is not None
                and _numerics.strictly_positive(floor_phi)
                and _strictly_below(pert, floor_phi)
            )
        ):
            results[i] = (pert, None)
        else:
            need_ii.append((i, system, pert))
    if need_ii:
        pkwargs = _conf.parallel_kwargs(
            _config.infrastructure.parallel_macro_system_evaluation,
            **(parallel_kwargs or {}),
        )
        ii_systems = [system for _, system, _ in need_ii]
        if pkwargs.get("parallel"):
            pkwargs["ordered"] = True
            pkwargs["total"] = len(ii_systems)
            pkwargs.setdefault("desc", "Computing certified ceilings")
            # Single parent-side override; see the note in _evaluate_systems.
            with _config.override(parallel=False):
                ii_results = map_reduce(_ii_ceiling, ii_systems, **pkwargs)
        else:
            ii_results = [_ii_ceiling(system) for system in ii_systems]
        for (i, _system, pert), (ii, state) in zip(need_ii, ii_results, strict=True):
            ceiling = min(ii, pert) if pert is not None else ii
            results[i] = (ceiling, state)
    for system, result in zip(pending, results, strict=True):
        assert result is not None
        ceilings[system] = result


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
            np.allclose(x.factor(i), y.factor(i), rtol=0.0, atol=numerics._epsilon())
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


def _assemble_systems(pool, background_cap: int):
    """Nonempty unit sets with pairwise-disjoint stakes (Eq. 19).

    Yields tuples in depth-first inclusion order over ``pool``.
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


def _systems_of(units, substrate, micro_history, bounds, system_cache):
    """The systems that some units of the pool can form, each once.

    Of the systems that are the same (see :func:`_same_system`), one with the fewest
    apportioned background units is kept. Systems in a state that no earlier state could
    have led to are left out.
    """
    systems = [
        system
        for combo in _assemble_systems(units, bounds.max_background)
        if (system := _system_of_cached(substrate, combo, micro_history, system_cache))
        is not None
    ]
    # No two units of the pool are the same. So without background, no two systems are.
    if not any(unit.background_apportionment for unit in units):
        return systems
    kept: dict[tuple, list[MacroSystem]] = {}
    for system in sorted(
        systems,
        key=lambda s: sum(len(u.background_apportionment) for u in s.macro_units),
    ):
        same_units = kept.setdefault(
            tuple(unit._micro_terms for unit in system.macro_units), []
        )
        if not any(_same_system(system, other) for other in same_units):
            same_units.append(system)
    chosen = set(itertools.chain.from_iterable(kept.values()))
    return [system for system in systems if system in chosen]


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


def _f(
    substrate,
    V,
    W,
    footprint,
    tau,
    pool,
    micro_history,
    bounds,
    memo,
    system_cache,
    ceilings,
    gates,
    mode,
):
    """``f(U^J, W^J, τ_J)``: competitor entries ``(system, φₛ)`` (Eq. 17).

    Under the certified prune, a competitor whose certified φₛ ceiling is
    strictly below the candidate's φₛ at precision carries ``None`` in
    place of φₛ: it cannot beat or tie the candidate, so its partition
    sweep is skipped.
    """
    from pyphi import numerics as _numerics

    members = _competitor_members(pool, footprint, W, tau)
    own = _system_of_cached(substrate, V, micro_history, system_cache)
    phi_V = None
    if mode == "certified":
        _, phi_V = _phi(substrate, V, micro_history, memo, system_cache)
    entries = []
    for system in _systems_of(members, substrate, micro_history, bounds, system_cache):
        if own is not None and _same_system(system, own):
            continue
        if (
            mode == "certified"
            and system not in memo
            and phi_V is not None
            and _numerics.strictly_positive(phi_V)
        ):
            if system not in ceilings:
                ceilings[system] = _certified_ceiling(system, floor_phi=phi_V)
            ceiling = ceilings[system][0]
            if _strictly_below(ceiling, phi_V):
                gates[system] = ceiling
                entries.append((system, None))
                continue
        _, phi = _phi(substrate, system.macro_units, micro_history, memo, system_cache)
        entries.append((system, phi))
    return entries


def _update_grains(V, bounds: SearchBounds) -> range:
    """The update grains a decomposition's variants take.

    A single-constituent decomposition is pure grain raising, so its
    variants start at update grain 2 (a grain-1 wrap is the constituent
    relabeled).
    """
    return range(2 if len(V) == 1 else 1, bounds.max_update_grain + 1)


def _variants(V, W, bounds: SearchBounds, update_grain: int) -> list[MacroUnit]:
    """The mapped unit variants of a valid decomposition at one update grain."""
    constituents = tuple(_as_constituent(u) for u in canonical_units(V))
    return [
        MacroUnit(constituents, update_grain, mapping, W)
        for mapping in candidate_mappings(len(V), update_grain, bounds)
    ]


def _max_tau(V, bounds: SearchBounds) -> int:
    """The largest micro grain τ_J among a decomposition's variants."""
    return bounds.max_update_grain * V[0].micro_grain


def _judge(
    substrate,
    V,
    W,
    footprint,
    tau,
    micro_history,
    bounds,
    pool,
    memo,
    system_cache,
    ceilings,
    gates,
    mode,
):
    _, phi = _phi(substrate, V, micro_history, memo, system_cache)
    entries = _f(
        substrate,
        V,
        W,
        footprint,
        tau,
        pool,
        micro_history,
        bounds,
        memo,
        system_cache,
        ceilings,
        gates,
        mode,
    )
    competitors = [(s, p) for s, p in entries if p is not None]
    num_gated = sum(1 for _, p in entries if p is None)
    return judge_candidate(0.0 if phi is None else phi, competitors, num_gated=num_gated)


def _trivial_verdict(phi) -> UnitVerdict:
    return UnitVerdict(
        valid=True,
        reason=Reason.VALID,
        phi=0.0 if phi is None else float(phi),
        witness=None,
        witness_phi=None,
        num_competitors=0,
    )


def _is_micro(unit: MacroUnit) -> bool:
    """Micro for gating purposes: one micro constituent at grain 1.

    Eqs. 16-17 gate macroing only; micro units are axiomatically valid.
    """
    return len(unit.micro_constituents) == 1 and unit.micro_grain == 1


def _unit_history_requirement(unit: MacroUnit, bounds: SearchBounds) -> int:
    if unit.micro_grain > bounds.max_micro_grain:
        raise ValueError(
            f"unit micro_grain {unit.micro_grain} exceeds bounds.max_micro_grain "
            f"{bounds.max_micro_grain}; increase max_update_grain or max_depth"
        )
    return bounds.max_micro_grain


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


def _class_combos(candidates, pool_at_class_start, bounds):
    """Unit-combos a size class needs, in sequential-first-need order.

    For each candidate ``(footprint, V, W)``: the constituent units
    ``V``, then each competitor combo at the candidate's largest update
    grain in ``_assemble_systems`` order. The competitor sets of smaller
    grains are subsets of that one. This mirrors the order in which the
    judge phase requests systems lazily, so batch evaluation warms the
    memo identically to a sequential run.
    """
    for footprint, V, W in candidates:
        yield V
        members = _competitor_members(
            pool_at_class_start, footprint, W, _max_tau(V, bounds)
        )
        yield from _assemble_systems(members, bounds.max_background)


def _warm_certified_class(
    candidates,
    pool_at_class_start,
    substrate,
    micro_history,
    bounds,
    memo,
    system_cache,
    ceilings,
    parallel_kwargs,
) -> None:
    """Staged memo/ceiling warm-up for one size-class depth under certified pruning.

    Evaluates candidate systems first (providing gate incumbents), computes
    competitor ceilings using each competitor's permutation-invariant minimum
    incumbent floor, and evaluates only surviving competitors.
    """
    from pyphi import numerics as _numerics

    v_systems = [
        _system_of_cached(substrate, V, micro_history, system_cache)
        for _fp, V, _W in candidates
    ]
    _evaluate_systems(v_systems, memo, parallel_kwargs)
    combo_systems: list = []
    combo_gate_phi: list = []
    for (footprint, V, W), v_system in zip(candidates, v_systems, strict=True):
        phi_V = None if v_system is None else memo.get(v_system)
        members = _competitor_members(
            pool_at_class_start, footprint, W, _max_tau(V, bounds)
        )
        for combo in _assemble_systems(members, bounds.max_background):
            system = _system_of_cached(substrate, combo, micro_history, system_cache)
            if system is None or system in memo:
                continue
            combo_systems.append(system)
            combo_gate_phi.append(phi_V)
    min_gate_phi: dict = {}
    for system, phi_V in zip(combo_systems, combo_gate_phi, strict=True):
        if system in ceilings:
            continue
        if phi_V is None or not _numerics.strictly_positive(phi_V):
            min_gate_phi[system] = None
        elif system not in min_gate_phi or (
            min_gate_phi[system] is not None and phi_V < min_gate_phi[system]
        ):
            min_gate_phi[system] = phi_V
    _compute_ceilings(min_gate_phi, ceilings, parallel_kwargs, floors=min_gate_phi)
    survivors = []
    survivor_seen: set = set()
    for system, phi_V in zip(combo_systems, combo_gate_phi, strict=True):
        if system in survivor_seen or system in memo:
            continue
        if (
            phi_V is not None
            and _numerics.strictly_positive(phi_V)
            and _strictly_below(ceilings[system][0], phi_V)
        ):
            continue
        survivor_seen.add(system)
        survivors.append(system)
    _evaluate_systems(
        survivors,
        memo,
        parallel_kwargs,
        system_states={s: ceilings[s][1] for s in survivors},
    )


def _derive_units(
    substrate,
    micro_history,
    bounds,
    memo,
    system_cache,
    *,
    within=None,
    proper=False,
    parallel_kwargs=None,
    ceilings=None,
    gates=None,
    mode="off",
):
    """Find the intrinsic units within ``bounds``, level by level.

    This is the recursion of Marshall et al. (2026), "Applying the postulates to units".
    Level 0 is the micro units. All the levels are completed for units of one size
    (their number of micro constituents) before the next size begins. This supplies
    every candidate with its full set of competitors, which are made of smaller units.
    Within a size, each level derives candidates from units of the levels below and
    batches their φₛ evaluations before the judgments run sequentially over the memo.
    Under the certified prune the batching runs in stages: the candidates' constituent
    systems first, then upper bounds for the competitors, then the competitors that the
    bounds do not rule out. The judgments are the same in either mode.

    A unit that can be divided into constituents in several ways enters the pool once,
    with the first of them that meets the requirements. That is one with the fewest
    levels. Returns ``(pool, verdicts)``.
    """
    if ceilings is None:
        ceilings = {}
    if gates is None:
        gates = {}
    n = substrate.size
    indices = tuple(range(n)) if within is None else tuple(sorted(within))
    pool: list[MacroUnit] = [micro_unit(i) for i in indices]
    _evaluate_systems(
        [_system_of_cached(substrate, (u,), micro_history, system_cache) for u in pool],
        memo,
        parallel_kwargs,
    )
    verdicts: list[DecompositionVerdict] = []
    for unit in pool:
        _, phi = _phi(substrate, (unit,), micro_history, memo, system_cache)
        verdicts.append(
            DecompositionVerdict(
                constituents=(unit.constituents[0],),
                background_apportionment=(),
                micro_grain=1,
                verdict=_trivial_verdict(phi),
            )
        )
    seen: set = set()
    known: set[tuple] = {(unit._micro_terms, ()) for unit in pool}
    unit_depth = dict.fromkeys(pool, 0)
    min_size = 1 if bounds.max_update_grain > 1 else 2
    max_size = min(len(indices) - (1 if proper else 0), bounds.max_constituents)
    for size in range(min_size, max_size + 1):
        pool_at_class_start = tuple(pool)
        for depth in range(1, bounds.max_depth + 1):
            constituents = tuple(u for u in pool if unit_depth[u] < depth)
            candidates: list[tuple[tuple[int, ...], tuple, tuple[int, ...]]] = []
            for footprint in itertools.combinations(indices, size):
                for V in _decompositions(
                    footprint, constituents, allow_singleton=bounds.max_update_grain > 1
                ):
                    if max(unit_depth[u] for u in V) != depth - 1:
                        continue
                    inherited = set().union(
                        *(set(u.background_apportionment) for u in V)
                    )
                    for W in _apportionments(n, footprint, inherited, bounds):
                        key = (canonical_units(V), W)
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append((footprint, V, W))
            if mode == "certified":
                _warm_certified_class(
                    candidates,
                    pool_at_class_start,
                    substrate,
                    micro_history,
                    bounds,
                    memo,
                    system_cache,
                    ceilings,
                    parallel_kwargs,
                )
            else:
                _evaluate_systems(
                    [
                        _system_of_cached(substrate, units, micro_history, system_cache)
                        for units in _class_combos(
                            candidates, pool_at_class_start, bounds
                        )
                    ],
                    memo,
                    parallel_kwargs,
                )
            new_units: list[MacroUnit] = []
            for footprint, V, W in candidates:
                for update_grain in _update_grains(V, bounds):
                    tau = update_grain * V[0].micro_grain
                    verdict = _judge(
                        substrate,
                        V,
                        W,
                        footprint,
                        tau,
                        micro_history,
                        bounds,
                        pool_at_class_start,
                        memo,
                        system_cache,
                        ceilings,
                        gates,
                        mode,
                    )
                    verdicts.append(
                        DecompositionVerdict(
                            constituents=tuple(
                                _as_constituent(u) for u in canonical_units(V)
                            ),
                            background_apportionment=W,
                            micro_grain=tau,
                            verdict=verdict,
                        )
                    )
                    if not verdict.valid:
                        continue
                    for unit in _variants(V, W, bounds, update_grain):
                        if (unit._micro_terms, W) not in known:
                            known.add((unit._micro_terms, W))
                            new_units.append(unit)
            pool.extend(new_units)
            unit_depth.update(dict.fromkeys(new_units, depth))
    return tuple(pool), tuple(verdicts)


def _f_for_unit(
    substrate,
    unit,
    V,
    micro_history,
    bounds,
    memo,
    system_cache,
    ceilings,
    gates,
    mode,
    parallel_kwargs=None,
    *,
    pool=None,
):
    """Return the admitted units and the candidate's own competitor entries.

    A pool for a larger footprint also contains all strict-subset
    competitors of its constituents. Each call applies the candidate's
    own grain and apportionment limits below.
    """
    if pool is None:
        pool, _ = _derive_units(
            substrate,
            micro_history,
            bounds,
            memo,
            system_cache,
            within=unit.micro_constituents,
            proper=True,
            parallel_kwargs=parallel_kwargs,
            ceilings=ceilings,
            gates=gates,
            mode=mode,
        )
    members = _competitor_members(
        pool, unit.micro_constituents, unit.background_apportionment, unit.micro_grain
    )
    v_system = _system_of_cached(substrate, V, micro_history, system_cache)
    combos = [
        _system_of_cached(substrate, combo, micro_history, system_cache)
        for combo in _assemble_systems(members, bounds.max_background)
    ]
    if mode == "certified":
        from pyphi import numerics as _numerics

        _evaluate_systems([v_system], memo, parallel_kwargs)
        phi_V = None if v_system is None else memo.get(v_system)
        to_ceiling = [s for s in combos if s is not None and s not in memo]
        _compute_ceilings(
            to_ceiling,
            ceilings,
            parallel_kwargs,
            floors=dict.fromkeys(to_ceiling, phi_V) if phi_V is not None else None,
        )
        if phi_V is not None and _numerics.strictly_positive(phi_V):
            survivors = [
                s for s in to_ceiling if not _strictly_below(ceilings[s][0], phi_V)
            ]
        else:
            survivors = to_ceiling
        _evaluate_systems(
            survivors,
            memo,
            parallel_kwargs,
            system_states={s: ceilings[s][1] for s in survivors},
        )
    else:
        _evaluate_systems([v_system, *combos], memo, parallel_kwargs)
    return pool, _f(
        substrate,
        V,
        unit.background_apportionment,
        unit.micro_constituents,
        unit.micro_grain,
        pool,
        micro_history,
        bounds,
        memo,
        system_cache,
        ceilings,
        gates,
        mode,
    )


def _parallel_options(parallel: bool | None, progress: bool | None) -> dict:
    """The candidate-evaluation overrides a public search function forwards:
    ``parallel`` and ``progress``, where given."""
    from pyphi.conf._helpers import check_parallel_flag
    from pyphi.conf._helpers import check_progress_flag

    return {
        name: value
        for name, value in (
            ("parallel", check_parallel_flag(parallel)),
            ("progress", check_progress_flag(progress)),
        )
        if value is not None
    }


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
    parallel_kwargs = _parallel_options(parallel, progress)
    _require_macro_formalism()
    mode = _resolve_prune(prune)
    _validate_units(substrate, (unit,))
    history = _normalized_history(
        substrate, micro_history, _unit_history_requirement(unit, bounds)
    )
    if _is_micro(unit):
        return ()
    memo = _PhiMemo()
    system_cache: dict[tuple, MacroSystem | None] = {}
    ceilings: dict = {}
    gates: dict = {}
    V = canonical_units(_canonical_labels(_as_unit(c)) for c in unit.constituents)
    _, entries = _f_for_unit(
        substrate,
        unit,
        V,
        history,
        bounds,
        memo,
        system_cache,
        ceilings,
        gates,
        mode,
        parallel_kwargs,
    )
    return tuple(system for system, _ in entries)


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
    parallel_kwargs = _parallel_options(parallel, progress)
    _require_macro_formalism()
    mode = _resolve_prune(prune)
    _validate_units(substrate, (unit,))
    history = _normalized_history(
        substrate, micro_history, _unit_history_requirement(unit, bounds)
    )
    memo = _PhiMemo()
    system_cache: dict[tuple, MacroSystem | None] = {}
    ceilings: dict = {}
    gates: dict = {}
    if _is_micro(unit):
        _, phi = _phi(substrate, (unit,), history, memo, system_cache)
        return _trivial_verdict(phi)

    def check(candidate: MacroUnit, pool=None) -> UnitVerdict:
        children = canonical_units(_as_unit(c) for c in candidate.constituents)
        V = canonical_units(map(_canonical_labels, children))
        pool, entries = _f_for_unit(
            substrate,
            candidate,
            V,
            history,
            bounds,
            memo,
            system_cache,
            ceilings,
            gates,
            mode,
            parallel_kwargs,
            pool=pool,
        )
        _, phi = _phi(substrate, V, history, memo, system_cache)
        competitors = [(s, p) for s, p in entries if p is not None]
        verdict = judge_candidate(
            0.0 if phi is None else phi,
            competitors,
            num_gated=len(entries) - len(competitors),
        )
        if not verdict.valid:
            return verdict
        for child in children:
            # Membership proves admission. Absence does not disprove it.
            # A temporal parent may have the very same footprint, and
            # hand-supplied mappings need not be generated by the search.
            if _is_micro(child) or child in pool:
                continue
            result = check(child, pool)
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
        n_micro = sum(
            len(u.constituents) == 1
            and isinstance(u.constituents[0], int)
            and u.update_grain == 1
            and u.mapping == (0, 1)
            for u in self.units
        )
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
    parallel_kwargs = _parallel_options(parallel, progress)
    _require_macro_formalism()
    mode = _resolve_prune(prune)
    history = _normalized_history(substrate, micro_history, bounds.max_micro_grain)
    memo = _PhiMemo()
    system_cache: dict[tuple, MacroSystem | None] = {}
    ceilings: dict = {}
    gates: dict = {}
    units, verdicts = _derive_units(
        substrate,
        history,
        bounds,
        memo,
        system_cache,
        parallel_kwargs=parallel_kwargs,
        ceilings=ceilings,
        gates=gates,
        mode=mode,
    )
    _warn_dropped(system_cache)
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
    parallel_kwargs = _parallel_options(parallel, progress)
    _require_macro_formalism()
    mode = _resolve_prune(prune)
    history = _normalized_history(substrate, micro_history, bounds.max_micro_grain)
    memo = _PhiMemo()
    system_cache: dict[tuple, MacroSystem | None] = {}
    units, _ = _derive_units(
        substrate,
        history,
        bounds,
        memo,
        system_cache,
        parallel_kwargs=parallel_kwargs,
        mode=mode,
    )
    systems = _systems_of(units, substrate, history, bounds, system_cache)
    _warn_dropped(system_cache)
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
        All the candidate systems. Those whose φₛ was not computed come last.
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
            is_maximal=True,
            excluded=(),
            macro_units=(),
            unit_indices=(),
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
            rows.append(Row("Gated", n_gated))
        rows.append(Row("Tied cliques", len(self.ties)))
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
    pyphi.exceptions.TransitionUnreachableError
        If a state in ``micro_history`` cannot follow the one before it.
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

    >>> import numpy as np
    >>> import pyphi
    >>> tpm = np.array([[0.05, 0.05], [0.05, 0.06], [0.06, 0.05], [0.95, 0.95]])
    >>> substrate = pyphi.Substrate(tpm, unit_labels=["A", "B"])
    >>> result = complexes(substrate, (0, 0))
    >>> [round(float(found.phi), 3) for found in result]
    [0.148]
    >>> unit = result[0].macro_units[0]
    >>> unit.micro_constituents, unit.mapping
    ((0, 1), (0, 1, 1, 1))
    """
    parallel_kwargs = _parallel_options(parallel, progress)
    _require_macro_formalism()
    from pyphi.condensation import Candidate
    from pyphi.condensation import exclusion_cascade
    from pyphi.condensation import exclusion_records
    from pyphi.models.complex import Complex

    mode = _resolve_prune(prune)
    history = _normalized_history(substrate, micro_history, bounds.max_micro_grain)
    memo = _PhiMemo()
    system_cache: dict[tuple, MacroSystem | None] = {}
    ceilings: dict = {}
    gates: dict = {}
    units, _ = _derive_units(
        substrate,
        history,
        bounds,
        memo,
        system_cache,
        parallel_kwargs=parallel_kwargs,
        ceilings=ceilings,
        gates=gates,
        mode=mode,
    )
    sweep_systems = _systems_of(units, substrate, history, bounds, system_cache)
    if mode == "certified":
        from pyphi.condensation import PendingCandidate
        from pyphi.condensation import gated_exclusion_cascade

        _compute_ceilings(sweep_systems, ceilings, parallel_kwargs)
        pending = [
            PendingCandidate(
                footprint=frozenset(_system_micro_indices(system.macro_units)),
                ceiling=ceilings[system][0],
                payload=system,
            )
            for system in sweep_systems
        ]
        candidates: list[Candidate] = []
        by_candidate: dict = {}

        def _evaluate_band(band):
            _evaluate_systems(
                [p.payload for p in band],
                memo,
                parallel_kwargs,
                system_states={p.payload: ceilings[p.payload][1] for p in band},
            )
            batch = []
            for p in band:
                candidate = Candidate(
                    footprint=p.footprint,
                    phi=memo[p.payload],
                    sia_provider=lambda system=p.payload: system.sia(),
                    system_provider=lambda system=p.payload: system,
                    macro_units=p.payload.macro_units,
                )
                candidates.append(candidate)
                by_candidate[candidate] = p.payload
                batch.append(candidate)
            return batch

        outcome, gated = gated_exclusion_cascade(pending, _evaluate_band)
        # A candidate the cascade gated may already have been evaluated while
        # deriving the units; its exact φₛ makes it an ordinary rival.
        sweep_gated = []
        for p in gated:
            if p.payload in memo:
                candidate = Candidate(
                    footprint=p.footprint,
                    phi=memo[p.payload],
                    sia_provider=lambda system=p.payload: system.sia(),
                    system_provider=lambda system=p.payload: system,
                    macro_units=p.payload.macro_units,
                )
                candidates.append(candidate)
                by_candidate[candidate] = p.payload
            else:
                sweep_gated.append(p)
                gates.setdefault(p.payload, p.ceiling)
        # A complex's exclusion margin is set by its best overlapping rival
        # at or below its φₛ. Evaluate the gated rivals that could be that
        # rival, highest ceiling first, until no remaining ceiling exceeds the
        # best rival found; the rest cannot change the margin.
        from pyphi import numerics as _numerics

        for accepted_candidate in outcome.accepted:
            phi = accepted_candidate.phi

            def _best_rival(accepted_candidate=accepted_candidate, phi=phi):
                # numerics: exact — the reported margin's rival, not a selection.
                return max(
                    (
                        c.phi
                        for c in candidates
                        if c is not accepted_candidate
                        and c.footprint & accepted_candidate.footprint
                        # numerics: exact — composed with eq into a tolerant ≤
                        and (c.phi < phi or _numerics.eq(c.phi, phi))
                    ),
                    default=0.0,
                )

            overlapping = sorted(
                (
                    p
                    for p in sweep_gated
                    if p.footprint & accepted_candidate.footprint
                    and _numerics.strictly_positive(p.ceiling)
                ),
                key=lambda p: -p.ceiling,
            )
            for p in overlapping:
                best = _best_rival()
                # numerics: exact — composed with eq into a tolerant ≤
                if p.ceiling < best or _numerics.eq(p.ceiling, best):
                    break
                _evaluate_band([p])
                sweep_gated.remove(p)
        # List rivals in the sweep's order, as a full evaluation does.
        position = {system: i for i, system in enumerate(sweep_systems)}
        candidates.sort(key=lambda c: position[by_candidate[c]])
    else:
        _evaluate_systems(sweep_systems, memo, parallel_kwargs)
        evaluated: list[tuple[MacroSystem, float]] = [
            (system, memo[system]) for system in sweep_systems
        ]
        candidates = [
            Candidate(
                footprint=frozenset(_system_micro_indices(system.macro_units)),
                phi=phi,
                sia_provider=lambda system=system: system.sia(),
                system_provider=lambda system=system: system,
                macro_units=system.macro_units,
            )
            for system, phi in evaluated
        ]
        by_candidate = dict(zip(candidates, (s for s, _ in evaluated), strict=True))
        outcome = exclusion_cascade(candidates)
        sweep_gated = []
    records_map = exclusion_records(outcome.accepted, candidates)
    if sweep_gated:
        from pyphi import numerics as _numerics
        from pyphi.models.complex import ExcludedCandidate

        # A ceiling of 0 certifies φₛ = 0: the candidate is reducible and is
        # not a rival of any complex.
        for accepted_candidate in outcome.accepted:
            key = tuple(sorted(accepted_candidate.footprint))
            extra = tuple(
                ExcludedCandidate(
                    tuple(sorted(p.footprint)),
                    None,
                    macro_units=p.payload.macro_units,
                    ii_ceiling=p.ceiling,
                    gated=True,
                )
                for p in sweep_gated
                if accepted_candidate.footprint & p.footprint
                and _numerics.strictly_positive(p.ceiling)
            )
            records_map[key] = records_map[key] + extra
    winners = tuple(
        Complex(
            sia=cand.sia_provider(),
            substrate=substrate,
            is_maximal=(i == 0),
            excluded=records_map[tuple(sorted(cand.footprint))],
            macro_units=cand.macro_units,
            unit_indices=tuple(sorted(cand.footprint)),
        )
        for i, cand in enumerate(outcome.accepted)
    )
    ties = tuple(
        tuple(by_candidate[c] for c in clique) for clique in outcome.failed_cliques
    )
    # Checking the units may have evaluated systems that are the same as one of these.
    listed = set(sweep_systems)
    records = tuple(
        EvaluationRecord(
            system=system,
            phi=phi,
            ii_ceiling=(ceilings[system][0] if system in ceilings else None),
        )
        for system, phi in memo.items()
        if system in listed
    ) + tuple(
        EvaluationRecord(system=system, phi=None, ii_ceiling=ceiling, gated=True)
        for system, ceiling in gates.items()
        if system in listed and system not in memo
    )
    validate.non_overlapping(winners)
    _warn_dropped(system_cache)
    return ComplexesResult(complexes=winners, records=records, ties=ties)
