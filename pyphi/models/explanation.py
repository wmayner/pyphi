# models/explanation.py
"""Explanations of what determined a result, returned by ``result.explain()``.

An :class:`Explanation` is a list of :class:`Finding` objects, such as the
minimum partition, the partition that came second (:class:`RunnerUp`), or the
direction with the smaller φ. If a result is zero without a search over
partitions, a :class:`NullResultReason` says why.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from enum import auto
from enum import unique
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section


@unique
class NullResultReason(Enum):
    """Why a result is zero without a full search over partitions, or is unknown.

    ``result.reasons`` lists the ones that apply, and :attr:`description` gives a
    reason in plain words.

    Attributes
    ----------
    NO_SYSTEM
        The system or transition has no units.
    NO_STRONG_CONNECTIVITY
        The system is not strongly connected: some unit cannot be reached from
        some other unit.
    NO_WEAK_CONNECTIVITY
        The transition falls into parts with no connection between them.
    MONAD_WITH_NO_SELFLOOP
        The system is a single unit without a connection to itself.
    MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI
        The system is a single unit with a connection to itself, and
        ``config.formalism.iit.single_micro_units_with_selfloops_have_phi`` is
        off.
    NO_VALID_PARTITIONS
        There is no partition to evaluate.
    NO_CAUSE
        The system specifies no cause: no cause state has positive intrinsic
        specification.
    NO_EFFECT
        The system specifies no effect: no effect state has positive intrinsic
        specification.
    NONUNIQUE_SYSTEM_STATE
        The system's tied specified states lead to different Φ-structures with
        the same Φ, so it does not specify a single state.
    EMPTY_CAUSE_EFFECT_STRUCTURE
        The system has no distinctions (IIT 3.0), or the transition has no causal
        links.
    NOT_COMPUTED
        A campaign assembled the structure without an analysis of the system, so φₛ
        is unknown. It is NaN and not zero.
    NO_PURVIEWS
        The mechanism has no candidate purview.
    NO_POSITIVE_ALPHA
        No candidate cause or effect of the occurrence has α > 0.
    NO_PARTITIONS
        The mechanism and purview have no partition.
    EMPTY_PURVIEW
        The purview has no units.
    UNREACHABLE_STATE
        No state of the purview could have led to the mechanism's state.
    REDUCIBLE_OVER_PARTITION
        Over some partition, the α of the occurrence is 0 or negative.
    OTHER_DIRECTION_REDUCIBLE
        The cause or effect in the other direction has φ = 0, so φ_d is 0 and
        this direction was not evaluated.
    CONNECTIVITY_REDUCIBLE
        The connections alone show that φ = 0 for every purview.
    TPM_REDUCIBLE
        The transition probabilities show that φ = 0 for every purview, before
        any partition is evaluated.
    """

    # System level
    NO_SYSTEM = auto()
    NO_STRONG_CONNECTIVITY = auto()
    NO_WEAK_CONNECTIVITY = auto()
    MONAD_WITH_NO_SELFLOOP = auto()
    MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI = auto()
    NO_VALID_PARTITIONS = auto()
    NO_CAUSE = auto()
    NO_EFFECT = auto()
    NONUNIQUE_SYSTEM_STATE = auto()
    EMPTY_CAUSE_EFFECT_STRUCTURE = auto()
    # Mechanism level
    NO_PURVIEWS = auto()
    NO_POSITIVE_ALPHA = auto()
    NO_PARTITIONS = auto()
    EMPTY_PURVIEW = auto()
    UNREACHABLE_STATE = auto()
    REDUCIBLE_OVER_PARTITION = auto()
    OTHER_DIRECTION_REDUCIBLE = auto()
    CONNECTIVITY_REDUCIBLE = auto()
    TPM_REDUCIBLE = auto()
    NOT_COMPUTED = auto()

    @property
    def level(self) -> str:
        """``"system"`` or ``"mechanism"``, the kind of analysis it applies to."""
        return _LEVEL_OF[self]

    @property
    def description(self) -> str:
        """The reason in plain words."""
        return _DESCRIPTIONS.get(self, self.name.replace("_", " ").lower())


_DESCRIPTIONS: dict[NullResultReason, str] = {
    NullResultReason.NO_SYSTEM: "the system has no units",
    NullResultReason.NO_STRONG_CONNECTIVITY: "not strongly connected",
    NullResultReason.NO_WEAK_CONNECTIVITY: "not connected",
    NullResultReason.MONAD_WITH_NO_SELFLOOP: "a single unit with no self-loop",
    NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI: (
        "a single unit, and single_micro_units_with_selfloops_have_phi is off"
    ),
    NullResultReason.NONUNIQUE_SYSTEM_STATE: (
        "its tied specified states give different Φ-structures"
    ),
    NullResultReason.NOT_COMPUTED: (
        "the structure was assembled without an analysis of the system"
    ),
    NullResultReason.NO_PURVIEWS: "no candidate purview is available",
    NullResultReason.OTHER_DIRECTION_REDUCIBLE: (
        "the other direction is reducible, so this one was not evaluated"
    ),
    NullResultReason.CONNECTIVITY_REDUCIBLE: (
        "connectivity alone makes every purview reducible, so no purview was evaluated"
    ),
    NullResultReason.TPM_REDUCIBLE: (
        "the transition probabilities make every purview reducible in every "
        "specified state, so no purview was evaluated"
    ),
}


_MECHANISM_REASONS = frozenset(
    {
        NullResultReason.NO_PURVIEWS,
        NullResultReason.NO_POSITIVE_ALPHA,
        NullResultReason.NO_PARTITIONS,
        NullResultReason.EMPTY_PURVIEW,
        NullResultReason.UNREACHABLE_STATE,
        NullResultReason.REDUCIBLE_OVER_PARTITION,
        NullResultReason.OTHER_DIRECTION_REDUCIBLE,
        NullResultReason.CONNECTIVITY_REDUCIBLE,
        NullResultReason.TPM_REDUCIBLE,
    }
)

_LEVEL_OF: dict[NullResultReason, str] = {
    reason: ("mechanism" if reason in _MECHANISM_REASONS else "system")
    for reason in NullResultReason
}


def phi_for_display(phi: float | None) -> float | str | None:
    """Return a φ as a card shows it, with words if it was not computed."""
    return "not computed" if phi is not None and math.isnan(phi) else phi


def reason_rows(symbol: str, value: float, reasons: Iterable[Any] | None) -> list[Row]:
    """Return the rows of a card that say why φ or α is 0, or NaN.

    ``symbol`` stands for the quantity, such as ``"φ_s"``.
    """
    return [
        Row(
            f"Why {symbol} " + ("was not computed" if math.isnan(value) else "= 0"),
            _display_value(reason),
        )
        for reason in reasons or ()
    ]


@dataclass(frozen=True)
class RunnerUp:
    """The partition that came second to the minimum partition.

    ``sia.runner_up`` holds one. If its gap is small, a slight change in the
    transition probabilities could make it the minimum partition instead.

    Attributes
    ----------
    partition : DirectedSetPartition or other partition
        The partition.
    phi : float
        φ over this partition. For a system under IIT 4.0, it is the smaller of
        φ_c and φ_e, before intrinsic information is taken into account.
    normalized_phi : float or None
        φ divided by the capacity of the partition. ``None`` if partitions were
        not compared by normalized φ.
    gap : float or None
        How much more it scores than the minimum partition, in the quantity by
        which partitions were compared. ``None`` if this was not recorded.
    """

    partition: Any
    phi: Any
    normalized_phi: Any = None
    gap: float | None = None


_NORMALIZED_STRATEGIES = frozenset({"NORMALIZED_PHI", "NEGATIVE_NORMALIZED_PHI"})
_PHI_VALUED_STRATEGIES = _NORMALIZED_STRATEGIES | {"PHI", "NEGATIVE_PHI"}


def sia_runner_up_strategy(strategy: Any) -> str:
    """Return the name of the quantity that ranks the runner-up partition.

    Parameters
    ----------
    strategy : str or Sequence[str]
        A tie-resolution setting, such as
        ``config.formalism.iit.sia_tie_resolution``.

    Returns
    -------
    str
        The first name in ``strategy`` that stands for φ or normalized φ, or
        ``"PHI"`` if there is none.
    """
    components = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    return next((name for name in components if name in _PHI_VALUED_STRATEGIES), "PHI")


def sia_runner_up_key(strategy: Any) -> tuple[Any, bool]:
    """Return the function that ranks partitions to find the runner-up.

    Parameters
    ----------
    strategy : str or Sequence[str]
        A tie-resolution setting, such as
        ``config.formalism.iit.sia_tie_resolution``.

    Returns
    -------
    key : Callable
        A function from an analysis to the value by which its partition is
        ranked; see :func:`sia_runner_up_strategy`.
    normalized : bool
        Whether that value is normalized φ.
    """
    from pyphi.resolve_ties import phi_object_tie_resolution_strategies

    name = sia_runner_up_strategy(strategy)
    return phi_object_tie_resolution_strategies[name], name in _NORMALIZED_STRATEGIES


def _runner_up_index(
    values: NDArray[np.float64], mip: float, lex_key: Callable[[int], bytes]
) -> int | None:
    """Return the position of the smallest value above ``mip``, or ``None``.

    Values that tie with ``mip`` are left out. Among values that tie for the
    smallest, the one whose partition has the smallest key is chosen.
    """
    # A sequence of pairwise close values need not tie at its endpoints.
    # Compare each eligible row with the same extremum, as resolve_ties does.
    eligible = np.flatnonzero((values > mip) & ~numerics.eq_mask(values, mip))
    if not eligible.size:
        return None
    scores = values[eligible]
    tied = eligible[numerics.eq_mask(scores, float(scores.min()))]
    if tied.size == 1:
        return int(tied[0])
    return min(map(int, tied), key=lex_key)


def runner_up_from_candidates(
    candidates: Any,
    mip_value: Any,
    key: Any = None,
    normalized: bool = False,
) -> RunnerUp | None:
    """Return the partition that comes second to the minimum partition.

    Parameters
    ----------
    candidates : Iterable
        Analyses of the system or mechanism, each over one partition.
    mip_value : float
        The value of the minimum partition, in the quantity given by ``key``.
    key : Callable, optional
        A function from an analysis to the value by which partitions are
        compared. By default, its ``phi``. :func:`sia_runner_up_key` returns
        the one that matches a tie-resolution setting.
    normalized : bool, optional
        Whether that value is normalized φ, which is then recorded.

    Returns
    -------
    RunnerUp or None
        The partition with the smallest value above ``mip_value``, or
        ``None`` if there is none. Partitions that tie with the minimum
        partition are not runners-up. If several tie for second, the first in
        a fixed order of partitions is returned.
    """
    if key is None:
        key = lambda c: c.phi  # noqa: E731
    mip = float(mip_value)
    if not isinstance(candidates, (list, tuple)):
        candidates = tuple(candidates)
    values = np.fromiter(
        (key(c) for c in candidates), dtype=float, count=len(candidates)
    )
    row = _runner_up_index(values, mip, lambda i: candidates[i].partition.lex_key())
    if row is None:
        return None
    best = candidates[row]
    return RunnerUp(
        partition=best.partition,
        phi=best.phi,
        normalized_phi=getattr(best, "normalized_phi", None) if normalized else None,
        gap=float(values[row]) - mip,
    )


@dataclass(frozen=True)
class Finding:
    """One statement in an :class:`Explanation`.

    Attributes
    ----------
    kind : str
        A fixed name for the kind of finding, for use in programs, such as
        ``"winning_partition"``, ``"runner_up"``, ``"gap"``,
        ``"binding_direction"`` or ``"null_result"``.
    label : str
        A short description of the finding, for display.
    value : Any
        The value that was found.
    detail : tuple[tuple[str, Any], ...]
        Further values, as pairs of a name and a value.
    tone : str or None
        ``"cause"`` or ``"effect"`` for a finding about one direction, which sets
        its color when it is shown in a notebook.
    """

    kind: str
    label: str
    value: Any = None
    detail: tuple[tuple[str, Any], ...] = ()
    tone: str | None = None


def binding_direction_finding(
    cause_phi: Any, effect_phi: Any, *, precision: int | None = None
) -> Finding:
    """Return the finding that says which direction has the smaller φ.

    The integrated information of a system or a distinction is the smaller
    of its cause and effect values, so that direction determines it.

    Parameters
    ----------
    cause_phi : float
        φ in the cause direction.
    effect_phi : float
        φ in the effect direction.
    precision : int, optional
        The number of decimal places to compare them to. By default, the
        configured precision.

    Returns
    -------
    Finding
        Its ``value`` is ``"CAUSE"``, ``"EFFECT"``, or ``"TIED"`` if the two
        are equal.
    """
    if numerics.eq(float(cause_phi), float(effect_phi), precision=precision):
        value, tone = "TIED", None
    elif float(cause_phi) < float(effect_phi):
        value, tone = "CAUSE", "cause"
    else:
        value, tone = "EFFECT", "effect"
    return Finding(
        kind="binding_direction",
        label="Binding direction",
        value=value,
        detail=(("φ_cause", cause_phi), ("φ_effect", effect_phi)),
        tone=tone,
    )


def requirement_binding_finding(
    phi: Any,
    intrinsic_information: Any,
    specification: Mapping[Any, Any],
    differentiation: Mapping[Any, Any],
    *,
    precision: int | None = None,
) -> Finding | None:
    """Return the finding that says that intrinsic information determined φₛ.

    φₛ is the smallest of φ_c, φ_e and the intrinsic information ii(s)
    (Mayner et al. 2026, Eq. 23), which is itself the smallest of the
    intrinsic specification and intrinsic differentiation of the specified
    cause and effect states (Eq. 13).

    Parameters
    ----------
    phi : float
        φₛ.
    intrinsic_information : float or None
        ii(s), or ``None`` if it was not computed.
    specification : Mapping[Direction, float]
        The intrinsic specification in each direction.
    differentiation : Mapping[Direction, float]
        The intrinsic differentiation in each direction.
    precision : int, optional
        The number of decimal places to compare values to. By default, the
        configured precision.

    Returns
    -------
    Finding or None
        If φₛ equals ii(s), a finding whose ``value`` is
        ``"specification"`` or ``"differentiation"``, whichever equals ii(s),
        with the direction in its ``detail``. ``None`` if φₛ is smaller.
    """
    if intrinsic_information is None or not numerics.eq(
        float(phi), float(intrinsic_information), precision=precision
    ):
        return None
    for direction in specification:
        for term_name, values in (
            ("differentiation", differentiation),
            ("specification", specification),
        ):
            value = values.get(direction)
            if value is None:
                continue
            if numerics.eq(
                max(0.0, float(value)), float(intrinsic_information), precision=precision
            ):
                tone = "cause" if direction.name == "CAUSE" else "effect"
                return Finding(
                    kind="requirement_binding",
                    label="Intrinsic-information requirement binds",
                    value=term_name,
                    detail=(
                        ("direction", direction.name),
                        ("ii", float(intrinsic_information)),
                        ("φ_s", float(phi)),
                    ),
                    tone=tone,
                )
    return None


def _reason_value(value: Any) -> Any:
    """Return the name of a :class:`NullResultReason`, or another value unchanged."""
    return value.name if isinstance(value, NullResultReason) else value


def _display_value(value: Any) -> Any:
    """Return a :class:`NullResultReason` in plain words, or another value unchanged."""
    return value.description if isinstance(value, NullResultReason) else value


@dataclass(frozen=True, repr=False)
class Explanation(Displayable):
    """What determined a result, as a list of findings.

    ``result.explain()`` returns one for any analysis. Display it to read the
    findings, use ``findings`` in a program, or call :meth:`to_pandas` for a
    table.

    Attributes
    ----------
    subject : str
        The quantity that is explained, with its value, such as ``"φ_s = 0.0"``.
    level : str
        ``"system"`` or ``"mechanism"``.
    findings : tuple[Finding, ...]
        The findings, in order.
    """

    subject: str
    level: str
    findings: tuple[Finding, ...] = ()

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = tuple(
            Row(finding.label, _display_value(finding.value), tone=finding.tone)
            for finding in self.findings
        )
        return Description(
            title=self.subject,
            sections=(Section(label="Why", rows=rows),),
            compact=self.subject,
        )

    def to_pandas(self):
        """Return the findings as a table with one row each.

        Returns
        -------
        pandas.DataFrame
            The columns are ``level``, ``kind``, ``label`` and ``value``. A
            :class:`NullResultReason` appears by its name.
        """
        from pyphi.models.pandas import records_to_frame

        return records_to_frame(
            (
                {
                    "level": self.level,
                    "kind": finding.kind,
                    "label": finding.label,
                    "value": _reason_value(finding.value),
                }
                for finding in self.findings
            ),
            columns=["level", "kind", "label", "value"],
        )
