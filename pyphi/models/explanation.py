# models/explanation.py
"""Explanations of what determined a result, returned by ``result.explain()``.

An :class:`Explanation` is a list of :class:`Finding` objects, such as the
minimum partition, the partition that came second (:class:`RunnerUp`), or the
direction with the smaller φ. If a result is zero without a search over
partitions, a :class:`NullResultReason` identifies the reason.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from enum import auto
from enum import unique
from typing import Any

from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import records_to_frame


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
        The transition separates into disconnected components with no
        connections between them.
    MONAD_WITH_NO_SELFLOOP
        The system is a single unit without a connection to itself.
    MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI
        The system is a single unit with a connection to itself, and
        ``config.single_micro_units_with_selfloops_have_phi`` is disabled.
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
        is unknown. It is NaN rather than zero.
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
        return _DESCRIPTIONS[self]


_DESCRIPTIONS: dict[NullResultReason, str] = {
    NullResultReason.NO_SYSTEM: "the system has no units",
    NullResultReason.NO_STRONG_CONNECTIVITY: "not strongly connected",
    NullResultReason.NO_WEAK_CONNECTIVITY: "not connected",
    NullResultReason.MONAD_WITH_NO_SELFLOOP: "a single unit with no self-loop",
    NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI: (
        "a single unit, and single_micro_units_with_selfloops_have_phi is off"
    ),
    NullResultReason.NO_VALID_PARTITIONS: "there is no partition to evaluate",
    NullResultReason.NO_CAUSE: "the system specifies no cause",
    NullResultReason.NO_EFFECT: "the system specifies no effect",
    NullResultReason.NONUNIQUE_SYSTEM_STATE: (
        "its tied specified states give different Φ-structures"
    ),
    NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE: (
        "there are no distinctions or causal links"
    ),
    NullResultReason.NOT_COMPUTED: (
        "the structure was assembled without an analysis of the system"
    ),
    NullResultReason.NO_PURVIEWS: "no candidate purview is available",
    NullResultReason.NO_POSITIVE_ALPHA: "no candidate cause or effect has α > 0",
    NullResultReason.NO_PARTITIONS: (
        "there is no partition of the mechanism and the purview"
    ),
    NullResultReason.EMPTY_PURVIEW: "the purview has no units",
    NullResultReason.UNREACHABLE_STATE: (
        "no state of the purview could have led to the mechanism's state"
    ),
    NullResultReason.REDUCIBLE_OVER_PARTITION: (
        "some partition does not make the purview's state less probable"
    ),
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
    """Return the display rows explaining why φ or α is 0 or NaN.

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


@dataclass(frozen=True)
class Finding:
    """One statement in an :class:`Explanation`.

    Attributes
    ----------
    kind : str
        A fixed name for the kind of finding, for use in programs, such as
        ``"winning_partition"``, ``"runner_up"``, ``"gap"``,
        ``"binding_direction"``, or ``"null_result"``.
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
    cause_phi: float | None, effect_phi: float | None, *, precision: int | None = None
) -> Finding:
    """Return the finding identifying which direction has the smaller φ.

    The integrated information of a system or a distinction is the smaller
    of its cause and effect values, so that direction determines it.

    Parameters
    ----------
    cause_phi, effect_phi : float or None
        φ in the cause direction and in the effect direction. ``None`` for a
        direction that was not evaluated because the other one has φ = 0.
    precision : int, optional
        The number of decimal places to compare them to. By default, the
        configured precision.

    Returns
    -------
    Finding
        Its ``value`` is ``"CAUSE"``, ``"EFFECT"``, or ``"TIED"`` if the two
        are equal.
    """
    if cause_phi is None:
        value = "EFFECT"
    elif effect_phi is None:
        value = "CAUSE"
    elif numerics.eq(float(cause_phi), float(effect_phi), precision=precision):
        value = "TIED"
    else:
        value = "CAUSE" if float(cause_phi) < float(effect_phi) else "EFFECT"
    return Finding(
        kind="binding_direction",
        label="Binding direction",
        value=value,
        detail=(("φ_cause", cause_phi), ("φ_effect", effect_phi)),
        tone=None if value == "TIED" else value.lower(),
    )


def requirement_binding_finding(
    phi: Any,
    intrinsic_information: Any,
    specification: Mapping[Any, Any],
    differentiation: Mapping[Any, Any],
    *,
    precision: int | None = None,
) -> Finding | None:
    """Return the finding indicating that intrinsic information determined φₛ.

    φₛ is the smallest of φ_c, φ_e, and the intrinsic information ii(s)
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
        If φₛ equals ii(s), a finding whose ``value`` names each term that
        equals ii(s), with its directions, as in ``"differentiation (EFFECT)"``
        or ``"differentiation (CAUSE, EFFECT)"``. Its ``detail`` has the
        directions by the name of the term. ``None`` if φₛ is smaller.
    """
    if intrinsic_information is None:
        return None
    ii = float(intrinsic_information)
    if not numerics.eq(float(phi), ii, precision=precision):
        return None
    terms = {
        name: tuple(
            direction.name
            for direction, value in values.items()
            if value is not None
            and numerics.eq(max(0.0, float(value)), ii, precision=precision)
        )
        for name, values in (
            ("differentiation", differentiation),
            ("specification", specification),
        )
    }
    terms = {name: directions for name, directions in terms.items() if directions}
    if not terms:
        return None
    sides = set().union(*terms.values())
    return Finding(
        kind="requirement_binding",
        label="Intrinsic-information requirement binds",
        value=", ".join(
            f"{name} ({', '.join(directions)})" for name, directions in terms.items()
        ),
        detail=(*terms.items(), ("ii", ii), ("φ_s", float(phi))),
        tone=sides.pop().lower() if len(sides) == 1 else None,
    )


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
            The columns are ``level``, ``kind``, ``label``, and ``value``. A
            :class:`NullResultReason` appears by its name.
        """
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
