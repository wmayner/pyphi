# models/explanation.py
"""Typed explanations of why a result came out as it did (``result.explain()``).

:class:`NullResultReason` enumerates the conditions under which an analysis
yields a trivial (Φ = 0 / α = 0) result. :class:`Finding` and
:class:`Explanation` are the typed account ``.explain()`` returns;
:class:`RunnerUp` is the lightweight record of the second-best partition
retained at MIP selection.
"""

from __future__ import annotations

from collections.abc import Callable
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
    """A condition under which an analysis returns a trivial null result."""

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
    # Appended so existing auto() values stay stable for any integer payload.
    CONNECTIVITY_REDUCIBLE = auto()
    TPM_REDUCIBLE = auto()

    @property
    def level(self) -> str:
        """The structural level the reason arises at: ``"system"`` or
        ``"mechanism"``."""
        return _LEVEL_OF[self]

    @property
    def description(self) -> str:
        """The reason in plain words, for a result card."""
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
    NullResultReason.NO_PURVIEWS: "no candidate purview is available",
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


@dataclass(frozen=True)
class RunnerUp:
    """The second-best partition at MIP selection.

    The candidate ranked next after the MIP by the same quantity that
    selected the MIP, with the values it was ranked on: under the
    intrinsic-information requirement these are the values before the
    requirement applies, as at selection. ``partition`` is the cut; ``phi``
    is its (clamped) integrated information. ``normalized_phi`` is set only
    when the ranking quantity was normalized φ. ``gap`` is how far the
    runner-up's ranking value exceeds the MIP's, or ``None`` when the
    result does not record it.
    """

    partition: Any
    phi: Any
    normalized_phi: Any = None
    gap: float | None = None


_NORMALIZED_STRATEGIES = frozenset({"NORMALIZED_PHI", "NEGATIVE_NORMALIZED_PHI"})
_PHI_VALUED_STRATEGIES = _NORMALIZED_STRATEGIES | {"PHI", "NEGATIVE_PHI"}


def sia_runner_up_strategy(strategy: Any) -> str:
    """Return the first rankable partition score, defaulting to raw φ."""
    components = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    return next((name for name in components if name in _PHI_VALUED_STRATEGIES), "PHI")


def sia_runner_up_key(strategy: Any) -> tuple[Any, bool]:
    """The ranking key matching an SIA tie-resolution strategy.

    Returns ``(key, normalized)``: ``key`` is the strategy function of the
    first φ-valued component of ``strategy`` (so the runner-up is ranked by
    the same quantity that selected the MIP), and ``normalized`` is whether
    that quantity is normalized φ. Falls back to raw φ when no component is
    φ-valued (e.g. a bare ``"NONE"`` or ``"PARTITION_LEX"``).
    """
    from pyphi.resolve_ties import phi_object_tie_resolution_strategies

    name = sia_runner_up_strategy(strategy)
    return phi_object_tie_resolution_strategies[name], name in _NORMALIZED_STRATEGIES


def _runner_up_index(
    values: NDArray[np.float64], mip: float, lex_key: Callable[[int], bytes]
) -> int | None:
    """Break ties against the minimum eligible score, then by partition key."""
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
    """The candidate ranked next after the MIP under ``key``.

    ``key`` maps a candidate to the quantity minimized at MIP selection
    (raw φ by default; pass the result of :func:`sia_runner_up_key` to
    match a configured tie-resolution strategy). ``mip_value`` is the
    MIP's own key value. Candidates that tie the MIP (within
    :func:`pyphi.numerics.eq`) are tied peers, not runners-up, so they are
    excluded. Returns ``None`` when no candidate exceeds the MIP. Candidates
    tied with the minimum remaining score are ordered by
    ``partition.lex_key()``. Each candidate must expose
    ``.partition`` and whatever ``key`` reads (``.phi`` by default). The
    returned record's ``gap`` is the runner-up's key value minus
    ``mip_value``.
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
    """One element of an explanation.

    ``kind`` is a stable machine key (``"null_result"``, ``"winning_partition"``,
    ``"runner_up"``, ``"gap"``, ``"binding_direction"``, ...); ``label`` is the
    human-readable summary; ``value`` is the quantity it concerns; ``detail``
    holds optional supporting fields; ``tone`` is an optional semantic accent
    (``"cause"`` / ``"effect"``) that HTML rendering colors.
    """

    kind: str
    label: str
    value: Any = None
    detail: tuple[tuple[str, Any], ...] = ()
    tone: str | None = None


def binding_direction_finding(
    cause_phi: Any, effect_phi: Any, *, precision: int | None = None
) -> Finding:
    """The Finding naming which direction binds ``min(φ_c, φ_e)``.

    Reports ``"TIED"`` when the two values are equal at the given or configured
    precision. Otherwise reports ``"CAUSE"`` or ``"EFFECT"`` for the smaller side.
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
    """The Finding naming which term of the intrinsic-information requirement
    set φₛ, or ``None`` when the requirement does not bind.

    Under Mayner et al. (2026, Eq. 23), φₛ = min{φ_c, φ_e, ii(s)} with
    ii(s) = min over directions of min(i_spec, i_diff) (Eq. 13). When φₛ
    equals ii(s) at the given or configured precision, the finding reports
    the direction and the term (``"specification"`` or
    ``"differentiation"``) whose rectified value equals ii(s).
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
    """Render a :class:`NullResultReason` by its name; pass other values
    through unchanged."""
    return value.name if isinstance(value, NullResultReason) else value


def _display_value(value: Any) -> Any:
    """Render a :class:`NullResultReason` in plain words, as result cards do;
    pass other values through unchanged."""
    return value.description if isinstance(value, NullResultReason) else value


@dataclass(frozen=True, repr=False)
class Explanation(Displayable):
    """A typed account of why a result came out as it did.

    ``subject`` names the quantity being explained (*e.g.* ``"Φ_s = 0.0"``);
    ``level`` is ``"system"`` or ``"mechanism"``; ``findings`` is the ordered
    account.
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
        """A tidy ``DataFrame`` with one row per finding.

        Columns: ``level``, ``kind``, ``label``, ``value``. A
        :class:`NullResultReason` value renders by its enum name.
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
