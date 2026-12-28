# resolve_ties.py
"""Resolve ties between IIT objects."""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from itertools import chain
from numbers import Integral
from numbers import Real
from typing import Any
from typing import Literal
from typing import Protocol
from typing import TypeVar
from typing import cast

from . import numerics
from .conf import config
from .conf import fallback
from .exceptions import _reduce_exception
from .registry import Registry
from .utils import NO_DEFAULT
from .utils import iter_with_default

T = TypeVar("T")

POSITIVE_BEATS_ZERO = frozenset({"PHI", "NORMALIZED_PHI"})
"""IIT 4.0 maximization keys that separate zero from every positive value."""


# ---------------------------------------------------------------------------
# Cascade primitive
# ---------------------------------------------------------------------------
#
# Resolve a tie at the first postulate that distinguishes the candidates.
# ResolutionContext limits escalation and caches intermediate values.
# Determinism selects a representative when the permitted postulates leave
# multiple candidates. That choice does not establish intrinsic uniqueness.


Postulate = Literal[
    "Existence",
    "Intrinsicality",
    "Information",
    "Integration",
    "Exclusion",
    "Composition",
    "Determinism",
]


# Postulate order. Determinism sits after Composition as a pyphi-specific
# canonicalization fallback for ties that don't violate any postulate
# (e.g., mechanism MIPs tied at unnormalized phi with different
# partitions — extrinsic labeling ties).
_POSTULATE_ORDER: tuple[Postulate, ...] = (
    "Existence",
    "Intrinsicality",
    "Information",
    "Integration",
    "Exclusion",
    "Composition",
    "Determinism",
)


_POSTULATE_RANK: dict[str, int] = {
    postulate: idx for idx, postulate in enumerate(_POSTULATE_ORDER)
}

_VALID_CASCADE_OPS: frozenset[str] = frozenset({"argmax", "argmin", "filter"})


def _postulate_rank(postulate: Postulate) -> int:
    rank = _POSTULATE_RANK.get(postulate)
    if rank is None:
        raise ValueError(
            f"unknown postulate {postulate!r}; expected one of {_POSTULATE_ORDER}"
        )
    return rank


CascadeOp = Literal["argmax", "argmin", "filter"]


@dataclass(frozen=True)
class CascadeLevel:
    """A single named step in a cascade.

    ``postulate`` names the IIT postulate this step instantiates;
    used to consult the ``ResolutionContext``'s escalation budget.
    ``op`` is the reduction (argmax / argmin / filter). ``key`` is a
    callable returning the comparison value for a candidate (or a
    bool for ``filter``).
    """

    postulate: Postulate
    op: CascadeOp
    key: Callable[[Any], Any]

    def __post_init__(self) -> None:
        _postulate_rank(self.postulate)
        if self.op not in _VALID_CASCADE_OPS:
            raise ValueError(
                f"unknown cascade op {self.op!r}; expected one of "
                f"{tuple(sorted(_VALID_CASCADE_OPS))}"
            )


CascadeOutcomeStatus = Literal[
    "RESOLVED",
    "UNRESOLVED_WITHIN_BUDGET",
]


@dataclass(frozen=True)
class CascadeOutcome[U]:
    """The outcome of running a cascade.

    ``resolved`` is the unique winner when ``outcome == 'RESOLVED'``;
    ``None`` otherwise. ``tied_set`` is the set of candidates that
    survived to the final level the cascade reached. ``cascade_level``
    names that postulate.
    """

    resolved: U | None
    tied_set: tuple[U, ...]
    cascade_level: Postulate
    outcome: CascadeOutcomeStatus
    failure_reason: str | None = None


class NotAComplex(Exception):
    """Raised when a cascade reaches its final level with a tie and
    ``on_unresolved='fail'``. Indicates that the substrate fails the
    postulate at which the tie persists; downstream callers convert
    to a Null* sentinel for the public API.
    """

    def __init__(
        self,
        tied_set: Sequence[Any],
        cascade_level: Postulate,
        failure_reason: str | None = None,
    ) -> None:
        super().__init__(
            f"Cascade exhausted at {cascade_level}: "
            f"{len(tied_set)} tied candidates remain"
        )
        self.tied_set: tuple[Any, ...] = tuple(tied_set)
        self.cascade_level: Postulate = cascade_level
        self.failure_reason: str | None = failure_reason

    def __reduce__(self) -> tuple[object, ...]:
        """Return a reducer that keeps the stored message and attributes."""
        return _reduce_exception(self)


class ResolutionContext:
    """Per-computation context for cascade tie resolution.

    Carries the entry-point function's escalation budget and a
    memoization cache shared across nested cascade calls.
    """

    def __init__(
        self,
        max_escalation_level: Postulate,
        memo: dict[Any, Any] | None = None,
    ) -> None:
        _postulate_rank(max_escalation_level)
        self.max_escalation_level: Postulate = max_escalation_level
        self._memo: dict[Any, Any] = memo if memo is not None else {}

    def can_escalate_to(self, postulate: Postulate) -> bool:
        """True iff ``postulate`` is at or below ``max_escalation_level``
        in the postulate order."""
        return _postulate_rank(postulate) <= _postulate_rank(self.max_escalation_level)

    def memoize[V](self, key: Any, fn: Callable[[], V]) -> V:
        """Return ``memo[key]``, computing via ``fn()`` if absent."""
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def child(self) -> "ResolutionContext":
        """Return a child context inheriting parent budget and memo cache."""
        return ResolutionContext(
            max_escalation_level=self.max_escalation_level,
            memo=self._memo,
        )


OnUnresolved = Literal["fail", "defer", "warn"]


def _is_inexact(key: Any) -> bool:
    """Return whether ``key`` is a real number that is not an integer."""
    return isinstance(key, Real) and not isinstance(key, Integral)


def _tied_with_extremum[U](
    objects: Sequence[U], keys: Sequence[Any], extremum: Any
) -> tuple[U, ...]:
    """Return the objects whose key ties the extremum.

    Keys tie up to ``config.numerics.precision`` (via
    :func:`pyphi.numerics.eq`) when the extremum or any key is a
    floating-point number. When every key is exact (integers, bytes,
    tuples), keys compare exactly.

    Parameters
    ----------
    objects : Sequence
        The candidate objects, aligned with ``keys``.
    keys : Sequence
        The comparison key of each object.
    extremum : Any
        The extremal key against which each object's key is compared.

    Returns
    -------
    tuple
        The objects whose key ties ``extremum``.

    Notes
    -----
    The choice between the two comparisons depends on the whole key
    sequence, not on the type of the extremum alone. An integer extremum
    among floating-point keys (a literal ``0`` beside ``1e-15``) still ties
    within tolerance, so the surviving set does not depend on which of two
    numerically equal keys happens to be the integer. Keys that are all
    integers never tie within tolerance, so two distinct large integers
    (``10**15`` and ``10**15 + 1``) stay distinct.

    Because the comparison is against the exact extremum, the surviving set
    is independent of the order of ``objects``, although tolerance equality
    itself is not transitive.
    """
    if _is_inexact(extremum) or any(_is_inexact(k) for k in keys):
        return tuple(
            o for o, k in zip(objects, keys, strict=True) if numerics.eq(k, extremum)
        )
    return tuple(o for o, k in zip(objects, keys, strict=True) if k == extremum)


def _apply_level[U](
    candidates: Sequence[U],
    level: CascadeLevel,
) -> tuple[U, ...]:
    """Apply ``level``'s op to ``candidates`` and return the winners."""
    if level.op == "filter":
        return tuple(c for c in candidates if level.key(c))
    keys = [level.key(c) for c in candidates]
    if level.op == "argmax":
        extremum = max(keys)
    elif level.op == "argmin":
        extremum = min(keys)
    else:
        raise ValueError(
            f"unknown cascade op {level.op!r}; expected one of "
            f"{tuple(sorted(_VALID_CASCADE_OPS))}"
        )
    return _tied_with_extremum(candidates, keys, extremum)


def cascade[U](
    candidates: Iterable[U],
    levels: Sequence[CascadeLevel],
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[U]:
    """Walk a cascade of postulate-level reductions.

    At each level, apply ``level.op`` with ``level.key`` to identify
    surviving candidates. If a single candidate remains, the cascade
    resolves. If multiple remain and the next level is within budget,
    recurse on that level. Otherwise:

    - ``on_unresolved='defer'`` (default): return
      ``UNRESOLVED_WITHIN_BUDGET`` carrying the tied set for downstream
      surfacing.
    - ``on_unresolved='fail'``: raise :class:`NotAComplex`.
    - ``on_unresolved='warn'``: emit a warning and return as 'defer'.
    """
    survivors: tuple[U, ...] = tuple(candidates)
    if not survivors:
        raise ValueError("cascade requires at least one candidate")

    # Track the most recently *processed* level (one whose op was applied).
    # When budget blocks or all levels exhaust, this is the level reported.
    last_processed_level: Postulate | None = None

    def _unresolved(level: Postulate) -> CascadeOutcome[U]:
        # Terminated with a genuine tie — budget-blocked or exhausted alike.
        if on_unresolved == "fail":
            raise NotAComplex(survivors, level)
        if on_unresolved == "warn":
            import warnings

            warnings.warn(
                f"Cascade unresolved at {level} with {len(survivors)} tied candidates",
                stacklevel=3,
            )
        return CascadeOutcome(
            resolved=None,
            tied_set=survivors,
            cascade_level=level,
            outcome="UNRESOLVED_WITHIN_BUDGET",
        )

    for level in levels:
        if len(survivors) == 1:
            return CascadeOutcome(
                resolved=survivors[0],
                tied_set=survivors,
                cascade_level=last_processed_level or level.postulate,
                outcome="RESOLVED",
            )
        if not context.can_escalate_to(level.postulate):
            return _unresolved(last_processed_level or level.postulate)
        pre_apply = survivors
        survivors = _apply_level(pre_apply, level)
        last_processed_level = level.postulate
        if not survivors:
            return _unresolved(level.postulate)
        if len(survivors) == 1:
            return CascadeOutcome(
                resolved=survivors[0],
                tied_set=pre_apply,
                cascade_level=level.postulate,
                outcome="RESOLVED",
            )

    final_level: Postulate = last_processed_level or "Determinism"
    if len(survivors) == 1:
        return CascadeOutcome(
            resolved=survivors[0],
            tied_set=survivors,
            cascade_level=final_level,
            outcome="RESOLVED",
        )

    # Cascade exhausted all levels with a tie.
    return _unresolved(final_level)


class _StateMIP(Protocol):
    """Structural type for a per-state MIP result consumed by the state-tie cascade.

    Requires ``phi`` (the Integration-level cascade key). ``big_phi``
    (Composition-level key) is read only when the cascade escalates
    past Integration.
    """

    @property
    def phi(self) -> float: ...


class _ComplexCandidate(Protocol):
    """Structural type for a candidate complex consumed by the
    substrate-exclusion cascade. Requires ``big_phi`` (Composition-level
    integrated information of the cause-effect structure).
    """

    @property
    def big_phi(self) -> float: ...


def resolve_complex_tie[V: _ComplexCandidate](
    candidates: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Resolve a substrate-exclusion tie via the Composition cascade.

    Per Albantakis et al. 2023 S1 Text: when overlapping substrates tie
    at maximum ``φ_s``, the exclusion postulate is resolved by
    escalating to ``Φ`` (Composition). The substrate with maximum ``Φ``
    qualifies as the complex; overlapping losers are excluded. If
    multiple substrates also tie at ``Φ``, the exclusion postulate
    fails for that group and they do not qualify as complexes — under
    ``on_unresolved='fail'`` this raises :exc:`NotAComplex`; under
    ``'defer'`` the outcome is ``UNRESOLVED_WITHIN_BUDGET`` carrying
    the tied set so the caller can proceed to the next-best by
    ``φ_s``.

    Callers are expected to pre-filter candidates to a single
    ``φ_s``-tied overlap-clique; this function only walks the
    Composition step.
    """
    return cascade(
        candidates,
        levels=[
            CascadeLevel(
                postulate="Composition",
                op="argmax",
                key=lambda c: c.big_phi,
            ),
        ],
        context=context,
        on_unresolved=on_unresolved,
    )


class _CongruentMice(Protocol):
    """Structural type for a MICE consumed by the distinction-state cascade.

    Requires ``is_congruent`` (against a per-direction state spec) and
    ``purview`` (used by the cross-purview heuristic).
    """

    @property
    def purview(self) -> Sequence[int]: ...

    def is_congruent(self, other: Any) -> bool: ...


def congruent_distinction_readings[V: _CongruentMice](
    state_ties: "Sequence[V] | None",
    purview_ties: "Sequence[V] | None",
    system_state_spec: Any,
) -> list[V]:
    """Every tied reading of a distinction's cause or effect that is
    congruent with the system's specified state.

    The candidate set is every tied reading: the union of the state ties
    carried by each purview-tied MICE (state ties are same-purview
    readings tied at maximum ``ii(m, z)``; purview ties are cross-purview
    readings tied at maximum ``φ_d(m, Z)``).

    Congruence with ``system_state_spec`` — the direction-specific
    component of the system's specified cause-effect state — is a
    requirement, not a tie-break (Albantakis et al. 2023 S1 Text): a
    non-congruent reading cannot enter the cause-effect structure, and a
    distinction with no congruent reading is excluded from it. Selection
    among the congruent readings is the Composition appeal — performed
    jointly across the structure's distinctions by
    :meth:`pyphi.models.distinctions.Distinctions.resolve_congruence`,
    which selects the readings that maximize the structure integrated
    information Φ, per S1's principle of maximal existence.
    """
    # The supplied state ties already enumerate one purview. Expanding
    # each of them again would create a quadratic number of MICE wrappers.
    peers = (
        reading
        for mice in purview_ties or ()
        for reading in getattr(mice, "state_ties", None) or (mice,)
    )
    candidates: dict[int, V] = {}
    for reading in chain(state_ties or (), peers):
        # Separate wrappers can refer to the same underlying analysis.
        # Keep the first representative, including its selection margins.
        candidates.setdefault(id(getattr(reading, "ria", reading)), reading)
    return [m for m in candidates.values() if m.is_congruent(system_state_spec)]


class _AcAnalysis(Protocol):
    @property
    def alpha(self) -> float: ...

    @property
    def partition(self) -> Any: ...


def _resolve_ac_search[V: _AcAnalysis](
    candidates: Iterable[V], resolver: Callable[..., CascadeOutcome[V]]
) -> CascadeOutcome[V] | None:
    """Run a complete AC comparison on a stream, leaving nulls to the caller.

    Each search has its own reason for an empty candidate set. The first
    candidate can itself have zero strength, so test for absence explicitly.
    """
    stream = iter(candidates)
    first = next(stream, None)
    if first is None:
        return None
    context = ResolutionContext(max_escalation_level="Determinism")
    return resolver(chain((first,), stream), context=context)


def _ac_alpha_ties[V: _AcAnalysis](
    candidates: Iterable[V], *, maximize: bool
) -> tuple[V, ...]:
    """Keep only contenders for the extremal α, in input order.

    Tolerance equality is not transitive. Track the exact extremum even
    when the improvement is within tolerance, then check the remaining
    contenders against that final value once.
    """
    best = None
    contenders: list[V] = []
    for candidate in candidates:
        score = candidate.alpha
        if best is None or (score > best if maximize else score < best):
            if best is not None:
                if not numerics.eq(score, best):
                    contenders.clear()
                else:
                    # Prune entries that fell outside the new extremum's tie band
                    # so slow monotonic drifts cannot retain stale contenders.
                    contenders = [c for c in contenders if numerics.eq(c.alpha, score)]
            best = score
        elif not numerics.eq(score, best):
            continue
        contenders.append(candidate)
    if len(contenders) <= 1:
        return tuple(contenders)
    return _tied_with_extremum(contenders, [c.alpha for c in contenders], best)


def _ac_cascade[V: _AcAnalysis](
    candidates: Iterable[V],
    levels: Sequence[CascadeLevel],
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved,
) -> CascadeOutcome[V]:
    """Resolve an AC extremum, retaining its entire α group on success."""
    if not context.can_escalate_to("Integration"):
        return cascade(candidates, levels, context=context, on_unresolved=on_unresolved)
    tied = _ac_alpha_ties(candidates, maximize=levels[0].op == "argmax")
    if len(tied) == 1:
        return CascadeOutcome(tied[0], tied, "Integration", "RESOLVED")
    outcome = cascade(tied, levels, context=context, on_unresolved=on_unresolved)
    if outcome.resolved is not None:
        return replace(outcome, tied_set=tied)
    if outcome.cascade_level == "Determinism" and levels[0].op == "argmin":
        # A custom scheme can yield the very same edge cut more than
        # once. All survivors at this level have the same canonical key.
        return CascadeOutcome(outcome.tied_set[0], tied, "Determinism", "RESOLVED")
    return outcome


class _AcRIALike(_AcAnalysis, Protocol):
    """Structural type for an AC repertoire-irreducibility analysis."""

    @property
    def purview(self) -> Sequence[int]: ...


def resolve_ac_partition_tie[V: _AcRIALike](
    rias: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Resolve a tie among per-partition AcRIAs at minimal signed α.

    The minimum information partition of an actual-causation link is the
    partition that minimizes the signed difference between the cause or
    effect information without the partition and with it (Albantakis et al.
    2019 [1]_, Section 2.4, the definition that precedes Eqs. 15 and 16).
    The cascade walks Integration (``argmin`` of the signed ``alpha``) and
    falls through to a PyPhi-specific Determinism level (the
    lexicographically smallest partition), so partitions tied at α resolve
    reproducibly across iteration orders.

    Parameters
    ----------
    rias : Iterable
        The per-partition analyses of one mechanism-purview pair. Each
        exposes ``alpha`` (that difference for its partition) and
        ``partition``.
    context : ResolutionContext
        The escalation budget of the calling computation.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do when a tie survives every level within budget.

    Returns
    -------
    CascadeOutcome
        The outcome whose ``resolved`` field is the minimum information
        partition's analysis.

    Notes
    -----
    α is signed. A partition under which the occurrence is more probable
    than without the partition has a negative difference, and it is the minimum
    whenever no partition has a smaller difference; the paper's definition
    takes no absolute value. Minimizing ``|alpha|`` instead would prefer a
    partition with a small positive difference over one with a negative
    difference of larger magnitude, and so would report a positive α for a
    link whose α is negative by the definition. The paper does not specify
    how ties at the minimum are broken; the Determinism level is a
    canonicalization.

    References
    ----------
    .. [1] Albantakis L, Marshall W, Hoel E, Tononi G (2019). What caused
       what? A quantitative account of actual causation using dynamical
       causal networks. Entropy 21(5): 459.
    """
    return _ac_cascade(
        rias,
        levels=[
            CascadeLevel(
                postulate="Integration",
                op="argmin",
                key=lambda r: r.alpha,
            ),
            CascadeLevel(
                postulate="Determinism",
                op="argmin",
                key=lambda r: r.partition.lex_key(),
            ),
        ],
        context=context,
        on_unresolved=on_unresolved,
    )


def _ac_minimal_purviews[V: _AcRIALike](rias: "Sequence[V]") -> tuple[V, ...]:
    """Filter to minimal-purview AcRIAs — drop strict supersets.

    Implements the Exclusion postulate's minimality condition from
    Albantakis et al. 2019 (Definition 1 condition 2 / "AC3" clause):
    among candidates tied at alpha_max, an actual cause cannot contain
    another tied candidate as a strict subset.
    """
    purview_sets = [set(r.purview) for r in rias]
    keep = []
    for i, r in enumerate(rias):
        p_i = purview_sets[i]
        is_strict_superset_of_any = any(
            p_i > p_j for j, p_j in enumerate(purview_sets) if i != j
        )
        if not is_strict_superset_of_any:
            keep.append(r)
    return tuple(keep)


def resolve_ac_causal_link_tie[V: _AcRIALike](
    rias: "Iterable[V]",
    *,
    context: ResolutionContext,  # noqa: ARG001
) -> CascadeOutcome[V]:
    """Resolve a causal-link tie per the 2019 AC paper Definition 1.

    Three-step cascade:

    1. **Information**: ``argmax`` over ``alpha`` selects candidates at
       ``alpha_max``.
    2. **Exclusion**: minimality filter drops any candidate whose
       purview is a strict superset of another tied candidate's — no
       actual cause contains another actual cause as a strict subset.
    3. **Determinism** (pyphi canonicalization): when multiple minimal
       candidates remain (genuine symmetric over-determination per
       Def. 1 outcome 2), pick the lex-smallest purview as the
       representative; the full minimal set is the tied set.

    A surviving tied set of size > 1 signals an "indeterminate" actual
    cause in paper terms; the cascade outcome is
    ``UNRESOLVED_WITHIN_BUDGET`` with ``tied_set`` carrying every
    minimal candidate.
    """
    info_tied = _ac_alpha_ties(rias, maximize=True)
    if not info_tied:
        raise ValueError("resolve_ac_causal_link_tie requires at least one AcRIA")
    minimal = _ac_minimal_purviews(info_tied)
    if len(minimal) == 1:
        return CascadeOutcome(
            resolved=minimal[0],
            tied_set=minimal,
            cascade_level="Information",
            outcome="RESOLVED",
        )
    representative = min(minimal, key=lambda r: tuple(sorted(r.purview)))
    return CascadeOutcome(
        resolved=representative,
        tied_set=minimal,
        cascade_level="Exclusion",
        outcome="UNRESOLVED_WITHIN_BUDGET",
    )


class _AcSIALike(_AcAnalysis, Protocol):
    """Structural type for an AC system-irreducibility analysis."""

    @property
    def size(self) -> int: ...


def resolve_ac_sia_tie[V: _AcSIALike](
    sias: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Resolve a tie among per-partition AC system analyses at min 𝒜.

    The system-level MIP is the partition of minimum 𝒜 (Albantakis et
    al. 2019, Appendix A, Eqs. A1-A3). The paper leaves ties unspecified.
    The cascade walks Integration (argmin 𝒜) and falls through to a
    pyphi-specific Determinism level (lex-canonical partition) so
    equal-𝒜 partitions resolve reproducibly across iteration orderings.
    """
    return _ac_cascade(
        sias,
        levels=[
            CascadeLevel(
                postulate="Integration",
                op="argmin",
                key=lambda s: s.alpha,
            ),
            CascadeLevel(
                postulate="Determinism",
                op="argmin",
                key=lambda s: s.partition.lex_key(),
            ),
        ],
        context=context,
        on_unresolved=on_unresolved,
    )


def resolve_ac_nexus_tie[V: _AcSIALike](
    sias: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Resolve a tie among candidate transitions for the causal nexus.

    The causal nexus is the transition of maximal 𝒜. Ties escalate to
    the larger transition, then to a pyphi-specific Determinism level
    (lex-smallest cause/effect index sets) for reproducibility.
    """
    return _ac_cascade(
        sias,
        levels=[
            CascadeLevel(
                postulate="Integration",
                op="argmax",
                key=lambda s: s.alpha,
            ),
            CascadeLevel(
                postulate="Integration",
                op="argmax",
                key=lambda s: s.size,
            ),
            CascadeLevel(
                postulate="Determinism",
                op="argmin",
                key=lambda s: (
                    tuple(sorted(s.cause_indices)),
                    tuple(sorted(s.effect_indices)),
                ),
            ),
        ],
        context=context,
        on_unresolved=on_unresolved,
    )


class _IIT3SiaLike(Protocol):
    """Structural type for an IIT 3.0 SIA consumed by the cross-subsystem cascade."""

    @property
    def unit_indices(self) -> Sequence[int]: ...


def resolve_iit3_complex_tie[V: _IIT3SiaLike](
    sias: "Iterable[V]",
    *,
    context: ResolutionContext,  # noqa: ARG001
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Resolve a cross-subsystem complex tie on the IIT 3.0 path.

    The IIT 3.0 formalism (Oizumi et al. 2014) does not prescribe a
    system-level tie-break, and no further postulate provides a
    paper-canonical escalation. Returns a lex-smallest candidate as
    a diagnostic representative and flags
    ``UNRESOLVED_WITHIN_BUDGET`` so callers treat the clique as
    failing the exclusion postulate.
    """
    survivors = tuple(sias)
    if not survivors:
        raise ValueError("resolve_iit3_complex_tie requires at least one SIA")
    if len(survivors) == 1:
        return CascadeOutcome(
            resolved=survivors[0],
            tied_set=survivors,
            cascade_level="Exclusion",
            outcome="RESOLVED",
        )
    representative = min(survivors, key=lambda s: tuple(sorted(s.unit_indices)))
    if on_unresolved == "fail":
        raise NotAComplex(
            tied_set=survivors,
            cascade_level="Exclusion",
            failure_reason=(
                f"IIT 3.0 cross-subsystem complex tie with {len(survivors)} candidates; "
                "no paper-canonical escalation available"
            ),
        )
    if on_unresolved == "warn":
        import warnings

        warnings.warn(
            f"IIT 3.0 cross-subsystem complex tie with {len(survivors)} candidates; "
            "no paper-canonical escalation available",
            stacklevel=2,
        )
    return CascadeOutcome(
        resolved=representative,
        tied_set=survivors,
        cascade_level="Exclusion",
        outcome="UNRESOLVED_WITHIN_BUDGET",
    )


def resolve_state_tie[K, V: _StateMIP](
    per_state_mips: "Mapping[K, V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[K]:
    """Resolve a state tie via the per-state max-min cascade.

    Per Albantakis et al. 2023 S1 Text + Eq 20 parenthetical: among states
    tied at maximal intrinsic specification, the canonical winner is
    the state whose per-state ``φ_s`` (the value of integrated information
    at that state's MIP) is greatest. If ``φ_s`` ties too, the cascade
    escalates to per-state ``Φ`` (the cause-effect structure's integrated
    information at Composition). If ``Φ`` ties as well, the substrate
    fails the information postulate — :exc:`NotAComplex` is raised under
    ``on_unresolved='fail'``.

    ``per_state_mips`` maps each candidate state spec to a per-state MIP
    result object (typically a :class:`SystemIrreducibilityAnalysis` or
    similar). The object must expose ``.phi``; ``.big_phi`` is consulted
    only when Composition escalation fires.

    Returns a :class:`CascadeOutcome` whose ``resolved`` field is the
    winning key from ``per_state_mips`` (or ``None`` when budget caps
    escalation short of resolution).
    """
    keys = list(per_state_mips)
    positive = [key for key in keys if per_state_mips[key].phi > 0]
    return cascade(
        positive or keys,
        levels=[
            CascadeLevel(
                postulate="Integration",
                op="argmax",
                key=lambda spec: per_state_mips[spec].phi,
            ),
            CascadeLevel(
                postulate="Composition",
                op="argmax",
                key=lambda spec: per_state_mips[spec].big_phi,  # pyright: ignore[reportAttributeAccessIssue]
            ),
        ],
        context=context,
        on_unresolved=on_unresolved,
    )


class PhiObjectTieResolutionRegistry(Registry):
    """Storage for functions for resolving ties among phi-objects."""

    desc = "functions for resolving ties among phi-objects"


phi_object_tie_resolution_strategies = PhiObjectTieResolutionRegistry()


@phi_object_tie_resolution_strategies.register("PURVIEW_SIZE")
def _(m):
    return len(m.purview)


@phi_object_tie_resolution_strategies.register("NEGATIVE_PURVIEW_SIZE")
def _(m):
    return -len(m.purview)


@phi_object_tie_resolution_strategies.register("PHI")
def _(m):
    return m.phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_PHI")
def _(m):
    return -m.phi


@phi_object_tie_resolution_strategies.register("NORMALIZED_PHI")
def _(m):
    return m.normalized_phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_NORMALIZED_PHI")
def _(m):
    return -m.normalized_phi


@phi_object_tie_resolution_strategies.register("SIGNED_NORMALIZED_PHI")
def _(m):
    # Normalized φ before the positive-part clamp |·|⁺. Among partitions
    # whose clamped normalized φ is positive this key equals NORMALIZED_PHI,
    # so it only separates partitions tied at a clamped value of zero. An
    # object that records no value before the clamp is keyed by its
    # normalized φ, the same default the IIT 4.0 analysis applies.
    signed = getattr(m, "signed_normalized_phi", None)
    return m.normalized_phi if signed is None else signed


@phi_object_tie_resolution_strategies.register("NONE")
def _(m):
    raise NotImplementedError(
        'tie resolution strategy "NONE" should never be called; '
        "it must be special-cased in the resolve() function"
    )


@phi_object_tie_resolution_strategies.register("PARTITION_LEX")
def _(m):
    return m.partition.lex_key()


def resolve[T](
    objects: Iterable[T],
    strategy: str | list[str],
    operation: Callable[..., Any],
    default: Any = NO_DEFAULT,
    *,
    partition_replay: Any = None,
    exact_partition: bool = False,
    lex_key: Callable[[Any], Any] | None = None,
) -> Iterator[T]:
    """Filter φ-objects to those extremal under ``strategy``.

    Strategy components apply lexicographically: for each component in
    order, the exact extremum of the component's key is computed over
    the surviving objects, and every object whose key ties it survives
    (float keys tie up to ``config.numerics.precision``; other key
    types compare exactly). Later components only see the survivors of
    earlier ones. The surviving set is independent of input order.

    Parameters
    ----------
    objects : Iterable
        The φ-objects to filter.
    strategy : str or list of str
        A tie-resolution strategy name, or a list of names applied
        lexicographically. The special value ``"NONE"`` disables
        filtering and yields every object.
    operation : callable
        The extremum function applied per component — :func:`max` or
        :func:`min`.
    default : Any, optional
        Yielded when ``objects`` is empty.
    partition_replay : callable, optional
        Reconstruct ambiguous IIT 4.0 scores from the fixed-state law.
    exact_partition : bool, optional
        Apply IIT 4.0 partition tie rules when no fixed-state law is
        available: exact zero never ties a nonzero score, while nonzero
        numeric partition scores within ``1e-14`` relative (and a capped
        ``5e-16 * selectivity`` log-ratio floor when replayed) of the minimum
        tie. Non-numeric keys compare exactly.

    Yields
    ------
    object
        Each φ-object extremal under ``strategy``.
    """
    if strategy == "NONE":
        yield from iter_with_default(objects, default=default)
        return
    if isinstance(strategy, str):
        strategy = [strategy]
    survivors = list(objects)
    if not survivors:
        yield from iter_with_default(survivors, default=default)
        return
    for name in strategy:
        if len(survivors) == 1:
            break
        if name == "NONE":
            # "NONE" filters nothing, as in the bare-string form.
            continue
        if name == "PARTITION_LEX" and lex_key is not None:

            def key_function(obj: Any, _lk: Callable[[Any], Any] = lex_key) -> Any:
                return _lk(obj.partition)

        else:
            key_function = phi_object_tie_resolution_strategies[name]
        keys = [key_function(obj) for obj in survivors]
        extremum = operation(keys)
        if (
            partition_replay is not None
            and name
            in {
                "PHI",
                "NEGATIVE_PHI",
                "NORMALIZED_PHI",
                "NEGATIVE_NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
            }
            and extremum is not None
        ):
            import numpy as np

            from .formalism.iit4._partition_scores import refine_minimum

            rows = refine_minimum(
                np.arange(len(keys)),
                np.asarray(keys, dtype=float),
                name,
                lambda row, pool=survivors: partition_replay(
                    cast(Any, pool[row]).partition
                ),
            )
            survivors = [survivors[i] for i in rows]
        elif exact_partition:
            if (
                operation is min
                and name
                in {
                    "PHI",
                    "NEGATIVE_PHI",
                    "NORMALIZED_PHI",
                    "NEGATIVE_NORMALIZED_PHI",
                    "SIGNED_NORMALIZED_PHI",
                }
                and isinstance(extremum, Real)
            ):
                from .formalism.iit4._partition_scores import float_ties_minimum

                min_val = float(extremum)
                survivors = [
                    obj
                    for obj, key in zip(survivors, keys, strict=True)
                    if isinstance(key, Real) and float_ties_minimum(float(key), min_val)
                ]
            else:
                survivors = [
                    obj
                    for obj, key in zip(survivors, keys, strict=True)
                    if key == extremum
                ]
        else:
            survivors = list(_tied_with_extremum(survivors, keys, extremum))
            if (
                operation is max
                and name in POSITIVE_BEATS_ZERO
                and config.formalism.iit.version != "IIT_3_0"
                and extremum > 0
            ):
                # An irreducible state or purview cannot tie a reducible one.
                survivors = [obj for obj in survivors if key_function(obj) > 0]
    yield from survivors


def states[T](
    rias: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Resolve ties among states (RIAs).

    Controlled by the ``state_tie_resolution`` configuration option.
    """
    strategy = fallback(strategy, config.formalism.iit.state_tie_resolution)
    assert strategy is not None, "STATE_TIE_RESOLUTION config must be set"
    return resolve(rias, strategy, operation=max, **kwargs)


def partitions[T](
    mips: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Resolve ties among mechanism partitions (MIPs).

    Controlled by the ``mip_tie_resolution`` configuration option.
    """
    strategy = fallback(strategy, config.formalism.iit.mip_tie_resolution)
    assert strategy is not None, "MIP_TIE_RESOLUTION config must be set"
    return resolve(
        mips,
        strategy,
        operation=min,
        exact_partition=config.formalism.iit.version != "IIT_3_0",
        **kwargs,
    )


def purviews[T](
    mice: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Resolve ties among purviews (MICEs).

    Controlled by the ``purview_tie_resolution`` configuration option.
    """
    strategy = fallback(strategy, config.formalism.iit.purview_tie_resolution)
    assert strategy is not None, "purview_tie_resolution config must be set"
    return resolve(mice, strategy, operation=max, **kwargs)


def sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Resolve ties among system-level SIAs.

    Controlled by the ``sia_tie_resolution`` configuration option.
    """
    strategy = fallback(strategy, config.formalism.iit.sia_tie_resolution)
    assert strategy is not None, "sia_tie_resolution config must be set"
    return resolve(
        analyses,
        strategy,
        operation=min,
        exact_partition=config.formalism.iit.version != "IIT_3_0",
        **kwargs,
    )


def iit3_sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Resolve ties among the per-partition analyses of an IIT 3.0 system.

    The minimum information partition of an IIT 3.0 system is the partition
    whose Φ is smallest in absolute value. The partitions that tie at the
    smallest ``|Φ|`` (up to ``config.numerics.precision``) are then resolved by
    the ``sia_tie_resolution`` configuration option, as in :func:`sias`.

    Parameters
    ----------
    analyses : Iterable
        The analyses of the candidate partitions; each exposes ``phi``.
    strategy : str or list of str, optional
        The strategy applied among the partitions of smallest ``|Φ|``. Defaults
        to ``config.formalism.iit.sia_tie_resolution``.
    **kwargs
        Passed to :func:`resolve` (``default``).

    Yields
    ------
    object
        Each analysis of smallest ``|Φ|`` that is extremal under ``strategy``.

    Notes
    -----
    Oizumi et al. (2014) define Φ as a distance between cause-effect
    structures, which is never negative, so for the earth mover's distance
    the rule is the plain minimum. It differs from the signed minimum only
    for ``ces_measure="SUM_SMALL_PHI"``, the difference between the summed
    φ of the unpartitioned and of the partitioned cause-effect structure
    (the measure of Gómez et al. 2020, Section 5.2, who evaluate Φ from
    "the absolute sum of ϕ lost"), which is negative for a partition under
    which the summed φ increases.

    Under this rule a partition with Φ = 0 always beats one with Φ < 0, so a
    system with a partition that leaves the summed φ unchanged is reducible
    whatever the order in which partitions are evaluated; a signed minimum
    would instead report the most negative value found before the sweep
    reached a zero. The Φ reported for the selected partition keeps its
    sign, exactly as the measure returns it.

    The rule is the one PyPhi adopted in September 2020 for system-level
    measures that can be negative. The released 1.x series (through 1.2.1)
    minimized the signed value, so for a system that has a partition with
    negative Φ the two can select different partitions.
    """
    survivors = list(analyses)
    if len(survivors) > 1:
        # The analyses are generic; every system analysis carries ``phi``.
        magnitudes = [abs(float(analysis.phi)) for analysis in survivors]  # pyright: ignore[reportAttributeAccessIssue]
        survivors = list(_tied_with_extremum(survivors, magnitudes, min(magnitudes)))
    return sias(survivors, strategy, **kwargs)
