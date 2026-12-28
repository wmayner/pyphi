# resolve_ties.py
"""How PyPhi chooses between candidates, and what it does when they tie.

At several points an analysis selects the best of many candidates, and small,
symmetric or deterministic systems often have more than one. Four options under
``config.formalism.iit`` control the choice:

- ``state_tie_resolution``: the state that a mechanism specifies for a purview.
  Keeps the candidates with the largest value.
- ``purview_tie_resolution``: the purview of a mechanism. Keeps the largest.
- ``mip_tie_resolution``: the minimum partition of a mechanism. Keeps the
  smallest.
- ``sia_tie_resolution``: the minimum partition of a system. Keeps the
  smallest.

The value that is compared comes from a named strategy, such as ``"PHI"`` for φ
or ``"PURVIEW_SIZE"`` for the number of units in the purview.
:class:`PhiObjectTieResolutionRegistry` lists them and shows how to add one. An
option can hold several names: the candidates that are best by the first are
compared by the second, and so on. If several remain at the end, the first in
PyPhi's fixed order is used, and the result records them all (for example in
``mice.purview_ties``). The exception is a minimum partition with φ = 0. One such
partition shows that the mechanism or system is reducible, so only the first is
recorded.

Other ties follow a fixed rule. Tied specified states of a system are compared
by φₛ and then by Φ. In a cause-effect structure, the causes or effects of a
mechanism that are still tied after these options are chosen so that the Φ of
the whole structure is largest (Albantakis et al. 2023, S1 Text).

See :doc:`/howto/tie-breaking` for worked examples.
"""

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
"""Strategies for which a positive largest value never ties with zero in IIT 4.0."""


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
    """One comparison in a sequence that narrows down tied candidates.

    :func:`cascade` applies a sequence of these.

    Parameters
    ----------
    postulate : str
        The IIT postulate that the comparison belongs to, such as
        ``"Integration"`` for a comparison of φₛ or ``"Composition"`` for one of
        Φ. ``"Determinism"``, which is not a postulate, marks a comparison that
        only makes the choice reproducible, such as the order of unit indices.
    op : {"argmax", "argmin", "filter"}
        Keep the candidates with the largest key, those with the smallest key, or
        those whose key is true.
    key : Callable
        A function of one candidate that returns its key.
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
    """The result of narrowing down tied candidates.

    Attributes
    ----------
    resolved : object or None
        The chosen candidate, or None if the tie remains.
        :func:`resolve_ac_causal_link_tie` and :func:`resolve_iit3_complex_tie`
        give one of the tied candidates as a representative instead of None.
    tied_set : tuple
        If the tie remains, the candidates still tied. If not, the candidates that
        the deciding comparison chose from or, for the partitions and transitions
        of actual causation, all those with the same α.
    cascade_level : str
        The postulate of the last comparison made (see :class:`CascadeLevel`).
    outcome : {"RESOLVED", "UNRESOLVED_WITHIN_BUDGET"}
        Whether one candidate was left after the comparisons allowed.
    failure_reason : str or None
        An explanation of why the tie remains, if there is one.
    """

    resolved: U | None
    tied_set: tuple[U, ...]
    cascade_level: Postulate
    outcome: CascadeOutcomeStatus
    failure_reason: str | None = None


class NotAComplex(Exception):
    """Raised when a tie that disqualifies the candidates remains unresolved.

    Only functions called with ``on_unresolved="fail"`` raise it. An analysis
    reports such a tie in its result instead.

    Attributes
    ----------
    tied_set : tuple
        The candidates still tied.
    cascade_level : str
        The postulate of the last comparison made.
    failure_reason : str or None
        An explanation of why the tie remains, if there is one.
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
    """A limit on how far :func:`cascade` may go to resolve a tie.

    Comparing Φ requires a cause-effect structure for every candidate, which costs
    far more than comparing φₛ. The limit lets a caller stop before that.

    Parameters
    ----------
    max_escalation_level : str
        The last postulate whose comparison is allowed, in the order Existence,
        Intrinsicality, Information, Integration, Exclusion, Composition,
        Determinism.
    memo : dict, optional
        Values to reuse in :meth:`memoize`, by key. Starts empty by default.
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
        """Whether a comparison that belongs to a postulate is allowed.

        Parameters
        ----------
        postulate : str
            The postulate, as in :class:`CascadeLevel`.
        """
        return _postulate_rank(postulate) <= _postulate_rank(self.max_escalation_level)

    def memoize[V](self, key: Any, fn: Callable[[], V]) -> V:
        """Return the value stored under ``key``, computing it the first time.

        Parameters
        ----------
        key : Hashable
            The key to store the value under.
        fn : Callable
            A function without arguments that computes the value.
        """
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def child(self) -> "ResolutionContext":
        """Return a context with the same limit that shares the stored values."""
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
    The choice between the two comparisons depends on all the keys, not only on
    the type of the extremum. An integer extremum among floating-point keys (a
    literal ``0`` beside ``1e-15``) still ties within tolerance, so the result
    does not depend on which of two numerically equal keys happens to be the
    integer.

    Every key is compared with the exact extremum, so the result does not depend
    on the order of ``objects``, although equality within a tolerance is not
    transitive.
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
    """Return the candidates that are best by the level's key."""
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
    """Narrow down tied candidates with a sequence of comparisons.

    Each comparison keeps the candidates that are best by its key, and passes them
    to the next one until a single candidate is left. Floating-point keys tie at
    ``config.numerics.precision``; other keys tie only when they are equal.

    Parameters
    ----------
    candidates : Iterable
        The candidates.
    levels : Sequence[CascadeLevel]
        The comparisons, in the order to make them.
    context : ResolutionContext
        The last postulate whose comparison is allowed.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if several candidates remain after the last allowed
        comparison. ``"defer"``, the default, reports them in the outcome,
        ``"warn"`` also warns, and ``"fail"`` raises :class:`NotAComplex`.

    Raises
    ------
    ValueError
        If there are no candidates.
    NotAComplex
        If several candidates remain and ``on_unresolved`` is ``"fail"``.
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
    """An analysis of a system for one candidate state, with its φₛ as ``phi``.

    ``big_phi`` is also needed when ties in φₛ are resolved by comparing Φ.
    """

    @property
    def phi(self) -> float: ...


class _ComplexCandidate(Protocol):
    """A candidate complex, with the Φ of its cause-effect structure as ``big_phi``."""

    @property
    def big_phi(self) -> float: ...


def resolve_complex_tie[V: _ComplexCandidate](
    candidates: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Choose between overlapping candidate complexes that tie in φₛ.

    The candidate whose cause-effect structure has the largest Φ is chosen. If Φ
    ties too, none of the candidates is a complex, and the search for complexes
    goes on to the unique candidate with the next largest φₛ (Albantakis et al.
    2023, S1 Text).

    Parameters
    ----------
    candidates : Iterable
        Overlapping candidates with the same φₛ, each with its Φ as ``big_phi``.
    context : ResolutionContext
        The last postulate whose comparison is allowed; ``"Composition"`` or later
        is needed to compare Φ.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if the tie remains, as in :func:`cascade`.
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
    """A cause or effect of a mechanism, with its purview and a congruence test."""

    @property
    def purview(self) -> Sequence[int]: ...

    def is_congruent(self, other: Any) -> bool: ...


def congruent_distinction_readings[V: _CongruentMice](
    state_ties: "Sequence[V] | None",
    purview_ties: "Sequence[V] | None",
    system_state_spec: Any,
) -> list[V]:
    """Return a mechanism's tied causes or effects that agree with the system's state.

    A mechanism can have several causes or several effects that tie: different
    states of one purview, or different purviews. Only those that specify a state
    congruent with the cause-effect state of the system can be part of its
    cause-effect structure (Albantakis et al. 2023, Eq. 48, S1 Text). If none is
    congruent, the structure does not contain a distinction for the mechanism. If
    several are,
    :meth:`~pyphi.models.distinctions.Distinctions.resolve_congruence` chooses
    among them.

    Parameters
    ----------
    state_ties : Sequence or None
        The tied causes (or effects) with the same purview and different specified
        states.
    purview_ties : Sequence or None
        Those with different purviews. Their own ``state_ties`` are considered
        too.
    system_state_spec : StateSpecification
        The cause state (or effect state) that the system specifies.

    Returns
    -------
    list
        The congruent causes (or effects), each listed once.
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
    """Resolve ties among a stream of analyses, or return None if it is empty."""
    stream = iter(candidates)
    first = next(stream, None)
    if first is None:
        return None
    context = ResolutionContext(max_escalation_level="Determinism")
    return resolver(chain((first,), stream), context=context)


def _ac_alpha_ties[V: _AcAnalysis](
    candidates: Iterable[V], *, maximize: bool
) -> tuple[V, ...]:
    """Return the candidates whose α ties the largest (or smallest), in input order.

    Equality within a tolerance is not transitive, so the exact extremum is
    tracked, and the remaining candidates are compared with its final value.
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
    """Apply the comparisons to analyses of actual causation.

    When the tie is resolved, the outcome's ``tied_set`` holds every candidate
    with the best α.
    """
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
    """An analysis of a mechanism and purview in actual causation."""

    @property
    def purview(self) -> Sequence[int]: ...


def resolve_ac_partition_tie[V: _AcRIALike](
    rias: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Choose the minimum information partition of a candidate cause or effect.

    The partition with the smallest signed α is chosen: α is the difference
    between the cause or effect information without the partition and with it
    (Albantakis et al. 2019 [1]_, Section 2.4). The paper gives no rule for ties.
    PyPhi takes the first tied partition in lexicographic order.

    Parameters
    ----------
    rias : Iterable
        The analyses of one mechanism and purview for different partitions, each
        with its ``alpha`` and ``partition``.
    context : ResolutionContext
        The last postulate whose comparison is allowed; ``"Determinism"`` is
        needed to resolve ties in α.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if the tie remains, as in :func:`cascade`.

    Notes
    -----
    α is negative for a partition that makes the candidate cause or effect more
    probable. The definition takes no absolute value, so such a partition is
    preferred to one with a positive α, however small.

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
    """Drop the analyses whose purview strictly contains another one's purview.

    This is condition 2 of Definitions 1 and 2 in Albantakis et al. (2019): among the
    candidates with the largest α, no subset of an actual cause or effect may also
    be a candidate.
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
    """Choose the actual cause or effect among candidate purviews.

    The candidates with the largest α are kept, except those whose purview
    contains the purview of another one (Albantakis et al. 2019, Definitions 1 and
    2). If several are left, the actual cause or effect is indeterminate:
    ``tied_set`` holds them all, ``outcome`` is ``"UNRESOLVED_WITHIN_BUDGET"``, and
    ``resolved`` is the one whose purview comes first in the order of its unit
    indices, as a representative.

    Parameters
    ----------
    rias : Iterable
        The analyses of one mechanism for different purviews, each with its
        ``alpha`` and ``purview``.
    context : ResolutionContext
        Not used. It is accepted so that all these functions can be called in the
        same way.

    Raises
    ------
    ValueError
        If there are no analyses.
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
    """An analysis of a transition in actual causation."""

    @property
    def size(self) -> int: ...


def resolve_ac_sia_tie[V: _AcSIALike](
    sias: "Iterable[V]",
    *,
    context: ResolutionContext,
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Choose the minimum information partition of a transition.

    The partition with the smallest 𝒜 is chosen (Albantakis et al. 2019,
    Appendix A, Eqs. A1-A3). The paper gives no rule for ties. PyPhi takes the first
    tied partition in lexicographic order.

    Parameters
    ----------
    sias : Iterable
        The analyses of the transition for different partitions, each with 𝒜 as
        ``alpha`` and its ``partition``.
    context : ResolutionContext
        The last postulate whose comparison is allowed; ``"Determinism"`` is
        needed to resolve ties in 𝒜.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if the tie remains, as in :func:`cascade`.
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
    """Choose the causal nexus among candidate transitions.

    The transition with the largest 𝒜 is chosen. If several tie, the one with the
    most units is; if they tie too, the one whose cause and effect unit indices
    come first.

    Parameters
    ----------
    sias : Iterable
        The analyses of the candidate transitions, each with 𝒜 as ``alpha``.
    context : ResolutionContext
        The last postulate whose comparison is allowed; ``"Determinism"`` is
        needed to compare unit indices.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if the tie remains, as in :func:`cascade`.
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
    """An IIT 3.0 analysis of a system, with its unit indices."""

    @property
    def unit_indices(self) -> Sequence[int]: ...


def resolve_iit3_complex_tie[V: _IIT3SiaLike](
    sias: "Iterable[V]",
    *,
    context: ResolutionContext,  # noqa: ARG001
    on_unresolved: OnUnresolved = "defer",
) -> CascadeOutcome[V]:
    """Report a tie between overlapping IIT 3.0 systems with the same Φ.

    Oizumi et al. (2014) give no rule for choosing between them, so none of them
    is a complex. ``tied_set`` holds them all, ``outcome`` is
    ``"UNRESOLVED_WITHIN_BUDGET"``, and ``resolved`` is the one whose unit indices
    come first, as a representative.

    Parameters
    ----------
    sias : Iterable
        The analyses of the systems, each with its ``unit_indices``.
    context : ResolutionContext
        Not used. It is accepted so that all these functions can be called in the
        same way.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do about the tie, as in :func:`cascade`.

    Raises
    ------
    ValueError
        If there are no analyses.
    NotAComplex
        If there is more than one and ``on_unresolved`` is ``"fail"``.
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
    """Choose among cause-effect states that tie as the state a system specifies.

    The state with the largest φₛ is chosen. If φₛ ties too, the state whose
    cause-effect structure has the largest Φ is (Albantakis et al. 2023, S1 Text).
    States with φₛ = 0 are considered only when no state has a positive φₛ.

    Parameters
    ----------
    per_state_mips : Mapping
        The analysis of the system for each candidate state. Each analysis has φₛ
        as ``phi``, and Φ as ``big_phi`` if the context allows comparing it.
    context : ResolutionContext
        The last postulate whose comparison is allowed: ``"Integration"`` compares
        only φₛ, and ``"Composition"`` also Φ.
    on_unresolved : {"defer", "fail", "warn"}, optional
        What to do if the tie remains, as in :func:`cascade`.

    Returns
    -------
    CascadeOutcome
        The outcome, in which the candidates are the keys of ``per_state_mips``.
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
    """The strategies for choosing between candidates, by name.

    :data:`phi_object_tie_resolution_strategies` holds the names that can be used
    in ``state_tie_resolution``, ``purview_tie_resolution``, ``mip_tie_resolution``
    and ``sia_tie_resolution`` under ``config.formalism.iit``. A strategy gives the
    value to compare for a candidate. The state and purview options keep the
    candidates with the largest value, and the two partition options those with
    the smallest:

    - ``"PHI"``: φ.
    - ``"NORMALIZED_PHI"``: φ divided by the largest value possible for the
      partition, which for binary units is the number of connections it cuts.
    - ``"SIGNED_NORMALIZED_PHI"``: normalized φ before negative values are set to
      zero. It distinguishes partitions that tie at zero.
    - ``"PURVIEW_SIZE"``: the number of units in the purview.
    - ``"PARTITION_LEX"``: the partition's place in a fixed order. Partitions tie
      only if they cut the same connections.
    - ``"NEGATIVE_PHI"``, ``"NEGATIVE_NORMALIZED_PHI"`` and
      ``"NEGATIVE_PURVIEW_SIZE"``: the same with the sign reversed, which reverses
      the preference.
    - ``"NONE"``: keeps every candidate. On its own it does not even select the
      best φ, so use it only after another name.

    To add a strategy, register a function of one candidate that returns the value
    to compare, and put its name in the option after the one that makes the main
    choice. Registration applies only to the current process, so the new name
    cannot be used with ``config.infrastructure.parallel = True``.

    Examples
    --------
    One mechanism of the basic example system has two effect purviews with the
    same φ. By default the first is used. This strategy prefers one that includes
    unit 0:

    >>> from pyphi import config, examples
    >>> system = examples.basic_system()
    >>> system.mie((2,)).purview
    (1,)
    >>> @phi_object_tie_resolution_strategies.register("INCLUDES_UNIT_0")
    ... def includes_unit_0(mice):
    ...     return 0 in mice.purview
    >>> with config.override(purview_tie_resolution=["PHI", "INCLUDES_UNIT_0"]):
    ...     system.mie((2,)).purview
    (0, 1)

    Remove it again:

    >>> del phi_object_tie_resolution_strategies.store["INCLUDES_UNIT_0"]
    """

    desc = "functions for resolving ties among phi-objects"


phi_object_tie_resolution_strategies = PhiObjectTieResolutionRegistry()
"""The rules for choosing among tied candidates, by name."""


@phi_object_tie_resolution_strategies.register("PURVIEW_SIZE")
def _(m):
    """The number of units in the purview."""
    return len(m.purview)


@phi_object_tie_resolution_strategies.register("NEGATIVE_PURVIEW_SIZE")
def _(m):
    """The number of units in the purview, with its sign reversed."""
    return -len(m.purview)


@phi_object_tie_resolution_strategies.register("PHI")
def _(m):
    """φ."""
    return m.phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_PHI")
def _(m):
    """φ with its sign reversed."""
    return -m.phi


@phi_object_tie_resolution_strategies.register("NORMALIZED_PHI")
def _(m):
    """φ divided by the largest value possible for the partition."""
    return m.normalized_phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_NORMALIZED_PHI")
def _(m):
    """Normalized φ with its sign reversed."""
    return -m.normalized_phi


@phi_object_tie_resolution_strategies.register("SIGNED_NORMALIZED_PHI")
def _(m):
    """Normalized φ before negative values are set to zero."""
    # Normalized φ before the positive-part clamp |·|⁺. Among partitions
    # whose clamped normalized φ is positive this key equals NORMALIZED_PHI,
    # so it only separates partitions tied at a clamped value of zero. An
    # object that records no value before the clamp is keyed by its
    # normalized φ, the same default the IIT 4.0 analysis applies.
    signed = getattr(m, "signed_normalized_phi", None)
    return m.normalized_phi if signed is None else signed


@phi_object_tie_resolution_strategies.register("NONE")
def _(m):
    """Keep every candidate. :func:`resolve` handles this name itself."""
    raise NotImplementedError(
        'tie resolution strategy "NONE" should never be called; '
        "it must be special-cased in the resolve() function"
    )


@phi_object_tie_resolution_strategies.register("PARTITION_LEX")
def _(m):
    """The partition's place in a fixed order."""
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
    """Yield the candidates that are best by one or more strategies.

    :func:`states`, :func:`purviews`, :func:`partitions` and :func:`sias` call this
    with the configured strategies. The candidates that are best by the first
    strategy are compared by the second, and so on. The order of the candidates
    does not affect which are kept.

    Parameters
    ----------
    objects : Iterable
        The candidates.
    strategy : str or list of str
        One or more names from :data:`phi_object_tie_resolution_strategies`.
        ``"NONE"`` keeps every candidate.
    operation : callable
        :func:`max` to keep the largest values, or :func:`min` for the smallest.
    default : Any, optional
        What to yield when there are no candidates.
    partition_replay : callable, optional
        For fixed-state IIT 4.0 partitions, a function of a partition that returns
        the probabilities needed to compute its φ. When given, values too close to
        tell apart in floating point are compared from these.
    exact_partition : bool, optional
        Whether to compare as IIT 4.0 compares partitions of a given state. A value
        of exactly 0 then ties only with 0, and other values tie if they differ by no
        more than rounding explains, whatever ``config.numerics.precision`` is. By
        default, floating-point values tie at ``config.numerics.precision``.
    lex_key : callable, optional
        A function of a partition that returns its place in the order used by
        ``"PARTITION_LEX"``. By default this is the partition's own order, which
        depends on how the units are numbered.

    Raises
    ------
    ValueError
        If there are no candidates and no ``default``.

    Notes
    -----
    Under IIT 4.0, a positive value of ``"PHI"`` or ``"NORMALIZED_PHI"`` never ties
    with zero when the largest is kept.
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
    """Yield the best analyses among those that specify different states.

    Parameters
    ----------
    rias : Iterable
        The analyses of one mechanism and purview, one for each candidate state.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to ``config.formalism.iit.state_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.state_tie_resolution)
    assert strategy is not None, "STATE_TIE_RESOLUTION config must be set"
    return resolve(rias, strategy, operation=max, **kwargs)


def one_if_reducible[T](ties: Iterable[T]) -> Iterator[T]:
    """Yield tied minimum partitions, or only the first if φ is 0.

    A single partition that makes no difference shows that a mechanism or system
    is reducible, however many others there are.

    Parameters
    ----------
    ties : Iterable
        The analyses of the partitions that tie. Each is true if its φ is positive.
    """
    for analysis in ties:
        yield analysis
        if not analysis:
            return


def partitions[T](
    mips: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum partition of a mechanism.

    If φ is 0, only the first is yielded.

    Parameters
    ----------
    mips : Iterable
        The analyses of one mechanism and purview, one for each partition.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The smallest
        values are kept. Defaults to ``config.formalism.iit.mip_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.mip_tie_resolution)
    assert strategy is not None, "MIP_TIE_RESOLUTION config must be set"
    return one_if_reducible(
        resolve(
            mips,
            strategy,
            operation=min,
            exact_partition=config.formalism.iit.version != "IIT_3_0",
            **kwargs,
        )
    )


def purviews[T](
    mice: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the best causes or effects of a mechanism among different purviews.

    Parameters
    ----------
    mice : Iterable
        The causes or the effects of one mechanism, one for each purview.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to
        ``config.formalism.iit.purview_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.purview_tie_resolution)
    assert strategy is not None, "purview_tie_resolution config must be set"
    return resolve(mice, strategy, operation=max, **kwargs)


def sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum partition of a system.

    If φ is 0, only the first is yielded. For IIT 3.0, use :func:`iit3_sias`.

    Parameters
    ----------
    analyses : Iterable
        The analyses of one system, one for each partition.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The smallest
        values are kept. Defaults to ``config.formalism.iit.sia_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.sia_tie_resolution)
    assert strategy is not None, "sia_tie_resolution config must be set"
    return one_if_reducible(
        resolve(
            analyses,
            strategy,
            operation=min,
            exact_partition=config.formalism.iit.version != "IIT_3_0",
            **kwargs,
        )
    )


def iit3_sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum information partition of an IIT 3.0 system.

    That is the partition whose Φ is smallest in absolute value. Partitions that
    tie at ``config.numerics.precision`` are then compared as in :func:`sias`.

    Parameters
    ----------
    analyses : Iterable
        The analyses of one system, one for each partition.
    strategy : str or list of str, optional
        How to choose among the partitions with the smallest absolute Φ; see
        :class:`PhiObjectTieResolutionRegistry`. Defaults to
        ``config.formalism.iit.sia_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.

    Notes
    -----
    Oizumi et al. (2014) define Φ as a distance between cause-effect structures,
    which is never negative. The absolute value matters only for
    ``ces_measure="SUM_SMALL_PHI"``, the summed φ of the whole system's
    cause-effect structure minus that of the partitioned one, which is negative when
    a partition increases the summed φ. This is the measure of Gómez et al. (2020,
    Section 5.2), who evaluate Φ from "the absolute sum of ϕ lost". A partition with
    Φ = 0 is then preferred to one with a negative Φ. The reported Φ keeps its sign.

    PyPhi 1.x minimized the signed value, so it can select a different partition
    for a system that has one with negative Φ.
    """
    survivors = list(analyses)
    if len(survivors) > 1:
        # The analyses are generic; every system analysis carries ``phi``.
        magnitudes = [abs(float(analysis.phi)) for analysis in survivors]  # pyright: ignore[reportAttributeAccessIssue]
        survivors = list(_tied_with_extremum(survivors, magnitudes, min(magnitudes)))
    return sias(survivors, strategy, **kwargs)
