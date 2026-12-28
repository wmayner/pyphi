# pyright: strict
"""Selection of the best candidates of a search, as they are evaluated.

A search evaluates partitions, purviews or specified states, and keeps the best
candidate with those that tie. The classes here do this one candidate at a time,
so that the others do not have to stay in memory. Each is a
:class:`~pyphi.parallel.fold.Fold`, for use with :func:`pyphi.parallel.map_fold`,
and its result is a :class:`SelectionResult`. The ties are the same, and in the
same order, as when :mod:`pyphi.resolve_ties` is given all candidates at once.

Candidates are compared in one of two ways:

- Exactly, for partitions under IIT 4.0 (:class:`ExactSelectionFold`). Where
  values of φ are too close for floating-point numbers, they are computed again
  from the transition probabilities as fractions
  (:mod:`pyphi.formalism.iit4._partition_scores`).
- At ``config.numerics.precision``, for everything else
  (:class:`TolerantSelectionFold`, and :class:`AlphaTies` for actual causation).

Notes
-----
At a finite precision, A can tie with B and B with C although A does not tie with
C. The tolerant classes therefore keep every candidate that ties with the best one
so far, and determine the ties when all have been evaluated. A candidate that does
not tie with the best one so far can be dropped at once: the final best is at
least as good, so the candidate cannot tie with it either.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import Protocol
from typing import cast

from pyphi import numerics
from pyphi import resolve_ties
from pyphi.conf import config
from pyphi.models.explanation import RunnerUp
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.models.explanation import sia_runner_up_key
from pyphi.models.explanation import sia_runner_up_strategy
from pyphi.numerics import GUARD as _GUARD
from pyphi.numerics import REL_TIE_TOL as _REL_TIE_TOL
from pyphi.parallel.fold import Fold

if TYPE_CHECKING:
    from pyphi.formalism.iit4 import _partition_scores as scores


def _float_ties_minimum(value: float, minimum: float) -> bool:
    """Whether ``value`` ties exact ``minimum`` under the relative partition rule."""
    if value == minimum:
        return True
    if minimum == 0.0 or value == 0.0 or (minimum < 0.0) != (value < 0.0):
        return False
    if not (math.isfinite(value) and math.isfinite(minimum)):
        return False
    return value - minimum <= _REL_TIE_TOL * abs(minimum)


_REPLAY_STRATEGIES = frozenset(
    {
        "PHI",
        "NEGATIVE_PHI",
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
    }
)
_EXACT_ONLY_STRATEGIES = frozenset(
    {
        "PURVIEW_SIZE",
        "NEGATIVE_PURVIEW_SIZE",
        "PARTITION_LEX",
    }
)
_BUILTIN_STRATEGIES = _REPLAY_STRATEGIES | _EXACT_ONLY_STRATEGIES | {"NONE"}


def _normalize_strategy(strategy: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(strategy, str):
        return (strategy,)
    return tuple(strategy)


def _is_builtin_strategy(strategy: Sequence[str]) -> bool:
    return all(name in _BUILTIN_STRATEGIES for name in strategy)


def _upper_eq_bound(value: float, eps: float) -> float:
    """Return the largest float that can equal ``value`` at the tolerance ``eps``."""
    if not math.isfinite(value) or eps >= 0.5:
        return math.inf
    if value >= 0.0:
        return max(value + eps, value / (1.0 - eps))
    return value + eps * max(1.0, abs(value))


def _above_tie_band(score: float, best_min: float, eps: float, precision: int) -> bool:
    """Return whether a score exceeds every score that ties with ``best_min``."""
    top = _upper_eq_bound(best_min, eps)
    if not math.isfinite(top):
        return False
    return score > top and not numerics.eq(score, top, precision=precision)


def _record_score(record: _RunnerRecord) -> float:
    return record.score


def _abs_phi_score(candidate: Any) -> float:
    return abs(float(candidate.phi))


@dataclass(frozen=True, slots=True)
class ReplaySpec:
    """What is needed to compute φ exactly for the partitions of one search.

    It is sent to parallel workers in place of the ``Replay`` object that
    :meth:`build` makes from it.

    Attributes
    ----------
    system : System
        The system.
    states : dict[Direction, tuple[int, ...]]
        The specified state in each direction that is evaluated.
    pair : tuple or None
        The mechanism and the purview. None for the partitions of a system.
    selectivity : float or None
        The selectivity that multiplies the logarithm in φ. None for a system.
    """

    system: Any
    states: dict[Any, tuple[int, ...]]
    pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    selectivity: float | None = None

    def build(self) -> scores.Replay:
        """Return the :class:`~pyphi.formalism.iit4._partition_scores.Replay` object."""
        from pyphi.formalism.iit4 import _partition_scores as scores

        return scores.Replay(
            self.system,
            self.states,
            pair=self.pair,
            selectivity=self.selectivity,
        )


@dataclass(frozen=True, slots=True)
class SelectionResult[T]:
    """The outcome of a search.

    Attributes
    ----------
    ties : tuple
        The best candidates. The first is the one to report. If there were no
        candidates, this has the default, if one was given.
    complete : bool
        Whether every candidate was evaluated. False if the search stopped early.
    evaluated : int
        The number of candidates that were evaluated.
    margin : float or None
        How much worse the best other candidate is than the first of ``ties``, in φ
        or in normalized φ. It is 0 if the other is as good or better. None if this
        was not computed, or could not be because the search stopped early or there
        was no other candidate.
    runner_up : RunnerUp or None
        The best partition that does not tie with the first of ``ties``. None if
        there is none, or for the same reasons as for ``margin``.
    phi_ties : tuple
        For the partitions of a system under IIT 3.0, those whose Φ is closest to 0,
        before the configured tie rule selects among them.
    """

    ties: tuple[T, ...]
    complete: bool
    evaluated: int
    margin: float | None = None
    runner_up: RunnerUp | None = None
    phi_ties: tuple[T, ...] = ()


@dataclass(frozen=True, slots=True)
class _RunnerRecord:
    """The values of a partition that may come second, without its whole analysis."""

    score: float
    phi: Any
    normalized_phi: Any
    partition: Any
    index: int = 0


# ---------------------------------------------------------------------------
# O(1) normalized-φ partition margin tracker
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ExactSlot:
    idx: int
    cand: Any
    fval: float
    loss: scores.Loss | None = None
    center: float | None = None


@dataclass(frozen=True, slots=True)
class _MarginSummary:
    all_present: bool
    min_f1: tuple[float, int] | None
    min_f2: tuple[float, int] | None
    first: tuple[int, Any] | None
    second: tuple[int, Any] | None


class _NormalizedMarginTracker:
    """Finds the difference in normalized φ between the best partition and the next.

    It keeps only the two lowest values so far. With ``use_exact``, values that are too
    close for floating-point numbers are compared as fractions. The difference is 0 if
    the next partition ties with the best.
    """

    __slots__ = (
        "_first",
        "_first_ceiling",
        "_min_f1",
        "_min_f2",
        "_relative_tie",
        "_second",
        "_tied_pair",
        "all_present",
        "use_exact",
    )

    def __init__(self, *, use_exact: bool, relative_tie: bool = False) -> None:
        self.use_exact = use_exact
        self._relative_tie = relative_tie
        self.all_present = True
        self._min_f1: tuple[float, int] | None = None
        self._min_f2: tuple[float, int] | None = None
        self._first: _ExactSlot | None = None
        self._first_ceiling: scores.Loss | None = None
        self._second: _ExactSlot | None = None
        self._tied_pair = False

    def _update_raw_top2(self, value: float, idx: int) -> None:
        pair = (value, idx)
        if self._min_f1 is None or pair < self._min_f1:
            self._min_f2 = self._min_f1
            self._min_f1 = pair
        elif self._min_f2 is None or pair < self._min_f2:
            self._min_f2 = pair

    def _slot_loss(
        self, slot: _ExactSlot, replay_fn: Callable[[Any], scores.Loss]
    ) -> scores.Loss:
        if slot.loss is None:
            loss = replay_fn(slot.cand).key("NORMALIZED_PHI")
            slot.loss = loss
            slot.center = loss.value()
        return slot.loss

    def _update_exact(  # noqa: PLR0911
        self,
        idx: int,
        cand: Any,
        x: float,
        get_raw_loss: Callable[[], scores.Loss],
        replay_fn: Callable[[Any], scores.Loss],
    ) -> None:
        first = self._first
        if first is None:
            self._first = _ExactSlot(idx, cand, x)
            self._first_ceiling = None
            return
        if first.idx == idx:
            return
        f1 = first.center if first.center is not None else first.fval
        w1 = 2.0 * _GUARD * max(1.0, abs(f1))
        cand_loss: scores.Loss | None = None
        if x < f1 - w1:
            self._second = first
            self._first = _ExactSlot(idx, cand, x)
            self._first_ceiling = None
            self._tied_pair = False
            return
        if x <= f1 + w1:
            cand_loss = get_raw_loss().key("NORMALIZED_PHI")
            first_loss = self._slot_loss(first, replay_fn)
            cmp1 = cand_loss.compare(first_loss)
            if cmp1 < 0:
                new_ceiling = cand_loss.tie_ceiling()
                self._second = first
                self._first = _ExactSlot(idx, cand, x, cand_loss, cand_loss.value())
                self._first_ceiling = new_ceiling
                self._tied_pair = first_loss.ties_minimum(cand_loss, ceiling=new_ceiling)
                return
            ceiling = self._first_ceiling
            if ceiling is None:
                ceiling = first_loss.tie_ceiling()
                self._first_ceiling = ceiling
            if cmp1 == 0 or cand_loss.ties_minimum(first_loss, ceiling=ceiling):
                if not self._tied_pair:
                    self._second = _ExactSlot(idx, cand, x, cand_loss, cand_loss.value())
                    self._tied_pair = True
                return
        if self._tied_pair:
            return
        second = self._second
        if second is None:
            self._second = _ExactSlot(
                idx,
                cand,
                x,
                cand_loss,
                None if cand_loss is None else cand_loss.value(),
            )
            return
        if second.idx == idx:
            return
        f2 = second.center if second.center is not None else second.fval
        w2 = 2.0 * _GUARD * max(1.0, abs(f2))
        if x > f2 + w2:
            return
        if x < f2 - w2:
            self._second = _ExactSlot(
                idx,
                cand,
                x,
                cand_loss,
                None if cand_loss is None else cand_loss.value(),
            )
            return
        if cand_loss is None:
            cand_loss = get_raw_loss().key("NORMALIZED_PHI")
        second_loss = self._slot_loss(second, replay_fn)
        if cand_loss.compare(second_loss) < 0:
            self._second = _ExactSlot(idx, cand, x, cand_loss, cand_loss.value())

    def add(
        self,
        idx: int,
        cand: Any,
        get_raw_loss: Callable[[], scores.Loss] | None,
        replay_fn: Callable[[Any], scores.Loss] | None,
    ) -> None:
        if not self.all_present:
            return
        nf = cand.normalized_phi
        if nf is None:
            self.all_present = False
            return
        x = float(nf)
        self._update_raw_top2(x, idx)
        if self.use_exact:
            assert get_raw_loss is not None and replay_fn is not None
            self._update_exact(idx, cand, x, get_raw_loss, replay_fn)

    def summary(self) -> _MarginSummary:
        return _MarginSummary(
            all_present=self.all_present,
            min_f1=self._min_f1,
            min_f2=self._min_f2,
            first=None if self._first is None else (self._first.idx, self._first.cand),
            second=(
                None if self._second is None else (self._second.idx, self._second.cand)
            ),
        )

    def merge(
        self,
        other: _MarginSummary,
        replay_fn: Callable[[Any], scores.Loss] | None,
    ) -> None:
        if not other.all_present:
            self.all_present = False
            return
        if not self.all_present:
            return
        for pair in (other.min_f1, other.min_f2):
            if pair is not None:
                self._update_raw_top2(pair[0], pair[1])
        if self.use_exact:
            assert replay_fn is not None
            for slot in (other.first, other.second):
                if slot is not None:
                    idx, cand = slot
                    nf = cand.normalized_phi
                    if nf is not None:
                        self._update_exact(
                            idx,
                            cand,
                            float(nf),
                            lambda c=cand: replay_fn(c),
                            replay_fn,
                        )

    def compute(
        self, winner_idx: int, winner: Any, replay: scores.Replay | None
    ) -> float | None:
        if (
            not self.all_present
            or self._min_f1 is None
            or self._min_f2 is None
            or winner.normalized_phi is None
        ):
            return None
        w = float(winner.normalized_phi)
        other_f = self._min_f2[0] if self._min_f1[1] == winner_idx else self._min_f1[0]
        if replay is None:
            return (
                0.0
                if (
                    self._relative_tie
                    and (
                        # numerics: exact — reported margin, not a selection.
                        other_f <= w or _float_ties_minimum(other_f, w)
                    )
                )
                # numerics: exact — reported margin, not a selection.
                else max(0.0, other_f - w)
            )
        # numerics: exact — Replay guard screen, not a tolerant selection.
        guard = _GUARD * max(1.0, abs(w))
        if self._tied_pair or other_f < w - guard:  # numerics: exact — below guard band.
            return 0.0
        if other_f > w + guard:  # numerics: exact — outside Replay guard band.
            return other_f - w
        rival = (
            self._first
            if (self._first is not None and self._first.idx != winner_idx)
            else self._second
        )
        if rival is None:
            return None
        winner_loss = replay(winner.partition).key("NORMALIZED_PHI")
        rival_loss = replay(rival.cand.partition).key("NORMALIZED_PHI")
        return (
            0.0
            if (
                rival_loss.compare(winner_loss) <= 0
                or rival_loss.ties_minimum(winner_loss)
            )
            else rival_loss.difference(winner_loss)
        )


# ---------------------------------------------------------------------------
# O(1) max-φ purview margin tracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _MaxPhiSummary:
    max1: tuple[float, int] | None
    max2: tuple[float, int] | None


class _MaxPhiMarginTracker:
    """Finds the difference in φ between the best purview and the next."""

    __slots__ = ("_max1", "_max2")

    def __init__(self) -> None:
        self._max1: tuple[float, int] | None = None
        self._max2: tuple[float, int] | None = None

    def add(self, idx: int, phi_val: float) -> None:
        pair = (phi_val, idx)
        if self._max1 is None or pair > self._max1:
            self._max2 = self._max1
            self._max1 = pair
        elif self._max2 is None or pair > self._max2:
            self._max2 = pair

    def summary(self) -> _MaxPhiSummary:
        return _MaxPhiSummary(self._max1, self._max2)

    def merge(self, other: _MaxPhiSummary) -> None:
        for pair in (other.max1, other.max2):
            if pair is not None:
                self.add(pair[1], pair[0])

    def compute(self, winner_idx: int, winner_phi: float) -> float | None:
        if self._max1 is None or self._max2 is None:
            return None
        rival = self._max2[0] if self._max1[1] == winner_idx else self._max1[0]
        return max(0.0, winner_phi - rival)


# ---------------------------------------------------------------------------
# Bounded runner-up trackers (exact Replay and tolerant numerics.eq)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ExactRunnerSlot:
    record: _RunnerRecord
    lex: bytes | None = None
    loss: scores.Loss | None = None
    center: float | None = None

    def lex_key(self) -> bytes:
        key = self.lex
        if key is None:
            key = cast("bytes", self.record.partition.lex_key())
            self.lex = key
        return key


class _ExactRunnerUpTracker:
    """Finds the partition that comes second under IIT 4.0, with exact comparisons."""

    __slots__ = (
        "_min1",
        "_min1_band",
        "_min1_ceiling",
        "_min2",
        "_min2_band",
        "_min2_ceiling",
        "_name",
        "_nonnegative",
    )

    def __init__(self, name: str) -> None:
        self._name = name
        self._nonnegative = name in ("NORMALIZED_PHI", "PHI")
        self._min1: _ExactRunnerSlot | None = None
        self._min1_band: list[_ExactRunnerSlot] = []
        self._min1_ceiling: scores.Loss | None = None
        self._min2: _ExactRunnerSlot | None = None
        self._min2_band: list[_ExactRunnerSlot] = []
        self._min2_ceiling: scores.Loss | None = None

    def _slot_loss(
        self, slot: _ExactRunnerSlot, replay_fn: Callable[[Any], scores.Loss]
    ) -> scores.Loss:
        if slot.loss is None:
            loss = replay_fn(slot.record).key(self._name)
            slot.loss = loss
            slot.center = loss.value()
        return slot.loss

    def _dedup_insert(
        self,
        band: list[_ExactRunnerSlot],
        slot: _ExactRunnerSlot,
        loss: scores.Loss,
        replay_fn: Callable[[Any], scores.Loss],
    ) -> None:
        for i, existing in enumerate(band):
            if self._slot_loss(existing, replay_fn).compare(loss) == 0:
                if slot.lex_key() < existing.lex_key():
                    band[i] = slot
                return
        band.append(slot)

    def _offer_second(
        self,
        slot: _ExactRunnerSlot,
        replay_fn: Callable[[Any], scores.Loss],
        *,
        selectivity_floor: Fraction | None = None,
    ) -> None:
        x = slot.record.score
        min2 = self._min2
        if min2 is None:
            self._min2 = slot
            self._min2_band = [slot]
            self._min2_ceiling = None if slot.loss is None else slot.loss.tie_ceiling()
            return
        f2 = min2.center if min2.center is not None else min2.record.score
        w2 = 2.0 * _GUARD * max(1.0, abs(f2))
        if x > f2 + w2:
            return
        if x < f2 - w2:
            self._min2 = slot
            self._min2_band = [slot]
            self._min2_ceiling = None if slot.loss is None else slot.loss.tie_ceiling()
            return
        cand_loss = self._slot_loss(slot, replay_fn)
        l2 = self._slot_loss(min2, replay_fn)
        c2 = self._min2_ceiling
        if c2 is None:
            c2 = l2.tie_ceiling()
            self._min2_ceiling = c2
        cmp2 = cand_loss.compare(l2)
        if cmp2 < 0:
            new_c2 = cand_loss.tie_ceiling()
            if not l2.ties_minimum(
                cand_loss, ceiling=new_c2, selectivity_floor=selectivity_floor
            ):
                self._min2 = slot
                self._min2_band = [slot]
                self._min2_ceiling = new_c2
            else:
                kept = [
                    s
                    for s in self._min2_band
                    if self._slot_loss(s, replay_fn).ties_minimum(
                        cand_loss,
                        ceiling=new_c2,
                        selectivity_floor=selectivity_floor,
                    )
                ]
                kept.append(slot)
                self._min2 = slot
                self._min2_band = kept
                self._min2_ceiling = new_c2
        elif cmp2 == 0:
            if slot.lex_key() < min2.lex_key():
                self._min2 = slot
                self._min2_band = [slot if s is min2 else s for s in self._min2_band]
        elif cand_loss.ties_minimum(l2, ceiling=c2, selectivity_floor=selectivity_floor):
            self._dedup_insert(self._min2_band, slot, cand_loss, replay_fn)

    def add(
        self,
        record: _RunnerRecord,
        get_raw_loss: Callable[[], scores.Loss],
        replay_fn: Callable[[Any], scores.Loss],
        *,
        selectivity_floor: Fraction | None = None,
    ) -> None:
        x = record.score
        min1 = self._min1
        if min1 is None:
            self._min1 = _ExactRunnerSlot(record)
            return

        f1 = min1.center if min1.center is not None else min1.record.score
        w1 = 2.0 * _GUARD * max(1.0, abs(f1))
        cand_loss: scores.Loss | None = None
        if x < f1 - w1:
            evicted = [min1, *self._min1_band]
            self._min1 = _ExactRunnerSlot(record)
            self._min1_band = []
            self._min1_ceiling = None
            for s in evicted:
                self._offer_second(s, replay_fn, selectivity_floor=selectivity_floor)
            return
        if x <= f1 + w1:
            cand_loss = get_raw_loss().key(self._name)
            l1 = self._slot_loss(min1, replay_fn)
            c1 = self._min1_ceiling
            if c1 is None:
                c1 = l1.tie_ceiling()
                self._min1_ceiling = c1
            cmp1 = cand_loss.compare(l1)
            if cmp1 < 0:
                evicted = [min1, *self._min1_band]
                new_c1 = cand_loss.tie_ceiling()
                self._min1 = _ExactRunnerSlot(record, None, cand_loss, cand_loss.value())
                self._min1_ceiling = new_c1
                self._min1_band = []
                locked_zero = self._nonnegative and (
                    not cand_loss.selectivity or cand_loss.ratio == 1
                )
                for s in evicted:
                    sl = self._slot_loss(s, replay_fn)
                    if sl.ties_minimum(
                        cand_loss,
                        ceiling=new_c1,
                        selectivity_floor=selectivity_floor,
                    ):
                        if not locked_zero:
                            self._dedup_insert(self._min1_band, s, sl, replay_fn)
                    else:
                        self._offer_second(
                            s, replay_fn, selectivity_floor=selectivity_floor
                        )
                return
            if cmp1 == 0:
                cand_lex = record.partition.lex_key()
                if cand_lex < min1.lex_key():
                    self._min1 = _ExactRunnerSlot(
                        record, cand_lex, cand_loss, cand_loss.value()
                    )
                return
            if cand_loss.ties_minimum(
                l1, ceiling=c1, selectivity_floor=selectivity_floor
            ):
                locked_zero = self._nonnegative and (not l1.selectivity or l1.ratio == 1)
                if not locked_zero:
                    self._dedup_insert(
                        self._min1_band,
                        _ExactRunnerSlot(record, None, cand_loss, cand_loss.value()),
                        cand_loss,
                        replay_fn,
                    )
                return

        # Strictly greater than min1's relative tie band.
        slot = _ExactRunnerSlot(
            record,
            None,
            cand_loss,
            None if cand_loss is None else cand_loss.value(),
        )
        self._offer_second(slot, replay_fn, selectivity_floor=selectivity_floor)

    def summary(self) -> tuple[_RunnerRecord, ...]:
        out: list[_RunnerRecord] = []
        if self._min1 is not None:
            out.append(self._min1.record)
        out.extend(s.record for s in self._min1_band)
        out.extend(s.record for s in self._min2_band)
        return tuple(out)

    def merge(
        self,
        records: tuple[_RunnerRecord, ...],
        replay_fn: Callable[[Any], scores.Loss],
        *,
        selectivity_floor: Fraction | None = None,
    ) -> None:
        for rec in records:
            self.add(
                rec,
                lambda r=rec: replay_fn(r),
                replay_fn,
                selectivity_floor=selectivity_floor,
            )

    def compute(
        self,
        winner: Any,
        winner_score: float,
        replay: scores.Replay,
        *,
        normalized: bool,
    ) -> RunnerUp | None:
        def _replay_rec(rec: _RunnerRecord) -> scores.Loss:
            return replay(rec.partition)

        # Tighten any widened multi-direction selectivity floor back to exact
        # per-minimum selectivity before choosing the lexical runner-up.
        if self._min1 is not None and self._min1_band:
            l1 = self._slot_loss(self._min1, _replay_rec)
            c1 = l1.tie_ceiling()
            for slot in self._min1_band:
                sl = self._slot_loss(slot, _replay_rec)
                if not sl.ties_minimum(l1, ceiling=c1):
                    self._offer_second(slot, _replay_rec)
        if not self._min2_band:
            return None
        assert self._min2 is not None
        l2 = self._slot_loss(self._min2, _replay_rec)
        c2 = l2.tie_ceiling()
        eligible = [
            s
            for s in self._min2_band
            if self._slot_loss(s, _replay_rec).ties_minimum(l2, ceiling=c2)
        ]
        rival = min(eligible, key=lambda s: s.lex_key()).record
        return RunnerUp(
            partition=rival.partition,
            phi=rival.phi,
            normalized_phi=rival.normalized_phi if normalized else None,
            gap=replay.gap(winner, rival, self._name, winner_score, rival.score),
        )


@dataclass(frozen=True, slots=True)
class _TolerantRunnerSummary:
    best_min: float | None
    v_clear: float
    records: tuple[_RunnerRecord, ...]


class _TolerantRunnerUpTracker:
    """Finds the partition that comes second, comparing at the numerical precision.

    It is used for IIT 3.0, and for IIT 4.0 with measures that have no exact
    comparison.
    """

    __slots__ = ("_best_min", "_eps", "_pool", "_precision", "_v_clear")

    def __init__(self, precision: int) -> None:
        self._precision = precision
        self._eps = numerics.tolerance(precision)
        self._best_min: float | None = None
        self._v_clear = math.inf
        self._pool: dict[float, _RunnerRecord] = {}

    def _prune(self) -> None:
        vc = self._v_clear
        if not math.isfinite(vc):
            return
        prec = self._precision
        self._pool = {
            s: rec
            for s, rec in self._pool.items()
            if s <= vc or numerics.eq(s, vc, precision=prec)
        }

    def update_min(self, value: float) -> None:
        if self._best_min is None or value < self._best_min:
            self._best_min = value
            changed = False
            for s in self._pool:
                if s < self._v_clear and _above_tie_band(
                    s, value, self._eps, self._precision
                ):
                    self._v_clear = s
                    changed = True
            if changed:
                self._prune()

    def offer(self, record: _RunnerRecord) -> None:
        s = record.score
        vc = self._v_clear
        if (
            math.isfinite(vc)
            and s > vc
            and not numerics.eq(s, vc, precision=self._precision)
        ):
            return
        if (
            self._best_min is not None
            and s < vc
            and _above_tie_band(s, self._best_min, self._eps, self._precision)
        ):
            self._v_clear = s
            self._prune()
        existing = self._pool.get(s)
        if existing is None or (
            record.partition.lex_key(),
            record.index,
        ) < (existing.partition.lex_key(), existing.index):
            self._pool[s] = record

    def summary(self) -> _TolerantRunnerSummary:
        return _TolerantRunnerSummary(
            best_min=self._best_min,
            v_clear=self._v_clear,
            records=tuple(self._pool.values()),
        )

    def merge(self, other: _TolerantRunnerSummary) -> None:
        if other.best_min is not None:
            self.update_min(other.best_min)
        if other.v_clear < self._v_clear:
            self._v_clear = other.v_clear
            self._prune()
        for rec in other.records:
            self.offer(rec)

    def compute(
        self,
        winner_score: float,
        min_band_records: Sequence[_RunnerRecord],
        *,
        normalized: bool,
    ) -> RunnerUp | None:
        candidates = sorted(
            (*min_band_records, *self._pool.values()), key=lambda rec: rec.index
        )
        if not candidates:
            return None
        return runner_up_from_candidates(
            candidates,
            winner_score,
            key=_record_score,
            normalized=normalized,
        )


# ---------------------------------------------------------------------------
# Exact lexicographic streaming accumulator (IIT 4.0 partitions & SIAs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ExactSelectionSummary[T]:
    winners: tuple[tuple[int, T], ...]
    margin: _MarginSummary | None
    runner_up: Any


def _partition_lex_getter(lex_key: Callable[[Any], Any]) -> Callable[[Any], Any]:
    def _get(obj: Any) -> Any:
        return lex_key(obj.partition)

    return _get


class _ExactSelectionAccumulator[T]:
    """The best candidates so far, by exact comparison.

    See :class:`ExactSelectionFold`.
    """

    __slots__ = (
        "_band",
        "_best_ceiling",
        "_best_center",
        "_best_entry",
        "_best_loss",
        "_default",
        "_effective",
        "_has_replay",
        "_key_fns",
        "_lex_key",
        "_lex_tie_break",
        "_margin",
        "_max_sel",
        "_max_sel_known",
        "_primary_name",
        "_primary_numeric",
        "_primary_uses_replay",
        "_replay",
        "_replay_spec",
        "_runner_aligned",
        "_runner_key_fn",
        "_runner_name",
        "_runner_normalized",
        "_runner_records",
        "_runner_tracker",
        "_sec_best_ceiling",
        "_sec_best_center",
        "_sec_best_fval",
        "_sec_best_item",
        "_sec_best_loss",
        "_sec_signed_on_zero",
        "_strategy",
        "_track_runner_up",
        "_zero_lex_entries",
        "_zero_lex_min",
    )

    def __init__(
        self,
        strategy: tuple[str, ...],
        *,
        replay: scores.Replay | None,
        replay_spec: ReplaySpec | None,
        default: Any,
        track_margin: bool,
        track_runner_up: bool,
        lex_key: Callable[[Any], Any] | None = None,
    ) -> None:
        self._strategy = strategy
        self._effective = tuple(name for name in strategy if name != "NONE")
        self._lex_key = lex_key
        lex_getter = _partition_lex_getter(lex_key) if lex_key is not None else None
        self._key_fns: tuple[Callable[[Any], Any], ...] = tuple(
            lex_getter
            if (name == "PARTITION_LEX" and lex_getter is not None)
            else resolve_ties.phi_object_tie_resolution_strategies[name]
            for name in self._effective
        )
        self._replay = replay
        self._replay_spec = replay_spec
        has_replay = replay is not None or replay_spec is not None
        self._has_replay = has_replay
        self._primary_name: str | None = self._effective[0] if self._effective else None
        self._primary_numeric = self._primary_name in _REPLAY_STRATEGIES
        self._primary_uses_replay = has_replay and self._primary_numeric
        self._lex_tie_break = (
            bool(self._effective)
            and self._effective[-1] == "PARTITION_LEX"
            and all(name in _REPLAY_STRATEGIES for name in self._effective[:-1])
        )
        # Once a nonnegative primary (NORMALIZED_PHI/PHI) hits exact 0.0, it can
        # never decrease; if level 1 is SIGNED_NORMALIZED_PHI, prune against it
        # incrementally to keep memory O(|tie set|) on reducible full sweeps.
        self._sec_signed_on_zero = (
            self._primary_name in ("NORMALIZED_PHI", "PHI")
            and len(self._effective) >= 2
            and self._effective[1] == "SIGNED_NORMALIZED_PHI"
        )
        self._default = default
        self._best_entry: tuple[int, Any, T] | None = None
        self._best_loss: scores.Loss | None = None
        self._best_center: float | None = None
        self._best_ceiling: scores.Loss | None = None
        self._band: list[tuple[int, Any, T, scores.Loss | None]] = []
        self._sec_best_fval: float | None = None
        self._sec_best_item: T | None = None
        self._sec_best_loss: scores.Loss | None = None
        self._sec_best_center: float | None = None
        self._sec_best_ceiling: scores.Loss | None = None
        self._zero_lex_min: Any = None
        self._zero_lex_entries: list[tuple[int, Any, T, scores.Loss | None]] = []
        self._max_sel_known = False
        self._max_sel: Fraction | None = None
        self._margin = (
            _NormalizedMarginTracker(use_exact=has_replay, relative_tie=True)
            if track_margin
            else None
        )

        self._track_runner_up = track_runner_up
        self._runner_name = sia_runner_up_strategy(strategy) if track_runner_up else ""
        if track_runner_up:
            key_fn, is_norm = sia_runner_up_key(strategy)
            self._runner_key_fn: Callable[[Any], Any] | None = key_fn
            self._runner_normalized = is_norm
            self._runner_aligned = bool(self._effective) and (
                self._effective[0] == self._runner_name
                or (
                    self._effective[0] == "SIGNED_NORMALIZED_PHI"
                    and self._runner_name == "NORMALIZED_PHI"
                )
            )
            if has_replay and self._runner_aligned:
                self._runner_tracker: Any = _ExactRunnerUpTracker(self._runner_name)
                self._runner_records: list[_RunnerRecord] | None = None
            elif not has_replay and self._runner_aligned:
                self._runner_tracker = _TolerantRunnerUpTracker(
                    int(config.numerics.precision)
                )
                self._runner_records = None
            else:
                self._runner_tracker = None
                self._runner_records = []
        else:
            self._runner_key_fn = None
            self._runner_normalized = False
            self._runner_aligned = False
            self._runner_tracker = None
            self._runner_records = None

    def _get_replay(self) -> scores.Replay:
        if self._replay is None:
            assert self._replay_spec is not None
            self._replay = self._replay_spec.build()
        return self._replay

    def _replay_cand(self, cand: Any) -> scores.Loss:
        return self._get_replay()(cand.partition)

    def _selectivity_floor(self) -> Fraction | None:
        if not self._max_sel_known:
            laws = self._get_replay().laws
            self._max_sel = (
                max(law.selectivity for law in laws) if len(laws) > 1 else None
            )
            self._max_sel_known = True
        return self._max_sel

    def _ensure_best_loss(self) -> scores.Loss:
        loss = self._best_loss
        if loss is None:
            assert self._best_entry is not None and self._primary_name is not None
            loss = self._replay_cand(self._best_entry[2]).key(self._primary_name)
            self._best_loss = loss
            self._best_center = loss.value()
            self._best_ceiling = loss.tie_ceiling()
        return loss

    def _reset_secondary(self) -> None:
        self._sec_best_fval = None
        self._sec_best_item = None
        self._sec_best_loss = None
        self._sec_best_center = None
        self._sec_best_ceiling = None
        self._zero_lex_min = None
        self._zero_lex_entries = []

    def _clear_zero_lex(self) -> None:
        self._zero_lex_min = None
        self._zero_lex_entries = []

    def _is_exact_zero_all(self, item: T, raw_loss: scores.Loss | None) -> bool:
        if self._has_replay:
            if raw_loss is None:
                return False
            return (
                not raw_loss.selectivity
                or raw_loss.ratio.numerator == raw_loss.ratio.denominator
            )
        for fn in self._key_fns[:-1]:
            kv = fn(item)
            if not isinstance(kv, Real) or float(kv) != 0.0:
                return False
        return True

    def _append_to_band(
        self,
        idx: int,
        val: Any,
        item: T,
        p_loss: scores.Loss | None,
        raw_loss: scores.Loss | None,
    ) -> None:
        # When PARTITION_LEX ends a pure-numeric cascade, all exact-zero
        # candidates have identical numeric keys (0.0); retain only those
        # attaining the smallest lex key so reducible sweeps stay O(1).
        if self._lex_tie_break and self._is_exact_zero_all(item, raw_loss):
            part = cast(Any, item).partition
            cand_lex = (
                self._lex_key(part)
                if self._lex_key is not None
                else cast(bytes, part.lex_key())
            )
            if self._zero_lex_min is None or cand_lex < self._zero_lex_min:
                self._zero_lex_min = cand_lex
                self._zero_lex_entries = [(idx, val, item, p_loss)]
            elif cand_lex == self._zero_lex_min:
                self._zero_lex_entries.append((idx, val, item, p_loss))
            return
        self._band.append((idx, val, item, p_loss))

    def _admit_zero_secondary(
        self,
        idx: int,
        val: Any,
        item: T,
        p_loss: scores.Loss | None,
        get_cand_loss: Callable[[], scores.Loss],
    ) -> None:
        """Prune level-1 SIGNED_NORMALIZED_PHI once nonnegative primary is 0."""
        sval = self._key_fns[1](item)
        if not isinstance(sval, Real):
            self._append_to_band(idx, val, item, p_loss, None)
            return
        sv = float(sval)
        if self._sec_best_fval is None:
            self._sec_best_fval = sv
            self._sec_best_item = item
            self._append_to_band(
                idx, val, item, p_loss, get_cand_loss() if self._has_replay else None
            )
            return
        if self._has_replay:
            sbv = (
                self._sec_best_fval
                if self._sec_best_center is None
                else self._sec_best_center
            )
            sw = 2.0 * _GUARD * max(1.0, abs(sbv))
            if sv > sbv + sw:
                return
            if sv < sbv - sw:
                self._band = []
                self._clear_zero_lex()
                self._sec_best_fval = sv
                self._sec_best_item = item
                self._sec_best_loss = None
                self._sec_best_center = None
                self._sec_best_ceiling = None
                self._append_to_band(idx, val, item, p_loss, None)
                return
            cand_raw = get_cand_loss()
            c_sec = cand_raw.key("SIGNED_NORMALIZED_PHI")
            b_sec = self._sec_best_loss
            if b_sec is None:
                assert self._sec_best_item is not None
                b_sec = self._replay_cand(self._sec_best_item).key(
                    "SIGNED_NORMALIZED_PHI"
                )
                self._sec_best_loss = b_sec
                self._sec_best_center = b_sec.value()
                self._sec_best_ceiling = b_sec.tie_ceiling()
            cmp_s = c_sec.compare(b_sec)
            sel_floor = self._selectivity_floor()
            if cmp_s < 0:
                new_sc = c_sec.tie_ceiling()
                if not b_sec.ties_minimum(
                    c_sec, ceiling=new_sc, selectivity_floor=sel_floor
                ):
                    self._band = []
                else:
                    self._band = [
                        e
                        for e in self._band
                        if self._replay_cand(e[2])
                        .key("SIGNED_NORMALIZED_PHI")
                        .ties_minimum(c_sec, ceiling=new_sc, selectivity_floor=sel_floor)
                    ]
                self._clear_zero_lex()
                self._sec_best_fval = sv
                self._sec_best_item = item
                self._sec_best_loss = c_sec
                self._sec_best_center = c_sec.value()
                self._sec_best_ceiling = new_sc
                self._append_to_band(idx, val, item, p_loss, cand_raw)
                return
            sc = self._sec_best_ceiling
            if sc is None:
                sc = b_sec.tie_ceiling()
                self._sec_best_ceiling = sc
            if c_sec.ties_minimum(b_sec, ceiling=sc, selectivity_floor=sel_floor):
                self._append_to_band(idx, val, item, p_loss, cand_raw)
            return

        sbv = self._sec_best_fval
        if sv < sbv:
            if not _float_ties_minimum(sbv, sv):
                self._band = []
            else:
                self._band = [
                    e
                    for e in self._band
                    if _float_ties_minimum(float(self._key_fns[1](e[2])), sv)
                ]
            self._clear_zero_lex()
            self._sec_best_fval = sv
            self._sec_best_item = item
            self._append_to_band(idx, val, item, p_loss, None)
        elif _float_ties_minimum(sv, sbv):
            self._append_to_band(idx, val, item, p_loss, None)

    def _migrate_band_to_zero_secondary(
        self, get_cand_loss: Callable[[], scores.Loss] | None
    ) -> None:
        if self._sec_best_fval is not None or (
            not self._band and not self._zero_lex_entries
        ):
            return
        prev_band = [*self._band, *self._zero_lex_entries]
        self._band = []
        self._reset_secondary()
        for pi, pv, pitem, pl in prev_band:
            loss_fn = (
                (lambda c=pitem: self._replay_cand(c))
                if self._has_replay
                else (get_cand_loss or (lambda c=pitem: self._replay_cand(c)))
            )
            self._admit_zero_secondary(pi, pv, pitem, pl, loss_fn)

    def _update_winners_replay(
        self,
        idx: int,
        v: float,
        item: T,
        get_cand_loss: Callable[[], scores.Loss],
    ) -> None:
        assert self._primary_name is not None and self._best_entry is not None
        bv = (
            float(self._best_entry[1])
            if self._best_center is None
            else self._best_center
        )
        window = 2.0 * _GUARD * max(1.0, abs(bv))
        if v > bv + window:
            return
        if v < bv - window:
            self._best_entry = (idx, v, item)
            self._best_loss = None
            self._best_center = None
            self._best_ceiling = None
            self._band = [(idx, v, item, None)]
            self._reset_secondary()
            return
        cand_raw = get_cand_loss()
        c_loss = cand_raw.key(self._primary_name)
        b_loss = self._ensure_best_loss()
        sel_floor = self._selectivity_floor()
        if c_loss.compare(b_loss) < 0:
            new_c = c_loss.tie_ceiling()
            if not b_loss.ties_minimum(
                c_loss, ceiling=new_c, selectivity_floor=sel_floor
            ):
                self._band = []
                self._reset_secondary()
            else:
                kept: list[tuple[int, Any, T, scores.Loss | None]] = []
                for e in self._band:
                    el = (
                        e[3]
                        if e[3] is not None
                        else self._replay_cand(e[2]).key(self._primary_name)
                    )
                    if el.ties_minimum(
                        c_loss, ceiling=new_c, selectivity_floor=sel_floor
                    ):
                        kept.append((e[0], e[1], e[2], el))
                self._band = kept
                self._clear_zero_lex()
            self._best_entry = (idx, v, item)
            self._best_loss = c_loss
            self._best_center = c_loss.value()
            self._best_ceiling = new_c
            if self._sec_signed_on_zero and (
                not c_loss.selectivity or c_loss.ratio == 1
            ):
                self._admit_zero_secondary(idx, v, item, c_loss, get_cand_loss)
            else:
                self._append_to_band(idx, v, item, c_loss, cand_raw)
            return
        ceiling = self._best_ceiling
        if ceiling is None:
            ceiling = b_loss.tie_ceiling()
            self._best_ceiling = ceiling
        if c_loss.ties_minimum(b_loss, ceiling=ceiling, selectivity_floor=sel_floor):
            if self._sec_signed_on_zero and (
                not b_loss.selectivity or b_loss.ratio == 1
            ):
                self._migrate_band_to_zero_secondary(None)
                self._admit_zero_secondary(idx, v, item, c_loss, get_cand_loss)
            else:
                self._append_to_band(idx, v, item, c_loss, cand_raw)

    def _update_winners_float(
        self,
        idx: int,
        v: float,
        item: T,
        get_cand_loss: Callable[[], scores.Loss],
    ) -> None:
        assert self._best_entry is not None
        bv = float(self._best_entry[1])
        if v < bv:
            if not _float_ties_minimum(bv, v):
                self._band = []
                self._reset_secondary()
            else:
                self._band = [
                    e for e in self._band if _float_ties_minimum(float(e[1]), v)
                ]
                self._clear_zero_lex()
            self._best_entry = (idx, v, item)
            if self._sec_signed_on_zero and v == 0.0:
                self._admit_zero_secondary(idx, v, item, None, get_cand_loss)
            else:
                self._append_to_band(idx, v, item, None, None)
        elif _float_ties_minimum(v, bv):
            if self._sec_signed_on_zero and bv == 0.0:
                self._migrate_band_to_zero_secondary(get_cand_loss)
                self._admit_zero_secondary(idx, v, item, None, get_cand_loss)
            else:
                self._append_to_band(idx, v, item, None, None)

    def _update_winners(
        self,
        idx: int,
        item: T,
        get_cand_loss: Callable[[], scores.Loss],
    ) -> None:
        if not self._effective:
            self._band.append((idx, None, item, None))
            return

        val: Any = self._key_fns[0](item)
        if self._best_entry is None:
            self._best_entry = (idx, val, item)
            if self._primary_uses_replay:
                self._band.append((idx, val, item, None))
            elif (
                self._sec_signed_on_zero and isinstance(val, Real) and float(val) == 0.0
            ):
                self._admit_zero_secondary(idx, val, item, None, get_cand_loss)
            else:
                self._append_to_band(idx, val, item, None, None)
            return

        if (
            not self._primary_numeric
            or not isinstance(val, Real)
            or not isinstance(self._best_entry[1], Real)
        ):
            best_val = self._best_entry[1]
            if val < best_val:
                self._best_entry = (idx, val, item)
                self._band = [(idx, val, item, None)]
            elif val == best_val:
                self._band.append((idx, val, item, None))
            return

        v = float(val)
        if self._primary_uses_replay:
            self._update_winners_replay(idx, v, item, get_cand_loss)
        else:
            self._update_winners_float(idx, v, item, get_cand_loss)

    def add(self, item: T, index: int) -> None:
        cand_raw_cache: list[scores.Loss] = []

        def get_cand_loss() -> scores.Loss:
            if not cand_raw_cache:
                cand_raw_cache.append(self._replay_cand(item))
            return cand_raw_cache[0]

        self._update_winners(index, item, get_cand_loss)

        if self._margin is not None:
            self._margin.add(
                index,
                item,
                get_cand_loss if self._margin.use_exact else None,
                self._replay_cand if self._margin.use_exact else None,
            )

        if self._track_runner_up:
            assert self._runner_key_fn is not None
            item_any: Any = item
            rec = _RunnerRecord(
                score=float(self._runner_key_fn(item)),
                phi=item_any.phi,
                normalized_phi=getattr(item_any, "normalized_phi", None),
                partition=item_any.partition,
                index=index,
            )
            if isinstance(self._runner_tracker, _ExactRunnerUpTracker):
                self._runner_tracker.add(
                    rec,
                    get_cand_loss,
                    self._replay_cand,
                    selectivity_floor=self._selectivity_floor(),
                )
            elif isinstance(self._runner_tracker, _TolerantRunnerUpTracker):
                self._runner_tracker.update_min(rec.score)
                self._runner_tracker.offer(rec)
            else:
                assert self._runner_records is not None
                self._runner_records.append(rec)

    def _all_entries(self) -> list[tuple[int, Any, T, scores.Loss | None]]:
        if not self._zero_lex_entries:
            return self._band
        if not self._band:
            return self._zero_lex_entries
        return [*self._band, *self._zero_lex_entries]

    def indexed_survivors(self) -> list[tuple[int, T]]:
        return [(idx, item) for idx, _, item, _ in self._all_entries()]

    def summary(self) -> _ExactSelectionSummary[T]:
        runner_summary: Any = None
        if self._runner_tracker is not None:
            runner_summary = self._runner_tracker.summary()
        elif self._runner_records is not None:
            runner_summary = tuple(self._runner_records)
        return _ExactSelectionSummary(
            winners=tuple((idx, item) for idx, _, item, _ in self._all_entries()),
            margin=None if self._margin is None else self._margin.summary(),
            runner_up=runner_summary,
        )

    def merge(self, summary: _ExactSelectionSummary[T]) -> None:
        for idx, item in summary.winners:
            cand_raw_cache: list[scores.Loss] = []

            def get_cand_loss(
                c: Any = item, cache: list[scores.Loss] = cand_raw_cache
            ) -> scores.Loss:
                if not cache:
                    cache.append(self._replay_cand(c))
                return cache[0]

            self._update_winners(idx, item, get_cand_loss)

        if self._margin is not None and summary.margin is not None:
            self._margin.merge(
                summary.margin,
                self._replay_cand if self._margin.use_exact else None,
            )

        if self._track_runner_up and summary.runner_up is not None:
            if isinstance(self._runner_tracker, _ExactRunnerUpTracker):
                self._runner_tracker.merge(
                    summary.runner_up,
                    self._replay_cand,
                    selectivity_floor=self._selectivity_floor(),
                )
            elif isinstance(self._runner_tracker, _TolerantRunnerUpTracker):
                self._runner_tracker.merge(summary.runner_up)
            elif self._runner_records is not None:
                self._runner_records.extend(summary.runner_up)

    def finish(self, *, complete: bool, evaluated: int) -> SelectionResult[T]:
        all_entries = self._all_entries()
        if not all_entries:
            ties: tuple[T, ...] = (self._default,) if self._default is not None else ()
            return SelectionResult(ties=ties, complete=complete, evaluated=evaluated)

        entries = sorted(all_entries, key=lambda e: e[0])
        candidates = [item for _, _, item, _ in entries]
        index_of = {id(item): idx for idx, _, item, _ in entries}
        replay = (
            self._get_replay()
            if (self._replay is not None or self._replay_spec is not None)
            else None
        )
        strategy_arg: str | list[str] = (
            "NONE" if self._strategy == ("NONE",) else list(self._strategy)
        )
        ties = tuple(
            resolve_ties.one_if_reducible(
                resolve_ties.resolve(
                    candidates,
                    strategy_arg,
                    operation=min,
                    default=self._default,
                    exact_partition=True,
                    partition_replay=replay,
                    lex_key=self._lex_key,
                )
            )
        )
        if not ties:
            return SelectionResult(ties=(), complete=complete, evaluated=evaluated)
        winner = ties[0]
        winner_idx = index_of[id(winner)]

        margin: float | None = None
        if complete and evaluated >= 2 and self._margin is not None:
            margin = self._margin.compute(winner_idx, winner, replay)

        runner_up: RunnerUp | None = None
        if complete and self._track_runner_up:
            assert self._runner_key_fn is not None
            winner_score = float(self._runner_key_fn(winner))
            if isinstance(self._runner_tracker, _ExactRunnerUpTracker):
                assert replay is not None
                runner_up = self._runner_tracker.compute(
                    winner,
                    winner_score,
                    replay,
                    normalized=self._runner_normalized,
                )
            elif isinstance(self._runner_tracker, _TolerantRunnerUpTracker):
                runner_up = self._runner_tracker.compute(
                    winner_score, (), normalized=self._runner_normalized
                )
            elif self._runner_records is not None:
                if replay is not None:
                    from pyphi.formalism.iit4 import _partition_scores as scores

                    runner_up = scores.runner_up(
                        winner, self._runner_records, self._strategy, replay
                    )
                else:
                    runner_up = runner_up_from_candidates(
                        self._runner_records,
                        winner_score,
                        key=_record_score,
                        normalized=self._runner_normalized,
                    )

        return SelectionResult(
            ties=ties,
            complete=complete,
            evaluated=evaluated,
            margin=margin,
            runner_up=runner_up,
        )


class ExactSelectionFold[T](Fold[T, _ExactSelectionSummary[T], SelectionResult[T]]):
    """Selects the minimum partition of a mechanism or a system, comparing exactly.

    It is used under IIT 4.0.

    Parameters
    ----------
    strategy : str or Sequence[str]
        The tie-resolution setting. Each name after the first decides among the
        candidates that tie on the ones before it.
    replay : Replay, optional
        Computes φ exactly where values are close. If neither this nor
        ``replay_spec`` is given, floating-point values are compared as they are.
    replay_spec : ReplaySpec, optional
        What to make ``replay`` from when it is first needed. Parallel workers need
        this one.
    default : optional
        The result if there are no candidates.
    track_margin : bool, optional
        Whether to report the margin in normalized φ.
    track_runner_up : bool, optional
        Whether to report the best partition that does not tie with the minimum.
    """

    def __init__(
        self,
        strategy: str | Sequence[str],
        *,
        replay: scores.Replay | None = None,
        replay_spec: ReplaySpec | None = None,
        default: Any = None,
        track_margin: bool = False,
        track_runner_up: bool = False,
        lex_key: Callable[[Any], Any] | None = None,
    ) -> None:
        self._strategy = _normalize_strategy(strategy)
        self._replay = replay
        self._replay_spec = replay_spec
        self._default = default
        self._track_margin = track_margin
        self._track_runner_up = track_runner_up
        self._lex_key = lex_key
        effective = tuple(name for name in self._strategy if name != "NONE")
        # A live Replay object is not picklable; without a ReplaySpec, workers
        # cannot reproduce Replay-backed tie/runner-up tracking, so fold on parent.
        self.combine_in_worker = (
            bool(effective)
            and _is_builtin_strategy(self._strategy)
            and not (self._replay is not None and self._replay_spec is None)
        )

    def create(self) -> _ExactSelectionAccumulator[T]:
        """Return a new accumulator without any candidates."""
        return _ExactSelectionAccumulator(
            self._strategy,
            replay=self._replay,
            replay_spec=self._replay_spec,
            default=self._default,
            track_margin=self._track_margin,
            track_runner_up=self._track_runner_up,
            lex_key=self._lex_key,
        )

    def worker_fold(self) -> ExactSelectionFold[T] | None:
        """Return the fold for parallel workers.

        It is None if ``strategy`` has a name that a user registered, or only ``"NONE"``.
        The workers then send back every candidate.
        """
        if not self.combine_in_worker:
            return None
        return ExactSelectionFold(
            self._strategy,
            replay=None,
            replay_spec=self._replay_spec,
            default=None,
            track_margin=self._track_margin,
            track_runner_up=self._track_runner_up,
            lex_key=self._lex_key,
        )


# ---------------------------------------------------------------------------
# Tolerant streaming selection (IIT 3.0, states, purviews, AC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _TolerantSelectionSummary[T]:
    best_key: Any
    band: tuple[tuple[int, Any, T], ...]
    norm_margin: _MarginSummary | None
    phi_margin: _MaxPhiSummary | None
    runner_up: _TolerantRunnerSummary | None


class _TolerantSelectionAccumulator[T]:
    """The best candidates so far, compared at the numerical precision.

    See :class:`TolerantSelectionFold`.
    """

    __slots__ = (
        "_band",
        "_best_key",
        "_default",
        "_effective",
        "_exact_primary",
        "_iit3_abs_phi",
        "_lex_key",
        "_maximize",
        "_norm_margin",
        "_phi_margin",
        "_positive_beats_zero",
        "_precision",
        "_primary_fn",
        "_primary_name",
        "_runner_tracker",
        "_sort_by_index",
        "_strategy",
    )

    def __init__(
        self,
        strategy: tuple[str, ...],
        *,
        maximize: bool,
        default: Any,
        margin_kind: Literal["normalized_phi", "phi", None],
        iit3_abs_phi: bool,
        positive_beats_zero: bool,
        sort_by_index: bool,
        lex_key: Callable[[Any], Any] | None = None,
    ) -> None:
        self._strategy = strategy
        self._effective = tuple(name for name in strategy if name != "NONE")
        self._lex_key = lex_key
        self._maximize = maximize
        self._default = default
        self._iit3_abs_phi = iit3_abs_phi
        self._precision = int(config.numerics.precision)
        self._sort_by_index = sort_by_index

        if iit3_abs_phi:
            self._primary_name: str | None = "_ABS_PHI"
            self._primary_fn: Callable[[Any], Any] | None = _abs_phi_score
            self._exact_primary = False
        elif self._effective:
            self._primary_name = self._effective[0]
            if self._primary_name == "PARTITION_LEX" and lex_key is not None:
                self._primary_fn = _partition_lex_getter(lex_key)
            else:
                self._primary_fn = resolve_ties.phi_object_tie_resolution_strategies[
                    self._primary_name
                ]
            self._exact_primary = self._primary_name in _EXACT_ONLY_STRATEGIES
        else:
            self._primary_name = None
            self._primary_fn = None
            self._exact_primary = False

        self._positive_beats_zero = (
            positive_beats_zero
            and maximize
            and self._primary_name in resolve_ties.POSITIVE_BEATS_ZERO
        )
        self._best_key: Any = None
        self._band: list[tuple[int, Any, T]] = []
        self._norm_margin = (
            _NormalizedMarginTracker(use_exact=False)
            if margin_kind == "normalized_phi"
            else None
        )
        self._phi_margin = _MaxPhiMarginTracker() if margin_kind == "phi" else None
        self._runner_tracker = (
            _TolerantRunnerUpTracker(self._precision) if iit3_abs_phi else None
        )

    def _is_better(self, key: Any, best: Any) -> bool:
        return bool(key > best if self._maximize else key < best)

    def _keys_close(self, key: Any, best: Any) -> bool:
        if self._exact_primary:
            return bool(key == best)
        if isinstance(key, Real) and isinstance(best, Real):
            return numerics.eq(float(key), float(best), precision=self._precision)
        return bool(key == best)

    def _to_runner_record(self, score: float, item: Any, index: int) -> _RunnerRecord:
        return _RunnerRecord(
            score=score,
            phi=item.phi,
            normalized_phi=None,
            partition=item.partition,
            index=index,
        )

    def _insert_band(self, idx: int, key: Any, item: T) -> None:
        if self._primary_fn is None:
            self._band.append((idx, key, item))
            return

        if self._best_key is None:
            self._best_key = key
            self._band.append((idx, key, item))
            if self._runner_tracker is not None:
                self._runner_tracker.update_min(float(key))
            return

        if self._is_better(key, self._best_key):
            old_best = self._best_key
            self._best_key = key
            if self._runner_tracker is not None:
                self._runner_tracker.update_min(float(key))
            if not self._keys_close(old_best, key):
                if self._runner_tracker is not None:
                    for old_idx, k_old, old_item in self._band:
                        self._runner_tracker.offer(
                            self._to_runner_record(float(k_old), old_item, old_idx)
                        )
                self._band = [(idx, key, item)]
                return
            # Narrow shift within tolerance: prune entries no longer close to new best.
            kept: list[tuple[int, Any, T]] = []
            for entry in self._band:
                old_idx, k_old, old_item = entry
                if self._keys_close(k_old, key) and not (
                    self._positive_beats_zero
                    and float(key) > 0.0
                    and float(k_old) <= 0.0
                ):
                    kept.append(entry)
                elif self._runner_tracker is not None:
                    self._runner_tracker.offer(
                        self._to_runner_record(float(k_old), old_item, old_idx)
                    )
            kept.append((idx, key, item))
            self._band = kept
            return

        if self._keys_close(key, self._best_key):
            if (
                self._positive_beats_zero
                and float(self._best_key) > 0.0
                and float(key) <= 0.0
            ):
                return
            self._band.append((idx, key, item))
        elif self._runner_tracker is not None:
            self._runner_tracker.offer(self._to_runner_record(float(key), item, idx))

    def indexed_survivors(self) -> list[tuple[int, T]]:
        return [(idx, item) for idx, _, item in self._band]

    def add(self, item: T, index: int) -> None:
        key = self._primary_fn(item) if self._primary_fn is not None else None
        self._insert_band(index, key, item)
        if self._norm_margin is not None:
            self._norm_margin.add(index, item, None, None)
        elif self._phi_margin is not None:
            item_any: Any = item
            self._phi_margin.add(index, float(item_any.phi))

    def summary(self) -> _TolerantSelectionSummary[T]:
        return _TolerantSelectionSummary(
            best_key=self._best_key,
            band=tuple(self._band),
            norm_margin=(
                None if self._norm_margin is None else self._norm_margin.summary()
            ),
            phi_margin=(
                None if self._phi_margin is None else self._phi_margin.summary()
            ),
            runner_up=(
                None if self._runner_tracker is None else self._runner_tracker.summary()
            ),
        )

    def merge(self, summary: _TolerantSelectionSummary[T]) -> None:
        for idx, key, item in summary.band:
            self._insert_band(idx, key, item)
        if self._norm_margin is not None and summary.norm_margin is not None:
            self._norm_margin.merge(summary.norm_margin, None)
        if self._phi_margin is not None and summary.phi_margin is not None:
            self._phi_margin.merge(summary.phi_margin)
        if self._runner_tracker is not None and summary.runner_up is not None:
            self._runner_tracker.merge(summary.runner_up)

    def finish(self, *, complete: bool, evaluated: int) -> SelectionResult[T]:
        if not self._band:
            ties: tuple[T, ...] = (self._default,) if self._default is not None else ()
            return SelectionResult(ties=ties, complete=complete, evaluated=evaluated)

        entries = (
            sorted(self._band, key=lambda entry: entry[0])
            if self._sort_by_index
            else self._band
        )
        candidates = [item for _, _, item in entries]
        index_of = {id(item): idx for idx, _, item in entries}

        if self._iit3_abs_phi:
            magnitudes = [float(k) for _, k, _ in entries]
            phi_ties = tuple(
                resolve_ties._tied_with_extremum(  # pyright: ignore[reportPrivateUsage]
                    candidates, magnitudes, float(self._best_key)
                )
            )
            ties = tuple(
                resolve_ties.sias(
                    phi_ties,
                    strategy=list(self._strategy),
                    default=self._default,
                    lex_key=self._lex_key,
                )
            )
            if not ties:
                ties = (self._default,) if self._default is not None else ()
                return SelectionResult(ties=ties, complete=complete, evaluated=evaluated)
            winner = ties[0]
            runner_up: RunnerUp | None = None
            if complete and self._runner_tracker is not None:
                band_records = [
                    self._to_runner_record(float(k), item, idx)
                    for idx, k, item in entries
                ]
                winner_any: Any = winner
                runner_up = self._runner_tracker.compute(
                    abs(float(winner_any.phi)),
                    band_records,
                    normalized=False,
                )
            return SelectionResult(
                ties=ties,
                complete=complete,
                evaluated=evaluated,
                runner_up=runner_up,
                phi_ties=phi_ties,
            )

        op = max if self._maximize else min
        strategy_arg: str | list[str] = (
            "NONE" if self._strategy == ("NONE",) else list(self._strategy)
        )
        ties = tuple(
            resolve_ties.resolve(
                candidates,
                strategy_arg,
                operation=op,
                default=self._default,
                exact_partition=False,
                lex_key=self._lex_key,
            )
        )
        if not self._maximize:
            ties = tuple(resolve_ties.one_if_reducible(ties))
        winner = ties[0]
        winner_idx = index_of.get(id(winner), -1)

        margin: float | None = None
        if complete and evaluated >= 2:
            if self._norm_margin is not None:
                margin = self._norm_margin.compute(winner_idx, winner, None)
            elif self._phi_margin is not None:
                winner_any = winner
                margin = self._phi_margin.compute(winner_idx, float(winner_any.phi))

        return SelectionResult(
            ties=ties,
            complete=complete,
            evaluated=evaluated,
            margin=margin,
        )


class TolerantSelectionFold[T](
    Fold[T, _TolerantSelectionSummary[T], SelectionResult[T]]
):
    """Selects the best candidates, comparing at ``config.numerics.precision``.

    It is used for specified states and purviews, and for partitions under IIT 3.0.

    Parameters
    ----------
    strategy : str or Sequence[str]
        The tie-resolution setting. Each name after the first decides among the
        candidates that tie on the ones before it.
    maximize : bool
        Whether the largest value is the best (True) or the smallest.
    default : optional
        The result if there are no candidates.
    margin_kind : {"normalized_phi", "phi"} or None, optional
        The quantity in which to report the margin. None reports no margin.
    iit3_abs_phi : bool, optional
        Whether to select the partitions whose Φ is closest to 0 before
        ``strategy`` is applied, as IIT 3.0 requires for systems.
    positive_beats_zero : bool, optional
        Whether a candidate with φ > 0 always wins over one with φ = 0, even if
        they are equal at the numerical precision.
    sort_by_index : bool, optional
        Whether to put the candidates in the order of the input before ties are
        resolved. It is needed if they can arrive in another order.
    """

    def __init__(
        self,
        strategy: str | Sequence[str],
        *,
        maximize: bool,
        default: Any = None,
        margin_kind: Literal["normalized_phi", "phi", None] = None,
        iit3_abs_phi: bool = False,
        positive_beats_zero: bool = False,
        sort_by_index: bool = False,
        lex_key: Callable[[Any], Any] | None = None,
    ) -> None:
        self._strategy = _normalize_strategy(strategy)
        self._maximize = maximize
        self._default = default
        self._margin_kind: Literal["normalized_phi", "phi", None] = margin_kind
        self._iit3_abs_phi = iit3_abs_phi
        self._positive_beats_zero = positive_beats_zero
        self._sort_by_index = sort_by_index
        self._lex_key = lex_key
        effective = tuple(name for name in self._strategy if name != "NONE")
        self.combine_in_worker = iit3_abs_phi or (
            bool(effective) and _is_builtin_strategy(self._strategy)
        )

    def create(self) -> _TolerantSelectionAccumulator[T]:
        """Return a new accumulator without any candidates."""
        return _TolerantSelectionAccumulator[T](
            self._strategy,
            maximize=self._maximize,
            default=self._default,
            margin_kind=self._margin_kind,
            iit3_abs_phi=self._iit3_abs_phi,
            positive_beats_zero=self._positive_beats_zero,
            sort_by_index=self._sort_by_index,
            lex_key=self._lex_key,
        )

    def worker_fold(self) -> TolerantSelectionFold[T] | None:
        """Return the fold for parallel workers.

        It is None if ``strategy`` has a name that a user registered, or only ``"NONE"``.
        The workers then send back every candidate. With ``iit3_abs_phi`` it is never
        None, because the workers compare only Φ.
        """
        if not self.combine_in_worker:
            return None
        return TolerantSelectionFold[T](
            self._strategy,
            maximize=self._maximize,
            default=None,
            margin_kind=self._margin_kind,
            iit3_abs_phi=self._iit3_abs_phi,
            positive_beats_zero=self._positive_beats_zero,
            sort_by_index=False,
            lex_key=self._lex_key,
        )


# ---------------------------------------------------------------------------
# Actual-causation streaming extremum fold
# ---------------------------------------------------------------------------


class _HasAlpha(Protocol):
    @property
    def alpha(self) -> float: ...


class _AlphaTies[V: _HasAlpha]:
    """The analyses that tie so far (see :class:`AlphaTies`)."""

    __slots__ = ("_best", "_sign", "_ties")

    def __init__(self, sign: int) -> None:
        self._sign = sign
        self._best = math.inf
        self._ties: list[V] = []

    def add(self, item: V, index: int = 0) -> None:  # noqa: ARG002
        value = self._sign * item.alpha
        if value < self._best:
            self._best = value
            self._ties = [
                tied
                for tied in self._ties
                if numerics.eq(self._sign * tied.alpha, value)
            ]
        elif not numerics.eq(value, self._best):
            return
        self._ties.append(item)

    def summary(self) -> tuple[V, ...]:
        return tuple(self._ties)

    def merge(self, summary: tuple[V, ...]) -> None:
        for item in summary:
            self.add(item)

    def finish(self, *, complete: bool, evaluated: int) -> tuple[V, ...]:  # noqa: ARG002
        return self.summary()


class AlphaTies[V: _HasAlpha](Fold[V, tuple[V, ...], tuple[V, ...]]):
    """Finds the analyses that tie for the smallest α, or for the largest.

    Every choice in actual causation starts with these (Albantakis et al. 2019):

    - the minimum information partition of a mechanism and a purview has the smallest α
      (Section 2.4), and that of a transition the smallest 𝒜 (Appendix A);
    - an actual cause or effect has the largest α (Definitions 1 and 2), and the causal
      nexus the largest 𝒜.

    α keeps its sign, so a partition that makes an occurrence more probable comes
    before one that makes a small difference. The paper gives no rule for ties between
    partitions or between transitions. PyPhi reports all of them and uses the first
    in a fixed order.

    Call it with the analyses, or pass it to :func:`pyphi.parallel.map_fold`. The
    result is a tuple in the order of the analyses. It is empty if there are none.

    Parameters
    ----------
    maximize : bool, optional
        Whether to find the largest α. By default, it finds the smallest.
    """

    combine_in_worker: bool = True

    def __init__(self, *, maximize: bool = False) -> None:
        self._sign = -1 if maximize else 1

    def create(self) -> _AlphaTies[V]:
        """Return a new accumulator without any analyses."""
        return _AlphaTies(self._sign)


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------


def mechanism_partition_fold(
    *,
    strategy: str | Sequence[str],
    exact_partition: bool,
    replay: scores.Replay | None = None,
    replay_spec: ReplaySpec | None = None,
    default: Any = None,
    lex_key: Callable[[Any], Any] | None = None,
) -> ExactSelectionFold[Any] | TolerantSelectionFold[Any]:
    """Return the fold that selects the minimum partition of a mechanism.

    Parameters
    ----------
    strategy : str or Sequence[str]
        ``config.formalism.iit.mip_tie_resolution``.
    exact_partition : bool
        Whether to compare exactly, as under IIT 4.0.
    replay, replay_spec, default : optional
        As for :class:`ExactSelectionFold`.

    Returns
    -------
    ExactSelectionFold or TolerantSelectionFold
        The fold. It reports the margin in normalized φ.
    """
    if exact_partition:
        return ExactSelectionFold(
            strategy,
            replay=replay,
            replay_spec=replay_spec,
            default=default,
            track_margin=True,
            track_runner_up=False,
            lex_key=lex_key,
        )
    return TolerantSelectionFold(
        strategy,
        maximize=False,
        default=default,
        margin_kind="normalized_phi",
        lex_key=lex_key,
    )


def iit4_system_partition_fold(
    *,
    strategy: str | Sequence[str],
    replay: scores.Replay | None = None,
    replay_spec: ReplaySpec | None = None,
    default: Any = None,
    lex_key: Callable[[Any], Any] | None = None,
) -> ExactSelectionFold[Any]:
    """Return the fold that selects the minimum partition of a system under IIT 4.0.

    Parameters
    ----------
    strategy : str or Sequence[str]
        ``config.formalism.iit.sia_tie_resolution``.
    replay, replay_spec, default : optional
        As for :class:`ExactSelectionFold`.

    Returns
    -------
    ExactSelectionFold
        The fold. It reports the margin in normalized φ and the runner-up.
    """
    return ExactSelectionFold(
        strategy,
        replay=replay,
        replay_spec=replay_spec,
        default=default,
        track_margin=True,
        track_runner_up=True,
        lex_key=lex_key,
    )


def iit3_system_partition_fold(
    *,
    strategy: str | Sequence[str],
    default: Any = None,
    lex_key: Callable[[Any], Any] | None = None,
) -> TolerantSelectionFold[Any]:
    """Return the fold that selects the minimum partition of a system under IIT 3.0.

    Parameters
    ----------
    strategy : str or Sequence[str]
        ``config.formalism.iit.sia_tie_resolution``.
    default : optional
        The result if there are no partitions.

    Returns
    -------
    TolerantSelectionFold
        The fold. It selects the partitions whose Φ is closest to 0, applies
        ``strategy`` to those, and reports the runner-up.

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
    return TolerantSelectionFold(
        strategy,
        maximize=False,
        default=default,
        margin_kind=None,
        iit3_abs_phi=True,
        lex_key=lex_key,
    )


def state_selection_fold(
    *,
    strategy: str | Sequence[str],
    positive_beats_zero: bool = True,
) -> TolerantSelectionFold[Any]:
    """Return the fold that selects a mechanism's specified state when several tie.

    Parameters
    ----------
    strategy : str or Sequence[str]
        ``config.formalism.iit.state_tie_resolution``.
    positive_beats_zero : bool, optional
        As for :class:`TolerantSelectionFold`.

    Returns
    -------
    TolerantSelectionFold
        The fold.
    """
    return TolerantSelectionFold(
        strategy,
        maximize=True,
        default=None,
        margin_kind=None,
        positive_beats_zero=positive_beats_zero,
    )


def purview_selection_fold(
    *,
    strategy: str | Sequence[str],
    default: Any = None,
    positive_beats_zero: bool = True,
    sort_by_index: bool = True,
) -> TolerantSelectionFold[Any]:
    """Return the fold that selects the purview of a mechanism's cause or effect.

    Parameters
    ----------
    strategy : str or Sequence[str]
        ``config.formalism.iit.purview_tie_resolution``.
    default : optional
        The result if there are no purviews.
    positive_beats_zero, sort_by_index : bool, optional
        As for :class:`TolerantSelectionFold`.

    Returns
    -------
    TolerantSelectionFold
        The fold. It reports the margin in φ.
    """
    return TolerantSelectionFold(
        strategy,
        maximize=True,
        default=default,
        margin_kind="phi",
        positive_beats_zero=positive_beats_zero,
        sort_by_index=sort_by_index,
    )


# ---------------------------------------------------------------------------
# Bounded streaming campaign-stride summary fold
# ---------------------------------------------------------------------------


class _StrideSummaryAccumulator[T]:
    """What has been found so far in one task's share of a partition search.

    See :class:`StrideSummaryFold`. It keeps the best partitions, those that could
    still tie with them or stop the search when the shares of all tasks are combined,
    and the lowest values of normalized φ.
    """

    __slots__ = (
        "_all_scores_present",
        "_first_score",
        "_global_indices",
        "_guard_band",
        "_iit4",
        "_inner",
        "_min_norm",
        "_pair_key",
        "_partition_count",
        "_pin_key",
        "_precision",
        "_primary",
        "_primary_best",
        "_primary_contenders",
        "_primary_fn",
        "_runner_bound",
        "_runner_key_fn",
        "_runner_least",
        "_runner_min_above",
        "_runner_pool",
        "_scheme",
        "_second_score",
        "_shortcircuit",
        "_stop_index",
        "_strategy",
        "_stride",
        "_system_level",
    )

    def __init__(
        self,
        inner_fold: ExactSelectionFold[T] | TolerantSelectionFold[T],
        *,
        global_indices: Sequence[int],
        stride: tuple[int, int],
        partition_count: int,
        strategy: tuple[str, ...],
        scheme: str,
        shortcircuit: bool,
        iit4: bool,
        system_level: bool,
        pin_key: str | None = None,
        pair_key: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None = None,
    ) -> None:
        self._inner = inner_fold.create()
        self._global_indices = global_indices
        self._stride = stride
        self._partition_count = partition_count
        self._strategy = strategy
        self._scheme = scheme
        self._shortcircuit = shortcircuit
        self._iit4 = iit4
        self._system_level = system_level
        self._pin_key = pin_key
        self._pair_key = pair_key
        self._precision = int(config.numerics.precision)

        self._primary = next((k for k in strategy if k != "NONE"), "NONE")
        self._primary_fn: Callable[[Any], Any] | None = (
            None
            if self._primary == "NONE"
            else resolve_ties.phi_object_tie_resolution_strategies[self._primary]
        )
        self._primary_best: Any = None
        self._primary_contenders: list[tuple[int, Any, T]] = []

        self._min_norm: float | None = None
        self._guard_band: list[tuple[int, float, T]] = []

        self._all_scores_present = True
        self._first_score: tuple[float, int] | None = None
        self._second_score: tuple[float, int] | None = None
        self._stop_index: int | None = None

        self._runner_key_fn: Callable[[Any], Any] | None = (
            sia_runner_up_key(strategy)[0] if system_level else None
        )
        self._runner_least: float | None = None
        self._runner_min_above = math.inf
        self._runner_bound = math.inf
        self._runner_pool: list[tuple[float, Any]] = []

    def _record_primary(self, global_idx: int, item: T) -> None:
        if self._primary_fn is None:
            self._primary_contenders.append((global_idx, None, item))
            return
        val = self._primary_fn(item)
        best = self._primary_best
        if self._shortcircuit:
            if best is None or val < best:
                self._primary_best = val
                best = val
            if val == best or (
                isinstance(val, Real)
                and isinstance(best, Real)
                and (
                    numerics.eq(float(val), float(best), precision=self._precision)
                    or math.isclose(
                        float(val), float(best), rel_tol=_GUARD, abs_tol=_GUARD
                    )
                )
            ):
                self._primary_contenders.append((global_idx, val, item))
            return
        if best is None or val < best:
            self._primary_best = val
            if best is not None:
                if isinstance(val, Real) and isinstance(best, Real):
                    fv = float(val)
                    fb = float(best)
                    close = numerics.eq(fv, fb, precision=self._precision) or (
                        self._iit4
                        and math.isclose(fv, fb, rel_tol=_GUARD, abs_tol=_GUARD)
                    )
                    if not close:
                        self._primary_contenders.clear()
                    else:
                        self._primary_contenders = [
                            e
                            for e in self._primary_contenders
                            if numerics.eq(float(e[1]), fv, precision=self._precision)
                            or (
                                self._iit4
                                and math.isclose(
                                    float(e[1]), fv, rel_tol=_GUARD, abs_tol=_GUARD
                                )
                            )
                        ]
                else:
                    self._primary_contenders.clear()
            self._primary_contenders.append((global_idx, val, item))
        elif val == best or (
            isinstance(val, Real)
            and isinstance(best, Real)
            and (
                numerics.eq(float(val), float(best), precision=self._precision)
                or (
                    self._iit4
                    and math.isclose(
                        float(val), float(best), rel_tol=_GUARD, abs_tol=_GUARD
                    )
                )
            )
        ):
            self._primary_contenders.append((global_idx, val, item))

    def _record_normalized(self, global_idx: int, item: T) -> None:
        nf = getattr(item, "normalized_phi", None)
        if nf is None:
            self._all_scores_present = False
            return
        fval = float(nf)
        if self._all_scores_present:
            pair = (fval, global_idx)
            if self._first_score is None or pair < self._first_score:
                self._second_score = self._first_score
                self._first_score = pair
            elif self._second_score is None or pair < self._second_score:
                self._second_score = pair
        if self._iit4:
            if self._min_norm is None or fval < self._min_norm:
                self._min_norm = fval
                ceil = fval + _GUARD * max(1.0, abs(fval))
                self._guard_band = [e for e in self._guard_band if e[1] <= ceil]
                self._guard_band.append((global_idx, fval, item))
            else:
                ceil = self._min_norm + _GUARD * max(1.0, abs(self._min_norm))
                if fval <= ceil:
                    self._guard_band.append((global_idx, fval, item))

    def _record_runner(self, global_idx: int, item: T) -> None:
        assert self._runner_key_fn is not None
        from pyphi.campaign.models import RunnerCandidate
        from pyphi.formalism.iit4 import _system_dp

        rval = float(self._runner_key_fn(item))
        if rval > self._runner_bound:
            return
        item_any: Any = item
        rc = RunnerCandidate(
            index=global_idx,
            phi=float(item_any.phi),
            normalized_phi=float(item_any.normalized_phi),
            partition=item_any.partition,
        )
        self._runner_pool.append((rval, rc))
        tol = _GUARD
        changed = False
        if self._runner_least is None or rval < self._runner_least:
            self._runner_least = rval
            changed = True
        clear = self._runner_least + 4.0 * tol * (1.0 + abs(self._runner_least))
        if rval > clear and rval < self._runner_min_above:
            self._runner_min_above = rval
            changed = True
        if changed:
            for pv, _ in self._runner_pool:
                if pv > clear and pv < self._runner_min_above:
                    self._runner_min_above = pv
            if math.isfinite(self._runner_min_above):
                new_bound = _system_dp.runner_up_ceiling(self._runner_min_above, tol)
                if new_bound < self._runner_bound:
                    self._runner_bound = new_bound
                    self._runner_pool = [
                        e for e in self._runner_pool if e[0] <= new_bound
                    ]

    def add(self, item: T, index: int) -> None:
        global_idx = self._global_indices[index]
        self._inner.add(item, global_idx)
        self._record_primary(global_idx, item)
        self._record_normalized(global_idx, item)
        if self._shortcircuit and self._stop_index is None and not item:
            self._stop_index = global_idx
        if self._system_level:
            self._record_runner(global_idx, item)

    def summary(self) -> Any:
        raise NotImplementedError("StrideSummaryFold reduces in the parent process")

    def merge(self, summary: Any) -> None:
        raise NotImplementedError("StrideSummaryFold reduces in the parent process")

    def finish(
        self, *, complete: bool, evaluated: int
    ) -> tuple[SelectionResult[T], Any]:
        from pyphi.campaign.models import StrideSummary

        selection = self._inner.finish(complete=complete, evaluated=evaluated)
        if evaluated == 0:
            empty = StrideSummary(
                stride=self._stride,
                partition_count=0,
                evaluated_count=0,
                scheme=self._scheme,
                pin_key=self._pin_key,
                pair_key=self._pair_key,
            )
            return selection, empty

        ties = selection.ties
        # Map surviving objects to their global partition indices.
        by_id: dict[int, int] = {}
        for gidx, _, cand in self._primary_contenders:
            by_id[id(cand)] = gidx
        for gidx, _, cand in self._guard_band:
            by_id[id(cand)] = gidx
        for gidx, cand in self._inner.indexed_survivors():
            by_id[id(cand)] = gidx

        tie_indices = tuple(by_id[id(tie)] for tie in ties)
        tie_ids = {id(tie) for tie in ties}

        if self._shortcircuit or self._primary == "NONE":
            selectable = [(gidx, cand) for gidx, _, cand in self._primary_contenders]
        else:
            cands = [cand for _, _, cand in self._primary_contenders]
            kept_ids = {id(c) for c in resolve_ties.resolve(cands, self._primary, min)}
            selectable = [
                (gidx, cand)
                for gidx, _, cand in self._primary_contenders
                if id(cand) in kept_ids
            ]
            if self._iit4 and isinstance(self._primary_best, Real):
                pfloor = float(self._primary_best)
                pceil = pfloor + _GUARD * max(1.0, abs(pfloor))
                seen_p = {gidx for gidx, _ in selectable}
                selectable.extend(
                    (gidx, cand)
                    for gidx, pval, cand in self._primary_contenders
                    if gidx not in seen_p
                    and isinstance(pval, Real)
                    and float(pval) <= pceil
                )

        if self._iit4 and self._min_norm is not None:
            ceil = self._min_norm + _GUARD * max(1.0, abs(self._min_norm))
            seen = {gidx for gidx, _ in selectable}
            selectable.extend(
                (gidx, cand)
                for gidx, fval, cand in self._guard_band
                if gidx not in seen and fval <= ceil
            )

        extra_candidates = tuple(
            (gidx, cand) for gidx, cand in selectable if id(cand) not in tie_ids
        )

        min_scores: list[tuple[int, float]] = []
        if self._all_scores_present and self._first_score is not None:
            min_scores.append((self._first_score[1], self._first_score[0]))
            if self._second_score is not None:
                min_scores.append((self._second_score[1], self._second_score[0]))

        runner_candidates: tuple[Any, ...] = ()
        if (
            self._system_level
            and evaluated == self._partition_count
            and self._runner_pool
        ):
            from pyphi.formalism.iit4 import _system_dp

            tol = _GUARD
            assert self._runner_least is not None
            clear = self._runner_least + 4.0 * tol * (1.0 + abs(self._runner_least))
            above = [v for v, _ in self._runner_pool if v > clear]
            bound = _system_dp.runner_up_ceiling(min(above), tol) if above else math.inf
            runner_candidates = tuple(rc for v, rc in self._runner_pool if v <= bound)

        stride_summary = StrideSummary(
            stride=self._stride,
            partition_count=self._partition_count,
            evaluated_count=evaluated,
            tie_indices=tie_indices,
            extra_candidates=extra_candidates,
            min_scores=tuple(min_scores),
            all_scores_present=self._all_scores_present,
            stop_index=self._stop_index,
            runner_candidates=runner_candidates,
            scheme=self._scheme,
            pin_key=self._pin_key,
            pair_key=self._pair_key,
        )
        return selection, stride_summary


class StrideSummaryFold[T](Fold[T, Any, tuple[SelectionResult[T], Any]]):
    """Selects the best partitions in one share of a search that a campaign divides.

    The result is a pair: the :class:`SelectionResult` of the share, and a
    :class:`~pyphi.campaign.models.StrideSummary`, from which the campaign finds the
    minimum over all partitions.

    Parameters
    ----------
    inner_fold : ExactSelectionFold or TolerantSelectionFold
        The fold that selects within the share.
    global_indices : Sequence[int]
        The position of each partition of the share in the whole search.
    stride : tuple[int, int]
        ``(i, k)``: the share has every k-th partition, starting from the i-th.
    partition_count : int
        The number of partitions in the share.
    strategy : str or Sequence[str]
        The tie-resolution setting.
    scheme : str
        The name of the set of partitions.
    shortcircuit : bool
        Whether the search stops at the first partition with φ = 0.
    iit4 : bool
        Whether the version is IIT 4.0, under which values are compared exactly.
    system_level : bool
        Whether these are partitions of a system rather than of a mechanism.
    pin_key, pair_key : optional
        Identifies the specified state, or the pair of states, that was evaluated.
    """

    combine_in_worker: bool = False

    def __init__(
        self,
        inner_fold: ExactSelectionFold[T] | TolerantSelectionFold[T],
        *,
        global_indices: Sequence[int],
        stride: tuple[int, int],
        partition_count: int,
        strategy: str | Sequence[str],
        scheme: str,
        shortcircuit: bool,
        iit4: bool,
        system_level: bool,
        pin_key: str | None = None,
        pair_key: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None = None,
    ) -> None:
        self._inner_fold = inner_fold
        self._global_indices = global_indices
        self._stride = stride
        self._partition_count = partition_count
        self._strategy = _normalize_strategy(strategy)
        self._scheme = scheme
        self._shortcircuit = shortcircuit
        self._iit4 = iit4
        self._system_level = system_level
        self._pin_key = pin_key
        self._pair_key = pair_key

    def create(self) -> _StrideSummaryAccumulator[T]:
        """Return a new accumulator without any candidates."""
        return _StrideSummaryAccumulator(
            self._inner_fold,
            global_indices=self._global_indices,
            stride=self._stride,
            partition_count=self._partition_count,
            strategy=self._strategy,
            scheme=self._scheme,
            shortcircuit=self._shortcircuit,
            iit4=self._iit4,
            system_level=self._system_level,
            pin_key=self._pin_key,
            pair_key=self._pair_key,
        )


__all__ = [
    "AlphaTies",
    "ExactSelectionFold",
    "ReplaySpec",
    "SelectionResult",
    "StrideSummaryFold",
    "TolerantSelectionFold",
    "iit3_system_partition_fold",
    "iit4_system_partition_fold",
    "mechanism_partition_fold",
    "purview_selection_fold",
    "state_selection_fold",
]
