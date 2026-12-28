# pyright: strict
"""The choice among partitions, purviews and transitions by α."""

from __future__ import annotations

import math
from typing import Protocol

from pyphi import numerics
from pyphi.parallel.fold import Fold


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
