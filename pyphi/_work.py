"""Optional per-request reservations before shared searches and expansions."""

from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from typing import Literal

type Axis = Literal[
    "specified-state pairs", "Composition work units", "concrete relations"
]


@dataclass
class Budget:
    """Totals charged by the coordinating process before dispatching work."""

    limits: Mapping[Axis, int]
    used: dict[Axis, int] = field(default_factory=dict)

    def charge(self, axis: Axis, amount: int) -> None:
        """Reserve work on one axis. Unlisted axes are unrestricted."""
        if axis not in self.limits:
            return
        total = self.used.get(axis, 0) + amount
        limit = self.limits[axis]
        if total > limit:
            from pyphi.exceptions import WorkLimitExceeded

            raise WorkLimitExceeded(axis, total, limit)
        self.used[axis] = total


_active: ContextVar[Budget | None] = ContextVar("pyphi_work_budget", default=None)


@contextmanager
def using(budget: Budget | None) -> Iterator[None]:
    """Share one allowance across a request and restore the caller's allowance."""
    token = _active.set(budget)
    try:
        yield
    finally:
        _active.reset(token)


def current() -> Budget | None:
    """Return the active caller's allowance, if any."""
    return _active.get()


def charge(axis: Axis, amount: int) -> None:
    """Reserve the next batch before materializing it."""
    if budget := current():
        budget.charge(axis, amount)
