"""Limits on the amount of work that one call may do.

PyPhi's MCP server uses these to refuse a request that would take too long or need
too much memory. Without a :class:`Budget`, as in ordinary use from Python, there is
no limit.
"""

from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from typing import Literal

type Axis = Literal[
    "specified-state pairs",
    "system partitions",
    "Composition work units",
    "concrete relations",
]


@dataclass
class Budget:
    """How much work a call may do, and how much it has done so far.

    Attributes
    ----------
    limits : Mapping[str, int]
        The largest amount of each kind of work: ``"specified-state pairs"``,
        ``"system partitions"`` (those that are evaluated one at a time),
        ``"Composition work units"`` or ``"concrete relations"``. A kind that is not
        in it has no limit.
    used : dict[str, int]
        The amount of each kind that has been counted so far.
    """

    limits: Mapping[Axis, int]
    used: dict[Axis, int] = field(default_factory=dict)

    def charge(self, axis: Axis, amount: int) -> None:
        """Count work that is about to be done, and check that it is within the limit.

        Parameters
        ----------
        axis : str
            The kind of work, as in ``limits``.
        amount : int
            How much of it.

        Raises
        ------
        WorkLimitExceeded
            If the total would exceed the limit. The work is then not counted.
        """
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
    """Apply a budget to all work done in a ``with`` block.

    The budget that applied before is restored at the end of the block.

    Parameters
    ----------
    budget : Budget or None
        The budget. None for no limit.
    """
    token = _active.set(budget)
    try:
        yield
    finally:
        _active.reset(token)


def current() -> Budget | None:
    """Return the :class:`Budget` that applies, or None if there is no limit."""
    return _active.get()


def charge(axis: Axis, amount: int) -> None:
    """Count work against the current budget, if there is one.

    Parameters
    ----------
    axis : str
        The kind of work, as in the ``limits`` of a :class:`Budget`.
    amount : int
        How much of it.

    Raises
    ------
    WorkLimitExceeded
        If the total would exceed the limit.
    """
    if budget := current():
        budget.charge(axis, amount)
