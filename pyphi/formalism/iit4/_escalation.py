"""Distinctions needed to resolve a tie between a system's specified states.

When several specified states give the same positive φₛ,
:func:`pyphi.formalism.iit4.sia` compares the Φ of their cause-effect
structures, which takes the distinctions of the system. This module computes
them. A caller can check the cost before that happens (:func:`guard`), and
:func:`pyphi.formalism.iit4.ces` uses the same distinctions again instead of
recomputing them (:func:`capture`).
"""

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pyphi.formalism import _distinctions
from pyphi.models.distinctions import Distinctions

_guard: ContextVar[Callable[[], None] | None] = ContextVar(
    "composition_guard", default=None
)
_capture: ContextVar[tuple[Any, list] | None] = ContextVar(
    "composition_capture", default=None
)


@contextmanager
def guard(check: Callable[[], None] | None) -> Iterator[None]:
    """Call ``check`` before distinctions are computed to resolve a state tie.

    ``check`` is not called if there is no such tie. It can raise an exception to
    prevent the computation.
    """
    token = _guard.set(check)
    try:
        yield
    finally:
        _guard.reset(token)


@contextmanager
def capture(system: Any) -> Iterator[list]:
    """Collect the distinctions computed to resolve a state tie of ``system``.

    The list that is yielded stays empty if there is no such tie.
    """
    results = []
    token = _capture.set((system, results))
    try:
        yield results
    finally:
        _capture.reset(token)


def distinctions(system: Any) -> Distinctions:
    """Compute the distinctions of every mechanism, to resolve a state tie."""
    check = _guard.get()
    if check is not None:
        check()
    raw = _distinctions.compute_distinctions(system)
    enclosing = _capture.get()
    if enclosing is not None and enclosing[0] is system:
        enclosing[1].append(raw)
    return raw
