"""Request-local policy and reuse for the conditional Composition search."""

from collections.abc import Callable
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_guard: ContextVar[Callable[[], None] | None] = ContextVar(
    "composition_guard", default=None
)
_capture: ContextVar[tuple[Any, list] | None] = ContextVar(
    "composition_capture", default=None
)


@contextmanager
def guard(check: Callable[[], None] | None) -> Iterator[None]:
    """Run a caller's cost check only if the system-state cascade escalates."""
    token = _guard.set(check)
    try:
        yield
    finally:
        _guard.reset(token)


@contextmanager
def capture(system: Any) -> Iterator[list]:
    """Retain the raw sweep only for the immediately enclosing CES request."""
    results = []
    token = _capture.set((system, results))
    try:
        yield results
    finally:
        _capture.reset(token)


def distinctions(system: Any) -> Any:
    """Obtain all mechanisms for a state tie, with no scope restriction."""
    from pyphi.formalism import _distinctions

    check = _guard.get()
    if check is not None:
        check()
    raw = _distinctions.compute_distinctions(system)
    enclosing = _capture.get()
    if enclosing is not None and enclosing[0] is system:
        enclosing[1].append(raw)
    return raw
