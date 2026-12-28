"""What a parallel backend has to provide, and the choice of the backend.

:func:`pyphi.parallel.map_reduce` gets the backend from
:func:`default_scheduler` and passes its arguments on, some of them grouped in a
:class:`ChunkingPolicy`, a :class:`ProgressPolicy` and a
:class:`ShortcircuitPolicy`.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Protocol
from typing import TypeVar
from typing import runtime_checkable

R = TypeVar("R")
T = TypeVar("T")


def _never_short_circuit(_result: Any) -> bool:
    """Return ``False``, so that a computation never stops early."""
    return False


@dataclass(frozen=True)
class ChunkingPolicy:
    """How items are divided among the workers.

    Parameters
    ----------
    chunksize : int, optional
        How many items a worker receives at a time. By default, the backend
        chooses.
    sequential_threshold : int, optional
        The number of items below which no workers are used.
    size_func : callable, optional
        An estimate of how long an item takes, in any unit. The items are then
        divided so that each chunk takes about the same time.
    target_seconds : float, optional
        How long a chunk should take if the backend chooses its size by timing a
        few items.
    """

    chunksize: int | None = None
    sequential_threshold: int = 1
    size_func: Callable[[Any], float] | None = None
    target_seconds: float = 1.0


@dataclass(frozen=True)
class ProgressPolicy:
    """Whether to show a progress bar, and what it says.

    Parameters
    ----------
    enabled : bool, optional
        Whether to show one.
    desc : str, optional
        Its label.
    total : int, optional
        The number of items, if it is known.
    """

    enabled: bool = False
    desc: str = ""
    total: int | None = None


@dataclass(frozen=True)
class ShortcircuitPolicy:
    """When a computation stops before every item is evaluated.

    Parameters
    ----------
    func : callable, optional
        Called with each result. The computation stops if it returns true. By
        default, it never does.
    callback : callable, optional
        Called once if the computation stops early.
    args : object, optional
        The argument for ``callback``. By default, a list of the results so far.
    """

    func: Callable[[Any], bool] = field(default=_never_short_circuit)
    callback: Callable[[Iterable[Any]], None] | None = None
    args: Any = None

    def fire(self, default: Any) -> None:
        """Call ``callback``, if there is one, with ``args`` or else with ``default``."""
        if self.callback is not None:
            self.callback(self.args if self.args is not None else default)

    @property
    def active(self) -> bool:
        """Whether ``func`` is a function that can stop the computation.

        It is ``False`` for the default of this class and for
        :func:`pyphi.parallel.false`.
        """
        from pyphi.parallel import false

        return self.func is not _never_short_circuit and self.func is not false


@runtime_checkable
class Scheduler(Protocol):
    """A parallel backend, which applies a function to many items.

    It is a protocol: any class with these members can be used as one.
    """

    def map_reduce(
        self,
        fn: Callable[..., R],
        items: Iterable[Any],
        *more_items: Iterable[Any],
        reducer: Callable[[Iterable[R]], T] = list,
        config_snapshot: Any | None = None,
        chunking: ChunkingPolicy | None = None,
        progress: ProgressPolicy | None = None,
        shortcircuit: ShortcircuitPolicy | None = None,
        ordered: bool = False,
        map_kwargs: dict[str, Any] | None = None,
    ) -> T:
        """Apply a function to each item and combine the results.

        Parameters
        ----------
        fn : callable
            The function. It is called with one item from each iterable.
        items, *more_items : iterable
            The items.
        reducer : callable or Fold, optional
            A function that receives all the results. By default, they are
            returned as a list.
        config_snapshot : ConfigSnapshot, optional
            The settings that the workers use. By default, the current ones.
        chunking : ChunkingPolicy, optional
            How the items are divided among the workers.
        progress : ProgressPolicy, optional
            Whether to show a progress bar.
        shortcircuit : ShortcircuitPolicy, optional
            When to stop early.
        ordered : bool, optional
            Whether the results have the order of the items.
        map_kwargs : dict, optional
            Keyword arguments for ``fn``.

        Returns
        -------
        object
            What ``reducer`` returns.
        """
        ...

    @property
    def supports_shared_state(self) -> bool:
        """Whether the workers share the memory of the process that starts them."""
        ...


def default_scheduler(backend: str | None = None) -> Scheduler:
    """Return the parallel backend with a given name.

    Parameters
    ----------
    backend : str, optional
        ``"local"``, ``"process"``, ``"thread"``, ``"auto"`` or ``"dask"``, as
        described in :mod:`pyphi.parallel`. By default,
        ``pyphi.config.parallel_backend``.

    Returns
    -------
    Scheduler
        The backend.

    Raises
    ------
    ValueError
        If there is no backend with this name.
    """
    import sys

    from pyphi.conf import config

    if backend is None:
        backend = config.infrastructure.parallel_backend
    if backend == "auto":
        gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
        if not gil_enabled:
            from pyphi.parallel.backends.local_thread import LocalThreadScheduler

            return LocalThreadScheduler()
        from pyphi.parallel.backends.local_process import LocalProcessScheduler

        return LocalProcessScheduler()
    if backend in ("local", "process"):
        from pyphi.parallel.backends.local_process import LocalProcessScheduler

        return LocalProcessScheduler()
    if backend == "thread":
        from pyphi.parallel.backends.local_thread import LocalThreadScheduler

        return LocalThreadScheduler()
    if backend == "dask":
        from pyphi.parallel.backends.dask import DaskScheduler

        return DaskScheduler()
    raise ValueError(f"unknown parallel_backend: {backend!r}")
