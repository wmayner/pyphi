"""Functions shared by the analyses that repeat a computation for many inputs.

:mod:`pyphi.sweeps`, :mod:`pyphi.landscape`, :mod:`pyphi.optimization`,
:mod:`pyphi.inference`, :mod:`pyphi.dynamics`, :mod:`pyphi.matching` and
:func:`pyphi.analysis.analyze_trajectory` use them, so that their options for
parallel processes, progress bars and versions of IIT work alike.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import exceptions
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf import presets
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.parallel import map_reduce

if TYPE_CHECKING:
    pass

# A dynamically-unreachable state has no defined cause/effect repertoire, so its
# φ cannot be computed; these are the errors that signal unreachability.
UNREACHABLE_ERRORS = (
    exceptions.StateUnreachableForwardsError,
    exceptions.StateUnreachableBackwardsError,
)


def formalism_preset(formalism: str | None) -> dict[str, Any]:
    """Return the configuration options that select a version of IIT.

    Parameters
    ----------
    formalism : str or None
        The version, such as ``"IIT_4_0_2023"``. None keeps the active configuration,
        for which there are no options to change.

    Returns
    -------
    dict[str, Any]
        The options, for ``config.override``.
    """
    return {} if formalism is None else dict(presets.by_name[formalism])


def run_batch[T, R](
    worker: Callable[[T], R],
    items: Iterable[T],
    *,
    total: int | None = None,
    formalism: str | None = None,
    extra_overrides: Mapping[str, Any] | None = None,
    parallel: bool | None = None,
    progress: bool | None = None,
    desc: str | None = None,
    chunksize: int | None = 1,
) -> list[R]:
    """Call a function on each item and return the results in the same order.

    The function runs with ``parallel`` and ``progress_bars`` off, so that only the
    items are divided among processes and at most one progress bar is shown.

    Parameters
    ----------
    worker : callable
        The function, which takes one item. It must be picklable if the items are
        evaluated in parallel.
    items : Iterable
        The items. They are read as they are needed.
    total : int, optional
        The number of items, for the progress bar, if ``items`` has no length.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    extra_overrides : Mapping[str, Any], optional
        Other configuration options to set, such as ``{"shortcircuit_sia": False}``.
    parallel : bool, optional
        Whether to use parallel processes. By default,
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``config.infrastructure.progress_bars`` decides.
    desc : str, optional
        The label of the progress bar.
    chunksize : int, optional
        The largest number of items that are sent to a process at a time (default 1).
        With None, :func:`pyphi.parallel.map_reduce` chooses it.
    """
    overrides: dict[str, Any] = {
        **formalism_preset(presets.canonical(formalism)),
        **(extra_overrides or {}),
        "parallel": False,
        "progress_bars": False,
    }
    parallel = fallback(check_parallel_flag(parallel), config.infrastructure.parallel)
    progress = fallback(
        check_progress_flag(progress), config.infrastructure.progress_bars
    )
    with config.override(**overrides):
        return map_reduce(
            worker,
            items,
            parallel=parallel,
            total=total,
            chunksize=chunksize,
            progress=progress,
            desc=desc,
        )


def same_value(a: Any, b: Any) -> bool:
    """Return whether two values are equal, where NaN is equal to NaN.

    The values in arrays, lists, tuples, mappings and tables are compared in the same
    way.
    """
    if all(isinstance(x, np.ndarray) and x.dtype.kind in "biuf" for x in (a, b)):
        return bool(np.array_equal(a, b, equal_nan=True))
    a, b = (x.tolist() if isinstance(x, np.ndarray) else x for x in (a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(map(same_value, a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return _same_table(a, b) if hasattr(a, "equals") else bool(a == b)


def _same_table(a: Any, b: Any) -> bool:
    """Return whether two tables or series are equal, where missing values are equal."""
    if type(a) is type(b) and not (len(a) or len(b)):
        # Saving a table without rows doesn't keep the types of its columns.
        return list(getattr(a, "columns", ())) == list(getattr(b, "columns", ()))
    return a.equals(b)


def scientific_config(snapshot: ConfigSnapshot | None) -> tuple[Any, Any] | None:
    """Return the parts of a configuration that affect computed values.

    Parameters
    ----------
    snapshot : ConfigSnapshot or None
        The configuration.

    Returns
    -------
    tuple or None
        The ``formalism`` and ``numerics`` layers. The ``infrastructure`` layer is left
        out, so that results computed with, for example, a different number of processes
        can compare equal. None if ``snapshot`` is None.
    """
    if snapshot is None:
        return None
    return (snapshot.formalism, snapshot.numerics)


class ComparedByValue:
    """Makes two results of a class equal if their attributes have the same values.

    This is for dataclasses. NaN is equal to NaN. ``provenance`` is left out, because it
    records when and where a result was computed. The settings in ``config`` count only
    if they affect computed values.
    """

    # The arrays, lists and tables in a result can be changed, so it has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        for name in self.__dataclass_fields__:  # pyright: ignore[reportAttributeAccessIssue]
            mine, theirs = getattr(self, name), getattr(other, name)
            if name == "config":
                mine, theirs = scientific_config(mine), scientific_config(theirs)
            if name != "provenance" and not same_value(mine, theirs):
                return False
        return True
