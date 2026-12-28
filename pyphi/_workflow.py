"""Functions shared by the analyses that repeat a computation for many inputs.

:mod:`pyphi.sweeps`, :mod:`pyphi.landscape`, :mod:`pyphi.optimization`,
:mod:`pyphi.estimate`, :mod:`pyphi.dynamics`, :mod:`pyphi.matching` and
:func:`pyphi.analysis.analyze_trajectory` use them, so that their options for
parallel processes, progress bars and versions of IIT work alike.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions
from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf import presets
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import PROVENANCE
from pyphi.display import Section
from pyphi.provenance import Provenance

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
        The items. Without parallel processes, they are read one at a time.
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
        The number of items that are sent to a process at a time. None lets
        :func:`pyphi.parallel.map_reduce` choose.
    """
    formalism = presets.canonical(formalism)
    use_parallel = fallback(
        check_parallel_flag(parallel), config.infrastructure.parallel
    )
    show_progress = fallback(
        check_progress_flag(progress), config.infrastructure.progress_bars
    )
    if isinstance(items, Sequence) and not items:
        return []

    overrides: dict[str, Any] = {
        **formalism_preset(formalism),
        **(dict(extra_overrides) if extra_overrides else {}),
        "parallel": False,
        "progress_bars": False,
    }
    if use_parallel:
        materialized = items if isinstance(items, Sequence) else list(items)
        if not materialized:
            return []
        if len(materialized) > 1:
            import pyphi.parallel

            with config.override(**overrides):
                results = pyphi.parallel.map_reduce(
                    worker,
                    materialized,
                    parallel=True,
                    ordered=True,
                    reduce_func=list,
                    progress=show_progress,
                    desc=desc,
                    chunksize=chunksize,
                )
            if len(results) != len(materialized):
                raise AssertionError(
                    "map_reduce reducer flattened batch results; expected one per item"
                )
            return results
        items = materialized

    with config.override(**overrides):
        if show_progress:
            iterator: Iterable[T] = tqdm(items, total=total, desc=desc)
        else:
            iterator = items
        return [worker(item) for item in iterator]


def materialize_state(state: Any) -> tuple[Any, ...]:
    """Return a state as a tuple, so that it can be used more than once.

    A tuple is returned as it is. This matters for the subclass of tuple that marks a
    state as already converted to indices.
    """
    if isinstance(state, tuple):
        return state
    return tuple(state)


def materialize_subset(subset: Any) -> Any:
    """Return a set of units as a tuple, so that it can be used more than once.

    None, a string and a tuple are returned as they are.
    """
    if subset is None or isinstance(subset, (str, tuple)):
        return subset
    return tuple(subset)


def optional_float(value: Any) -> float:
    """Return ``value`` as a float, or NaN if it is None."""
    return math.nan if value is None else float(value)


def optional_margin(value: Any) -> float | None:
    """Return ``value`` as a float, or None if it is None."""
    return None if value is None else float(value)


def selection_margins(sia: Any) -> dict[str, float | None]:
    """Return how far the choices behind φₛ are from changing.

    Parameters
    ----------
    sia : SystemIrreducibilityAnalysis
        The analysis of the system.

    Returns
    -------
    dict[str, float or None]
        The difference to the next best alternative for the minimum partition
        (``"partition"``) and for the specified cause and effect states
        (``"cause_state"`` and ``"effect_state"``). None where the analysis has no
        such difference. IIT 3.0 has none for the states, for example.
    """
    from pyphi.direction import Direction

    state_margins = getattr(sia, "state_margins", None) or {}
    return {
        "partition": optional_margin(getattr(sia, "partition_margin", None)),
        "cause_state": optional_margin(state_margins.get(Direction.CAUSE)),
        "effect_state": optional_margin(state_margins.get(Direction.EFFECT)),
    }


def same_value(a: Any, b: Any) -> bool:
    """Return whether two values are equal, where NaN is equal to NaN."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def same_mapping(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return whether two mappings have the same keys and values.

    NaN is equal to NaN, as in :func:`same_value`.
    """
    return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)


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


def append_provenance_section(
    sections: list[Section], provenance: Provenance | None, verbosity: int
) -> tuple[Section, ...]:
    """Return the sections of a summary, with one on how it was computed if asked for.

    Parameters
    ----------
    sections : list[Section]
        The other sections. The new one is appended to this list.
    provenance : Provenance or None
        When, how and with which versions the result was computed.
    verbosity : int
        The level of detail. The section is added at level 4, the highest value of
        ``config.infrastructure.repr_verbosity``.
    """
    if verbosity >= PROVENANCE and provenance is not None:
        from pyphi.display.provenance import provenance_section

        sections.append(provenance_section(provenance))
    return tuple(sections)


def validate_weight_index(index: Any, shape: tuple[int, ...]) -> tuple[int, int]:
    """Return the row and the column of an entry of a weight matrix, as integers.

    Parameters
    ----------
    index : tuple[int, int]
        The entry ``(i, j)``, for the connection from unit i to unit j. Negative values
        count from the end, and are returned unchanged.
    shape : tuple[int, ...]
        The shape of the matrix.

    Raises
    ------
    ValueError
        If ``index`` is not a pair, or ``shape`` is not that of a matrix.
    TypeError
        If ``index`` does not contain integers.
    IndexError
        If the entry is outside the matrix.
    """
    if len(shape) != 2:
        raise ValueError(
            "weights must be a matrix (weights[i, j] is the connection from "
            f"unit i to unit j); got an array of shape {shape}"
        )
    try:
        i, j = index
    except (TypeError, ValueError):
        raise ValueError(
            f"a weight index must be a pair (i, j) of integers; got {index!r}"
        ) from None
    if isinstance(i, (bool, np.bool_)) or isinstance(j, (bool, np.bool_)):
        raise TypeError(
            f"a weight index must be a pair (i, j) of integers; got {index!r}"
        )
    try:
        entry = (operator.index(i), operator.index(j))
    except TypeError:
        raise TypeError(
            f"a weight index must be a pair (i, j) of integers; got {index!r}"
        ) from None
    for position, size in zip(entry, shape, strict=True):
        if not -size <= position < size:
            raise IndexError(
                f"weight index {entry} is out of bounds for a weight matrix of "
                f"shape {shape}"
            )
    return entry


@dataclass(frozen=True)
class WeightAxis:
    """Makes the substrate that has given values for some of its connection weights.

    :func:`pyphi.landscape.weight_axis` and :func:`pyphi.optimization.weight_axes` return
    one. Call it with the weights to get a :class:`~pyphi.substrate.Substrate`. It is
    picklable, so it can be used with ``parallel=True``.

    Attributes
    ----------
    unit_functions : str, callable, or iterable of either
        How each unit's input determines its probability of being ON, as in
        :func:`pyphi.substrate_generator.build_substrate`.
    base : numpy.ndarray
        The matrix of weights. ``base[i, j]`` is the weight of the connection from unit
        i to unit j.
    entries : tuple[tuple[int, int], ...]
        The entries of ``base`` that are replaced.
    kwargs : dict[str, Any]
        The parameters of the unit functions, such as ``temperature``.
    scalar : bool
        Whether it takes a single weight rather than an array of them.
    """

    unit_functions: Any
    base: NDArray[Any]
    entries: tuple[tuple[int, int], ...]
    kwargs: dict[str, Any]
    scalar: bool = False

    def __call__(self, theta: Any) -> Any:
        """Return the substrate with the given weights.

        Parameters
        ----------
        theta : float or array_like
            The weights, in the order of ``entries``.

        Raises
        ------
        ValueError
            If the number of weights is not the number of entries.
        """
        from pyphi.substrate_generator import build_substrate

        varied = self.base.copy()
        if self.scalar:
            arr = np.asarray(theta, dtype=float)
            if arr.ndim == 0:
                value = float(arr)
            elif arr.ndim == 1 and len(arr) == 1:
                value = float(arr[0])
            else:
                raise ValueError(
                    "expected a scalar or length-1 parameter vector; "
                    f"got shape {arr.shape}"
                )
            varied[self.entries[0]] = value
        else:
            values = np.asarray(theta, dtype=float)
            if values.ndim == 0 and len(self.entries) == 1:
                values = values.reshape(1)
            if values.ndim != 1 or len(values) != len(self.entries):
                raise ValueError(
                    f"expected a 1-D parameter vector of length {len(self.entries)}; "
                    f"got shape {values.shape}"
                )
            for (i, j), value in zip(self.entries, values, strict=True):
                varied[i, j] = value
        return build_substrate(self.unit_functions, varied, **self.kwargs)
