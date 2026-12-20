"""Shared execution, validation, display, and parameter-axis primitives for
research and experimental workflow drivers.

This internal module provides the single source of truth used by
:mod:`pyphi.sweeps`, :mod:`pyphi.landscape`, :mod:`pyphi.optimization`,
:mod:`pyphi.estimate`, :mod:`pyphi.dynamics`, and
:func:`pyphi.analysis.analyze_trajectory`.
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
    """Return the config override dict for a formalism axis value.

    An explicit version name applies its complete preset; ``None`` (the
    ambient config) applies nothing so user customizations survive.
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
    """Evaluate independent items sequentially or via :func:`pyphi.parallel.map_reduce`.

    Installs the resolved formalism preset and any ``extra_overrides`` once,
    disables nested parallelism (``parallel=False``) and inner progress bars
    (``progress_bars=False``) in both sequential and parallel worker contexts,
    and renders at most one outer progress bar. Sequential execution streams
    ``items`` lazily without materializing them all in memory.

    Parameters
    ----------
    worker : Callable[[T], R]
        Picklable one-argument callable applied to each item.
    items : Iterable[T]
        Items to evaluate in order.
    total : int or None, optional
        Expected item count for progress display when ``items`` is a lazy
        iterable without ``__len__``.
    formalism : str or None, optional
        Canonical formalism version name, or ``None`` for the active config.
    extra_overrides : Mapping[str, Any] or None, optional
        Additional config overrides applied inside the formalism context
        (for example ``{"shortcircuit_sia": False}``).
    parallel : bool or None, optional
        ``None`` defers to ``config.infrastructure.parallel``.
    progress : bool or None, optional
        ``None`` defers to ``config.infrastructure.progress_bars``.
    desc : str or None, optional
        Outer progress bar label.
    chunksize : int or None, optional
        Chunk size passed to ``map_reduce`` when running in parallel.

    Returns
    -------
    list[R]
        Ordered outputs aligned 1:1 with ``items``.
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


def as_integer(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Coerce ``value`` to a Python ``int`` via ``__index__``, rejecting bools.

    Parameters
    ----------
    name : str
        Argument name for error messages.
    value : Any
        Integer-like value (Python ``int`` or NumPy integer).
    minimum : int or None, optional
        Inclusive lower bound to enforce when provided.

    Returns
    -------
    int
        Coerced Python integer.

    Raises
    ------
    TypeError
        If ``value`` is a bool or does not implement ``__index__``.
    ValueError
        If ``minimum`` is given and ``value < minimum``.
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name} must be an integer (got {type(value).__name__}: {value!r})"
        )
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer (got {type(value).__name__}: {value!r})"
        ) from None
    if minimum is not None and number < minimum:
        if minimum == 0:
            raise ValueError(f"{name} must be at least 0 (non-negative), got {number}")
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


def materialize_state(state: Any) -> tuple[Any, ...]:
    """Materialize a state iterable once while preserving ``_StateIndices``."""
    if isinstance(state, tuple):
        return state
    return tuple(state)


def materialize_subset(subset: Any) -> Any:
    """Materialize an iterable subset once so one-shot generators survive reuse."""
    if subset is None or isinstance(subset, (str, tuple)):
        return subset
    return tuple(subset)


def optional_float(value: Any) -> float:
    """Return ``float(value)`` or ``nan`` when ``value`` is ``None``."""
    return math.nan if value is None else float(value)


def optional_margin(value: Any) -> float | None:
    """Return ``float(value)`` or ``None`` when ``value`` is ``None``."""
    return None if value is None else float(value)


def selection_margins(sia: Any) -> dict[str, float | None]:
    """Return the selection margins of a SIA as plain floats or ``None``.

    A margin that the formalism does not define (for example, IIT 3.0 has no
    specified-state margins) is ``None``.
    """
    from pyphi.direction import Direction

    state_margins = getattr(sia, "state_margins", None) or {}
    return {
        "partition": optional_margin(getattr(sia, "partition_margin", None)),
        "cause_state": optional_margin(state_margins.get(Direction.CAUSE)),
        "effect_state": optional_margin(state_margins.get(Direction.EFFECT)),
    }


def same_value(a: Any, b: Any) -> bool:
    """Compare values for equality, treating ``NaN`` as equal to ``NaN``."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def same_mapping(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Compare two string-keyed mappings with NaN-aware value equality."""
    return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)


def scientific_config(snapshot: ConfigSnapshot | None) -> tuple[Any, Any] | None:
    """Extract the scientific layers ``(formalism, numerics)`` from a snapshot.

    Infrastructure settings (parallelism, progress bars, caching, display
    verbosity) do not affect computed values and are excluded from value
    equality comparisons across workflow results.
    """
    if snapshot is None:
        return None
    return (snapshot.formalism, snapshot.numerics)


def append_provenance_section(
    sections: list[Section], provenance: Provenance | None, verbosity: int
) -> tuple[Section, ...]:
    """Append a Provenance display section when ``verbosity >= PROVENANCE``."""
    if verbosity >= PROVENANCE and provenance is not None:
        from pyphi.display.provenance import provenance_section

        sections.append(provenance_section(provenance))
    return tuple(sections)


def validate_weight_index(index: Any, shape: tuple[int, ...]) -> tuple[int, int]:
    """Validate and normalize an ``(i, j)`` entry index for a weight matrix.

    Raises
    ------
    ValueError
        If ``index`` is not a pair, or ``shape`` is not 2-D.
    TypeError
        If either element of ``index`` is not an integer.
    IndexError
        If the entry lies outside ``shape``.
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
    """Picklable scalar or vector → substrate map varying fixed weight entries.

    Defined at module scope rather than as a closure so process-pool backends
    (``landscape_section(..., parallel=True)``, ``optimize(..., parallel=True)``)
    can pickle builders created by :func:`~pyphi.landscape.weight_axis` and
    :func:`~pyphi.optimization.weight_axes`.
    """

    unit_functions: Any
    base: NDArray[Any]
    entries: tuple[tuple[int, int], ...]
    kwargs: dict[str, Any]
    scalar: bool = False

    def __call__(self, theta: Any) -> Any:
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
