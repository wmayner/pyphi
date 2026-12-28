"""Search for the parameters of a substrate that maximize φₛ.

:func:`optimize` varies parameters such as connection weights within bounds,
analyzes a system for each combination that it tries, and returns the best one
with a table of all of them. It can also minimize, or use another number that is
computed from the analysis. To see how φₛ changes along a single parameter, use
:mod:`pyphi.landscape`.

The parameters are defined by a *builder*, a function that takes an array of
numbers and returns the :class:`~pyphi.substrate.Substrate` for them.
:func:`weight_axes` makes a builder that varies chosen connection weights. Any
other function can be used too, as in the example for :func:`optimize`.
"""

from __future__ import annotations

import contextlib
import functools
import math
import time
import warnings
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyphi._progress import tqdm
from pyphi._units import as_integer
from pyphi._workflow import UNREACHABLE_ERRORS as _UNREACHABLE
from pyphi._workflow import WeightAxis
from pyphi._workflow import append_provenance_section
from pyphi._workflow import formalism_preset
from pyphi._workflow import materialize_state
from pyphi._workflow import materialize_subset
from pyphi._workflow import optional_float as _optional_float
from pyphi._workflow import run_batch
from pyphi._workflow import same_value as _same
from pyphi._workflow import scientific_config
from pyphi._workflow import validate_weight_index as _weight_index
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf import presets
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.landscape import _QUANTITIES
from pyphi.landscape import _analyze
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.serializable import Serializable
from pyphi.warnings import PyPhiWarning

# Infinite, because scipy takes candidates with the same finite score for a
# converged population and stops.
_UNREACHABLE_SCORE = math.inf

# For the clamped objectives the caller controls the early stop.
_CLAMPED_QUANTITIES = frozenset({"phi", "normalized_phi"})

# The columns of a trajectory row that describe the selection behind the
# objective.
_SELECTION_COLUMNS = (
    "partition",
    "cause_state",
    "effect_state",
    "partition_margin",
    "cause_state_margin",
    "effect_state_margin",
)


def _evaluates_every_partition(quantity: Any) -> bool:
    """Whether candidates are analyzed with ``shortcircuit_sia=False``.

    True for the signed quantities, whose values where φₛ = 0 depend on
    which partition the analysis reports, and for a callable, which can read
    them or the margins.
    """
    return not (isinstance(quantity, str) and quantity in _CLAMPED_QUANTITIES)


def weight_axes(
    unit_functions: Any,
    weights: NDArray[Any],
    indices: Sequence[tuple[int, int]],
    **kwargs: Any,
) -> Callable[[NDArray[Any]], Any]:
    """Return a builder that varies several connection weights of a substrate.

    For a single weight, use :func:`pyphi.landscape.weight_axis`.

    Parameters
    ----------
    unit_functions : str, callable, or iterable of either
        How each unit's input determines its probability of being ON, as in
        :func:`pyphi.substrate_generator.build_substrate`.
    weights : array_like
        The square matrix of weights. ``weights[i, j]`` is the weight of the
        connection from unit ``i`` to unit ``j``.
    indices : sequence of tuple of int
        The entries ``(i, j)`` to vary, in the order of the parameters.
    **kwargs : Any
        Parameters of the unit functions, such as ``temperature``.

    Returns
    -------
    callable
        A function that takes an array with one weight for each entry of ``indices``
        and returns the :class:`~pyphi.substrate.Substrate` with these weights. The
        other weights are unchanged.

    Raises
    ------
    ValueError
        If ``indices`` is empty or contains something other than pairs, or
        ``weights`` is not a matrix.
    TypeError
        If ``indices`` does not contain integers, or no unit function takes one of
        the keyword arguments.
    IndexError
        If an entry of ``indices`` is outside ``weights``.

    Notes
    -----
    With a weight of exactly 0, there is no connection. If the system is then not
    strongly connected, ``signed_phi`` is 0, although it can be negative for weights
    just above and below.

    Examples
    --------
    >>> import pyphi
    >>> from pyphi.substrate_generator import ising
    >>> weights = [[0.0, 0.7], [0.7, 0.0]]
    >>> builder = weight_axes(
    ...     [ising.probability] * 2, weights, [(0, 1), (1, 0)], temperature=0.5
    ... )
    >>> round(pyphi.analyze(builder([0.8, 0.9]), (1, 1), compute="sia").phi, 3)
    0.486
    """
    from pyphi.substrate_generator import _check_unit_function_kwargs

    _check_unit_function_kwargs(unit_functions, kwargs)
    base = np.array(weights, dtype=float)
    entries = tuple(_weight_index(index, base.shape) for index in indices)
    if not entries:
        raise ValueError("indices must not be empty")
    return WeightAxis(
        unit_functions=unit_functions,
        base=base,
        entries=entries,
        kwargs=dict(kwargs),
    )


def _objective_value(sia: Any, objective: Any) -> float:
    """The natural (maximization-convention) objective scalar for one SIA."""
    if callable(objective):
        value: Any = objective(sia)
        return float(value)
    try:
        value = getattr(sia, objective)
    except AttributeError:
        raise ValueError(
            f"quantity {objective!r} is not available on "
            f"{type(sia).__name__}; choose a quantity the requested "
            f"formalism provides (e.g. quantity='phi')"
        ) from None
    return _optional_float(value)


def _eval_one(
    theta: NDArray[Any],
    *,
    builder: Callable[[NDArray[Any]], Any],
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
    quantity: Any,
    skip: bool = True,
    apply_context: bool = True,
) -> dict[str, Any]:
    """Evaluate one candidate; unreachable states are penalized when ``skip`` is True.

    ``theta`` is first-positional and the rest keyword-only so a
    ``functools.partial`` over the fixed arguments is a picklable one-argument
    worker for ``map_reduce``.

    The analysis evaluates every system partition unless ``quantity`` names a
    clamped value (see :func:`_evaluates_every_partition`). When called through
    :func:`_eval_batch`, the resolved configuration context is already active
    and ``apply_context=False`` avoids redundant per-candidate overrides.
    """
    try:
        row, sia = _analyze(
            builder(np.asarray(theta)),
            state,
            subset,
            formalism,
            every_partition=_evaluates_every_partition(quantity),
            apply_context=apply_context,
        )
    except _UNREACHABLE:
        if not skip:
            raise
        return {
            "objective": math.nan,
            "reachable": False,
            "partition": None,
            "cause_state": None,
            "effect_state": None,
            "partition_margin": math.nan,
            "cause_state_margin": math.nan,
            "effect_state_margin": math.nan,
            "_sia": None,
        }
    # Selection margins and state specifications exist only on IIT 4.0
    # SIAs; other formalisms' rows carry None/NaN in those columns.
    return {
        "objective": _objective_value(sia, quantity),
        "reachable": True,
        **{column: row[column] for column in _SELECTION_COLUMNS},
        "_sia": sia,
    }


@dataclass(frozen=True, eq=False, repr=False)
class OptimizationResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The best parameters that a search found, and every candidate it tried.

    Returned by :func:`optimize`.

    Attributes
    ----------
    best_params : numpy.ndarray
        The parameters of the best candidate.
    best_objective : float
        Its value of the optimized quantity.
    best_substrate : Substrate
        The substrate with these parameters.
    best_sia : SystemIrreducibilityAnalysis or None
        Its analysis. The margins show how close other partitions and states came to
        being selected.
    trajectory : pandas.DataFrame
        One row per candidate, in the order they were tried. The columns are:

        - ``eval``, ``generation``: the number of the candidate and of its
          generation, both counted from 0.
        - ``p0``, ``p1`` and so on: the parameters.
        - ``objective``: the optimized quantity.
        - ``reachable``: whether the state can be reached. If not, the remaining
          columns and ``objective`` are empty.
        - ``partition``, ``cause_state``, ``effect_state``: the minimum partition
          and the specified states.
        - ``partition_margin``, ``cause_state_margin``, ``effect_state_margin``:
          how far the next best candidate for each was from being selected.
    bounds : list of tuple of float
        The lower and upper bound of each parameter.
    seed : int
        The seed of the search.
    goal : str
        ``"maximize"`` or ``"minimize"``.
    quantity_name : str
        The name of the optimized quantity, or ``"<callable>"`` for a function.
    settings : dict
        The settings of the search (``backend``, ``popsize``, ``maxiter``, ``tol``)
        and how the best candidate was selected (``selection``,
        ``verified_mip_search``).
    config_snapshot : dict
        The numerical precision, the version of IIT and the value of
        ``shortcircuit_sia`` in the analyses.
    n_evaluations : int
        The number of candidates tried.
    n_unreachable : int
        The number of candidates whose state could not be reached.
    config : ConfigSnapshot or None
        The full configuration of the analyses.
    provenance : Provenance or None
        The software, the machine and the running time.

    Notes
    -----
    If the state could not be reached with any candidate, ``best_sia`` is ``None``
    and ``best_objective`` is ``NaN``.
    """

    best_params: NDArray[Any]
    best_objective: float
    best_substrate: Any
    best_sia: Any
    trajectory: pd.DataFrame
    bounds: list[tuple[float, float]]
    seed: int
    goal: str
    quantity_name: str
    settings: dict[str, Any]
    config_snapshot: dict[str, Any]
    n_evaluations: int
    n_unreachable: int
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # Mutable arrays and DataFrames make optimization results unhashable.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # The generated dataclass __eq__ would compare ``best_params`` and
        # ``trajectory`` with ``==``, which yields elementwise results whose
        # truth values raise. ``provenance`` is metadata and excluded.
        if not isinstance(other, OptimizationResult):
            return NotImplemented
        return (
            np.array_equal(self.best_params, other.best_params)
            and self.trajectory.equals(other.trajectory)
            # NaN when no candidate was reachable; such results are equal.
            and _same(self.best_objective, other.best_objective)
            and self.best_substrate == other.best_substrate
            and self.best_sia == other.best_sia
            and self.bounds == other.bounds
            and self.seed == other.seed
            and self.goal == other.goal
            and self.quantity_name == other.quantity_name
            and self.settings == other.settings
            and self.config_snapshot == other.config_snapshot
            and self.n_evaluations == other.n_evaluations
            and self.n_unreachable == other.n_unreachable
            and scientific_config(self.config) == scientific_config(other.config)
        )

    @property
    def df(self) -> pd.DataFrame:
        """The table of candidates. The same table as ``trajectory``."""
        return self.trajectory

    def _to_pandas(self) -> pd.DataFrame:
        return self.trajectory.copy()

    def plot(self, **kwargs: Any) -> Any:
        """Plot the candidates and the best value so far, in the order they were tried.

        Parameters
        ----------
        **kwargs : Any
            Options of :func:`pyphi.visualize.plot_optimization`, such as
            ``show_population=False`` to leave out the individual candidates.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
        """
        from pyphi.visualize import plot_optimization

        return plot_optimization(self, **kwargs)

    def _describe(self, verbosity: int) -> Description:
        params = ", ".join(format_value(float(p)) for p in self.best_params)
        rows = [
            Row("Goal", f"{self.goal} {self.quantity_name}"),
            Row("Best objective", self.best_objective),
            Row(
                "Selection",
                "Best sampled candidate"
                if self.best_sia is not None
                else "No reachable candidate",
            ),
            Row("Best parameters", f"({params})"),
            Row("Evaluations", self.n_evaluations),
            Row("Unreachable", self.n_unreachable),
            Row("Seed", self.seed),
        ]
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="OptimizationResult",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=(
                f"OptimizationResult({self.goal} {self.quantity_name}: "
                f"{format_value(float(self.best_objective))})"
            ),
        )


def _eval_batch(
    builder: Callable[[NDArray[Any]], Any],
    thetas: list[NDArray[Any]],
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
    quantity: Any,
    parallel: bool,
    *,
    skip: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate a whole population, sequentially or through ``map_reduce``.

    Delegates to :func:`pyphi._workflow.run_batch` with one level of
    parallelism (outer ``map_reduce``, inner ``parallel=False`` and
    ``progress_bars=False``). Neither branch draws a progress bar;
    :func:`optimize` draws one over generations.
    """
    extra_overrides = (
        {"shortcircuit_sia": False} if _evaluates_every_partition(quantity) else None
    )
    cell_fn = functools.partial(
        _eval_one,
        builder=builder,
        state=state,
        subset=subset,
        formalism=formalism,
        quantity=quantity,
        skip=skip,
        apply_context=False,
    )
    return run_batch(
        cell_fn,
        thetas,
        formalism=formalism,
        extra_overrides=extra_overrides,
        parallel=parallel,
        progress=False,
        chunksize=1,
    )


def _without_repeats(
    objective: Callable[[NDArray[Any]], NDArray[Any]],
) -> Callable[[NDArray[Any]], NDArray[Any]]:
    """Answer a repeated request for a population from memory.

    scipy asks for the scores of a population a second time if none of them was
    finite.
    """
    last: tuple[NDArray[Any], NDArray[Any]] | None = None

    def scores_of(population: NDArray[Any]) -> NDArray[Any]:
        nonlocal last
        if last is not None and np.array_equal(population, last[0]):
            scores, last = last[1], None
            return scores
        scores = objective(population)
        last = (population.copy(), scores) if np.all(np.isinf(scores)) else None
        return scores

    return scores_of


def _validate_bounds(
    bounds: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Validate and normalize a non-empty sequence of finite ``(low, high)`` pairs."""
    box: list[tuple[float, float]] = []
    for entry in bounds:
        try:
            lo_raw, hi_raw = entry
        except (TypeError, ValueError):
            raise ValueError(
                f"each bound must be a (low, high) pair; got {entry!r}"
            ) from None
        lo, hi = float(lo_raw), float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(
                f"each bound must satisfy finite low <= high; got ({lo!r}, {hi!r})"
            )
        box.append((lo, hi))
    if not box:
        raise ValueError("bounds must not be empty")
    return box


def _check_inputs(
    builder: Callable[[NDArray[Any]], Any],
    box: list[tuple[float, float]],
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
) -> None:
    """Build the substrate at the midpoint of ``box`` and the candidate system
    on it, so a wrong bounds length, state or subset raises its own error
    before the search starts rather than inside the optimizer.

    An unreachable state at the midpoint is not an input error: the search
    handles unreachable candidates according to ``on_unreachable``.
    """
    from pyphi.system import System

    midpoint = np.array([(lo + hi) / 2 for lo, hi in box])
    try:
        substrate = builder(midpoint)
    except (ValueError, TypeError, IndexError) as error:
        raise ValueError(
            f"builder could not build a substrate from the midpoint of bounds "
            f"({len(box)} parameters): {error}"
        ) from error
    with presets.use(formalism), contextlib.suppress(*_UNREACHABLE):
        System(substrate, state, subset=subset)


def optimize(
    builder: Callable[[NDArray[Any]], Any],
    state: tuple[int, ...],
    bounds: Sequence[tuple[float, float]],
    *,
    seed: int,
    quantity: Any = "signed_normalized_phi",
    goal: str = "maximize",
    x0: NDArray[Any] | None = None,
    popsize: int = 15,
    maxiter: int = 100,
    tol: float = 0.01,
    subset: Sequence[int] | None = None,
    formalism: str | None = None,
    on_unreachable: str = "skip",
    parallel: bool | None = None,
    progress: bool | None = None,
) -> OptimizationResult:
    """Search for the substrate parameters that maximize φₛ or another quantity.

    By default, the *normalized* φₛ is maximized. It usually changes more smoothly
    with the parameters, but the result can have a much lower φₛ than other
    candidates that were tried. For the largest φₛ itself, use ``quantity="phi"``
    (see Notes).

    The search is :func:`scipy.optimize.differential_evolution`. It starts from
    random candidates within the bounds and combines the better ones to propose
    others. It returns the best candidate that it tried, which need not be the best
    possible. Repeat the search with other seeds, or with a larger ``popsize`` or
    ``maxiter``, to see whether the result changes.

    Parameters
    ----------
    builder : callable
        A function that takes a one-dimensional array of parameters and returns a
        :class:`~pyphi.substrate.Substrate`. :func:`~pyphi.optimization.weight_axes`
        makes one that varies connection weights. It must give the same substrate
        each time it is called with the same parameters.
    state : sequence
        The state of the substrate, the same for every candidate.
    bounds : sequence of tuple of float
        The lower and upper bound of each parameter, as ``(low, high)``.
    seed : int
        The seed of the random numbers, at least 0. The same seed gives the same
        result.
    quantity : str or callable, optional
        What to optimize: ``"phi"``, ``"normalized_phi"``, ``"signed_phi"`` or
        ``"signed_normalized_phi"`` (the default), or a function that takes the
        :class:`~pyphi.formalism.iit4.SystemIrreducibilityAnalysis` of a candidate
        and returns a number, or ``NaN`` to rule the candidate out. IIT 3.0 has only
        ``"phi"``, which then has to be given.
    goal : {"maximize", "minimize"}, optional
        Whether to look for the largest value (the default) or the smallest.
    x0 : array_like, optional
        Parameters within ``bounds`` to include in the first generation, such as the
        best ones known.
    popsize : int, optional
        The number of candidates per generation for each parameter, 15 by default.
        A generation has at least 5 candidates.
    maxiter : int, optional
        The largest number of generations after the first, 100 by default. The
        search analyzes up to ``popsize × (number of parameters) × (maxiter + 1)``
        candidates.
    tol : float, optional
        The search stops early when the candidates that it keeps have nearly the
        same value: when the standard deviation is at most ``tol`` times the size of
        the mean. The default is 0.01.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a candidate whose state cannot be reached: rank it below all
        others and continue (the default), or raise an error.
    parallel : bool, optional
        Whether to analyze the candidates of a generation in parallel processes. By
        default, ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar, which advances once per generation. By
        default, ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    OptimizationResult
        The best parameters (``best_params``), the value reached
        (``best_objective``), the substrate and its analysis (``best_substrate``,
        ``best_sia``), and the table of all candidates (``trajectory``). If no
        candidate was reachable, there is a warning, and the value is ``NaN``.

    Raises
    ------
    ValueError
        If an argument is unknown or out of range, this version of IIT does not
        define ``quantity``, ``builder`` does not accept ``len(bounds)`` parameters,
        ``state`` or ``subset`` does not fit the substrate, or ``builder`` returns
        different substrates for the same parameters.
    TypeError
        If ``seed``, ``popsize`` or ``maxiter`` is not an integer, or ``quantity``
        is neither a name nor a function.
    StateUnreachableError
        If the state of a candidate cannot be reached and ``on_unreachable`` is
        ``"raise"``.

    Notes
    -----
    The default quantity, ``"signed_normalized_phi"``, is φₛ divided by the capacity
    of the minimum partition, before a negative value is replaced by 0. Candidates
    with φₛ = 0 therefore still differ from each other, which shows where to look
    next, and the value usually does not jump where another partition becomes the
    minimum partition. φₛ can jump there, so two candidates with nearly the same
    normalized value can differ in φₛ by a factor of 2 or more. The notes of
    :mod:`pyphi.landscape` describe how each quantity changes with a parameter.

    With ``"phi"`` and ``"normalized_phi"``, the active ``shortcircuit_sia`` setting
    applies, so an analysis can stop early where φₛ = 0. With other quantities, every
    partition is evaluated (``shortcircuit_sia=False``).

    Examples
    --------
    Two units copy each other. The parameters are the probabilities that each of
    them fails to:

    >>> import pyphi
    >>> def copy_each_other(noise):
    ...     a, b = noise
    ...     # One row for each of the states (0, 0), (1, 0), (0, 1) and (1, 1).
    ...     return pyphi.Substrate([[a, b], [a, 1 - b], [1 - a, b], [1 - a, 1 - b]])
    >>> bounds = [(0.05, 0.45), (0.05, 0.45)]
    >>> result = optimize(copy_each_other, (1, 1), bounds, seed=0, popsize=5, maxiter=5)
    >>> round(result.best_objective, 1)
    0.5
    """
    from scipy.optimize import differential_evolution

    start = time.perf_counter()
    if isinstance(quantity, str) and quantity not in _QUANTITIES:
        raise ValueError(
            f"unknown quantity {quantity!r}; expected one of "
            f"{', '.join(sorted(_QUANTITIES))}, or a callable"
        )
    if not (isinstance(quantity, str) or callable(quantity)):
        raise TypeError(
            "quantity must be a quantity name or callable; "
            f"got {type(quantity).__name__}"
        )
    formalism = presets.canonical(formalism)
    if goal not in ("maximize", "minimize"):
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")
    on_unreachable_mode = check_on_unreachable(on_unreachable)
    skip_unreachable = on_unreachable_mode == "skip"
    # Coerced before the search: the seed is recorded on the result, and the
    # budget is saved with it, so neither may be a type that fails afterwards.
    seed = as_integer("seed", seed)
    if seed < 0:
        raise ValueError(f"seed must be non-negative (got {seed})")
    popsize = as_integer("popsize", popsize, minimum=1)
    maxiter = as_integer("maxiter", maxiter)
    if maxiter < 0:
        raise ValueError(f"maxiter must be non-negative (got {maxiter})")
    tol = float(tol)
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"tol must be non-negative and finite (got {tol!r})")

    box = _validate_bounds(bounds)
    if x0 is not None:
        x0_arr = np.asarray(x0, dtype=float)
        if (
            x0_arr.ndim != 1
            or len(x0_arr) != len(box)
            or not np.all(np.isfinite(x0_arr))
        ):
            raise ValueError(
                f"x0 must be a finite 1-D vector of length {len(box)}; "
                f"got shape {x0_arr.shape}"
            )
        x0 = x0_arr

    state_arg = materialize_state(state)
    subset_arg = materialize_subset(subset)
    _check_inputs(builder, box, state_arg, subset_arg, formalism)
    sign = -1.0 if goal == "maximize" else 1.0  # DE minimizes sign*objective
    show = fallback(check_progress_flag(progress), config.infrastructure.progress_bars)
    use_parallel = fallback(
        check_parallel_flag(parallel), config.infrastructure.parallel
    )
    quantity_name = quantity if isinstance(quantity, str) else "<callable>"

    every_partition = _evaluates_every_partition(quantity)
    extra_overrides = {"shortcircuit_sia": False} if every_partition else {}
    # Read inside the resolved configuration context where candidates run.
    with config.override(**formalism_preset(formalism), **extra_overrides):
        resolved_config = config.snapshot()
        config_snapshot = {
            "precision": resolved_config.numerics.precision,
            "formalism": resolved_config.formalism.iit.version,
            "shortcircuit_sia": resolved_config.formalism.iit.shortcircuit_sia,
        }

    rows: list[dict[str, Any]] = []
    # Only the best candidate's SIA is retained; keeping every candidate's
    # full SIA would grow memory linearly with the number of evaluations.
    best_index: int | None = None
    best_value = 0.0
    best_sia_seen: Any = None
    generation = 0
    # scipy evaluates the initial population and then one population per
    # generation, each in one call of the objective.
    bar = tqdm(total=maxiter + 1, desc="Optimizing", unit="generation", disable=not show)

    def batch_objective(population: NDArray[Any]) -> NDArray[Any]:
        nonlocal generation, best_index, best_value, best_sia_seen
        # scipy hands a (D, S) matrix under vectorized=True.
        thetas = [population[:, i] for i in range(population.shape[1])]
        evaluated = _eval_batch(
            builder,
            thetas,
            state_arg,
            subset_arg,
            formalism,
            quantity,
            use_parallel,
            skip=skip_unreachable,
        )
        scores = np.full(len(evaluated), _UNREACHABLE_SCORE)
        for member, (theta, row) in enumerate(zip(thetas, evaluated, strict=True)):
            record = {
                "eval": len(rows),
                "generation": generation,
                **{f"p{d}": float(theta[d]) for d in range(len(theta))},
                "objective": row["objective"],
                "reachable": row["reachable"],
                "partition": row["partition"],
                "cause_state": row["cause_state"],
                "effect_state": row["effect_state"],
                "partition_margin": row["partition_margin"],
                "cause_state_margin": row["cause_state_margin"],
                "effect_state_margin": row["effect_state_margin"],
            }
            rows.append(record)
            value = record["objective"]
            if value is None or math.isnan(float(value)):
                continue
            scores[member] = sign * float(value)
            if best_index is None or scores[member] < sign * best_value:
                best_index = len(rows) - 1
                best_value = float(value)
                best_sia_seen = row["_sia"]
        generation += 1
        bar.update(1)
        return scores

    # scipy replaces an exception raised by the objective with its own
    # RuntimeError about the map-like callable; keep the original to re-raise.
    failures: list[Exception] = []

    def checked_objective(population: NDArray[Any]) -> NDArray[Any]:
        try:
            return batch_objective(population)
        except Exception as error:
            failures.append(error)
            raise

    try:
        outcome = differential_evolution(
            _without_repeats(checked_objective),
            box,
            rng=np.random.default_rng(seed),
            maxiter=maxiter,
            popsize=popsize,
            tol=tol,
            x0=x0,
            vectorized=True,
            updating="deferred",
            polish=False,
            workers=1,
        )
    except Exception:
        if failures:
            raise failures[0] from None
        raise
    finally:
        bar.close()

    trajectory = pd.DataFrame(rows)
    n_unreachable = int(np.count_nonzero(~trajectory["reachable"].to_numpy()))
    # Derive the best from the logged evaluations (not `outcome`) so
    # best_params / best_sia / best_objective stay mutually consistent and
    # match the table. The running best skips NaN (unreachable) rows and
    # keeps the first occurrence on exact ties; the default RangeIndex makes
    # `best_index` line up with the trajectory rows.
    param_cols = [f"p{d}" for d in range(len(box))]
    if best_index is not None:
        best_row = best_index
        best_objective = best_value
        best_params = trajectory.iloc[best_row][param_cols].to_numpy(dtype=float)
        best_sia = best_sia_seen
    else:
        warnings.warn(
            f"no candidate has a value, so there is no best one: state {state_arg} "
            f"was unreachable for {n_unreachable} of the {len(trajectory)} candidates. "
            "Try other bounds or a larger popsize",
            PyPhiWarning,
            stacklevel=2,
        )
        best_objective = math.nan
        best_params = np.asarray(outcome.x, dtype=float)
        best_sia = None
    # Rebuild under the same scientific settings as the workers and
    # independently verify the selected SIA. A stochastic builder must
    # never silently attach a new substrate to a previous evaluation.
    with config.override(
        formalism=resolved_config.formalism, numerics=resolved_config.numerics
    ):
        best_substrate = builder(best_params.copy())
        if best_sia is not None:
            _, verified = _analyze(
                best_substrate,
                state_arg,
                subset_arg,
                formalism,
                every_partition=every_partition,
                apply_context=False,
            )
            if (
                verified.system_fingerprint != best_sia.system_fingerprint
                or verified != best_sia
            ):
                raise ValueError(
                    "The winning candidate changed on re-evaluation. "
                    "Use a deterministic substrate builder."
                )
            best_sia = verified

    return OptimizationResult(
        best_params=best_params,
        best_objective=float(best_objective),
        best_substrate=best_substrate,
        best_sia=best_sia,
        trajectory=trajectory,
        bounds=box,
        seed=seed,
        goal=goal,
        quantity_name=quantity_name,
        settings={
            "backend": "scipy.differential_evolution",
            "selection": "best_sampled" if best_sia is not None else "unreachable",
            "verified_mip_search": resolved_config.formalism.iit.mip_search
            if best_sia is not None
            else None,
            "popsize": popsize,
            "maxiter": maxiter,
            "tol": tol,
        },
        config_snapshot=config_snapshot,
        n_evaluations=len(trajectory),
        n_unreachable=n_unreachable,
        config=resolved_config,
        provenance=Provenance.capture(
            wall_time=time.perf_counter() - start,
            seed=seed,
        ),
    )
