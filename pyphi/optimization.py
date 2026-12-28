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
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from pyphi._progress import tqdm
from pyphi._units import as_integer
from pyphi._workflow import UNREACHABLE_ERRORS as _UNREACHABLE
from pyphi._workflow import formalism_preset
from pyphi._workflow import run_batch
from pyphi._workflow import same_value as _same
from pyphi._workflow import scientific_config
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
from pyphi.landscape import _check_quantity
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.serializable import Serializable
from pyphi.substrate_generator import _check_unit_function_kwargs
from pyphi.substrate_generator import build_substrate
from pyphi.sweeps import _quantity_frame
from pyphi.system import System
from pyphi.warnings import PyPhiWarning

# Infinite, because scipy takes candidates with the same finite score for a
# converged population and stops.
_UNREACHABLE_SCORE = math.inf

# For the clamped objectives the caller controls the early stop.
_CLAMPED_QUANTITIES = frozenset({"phi", "normalized_phi"})


def _never_stops_early(quantity: Any) -> bool:
    """Whether candidates are analyzed with ``shortcircuit_sia=False``.

    True for the signed quantities, whose values where φₛ = 0 depend on
    which partition the analysis reports, and for a callable, which can read
    them or the margins.
    """
    return not (isinstance(quantity, str) and quantity in _CLAMPED_QUANTITIES)


def _weight_index(index: Any, shape: tuple[int, ...]) -> tuple[int, int]:
    """Return an entry ``(i, j)`` of a matrix of weights as integers."""
    try:
        i, j = index
    except (TypeError, ValueError):
        raise ValueError(
            f"a weight index must be a pair (i, j) of integers; got {index!r}"
        ) from None
    entry = as_integer("a weight index", i), as_integer("a weight index", j)
    if not all(-size <= k < size for k, size in zip(entry, shape, strict=True)):
        raise IndexError(
            f"weight index {entry} is out of bounds for a weight matrix of shape {shape}"
        )
    return entry


@dataclass(frozen=True)
class _WeightAxes:
    """What :func:`weight_axes` returns. Unlike a nested function, it can be pickled."""

    unit_functions: Any
    weights: NDArray[Any]
    entries: tuple[tuple[int, int], ...]
    kwargs: dict[str, Any]

    def __call__(self, theta: Any) -> Any:
        values = np.atleast_1d(np.asarray(theta, dtype=float))
        if values.shape != (len(self.entries),):
            raise ValueError(
                f"expected a 1-D parameter vector of length {len(self.entries)}; "
                f"got shape {np.shape(theta)}"
            )
        weights = self.weights.copy()
        for entry, value in zip(self.entries, values, strict=True):
            weights[entry] = value
        return build_substrate(self.unit_functions, weights, **self.kwargs)


def weight_axes(
    unit_functions: Any,
    weights: NDArray[Any],
    indices: Sequence[tuple[int, int]],
    **kwargs: Any,
) -> Callable[[NDArray[Any]], Any]:
    """Return a builder that varies connection weights of a substrate.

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
        A function that takes an array with one weight for each entry of ``indices``,
        or a number if there is only one entry, and returns the
        :class:`~pyphi.substrate.Substrate` with these weights. The other weights are
        unchanged.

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
    >>> weights = [[0.0, 0.7], [0.7, 0.0]]
    >>> both = weight_axes("ising", weights, [(0, 1), (1, 0)], temperature=0.5)
    >>> round(pyphi.analyze(both([0.8, 0.9]), (1, 1), compute="sia").phi, 3)
    0.486
    >>> one = weight_axes("ising", weights, [(0, 1)], temperature=0.5)
    >>> section = pyphi.landscape_section(one, (1, 1), [0.4, 0.7, 1.0])
    >>> section.df["phi"].round(3).tolist()
    [0.257, 0.636, 0.482]
    """
    _check_unit_function_kwargs(unit_functions, kwargs)
    weights = np.array(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError(
            "weights must be a matrix (weights[i, j] is the connection from "
            f"unit i to unit j); got an array of shape {weights.shape}"
        )
    entries = tuple(_weight_index(index, weights.shape) for index in indices)
    if not entries:
        raise ValueError("indices must not be empty")
    return _WeightAxes(unit_functions, weights, entries, kwargs)


def _evaluate(
    theta: NDArray[Any],
    *,
    builder: Callable[[NDArray[Any]], Any],
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    quantity: Any,
    skip: bool,
) -> tuple[float, Any]:
    """Return the value and the analysis of a candidate, with the active settings.

    They are NaN and None if its state is unreachable and ``skip`` is true.
    """
    try:
        sia = System(builder(np.asarray(theta)), state, subset=subset).sia()
    except _UNREACHABLE:
        if skip:
            return math.nan, None
        raise
    value: Any = quantity(sia) if callable(quantity) else getattr(sia, quantity)
    return float(value), sia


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
        - ``reachable``: whether the state can be reached. If not, ``objective`` and
          the remaining columns are empty.
        - ``phi``, ``normalized_phi`` and the other columns that describe a system
          analysis in a :class:`~pyphi.sweeps.SweepResult`.
    bounds : list of tuple of float
        The lower and upper bound of each parameter.
    seed : int
        The seed of the search.
    goal : str
        ``"maximize"`` or ``"minimize"``.
    quantity_name : str
        The name of the optimized quantity, or ``"<callable>"`` for a function.
    settings : dict
        The settings of the search: ``backend``, ``popsize``, ``maxiter`` and
        ``tol``.
    n_evaluations : int
        The number of candidates tried.
    n_unreachable : int
        The number of candidates whose state could not be reached.
    config : ConfigSnapshot or None
        The configuration of the analyses.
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

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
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
            sections=tuple(sections),
            compact=(
                f"OptimizationResult({self.goal} {self.quantity_name}: "
                f"{format_value(float(self.best_objective))})"
            ),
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
    if not isinstance(bounds, Iterable):
        raise TypeError(f"bounds must be a list of (low, high) pairs; got {bounds!r}")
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
    quantity: Any = "signed_phi",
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
        What to optimize: ``"signed_phi"`` (the default), ``"phi"``,
        ``"signed_normalized_phi"`` or ``"normalized_phi"``, or a function that takes
        the :class:`~pyphi.formalism.iit4.SystemIrreducibilityAnalysis` of a candidate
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
        If ``seed``, ``popsize`` or ``maxiter`` is not an integer.
    StateUnreachableError
        If the state of a candidate cannot be reached and ``on_unreachable`` is
        ``"raise"``.

    Notes
    -----
    The default quantity, ``"signed_phi"``, is φₛ before a negative value is replaced
    by 0. Its largest value is the largest φₛ, and candidates with φₛ = 0 still
    differ from each other, which shows where to look next. φₛ can jump where another
    partition becomes the minimum partition. ``"signed_normalized_phi"``, which is
    divided by the capacity of that partition, usually does not jump there, but its
    largest value can belong to a candidate with a much lower φₛ than others. The
    notes of :mod:`pyphi.landscape` describe how each quantity changes with a
    parameter.

    With ``"phi"`` and ``"normalized_phi"``, the active ``shortcircuit_sia`` setting
    applies, so an analysis can stop early where φₛ = 0. With other quantities, it
    doesn't (``shortcircuit_sia=False``).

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
    start = time.perf_counter()
    formalism = presets.canonical(formalism)
    if not callable(quantity):
        _check_quantity(quantity, formalism)
    if goal not in ("maximize", "minimize"):
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")
    skip = check_on_unreachable(on_unreachable) == "skip"
    parallel = check_parallel_flag(parallel)
    show = fallback(check_progress_flag(progress), config.infrastructure.progress_bars)
    # The result keeps these numbers, so they must be of a type that can be saved.
    seed = as_integer("seed", seed, minimum=0)
    popsize = as_integer("popsize", popsize, minimum=1)
    maxiter = as_integer("maxiter", maxiter, minimum=0)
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

    _check_inputs(builder, box, state, subset, formalism)
    sign = -1.0 if goal == "maximize" else 1.0  # scipy minimizes
    overrides = {"shortcircuit_sia": False} if _never_stops_early(quantity) else {}
    with config.override(**formalism_preset(formalism), **overrides):
        resolved_config = config.snapshot()
    evaluate = functools.partial(
        _evaluate,
        builder=builder,
        state=state,
        subset=subset,
        quantity=quantity,
        skip=skip,
    )

    candidates: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    # Only the best analysis is kept, since those of all candidates can fill the memory.
    best_params: NDArray[Any] | None = None
    best_value, best_sia = math.nan, None
    generation = 0
    # scipy evaluates the initial population and then one population per
    # generation, each in one call of the objective.
    bar = tqdm(total=maxiter + 1, desc="Optimizing", unit="generation", disable=not show)

    def batch_objective(population: NDArray[Any]) -> NDArray[Any]:
        nonlocal generation, best_params, best_value, best_sia
        # Each column is a candidate.
        thetas = list(population.T)
        outcomes = run_batch(
            evaluate,
            thetas,
            formalism=formalism,
            extra_overrides=overrides,
            parallel=parallel,
            progress=False,
        )
        scores = np.full(len(thetas), _UNREACHABLE_SCORE)
        for member, (theta, (value, sia)) in enumerate(
            zip(thetas, outcomes, strict=True)
        ):
            candidates.append(
                {
                    "eval": len(candidates),
                    "generation": generation,
                    **{f"p{i}": float(parameter) for i, parameter in enumerate(theta)},
                    "objective": value,
                    "reachable": sia is not None,
                }
            )
            records.append({} if sia is None else sia._pandas_record())
            if math.isnan(value):
                continue
            scores[member] = sign * value
            # The first of several equal candidates is kept.
            if best_params is None or scores[member] < sign * best_value:
                best_params, best_value, best_sia = np.array(theta), value, sia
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

    trajectory = pd.concat(
        [pd.DataFrame(candidates), _quantity_frame(records, "sia")], axis=1
    )
    n_unreachable = int(np.count_nonzero(~trajectory["reachable"].to_numpy()))
    if best_params is None:
        warnings.warn(
            f"no candidate has a value, so there is no best one: state {state} "
            f"was unreachable for {n_unreachable} of the {len(trajectory)} candidates. "
            "Try other bounds or a larger popsize",
            PyPhiWarning,
            stacklevel=2,
        )
        best_params = np.asarray(outcome.x, dtype=float)
    with config.override(
        formalism=resolved_config.formalism, numerics=resolved_config.numerics
    ):
        best_substrate = builder(best_params.copy())
        if best_sia is not None:
            best_system = System(best_substrate, state, subset=subset)
            if best_system.fingerprint != best_sia.system_fingerprint:
                raise ValueError(
                    "The builder returned another substrate for the best parameters "
                    "when it was called with them again. It must always return the "
                    "same substrate for the same parameters."
                )

    return OptimizationResult(
        best_params=best_params,
        best_objective=best_value,
        best_substrate=best_substrate,
        best_sia=best_sia,
        trajectory=trajectory,
        bounds=box,
        seed=seed,
        goal=goal,
        quantity_name=quantity if isinstance(quantity, str) else "<callable>",
        settings={
            "backend": "scipy.differential_evolution",
            "popsize": popsize,
            "maxiter": maxiter,
            "tol": tol,
        },
        n_evaluations=len(trajectory),
        n_unreachable=n_unreachable,
        config=resolved_config,
        provenance=Provenance.capture(
            wall_time=time.perf_counter() - start,
            seed=seed,
        ),
    )
