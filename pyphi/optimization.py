"""Black-box optimization of IIT quantities over substrate parameters.

Where :mod:`pyphi.landscape` analyzes the φ landscape along one axis, this
module searches it: :func:`optimize` runs a seeded population method over a
bounded box of connection weights, looking for a substrate that maximizes an
IIT quantity — by default the signed normalized system integrated information
φₛ, the normalized value before the positive-part clamp.

:func:`weight_axes` builds the search space for the common case: a map from a
parameter vector to a :func:`~pyphi.substrate_generator.build_substrate`
substrate, varying a chosen set of weight-matrix entries.

Notes
-----
Under the default tie rules with exact comparisons, signed normalized
φₛ is continuous when the minimum partition switches while cause or
effect integration sets φₛ. The raw value can jump there. A change of
specified state or a partition switch while the intrinsic information
sets φₛ can introduce a jump even in the normalized value. Numerical
ties can also shift a switch. A population method needs no continuity,
but flat regions in the clamped objective can hide useful differences
between candidates.

A sweep that stops at a raw φ within tolerance of zero can select a
different partition and report different signed values. :func:`optimize`
therefore disables ``shortcircuit_sia`` for signed quantities and callables.
For the clamped quantities it keeps the active setting. Near zero even
the clamped values can differ. See the notes of :mod:`pyphi.landscape`.
"""

from __future__ import annotations

import contextlib
import functools
import math
import time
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

# Rank-based DE selection only needs unreachable to compare worse than any real
# candidate; a fixed large sentinel (internal minimization convention) suffices.
_UNREACHABLE_PENALTY = 1e18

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
    """Return a parameter axis varying several weights of a generated substrate.

    The vector analogue of :func:`pyphi.landscape.weight_axis`.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable
        Unit function(s), as accepted by
        :func:`pyphi.substrate_generator.build_substrate`.
    weights : ArrayLike
        The base weight matrix; ``weights[i, j]`` is the connection from unit
        ``i`` to unit ``j``. Copied on every call — never mutated.
    indices : Sequence[tuple[int, int]]
        The ``(i, j)`` entries to vary, each a pair of integers, in the order
        the parameter vector indexes them.
    **kwargs : Any
        Keyword arguments for the unit functions, passed to
        :func:`pyphi.substrate_generator.build_substrate` on every call of
        the returned axis. They are checked when the axis is created: a
        keyword that no unit function takes raises :class:`TypeError`.

    Returns
    -------
    _WeightAxis
        A picklable callable mapping a length-``len(indices)`` vector θ to the
        substrate built from the weight matrix with ``weights[indices[k]] =
        θ[k]``. Additional keyword arguments forward to ``build_substrate`` on
        every call.

    Raises
    ------
    ValueError
        If an entry of ``indices`` is not a pair, or ``weights`` is not a
        matrix.
    TypeError
        If a member of an entry is not an integer.
    IndexError
        If an entry lies outside ``weights``.

    Notes
    -----
    The returned axis is a picklable object, not a closure, so a population can
    be evaluated across worker processes (``optimize(..., parallel=True)``).

    Setting a weight to exactly 0 removes the connection from the derived
    connectivity matrix (``cm = weights != 0``), a discrete topology change,
    exactly as for :func:`pyphi.landscape.weight_axis`.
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
    """The outcome of an :func:`optimize` run.

    Attributes
    ----------
    best_params : NDArray
        The winning parameter vector.
    best_objective : float
        Its objective value.
    best_substrate : Substrate
        ``builder(best_params)``.
    best_sia : SystemIrreducibilityAnalysis
        The analysis at the best point — its selection identity and margins say
        how robust the winning substrate is. ``None`` when no candidate was
        reachable.
    trajectory : pd.DataFrame
        One row per evaluation: ``eval``, ``generation``, one column per
        parameter dimension (``p0``, ``p1``, …), ``objective``,
        ``reachable``, the selection identity (``partition``,
        ``cause_state``, ``effect_state``) and the selection margins
        (``partition_margin``, ``cause_state_margin``, ``effect_state_margin``).
    bounds : list[tuple[float, float]]
        The search box.
    seed : int
        The seed driving the run.
    goal : str
        ``"maximize"`` or ``"minimize"``.
    quantity_name : str
        The optimized quantity's name, or ``"<callable>"``.
    settings : dict
        Backend and budget: ``backend``, ``popsize``, ``maxiter``, ``tol``.
    config_snapshot : dict
        The configuration the candidates were analyzed under: ``precision``,
        ``formalism`` (the version name, whether it was passed as
        ``formalism=`` or was the active one) and ``shortcircuit_sia``.
    n_evaluations : int
        Total candidate evaluations.
    n_unreachable : int
        How many candidates had a dynamically unreachable state.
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
        """Alias for :attr:`trajectory`, matching :attr:`SweepResult.df`,
        :attr:`LandscapeSection.df`, and :attr:`TrajectoryAnalysis.df`."""
        return self.trajectory

    def _to_pandas(self) -> pd.DataFrame:
        return self.trajectory.copy()

    def plot(self, **kwargs: Any) -> Any:
        """Plot this trajectory with :func:`pyphi.visualize.plot_optimization`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_optimization`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_optimization`.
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
    """Search a substrate's weights for a maximizer of an IIT quantity.

    Runs a seeded, population-based black-box optimizer
    (:func:`scipy.optimize.differential_evolution`) over a bounded box of
    parameters, evaluating each candidate as one system irreducibility
    analysis. The default quantity, signed normalized φₛ, is negative where
    the clamped φₛ is flat at zero, so reducible candidates still rank against
    one another (see Notes for where it is and is not continuous).

    Parameters
    ----------
    builder : Callable[[NDArray], Substrate]
        The parameter axis: a vector → substrate map. :func:`weight_axes` builds
        one for the single-substrate weight case.
    state : tuple[int, ...]
        The substrate state analyzed at every candidate.
    bounds : Sequence[tuple[float, float]]
        ``(low, high)`` per parameter dimension. ``len(bounds)`` fixes the
        search dimension.
    seed : int
        Seeds an isolated ``np.random.default_rng`` driving the optimizer, and
        is recorded on the result. Required; a non-negative integer.
    quantity : str or Callable
        The quantity to optimize: ``"signed_normalized_phi"`` (default),
        ``"phi"``, ``"signed_phi"``, or ``"normalized_phi"`` by name, as in
        :func:`~pyphi.landscape.perturb`, or a callable ``SIA → float`` for
        any other quantity. Candidates are analyzed with
        ``shortcircuit_sia=False`` unless the quantity is ``"phi"`` or
        ``"normalized_phi"`` by name (see Notes).
    goal : str
        ``"maximize"`` (default) or ``"minimize"``.
    x0 : NDArray, optional
        Seeds one member of the initial population, e.g. a known-good
        substrate's weights.
    popsize : int
        Differential-evolution population multiplier (at least 1).
    maxiter : int
        Maximum number of generations after the initial population (at least 0).
    tol : float
        Relative convergence tolerance (non-negative and finite).
    subset : Sequence[int], optional
        Candidate system node indices; ``None`` uses the whole substrate.
    formalism : str, optional
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name only to reproduce published results; it
        applies to these evaluations only, as in :func:`pyphi.analyze`.
    on_unreachable : {"skip", "raise"}, optional
        How to handle a candidate whose state is dynamically unreachable.
        ``"skip"`` (default) penalizes and logs the candidate as unreachable
        (``reachable=False``) and continues the search; ``"raise"`` ends the
        call with :class:`~pyphi.exceptions.StateUnreachableError`.
    parallel : bool, optional
        Evaluate each generation's population through ``map_reduce``; defaults to
        ``config.infrastructure.parallel``. Requires ``builder`` and a callable
        ``quantity`` to be picklable (:func:`weight_axes` and the named
        quantities are).
    progress : bool, optional
        Show a progress bar that advances once per generation, whether the
        population is evaluated sequentially or in parallel; defaults to
        ``config.infrastructure.progress_bars``. Its total is ``maxiter + 1``
        generations, and it ends early when the search converges.

    Returns
    -------
    OptimizationResult

    Raises
    ------
    ValueError
        If ``quantity`` is a name that is not one of the four φₛ variants, or
        one the formalism does not define; if ``goal`` is neither
        ``"maximize"`` nor ``"minimize"``; if ``on_unreachable`` is unknown;
        if ``seed``, ``popsize``, ``maxiter``, ``tol``, ``bounds``, or ``x0``
        are out of range; or if ``builder`` cannot build a substrate from
        ``len(bounds)`` parameters, or ``state`` or ``subset`` does not fit
        that substrate. The last three are checked once, at the midpoint of
        ``bounds``, before the search.
    TypeError
        If ``seed``, ``popsize`` or ``maxiter`` is not an integer. These are
        checked before the search, so a run never completes with a seed it
        cannot record.

    Notes
    -----
    With the default tie rules and exact comparisons, signed normalized
    φₛ is continuous at a partition switch while cause or effect integration
    sets φₛ. A change of specified state or a partition switch while the
    intrinsic information sets φₛ can introduce a jump.

    A signed quantity or a callable can depend on the selected partition
    even when φₛ = 0. For these objectives the search sets
    ``shortcircuit_sia=False`` to avoid a truncated partition sweep.
    With ``quantity="phi"`` or ``"normalized_phi"`` the search keeps the
    active setting (the preset's when ``formalism`` is given). Near zero,
    resolving numerical ties over more partitions can change even these
    values. To compare with a landscape section, use the same preset and
    disable the early stop. The result records the setting in
    ``config_snapshot`` and ``config``. See :mod:`pyphi.landscape`.

    The driver reads only the scalar objective to choose a move. It never
    branches on a selection identity (the chosen partition or state), because
    that identity flips between near-tied candidates from one grid point to the
    next even where the objective is smooth. Selection identities and margins
    are logged for inspection only.

    With ``parallel=True`` the ``builder`` and ``quantity`` are sent to worker
    processes, so both must be picklable. A closure builder or a lambda
    quantity must be run with ``parallel=False``.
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
        scores = np.empty(len(evaluated))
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
            is_valid_value = value is not None and not math.isnan(float(value))
            if is_valid_value:
                improved = (
                    float(value) > best_value
                    if goal == "maximize"
                    else float(value) < best_value
                )
                if best_index is None or improved:
                    best_index = len(rows) - 1
                    best_value = float(value)
                    best_sia_seen = row["_sia"]
            if row["reachable"] and is_valid_value:
                scores[member] = sign * float(value)
            else:
                scores[member] = _UNREACHABLE_PENALTY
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
            checked_objective,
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
        # Every candidate was dynamically unreachable — no meaningful optimum.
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
        n_unreachable=int(np.count_nonzero(~trajectory["reachable"].to_numpy())),
        config=resolved_config,
        provenance=Provenance.capture(
            wall_time=time.perf_counter() - start,
            seed=seed,
        ),
    )
