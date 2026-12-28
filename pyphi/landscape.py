"""Compute φₛ as a function of a parameter of the substrate.

:func:`landscape_section` analyzes a system at a series of parameter values, and
:func:`perturb` estimates the derivative of φₛ at one value. Both also record
which partition and which specified states were selected at each value, because
φₛ can bend or jump where these change. To search for parameters that give a
large φₛ, use :func:`pyphi.optimize`. To vary the state or the system instead,
use :func:`pyphi.sweep`.

The parameter is defined by a *builder*, a function that takes a number and
returns the :class:`~pyphi.substrate.Substrate` for it. :func:`weight_axis` makes
a builder that varies one connection weight. Any other function can be used too,
as in the example for :func:`landscape_section`. See :doc:`/howto/landscape` for
a guide.

Notes
-----
**Regimes.** φₛ is the smallest of the cause integration φ_c, the effect
integration φ_e and, with the intrinsic-information requirement, the intrinsic
information ii(s). A *regime* is a range of the parameter over which the minimum
partition, the two specified states and the smallest of these terms stay the
same. Within a regime, the values change as smoothly as the transition
probabilities do, except that ii(s) is itself a minimum and can have a corner.
From one regime to the next:

- If only the smallest term changes, the values are continuous and their slopes
  change.
- If the minimum partition changes, ``normalized_phi`` is continuous and ``phi``
  can jump, because partitions are compared by their normalized values. If ii(s)
  is the smallest term, it is the other way round: ``phi`` does not depend on the
  partition and ``normalized_phi`` can jump. If ii(s) is the smallest term on only
  one side of the change, both can jump.
- If a specified state changes, all the values can jump.

**Signed values.** ``phi`` and ``normalized_phi`` are 0 wherever the integration
is negative. ``signed_phi`` and ``signed_normalized_phi`` are the values before
negative numbers are replaced by 0, so they still vary there. To make them
comparable, the functions in this module look for the partition with the lowest
value even where φₛ = 0 (``shortcircuit_sia=False``). If partitions that sever
different numbers of connections tie exactly on a negative value, the order of
the units decides which ``signed_phi`` is reported.

**IIT 3.0.** The analyses have no specified states of the system, margins or
signed values. A regime then depends on the partition alone, and Φ can jump
within it where the purview of a concept changes.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyphi import numerics
from pyphi._workflow import WeightAxis as _WeightAxis
from pyphi._workflow import formalism_preset
from pyphi._workflow import same_table
from pyphi._workflow import same_value as _same
from pyphi._workflow import scientific_config
from pyphi._workflow import validate_weight_index as _weight_index
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import capped_table
from pyphi.display import system_phi_label
from pyphi.display.numbers import format_value
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.serializable import Serializable
from pyphi.sweeps import sweep

_QUANTITIES = ("phi", "signed_phi", "normalized_phi", "signed_normalized_phi")

_MARGIN_NAMES = ("partition", "cause_state", "effect_state")


def _check_quantity(quantity: Any, formalism: str | None) -> None:
    """Raise a ValueError if ``quantity`` is unknown or this version of IIT lacks it."""
    if quantity not in _QUANTITIES:
        raise ValueError(
            f"unknown quantity {quantity!r}; expected one of {', '.join(_QUANTITIES)}"
        )
    version = config.formalism.iit.version if formalism is None else formalism
    if version == "IIT_3_0" and quantity != "phi":
        raise ValueError(
            f"quantity {quantity!r} is not available under {version}; use quantity='phi'"
        )


def weight_axis(
    unit_functions: Any,
    weights: NDArray[Any],
    index: tuple[int, int],
    **kwargs: Any,
) -> Callable[[float], Any]:
    """Return a builder that varies one connection weight of a substrate.

    Parameters
    ----------
    unit_functions : str, callable, or iterable of either
        How each unit's input determines its probability of being ON, as in
        :func:`pyphi.substrate_generator.build_substrate`.
    weights : array_like
        The square matrix of weights. ``weights[i, j]`` is the weight of the
        connection from unit ``i`` to unit ``j``.
    index : tuple of int
        The entry ``(i, j)`` to vary.
    **kwargs : Any
        Parameters of the unit functions, such as ``temperature``.

    Returns
    -------
    callable
        A function that takes a weight and returns the
        :class:`~pyphi.substrate.Substrate` with that weight at ``index`` and the
        other weights unchanged.

    Raises
    ------
    ValueError
        If ``index`` is not a pair, or ``weights`` is not a matrix.
    TypeError
        If ``index`` does not contain integers, or no unit function takes one of
        the keyword arguments.
    IndexError
        If ``index`` is outside ``weights``.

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
    >>> builder = weight_axis([ising.probability] * 2, weights, (0, 1), temperature=0.5)
    >>> section = pyphi.landscape_section(builder, (1, 1), [0.4, 0.7, 1.0])
    >>> section.df["phi"].round(3).tolist()
    [0.257, 0.636, 0.482]
    """
    from pyphi.substrate_generator import _check_unit_function_kwargs

    _check_unit_function_kwargs(unit_functions, kwargs)
    base = np.array(weights, dtype=float)
    entry = _weight_index(index, base.shape)
    return _WeightAxis(
        unit_functions=unit_functions,
        base=base,
        entries=(entry,),
        kwargs=dict(kwargs),
        scalar=True,
    )


def _compare_signed_values(df: pd.DataFrame, precision: int) -> None:
    """Make the margin of the partition the difference of two signed values.

    The minimum partition is the one with the lowest signed value, but the margin of an
    analysis is between values whose negative part was replaced by 0. If only the minimum
    partition has a negative one, its distance from 0 is added. If another one has too,
    both counted as 0, so how far apart they are is unknown.
    """
    signed, margin = df["signed_normalized_phi"], df["partition_margin"]
    below = numerics.positive_mask(-signed.to_numpy(), precision=precision)
    ahead = numerics.positive_mask(margin.to_numpy(), precision=precision)
    df["partition_margin"] = margin.where(~below, (margin - signed).where(ahead))
    unknown = below & ~ahead
    if unknown.any():
        states = df[["cause_state_margin", "effect_state_margin"]].to_numpy()
        tied = numerics.eq_mask(states, 0, precision=precision).any(axis=1)
        known = df["effectively_tied"].astype(object)
        df["effectively_tied"] = known.where(~unknown | tied, None)


@dataclass(frozen=True, eq=False, repr=False)
class LandscapeSection(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """φₛ and the selections behind it at a series of parameter values.

    Returned by :func:`landscape_section`. Indexing, iterating and ``len()`` apply to
    ``sias``, so ``section[i]`` is the full analysis behind row ``i`` of
    ``section.df``.

    Attributes
    ----------
    df : pandas.DataFrame
        One row per parameter value, in the order given. The columns are:

        - ``theta``: the parameter value.
        - ``phi``, ``partition``, ``binding`` and the other columns that describe a
          system analysis in a :class:`~pyphi.sweeps.SweepResult`.
        - ``partition_margin``: the difference between the two lowest values of the
          signed normalized φ over the partitions. It is missing if one is negative
          and the other is not positive, because an analysis keeps only the lowest.
          ``effectively_tied`` is then missing too, unless a specified state is tied.
        - ``regime``: a number that increases by 1 when ``partition``,
          ``cause_state``, ``effect_state`` or ``binding`` changes from one row to
          the next.
    sias : list of SystemIrreducibilityAnalysis
        The full analysis behind each row of ``df``.
    skipped : list of float
        The parameter values left out of ``df`` because the state cannot be reached.
    config : ConfigSnapshot or None
        The configuration of the analyses.
    provenance : Provenance or None
        The software, the machine and the running time.

    Notes
    -----
    Where ``regime`` changes, φₛ can have a corner or a jump. The notes of
    :mod:`pyphi.landscape` explain which. Under IIT 3.0, it changes only with
    ``partition``.
    """

    df: pd.DataFrame
    sias: list[Any]
    skipped: list[float]
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # A DataFrame and lists are mutable, so a section has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LandscapeSection):
            return NotImplemented
        return (
            same_table(self.df, other.df)
            and self.sias == other.sias
            and self.skipped == other.skipped
            and scientific_config(self.config) == scientific_config(other.config)
        )

    def _to_pandas(self) -> pd.DataFrame:
        return self.df.copy()

    def plot(self, **kwargs: Any) -> Any:
        """Plot φₛ, or other columns of the table, against the parameter.

        Parameters
        ----------
        **kwargs : Any
            Options of :func:`pyphi.visualize.plot_landscape`, such as the columns to
            plot (``y``).

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
        """
        from pyphi.visualize import plot_landscape

        return plot_landscape(self, **kwargs)

    @property
    def results(self) -> list[Any]:
        """The full analyses. The same list as ``sias``."""
        return self.sias

    def __len__(self) -> int:
        return len(self.sias)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.sias)

    def __getitem__(self, index: Any) -> Any:
        return self.sias[index]

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        df = self.df
        n_regimes = df["regime"].nunique()
        rows = [Row("Points", len(df))]
        if len(df):
            thetas = df["theta"].to_numpy(dtype=float)
            low, high = format_value(thetas.min()), format_value(thetas.max())
            rows.append(Row("θ", f"{low} to {high}"))
        rows += [Row("Regimes", n_regimes), Row("Skipped", len(self.skipped))]
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        if len(df):
            phi = system_phi_label(getattr(self.sias[0], "config", None), self.sias[0])
            sections.append(
                Section(
                    label="Points",
                    body=(
                        capped_table(
                            ("θ", phi, f"Normalized {phi}", "Regime"),
                            df.itertuples(),
                            lambda r: (r.theta, r.phi, r.normalized_phi, r.regime),
                            total=len(df),
                        ),
                    ),
                )
            )
        return Description(
            title="LandscapeSection",
            sections=tuple(sections),
            compact=f"LandscapeSection({len(df)} points, {n_regimes} regimes)",
        )

    @property
    def boundaries(self) -> list[tuple[float, float]]:
        """Pairs of neighboring parameter values between which the regime changes.

        Each pair is ``(theta, next_theta)``. More than one change can happen between
        two values. A finer grid between them separates the changes.
        """
        thetas = self.df["theta"].to_numpy()
        regimes = self.df["regime"].to_numpy()
        return [
            (float(thetas[i]), float(thetas[i + 1]))
            for i in range(len(thetas) - 1)
            if regimes[i + 1] != regimes[i]
        ]


def landscape_section(
    builder: Callable[[float], Any],
    state: tuple[int, ...],
    grid: Iterable[float],
    *,
    subset: Sequence[int] | None = None,
    formalism: str | None = None,
    on_unreachable: str = "raise",
    parallel: bool | None = None,
    progress: bool | None = None,
) -> LandscapeSection:
    """Analyze a system at each of a series of parameter values.

    Parameters
    ----------
    builder : callable
        A function that takes a parameter value and returns a
        :class:`~pyphi.substrate.Substrate`. :func:`weight_axis` makes one that
        varies a connection weight.
    state : sequence
        The state of the substrate, the same at every value.
    grid : iterable of float
        The parameter values, usually in increasing order, such as
        ``numpy.linspace(0, 1, 50)``.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.
    on_unreachable : {"raise", "skip"}, optional
        What to do with a value at which the state cannot be reached: raise an error
        (the default), or leave it out of the table and list it in ``skipped``.
    parallel : bool, optional
        Whether to analyze the values in parallel processes. By default,
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    LandscapeSection
        The table (``df``), the full analysis behind each row (``sias``) and the
        parameter values left out (``skipped``).

    Raises
    ------
    ValueError
        If ``grid`` is empty or ``on_unreachable`` is unknown.
    StateUnreachableError
        If the state cannot be reached at some value and such values are not
        skipped.

    Notes
    -----
    Each value takes one full analysis, which doesn't stop early where φₛ = 0
    (``shortcircuit_sia=False``). To compare a row with a result of
    :func:`pyphi.analyze`, use that setting there too.

    Examples
    --------
    Two units copy each other. The parameter is the probability that a unit fails
    to:

    >>> import pyphi
    >>> def copy_each_other(noise):
    ...     ok = 1 - noise
    ...     # One row for each of the states (0, 0), (1, 0), (0, 1) and (1, 1).
    ...     return pyphi.Substrate([[noise, noise], [noise, ok], [ok, noise], [ok, ok]])
    >>> section = landscape_section(copy_each_other, (1, 1), [0, 0.1, 0.2, 0.3, 0.5])
    >>> section.df[["theta", "phi", "regime"]].round(3)
       theta    phi  regime
    0    0.0  0.000       0
    1    0.1  0.304       0
    2    0.2  0.644       0
    3    0.3  0.476       1
    4    0.5  0.000       2
    """
    start = time.perf_counter()
    if not isinstance(grid, Iterable):
        raise TypeError(f"grid must be a sequence of numbers; got {grid!r}")
    thetas = [float(theta) for theta in grid]
    if not thetas:
        raise ValueError("grid is empty")
    preset = formalism_preset(presets.canonical(formalism))
    with config.override(**preset, shortcircuit_sia=False):
        resolved_config = config.snapshot()
        result = sweep(
            [builder(theta) for theta in thetas],
            states=[state],
            subsets=None if subset is None else [subset],
            on_unreachable=check_on_unreachable(on_unreachable),
            parallel=parallel,
            progress=progress,
        )

    # The sweep labels each substrate by its position in the list.
    df = result.df.rename(columns={"substrate": "theta"})
    df = df.drop(columns=["formalism", "subset", "state"])
    df["theta"] = [thetas[i] for i in df["theta"]]
    selections = df[["partition", "cause_state", "effect_state", "binding"]]
    changes = (
        before != after
        for before, after in pairwise(selections.itertuples(index=False, name=None))
    )
    df["regime"] = list(accumulate(changes, initial=0))[: len(df)]
    _compare_signed_values(df, resolved_config.numerics.precision)
    return LandscapeSection(
        df=df,
        sias=result.results,
        skipped=[thetas[i] for i, *_ in result.skipped],
        config=resolved_config,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )


@dataclass(frozen=True, eq=False, repr=False)
class Perturbation(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The derivative of φₛ with respect to a parameter at one value.

    Returned by :func:`perturb`. It is computed from the analyses at θ − h, θ and
    θ + h.

    Attributes
    ----------
    theta : float
        The parameter value θ.
    h : float
        The step h.
    quantity : str
        The quantity that was differentiated: ``"phi"``, ``"signed_phi"``,
        ``"normalized_phi"`` or ``"signed_normalized_phi"``.
    value : float
        The quantity at θ.
    derivative : float
        The central difference, (f(θ + h) − f(θ − h)) / 2h.
    left_derivative, right_derivative : float
        The differences from θ − h to θ and from θ to θ + h, each divided by h. If
        they differ clearly, there is a corner or a jump near θ, and
        ``derivative`` is not meaningful.
    margins : dict of str to float
        How far the next best candidate was from being selected at θ, for the
        ``"partition"``, the ``"cause_state"`` and the ``"effect_state"``, as in a
        :class:`LandscapeSection`. ``NaN`` if it is missing there, if there was no
        other candidate, and under IIT 3.0.
    margin_derivatives : dict of str to float
        The derivatives of the margins. ``NaN`` if a margin is missing at one of the
        three values.
    same_regime : bool
        Whether the minimum partition, the specified states and the term that
        determines φₛ are the same at all three values. If ``False``, use only the
        one-sided derivatives, each on its own side. Under IIT 3.0, only the
        partition is compared, so Φ can jump even if this is ``True``.
    sias : tuple of SystemIrreducibilityAnalysis
        The analyses at θ − h, θ and θ + h.
    config : ConfigSnapshot or None
        The configuration of the analyses.
    provenance : Provenance or None
        The software, the machine and the running time.
    """

    theta: float
    h: float
    quantity: str
    value: float
    derivative: float
    left_derivative: float
    right_derivative: float
    margins: dict[str, float]
    margin_derivatives: dict[str, float]
    same_regime: bool
    sias: tuple[Any, Any, Any]
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # The margin dictionaries are mutable, so a perturbation has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # An undefined margin derivative is NaN; equal results hold NaN in
        # the same places.
        if not isinstance(other, Perturbation):
            return NotImplemented
        scalars = (
            "theta",
            "h",
            "value",
            "derivative",
            "left_derivative",
            "right_derivative",
        )
        return (
            self.quantity == other.quantity
            and self.same_regime == other.same_regime
            and all(_same(getattr(self, k), getattr(other, k)) for k in scalars)
            and _same(self.margins, other.margins)
            and _same(self.margin_derivatives, other.margin_derivatives)
            and self.sias == other.sias
            and scientific_config(self.config) == scientific_config(other.config)
        )

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "theta": self.theta,
            "h": self.h,
            "quantity": self.quantity,
            "value": self.value,
            "derivative": self.derivative,
            "left_derivative": self.left_derivative,
            "right_derivative": self.right_derivative,
            "same_regime": self.same_regime,
            **{f"{name}_margin": self.margins[name] for name in _MARGIN_NAMES},
            **{
                f"{name}_margin_derivative": self.margin_derivatives[name]
                for name in _MARGIN_NAMES
            },
        }

    def to_pandas(self) -> pd.DataFrame:
        """Return the values as a table with one row.

        The columns are the attributes other than ``sias``, ``config`` and
        ``provenance``. Each margin has a column such as ``partition_margin`` and its
        derivative one such as ``partition_margin_derivative``.
        """
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("θ", self.theta),
            Row("h", self.h),
            Row("Quantity", self.quantity),
            Row("Value", self.value),
            Row("Derivative", self.derivative),
            Row("Left derivative", self.left_derivative),
            Row("Right derivative", self.right_derivative),
            Row("Same regime", self.same_regime),
        ]
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="Perturbation",
            sections=tuple(sections),
            compact=(
                f"Perturbation(d{self.quantity}/dθ={self.derivative:.6g}"
                f" at θ={self.theta:g})"
            ),
        )

    @property
    def switch_distances(self) -> dict[str, float]:
        """How far the parameter can move before each selection changes, to first order.

        This is each margin divided by the size of its derivative: the distance at
        which the margin would reach zero at its present rate. The keys are
        ``"partition"``, ``"cause_state"`` and ``"effect_state"``. The value is 0 if the
        selection is tied at θ, infinite if the margin does not change between θ − h
        and θ + h, and ``NaN`` if the margin or its derivative is missing. Zero and
        equal are judged at the precision of the analysis.
        """
        precision = _recorded_precision(self)
        if precision is None and len(self.sias) == 3 and self.sias[1] is not None:
            precision = _recorded_precision(self.sias[1])
        distances: dict[str, float] = {}
        for name in _MARGIN_NAMES:
            margin = self.margins[name]
            slope = self.margin_derivatives[name]
            if math.isnan(margin) or math.isnan(slope):
                distances[name] = math.nan
            elif numerics.is_zero(margin, precision=precision):
                distances[name] = 0.0
            elif numerics.is_zero(slope * 2 * self.h, precision=precision):
                # ``slope * 2h`` is the difference of the two outer margins.
                distances[name] = math.inf
            else:
                distances[name] = abs(margin / slope)
        return distances


def perturb(
    builder: Callable[[float], Any],
    state: tuple[int, ...],
    theta: float,
    *,
    h: float = 1e-4,
    quantity: str = "signed_phi",
    subset: Sequence[int] | None = None,
    formalism: str | None = None,
) -> Perturbation:
    """Estimate the derivative of φₛ with respect to a parameter at one value.

    Parameters
    ----------
    builder : callable
        A function that takes a parameter value and returns a
        :class:`~pyphi.substrate.Substrate`, as in :func:`landscape_section`.
    state : sequence
        The state of the substrate.
    theta : float
        The parameter value.
    h : float, optional
        The step to each side of ``theta``. A step that is much smaller than the
        default makes the derivative inaccurate, because the rounding errors of φ,
        about 10⁻¹⁶, are divided by it.
    quantity : str, optional
        What to differentiate. The default, ``"signed_phi"``, is φₛ before a
        negative value is replaced by 0. The others are ``"phi"``,
        ``"normalized_phi"`` and ``"signed_normalized_phi"``. ``"phi"`` and
        ``"normalized_phi"`` have derivative 0 wherever the integration is
        negative. IIT 3.0 has only ``"phi"``.
    subset : sequence of int or str, optional
        The units of the system, as indices or labels. By default, the whole
        substrate.
    formalism : str, optional
        The version of IIT, such as ``"IIT_4_0_2023"``. By default, the active
        configuration is used.

    Returns
    -------
    Perturbation
        The derivative and one-sided derivatives, whether the selections changed
        between the three values, and the distance to the nearest change.

    Raises
    ------
    ValueError
        If ``quantity`` is unknown or not defined in this version of IIT, or ``h``
        is not positive and finite, or too small to change ``theta``.
    StateUnreachableError
        If the state cannot be reached at one of the three values.

    Notes
    -----
    This takes three full analyses, which don't stop early where φₛ = 0
    (``shortcircuit_sia=False``), as in :func:`landscape_section`.

    Under IIT 3.0, Φ can jump between the three values without a change of the
    partition. Only a difference between the one-sided derivatives shows that.
    """
    start = time.perf_counter()
    formalism = presets.canonical(formalism)
    _check_quantity(quantity, formalism)
    theta, h = float(theta), float(h)
    if not (math.isfinite(h) and h > 0):
        raise ValueError(f"h must be a positive finite step; got {h!r}")
    if theta in (theta - h, theta + h):
        raise ValueError(
            f"h={h!r} is too small: theta={theta!r} plus or minus h is the same number"
        )
    section = landscape_section(
        builder,
        state,
        (theta - h, theta, theta + h),
        subset=subset,
        formalism=formalism,
        parallel=False,
        progress=False,
    )
    left, center, right = section.df[quantity].tolist()
    margins = {name: section.df[f"{name}_margin"].tolist() for name in _MARGIN_NAMES}
    return Perturbation(
        theta=theta,
        h=h,
        quantity=quantity,
        value=center,
        derivative=(right - left) / (2 * h),
        left_derivative=(center - left) / h,
        right_derivative=(right - center) / h,
        margins={name: values[1] for name, values in margins.items()},
        margin_derivatives={
            name: (values[2] - values[0]) / (2 * h) for name, values in margins.items()
        },
        same_regime=not section.boundaries,
        sias=tuple(section.sias),
        config=section.config,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
