"""Continuous-parameter analysis of IIT quantities over substrate space.

Every quantity PyPhi computes is a function of the substrate's parameters
(connection weights, TPM entries). This module evaluates those functions
along one parameter axis: :func:`landscape_section` computes a system
irreducibility analysis at every point of a 1-D grid and returns a tidy
table that tracks not only φₛ but the identity of every discrete selection
behind it and the selection margins; :func:`perturb` estimates local
derivatives at a single point by central finite differences.

A parameter axis is any callable mapping a float to a
:class:`~pyphi.substrate.Substrate`; :func:`weight_axis` builds one for the
common case of varying a single connection weight of a
:func:`~pyphi.substrate_generator.build_substrate` substrate.

Notes
-----
**Selection regimes.** Under IIT 4.0, φₛ is the integration over the
minimum partition of the specified cause and effect states, and that
integration is the smallest of up to three terms: the cause integration,
the effect integration and, where the intrinsic-information requirement
applies, the intrinsic information ii(s). A *selection regime* is a stretch
of the axis on which the minimum partition, both specified states and the
term that sets φₛ (the ``binding`` column) all stay the same. Inside one,
the four φₛ values are smooth in the parameter wherever the substrate's
transition probabilities are, with one exception: ii(s) is itself a
minimum, over the intrinsic specification and the intrinsic differentiation
of each direction, so where it binds a corner can remain inside a regime.
With exact comparisons under the default rules, the behavior at a regime
boundary depends on which selection changes.

- At a switch of the binding term alone, the values are continuous and
  their slope changes (a corner), because φₛ is a minimum over the terms.
- At a switch of the minimum partition while the cause or effect
  integration binds, the normalized values (``normalized_phi`` and
  ``signed_normalized_phi``) are continuous, being a minimum over
  partitions, and the unnormalized ones (``phi`` and ``signed_phi``) can
  jump when the normalization factor changes. While the intrinsic
  information binds, φₛ = ii(s) is independent of the partition. The
  normalized values then depend on the normalization factor.
- At a switch of a specified state, all four values can jump.

The ``regime`` column and :attr:`LandscapeSection.boundaries` locate the
changes; :attr:`Perturbation.same_regime` flags a derivative estimate that
straddles one.

**The signed values.** The positive-part clamp makes ``phi`` and
``normalized_phi`` flat wherever the selected integration is negative.
``signed_phi`` and ``signed_normalized_phi`` give the values before the
clamp. A direct analysis can stop when a partition's raw φ counts as
zero. Its signed values then describe the partition selected among
those visited and can depend on the order of the units.

Both functions in this module use ``shortcircuit_sia=False`` at every
point so the exact search can compare all partitions, including at
reducible points. This can cost a full sweep. The default rules prefer
smaller signed normalized φ among partitions tied after clamping. Cuts
of different weights can tie even here, leaving ``signed_phi`` dependent
on unit order. Numerical ties can shift a switch or introduce a small
jump in the normalized value. Near zero, even the clamped φₛ can differ
from a direct analysis that stops early. See :doc:`/howto/tie-breaking`.

The partition margin uses the clamped normalized values before
the intrinsic-information requirement. With the default rules a
competitor at or below the selected score gives a zero margin.

**IIT 3.0.** An IIT 3.0 analysis has no specified states, margins or
signed values (those columns hold ``None`` or ``NaN``), so a regime is
identified by the system partition alone. Φ compares the cause-effect
structures of the whole and the partitioned system, and each concept's
purviews are further discrete selections that the table does not record:
Φ can jump inside one regime, where a concept's purview switches. Φ is
also rounded to ``config.numerics.precision`` decimal places (6 under the
``iit3`` preset), which limits the resolution of finite differences (see
:func:`perturb`).
"""

from __future__ import annotations

import ast
import functools
import math
import re
import time
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from pyphi import numerics
from pyphi._workflow import UNREACHABLE_ERRORS as _UNREACHABLE
from pyphi._workflow import WeightAxis as _WeightAxis
from pyphi._workflow import append_provenance_section
from pyphi._workflow import formalism_preset
from pyphi._workflow import materialize_state
from pyphi._workflow import materialize_subset
from pyphi._workflow import optional_float as _optional_float
from pyphi._workflow import run_batch
from pyphi._workflow import same_mapping as _same_dict
from pyphi._workflow import same_value as _same
from pyphi._workflow import scientific_config
from pyphi._workflow import validate_weight_index as _weight_index
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import system_phi_label
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.serializable import Serializable
from pyphi.warnings import PyPhiWarning

_QUANTITIES = frozenset({"phi", "signed_phi", "normalized_phi", "signed_normalized_phi"})

_MARGIN_NAMES = ("partition", "cause_state", "effect_state")

# The columns of a section's table, in order.
_COLUMNS: tuple[str, ...] = (
    "theta",
    "phi",
    "signed_phi",
    "normalized_phi",
    "signed_normalized_phi",
    "partition",
    "cause_state",
    "effect_state",
    "binding",
    "cause_phi",
    "effect_phi",
    "intrinsic_information",
    "partition_margin",
    "cause_state_margin",
    "effect_state_margin",
    "effectively_tied",
    "regime",
)

# Versions whose analyses round the system value to
# ``config.numerics.precision`` decimal places
# (``pyphi.formalism.iit3``).
_ROUNDED_FORMALISMS = frozenset({"IIT_3_0"})

# A central difference of rounded values is a multiple of
# ``10**-precision / (2h)``; ``perturb`` warns when that spacing exceeds this
# fraction of the estimate.
_DERIVATIVE_RESOLUTION = 0.01


def weight_axis(
    unit_functions: Any,
    weights: NDArray[Any],
    index: tuple[int, int],
    **kwargs: Any,
) -> Callable[[float], Any]:
    """Return a parameter axis varying one weight of a generated substrate.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable
        Unit function(s), as accepted by
        :func:`pyphi.substrate_generator.build_substrate`.
    weights : ArrayLike
        The weight matrix; ``weights[i, j]`` is the connection from unit
        ``i`` to unit ``j``. Copied on every call — the input is never
        mutated.
    index : tuple[int, int]
        The ``(i, j)`` entry to vary: a pair of integers, in any sequence
        type.
    **kwargs : Any
        Keyword arguments for the unit functions, passed to
        :func:`pyphi.substrate_generator.build_substrate` on every call of
        the returned axis. They are checked when the axis is created: a
        keyword that no unit function takes raises :class:`TypeError`.

    Returns
    -------
    Callable[[float], Substrate]
        A picklable builder mapping a parameter value θ to the substrate built
        from the weight matrix with ``weights[i, j] = θ``. Additional keyword
        arguments are forwarded to ``build_substrate`` on every call.

    Raises
    ------
    ValueError
        If ``index`` is not a pair, or ``weights`` is not a matrix.
    TypeError
        If a member of ``index`` is not an integer.
    IndexError
        If ``index`` lies outside ``weights``.

    Notes
    -----
    Setting the weight to exactly 0 removes the connection from the derived
    connectivity matrix (``cm = weights != 0``), a discrete topology change:
    the analysis at θ = 0 may short-circuit as reducible even where the
    values at θ = ±ε do not.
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


def _part_id(partition: Any) -> str | None:
    """The ``partition`` column of a result table: the string
    ``SystemIrreducibilityAnalysis.to_pandas()`` writes, which names the parts
    and the severed connections, so equal strings mean the same partition."""
    from pyphi.models.partitions import concise_partition

    return None if partition is None else concise_partition(partition)


_RC_PARTITION_ID = re.compile(r"^(\[.*\]|[A-Za-z]+)\|(\[.*\])$")


@functools.cache
def _set_partition_ids(
    unit_indices: tuple[int, ...], unit_labels: Any
) -> dict[str, str]:
    """Map the release-candidate string of each directed set partition of
    ``unit_indices`` to the string :func:`_part_id` writes for it."""
    from pyphi.partition import DirectedSetPartition
    from pyphi.partition import directed_set_partitions

    ids = {}
    for partition in directed_set_partitions(unit_indices, unit_labels=unit_labels):
        if not isinstance(partition, DirectedSetPartition):
            continue
        blocks = sorted(sorted(block) for block in partition.set_partition)
        ids[f"{blocks}|{sorted(partition.removed_edges())}"] = _part_id(partition)
    return ids


def _is_rc_part_id(value: Any) -> bool:
    """Whether ``value`` is a partition string in the release-candidate form."""
    return isinstance(value, str) and (
        value == "NullCut" or _RC_PARTITION_ID.match(value) is not None
    )


def _upgrade_part_id(value: Any, unit_indices: Sequence[int], unit_labels: Any) -> Any:
    """The partition string of a table row, in the form :func:`_part_id`
    writes, from the form saved by release candidates 1-3.

    Those wrote ``"NullCut"`` or ``"<parts>|<severed connections>"``, where
    ``<parts>`` is a set partition's sorted blocks of positions in
    ``unit_indices`` or the partition type's name. A value in any other form
    is returned unchanged.
    """
    from pyphi.direction import Direction
    from pyphi.models.partitions import DirectedBipartition
    from pyphi.models.partitions import EdgeCut
    from pyphi.models.partitions import NullCut
    from pyphi.models.partitions import TotalCut

    if not isinstance(value, str):
        return value
    unit_indices = tuple(int(i) for i in unit_indices)
    if value == "NullCut":
        return _part_id(NullCut(unit_indices, unit_labels))
    match = _RC_PARTITION_ID.match(value)
    if match is None:
        return value
    parts, edges = match.group(1), ast.literal_eval(match.group(2))
    position = {unit: i for i, unit in enumerate(unit_indices)}
    matrix = np.zeros((len(unit_indices), len(unit_indices)), dtype=int)
    for a, b in edges:
        matrix[position[a], position[b]] = 1
    if parts.startswith("["):
        # The saved blocks are sorted, but the string orders them as the
        # partition generator does, so the partition is found among those
        # the generator yields.
        return _set_partition_ids(unit_indices, unit_labels).get(value, value)
    partition: Any
    if parts == "DirectedBipartition":
        partition = DirectedBipartition(
            Direction.EFFECT,
            tuple(sorted({a for a, _ in edges})),
            tuple(sorted({b for _, b in edges})),
            unit_labels,
        )
    elif parts == "TotalCut":
        partition = TotalCut(unit_indices, unit_labels)
    elif parts == "EdgeCut":
        partition = EdgeCut(unit_indices, matrix, unit_labels)
    else:
        return value
    return _part_id(partition)


def _direction_phi(analysis: Any) -> float:
    """The integration of one direction over the selected partition, before
    the positive-part clamp; ``NaN`` when the direction was not evaluated."""
    if analysis is None:
        return math.nan
    signed = getattr(analysis, "signed_phi", None)
    return float(analysis.phi if signed is None else signed)


def _binding(sia: Any, terms: dict[str, float]) -> str | None:
    """Name the term that sets φₛ at the selected partition.

    ``terms`` maps ``"cause"``, ``"effect"`` and ``"intrinsic_information"``
    to their values. The intrinsic information counts only when the
    analysis ran under the intrinsic-information requirement. Terms equal
    to the smallest up to ``config.numerics.precision`` are all named,
    joined by ``"+"``, so two terms that are equal by symmetry give one
    stable label instead of alternating with rounding. ``None`` when the
    analysis evaluated no partition.
    """
    applies_requirement = getattr(sia, "_applies_requirement", None)
    requirement = applies_requirement is not None and applies_requirement()
    candidates = {
        name: value
        for name, value in terms.items()
        if not math.isnan(value) and (name != "intrinsic_information" or requirement)
    }
    if not {"cause", "effect"} <= candidates.keys():
        return None
    smallest = min(candidates.values())
    return "+".join(
        name for name, value in candidates.items() if numerics.eq(value, smallest)
    )


def _row(sia: Any) -> dict[str, Any]:
    """The table row of one system irreducibility analysis.

    Specified states, margins, signed values and the terms of φₛ exist only
    on IIT 4.0 analyses; the row of another formalism's analysis holds
    ``None`` or ``NaN`` in those columns.
    """
    from pyphi.direction import Direction

    system_state = getattr(sia, "system_state", None)
    cause = system_state.cause if system_state is not None else None
    effect = system_state.effect if system_state is not None else None
    state_margins = getattr(sia, "state_margins", None)
    terms = {
        "cause": _direction_phi(getattr(sia, "cause", None)),
        "effect": _direction_phi(getattr(sia, "effect", None)),
        "intrinsic_information": _optional_float(
            getattr(sia, "intrinsic_information", None)
        ),
    }
    return {
        "phi": float(sia.phi),
        "signed_phi": _optional_float(getattr(sia, "signed_phi", None)),
        "normalized_phi": _optional_float(getattr(sia, "normalized_phi", None)),
        "signed_normalized_phi": _optional_float(
            getattr(sia, "signed_normalized_phi", None)
        ),
        "partition": _part_id(sia.partition),
        "cause_state": None if cause is None else tuple(int(x) for x in cause.state),
        "effect_state": None if effect is None else tuple(int(x) for x in effect.state),
        "binding": _binding(sia, terms),
        "cause_phi": terms["cause"],
        "effect_phi": terms["effect"],
        "intrinsic_information": terms["intrinsic_information"],
        "partition_margin": _optional_float(getattr(sia, "partition_margin", None)),
        "cause_state_margin": _optional_float(
            state_margins[Direction.CAUSE] if state_margins is not None else None
        ),
        "effect_state_margin": _optional_float(
            state_margins[Direction.EFFECT] if state_margins is not None else None
        ),
        "effectively_tied": getattr(sia, "effectively_tied", None),
    }


def _analyze(
    substrate: Any,
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
    *,
    every_partition: bool = True,
    apply_context: bool = True,
) -> tuple[dict[str, Any], Any]:
    """Return the table row and the system irreducibility analysis of one
    candidate system.

    With ``every_partition``, the analysis runs with
    ``shortcircuit_sia=False`` to disable early stopping at a raw φ
    within tolerance of zero. Otherwise the active setting is used, or
    the preset's when ``formalism`` names one. When ``apply_context`` is
    ``False``, the caller has already installed the resolved configuration
    context (such as inside :func:`pyphi._workflow.run_batch`).
    """
    from pyphi.system import System

    if not apply_context:
        sia: Any = System(substrate, state, subset=subset).sia()
        return _row(sia), sia

    # ``formalism`` applies the whole preset, which carries its own
    # ``shortcircuit_sia``; the option is therefore set inside the preset's
    # context.
    override = {"shortcircuit_sia": False} if every_partition else {}
    with presets.use(formalism), config.override(**override):
        sia = System(substrate, state, subset=subset).sia()
        return _row(sia), sia


def _eval_point(
    builder: Callable[[float], Any],
    theta: float,
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
    *,
    apply_context: bool = True,
) -> tuple[dict[str, Any], Any]:
    """Evaluate one SIA at ``theta``, over every partition, and extract its
    row."""
    return _analyze(
        builder(float(theta)),
        state,
        subset,
        formalism,
        apply_context=apply_context,
    )


def _eval_point_worker(
    theta: float,
    *,
    builder: Callable[[float], Any],
    state: tuple[int, ...],
    subset: Sequence[int] | None,
    formalism: str | None,
    skip: bool,
    apply_context: bool = False,
) -> tuple[dict[str, Any], Any] | None:
    """Module-level worker for :func:`landscape_section`."""
    try:
        return _eval_point(
            builder,
            theta,
            state,
            subset,
            formalism,
            apply_context=apply_context,
        )
    except _UNREACHABLE:
        if skip:
            return None
        raise


def _selection_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["partition"],
        row["cause_state"],
        row["effect_state"],
        row["binding"],
    )


@dataclass(frozen=True, eq=False, repr=False)
class LandscapeSection(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """A 1-D section of the φ landscape along one parameter axis.

    Attributes
    ----------
    df : pd.DataFrame
        One row per evaluated grid point, with a default index. Columns:

        - ``theta``;
        - the four φₛ variants: ``phi``, ``signed_phi``, ``normalized_phi``
          and ``signed_normalized_phi``;
        - the selection identity: ``partition``, ``cause_state``,
          ``effect_state`` and ``binding``, the term that sets φₛ at the
          selected partition (``"cause"``, ``"effect"`` or
          ``"intrinsic_information"``; terms equal up to
          ``config.numerics.precision`` are joined by ``"+"``);
        - the terms themselves: ``cause_phi`` and ``effect_phi``, the
          integration of each direction over the selected partition before
          the positive-part clamp, and ``intrinsic_information``, ii(s),
          which is a term of φₛ only under the intrinsic-information
          requirement;
        - the selection margins: ``partition_margin``,
          ``cause_state_margin`` and ``effect_state_margin`` (``NaN`` where
          undefined);
        - ``effectively_tied``;
        - ``regime``, an integer that increments whenever the selection
          identity differs from the previous point.

        A section in which every point was skipped has these columns and no
        rows.
    sias : list
        The raw :class:`SystemIrreducibilityAnalysis` objects, aligned 1:1
        with the rows of ``df``.
    skipped : list[float]
        Grid points whose state is dynamically unreachable for the
        substrate built there (no defined repertoire, so no analysis).

    Notes
    -----
    A change of ``regime`` marks a place where the φₛ values may have a
    corner or a jump. Under IIT 3.0 the identity is the system partition
    alone, and Φ can jump inside one regime where a concept's purview
    switches. See the notes of :mod:`pyphi.landscape`.
    """

    df: pd.DataFrame
    sias: list[Any]
    skipped: list[float]
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # A DataFrame and lists are mutable, so a section has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # ``==`` on DataFrames is elementwise, so compare ``df`` with
        # ``equals``. That also compares column types, which carry no data
        # in a table without rows and do not survive saving, so two such
        # tables are equal when their columns are.
        if not isinstance(other, LandscapeSection):
            return NotImplemented
        if len(self.df) or len(other.df):
            same_table = self.df.equals(other.df)
        else:
            same_table = list(self.df.columns) == list(other.df.columns)
        return (
            same_table
            and self.sias == other.sias
            and self.skipped == other.skipped
            and scientific_config(self.config) == scientific_config(other.config)
        )

    def _to_pandas(self) -> pd.DataFrame:
        return self.df.copy()

    def plot(self, **kwargs: Any) -> Any:
        """Plot this landscape section with :func:`pyphi.visualize.plot_landscape`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_landscape`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_landscape`.
        """
        from pyphi.visualize import plot_landscape

        return plot_landscape(self, **kwargs)

    @property
    def results(self) -> list[Any]:
        """Alias for :attr:`sias`, matching :attr:`SweepResult.results` and
        :attr:`TrajectoryAnalysis.results`."""
        return self.sias

    def __len__(self) -> int:
        return len(self.sias)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.sias)

    def __getitem__(self, index: Any) -> Any:
        return self.sias[index]

    def _describe(self, verbosity: int) -> Description:
        df = self.df
        # A section with no rows that was saved without its columns has no
        # ``regime`` to count.
        n_regimes = df["regime"].nunique() if len(df) else 0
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
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"LandscapeSection({len(df)} points, {n_regimes} regimes)",
        )

    @property
    def boundaries(self) -> list[tuple[float, float]]:
        """Brackets ``(theta_left, theta_right)`` between consecutive grid
        points whose selection identity differs — the selection-regime
        boundaries resolved at the grid's spacing."""
        if not len(self.df):
            return []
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
    on_unreachable: str = "skip",
    parallel: bool | None = None,
    progress: bool | None = None,
) -> LandscapeSection:
    """Evaluate the system irreducibility analysis along a parameter grid.

    Parameters
    ----------
    builder : Callable[[float], Substrate]
        The parameter axis: maps a parameter value θ to a substrate.
        See :func:`weight_axis` for the single-weight case.
    state : tuple[int, ...]
        The substrate state to analyze at every point.
    grid : Iterable[float]
        The parameter values to evaluate, in the order given.
    subset : Sequence[int], optional
        Node indices of the candidate system; ``None`` uses the whole
        substrate.
    formalism : str, optional
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name only to reproduce published results; it
        applies to these evaluations only, as in :func:`pyphi.analyze`.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a grid point whose state is dynamically unreachable.
        ``"skip"`` (default) skips the point and records its θ on
        :attr:`LandscapeSection.skipped`; ``"raise"`` lets
        :class:`~pyphi.exceptions.StateUnreachableError` end the call.
    parallel : bool or None, optional
        Evaluate grid points in parallel; ``None`` (default) follows
        ``config.infrastructure.parallel``. Requires ``builder`` to be
        picklable under the process backend (:func:`weight_axis` is).
    progress : bool, optional
        Show a progress bar; defaults to
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    LandscapeSection

    Raises
    ------
    ValueError
        If ``grid`` is empty or ``on_unreachable`` is unknown.

    Notes
    -----
    By default (``on_unreachable="skip"``), grid points whose state is
    dynamically unreachable are skipped and recorded on
    :attr:`LandscapeSection.skipped` rather than raised — a parameter grid
    is an enumeration, and reachability can change along it. A reducible
    point (null analysis) is a row, not a skip: reducibility is a real
    landscape value.

    Each point uses ``shortcircuit_sia=False`` to avoid computing signed
    values and margins from a truncated partition sweep. Use the same
    setting when comparing a direct analysis to a grid point. Even φₛ
    can differ near zero. See the notes of :mod:`pyphi.landscape`.
    """
    start = time.perf_counter()
    on_unreachable_mode = check_on_unreachable(on_unreachable)
    parallel_flag = check_parallel_flag(parallel)
    progress_flag = check_progress_flag(progress)
    formalism = presets.canonical(formalism)
    state_arg = materialize_state(state)
    subset_arg = materialize_subset(subset)
    thetas = [float(theta) for theta in grid]
    if not thetas:
        raise ValueError("grid is empty")
    skip = on_unreachable_mode == "skip"
    with config.override(**formalism_preset(formalism), shortcircuit_sia=False):
        resolved_config = config.snapshot()

    worker = functools.partial(
        _eval_point_worker,
        builder=builder,
        state=state_arg,
        subset=subset_arg,
        formalism=formalism,
        skip=skip,
        apply_context=False,
    )
    outcomes = run_batch(
        worker,
        thetas,
        formalism=formalism,
        extra_overrides={"shortcircuit_sia": False},
        parallel=parallel_flag,
        progress=progress_flag,
        desc="Evaluating landscape section",
        chunksize=1,
    )

    kept_thetas: list[float] = []
    rows: list[dict[str, Any]] = []
    sias: list[Any] = []
    skipped: list[float] = []
    for theta, outcome in zip(thetas, outcomes, strict=True):
        if outcome is None:
            skipped.append(theta)
            continue
        row, sia = outcome
        kept_thetas.append(theta)
        rows.append(row)
        sias.append(sia)

    regime = 0
    previous: tuple[Any, ...] | None = None
    for row in rows:
        identity = _selection_identity(row)
        if previous is not None and identity != previous:
            regime += 1
        row["regime"] = regime
        previous = identity

    # The column list is given explicitly so a section with no rows has the
    # same columns as any other.
    df = pd.DataFrame(
        [{"theta": theta, **row} for theta, row in zip(kept_thetas, rows, strict=True)],
        columns=pd.Index(_COLUMNS),
    )
    return LandscapeSection(
        df=df,
        sias=sias,
        skipped=skipped,
        config=resolved_config,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )


def _version(sia: Any) -> str | None:
    """The IIT version an analysis was computed under, from the
    configuration it records."""
    try:
        return sia.config.formalism.iit.version
    except AttributeError:
        return None


@dataclass(frozen=True, eq=False, repr=False)
class Perturbation(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Local finite-difference behavior of one quantity at one point.

    Built from exactly three analyses, at θ − h, θ, and θ + h.

    Attributes
    ----------
    theta : float
        The evaluation point.
    h : float
        The finite-difference step.
    quantity : str
        The differentiated quantity (one of ``phi``, ``signed_phi``,
        ``normalized_phi``, ``signed_normalized_phi``).
    value : float
        The quantity at θ.
    derivative : float
        Central difference ``(f(θ+h) − f(θ−h)) / 2h``.
    left_derivative, right_derivative : float
        One-sided differences. When they disagree materially, the point is
        near a corner or a selection switch and the central estimate is not
        trustworthy — check :attr:`same_regime`.
    margins : dict[str, float]
        The selection margins at θ, keyed ``"partition"``,
        ``"cause_state"``, ``"effect_state"``; ``NaN`` where undefined.
    margin_derivatives : dict[str, float]
        Central differences of the margins (``NaN`` where a margin is
        undefined at any of the three points).
    same_regime : bool
        Whether all three points share one selection identity: the same
        minimum partition, the same specified states and the same term
        setting φₛ (the ``binding`` column of a
        :class:`LandscapeSection`). When ``False``, the central derivative
        straddles a regime boundary; trust only the one-sided values, and
        only on their own sides. Under IIT 3.0 the identity is the system
        partition alone, so ``True`` does not exclude a jump of Φ between
        the three points (see the notes of :mod:`pyphi.landscape`).
    sias : tuple
        The raw analyses at (θ − h, θ, θ + h).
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
            and _same_dict(self.margins, other.margins)
            and _same_dict(self.margin_derivatives, other.margin_derivatives)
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
        """The scalar fields as a one-row DataFrame; each margin ``m`` appears
        as ``m_margin`` and its derivative as ``m_margin_derivative``."""
        return super().to_pandas()

    def _describe(self, verbosity: int) -> Description:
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
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=(
                f"Perturbation(d{self.quantity}/dθ={self.derivative:.6g}"
                f" at θ={self.theta:g})"
            ),
        )

    @property
    def switch_distances(self) -> dict[str, float]:
        """Linearized distance, in parameter units, to each kind of
        selection switch: ``margin / |d(margin)/dθ|``.

        A first-order estimate of how far the parameter can move before
        the corresponding selection changes its winner — the distance at
        which the margin would reach zero if it kept shrinking at its
        current rate.

        Zeros are decided up to the recorded computation precision (falling
        back to ``config.numerics.precision`` when unrecorded), because a
        margin that is zero by symmetry is computed as rounding error, and
        so is its slope:

        - ``0.0`` where the margin is zero up to the precision (the
          selection is tied at θ, whatever the slope);
        - ``inf`` where the margin is positive and its values at θ − h and
          θ + h are equal up to the precision (the margin is locally flat);
        - ``NaN`` where the margin or its derivative is undefined.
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
    """Estimate the local derivative of an IIT quantity at one point.

    Parameters
    ----------
    builder : Callable[[float], Substrate]
        The parameter axis (see :func:`weight_axis`).
    state : tuple[int, ...]
        The substrate state to analyze.
    theta : float
        The evaluation point.
    h : float
        Finite-difference step, positive and finite. Under IIT 4.0,
        derivative estimates are stable across several orders of magnitude
        of ``h`` inside a selection regime, and the default sits in the
        middle of that range. Under IIT 3.0 a step near ``1e-3`` is needed
        (see Notes).
    quantity : str
        Which quantity to differentiate: ``"phi"``, ``"signed_phi"``
        (default), ``"normalized_phi"``, or ``"signed_normalized_phi"``.
        Where φₛ = 0 the positive-part clamp makes ``phi`` and
        ``normalized_phi`` exactly flat; the signed variants are the values
        before the clamp at the partition selected among all partitions
        (see Notes). IIT 3.0 defines only ``"phi"``.
    subset : Sequence[int], optional
        Node indices of the candidate system.
    formalism : str, optional
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name only to reproduce published results; it
        applies to these evaluations only, as in :func:`pyphi.analyze`.

    Returns
    -------
    Perturbation

    Raises
    ------
    ValueError
        If ``quantity`` is not one of the four φ variants, or is one the
        formalism in use does not define; or if ``h`` is not a positive
        finite number.
    pyphi.exceptions.StateUnreachableError
        If the state is unreachable at any of the three evaluation
        points — a point query fails loud rather than skipping.

    Warns
    -----
    PyPhiWarning
        Under IIT 3.0, if ``h`` is too small for the rounding of Φ to
        resolve the derivative (see Notes).

    Notes
    -----
    All three points use ``shortcircuit_sia=False`` for consistency
    with :func:`landscape_section`. An early stop can change the
    selected partition and its signed values, hence the finite
    differences. See the notes of :mod:`pyphi.landscape`.

    An IIT 3.0 analysis rounds Φ to ``config.numerics.precision`` decimal
    places (6 under the ``iit3`` preset). A central difference of such
    values is a multiple of ``10**-precision / (2 * h)``: 0.005 at the
    default step, and the estimate is exactly 0 once ``h`` is small enough
    that the three values round alike. A warning is issued when that
    spacing exceeds 1% of the estimate. A larger step resolves the
    derivative better but reaches further, so compare the one-sided
    values: under IIT 3.0, :attr:`Perturbation.same_regime` does not detect
    a jump at a purview switch, and a large disagreement between them is
    the only sign of one.
    """
    start = time.perf_counter()
    if quantity not in _QUANTITIES:
        raise ValueError(
            f"unknown quantity {quantity!r}; expected one of: "
            f"{', '.join(sorted(_QUANTITIES))}"
        )
    theta, h = float(theta), float(h)
    if not (math.isfinite(h) and h > 0):
        raise ValueError(f"h must be a positive finite step; got {h!r}")
    formalism = presets.canonical(formalism)
    state_arg = materialize_state(state)
    subset_arg = materialize_subset(subset)
    with config.override(
        **formalism_preset(formalism),
        shortcircuit_sia=False,
        parallel=False,
        progress_bars=False,
    ):
        resolved_config = config.snapshot()
        # The point itself is evaluated first, so a quantity the formalism does
        # not define is reported after one analysis, not three.
        center_point = _eval_point(
            builder, theta, state_arg, subset_arg, formalism, apply_context=False
        )
        version = _version(center_point[1])
        if getattr(center_point[1], quantity, None) is None:
            raise ValueError(
                f"quantity {quantity!r} is not available under {version}; "
                "use quantity='phi'"
            )
        rows_and_sias = [
            _eval_point(
                builder,
                theta - h,
                state_arg,
                subset_arg,
                formalism,
                apply_context=False,
            ),
            center_point,
            _eval_point(
                builder,
                theta + h,
                state_arg,
                subset_arg,
                formalism,
                apply_context=False,
            ),
        ]
    rows = [row for row, _ in rows_and_sias]
    sias = tuple(sia for _, sia in rows_and_sias)
    left, center, right = (row[quantity] for row in rows)
    derivative = (right - left) / (2 * h)
    if version in _ROUNDED_FORMALISMS and not left == center == right == 0.0:
        precision = int(sias[1].config.numerics.precision)
        spacing = 10.0**-precision / (2 * h)
        if spacing > _DERIVATIVE_RESOLUTION * abs(derivative):
            warnings.warn(
                f"{version} values are rounded to {precision} decimal places, "
                f"so with h={h:g} the central difference is a multiple of "
                f"{spacing:g} and the estimate {derivative:g} is not resolved "
                f"to 1%; use a larger h",
                PyPhiWarning,
                stacklevel=2,
            )

    margin_keys = {name: f"{name}_margin" for name in _MARGIN_NAMES}
    margins = {name: rows[1][margin_keys[name]] for name in _MARGIN_NAMES}
    margin_derivatives = {
        name: (rows[2][margin_keys[name]] - rows[0][margin_keys[name]]) / (2 * h)
        for name in _MARGIN_NAMES
    }
    identities = {_selection_identity(row) for row in rows}

    return Perturbation(
        theta=theta,
        h=h,
        quantity=quantity,
        value=center,
        derivative=derivative,
        left_derivative=(center - left) / h,
        right_derivative=(right - center) / h,
        margins=margins,
        margin_derivatives=margin_derivatives,
        same_regime=len(identities) == 1,
        sias=sias,
        config=resolved_config,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
