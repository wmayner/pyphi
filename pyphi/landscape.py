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
comparable, the functions in this module evaluate every partition
(``shortcircuit_sia=False``), even where φₛ = 0. If partitions that sever
different numbers of connections tie exactly on a negative value, the order of
the units decides which ``signed_phi`` is reported.

**IIT 3.0.** The analyses have no specified states of the system, margins or
signed values. A regime then depends on the partition alone, and Φ can jump
within it where the purview of a concept changes. Φ is also rounded to
``config.numerics.precision`` decimal places, which limits derivatives (see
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


def _part_id(partition: Any) -> str | None:
    """The ``partition`` column of a table: the text that names the parts and the
    severed connections, as in ``SystemIrreducibilityAnalysis.to_pandas()``. Equal
    texts mean the same partition.
    """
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
    """Convert the partition text of a row saved by release candidates 1-3 to the form
    that :func:`_part_id` writes.

    The saved form is ``"NullCut"`` or ``"<parts>|<severed connections>"``, where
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
    ``shortcircuit_sia=False`` to disable early stopping at a
    nonpositive signed φ. Otherwise the active setting is used, or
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
    """Evaluate one point of :func:`landscape_section`; ``None`` if it is skipped."""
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
    """φₛ and the selections behind it at a series of parameter values.

    Returned by :func:`landscape_section`. Indexing, iterating and ``len()`` apply to
    ``sias``, so ``section[i]`` is the full analysis behind row ``i`` of
    ``section.df``.

    Attributes
    ----------
    df : pandas.DataFrame
        One row per parameter value, in the order given. The columns are:

        - ``theta``: the parameter value.
        - ``phi``: φₛ. ``normalized_phi`` is φₛ divided by the capacity of the
          minimum partition.
        - ``signed_phi``, ``signed_normalized_phi``: the same values before a
          negative number is replaced by 0.
        - ``partition``, ``cause_state``, ``effect_state``: the minimum partition
          and the specified states.
        - ``cause_phi``, ``effect_phi``, ``intrinsic_information``: the cause
          integration φ_c and effect integration φ_e, both signed, and the
          intrinsic information ii(s).
        - ``binding``: which of these is the smallest and so determines φₛ, as
          ``"cause"``, ``"effect"`` or ``"intrinsic_information"``. Equal terms are
          joined by ``"+"``. ii(s) is included only if the intrinsic-information
          requirement applies.
        - ``partition_margin``, ``cause_state_margin``, ``effect_state_margin``:
          how far the next best candidate was from being selected.
        - ``effectively_tied``: whether one of these margins is zero at the
          configured precision.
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
    :mod:`pyphi.landscape` explain which. Under IIT 3.0, ``phi`` is that version's
    Φ, and only ``theta``, ``partition`` and ``regime`` accompany it.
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
        """Pairs of neighboring parameter values between which the regime changes.

        Each pair is ``(theta, next_theta)``. More than one change can happen between
        two values. A finer grid between them separates the changes.
        """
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
    on_unreachable : {"skip", "raise"}, optional
        What to do with a value at which the state cannot be reached: leave it out
        of the table and list it in ``skipped`` (the default), or raise an error.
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
        If the state cannot be reached at some value and ``on_unreachable`` is
        ``"raise"``.

    Notes
    -----
    Each value takes one full analysis with every partition evaluated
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
        ``"partition"``, the ``"cause_state"`` and the ``"effect_state"``. ``NaN``
        if there was no other candidate, and under IIT 3.0.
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
        """Return the values as a table with one row.

        The columns are the attributes other than ``sias``, ``config`` and
        ``provenance``. Each margin has a column such as ``partition_margin`` and its
        derivative one such as ``partition_margin_derivative``.
        """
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
        The step to each side of ``theta``. The default, 10⁻⁴, suits IIT 4.0. Under
        IIT 3.0, use about 10⁻³ (see Notes).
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
        is not positive and finite.
    StateUnreachableError
        If the state cannot be reached at one of the three values.

    Warns
    -----
    PyPhiWarning
        Under IIT 3.0, if ``h`` is too small for the rounding of Φ.

    Notes
    -----
    This takes three full analyses, with every partition evaluated
    (``shortcircuit_sia=False``) as in :func:`landscape_section`.

    IIT 3.0 rounds Φ to ``config.numerics.precision`` decimal places, 6 with the
    ``iit3`` preset. The central difference is then a multiple of
    ``10**-precision / (2 * h)``, which is 0.005 with the default step. The warning
    appears if this is more than 1% of the estimate. A larger step gives a more
    exact derivative unless Φ jumps within it, and only a difference between the
    one-sided derivatives shows that.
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
