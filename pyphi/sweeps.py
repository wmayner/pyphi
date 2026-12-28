"""Run one IIT computation over many states, systems and substrates.

:func:`sweep` analyzes every combination of the substrates, systems and
states it is given and returns a :class:`SweepResult`: a table with one row
per combination, and the full result behind each row.

To analyze one system in one state, use :func:`pyphi.analyze`. For a recorded
time series, use :func:`pyphi.analyze_trajectory`, which analyzes each distinct
state once. To vary a parameter of the substrate, use
:func:`pyphi.landscape_section`. See :doc:`/howto/sweep` for a guide.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from pyphi import utils
from pyphi._workflow import UNREACHABLE_ERRORS as _UNREACHABLE
from pyphi._workflow import append_provenance_section
from pyphi._workflow import formalism_preset as _formalism_preset  # noqa: F401
from pyphi._workflow import optional_margin as _optional_margin
from pyphi._workflow import run_batch
from pyphi.analysis import _normalize_compute
from pyphi.analysis import _run_compute
from pyphi.analysis import _structure_record
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf._helpers import check_parallel_flag
from pyphi.conf._helpers import check_progress_flag
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.tables import capped_table
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.quality import ReadingQuality
from pyphi.models.quality import SystemQuality
from pyphi.models.quality import reading_quality
from pyphi.models.quality import system_quality
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.substrate import _coerce_state_to_indices
from pyphi.substrate import _StateIndices
from pyphi.system import System


@dataclass(frozen=True)
class _Skipped:
    """Marks a combination that was skipped because its state is unreachable."""

    cell: tuple[Any, Any, Any]


_AXIS_NAMES = ("substrate", "formalism", "subset", "state")


@dataclass(frozen=True, eq=False, repr=False)
class SweepResult(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The table and the full results returned by :func:`pyphi.sweep`.

    Indexing, iterating and ``len()`` apply to ``results``, so ``result[i]`` is
    the full result behind row ``i`` of ``result.df``.

    Attributes
    ----------
    df : pandas.DataFrame
        One row per combination of a substrate, a version of IIT, a system and a
        state. The state changes fastest from row to row, then the system, the
        substrate and the version. The columns are listed under Notes.
    results : list
        The full result behind each row of ``df``: what :func:`pyphi.analyze`
        returns for the same ``compute``.
    skipped : list of tuple
        The ``(substrate, formalism, subset, state)`` combinations left out of
        ``df`` because the state cannot be reached from any state, and so cannot
        be analyzed.
    provenance : Provenance or None
        The software, the machine and the running time of the sweep.

    Notes
    -----
    The first four columns of ``df`` identify the row:

    - ``substrate``: the substrate's label. This is its key if the substrates were
      given as a mapping, its position if they were given as a sequence, and 0 for
      a single substrate.
    - ``formalism``: the version of IIT, such as ``"IIT_4_0_2026"``.
    - ``subset``: the units of the system, as sorted indices.
    - ``state``: the state of the whole substrate, as the index of each unit's
      state.

    The values that follow depend on ``compute``. With ``"sia"`` they are:

    - ``phi``: φₛ, the system integrated information. Under IIT 3.0, that
      version's Φ.
    - ``normalized_phi``: φₛ divided by the capacity of the minimum partition.
    - ``is_irreducible``: whether φₛ is positive at the configured precision.
    - ``partition_margin``, ``cause_state_margin``, ``effect_state_margin``: how
      far the next best candidate was from being selected as the minimum partition,
      the specified cause state or the specified effect state.
    - ``effectively_tied``: whether one of these margins is zero at the configured
      precision.

    With ``"ces"`` or ``None`` they are ``phi``, ``normalized_phi`` and:

    - ``big_phi``: Φ, the structure integrated information.
    - ``n_distinctions``: the number of distinctions.
    - ``sum_phi_d``, ``sum_phi_r``: the sum of φ over the distinctions and over the
      relations. Together they add up to Φ.

    With ``"distinctions"`` they are ``n_distinctions``, ``sum_phi_d`` and:

    - ``congruence``: ``"resolved"`` if the distinctions are those congruent with
      the system's specified state. If ``"unresolved"``, they were not filtered,
      and their number and sum are upper bounds on those of the cause-effect
      structure.

    With a function, there is a ``value`` column if it returns a number or a
    string, and the columns of the returned object's ``to_pandas()`` if that has
    one row. Any other return value is only in ``results``.

    The remaining columns say how the values were obtained. A value that does not
    apply, or was not recorded, is missing.

    - ``precision``: the number of decimal places used to compare φ values.
    - ``mip_search``, ``mechanism_mip_search``: how the minimum partitions of the
      system and of the mechanisms were found. ``"EXACT"``, or ``"UPPER_BOUND"``
      for the heuristic search.
    - ``specified_state_certified``: whether the system's specified state is proven
      to be the only maximum. Recorded only with ``"UPPER_BOUND"`` for systems with
      more than 2²⁴ states, where the state is also found by a search.
    - ``search_domain``: ``"configured"`` if every candidate that the
      configuration allows was considered.
    - ``null_reason``: why φₛ is zero, such as ``"NO_STRONG_CONNECTIVITY"``. It is
      missing if the minimum partition makes no difference, or if the intrinsic
      information ii(s) of the system is zero, as in a deterministic substrate. For
      these, ``explain()`` on the item in ``results`` says which one applies.
    - ``scope``: the restriction given by the ``scope`` argument.
    - ``big_phi_is_lower_bound``: with ``scope``, whether ``big_phi`` is proven
      to be a lower bound on the full Φ.
    - ``system_fingerprint``: a hash of the transition probabilities, connections,
      units and state. Equal values mean the same system, whatever its labels.
    - ``system_phi_symbol``: the symbol of the quantity in ``phi``.
    - ``state_tie_status``: how a tie between specified states of the system was
      settled.
    - ``reading_selection``, ``reading_status`` and the ``composition_*`` columns:
      how ties between the causes or effects that a mechanism could specify were
      settled, and whether the choice is proven to maximize Φ.

    :doc:`/howto/tie-breaking` explains the ties and their settlement.
    """

    df: pd.DataFrame
    results: list[Any]
    skipped: list[tuple[Any, str, tuple, tuple]]
    provenance: Provenance | None = None

    # A DataFrame and lists are mutable, so a sweep result has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # The generated dataclass __eq__ would compare ``df`` with ``==``,
        # which yields an elementwise DataFrame whose truth value raises.
        # ``provenance`` records when and where the sweep ran, so it is left out.
        if not isinstance(other, SweepResult):
            return NotImplemented
        if len(self.df) or len(other.df):
            same_df = self.df.equals(other.df)
        else:
            same_df = list(self.df.columns) == list(other.df.columns)
        return (
            same_df and self.results == other.results and self.skipped == other.skipped
        )

    def _to_pandas(self) -> pd.DataFrame:
        return self.df.copy()

    def plot(self, **kwargs: Any) -> Any:
        """Plot a column of the table over the axes that vary.

        Parameters
        ----------
        **kwargs : Any
            Options of :func:`pyphi.visualize.plot_sweep`, such as the column to
            plot (``y``).

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
        """
        from pyphi.visualize import plot_sweep

        return plot_sweep(self, **kwargs)

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.results)

    def __getitem__(self, index: Any) -> Any:
        return self.results[index]

    def _describe(self, verbosity: int) -> Description:
        df = self.df
        present = [name for name in _AXIS_NAMES if name in df.columns]
        counts = {name: df[name].nunique() for name in present}
        rows = [Row("Rows", len(df)), Row("Skipped", len(self.skipped))]
        if "formalism" in df.columns:
            rows.append(Row("Formalisms", ", ".join(map(str, df.formalism.unique()))))
        rows += [
            Row(f"{name.capitalize()}s", counts[name])
            for name in present
            if name != "formalism"
        ]
        quantities = [c for c in df.columns if c not in _AXIS_NAMES]
        sections = [Section(rows=tuple(rows))]
        if len(df):
            varying = [name for name in present if counts[name] > 1] or present[-1:]
            shown = [
                c for c in ("phi", "big_phi", "n_distinctions", "sum_phi_d") if c in df
            ][:2] or quantities[:2]
            columns = varying + shown
            sections.append(
                Section(
                    label="Table",
                    body=(
                        capped_table(
                            tuple(columns),
                            df[columns].itertuples(index=False),
                            tuple,
                            total=len(df),
                        ),
                    ),
                )
            )
        return Description(
            title="SweepResult",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"SweepResult({len(df)} rows, {len(self.skipped)} skipped)",
        )


# ---- axis normalization ----


def _check_mode(axis: str, value: str, modes: tuple[str, ...]) -> None:
    if value not in modes:
        expected = " or ".join(repr(mode) for mode in modes)
        one = "one state tuple" if axis == "states" else "one subset of units"
        raise ValueError(
            f"unknown {axis} {value!r}; expected {expected}, {one}, or an "
            "iterable of them"
        )


def _is_entry(x: Any) -> bool:
    """Whether ``x`` is a whole axis entry (a sequence) rather than one element."""
    return isinstance(x, Iterable) and not isinstance(x, str)


def _explicit_axis(values: Any, axis: str) -> list[tuple[Any, ...]]:
    """An explicit states or subsets axis as a list of tuples.

    A flat sequence, none of whose items is itself a sequence, is one entry,
    as ``analyze(subset=...)`` reads it; anything else is an iterable of
    entries, such as the rows of a 2-D array.
    """
    # Coercion to a plain tuple would reinterpret these positions as
    # labels before the per-substrate state space is available.
    if axis == "states" and isinstance(values, _StateIndices):
        return [values]
    values = list(values)
    if values and not any(_is_entry(x) for x in values):
        values = [values]
    if not values:
        raise ValueError(f"{axis} is empty")
    for entry in values:
        if not _is_entry(entry):
            hint = (
                "; 'full' and 'all' are valid only as the whole subsets value"
                if entry in ("full", "all")
                else ""
            )
            raise ValueError(
                f"{axis} entry {entry!r} is not a sequence; give one tuple or "
                f"an iterable of tuples{hint}"
            )
    # Numpy scalars become Python scalars, so entries serialize to JSON.
    return [
        entry
        if axis == "states" and isinstance(entry, _StateIndices)
        else tuple(x.item() if isinstance(x, np.generic) else x for x in entry)
        for entry in values
    ]


def _axis_values(axis: Any, name: str) -> Any:
    """Materialize an explicit axis once, so an iterator survives reuse.

    A mode string passes through; ``subsets=None`` means the whole system,
    as ``analyze(subset=None)`` does.
    """
    if axis is None:
        if name == "subsets":
            return "full"
        raise ValueError(f"{name} is None; give a tuple, an iterable of them, or 'all'")
    if isinstance(axis, str):
        return axis
    return _explicit_axis(axis, name)


def _normalize_states(substrate: Any, states: Any) -> list[tuple[int, ...]]:
    if isinstance(states, str):
        _check_mode("states", states, ("all",))
        return [
            _StateIndices(state)
            for state in utils.all_states(substrate.factored_tpm.alphabet_sizes)
        ]
    # Repeats are kept: states drawn at random with replacement give one row
    # per draw.
    return [
        _coerce_state_to_indices(state, substrate.state_space)
        for state in _explicit_axis(states, "states")
    ]


def _normalize_subsets(substrate: Any, subsets: Any) -> list[tuple[int, ...]]:
    nodes = range(len(substrate))
    if isinstance(subsets, str):
        _check_mode("subsets", subsets, ("full", "all"))
        if subsets == "full":
            return [tuple(nodes)]
        return list(utils.powerset(nodes, nonempty=True))
    # Resolved indices, so one system has one key and runs once however it
    # was spelled.
    return list(
        dict.fromkeys(
            substrate.unit_labels.coerce_to_indices(subset)
            for subset in _explicit_axis(subsets, "subsets")
        )
    )


def _enumerates(axis: Any) -> bool:
    """Whether an axis argument is enumerated by PyPhi rather than given."""
    return isinstance(axis, str) and axis == "all"


def _normalize_formalisms(formalisms: Any) -> list[str | None]:
    """The versions of IIT to run, each named once; ``None`` is the active config.

    A version name applies its complete preset, and ``None`` applies nothing.
    Duplicates, including two names of one version, are dropped.
    """
    if formalisms is None:
        return [None]
    if isinstance(formalisms, (str, Mapping)):
        formalisms = [formalisms]
    # One entry per version, however many spellings name it.
    names = list(dict.fromkeys(presets.canonical(f) for f in formalisms))
    if not names:
        raise ValueError("formalisms is empty; pass None for the active version")
    return names


def _normalize_substrates(substrates: Any) -> list[tuple[Any, Any]]:
    """Normalize the substrates argument to labeled ``(label, substrate)`` pairs.

    A mapping supplies its own labels; a bare substrate gets label ``0``; any
    other iterable is labeled by position.
    """
    if isinstance(substrates, Mapping):
        labeled = [
            (label.item() if isinstance(label, np.generic) else label, substrate)
            for label, substrate in substrates.items()
        ]
        # A column of a saved table has values of one type.
        if not any(
            all(isinstance(label, kind) for label, _ in labeled) for kind in (str, Real)
        ):
            raise ValueError(
                "the keys of a mapping of substrates label the rows, so they must be "
                f"all strings or all numbers; got {list(substrates)}"
            )
    elif isinstance(substrates, Substrate):
        labeled = [(0, substrates)]
    else:
        labeled = list(enumerate(substrates))
    if not labeled:
        raise ValueError("substrates is empty")
    return labeled


def _cell_key(cell: Any) -> tuple:
    """Restore the subset and positional state from a stored sweep cell."""
    label, formalism, subset, state = cell
    return label, formalism, tuple(subset), _StateIndices(state)


def _enumerate_cells(
    labeled: list[tuple[Any, Any]],
    states: Any,
    subsets: Any,
    formalisms_: list[str | None],
) -> list[tuple[Any, str | None, tuple, tuple]]:
    """List the ``(label, formalism, subset, state)`` cells in the order of the rows.

    Explicit ``states`` and ``subsets`` apply to every substrate. ``"all"`` is
    enumerated for each substrate, so the substrates can differ in size.
    """
    cells = []
    for formalism in formalisms_:
        for label, substrate in labeled:
            for subset, state in product(
                _normalize_subsets(substrate, subsets),
                _normalize_states(substrate, states),
            ):
                cells.append((label, formalism, subset, state))
    return cells


# ---- per-cell compute + row extraction ----


def _run_cell(
    cell: tuple[Any, Any, Any],
    *,
    substrates: dict,
    compute: Any,
    skip: bool,
    scope: Any = None,
    congruent: bool = True,
) -> Any:
    """Analyze the system of one ``(label, subset, state)`` cell.

    The active formalism comes from the configuration of the process it runs in.
    When ``skip`` is true, an unreachable state gives a :class:`_Skipped` instead
    of an error.
    """
    label, subset, state = cell
    try:
        system = System.from_indices(substrates[label], state, subset=subset)
        return _run_compute(system, compute, scope=scope, congruent=congruent)
    except _UNREACHABLE:
        if skip:
            return _Skipped(cell)
        raise


def _row_sia(result: Any) -> dict[str, Any]:
    # Selection margins exist only on IIT 4.0 SIAs; other formalisms' cells
    # carry None in those columns.
    state_margins = getattr(result, "state_margins", None)
    return {
        "phi": float(result.phi),
        "normalized_phi": float(getattr(result, "normalized_phi", float("nan"))),
        "is_irreducible": bool(result),
        "partition_margin": _optional_margin(getattr(result, "partition_margin", None)),
        "cause_state_margin": _optional_margin(
            state_margins[Direction.CAUSE] if state_margins is not None else None
        ),
        "effect_state_margin": _optional_margin(
            state_margins[Direction.EFFECT] if state_margins is not None else None
        ),
        "effectively_tied": getattr(result, "effectively_tied", None),
        **system_quality(result),
    }


_SIA_NUMERIC_COLUMNS = (
    "phi",
    "normalized_phi",
    "partition_margin",
    "cause_state_margin",
    "effect_state_margin",
)
_SIA_OBJECT_COLUMNS = ("is_irreducible", "effectively_tied")
_SIA_COLUMNS = (
    "phi",
    "normalized_phi",
    "is_irreducible",
    "partition_margin",
    "cause_state_margin",
    "effect_state_margin",
    "effectively_tied",
    *SystemQuality.__annotations__,
)
_STRUCTURE_NUMERIC_COLUMNS = (
    "phi",
    "normalized_phi",
    "big_phi",
    "n_distinctions",
    "sum_phi_d",
    "sum_phi_r",
)
_STRUCTURE_COLUMNS = (
    *_STRUCTURE_NUMERIC_COLUMNS,
    *SystemQuality.__annotations__,
    *ReadingQuality.__annotations__,
    "mechanism_mip_search",
    "big_phi_is_lower_bound",
)
_DISTINCTIONS_NUMERIC_COLUMNS = ("n_distinctions", "sum_phi_d")
_DISTINCTIONS_COLUMNS = (
    "n_distinctions",
    "sum_phi_d",
    "congruence",
    "system_fingerprint",
    *ReadingQuality.__annotations__,
)


def _quantity_schema(compute: Any) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return ``(ordered_columns, numeric_columns)`` for built-in ``compute`` modes."""
    if compute == "sia":
        return _SIA_COLUMNS, frozenset(_SIA_NUMERIC_COLUMNS)
    if compute is None or compute == "ces":
        return _STRUCTURE_COLUMNS, frozenset(_STRUCTURE_NUMERIC_COLUMNS)
    if compute == "distinctions":
        return _DISTINCTIONS_COLUMNS, frozenset(_DISTINCTIONS_NUMERIC_COLUMNS)
    return (), frozenset()


def _row_structure(result: Any) -> dict[str, Any]:
    # An Analysis carries its cause-effect structure, which embeds the SIA.
    ces = getattr(result, "ces", result)
    return _structure_record(ces.sia, ces)


def _row_distinctions(result: Any) -> dict[str, Any]:
    from pyphi.models.distinctions import UnresolvedDistinctions

    # Unresolved distinctions were not filtered for congruence, so their
    # count and Σφ_d are upper bounds on the structure's.
    return {
        "n_distinctions": len(result),
        "sum_phi_d": float(result.sum_phi()),
        "congruence": (
            "unresolved" if isinstance(result, UnresolvedDistinctions) else "resolved"
        ),
        "system_fingerprint": result.system_fingerprint,
        **reading_quality(result),
    }


def _extract_row(result: Any, compute: Any) -> dict[str, Any]:
    if compute == "sia":
        return _row_sia(result)
    if compute is None or compute == "ces":
        return _row_structure(result)
    if compute == "distinctions":
        return _row_distinctions(result)
    to_pandas = getattr(result, "to_pandas", None)
    record = to_pandas() if to_pandas is not None else None
    if isinstance(record, pd.DataFrame) and len(record) == 1:
        record = record.iloc[0]
    if isinstance(record, pd.Series):
        return record.to_dict()
    if result is not None and pd.api.types.is_scalar(result):
        return {"value": result}
    return {}


def _long_format(df: pd.DataFrame, results: list[Any]) -> pd.DataFrame:
    """Convert a table loaded from a file to the layout of :class:`SweepResult`.

    Files saved by 2.0.0rc1 to rc3 indexed the axes that varied and kept the
    others as trailing columns, and their ``compute="ces"`` rows had only
    ``phi``, ``n_distinctions`` and ``sum_phi_r``. Tables in the current layout
    pass through unchanged.
    """
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    if (
        results
        and "big_phi" not in df.columns
        and {"n_distinctions", "sum_phi_r"} <= set(df.columns)
        and all(isinstance(r, CauseEffectStructure) for r in results)
    ):
        rows = pd.DataFrame([_row_structure(r) for r in results])
        df = pd.concat(
            [df.drop(columns=list(rows.columns), errors="ignore"), rows], axis=1
        )
    if (
        results
        and {"phi", "is_irreducible", "partition_margin"} <= set(df.columns)
        and "system_fingerprint" not in df.columns
        and len(results) == len(df)
    ):
        # Historical rows retain their recorded numbers. Recover only the
        # evidence available on the serialized SIA, never the live config.
        for key, values in pd.DataFrame([system_quality(r) for r in results]).items():
            if key not in df.columns:
                df[key] = values
    axes = [name for name in _AXIS_NAMES if name in df.columns]
    return df.reindex(columns=axes + [c for c in df.columns if c not in _AXIS_NAMES])


# ---- execution ----


def _run_cells(
    substrates: dict,
    formalism: str | None,
    cells: list[Any],
    compute: Any,
    skip: bool,
    *,
    parallel: bool | None = None,
    progress: bool | None = None,
    desc: str | None = None,
    scope: Any = None,
    congruent: bool = True,
) -> list[Any]:
    """Analyze ``cells`` under one version of IIT, in order."""
    cell_fn = partial(
        _run_cell,
        substrates=substrates,
        compute=compute,
        skip=skip,
        scope=scope,
        congruent=congruent,
    )
    label = formalism if formalism is not None else "active config"
    return run_batch(
        cell_fn,
        cells,
        formalism=formalism,
        parallel=parallel,
        progress=progress,
        desc=f"sweep[{label}]" if desc is None else desc,
        # Cells are whole SIA/CES computations: cost-sampling would run
        # several inline in the parent and discard their results.
        chunksize=1,
    )


def _quantity_frame(
    rows: list[dict[str, Any]],
    *,
    columns: Sequence[str] = (),
    numeric_columns: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """Build the result columns shared by sweeps, campaigns and trajectories.

    Pandas fills absent keys with NaN even in object columns such as
    booleans and bytes. Use the same missing value that Parquet restores
    in those columns. Numeric columns keep their NaNs. When every row is
    empty (for example all states skipped) and ``columns`` is supplied,
    those columns are preserved with float ``nan`` for numeric entries and
    ``None`` for object entries.
    """
    if not rows or all(not row for row in rows):
        n = len(rows)
        if columns:
            return pd.DataFrame(
                {
                    col: (
                        pd.Series([math.nan] * n, dtype=float)
                        if col in numeric_columns
                        else pd.Series([None] * n, dtype=object)
                    )
                    for col in columns
                }
            )
        return pd.DataFrame(index=pd.RangeIndex(n))
    quantities = pd.DataFrame(rows)
    for col in quantities.columns:
        if quantities[col].dtype == object:
            quantities[col] = [
                None if isinstance(v, float) and math.isnan(v) else v
                for v in quantities[col]
            ]
    return quantities


def _build_df(
    keys: list[tuple[Any, str, tuple, tuple]],
    rows: list[dict[str, Any]],
    *,
    columns: Sequence[str] = (),
    numeric_columns: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """The table of a sweep: one column per axis, then the computed values."""
    axes = pd.DataFrame(
        {name: [key[i] for key in keys] for i, name in enumerate(_AXIS_NAMES)}
    )
    return pd.concat(
        [axes, _quantity_frame(rows, columns=columns, numeric_columns=numeric_columns)],
        axis=1,
    )


def sweep(
    substrates: Any,
    *,
    states: Any,
    subsets: Any = "full",
    formalisms: Any = None,
    compute: Any = "sia",
    scope: Any = None,
    congruent: bool = True,
    on_unreachable: str | None = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> SweepResult:
    """Run one IIT computation for every combination of substrates, systems and states.

    Parameters
    ----------
    substrates : Substrate, iterable of Substrate, or mapping to Substrate
        The substrates to analyze. The table labels a single substrate 0, a
        sequence by position and a mapping by key. The keys are all strings or all
        numbers, such as the values of a parameter.
    states : "all", sequence, or iterable of sequences
        The states to analyze: every state of each substrate (``"all"``), one
        state, or several, such as the rows of a 2-D array. A state has one label
        per unit of the whole substrate, as in :class:`~pyphi.system.System`; to
        give indices where the labels are other integers, use
        :meth:`Substrate.state_from_indices
        <pyphi.substrate.Substrate.state_from_indices>`. A state given more than
        once has one row each time, so averages over the rows of a random sample
        are averages over the sample.
    subsets : {"full", "all"}, sequence, or iterable of sequences, optional
        The systems to analyze: the whole substrate (``"full"``, the default),
        every nonempty subset of its units (``"all"``), one subset, or several. A
        subset is a sequence of unit indices or labels. Subsets of the same units
        are analyzed once.
    formalisms : str or iterable of str, optional
        The versions of IIT to use, such as ``"IIT_4_0_2023"`` or ``"IIT_3_0"``,
        each with its complete preset. By default, the active configuration is
        used as it is. See :doc:`/howto/earlier-versions`.
    compute : {"sia", "ces", "distinctions", "full"}, callable or None, optional
        What to compute for each combination, as in :func:`pyphi.analyze`: the
        system irreducibility analysis (``"sia"``, the default and the cheapest),
        the cause-effect structure (``"ces"``), only its distinctions
        (``"distinctions"``), an :class:`~pyphi.analysis.Analysis` that holds
        everything (``None`` or ``"full"``), or the return value of a function of
        a :class:`~pyphi.system.System`.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate, by default all of them. It
        applies to cause-effect structures and distinctions, and is an error with
        ``"sia"`` or a function.
    congruent : bool, optional
        Whether ``compute="distinctions"`` keeps only the distinctions congruent
        with the system's specified state. ``True`` by default.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a state that cannot be reached from any state: leave it
        out of the table and list it in ``skipped``, or raise an error. By default
        it is skipped if ``states`` or ``subsets`` is ``"all"`` and is an error
        otherwise.
    parallel : bool, optional
        Whether to analyze the combinations in parallel processes. By default,
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    SweepResult
        The table (``df``), the full result behind each row (``results``) and the
        combinations left out (``skipped``). :class:`SweepResult` lists the
        columns, which depend on ``compute``.

    Raises
    ------
    ValueError
        If an axis is empty, an option or a version is unknown, or a state or
        subset does not fit a substrate. Nothing is computed in that case.
    StateUnreachableError
        If a state cannot be reached and such states are not skipped.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> result = pyphi.sweep(substrate, states=[(0, 0, 0), (1, 0, 0)])
    >>> result.df[["subset", "state", "phi"]].round(3)
          subset      state    phi
    0  (0, 1, 2)  (0, 0, 0)  0.067
    1  (0, 1, 2)  (1, 0, 0)  0.134
    """
    start = time.perf_counter()
    compute = _normalize_compute(compute, scope=scope, congruent=congruent)
    on_unreachable_mode = check_on_unreachable(on_unreachable, allow_none=True)
    progress = check_progress_flag(progress)
    parallel_flag = check_parallel_flag(parallel)
    states = _axis_values(states, "states")
    subsets = _axis_values(subsets, "subsets")
    if on_unreachable_mode is None:
        skip_uncomputable = _enumerates(states) or _enumerates(subsets)
    else:
        skip_uncomputable = on_unreachable_mode == "skip"
    labeled = _normalize_substrates(substrates)
    substrate_map = dict(labeled)
    formalisms_ = _normalize_formalisms(formalisms)
    enumerated = _enumerate_cells(labeled, states, subsets, formalisms_)

    keys: list[tuple[Any, str, tuple, tuple]] = []
    raw: list[Any] = []
    skipped: list[tuple[Any, str, tuple, tuple]] = []
    for formalism in formalisms_:
        cells = [
            (label, subset, state)
            for label, f, subset, state in enumerated
            if f == formalism
        ]
        results = _run_cells(
            substrate_map,
            formalism,
            cells,
            compute,
            skip_uncomputable,
            parallel=parallel_flag,
            progress=progress,
            scope=scope,
            congruent=congruent,
        )
        # The ambient sentinel executes with no preset applied but is
        # reported under the active version name in the results table.
        reported = config.formalism.iit.version if formalism is None else formalism
        for (label, subset, state), result in zip(cells, results, strict=True):
            if isinstance(result, _Skipped):
                skipped.append((label, reported, subset, state))
            else:
                keys.append((label, reported, subset, state))
                raw.append(result)

    rows = [_extract_row(result, compute) for result in raw]
    columns, numeric_columns = _quantity_schema(compute)
    return SweepResult(
        df=_build_df(keys, rows, columns=columns, numeric_columns=numeric_columns),
        results=raw,
        skipped=skipped,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
