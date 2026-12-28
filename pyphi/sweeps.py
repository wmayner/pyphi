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
from dataclasses import dataclass
from functools import partial
from itertools import product
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from pyphi import utils
from pyphi import validate
from pyphi._units import is_sequence
from pyphi._workflow import UNREACHABLE_ERRORS as _UNREACHABLE
from pyphi._workflow import formalism_preset
from pyphi._workflow import run_batch
from pyphi._workflow import same_table
from pyphi._workflow import same_value
from pyphi._workflow import scientific_config
from pyphi.analysis import AnalysisRequest
from pyphi.analysis import _structure_record
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import capped_table
from pyphi.exceptions import WorkLimitExceeded
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.models.pandas import NUMERIC_COLUMNS
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.quality import ReadingQuality
from pyphi.models.quality import SystemQuality
from pyphi.models.quality import reading_quality
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.system import _check_substrate


@dataclass(frozen=True)
class _Skipped:
    """Marks a combination that was skipped because its state is unreachable."""


_AXIS_NAMES = ("substrate", "formalism", "subset", "state")

# How many combinations a sweep can have. Listing them takes about 400 bytes for each.
_MAX_COMBINATIONS = 10_000_000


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
    config : ConfigSnapshot or None
        The configuration of the analyses. If the sweep compares versions of IIT, it is
        the active configuration, to which the preset of each version is applied.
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
      version's Φ, which comes only with ``is_irreducible`` and ``partition``.
    - ``normalized_phi``: φₛ divided by the capacity of the minimum partition.
    - ``signed_phi``, ``signed_normalized_phi``: the same values before a negative
      number is replaced by 0. Where φₛ = 0, the search can stop before it has
      found the minimum partition. These values then belong to the partition at
      which it stopped, unless you set ``shortcircuit_sia=False``.
    - ``is_irreducible``: whether φₛ is positive at the configured precision.
    - ``cause_phi``, ``effect_phi``, ``intrinsic_information``: the cause
      integration φ_c and the effect integration φ_e, both signed, and the
      intrinsic information ii(s).
    - ``binding``: which of these three is the smallest and so determines φₛ, as
      ``"cause"``, ``"effect"`` or ``"intrinsic_information"``. Equal terms are
      joined by ``"+"``. ii(s) is included only if the intrinsic-information
      requirement applies.
    - ``partition``, ``cause_state``, ``effect_state``: the minimum partition and
      the specified states of the system.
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

    With ``"distinctions"`` and ``"all_distinctions"`` they are ``n_distinctions``,
    ``sum_phi_d`` and:

    - ``congruence``: ``"resolved"`` if the distinctions are those of the
      cause-effect structure. If ``"unresolved"``, they have not been compared with
      the state that the system specifies, because all were requested or because
      several states tie. Their number and sum are then upper bounds on those of the
      structure.

    With a function, there is a ``value`` column if it returns a number or a string.
    If it returns a dictionary, there is a column for each key. The same goes for the
    columns of an object whose ``to_pandas()`` has one row. The values can be numbers,
    strings, ``None`` and tuples of these. Anything else is only in ``results``, and so
    is a key that is one of the four names above.

    The remaining columns say how the values were obtained. A value that does not
    apply, or was not recorded, is missing.

    - ``precision``: the number of decimal places used to compare φ values.
    - ``mip_search``: how the minimum partition of the system was found under IIT
      4.0. ``"EXACT"``, or ``"UPPER_BOUND"`` for the faster search, which can miss
      it.
    - ``specified_state_certified``: whether the system's specified state is proven
      to be the only maximum. Recorded only for systems with more than 2²⁰ states,
      which are not compared one by one.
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
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # A DataFrame and lists are mutable, so a sweep result has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        # ``provenance`` records when and where the sweep ran, so it is left out.
        if not isinstance(other, SweepResult):
            return NotImplemented
        return (
            same_table(self.df, other.df)
            and same_value(self.results, other.results)
            and self.skipped == other.skipped
            and scientific_config(self.config) == scientific_config(other.config)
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

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        df = self.df
        rows = [Row("Rows", len(df)), Row("Skipped", len(self.skipped))]
        table = []
        if len(df):
            present = [name for name in _AXIS_NAMES if name in df.columns]
            counts = {name: df[name].nunique() for name in present}
            if "formalism" in present:
                versions = ", ".join(map(str, df["formalism"].unique()))
                rows.append(Row("Formalisms", versions))
            rows += [
                Row(f"{name.capitalize()}s", counts[name])
                for name in present
                if name != "formalism"
            ]
            quantities = [c for c in df.columns if c not in _AXIS_NAMES]
            varying = [name for name in present if counts[name] > 1] or present[-1:]
            shown = [
                c for c in ("phi", "big_phi", "n_distinctions", "sum_phi_d") if c in df
            ][:2] or quantities[:2]
            columns = varying + shown
            values = df[columns].itertuples(index=False)
            body = capped_table(tuple(columns), values, tuple, total=len(df))
            table.append(Section(label="Table", body=(body,)))
        return Description(
            title="SweepResult",
            sections=(Section(rows=tuple(rows)), *table),
            compact=f"SweepResult({len(df)} rows, {len(self.skipped)} skipped)",
        )


# ---- axis normalization ----


def _axis_values(axis: Any, name: str) -> Any:
    """Return the states, or the sets of units, of a sweep as a list.

    A sequence that contains no other sequence is one state or one set of units. The
    strings ``"all"`` and, for the sets of units, ``"full"`` are returned as they are.
    ``subsets=None`` stands for the whole substrate, as ``subset=None`` does in
    :func:`pyphi.analyze`.
    """
    if axis is None:
        if name == "subsets":
            return "full"
        raise ValueError(f"{name} is None; give a tuple, an iterable of them, or 'all'")
    if isinstance(axis, str):
        expected, one = (
            (("all",), "one state tuple")
            if name == "states"
            else (("full", "all"), "one subset of units")
        )
        if axis not in expected:
            raise ValueError(
                f"unknown {name} {axis!r}; expected "
                f"{' or '.join(map(repr, expected))}, {one}, or an iterable of them"
            )
        return axis
    values = list(axis)
    if not values:
        raise ValueError(f"{name} is empty")
    return values if any(map(is_sequence, values)) else [axis]


def _normalize_states(substrate: Any, states: Any) -> list[tuple[int, ...]]:
    if states == "all":
        return list(utils.all_states(substrate.tpm.alphabet_sizes))
    # Repeats are kept: states drawn at random with replacement give one row
    # per draw.
    return [validate._coerce_state(state, substrate.state_space) for state in states]


def _normalize_subsets(substrate: Any, subsets: Any) -> list[tuple[int, ...]]:
    nodes = range(len(substrate))
    if subsets == "full":
        return [tuple(nodes)]
    if subsets == "all":
        return list(utils.powerset(nodes, nonempty=True))
    # Resolved indices, so one system has one key and runs once however it
    # was spelled.
    return list(dict.fromkeys(map(substrate.unit_labels.coerce_to_indices, subsets)))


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
    elif isinstance(substrates, Iterable):
        labeled = list(enumerate(substrates))
    else:
        labeled = [(0, substrates)]
    if not labeled:
        raise ValueError("substrates is empty")
    for _, substrate in labeled:
        _check_substrate(substrate)
    return labeled


def _cell_key(cell: Any) -> tuple:
    """Restore the subset and state of a stored sweep cell."""
    label, formalism, subset, state = cell
    return label, formalism, tuple(subset), tuple(state)


def _enumerate_cells(
    labeled: list[tuple[Any, Any]],
    states: Any,
    subsets: Any,
    formalisms_: list[str | None],
) -> list[tuple[Any, str | None, tuple, tuple]]:
    """List the ``(label, formalism, subset, state)`` cells in the order of the rows.

    Explicit ``states`` and ``subsets`` apply to every substrate. ``"all"`` is
    enumerated for each substrate, so the substrates can differ in size.

    Raises :class:`~pyphi.exceptions.WorkLimitExceeded` before the list is made if it
    would be too long.
    """
    count = 0
    for _, substrate in labeled:
        n_states = (
            math.prod(substrate.tpm.alphabet_sizes) if states == "all" else len(states)
        )
        listed = {"full": 1, "all": 2 ** len(substrate) - 1}
        n_subsets = listed[subsets] if isinstance(subsets, str) else len(subsets)
        count += len(formalisms_) * n_states * n_subsets
    if count > _MAX_COMBINATIONS:
        raise WorkLimitExceeded(
            "combinations of a substrate, a system and a state",
            count,
            _MAX_COMBINATIONS,
            "Choose fewer of them, such as a random sample of the states.",
        )
    cells = []
    for formalism in formalisms_:
        for label, substrate in labeled:
            for subset, state in product(
                _normalize_subsets(substrate, subsets),
                _normalize_states(substrate, states),
            ):
                cells.append((label, formalism, subset, state))
    return cells


def _combinations(
    substrates: Any, states: Any, subsets: Any, formalisms: Any, on_unreachable: Any
) -> tuple[dict[Any, Substrate], list[tuple[Any, str | None, tuple, tuple]], bool]:
    """Return the substrates by label, the cells, and whether to skip unreachable states.

    By default, unreachable states are skipped if PyPhi lists the states. If they were
    given, one that is unreachable for all systems is an error, before anything is
    computed. Under IIT 3.0, a state can be reachable for some systems and not for
    others, which are skipped if PyPhi lists the systems.
    """
    mode = check_on_unreachable(on_unreachable, allow_none=True)
    states = _axis_values(states, "states")
    subsets = _axis_values(subsets, "subsets")
    labeled = _normalize_substrates(substrates)
    cells = _enumerate_cells(labeled, states, subsets, _normalize_formalisms(formalisms))
    if mode != "skip" and states != "all":
        _require_reachable(dict(labeled), cells)
    skip = "all" in (states, subsets) if mode is None else mode == "skip"
    return dict(labeled), cells, skip


def _require_reachable(
    substrates: Mapping[Any, Substrate], cells: Iterable[tuple[Any, ...]]
) -> None:
    """Raise an error if a state is unreachable for all systems that it is given for."""
    errors: dict[tuple[Any, ...], Exception | None] = {}
    for label, formalism, subset, state in cells:
        key = label, formalism, state
        if errors.get(key, key) is None:
            continue
        with config.override(**formalism_preset(formalism)):
            try:
                System(substrates[label], state, subset=subset)
            except _UNREACHABLE as error:
                error.add_note(_note((label, formalism, subset, state)))
                errors[key] = error
            else:
                errors[key] = None
    for error in filter(None, errors.values()):
        raise error


# ---- per-cell compute + row extraction ----


def _requests(
    substrates: Mapping[Any, Any], cells: Iterable[tuple[Any, ...]], **options: Any
) -> list[AnalysisRequest]:
    """Return the analysis of each cell. ``options`` are the same for all of them."""
    return [
        AnalysisRequest(
            substrates[label], state, subset=subset, formalism=formalism, **options
        )
        for label, formalism, subset, state in cells
    ]


def _note(cell: tuple[Any, ...]) -> str:
    """Say which cell an error belongs to, with the names of the table's columns."""
    given = zip(_AXIS_NAMES, cell, strict=True)
    values = (f"{name} {value!r}" for name, value in given if value is not None)
    return "This happened for " + ", ".join(values)


def _run_request(labeled: tuple[Any, AnalysisRequest], *, skip: bool) -> Any:
    """Run an analysis, given with the label of its substrate, or None for no label.

    When ``skip`` is true, an unreachable state gives a :class:`_Skipped` instead
    of an error. An error gets a note that says which analysis failed.
    """
    label, request = labeled
    try:
        return request.run()
    except Exception as error:
        if skip and isinstance(error, _UNREACHABLE):
            return _Skipped()
        error.add_note(_note((label, request.formalism, request.subset, request.state)))
        raise


_SIA_COLUMNS = (
    "phi",
    "normalized_phi",
    "signed_phi",
    "signed_normalized_phi",
    "is_irreducible",
    "cause_phi",
    "effect_phi",
    "intrinsic_information",
    "binding",
    "partition",
    "cause_state",
    "effect_state",
    "partition_margin",
    "cause_state_margin",
    "effect_state_margin",
    "effectively_tied",
    *SystemQuality.__annotations__,
)
_STRUCTURE_COLUMNS = (
    "phi",
    "normalized_phi",
    "big_phi",
    "n_distinctions",
    "sum_phi_d",
    "sum_phi_r",
    *SystemQuality.__annotations__,
    *ReadingQuality.__annotations__,
    "big_phi_is_lower_bound",
)
_DISTINCTIONS_COLUMNS = (
    "n_distinctions",
    "sum_phi_d",
    "congruence",
    "system_fingerprint",
    *ReadingQuality.__annotations__,
)


def _columns(compute: Any) -> tuple[str, ...]:
    """The columns of a built-in computation. A function has no fixed ones."""
    if compute == "sia":
        return _SIA_COLUMNS
    if compute is None or compute == "ces":
        return _STRUCTURE_COLUMNS
    if compute in ("distinctions", "all_distinctions"):
        return _DISTINCTIONS_COLUMNS
    return ()


def _row_structure(result: Any) -> dict[str, Any]:
    # An Analysis carries its cause-effect structure, which embeds the SIA.
    ces = getattr(result, "ces", result)
    return _structure_record(ces.sia, ces)


def _row_distinctions(result: Any) -> dict[str, Any]:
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
        return result._pandas_record()
    if compute is None or compute == "ces":
        return _row_structure(result)
    if compute in ("distinctions", "all_distinctions"):
        return _row_distinctions(result)
    record = result.to_pandas() if hasattr(result, "to_pandas") else result
    if isinstance(record, pd.DataFrame) and len(record) == 1:
        record = record.iloc[0]
    if isinstance(record, (Mapping, pd.Series)):
        # The table already has the units of the system in its own column.
        return {
            str(name): value
            for name, value in record.items()
            if name not in _AXIS_NAMES and _fits_in_table(value)
        }
    if result is not None and pd.api.types.is_scalar(result):
        return {"value": result}
    return {}


def _fits_in_table(value: Any) -> bool:
    """Whether a table with this value can be saved."""
    is_scalar = pd.api.types.is_scalar
    return is_scalar(value) or (isinstance(value, tuple) and all(map(is_scalar, value)))


# ---- execution ----


def _quantity_frame(rows: list[dict[str, Any]], compute: Any) -> pd.DataFrame:
    """Build the result columns shared by sweeps, campaigns and trajectories.

    The table of a built-in computation always has the same columns. A missing value
    is NaN in a column of numbers and None in any other, as Parquet restores it.
    """
    columns = _columns(compute)
    if columns:
        rows = [{name: row.get(name) for name in columns} for row in rows]
    frame = pd.DataFrame(
        rows, columns=pd.Index(columns) if columns else None, index=range(len(rows))
    )
    for name, values in frame.items():
        if values.dtype != object:
            continue
        if columns and name in NUMERIC_COLUMNS:
            frame[name] = values.astype(float)
        else:
            frame[name] = values.where(values.notna(), None)
    return frame


def _build_df(
    keys: list[tuple[Any, str, tuple, tuple]], rows: list[dict[str, Any]], compute: Any
) -> pd.DataFrame:
    """The table of a sweep: one column per axis, then the computed values."""
    axes = pd.DataFrame(
        {name: [key[i] for key in keys] for i, name in enumerate(_AXIS_NAMES)}
    )
    return pd.concat([axes, _quantity_frame(rows, compute)], axis=1)


def _sweep_settings(formalisms: Iterable[str | None]) -> ConfigSnapshot:
    """Return the configuration of a sweep, given the version of each cell.

    The preset of a version is included only if there is no other version.
    """
    version, *others = set(formalisms)
    with config.override(**({} if others else formalism_preset(version))):
        return config.snapshot()


def sweep(
    substrates: Any,
    *,
    states: Any,
    subsets: Any = "full",
    formalisms: Any = None,
    compute: Any = "sia",
    scope: Any = None,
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
        state, or several, such as the rows of a 2-D array. A state has one entry
        per unit of the whole substrate, as in :class:`~pyphi.system.System`. A
        state given more than once is analyzed once and has one row each time, so
        averages over the rows of a random sample are averages over the sample.
    subsets : {"full", "all"}, sequence, or iterable of sequences, optional
        The systems to analyze: the whole substrate (``"full"``, the default),
        every nonempty subset of its units (``"all"``), one subset, or several. A
        subset is a sequence of unit indices or labels. Subsets of the same units
        are analyzed once.
    formalisms : str or iterable of str, optional
        The versions of IIT to use, such as ``"IIT_4_0_2023"`` or ``"IIT_3_0"``,
        each with its complete preset. By default, the active configuration is
        used as it is. See :doc:`/howto/earlier-versions`.
    compute : str, callable or None, optional
        What to compute for each combination, as in :func:`pyphi.analyze`: the
        system irreducibility analysis (``"sia"``, the default and the cheapest),
        the cause-effect structure (``"ces"``), only its distinctions
        (``"distinctions"``), all distinctions (``"all_distinctions"``), an
        :class:`~pyphi.analysis.Analysis` that holds everything (``None`` or
        ``"full"``), or the return value of a function of a
        :class:`~pyphi.system.System`.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate, by default all of them. It
        applies to cause-effect structures and distinctions, and is an error with
        ``"sia"`` or a function.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a state that cannot be reached from any state: leave it
        out of the table and list it in ``skipped``, or raise an error. By default,
        it is skipped if ``states="all"``, and is an error if you give the states.
        Under IIT 3.0, a state can be unreachable for some systems only. With
        ``subsets="all"``, these are then skipped.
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
    WorkLimitExceeded
        If there are more than 10 million combinations, as with all states and all
        subsets of 12 binary units.

    Notes
    -----
    If an analysis fails, its error has a note that says for which substrate, system
    and state.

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
    by_label, cells, skip = _combinations(
        substrates, states, subsets, formalisms, on_unreachable
    )
    # A state that is given several times has a row for each, but is analyzed once.
    distinct = list(dict.fromkeys(cells))
    requests = _requests(by_label, distinct, compute=compute, scope=scope)
    computed = run_batch(
        partial(_run_request, skip=skip),
        [
            (label, request)
            for (label, *_), request in zip(distinct, requests, strict=True)
        ],
        parallel=parallel,
        progress=progress,
        desc="sweep",
    )
    results = dict(zip(distinct, computed, strict=True))
    compute = requests[0].compute
    active = config.formalism.iit.version
    keys, analyzed, skipped = [], [], []
    for cell in cells:
        label, formalism, subset, state = cell
        key, result = (label, formalism or active, subset, state), results[cell]
        if isinstance(result, _Skipped):
            skipped.append(key)
        else:
            keys.append(key)
            analyzed.append(result)
    return SweepResult(
        df=_build_df(keys, [_extract_row(r, compute) for r in analyzed], compute),
        results=analyzed,
        skipped=skipped,
        config=_sweep_settings(formalism for _, formalism, *_ in cells),
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
