"""One high-level entry point for IIT analysis.

``analyze`` takes a substrate and a state, builds the candidate system, runs
the analysis, and returns an :class:`Analysis` — a small bundle exposing the
system irreducibility analysis, the cause-effect structure, and their scalar
values. A ``compute`` argument selects a cheaper or custom result instead of
the bundle; a ``grains`` argument runs the bounded intrinsic-unit search over
the whole substrate instead, returning its complexes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

from pyphi import numerics
from pyphi._workflow import append_provenance_section
from pyphi._workflow import formalism_preset
from pyphi._workflow import scientific_config
from pyphi.conf import presets
from pyphi.conf._analysis import analysis_context
from pyphi.conf.formalism import IITConfig
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.display import FULL
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import system_phi_label
from pyphi.display.numbers import format_value
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import Change
from pyphi.models.diff import ResultDiff
from pyphi.models.explanation import Explanation
from pyphi.models.pandas import ToPandasMixin
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_formalism
from pyphi.provenance import _recorded_precision
from pyphi.relations import NullRelations
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.substrate import _coerce_state_to_indices
from pyphi.system import System

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, repr=False)
class Analysis(Displayable, ToPandasMixin, Serializable):
    """A single system's analysis: its SIA, its CES, and their scalar values.

    The cause-effect structure embeds the system irreducibility analysis, and
    ``sia``, ``ces``, and ``phi`` are always populated.

    Notes
    -----
    ``phi`` and ``big_phi`` are different quantities. ``phi`` is φₛ, the system
    integrated information, which decides whether the system exists as one
    whole; ``big_phi`` is Φ, the structure integrated information, the sum of φ
    over the Φ-structure's distinctions and relations. A system can have
    φₛ = 0 — it is reducible — while its distinctions still sum to a nonzero Φ.

    For results computed under an earlier version of IIT (see
    :doc:`/howto/earlier-versions`): under IIT 3.0 the CES has no relations,
    the system-level quantity ``phi`` is that version's Φ, and ``big_phi`` is
    not defined.
    """

    system: System
    sia: Any
    ces: CauseEffectStructure

    @property
    def phi(self) -> float:
        """float: φₛ, the system integrated information."""
        return float(self.sia.phi)

    @property
    def system_phi(self) -> float:
        """System integrated information (φₛ in IIT 4.0, Φ in IIT 3.0)."""
        return self.phi

    @property
    def structure_phi(self) -> float | None:
        """Structure integrated information Φ, undefined under IIT 3.0."""
        return None if self.formalism == "IIT_3_0" else self.big_phi

    @property
    def config(self) -> ConfigSnapshot | None:
        """Settings of this analysis, or None for a file without a snapshot."""
        return self.sia.config or self.ces.config

    @property
    def provenance(self) -> Provenance | None:
        """Provenance record of this analysis, or None if unrecorded."""
        return self.ces.provenance or self.sia.provenance

    def with_provenance(self, **fields: Any) -> Analysis:
        """Update provenance metadata on the underlying results and return ``self``."""
        self.ces.with_provenance(**fields)
        if hasattr(self.sia, "with_provenance"):
            self.sia.with_provenance(**fields)
        return self

    @property
    def formalism(self) -> str:
        """str: The version of IIT that produced this analysis:
        ``"IIT_4_0_2026"`` (the default), ``"IIT_4_0_2023"``, or ``"IIT_3_0"``.
        An older file without a snapshot identifies only the family,
        ``"IIT_3_0"`` or ``"IIT_4_0"``."""
        return _recorded_formalism(self.sia, self.ces.config)

    @property
    def _phi_label(self) -> str:
        return system_phi_label(self.ces.config, self.sia)

    @property
    def big_phi(self) -> float:
        """float: Φ, the structure integrated information — the sum of φ over
        the Φ-structure's distinctions and relations.

        Raises
        ------
        AttributeError
            For a result computed under IIT 3.0, which has no relations and so
            no structure integrated information. That version's Φ is
            :attr:`phi`.
        """
        return float(self.ces.big_phi)

    @property
    def distinctions(self):
        """The distinctions of the cause-effect structure."""
        return self.ces.distinctions

    @property
    def relations(self):
        """The relations among the distinctions."""
        return self.ces.relations

    def explain(self) -> Explanation:
        """Explain the system result and report its structure's contributions."""
        return self.ces.explain()

    def diff(self, other: Analysis) -> ResultDiff:
        """Compare system integration and structural changes from this result to another.

        ``delta_phi`` is the system-level difference. Under IIT 4.0,
        ``delta_big_phi`` is the difference in structure Φ and the
        ``big_phi`` change records both structure Φ values. Structural
        changes use the finer of the two recorded precisions when both
        are known.
        """
        if not isinstance(other, Analysis):
            raise TypeError(f"expected another Analysis, got {type(other).__name__}")
        system = self.sia.diff(other.sia)
        structure = self.ces.diff(other.ces)
        changes = structure.changes
        subject = system.subject
        if structure.delta_big_phi is not None:
            changes = (Change("big_phi", "Φ", self.big_phi, other.big_phi), *changes)
            subject += f", ΔΦ = {format_value(structure.delta_big_phi)}"
        note = system.substrate_note
        if self.system.substrate != other.system.substrate:
            note = "Different substrates; changes are compared by unit index."
        return replace(
            system,
            subject=subject,
            changes=changes,
            delta_big_phi=structure.delta_big_phi,
            substrate_note=note,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the cause-effect structure with :func:`pyphi.visualize.plot_ces`."""
        from pyphi.visualize import plot_ces

        return plot_ces(self.ces, **kwargs)

    def _describe(self, verbosity: int) -> Description:
        # Reuse the cause-effect structure's flat rich card, which folds in
        # the embedded SIA at FULL verbosity.
        desc = self.ces._describe(verbosity)
        sections = list(desc.sections)
        # Show a nondefault version or the family known from a legacy file.
        if self.formalism != IITConfig.version:
            first = sections[0]
            sections[0] = replace(
                first, rows=(*first.rows, Row("Formalism", self.formalism))
            )
        if verbosity < FULL and getattr(self.sia, "partition", None) is not None:
            # Below FULL the structure card does not embed the SIA; show the
            # system-level facts a reader needs to interpret φₛ.
            sections.append(Section(label="System", rows=self._system_rows()))
        phi_label = self._phi_label
        return Description(
            title="Analysis",
            sections=tuple(sections),
            compact=f"Analysis({phi_label}={format_value(self.phi)})",
        )

    def _system_rows(self) -> tuple[Row, ...]:
        from pyphi.models.partitions import concise_partition

        rows = [Row("Units", self.sia._system_label())]
        if self.sia.current_state is not None:
            rows.append(Row("Current state", self.sia.current_state))
        state = getattr(self.sia, "system_state", None)
        if state is not None:
            if state.cause is not None:
                rows.append(Row("Specified cause state", state.cause.state))
            if state.effect is not None:
                rows.append(Row("Specified effect state", state.effect.state))
        if self.formalism != "IIT_3_0" and self.sia._is_upper_bound_search():
            rows.append(Row("Search", self.sia._upper_bound_search_label()))
            if self.sia.partition_score is not None:
                rows.append(Row("Pre-cap partition score", self.sia.partition_score))
        rows.append(Row("MIP", concise_partition(self.sia.partition)))
        # A null result records why φₛ is zero without evaluating partitions.
        rows.extend(
            Row(f"Why {self._phi_label} = 0", reason.description)
            for reason in self.sia.reasons or ()
        )
        pre_spec_phi = getattr(self.sia, "pre_specificity_phi", None)
        if pre_spec_phi is not None:
            rows.append(Row(f"Pre-specificity {self._phi_label}", pre_spec_phi))
        # ii(s) enters φₛ only where the intrinsic-information requirement
        # applies (Mayner et al. 2026, Eq. 23); IIT 4.0 as published in 2023
        # does not use it.
        ii = getattr(self.sia, "intrinsic_information", None)
        if ii is not None and self.sia._applies_requirement():
            rows.append(Row("ii(s)", ii))
            findings = {f.kind: f for f in self.sia.explain().findings}
            binding = findings.get("requirement_binding")
            if binding is not None:
                direction = dict(binding.detail)["direction"]
                rows.append(Row("Requirement binds", f"{binding.value} ({direction})"))
            # An irreducible system whose φₛ is zero only because it has no
            # intrinsic information: say so, since nothing else on the card does.
            sides = dict(getattr(findings.get("binding_direction"), "detail", ()))
            precision = _recorded_precision(self)
            if (
                binding is not None
                and binding.value == "differentiation"
                and numerics.is_zero(ii, precision=precision)
                and sides
                and numerics.is_positive(min(sides.values()), precision=precision)
            ):
                rows.append(
                    Row(f"Why {self._phi_label} = 0", "no repertoire of alternatives")
                )
        return tuple(rows)

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "formalism": self.formalism,
            "subset": tuple(int(i) for i in self.system.unit_indices),
            "state": tuple(int(x) for x in self.system.state),
            "current_state": tuple(int(x) for x in self.system.proper_state),
            **_structure_record(self.sia, self.ces),
        }

    def to_pandas(self) -> pd.DataFrame:
        """A one-row DataFrame that identifies the analysis and gives its
        values.

        The identifiers are ``formalism`` (the version name), ``subset``
        (the system's sorted unit indices) and ``state`` (the substrate's
        state), as in a sweep's rows, and ``current_state`` (the system's
        state), as in the SIA's own row. The values are φₛ (``phi``),
        ``normalized_phi``, Φ (``big_phi``), ``n_distinctions``,
        ``sum_phi_d`` and ``sum_phi_r``, the same columns as a sweep's rows
        for ``compute="ces"`` or ``compute=None``.
        """
        return super().to_pandas()


def _structure_record(sia: Any, ces: CauseEffectStructure) -> dict[str, Any]:
    """The scalar summary of one system's analysis, keyed by column name.

    IIT 3.0 defines no relations and no structure integrated information, so
    there ``sum_phi_r`` and ``big_phi`` are NaN rather than zero.
    """
    from pyphi.models.quality import structure_quality
    from pyphi.models.quality import system_quality

    relations = ces.relations
    iit3 = system_phi_label(ces.config, sia) == "Φ"
    return {
        "phi": float(sia.phi),
        "normalized_phi": float(getattr(sia, "normalized_phi", float("nan"))),
        "big_phi": float("nan") if iit3 else float(ces.big_phi),
        "n_distinctions": len(ces.distinctions),
        "sum_phi_d": float(ces.distinctions.sum_phi()),
        "sum_phi_r": (
            float("nan")
            if isinstance(relations, NullRelations)
            else float(relations.sum_phi())
        ),
        **system_quality(sia),
        **structure_quality(ces),
    }


_COMPUTE_NAMES = ("sia", "ces", "distinctions", "full")


type Product = Literal["sia", "ces", "distinctions", "full"]
type Compute = Product | Callable[[System], Any] | None


@dataclass(frozen=True, slots=True)
class AnalysisRequest:
    """The validated product and candidate limits shared by cost and execution."""

    compute: Compute
    scope: Any
    congruent: bool
    bounds: Any = None

    @classmethod
    def resolve(
        cls,
        compute: Compute,
        *,
        scope: Any = None,
        congruent: bool = True,
        grains: Any = None,
        subset: Any = None,
    ) -> AnalysisRequest:
        """Normalize names and validate scientific restrictions before dispatch."""
        _check_compute(compute)
        if not callable(compute) and compute == "full":
            compute = None
        _validate_scope(scope, compute)
        _validate_congruent(congruent, compute)
        if grains is None or grains is False:
            return cls(compute, scope, congruent)
        return cls(
            compute, scope, congruent, _grain_bounds(grains, subset, compute, scope)
        )

    @property
    def needs_system_search(self) -> bool:
        """Does a built-in request require system partition evaluation?"""
        return self.compute != "distinctions"

    @property
    def needs_distinctions(self) -> bool:
        """Does the requested output include distinctions?"""
        return self.compute != "sia"


def _grain_bounds(grains, subset, compute, scope):
    from pyphi.macro.search import SearchBounds

    if subset is not None:
        raise ValueError(
            "grains cannot be combined with subset: the grain search "
            "assembles candidate systems over the whole universe"
        )
    if compute is not None:
        raise ValueError(
            "grains cannot be combined with compute: the grain search "
            "returns its ComplexesResult"
        )
    if scope is not None:
        raise ValueError(
            "grains cannot be combined with scope: the grain search "
            "evaluates candidate systems at the SIA level"
        )
    if grains is True:
        bounds = SearchBounds()
    elif isinstance(grains, SearchBounds):
        bounds = grains
    else:
        raise ValueError(
            f"grains must be True, False, or a SearchBounds instance; got {grains!r}"
        )
    return bounds


def _normalize_compute(
    compute: Any, *, scope: Any = None, congruent: bool = True
) -> Any:
    """Validate the requested computation once, before iterating systems."""
    return AnalysisRequest.resolve(compute, scope=scope, congruent=congruent).compute


def _check_compute(compute: Any) -> None:
    """Raise ``ValueError`` unless ``compute`` is in the shared vocabulary:
    ``None``, a name in ``_COMPUTE_NAMES``, or a callable."""
    if (
        compute is None
        or callable(compute)
        or (isinstance(compute, str) and compute in _COMPUTE_NAMES)
    ):
        return
    raise ValueError(
        f"unknown compute: {compute!r}; expected 'sia', 'ces', 'distinctions', "
        "'full', a callable, or None for the full Analysis bundle"
    )


def _validate_scope(scope: Any, compute: Any) -> None:
    """Validate ``scope`` against normalized ``compute``."""
    if scope is None:
        return
    from pyphi.scope import CESScope

    if not isinstance(scope, CESScope):
        raise TypeError(f"scope must be a CESScope or None; got {type(scope).__name__}")
    if compute == "sia":
        raise ValueError("scope cannot be combined with compute='sia'")
    if callable(compute):
        raise ValueError("scope cannot be combined with a callable compute")


def _validate_congruent(congruent: Any, compute: Any) -> bool:
    """Validate ``congruent`` against normalized ``compute``."""
    if not isinstance(congruent, bool):
        raise TypeError(f"congruent must be a bool; got {type(congruent).__name__}")
    if not congruent and compute != "distinctions":
        raise ValueError("congruent=False can only be used with compute='distinctions'")
    return congruent


def _run_compute(
    system: System,
    compute: Any,
    *,
    scope: Any = None,
    congruent: bool = True,
) -> Any:
    """Run a validated, normalized selection for one system."""
    if callable(compute):
        return compute(system)
    if compute == "sia":
        return system.sia()
    if compute == "ces":
        return system.ces(scope=scope)
    if compute == "distinctions":
        return system.distinctions(congruent=congruent, scope=scope)
    ces = system.ces(scope=scope)
    return Analysis(system=system, sia=ces.sia, ces=ces)


def analyze(
    substrate: Any,
    state: tuple[Any, ...],
    *,
    subset: Any = None,
    formalism: str | None = None,
    compute: Compute = None,
    scope: Any = None,
    congruent: bool = True,
    grains: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> Analysis | Any:
    """Analyze one candidate system over ``substrate`` in ``state``, or run
    a grain search over the whole substrate.

    Parameters
    ----------
    substrate
        The substrate to analyze.
    state : tuple
        One state label per unit, as in :class:`System`. For positional
        indices use :meth:`Substrate.state_from_indices`. When the bounds' maximum micro
        grain (``max_update_grain ** max_depth``) exceeds 1, a sequence of
        that many micro states (oldest first) instead — see
        :func:`pyphi.macro.complexes`.
    subset : optional
        Node indices of the candidate system; ``None`` uses the whole
        substrate. Incompatible with ``grains``.
    formalism : str or None, optional
        Leave unset to compute IIT under the active configuration. Pass an
        earlier version's name (``"IIT_4_0_2023"`` or ``"IIT_3_0"``) only to
        reproduce published results; it applies to this call only. The name
        a preset is exported under (``"iit3"``) and the preset itself
        (``pyphi.iit3``) select the same version; a modified copy of a preset
        raises ``ValueError``, since this argument only selects published
        versions (apply modified settings with ``pyphi.config.override`` and
        leave ``formalism`` unset). ``"IIT_4_0_2026"`` names the
        default; passing it applies that version's complete preset, which
        differs from leaving ``formalism`` unset only if the active
        configuration has been customized. See :doc:`/howto/earlier-versions`.
    compute : optional
        ``None`` returns an :class:`Analysis` bundle; ``"sia"``, ``"ces"``,
        or ``"distinctions"`` returns the raw result object; a callable
        returns ``compute(system)``. Incompatible with ``grains``.
        ``"distinctions"`` skips the system-partition search. Under IIT 4.0
        it still searches for the system's specified state by default,
        as in :meth:`System.distinctions(congruent=True)
        <pyphi.system.System.distinctions>`. Calling that method directly
        defaults to the unfiltered set.
    scope : CESScope or None, optional
        Restrict which mechanisms and purviews are evaluated for ``compute``
        in ``(None, "full", "ces", "distinctions")`` (see
        :class:`~pyphi.scope.CESScope`). Incompatible with
        ``grains``, ``compute="sia"``, or a callable ``compute``. Check
        :attr:`~pyphi.models.ces.CauseEffectStructure.big_phi_is_lower_bound`
        to test whether a scoped structure certifies a lower bound on full Φ
        for the same specified state.
    congruent : bool, optional
        Only used with ``compute="distinctions"`` (default ``True``). When
        ``True``, filters distinctions for congruence with the system's
        specified state. Pass ``congruent=False`` to skip system-level
        specified-state search and return the unfiltered
        :class:`~pyphi.models.distinctions.UnresolvedDistinctions` — useful
        past the exact system specified-state treewidth ceiling (for example,
        15×15 to 20×20 2D grids with a ``scope``). Passing ``congruent=False``
        with any other ``compute`` value raises ``ValueError``.
    grains : optional
        ``None`` or ``False`` analyzes the single candidate system. ``True``
        runs the bounded intrinsic-unit search with default
        :class:`~pyphi.macro.SearchBounds`; a
        :class:`~pyphi.macro.SearchBounds` instance runs it with those
        bounds. The search returns its
        :class:`~pyphi.macro.ComplexesResult`.
    parallel : bool or None, optional
        ``None`` follows the configuration. ``True`` runs this call in
        parallel: a single system at the system-partition, purview and
        distinction levels, a grain search over its candidate systems.
        ``False`` runs it sequentially. Finer control is through the
        per-level options in ``config.infrastructure``; see
        :doc:`/howto/parallel`.
    progress : bool or None, optional
        Show progress bars; ``None`` follows
        ``config.infrastructure.progress_bars``.

    Returns
    -------
    Analysis
        The full analysis bundle; the raw result object when ``compute``
        selects one; or the grain search's
        :class:`~pyphi.macro.ComplexesResult` when ``grains`` is set.

    Raises
    ------
    ValueError
        If ``formalism`` is not a known version name; if ``compute`` is not
        ``"sia"``, ``"ces"``, ``"distinctions"``, a callable, or ``None``; if
        ``grains`` is not a bool, a :class:`~pyphi.macro.SearchBounds`, or
        ``None``; if ``grains`` is combined with ``subset``, ``compute``, or
        ``scope``; or if ``scope`` is combined with ``compute="sia"`` or a
        callable ``compute``.
    TypeError
        If ``scope`` is neither ``None`` nor a :class:`~pyphi.scope.CESScope`.
    """
    request = AnalysisRequest.resolve(
        compute, scope=scope, congruent=congruent, grains=grains, subset=subset
    )
    bounds = request.bounds

    # Grain search owns its parallel levels. Isolate assignments even when
    # a caller supplies a custom compute function and no other options.
    with analysis_context(
        formalism,
        parallel=parallel if bounds is None else None,
        progress=progress,
        isolate=True,
    ):
        if bounds is not None:
            from pyphi.macro.search import complexes as grain_complexes

            return grain_complexes(
                substrate, state, bounds=bounds, parallel=parallel, progress=progress
            )
        return _run_compute(
            System(substrate, state, subset=subset),
            request.compute,
            scope=request.scope,
            congruent=request.congruent,
        )


@dataclass(frozen=True, eq=False, repr=False)
class TrajectoryAnalysis(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """Time-ordered states and the cached result for each reachable distinct state.

    ``states`` and the keys of ``unique_results`` are positional state indices.
    ``skipped`` lists distinct unreachable states in order of first visit.
    """

    states: tuple[tuple[int, ...], ...]
    unique_results: Mapping[tuple[int, ...], Any]
    skipped: tuple[tuple[int, ...], ...]
    _frame: pd.DataFrame
    config: ConfigSnapshot | None = None
    provenance: Provenance | None = None

    # The underlying DataFrame is mutable, so a trajectory analysis has no hash.
    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TrajectoryAnalysis):
            return NotImplemented
        if len(self._frame) or len(other._frame):
            same_frame = self._frame.equals(other._frame)
        else:
            same_frame = list(self._frame.columns) == list(other._frame.columns)
        return (
            self.states == other.states
            and dict(self.unique_results) == dict(other.unique_results)
            and self.skipped == other.skipped
            and same_frame
            and scientific_config(self.config) == scientific_config(other.config)
        )

    @property
    def df(self) -> pd.DataFrame:
        """One row per time step, including skipped visits."""
        return self._frame

    @property
    def results(self) -> tuple[Any, ...]:
        """Cached results in visit order, with None for skipped time steps."""
        return tuple(self.unique_results.get(state) for state in self.states)

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.results)

    def __getitem__(self, index: Any) -> Any:
        return self.results[index]

    def _describe(self, verbosity: int) -> Description:
        steps = len(self.states)
        unique = len(self.unique_results)
        rows = [
            Row("Time steps", steps),
            Row("Distinct states analyzed", unique),
            Row("Distinct states skipped", len(self.skipped)),
        ]
        if self.config is not None:
            rows.append(Row("Formalism", self.config.formalism.iit.version))
        sections = [Section(rows=tuple(rows))]
        return Description(
            title="Trajectory analysis",
            sections=append_provenance_section(sections, self.provenance, verbosity),
            compact=f"TrajectoryAnalysis({steps} steps, {unique} states analyzed)",
        )

    def _to_pandas(self) -> pd.DataFrame:
        """Return one row per time step, including skipped visits."""
        return self._frame.copy()

    def summary(self) -> pd.DataFrame:
        """Descriptive statistics of numeric results, weighting each visit equally."""
        values = self._frame.drop(columns=["time"]).select_dtypes(include="number")
        return values.describe() if len(values.columns) else values

    def plot(self, **kwargs: Any) -> Any:
        """Plot this trajectory analysis with :func:`pyphi.visualize.plot_trajectory`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_trajectory`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_trajectory`.
        """
        from pyphi.visualize import plot_trajectory

        return plot_trajectory(self, **kwargs)


def analyze_trajectory(
    substrate: Substrate,
    states: Iterable[Sequence[Any]],
    *,
    subset: Any = None,
    formalism: Any = None,
    compute: Compute = "sia",
    scope: Any = None,
    congruent: bool = True,
    on_unreachable: str = "raise",
    parallel: bool | None = None,
    progress: bool | None = None,
) -> TrajectoryAnalysis:
    """Analyze each distinct state once and restore trajectory order.

    Parameters
    ----------
    substrate : Substrate
        The substrate shared by every time step.
    states : iterable of sequences
        One full state per time step, using the same state labels as System.
        States from ``substrate.simulate(...)`` can be passed directly.
        For plain positional tuples on integer-labelled substrates, pass
        ``(substrate.state_from_indices(s) for s in path)``.
    subset : sequence, optional
        Unit indices or names of the candidate system. Defaults to all units.
    formalism : optional
        Selects the IIT preset as in :func:`analyze`.
    compute : str, callable or None, optional
        The sweep computation. A callable is evaluated once per distinct state,
        so each visit to that state shares the same result.
    scope : CESScope or None, optional
        Restrict which mechanisms and purviews are evaluated for ``compute``
        in ``(None, "full", "ces", "distinctions")``, as in :func:`analyze`.
    congruent : bool, optional
        Only used with ``compute="distinctions"`` (default ``True``); pass
        ``False`` to skip system-level congruence filtering, as in
        :func:`analyze`.
    on_unreachable : {"raise", "skip"}, optional
        Raise on an unreachable state (the explicit-state sweep convention),
        or keep its time steps with ``reachable=False`` and missing quantities.
    parallel, progress : bool or None, optional
        Run distinct states in parallel or display progress, as in a sweep.

    Returns
    -------
    TrajectoryAnalysis
        Cached analyses and a per-step table with a zero-based time column.
    """
    import numpy as np
    import pandas as pd

    from pyphi.conf import config
    from pyphi.conf._helpers import check_on_unreachable
    from pyphi.conf._helpers import check_parallel_flag
    from pyphi.conf._helpers import check_progress_flag
    from pyphi.sweeps import _extract_row
    from pyphi.sweeps import _quantity_frame
    from pyphi.sweeps import _quantity_schema
    from pyphi.sweeps import _run_cells
    from pyphi.sweeps import _Skipped

    start = time.perf_counter()
    compute = _normalize_compute(compute, scope=scope, congruent=congruent)
    on_unreachable_mode = check_on_unreachable(on_unreachable)
    progress = check_progress_flag(progress)
    parallel = check_parallel_flag(parallel)
    formalism = presets.canonical(formalism)
    units = substrate.unit_labels.coerce_to_indices(subset)
    # Memoize state coercion by (type, value) so _StateIndices and plain tuples
    # never collide while long trajectories avoid re-validating repeated visits.
    coerced_cache: dict[tuple[type, Any], tuple[int, ...]] = {}
    path_list: list[tuple[int, ...]] = []
    state_space = substrate.state_space
    for raw_state in states:
        if isinstance(raw_state, tuple):
            cache_key = (type(raw_state), raw_state)
            coerced = coerced_cache.get(cache_key)
            if coerced is None:
                coerced = _coerce_state_to_indices(raw_state, state_space)
                coerced_cache[cache_key] = coerced
        else:
            coerced = _coerce_state_to_indices(raw_state, state_space)
        path_list.append(coerced)
    path = tuple(path_list)
    distinct = dict.fromkeys(path)
    cells = [(0, units, state) for state in distinct]
    with config.override(**formalism_preset(formalism)):
        resolved_config = config.snapshot()
    label = formalism if formalism is not None else "active config"
    results = _run_cells(
        {0: substrate},
        formalism,
        cells,
        compute,
        on_unreachable_mode == "skip",
        parallel=parallel,
        progress=progress,
        desc=f"analyze_trajectory[{label}]",
        scope=scope,
        congruent=congruent,
    )
    unique = {}
    skipped = []
    records = {}
    for state, result in zip(distinct, results, strict=True):
        if isinstance(result, _Skipped):
            skipped.append(state)
            records[state] = {}
        else:
            unique[state] = result
            records[state] = _extract_row(result, compute)
    frame = pd.DataFrame(
        {
            "time": range(len(path)),
            "formalism": resolved_config.formalism.iit.version,
            "subset": [units] * len(path),
            "state": list(path),
            "reachable": [state in unique for state in path],
        }
    )
    columns, numeric_columns = _quantity_schema(compute)
    distinct_list = list(distinct)
    unique_quantities = _quantity_frame(
        [records[state] for state in distinct_list],
        columns=columns,
        numeric_columns=numeric_columns,
    )
    if path:
        state_to_idx = {state: i for i, state in enumerate(distinct_list)}
        step_indices = np.fromiter(
            (state_to_idx[state] for state in path), dtype=np.intp, count=len(path)
        )
        quantities = unique_quantities.take(step_indices).reset_index(drop=True)
    else:
        quantities = unique_quantities
    return TrajectoryAnalysis(
        path,
        MappingProxyType(unique),
        tuple(skipped),
        pd.concat(
            [frame, quantities.drop(columns=list(frame.columns), errors="ignore")],
            axis=1,
        ),
        config=resolved_config,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
