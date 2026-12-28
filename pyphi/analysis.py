"""Analyze a system in one call.

:func:`analyze` takes a substrate and a state, and returns an :class:`Analysis`: the
system's integrated information φₛ, its minimum partition, its distinctions and
relations, and Φ. :func:`analyze_trajectory` does the same for a sequence of states.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import KW_ONLY
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

from pyphi import numerics
from pyphi import validate
from pyphi._workflow import append_provenance_section
from pyphi._workflow import run_batch
from pyphi._workflow import scientific_config
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf._analysis import analysis_context
from pyphi.conf._helpers import check_on_unreachable
from pyphi.conf.formalism import IITConfig
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.data_structures.frozen_map import FrozenMap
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
from pyphi.relations import NullRelations
from pyphi.scope import CESScope
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.system import _check_substrate

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True, repr=False)
class Analysis(Displayable, ToPandasMixin, Serializable):
    """The result of analyzing one system, returned by :func:`pyphi.analyze`.

    It combines the two parts of an IIT analysis: whether the system exists as one whole
    (``sia``), and what its cause-effect structure is (``ces``).

    Attributes
    ----------
    system : System
        The system that was analyzed: a set of units in a state.
    sia : SystemIrreducibilityAnalysis
        φₛ and what determines it: the state that the system specifies, its minimum
        partition and its intrinsic information.
    ces : CauseEffectStructure
        The distinctions and the relations among them, with their total Φ.

    Notes
    -----
    ``phi`` and ``big_phi`` are different quantities. ``phi`` is φₛ, the system
    integrated information, which decides whether the system exists as one whole.
    ``big_phi`` is Φ, the structure integrated information, which is the sum of φ over
    its distinctions and relations. A system with φₛ = 0 can have a positive Φ.

    An analysis does not say whether the system is a complex. For that, its φₛ has to be
    compared with those of the systems that share units with it. See
    :meth:`Substrate.complexes <pyphi.substrate.Substrate.complexes>`.

    Under IIT 3.0, ``phi`` is that version's Φ, the structure has no relations, and
    ``big_phi`` is not defined. See :doc:`/howto/earlier-versions`.
    """

    system: System
    sia: Any
    ces: CauseEffectStructure

    @property
    def phi(self) -> float:
        """φₛ, the system integrated information. Under IIT 3.0, that version's Φ."""
        return float(self.sia.phi)

    @property
    def config(self) -> ConfigSnapshot | None:
        """The settings that the analysis was computed with.

        None for a file saved without them.
        """
        return self.sia.config or self.ces.config

    @property
    def provenance(self) -> Provenance | None:
        """A record of the versions, time and platform used for the computation.

        None if it was not recorded.
        """
        return self.ces.provenance or self.sia.provenance

    def with_provenance(self, **fields: Any) -> Analysis:
        """Add to the provenance record, and return this analysis.

        Parameters
        ----------
        **fields : Any
            Fields of :class:`~pyphi.provenance.Provenance` to set, such as ``note``.

        Returns
        -------
        Analysis
            The same object, whose records have been updated.
        """
        self.ces.with_provenance(**fields)
        if hasattr(self.sia, "with_provenance"):
            self.sia.with_provenance(**fields)
        return self

    @property
    def formalism(self) -> str:
        """The version of IIT that was used, such as ``"IIT_4_0_2026"``.

        The others are ``"IIT_4_0_2023"`` and ``"IIT_3_0"``. An old file that does not
        record its settings only gives ``"IIT_4_0"`` or ``"IIT_3_0"``.
        """
        return _recorded_formalism(self.sia, self.ces.config)

    @property
    def _phi_label(self) -> str:
        return system_phi_label(self.ces.config, self.sia)

    @property
    def big_phi(self) -> float:
        """Φ, the structure integrated information.

        This is the sum of φ over the distinctions and relations of the cause-effect
        structure.

        Raises
        ------
        AttributeError
            Under IIT 3.0, which has no relations. That version's Φ is :attr:`phi`.
        """
        return float(self.ces.big_phi)

    @property
    def distinctions(self):
        """The distinctions of the cause-effect structure."""
        return self.ces.distinctions

    @property
    def relations(self):
        """The relations among the distinctions.

        By default, their number and their total φ are computed with a formula. Use
        ``relations.materialize()`` to list them, if there are few enough.
        """
        return self.ces.relations

    def explain(self) -> Explanation:
        """Explain what determined φₛ, and add the structure's φ totals.

        Returns
        -------
        Explanation
            One row for each finding: the minimum partition, the runner-up, how close
            the choices were, and which of the quantities that make up φₛ is the
            smallest. ``to_pandas()`` gives them as a table.
        """
        return self.ces.explain()

    def diff(self, other: Analysis) -> ResultDiff:
        """Compare this analysis with another one.

        Use it to see the effect of a change, for example of cutting a connection
        (:meth:`Substrate.lesion <pyphi.substrate.Substrate.lesion>`) or of using
        another state.

        Parameters
        ----------
        other : Analysis
            The analysis to compare with. Differences are ``other`` minus this one.

        Returns
        -------
        ResultDiff
            The differences: ``delta_phi`` for φₛ, ``delta_big_phi`` for Φ, and
            ``changes``, a list of everything that changed, including the distinctions
            that were gained or lost.

        Raises
        ------
        TypeError
            If ``other`` is not an :class:`Analysis`.

        Notes
        -----
        Values are treated as equal if they agree to the ``precision`` that the analyses
        were computed with, or the finer of the two if they differ.
        """
        if not isinstance(other, Analysis):
            raise TypeError(f"expected another Analysis, got {type(other).__name__}")
        system = self.sia.diff(other.sia)
        structure = self.ces.diff(other.ces)
        changes = structure.changes
        subject = system.subject
        if structure.delta_big_phi is not None:
            if structure.delta_big_phi:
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
        """Draw the cause-effect structure as an interactive figure.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        **kwargs : Any
            Options for :func:`pyphi.visualize.plot_ces`.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
        """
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
                rows.append(
                    Row(
                        "Normalized φ before the ii(s) requirement",
                        self.sia.partition_score,
                    )
                )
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
            if (
                binding is not None
                and binding.value == "differentiation"
                and numerics.is_nonpositive(ii)
                and sides
                and numerics.strictly_positive(min(sides.values()))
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
        """Return the values of the analysis as a table with one row.

        Use :func:`pandas.concat` to combine the rows of several analyses. For one row
        per distinction, use ``analysis.distinctions.to_pandas()``.

        Returns
        -------
        pandas.DataFrame
            The columns include ``formalism``, ``subset`` (unit indices), ``state`` (of
            the substrate), ``current_state`` (of the system), ``phi`` (φₛ),
            ``big_phi`` (Φ), ``n_distinctions``, ``sum_phi_d`` and ``sum_phi_r``. The
            names are the same as in the table of a :func:`pyphi.sweep`.
        """
        return super().to_pandas()


def _structure_record(sia: Any, ces: CauseEffectStructure) -> dict[str, Any]:
    """The values that summarize one system's analysis, by column name.

    Under IIT 3.0, which has no relations and no Φ in the sense of IIT 4.0,
    ``sum_phi_r`` and ``big_phi`` are NaN and not 0.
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
    """One analysis: a system, what to compute for it, and by which version of IIT.

    :func:`analyze`, :func:`pyphi.estimate_analysis`, :func:`pyphi.sweep` and
    :func:`analyze_trajectory` make requests, so all of them accept the same options
    and check them in the same way. Make one yourself to estimate an analysis and then
    run it. Its arguments are those of :func:`analyze`, and ``mip_search``.

    Attributes
    ----------
    substrate : Substrate
        The network that the units belong to.
    state : tuple of int or None
        The state of every unit of the network, as indices. An estimate does not need
        it. For a search over grains, it is a tuple of such states, oldest first.
    subset : tuple of int or None
        The units of the system, as indices. None for a search over grains.
    formalism : str or None
        The version of IIT, such as ``"IIT_4_0_2023"``. None stands for the active
        configuration.
    compute : str, callable or None
        What to compute. None stands for everything.
    scope : CESScope or None
        The mechanisms and purviews to evaluate. None stands for all of them.
    congruent : bool
        Whether ``compute="distinctions"`` leaves out distinctions that do not agree
        with the state that the system specifies.
    grains : SearchBounds or None
        The limits of a search over grains. None stands for the analysis of one system.
    mip_search : {"EXACT", "UPPER_BOUND"} or None
        How to search for minimum partitions. None stands for the active configuration.

    Raises
    ------
    ValueError
        If an option is unknown, options that exclude each other are combined, or the
        state or the units do not fit the network.
    TypeError
        If ``substrate`` is not a :class:`~pyphi.substrate.Substrate`, or ``scope`` is
        not a :class:`~pyphi.scope.CESScope`.

    Examples
    --------
    >>> import pyphi
    >>> from pyphi.analysis import AnalysisRequest
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> request = AnalysisRequest(substrate, (0, 1, 1), subset=("A", "B"))
    >>> request.estimate().mechanisms
    3
    >>> round(request.run().phi, 4)
    0.0405
    """

    substrate: Substrate
    state: Any = None
    _: KW_ONLY
    subset: Any = None
    formalism: str | None = None
    compute: Compute = None
    scope: Any = None
    congruent: bool = True
    grains: Any = None
    mip_search: str | None = None

    def __post_init__(self) -> None:
        _check_substrate(self.substrate)
        _check_options(self.compute, self.scope, self.congruent)
        grains = self._bounds()
        state, subset = self.state, self.subset
        if grains is None:
            subset = self.substrate.unit_labels.coerce_to_indices(subset)
        if state is not None:
            state = self._indices(state, grains)
        for name, value in {
            "state": state,
            "subset": subset,
            "formalism": presets.canonical(self.formalism),
            "compute": None if self.compute == "full" else self.compute,
            "grains": grains,
        }.items():
            object.__setattr__(self, name, value)

    def _bounds(self) -> Any:
        """Return the limits of a search over grains, or None if there is none."""
        if self.grains is None or self.grains is False:
            return None
        from pyphi.macro.search import SearchBounds

        for name in ("subset", "compute", "scope"):
            if getattr(self, name) is not None:
                raise ValueError(
                    f"grains cannot be combined with {name}: the search compares the "
                    "φₛ of all systems at every grain"
                )
        bounds = SearchBounds() if self.grains is True else self.grains
        if not isinstance(bounds, SearchBounds):
            raise ValueError(
                f"grains must be True, False, or a SearchBounds instance; got {bounds!r}"
            )
        return bounds

    def _indices(self, state: Any, bounds: Any) -> tuple[Any, ...]:
        """Return the state, or the states of a search over grains, as indices."""
        if bounds is None:
            return validate._coerce_state(state, self.substrate.state_space)
        from pyphi.macro.tpm import _normalized_history

        return _normalized_history(self.substrate, state, bounds.max_micro_grain)

    @property
    def needs_system_search(self) -> bool:
        """Whether the partitions of the system have to be searched."""
        return self.compute != "distinctions"

    @property
    def needs_distinctions(self) -> bool:
        """Whether distinctions have to be computed."""
        return self.compute != "sia"

    def settings(
        self, *, parallel: bool | None = None, progress: bool | None = None
    ) -> AbstractContextManager[Any]:
        """Return a context manager that applies the settings of the analysis.

        Parameters
        ----------
        parallel, progress : bool, optional
            As for :func:`analyze`.
        """
        return analysis_context(
            self.formalism,
            parallel=parallel,
            progress=progress,
            mip_search=self.mip_search,
            isolate=True,
        )

    def run(self, *, parallel: bool | None = None, progress: bool | None = None) -> Any:
        """Run the analysis, as :func:`analyze` does.

        Parameters
        ----------
        parallel, progress : bool, optional
            As for :func:`analyze`.
        """
        if self.grains is not None:
            from pyphi.macro.search import complexes

            # The search over grains divides its work in its own way.
            with self.settings(progress=progress):
                return complexes(
                    self.substrate,
                    self.state,
                    bounds=self.grains,
                    parallel=parallel,
                    progress=progress,
                )
        with self.settings(parallel=parallel, progress=progress):
            system = System(self.substrate, self.state, subset=self.subset)
            if callable(self.compute):
                return self.compute(system)
            if self.compute == "sia":
                return system.sia()
            if self.compute == "distinctions":
                return system.distinctions(congruent=self.congruent, scope=self.scope)
            ces = system.ces(scope=self.scope)
            if self.compute == "ces":
                return ces
            return Analysis(system=system, sia=ces.sia, ces=ces)

    def estimate(self, limit: int = 1_000_000) -> Any:
        """Count the work of the analysis, as :func:`pyphi.estimate_analysis` does.

        Parameters
        ----------
        limit : int, optional
            The largest number of steps to spend on counting. It has no effect on a
            search over grains, whose systems are counted without listing them.
        """
        if callable(self.compute):
            raise ValueError(
                "the cost of a function cannot be estimated; estimate the analysis that "
                "it runs instead, with compute='sia', 'ces' or 'distinctions'"
            )
        with self.settings():
            if self.grains is not None:
                from pyphi.macro.estimate import estimate_search

                return estimate_search(self.substrate, bounds=self.grains)
            from pyphi.cost import _estimate_analysis

            return _estimate_analysis(self, limit)


def _check_options(compute: Any, scope: Any = None, congruent: Any = True) -> None:
    """Raise an error if options are unknown or exclude each other."""
    if not (
        compute is None
        or callable(compute)
        or (isinstance(compute, str) and compute in _COMPUTE_NAMES)
    ):
        raise ValueError(
            f"unknown compute: {compute!r}; expected 'sia', 'ces', 'distinctions', "
            "'full', a function, or None for the full analysis"
        )
    if scope is not None:
        if not isinstance(scope, CESScope):
            raise TypeError(
                f"scope must be a CESScope or None; got {type(scope).__name__}"
            )
        if compute == "sia" or callable(compute):
            what = "a function as compute" if callable(compute) else "compute='sia'"
            raise ValueError(f"scope cannot be combined with {what}")
    if not isinstance(congruent, bool):
        raise TypeError(f"congruent must be a bool; got {type(congruent).__name__}")
    if not congruent and compute != "distinctions":
        raise ValueError("congruent=False can only be used with compute='distinctions'")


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
    """Analyze a system: a set of units in a state.

    Parameters
    ----------
    substrate : Substrate
        The network that the units belong to.
    state : Sequence
        The current state of every unit of the substrate, in order. For a search over
        grains with update grains above 1, a sequence of such states, oldest first.
    subset : Sequence of int or str, optional
        The units of the system, as indices or labels. The other units are treated as
        background. By default, the system is the whole substrate.
    formalism : str, optional
        An earlier version of IIT to use for this call, ``"IIT_4_0_2023"`` or
        ``"IIT_3_0"``. Its complete preset is applied, which overrides your settings.
        By default, the active configuration is used. See
        :doc:`/howto/earlier-versions`.
    compute : {"sia", "ces", "distinctions"} or callable, optional
        Compute and return only a part of the analysis:

        - ``"sia"``: φₛ and what determines it. This is much faster.
        - ``"ces"``: the cause-effect structure.
        - ``"distinctions"``: the distinctions, without φₛ or the relations.
        - a function: whatever it returns when called with the
          :class:`~pyphi.system.System`.

        By default, everything is computed.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate, for networks that are too large for a
        complete structure. By default, all of them. See :doc:`/howto/large-systems`.
    congruent : bool, optional
        Only for ``compute="distinctions"``. By default, only the distinctions that
        agree with the state specified by the system are returned. If ``False``, that
        state is not computed, and all distinctions are returned, with their ties
        unresolved.
    grains : bool or SearchBounds, optional
        Search for the grain of the units at which φₛ is highest, instead of analyzing
        one system. ``True`` uses the default limits, and a
        :class:`~pyphi.macro.SearchBounds` sets them. It cannot be combined with
        ``subset``, ``compute`` or ``scope``. See :doc:`/howto/grain-search`.
    parallel : bool, optional
        Whether to use several processes. By default, the configuration decides. See
        :doc:`/howto/parallel`.
    progress : bool, optional
        Whether to show progress bars. By default, the configuration decides.

    Returns
    -------
    Analysis
        The complete analysis. With ``compute``, only the requested part. With
        ``grains``, a :class:`~pyphi.macro.ComplexesResult`.

    Raises
    ------
    ~pyphi.exceptions.StateUnreachableError
        If no previous state of the substrate can lead to ``state``.
    ValueError
        If an option is unknown, or if options that exclude each other are combined.
    TypeError
        If ``scope`` is not a :class:`~pyphi.scope.CESScope`.

    Notes
    -----
    The work grows faster than exponentially with the number of units. Use
    :func:`pyphi.estimate_analysis` before analyzing more than a handful.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))
    >>> round(analysis.phi, 4)  # φₛ, system integrated information
    0.0405
    >>> round(analysis.big_phi, 4)  # Φ, structure integrated information
    1.5627
    >>> len(analysis.distinctions), analysis.relations.num_relations()
    (3, 7)
    """
    return AnalysisRequest(
        substrate,
        state,
        subset=subset,
        formalism=formalism,
        compute=compute,
        scope=scope,
        congruent=congruent,
        grains=grains,
    ).run(parallel=parallel, progress=progress)


@dataclass(frozen=True, eq=False, repr=False)
class TrajectoryAnalysis(HasProvenance, Displayable, ToPandasMixin, Serializable):
    """The analyses of a sequence of states, from :func:`pyphi.analyze_trajectory`.

    Each distinct state is analyzed once. Use ``len()``, an index or a loop to get the
    result for each time step, or :attr:`df` for a table.

    Attributes
    ----------
    states : tuple[tuple[int, ...], ...]
        The state at each time step, as indices.
    unique_results : Mapping[tuple[int, ...], Any]
        The result for each distinct state.
    skipped : tuple[tuple[int, ...], ...]
        The states that were left out because no previous state leads to them, in the
        order in which they first occur.
    config : ConfigSnapshot or None
        The settings that were used.
    provenance : Provenance or None
        A record of how the results were computed.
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
        """The results as a table with one row per time step, skipped ones included."""
        return self._frame

    @property
    def results(self) -> tuple[Any, ...]:
        """The result at each time step, or None where the state was skipped."""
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
        """Return the mean, standard deviation and quantiles of each numeric column.

        Every time step has the same weight, so a state counts as often as it occurs.

        Returns
        -------
        pandas.DataFrame
            The table that :meth:`pandas.DataFrame.describe` gives.
        """
        values = self._frame.drop(columns=["time"]).select_dtypes(include="number")
        return values.describe() if len(values.columns) else values

    def plot(self, **kwargs: Any) -> Any:
        """Plot the results over time as an interactive figure.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        **kwargs : Any
            Options for :func:`pyphi.visualize.plot_trajectory`.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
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
    """Analyze a system at every step of a sequence of states.

    Each distinct state is analyzed only once, however often it occurs.

    Parameters
    ----------
    substrate : Substrate
        The network that the units belong to.
    states : Iterable of Sequence
        The state of every unit of the substrate at each time step, for example from
        ``substrate.simulate(...)``.
    subset : Sequence of int or str, optional
        The units of the system, as indices or labels. By default, all of them.
    formalism : str, optional
        An earlier version of IIT to use, as in :func:`analyze`.
    compute : {"sia", "ces", "distinctions"}, callable or None, optional
        What to compute for each state, as in :func:`analyze`. By default, only φₛ and
        what determines it (``"sia"``). ``None`` computes everything.
    scope : CESScope, optional
        The mechanisms and purviews to evaluate, as in :func:`analyze`.
    congruent : bool, optional
        Only for ``compute="distinctions"``, as in :func:`analyze`.
    on_unreachable : {"raise", "skip"}, optional
        What to do with a state that no previous state leads to. ``"skip"`` keeps its
        row in the table, with ``reachable`` set to ``False`` and no values.
    parallel : bool, optional
        Whether to analyze the states in several processes.
    progress : bool, optional
        Whether to show a progress bar.

    Returns
    -------
    TrajectoryAnalysis
        The results, and a table with one row per time step.

    Raises
    ------
    ~pyphi.exceptions.StateUnreachableError
        If a state is unreachable and ``on_unreachable`` is ``"raise"``.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> states = [(0, 1, 1), (0, 0, 0), (0, 1, 1)]
    >>> trajectory = pyphi.analyze_trajectory(substrate, states)
    >>> [round(result.phi, 4) for result in trajectory]
    [0.1339, 0.0674, 0.1339]
    """
    import pandas as pd

    from pyphi.sweeps import _extract_row
    from pyphi.sweeps import _quantity_frame
    from pyphi.sweeps import _run_request
    from pyphi.sweeps import _Skipped

    start = time.perf_counter()
    skip = check_on_unreachable(on_unreachable) == "skip"
    request = AnalysisRequest(
        substrate,
        subset=subset,
        formalism=formalism,
        compute=compute,
        scope=scope,
        congruent=congruent,
    )
    path = tuple(
        validate._coerce_state(state, substrate.state_space) for state in states
    )
    # Each distinct state is analyzed once, and has one row in the table of values.
    row = {state: i for i, state in enumerate(dict.fromkeys(path))}
    results = run_batch(
        partial(_run_request, skip=skip),
        [replace(request, state=state) for state in row],
        parallel=parallel,
        progress=progress,
        desc="analyze_trajectory",
    )
    analyzed = {
        state: result
        for state, result in zip(row, results, strict=True)
        if not isinstance(result, _Skipped)
    }
    with request.settings():
        settings = config.snapshot()
    steps = pd.DataFrame(
        {
            "time": range(len(path)),
            "formalism": settings.formalism.iit.version,
            "subset": [request.subset] * len(path),
            "state": list(path),
            "reachable": [state in analyzed for state in path],
        }
    )
    values = _quantity_frame(
        [
            _extract_row(analyzed[state], request.compute) if state in analyzed else {}
            for state in row
        ],
        request.compute,
    )
    values = values.iloc[[row[state] for state in path]].reset_index(drop=True)
    return TrajectoryAnalysis(
        path,
        FrozenMap(analyzed),
        tuple(state for state in row if state not in analyzed),
        pd.concat(
            [steps, values.drop(columns=list(steps.columns), errors="ignore")], axis=1
        ),
        config=settings,
        provenance=Provenance.capture(wall_time=time.perf_counter() - start),
    )
