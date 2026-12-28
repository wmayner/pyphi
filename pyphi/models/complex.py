# models/complex.py
"""Complexes, and the overlapping systems that they exclude."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from typing import Self

from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import system_phi_label
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.provenance import _recorded_formalism
from pyphi.provenance import _recorded_precision
from pyphi.serializable import Serializable

from . import cmp
from . import fmt
from .pandas import ToPandasMixin
from .pandas import records_to_frame


class ExcludedCandidate(Displayable, ToPandasMixin):
    """A candidate system that is not a complex because it shares units with one.

    Each :class:`Complex` lists such candidates in ``excluded``. By the exclusion
    postulate, overlapping systems cannot all be complexes.

    A candidate can have a higher φₛ than the complex that lists it. In that case
    a third system ruled it out: either another complex that shares units with it,
    or a system that tied with it in both φₛ and Φ (under IIT 3.0, in Φ), so that
    neither is a complex.

    Attributes
    ----------
    unit_indices : tuple[int, ...]
        The indices of the candidate's micro units.
    phi : float or None
        φₛ of the candidate, or ``None`` if it was not computed.
    macro_units : tuple or None
        The candidate's units, each with its constituents and grain, if it comes from
        a grain search. A micro unit is then a unit with a single constituent.
        ``None`` if the search did not consider grains.
    ii_ceiling : float or None
        An upper bound on φₛ, if the grain search computed one (see
        :func:`pyphi.macro.complexes <pyphi.macro.search.complexes>`).
    gated : bool
        True if φₛ was not computed, because its upper bound was below the φₛ of
        a complex that shares units with the candidate.
    """

    def __init__(
        self,
        unit_indices: Any,
        phi: Any,
        macro_units: Any = None,
        ii_ceiling: Any = None,
        gated: bool = False,
    ) -> None:
        self.unit_indices: tuple[int, ...] = tuple(unit_indices)
        self.phi: float | None = float(phi) if phi is not None else None
        self.macro_units: tuple[Any, ...] | None = (
            tuple(macro_units) if macro_units is not None else None
        )
        self.ii_ceiling: float | None = (
            float(ii_ceiling) if ii_ceiling is not None else None
        )
        self.gated: bool = bool(gated)

    def _pandas_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "unit_indices": self.unit_indices,
            "phi": float(self.phi) if self.phi is not None else None,
        }
        if self.ii_ceiling is not None:
            record["ii_ceiling"] = self.ii_ceiling
        if self.gated:
            record["gated"] = True
        if self.macro_units is not None:
            record["macro_units"] = self.macro_units
        return record

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        if self.phi is None:
            value = (
                f"φ ≤ {format_value(self.ii_ceiling)}"
                if self.ii_ceiling is not None
                else "gated"
            )
        else:
            value = f"φ={format_value(self.phi)}"
        return Description(
            title=cls,
            compact=f"{cls}({self.unit_indices}, {value})",
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExcludedCandidate):
            return NotImplemented
        if self.unit_indices != other.unit_indices or (self.phi is None) != (
            other.phi is None
        ):
            return False
        if self.phi is not None:
            assert other.phi is not None
            if not numerics.eq(self.phi, other.phi):
                return False
        if (self.ii_ceiling is None) != (other.ii_ceiling is None):
            return False
        if self.ii_ceiling is None:
            return True
        assert other.ii_ceiling is not None
        return numerics.eq(self.ii_ceiling, other.ii_ceiling)

    def __hash__(self) -> int:
        return hash(self.unit_indices)


class Complex(Displayable, cmp.OrderableByPhi, ToPandasMixin, Serializable):
    """A system that exists as one whole according to IIT, with what it excludes.

    The candidate system with the highest φₛ is a complex. Every candidate that
    shares units with it is excluded, and the rule is repeated among the rest
    (Albantakis et al. 2023, Eq. 25).
    :meth:`Substrate.complexes() <pyphi.substrate.Substrate.complexes>` returns
    all the complexes of a substrate, and :meth:`Substrate.maximal_complex()
    <pyphi.substrate.Substrate.maximal_complex>` the one with the highest φₛ.

    To compute the Φ-structure of a complex of micro units, pass its
    :attr:`unit_indices` as the ``subset`` argument of :func:`pyphi.analyze`. Use
    :meth:`explain` for what determined φₛ, ``to_pandas()`` for a table and
    ``save()`` to write the complex to a file.

    Attributes
    ----------
    sia : SystemIrreducibilityAnalysis
        The analysis of the system, with φₛ, the minimum partition and the
        specified state.
    substrate : Substrate
        The substrate that the complex is part of.
    is_maximal : bool
        Whether it has the highest φₛ of the substrate's complexes.
    excluded : tuple[ExcludedCandidate, ...]
        The other candidate systems with φₛ > 0 that share units with it. A
        grain search can also list candidates whose φₛ was not computed
        (``gated``), which might turn out to be 0.
    macro_units : tuple or None
        The units of the complex, each with its constituents and grain, if it comes
        from a grain search. A micro unit is then a unit with a single constituent.
        ``None`` if the search did not consider grains.

    Notes
    -----
    A complex is true in a boolean test when φₛ > 0. If a substrate has no
    complex, ``maximal_complex`` returns one that is false and has no units.
    ``<``, ``>`` and ``max()`` compare φₛ.
    """

    def __init__(
        self,
        sia: Any,
        substrate: Any,
        is_maximal: bool = False,
        excluded: Any = (),
        macro_units: Any = None,
        unit_indices: Any = None,
    ) -> None:
        self.sia = sia
        self.substrate = substrate
        self.is_maximal = bool(is_maximal)
        self.excluded: tuple[ExcludedCandidate, ...] = tuple(excluded)
        self.macro_units: tuple[Any, ...] | None = (
            tuple(macro_units) if macro_units is not None else None
        )
        self._unit_indices: tuple[int, ...] | None = (
            tuple(unit_indices) if unit_indices is not None else None
        )

    @property
    def unit_indices(self) -> tuple[int, ...]:
        """The indices of the micro units that make up the complex.

        For a complex of macro units, these are all the micro units inside them.
        It is empty if the substrate has no complex.
        """
        if self._unit_indices is not None:
            return self._unit_indices
        from pyphi.condensation import _sia_unit_indices

        return _sia_unit_indices(self.sia) or ()

    def _units(self) -> str:
        """The micro units that make up the complex, as text."""
        labels = getattr(self.substrate, "unit_labels", None)
        return fmt.fmt_units(self.unit_indices, labels)

    @property
    # ``OrderableByPhi`` declares ``phi`` as an attribute; here a property.
    def phi(self) -> Any:  # pyright: ignore[reportIncompatibleVariableOverride]
        """φₛ, the system integrated information of the complex.

        Under IIT 3.0, it is that version's Φ.
        """
        return self.sia.phi

    @property
    def exclusion_margin(self) -> float | None:
        """How far the nearest overlapping system was from excluding this one.

        The difference between φₛ here and the highest φₛ among the
        ``excluded`` candidates that do not exceed it, or ``None`` if there are
        none. It is 0 when an overlapping system has the same φₛ. In that case
        either Φ decided between them, or a third system ruled the other one out
        (see :class:`ExcludedCandidate`).

        Candidates with a higher φₛ, which a third system ruled out, do not
        count. Neither do candidates whose φₛ was not computed, but the grain
        search computes φₛ for every candidate that could change the margin.
        """
        phi = float(self.phi)
        precision = _recorded_precision(self.sia)
        rivals = [
            float(c.phi)
            for c in self.excluded
            if c.phi is not None and numerics.le(c.phi, phi, precision=precision)
        ]
        if not rivals:
            return None
        return max(0.0, phi - max(rivals))

    @property
    def effectively_tied(self) -> bool:
        """Whether an overlapping system has the same φₛ.

        Values are compared at the precision of the analysis.
        """
        margin = self.exclusion_margin
        return margin is not None and numerics.is_zero(
            margin, precision=_recorded_precision(self.sia)
        )

    def explain(self) -> Any:
        """Explain what determined φₛ, and what the complex excluded.

        Returns
        -------
        Explanation
            The explanation of ``sia``, followed by whether this is the
            maximal complex, the number of systems it excluded and
            :attr:`exclusion_margin`.
        """
        from dataclasses import replace

        from .explanation import Finding

        base = self.sia.explain()
        extra = [
            Finding("is_maximal", "Maximal complex", self.is_maximal),
            Finding("n_excluded", "Excluded overlapping rivals", len(self.excluded)),
        ]
        margin = self.exclusion_margin
        if margin is not None:
            extra.append(Finding("exclusion_margin", "Exclusion margin", margin))
        return replace(base, findings=(*base.findings, *extra))

    def _pandas_record(self) -> dict[str, Any]:
        # ``unit_indices`` is the micro footprint; for a grain-search complex,
        # ``subset`` holds indices of the macro system's units.
        record = {"unit_indices": self.unit_indices, **self.sia._pandas_record()}
        record["is_maximal"] = self.is_maximal
        record["exclusion_margin"] = self.exclusion_margin
        record["effectively_tied"] = self.effectively_tied
        return record

    def order_by(self) -> Any:
        """Return the value that comparison operators use, which is φₛ."""
        return self.sia.order_by()

    def __bool__(self) -> bool:
        """Return whether φₛ is positive, at the precision of the analysis.

        It is false for the result of a search that found no complex. Under IIT
        3.0 with ``ces_measure="SUM_SMALL_PHI"``, a negative Φ is false too.
        """
        if hasattr(type(self.sia), "__bool__"):
            return bool(self.sia)
        return numerics.is_positive(self.phi, precision=_recorded_precision(self.sia))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Complex):
            return NotImplemented
        # unit_indices participates so that __hash__ (keyed on it) satisfies
        # the equal-objects-hash-equal contract; for macro complexes it holds
        # the micro footprint, distinguishing complexes over different micro
        # constituents whose macro SIAs coincide.
        return (
            self.unit_indices == other.unit_indices
            and self.sia == other.sia
            and self.is_maximal == other.is_maximal
            and self.excluded == other.excluded
        )

    def __hash__(self) -> int:
        return hash((self.unit_indices, self.is_maximal))

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        num_gated = sum(c.gated for c in self.excluded)
        phi_label = system_phi_label(getattr(self.sia, "config", None), self.sia)
        rows = [
            Row(phi_label, self.phi),
            Row("Units", self._units()),
            Row("Maximal complex", self.is_maximal),
            Row("Excluded candidates", len(self.excluded) - num_gated),
        ]
        if num_gated:
            # Gated candidates were never evaluated; some may be reducible.
            rows.append(Row("Gated candidates (φₛ not computed)", num_gated))
        margin = self.exclusion_margin
        if margin is not None:
            rows.append(Row("Selection margin", margin))
            rows.append(Row("Effectively tied", self.effectively_tied))
        if self.macro_units is not None:
            rows.insert(2, Row("Macro units", len(self.macro_units)))
        return Description(
            title=cls,
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"{cls}({self._units()}, {phi_label}={format_value(self.phi)},"
                f" is_maximal={self.is_maximal})"
            ),
        )


def _format_clique_phi(clique: tuple[ExcludedCandidate, ...]) -> str:
    phis = [cand.phi for cand in clique if cand.phi is not None]
    if not phis:
        return "—"
    return format_value(phis[0])


class Complexes(Displayable, ToPandasMixin, Serializable, tuple[Complex, ...]):
    """The non-overlapping complexes of a substrate, together with any
    overlapping tie cliques that failed exclusion.

    Subclasses :class:`tuple` of :class:`Complex` objects in descending-φₛ
    order, so indexing, unpacking, iteration, length, truthiness, and
    equality with plain tuples work unchanged. When overlapping candidates
    tie at φₛ and still tie at Φ (or under IIT 3.0, tie at Φ in a
    multi-candidate clique), none of them qualifies as a complex;
    :attr:`ties` records those dropped cliques even when the accepted
    complexes are empty.

    Attributes
    ----------
    ties : tuple[tuple[ExcludedCandidate, ...], ...]
        Cliques of overlapping candidates that failed the exclusion
        postulate, in exclusion-round order. Each clique is a tuple of
        :class:`ExcludedCandidate` records ordered by ``unit_indices``.
    """

    ties: tuple[tuple[ExcludedCandidate, ...], ...]

    def __new__(
        cls,
        complexes: Iterable[Complex] = (),
        *,
        ties: Iterable[Iterable[ExcludedCandidate]] = (),
    ) -> Self:
        instance = super().__new__(cls, complexes)
        instance.ties = tuple(
            tuple(sorted(clique, key=lambda c: c.unit_indices)) for clique in ties
        )
        return instance

    def __getnewargs_ex__(
        self,
    ) -> tuple[
        tuple[tuple[Complex, ...]],
        dict[str, tuple[tuple[ExcludedCandidate, ...], ...]],
    ]:
        return (tuple(self),), {"ties": self.ties}

    @property
    def maximal_complex(self) -> Complex | None:
        """The φₛ-maximal complex, or ``None`` when no complex exists."""
        return self[0] if self else None

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Complexes):
            return tuple.__eq__(self, other) and self.ties == other.ties
        if type(other) is tuple:
            return tuple.__eq__(self, other)
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq

    def __hash__(self) -> int:
        return tuple.__hash__(self)

    def _to_pandas(self):
        rows = [complex_._pandas_record() for complex_ in self]
        columns = (
            None
            if rows
            else [
                "unit_indices",
                "phi",
                "is_maximal",
                "exclusion_margin",
                "effectively_tied",
            ]
        )
        return records_to_frame(rows, columns=columns)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        from pyphi.conf.formalism import IITConfig

        cls = type(self).__name__
        noun = "complex" if len(self) == 1 else "complexes"
        compact = f"{cls}({len(self)} {noun}"
        if self.ties:
            tie_noun = "tied clique" if len(self.ties) == 1 else "tied cliques"
            compact += f", {len(self.ties)} {tie_noun}"
        compact += ")"

        rows: list[Row] = [
            Row("Complexes", len(self)),
            Row("Tied cliques", len(self.ties)),
        ]
        phi_label = "φ_s"
        if self:
            phi_label = system_phi_label(
                getattr(self[0].sia, "config", None), self[0].sia
            )
            formalism = _recorded_formalism(self[0].sia)
            if formalism != IITConfig.version:
                rows.append(Row("Formalism", formalism))

        sections = [Section(rows=tuple(rows))]
        if self:
            sections.append(
                Section(
                    label="Complexes",
                    body=(
                        capped_table(
                            (phi_label, "Units", "Excluded"),
                            self,
                            lambda c: (
                                format_value(c.phi),
                                c._units(),
                                str(len(c.excluded)),
                            ),
                            total=len(self),
                        ),
                    ),
                )
            )
        if self.ties:
            # The candidates of a clique record no labels.
            labels = getattr(self[0].substrate, "unit_labels", None) if self else None
            sections.append(
                Section(
                    label="Tied cliques (failed exclusion)",
                    body=(
                        capped_table(
                            (phi_label, "Candidates"),
                            self.ties,
                            lambda clique: (
                                _format_clique_phi(clique),
                                fmt.fmt_groups(
                                    (cand.unit_indices for cand in clique), labels
                                ),
                            ),
                            total=len(self.ties),
                        ),
                    ),
                )
            )
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=compact,
        )
