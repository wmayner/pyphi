# models/complex.py
"""The :class:`~pyphi.models.complex.Complex` — an irreducible system accepted
by recursive exclusion (the exclusion postulate) — and the lightweight record
of a candidate excluded in its favor."""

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
from .pandas import ToPandasMixin
from .pandas import records_to_frame


class ExcludedCandidate(Displayable, ToPandasMixin):
    """A candidate system that overlaps a complex and is not itself a
    complex: it was beaten (or Φ-outranked) by an overlapping accepted
    complex, or belonged to a Φ-tied clique that failed exclusion.

    An excluded candidate may carry higher φₛ than a complex whose record
    it appears in, when it was carved away by a different overlapping
    complex. Holds plain values only, never a back-reference to the
    excluding :class:`~pyphi.models.complex.Complex`, so the heavy analysis
    graph is not retained.

    Attributes
    ----------
    unit_indices : tuple[int, ...]
        The excluded candidate's micro units.
    phi : float or None
        The candidate's φₛ value, or ``None`` for a gated candidate —
        one whose partition sweep was skipped because its certified
        ceiling is strictly below the excluding complex's φₛ.
    units : tuple or None
        The candidate's macro unit structure; ``None`` for a candidate
        system of micro units.
    ii_ceiling : float or None
        The certified upper bound on φₛ, when the certified prune
        computed one.
    gated : bool
        Whether the candidate was gated; ``phi`` is ``None`` exactly
        when this is True.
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
    """An irreducible system accepted as a complex by recursive exclusion (the
    exclusion postulate): the candidate with the highest φₛ is accepted, every
    candidate that overlaps it is excluded, and the rule repeats on the rest.

    Wraps the system irreducibility analysis and records whether it is the
    φₛ-maximal complex of its substrate, the candidates excluded in its favor,
    and the substrate that selected it. Ordered by φₛ like the wrapped
    analysis.

    Attributes
    ----------
    sia
        The wrapped system irreducibility analysis.
    substrate : Substrate
        The substrate this complex was selected from.
    is_maximal : bool
        Whether this is the φₛ-maximal complex.
    excluded : tuple[ExcludedCandidate, ...]
        Overlapping candidates excluded in this complex's favor. A complex
        from the grain search under ``prune="certified"`` also lists gated
        candidates (``gated=True``, ``phi=None``): their φₛ is bounded by
        a certified ceiling below this complex's φₛ but was
        never computed, so some of them may be reducible (φₛ = 0) and would
        not be listed by a full evaluation.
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
        """The micro units of this complex (``()`` for a null complex).

        For a complex of macro units this is the union of the units' micro
        constituents, not the macro units' own indices.
        """
        if self._unit_indices is not None:
            return self._unit_indices
        from pyphi.condensation import _sia_unit_indices

        return _sia_unit_indices(self.sia) or ()

    @property
    # ``OrderableByPhi`` declares ``phi`` as an attribute; here a property.
    def phi(self) -> Any:  # pyright: ignore[reportIncompatibleVariableOverride]
        """The system integrated information φₛ of this complex.

        For a complex computed under IIT 3.0 (see
        :doc:`/howto/earlier-versions`), this is that version's Φ.
        """
        return self.sia.phi

    @property
    def exclusion_margin(self) -> float | None:
        """The gap in φₛ between this complex and the best overlapping
        rival it beat, or ``None`` when it beat none.

        Rivals are the excluded candidates whose φₛ is less than or
        precision-equal to this complex's own. Because condensation is
        recursive, ``excluded`` may also contain overlapping candidates
        with higher φₛ — carved away by a different complex before this
        one was accepted — and those do not enter the margin. A margin
        of zero indicates an overlapping rival within ``precision`` of
        this complex's own φₛ: the selection was decided beyond φₛ,
        either by escalation within the tie clique or by the rival's
        overlap with another complex. A gated rival (see
        :func:`pyphi.macro.complexes`) has no exact φₛ and does not enter
        the margin; the grain search evaluates every gated rival whose
        ceiling could exceed the best rival, so the margin equals a full
        evaluation's.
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
        """Whether the exclusion margin is within ``precision`` of zero.

        ``False`` when the margin is ``None`` (no beaten rival).
        """
        margin = self.exclusion_margin
        return margin is not None and numerics.is_zero(
            margin, precision=_recorded_precision(self.sia)
        )

    def explain(self) -> Any:
        """Explain this complex's SIA together with its exclusion context."""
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
        return self.sia.order_by()

    def __bool__(self) -> bool:
        """Return whether the system is irreducible under its formalism.

        A null complex is falsy, and so is a complex whose value is negative
        (possible only for IIT 3.0 with ``ces_measure="SUM_SMALL_PHI"``),
        matching the truth value of the analysis it wraps.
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
            Row("Units", str(self.unit_indices)),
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
                f"{cls}({self.unit_indices}, {phi_label}={format_value(self.phi)},"
                f" is_maximal={self.is_maximal})"
            ),
        )


def _format_clique_units(clique: tuple[ExcludedCandidate, ...]) -> str:
    return ", ".join(
        "{" + ",".join(map(str, cand.unit_indices)) + "}" for cand in clique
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
                                str(c.unit_indices),
                                str(len(c.excluded)),
                            ),
                            total=len(self),
                        ),
                    ),
                )
            )
        if self.ties:
            sections.append(
                Section(
                    label="Tied cliques (failed exclusion)",
                    body=(
                        capped_table(
                            (phi_label, "Candidates"),
                            self.ties,
                            lambda clique: (
                                _format_clique_phi(clique),
                                _format_clique_units(clique),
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
