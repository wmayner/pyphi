# models/sia.py
"""The analysis of a system under IIT 3.0.

:class:`IIT3SystemIrreducibilityAnalysis` is used to reproduce results
published under IIT 3.0 (see :doc:`/howto/earlier-versions`). For the current
version of the theory, the class is
:class:`pyphi.formalism.iit4.SystemIrreducibilityAnalysis`.
"""

from __future__ import annotations

from typing import Any

from pyphi import numerics
from pyphi.display import PROVENANCE
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.provenance import HasProvenance
from pyphi.provenance import _recorded_precision
from pyphi.provenance import _result_metadata
from pyphi.serializable import Serializable
from pyphi.utils import NO_DEFAULT
from pyphi.utils import missing_attribute

from . import cmp
from . import fmt
from .diff import ResultDiff
from .diff import _diff_common
from .diff import _distinction_changes
from .distinctions import Distinctions
from .distinctions import _null_ces
from .explanation import Explanation
from .explanation import Finding
from .explanation import phi_for_display
from .explanation import reasons_section
from .pandas import ToPandasMixin
from .partitions import _cut_grid
from .partitions import concise_partition

# PyPhi 1.x attributes of the IIT 3.0 result that 2.0 renamed.
_RENAMED_ATTRIBUTES = {
    "cut": "partition",
    "ces": "distinctions",
    "partitioned_ces": "partitioned_distinctions",
}


class IIT3SystemIrreducibilityAnalysis(
    HasProvenance, Displayable, cmp.OrderableByPhi, ToPandasMixin, Serializable
):
    """The irreducibility of a system under IIT 3.0, with its Φ.

    ``pyphi.analyze(substrate, state, formalism="IIT_3_0").sia`` returns one. In
    IIT 3.0, Φ is the distance between the cause-effect structures of the system
    before and after its minimum information partition, the partition that makes
    the least difference.

    Use :meth:`explain` for what determined Φ, :meth:`diff` to compare two
    analyses, ``to_pandas()`` for a table and ``save()`` to write one to a file.

    Attributes
    ----------
    phi : float
        Φ, the system-level quantity of IIT 3.0. NaN if it was not computed.
    distinctions : Distinctions or None
        The distinctions of the unpartitioned system. ``None`` if Φ was found to be
        0 before they were computed.
    partitioned_distinctions : Distinctions
        The distinctions of the system under the minimum information partition.
    partition : DirectedBipartition
        The minimum information partition.
    unit_indices : tuple[int, ...]
        The indices of the system's units.
    unit_labels : UnitLabels
        The labels of the substrate's units.
    current_state : tuple[int, ...]
        The state of each unit in ``unit_indices``.
    reasons : list[NullResultReason]
        Why Φ is 0 without a full search, or unknown. Empty if the search was made.
    runner_up : RunnerUp or None
        The partition with the next larger Φ. ``None`` if there was no other or
        the search stopped at a partition with Φ = 0.
    config : ConfigSnapshot or None
        The settings used for the analysis.
    provenance : Provenance or None
        The versions, time and duration of the computation.
    system_fingerprint : str or None
        Identifies the system that was analyzed. PyPhi uses it to refuse an
        analysis that belongs to another system.
    search_domain : str or None
        ``"configured"`` for an analysis computed by PyPhi, and ``None`` if this
        was not recorded.

    Notes
    -----
    An analysis is true in a boolean test when Φ > 0. ``<``, ``>`` and ``max()``
    compare Φ exactly, then the partitions in a fixed order. Where PyPhi itself
    selects among analyses, it treats values of Φ that are equal at the
    configured precision as tied.
    """

    _formalism_family = "IIT_3_0"

    phi: float  # Override parent to allow None during init

    def __init__(
        self,
        phi=None,
        distinctions: Distinctions | None = None,
        partitioned_distinctions=None,
        partition=None,
        unit_indices=None,
        unit_labels=None,
        current_state=None,
        config=NO_DEFAULT,
        provenance=NO_DEFAULT,
        reasons=None,
        runner_up=None,
        system_fingerprint=None,
        search_domain=None,
    ):
        if phi is None:
            # Declared ``float``; ``None`` is accepted at construction.
            self.phi = phi  # pyright: ignore[reportAttributeAccessIssue]
        else:
            from pyphi.measures.distribution import DistanceResult

            if isinstance(phi, DistanceResult):
                self.phi = phi
            else:
                self.phi = float(phi)
        self.distinctions = distinctions
        self.partitioned_distinctions = partitioned_distinctions
        self.partition = partition
        self.unit_indices = unit_indices
        self.unit_labels = unit_labels
        self.current_state = current_state
        self.system_fingerprint = system_fingerprint
        self.search_domain = search_domain
        self.reasons = reasons or []
        self.runner_up = runner_up
        self.config, self.provenance = _result_metadata(config, provenance)

    def _system_label(self) -> str | None:
        if self.unit_indices is None:
            return None
        return fmt.fmt_units(self.unit_indices, self.unit_labels)

    def _pandas_record(self):
        from pyphi.models.quality import system_quality

        return {
            "phi": float(self.phi),
            "is_irreducible": bool(self),
            "subset": None
            if self.unit_indices is None
            else tuple(int(i) for i in self.unit_indices),
            "current_state": self.current_state,
            "partition": concise_partition(self.partition)
            if self.partition is not None
            else None,
            **system_quality(self),
        }

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        sections = [
            Section(
                rows=(
                    Row("Φ", phi_for_display(self.phi)),
                    Row("System", self._system_label()),
                    Row("Current state", self.current_state),
                )
            )
        ]
        if self.partition is not None:
            mip_rows = (Row("Partition", concise_partition(self.partition)),)
            mip_body = (
                (_cut_grid(self.partition),)
                if self.partition.num_connections_cut()
                else ()
            )
            sections.append(Section(label="MIP", rows=mip_rows, body=mip_body))
        if self.reasons:
            sections.append(reasons_section(self.reasons))
        if verbosity >= PROVENANCE and self.provenance is not None:
            from pyphi.display.provenance import provenance_section

            sections.append(provenance_section(self.provenance))
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(Φ={format_value(phi_for_display(self.phi))})",
        )

    def _findings(self) -> tuple[Finding, ...]:
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in (self.reasons or [])
        ]
        # The MIP is named whenever the runner-up gap is reported, since the
        # gap is measured from it, even when Φ is 0.
        if (
            self.partition is not None
            and self.phi is not None
            and (bool(self) or self.runner_up is not None)
        ):
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="MIP",
                    value=concise_partition(self.partition),
                )
            )
        if self.runner_up is not None:
            findings.append(
                Finding(
                    kind="runner_up",
                    label="Runner-up partition",
                    value=concise_partition(self.runner_up.partition),
                )
            )
            findings.append(
                Finding(
                    kind="gap",
                    label="Φ-gap to runner-up",
                    value=float(self.runner_up.phi) - float(self.phi),
                )
            )
        return tuple(findings)

    def explain(self) -> Explanation:
        """Explain what determined Φ.

        Returns
        -------
        Explanation
            The minimum information partition and the runner-up, or why the
            result is null.
        """
        return Explanation(
            subject=f"Φ = {format_value(phi_for_display(self.phi))}",
            level="system",
            findings=self._findings(),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this analysis with another and return what changed.

        Parameters
        ----------
        other : IIT3SystemIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The change in Φ from this analysis to ``other`` (``delta_phi``),
            whether the partition changed, the distinctions gained, lost or
            changed, and the settings that differ.

        Raises
        ------
        TypeError
            If ``other`` was not computed under IIT 3.0.
        """
        if not isinstance(other, IIT3SystemIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"ΔΦ = {format_value(common['delta_phi'])}",
            level="system",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            changes=()
            if self.distinctions is None or other.distinctions is None
            else tuple(_distinction_changes(self.distinctions, other.distinctions)),
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
            delta_phi_label="ΔΦ",
        )

    def print(self):
        """Print the analysis as text."""
        import sys

        sys.stdout.write(str(self) + "\n")

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        if not isinstance(other, IIT3SystemIrreducibilityAnalysis):
            return NotImplemented
        if self.distinctions != other.distinctions:
            return False
        if self.partitioned_distinctions != other.partitioned_distinctions:
            return False
        if self.partition != other.partition:
            return False
        if self.unit_indices != other.unit_indices:
            return False
        # Node labels are names for display and take no part in equality,
        # as for the IIT 4.0 analysis, substrates and partitions.
        if self.current_state != other.current_state:
            return False
        return numerics.same(self.phi, other.phi)

    def __bool__(self):
        """Return whether Φ is positive at the precision of this analysis.

        A Φ that is zero within tolerance or negative is false. A negative Φ
        arises only from a system-level measure that is a signed difference
        (``ces_measure="SUM_SMALL_PHI"``), where it means that the minimum
        information partition does not lower the summed φ, so the system is
        reducible.
        """
        return numerics.is_positive(self.phi, precision=_recorded_precision(self))

    def __hash__(self) -> int:
        # ``distinctions`` is excluded: the compute path backfills it on tie
        # peers after construction, and a hash must not change over an
        # object's lifetime. ``__eq__`` still compares it; hashing only the
        # stable fields it also compares keeps eq-implies-equal-hash.
        return hash(
            (
                self.partitioned_distinctions,
                self.partition,
                self.unit_indices,
                self.current_state,
            )
        )

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        return missing_attribute(self, name, _RENAMED_ATTRIBUTES)

    def order_by(self) -> tuple[Any, bytes]:
        """Return the values that comparison operators use.

        Returns
        -------
        tuple[float, bytes]
            Φ, then a key that puts partitions in a fixed order.
        """
        if self.partition is None:
            return (self.phi, b"")
        return (self.phi, self.partition.lex_key())

    @property
    def ties(self) -> list[Any]:
        """This analysis, and one for each other partition with the same Φ.

        A list in the order in which the partitions were evaluated. Only the
        analysis returned by the search records its ties; for each of the others,
        this property is a list of itself.
        """
        try:
            ties = self._ties
        except AttributeError:
            return [self]
        return ties if ties else [self]

    def set_ties(self, ties: list[Any]) -> None:
        """Record the analyses that tie with this one.

        Parameters
        ----------
        ties : list[IIT3SystemIrreducibilityAnalysis]
            The whole group, including this analysis.
        """
        items = list(ties)
        self._ties = () if (len(items) == 1 and items[0] is self) else items


def _null_sia(
    system: Any,
    phi: float = 0.0,
    reasons: Any | None = None,
) -> IIT3SystemIrreducibilityAnalysis:
    """Return an analysis without a minimum partition, by default with Φ = 0.

    ``reasons`` says why the system is reducible, or why Φ is unknown, as a list of
    :class:`~pyphi.models.explanation.NullResultReason`.
    """
    return IIT3SystemIrreducibilityAnalysis(
        phi=phi,
        partitioned_distinctions=_null_ces(),
        partition=system.partition,
        unit_indices=system.unit_indices,
        unit_labels=system.substrate.unit_labels,
        current_state=system.proper_state,
        reasons=reasons,
    )
