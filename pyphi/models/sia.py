# models/sia.py
"""The analysis of a system under IIT 3.0.

:class:`IIT3SystemIrreducibilityAnalysis` is used to reproduce results
published under IIT 3.0 (see :doc:`/howto/earlier-versions`). For the current
version of the theory, the class is
:class:`pyphi.formalism.iit4.SystemIrreducibilityAnalysis`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

from pyphi import numerics
from pyphi.conf import config
from pyphi.display import PROVENANCE
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.serializable import Serializable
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

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.labels import UnitLabels
    from pyphi.system import System

    from .explanation import NullResultReason
    from .explanation import RunnerUp
    from .partitions import DirectedBipartition
    from .partitions import NullCut

# PyPhi 1.x attributes of the IIT 3.0 result that 2.0 renamed.
_RENAMED_ATTRIBUTES = {
    "cut": "partition",
    "ces": "distinctions",
    "partitioned_ces": "partitioned_distinctions",
}


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class IIT3SystemIrreducibilityAnalysis(
    HasProvenance,
    Displayable,
    cmp.EqualByFields,
    cmp.OrderableByPhi,
    ToPandasMixin,
    Serializable,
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
        The distinctions of the system under the minimum information partition. Empty
        if no partition was evaluated.
    partition : DirectedBipartition or NullCut
        The minimum information partition. A ``NullCut`` if no partition was
        evaluated.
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
    configured precision as tied. Two analyses are equal when they agree in the
    units and their state, the partition, the distinctions before and after it, and Φ.
    """

    _formalism_family = "IIT_3_0"

    phi: float = field(hash=False)
    distinctions: Distinctions | None = None
    partitioned_distinctions: Distinctions = field(default_factory=_null_ces)
    partition: DirectedBipartition | NullCut
    unit_indices: tuple[int, ...]
    unit_labels: UnitLabels | None = field(default=None, compare=False)
    current_state: tuple[int, ...]
    reasons: list[NullResultReason] = field(default_factory=list, compare=False)
    runner_up: RunnerUp | None = field(default=None, compare=False)
    config: ConfigSnapshot | None = field(
        default_factory=lambda: config.snapshot(), compare=False
    )
    provenance: Provenance | None = field(
        default_factory=Provenance.capture, compare=False
    )
    system_fingerprint: str | None = field(default=None, compare=False)
    search_domain: str | None = field(default=None, compare=False)
    _ties: tuple[Self, ...] = field(default=(), init=False, compare=False)

    def _system_label(self) -> str:
        return fmt.fmt_units(self.unit_indices, self.unit_labels)

    def _pandas_record(self):
        from pyphi.models.quality import system_quality

        return {
            "phi": float(self.phi),
            "is_irreducible": bool(self),
            "subset": tuple(int(i) for i in self.unit_indices),
            "current_state": self.current_state,
            "partition": concise_partition(self.partition),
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
        mip_rows = (Row("Partition", concise_partition(self.partition)),)
        mip_body = (
            (_cut_grid(self.partition),) if self.partition.num_connections_cut() else ()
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
            for reason in self.reasons
        ]
        # The MIP is named whenever the runner-up gap is reported, since the
        # gap is measured from it, even when Φ is 0.
        if self or self.runner_up is not None:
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
            changes=()
            if self.distinctions is None or other.distinctions is None
            else tuple(_distinction_changes(self.distinctions, other.distinctions)),
            delta_phi_label="ΔΦ",
            **common,
        )

    def __bool__(self):
        """Return whether Φ is positive at the precision of this analysis.

        A Φ that is zero within tolerance or negative is false. A negative Φ
        arises only from a system-level measure that is a signed difference
        (``ces_measure="SUM_SMALL_PHI"``), where it means that the minimum
        information partition does not lower the summed φ, so the system is
        reducible.
        """
        return numerics.is_positive(self.phi, precision=_recorded_precision(self))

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
        return (self.phi, self.partition.lex_key())

    @property
    def ties(self) -> tuple[Self, ...]:
        """The analyses of all partitions with the same Φ, including this one.

        They are in the order in which the partitions were evaluated. If Φ is 0, only
        this analysis is listed, because one partition that makes no difference shows
        that the system is reducible.
        """
        return self._ties or (self,)

    def set_ties(self, ties: Sequence[Self]) -> None:
        """Record the analyses that tie with this one.

        Parameters
        ----------
        ties : Sequence[IIT3SystemIrreducibilityAnalysis]
            The whole group, including this analysis.
        """
        object.__setattr__(self, "_ties", tuple(ties) if len(ties) > 1 else ())


def _null_sia(
    system: System, phi: float = 0.0, reasons: Sequence[NullResultReason] = ()
) -> IIT3SystemIrreducibilityAnalysis:
    """Return an analysis without a minimum partition, by default with Φ = 0.

    ``reasons`` says why the system is reducible, or why Φ is unknown.
    """
    return IIT3SystemIrreducibilityAnalysis(
        phi=phi,
        partition=system.partition,
        unit_indices=system.unit_indices,
        unit_labels=system.unit_labels,
        current_state=system.proper_state,
        reasons=list(reasons),
    )
