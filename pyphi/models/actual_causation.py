# models/actual_causation.py
"""Results of actual causation: causal links, accounts and analyses of 𝒜.

The functions and methods of :mod:`pyphi.actual` return these. As there, an
*occurrence* is a set of units in the states that they had before or after an
observed transition.
"""

from __future__ import annotations

import dataclasses
import math
from collections import namedtuple
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi.data_structures import FrozenMap
from pyphi.direction import Direction
from pyphi.display import PROVENANCE
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.provenance import HasProvenance
from pyphi.provenance import _result_metadata
from pyphi.serializable import Serializable
from pyphi.utils import NO_DEFAULT

from . import cmp
from . import fmt
from .diff import Change
from .diff import ResultDiff
from .diff import _diff_common
from .frozen import Frozen
from .frozen import set_fields
from .pandas import ToPandasMixin
from .pandas import records_to_frame
from .partitions import concise_partition


class AcRepertoireIrreducibilityAnalysis(
    Displayable, cmp.Orderable, ToPandasMixin, Serializable
):
    """The irreducibility analysis of an occurrence over one purview, which gives α.

    :meth:`Transition.find_mip() <pyphi.actual.Transition.find_mip>` returns one.
    α, the integrated cause or effect information, compares the probability of the
    purview's actual state given the occurrence with its probability under the
    minimum information partition (Albantakis et al. 2019, Eqs. 15-16).

    An analysis is true in a boolean test when α > 0. ``<``, ``>`` and ``max()``
    compare α, and then prefer the larger mechanism and the smaller purview. Only
    analyses in the same direction can be compared.

    Attributes
    ----------
    alpha : float
        α, in bits. By default it is the logarithm (base 2) of the ratio of
        ``probability`` to ``partitioned_probability``; see
        ``config.formalism.actual_causation.alpha_measure``.
    state : tuple[int, ...]
        The state of the substrate at the time of the mechanism: after the
        transition for a cause, and before it for an effect.
    direction : Direction
        Whether the purview is a possible cause or a possible effect.
    mechanism : tuple[int, ...]
        The indices of the units in the occurrence.
    purview : tuple[int, ...] or None
        The indices of the units in the possible cause or effect. ``None`` if
        there was none to analyze.
    partition : JointPartition or None
        The minimum information partition.
    probability : float or decimal.Decimal or None
        The probability of the purview's actual state given the occurrence. It is
        a decimal number if it is too small for a float.
    partitioned_probability : float or decimal.Decimal or None
        The same probability under the partition.
    unit_labels : UnitLabels or None
        The labels of the units.
    reasons : list[NullResultReason]
        Why α is 0, if it was not calculated from the two probabilities.
    """

    def __init__(
        self,
        alpha,
        state,
        direction,
        mechanism,
        purview,
        partition,
        probability,
        partitioned_probability,
        unit_labels=None,
        reasons=None,
    ):
        self.alpha = alpha
        self.state = state
        self.direction = direction
        self.mechanism = mechanism
        self.purview = purview
        self.partition = partition
        self.probability = probability
        self.partitioned_probability = partitioned_probability
        self.unit_labels = unit_labels
        self.reasons = reasons or []
        self._partition_ties: tuple[AcRepertoireIrreducibilityAnalysis, ...] | None = (
            None
        )

    def _pandas_record(self):
        labels = self.unit_labels

        def labelled(nodes):
            if labels is None:
                return tuple(nodes)
            return tuple(labels.coerce_to_labels(nodes))

        return {
            "alpha": float(self.alpha),
            "direction": str(self.direction),
            "mechanism": labelled(self.mechanism),
            "purview": labelled(self.purview) if self.purview is not None else None,
        }

    @property
    def partition_ties(
        self,
    ) -> tuple[AcRepertoireIrreducibilityAnalysis, ...] | None:
        """This analysis, and one for each other partition that ties with its own.

        ``None`` if no other partition ties.
        """
        return self._partition_ties

    def set_partition_ties(
        self, ties: Sequence[AcRepertoireIrreducibilityAnalysis] | None
    ) -> None:
        """Record the tied partitions on this analysis and on those tied with it.

        Parameters
        ----------
        ties : Sequence[AcRepertoireIrreducibilityAnalysis] or None
            The whole group, including this analysis. ``None``, or a group of
            one, means that there is no tie.
        """
        tied = tuple(ties) if ties is not None else ()
        if len(tied) <= 1:
            self._partition_ties = None
            return
        for member in tied:
            member._partition_ties = tied

    def is_orderable_with(self, other: object) -> bool:
        """Return whether ``other`` is an analysis in the same direction."""
        return isinstance(other, AcRepertoireIrreducibilityAnalysis) and (
            self.direction == other.direction
        )

    def order_by(self):
        """Return the values that comparison operators use.

        Returns
        -------
        list
            α, the size of the mechanism, and minus the size of the purview.
        """
        # Here we enforce that ties are broken in favor of smaller purviews;
        # null analyses (purview None) sort as empty.
        purview_size = len(self.purview) if self.purview is not None else 0
        return [self.alpha, len(self.mechanism), -purview_size]

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        # Compare the recorded state and direction for this mechanism and purview.
        if not isinstance(other, AcRepertoireIrreducibilityAnalysis):
            return NotImplemented
        if self.state != other.state:
            return False
        if self.direction != other.direction:
            return False
        if self.mechanism != other.mechanism:
            return False
        if self.purview != other.purview:
            return False
        if not numerics.eq(self.alpha, other.alpha):
            return False
        if self.probability is None or other.probability is None:
            return self.probability is other.probability
        return numerics.eq(self.probability, other.probability)

    def __bool__(self):
        """Return whether α > 0."""
        return numerics.is_positive(self.alpha)

    @property
    def phi(self):
        """The same as ``alpha``."""
        return self.alpha

    @property
    def mechanism_label(self) -> str:
        """The labels of the mechanism."""
        return fmt.fmt_units(self.mechanism, unit_labels=self.unit_labels)

    @property
    def purview_label(self) -> str:
        """The labels of the purview."""
        if self.purview is None:
            return fmt.EMPTY_SET
        return fmt.fmt_units(self.purview, unit_labels=self.unit_labels)

    def explain(self) -> Explanation:
        """Explain what determined α.

        Returns
        -------
        Explanation
            The purview and the partition, or why α is 0.
        """
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in (self.reasons or [])
        ]
        if self.purview:
            findings.append(Finding(kind="purview", label="Purview", value=self.purview))
        if self.partition is not None:
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="Partition",
                    value=concise_partition(self.partition),
                )
            )
        return Explanation(
            subject=f"α = {format_value(self.alpha)}",
            level="mechanism",
            findings=tuple(findings),
        )

    def diff(self, other: object) -> ResultDiff:
        """Compare this analysis with another and return what changed.

        Parameters
        ----------
        other : AcRepertoireIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The change in α from this analysis to ``other`` (``delta_phi``), and
            whether the purview and the partition changed.

        Raises
        ------
        TypeError
            If ``other`` is not an analysis of this type.
        """
        if not isinstance(other, AcRepertoireIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        changes = []
        if self.purview != other.purview:
            changes.append(
                Change(
                    "purview_changed", str(self.direction), self.purview, other.purview
                )
            )
        return ResultDiff(
            subject=f"Δα = {format_value(common['delta_phi'])}",
            level="mechanism",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            changes=tuple(changes),
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
            delta_phi_label="Δα",
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.state,
                self.direction,
                self.mechanism,
                self.purview,
            )
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        mechanism_str = fmt.fmt_mechanism(self.mechanism, self.unit_labels)
        purview_str = fmt.fmt_mechanism(self.purview, self.unit_labels)
        partition_str = (
            concise_partition(self.partition) if self.partition is not None else None
        )
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("α", self.alpha),
                        Row(
                            "Direction",
                            str(self.direction),
                            tone=tone_of(self.direction),
                        ),
                        Row("Mechanism", mechanism_str),
                        Row("Purview", purview_str),
                        Row("State", str(self.state)),
                        Row("Partition", partition_str),
                        Row("Probability", self.probability),
                        Row("Partitioned probability", self.partitioned_probability),
                    ),
                ),
            ),
            compact=(
                f"{cls}(α={format_value(self.alpha)}, "
                f"{self.direction}, {mechanism_str}→{purview_str})"
            ),
        )


def _null_ac_ria(
    state,
    direction,
    mechanism,
    purview,
    partition=None,
    reasons=None,
    *,
    unit_labels=None,
):
    """Return an analysis with α = 0 and no probabilities.

    ``reasons`` is a list of :class:`~pyphi.models.explanation.NullResultReason`
    that says why.
    """
    return AcRepertoireIrreducibilityAnalysis(
        state=state,
        direction=direction,
        mechanism=mechanism,
        purview=purview,
        partition=partition,
        probability=None,
        partitioned_probability=None,
        alpha=0.0,
        reasons=reasons,
        unit_labels=unit_labels,
    )


class CausalLink(Displayable, cmp.Orderable, ToPandasMixin, Serializable):
    """The actual cause or the actual effect of an occurrence.

    An :class:`Account` is a sequence of these, and
    :meth:`Transition.find_actual_cause()
    <pyphi.actual.Transition.find_actual_cause>` and
    :meth:`Transition.find_actual_effect()
    <pyphi.actual.Transition.find_actual_effect>` find one. It joins the
    occurrence (:attr:`mechanism`) to its actual cause or effect (:attr:`purview`)
    with a strength of α (:attr:`alpha`).

    A causal link is true in a boolean test when α > 0, and false when the
    occurrence has no actual cause or effect. ``<``, ``>`` and ``max()`` compare
    α, and then prefer the larger mechanism and the smaller purview. Only links in
    the same direction can be compared.

    Parameters
    ----------
    ria : AcRepertoireIrreducibilityAnalysis
        The analysis of the occurrence over the purview with the greatest α.
    extended_purview : Iterable[tuple[int, ...]], optional
        All the purviews that tie for it, as unit indices.
    purview_ties : Sequence[AcRepertoireIrreducibilityAnalysis], optional
        The analyses over those purviews.
    """

    def __init__(
        self,
        ria,
        extended_purview=None,
        *,
        purview_ties: Sequence[AcRepertoireIrreducibilityAnalysis] | None = None,
    ):
        self._ria = ria
        self._extended_purview = (
            tuple(extended_purview) if extended_purview is not None else None
        )
        ties = tuple(purview_ties) if purview_ties is not None else ()
        self._purview_ties = ties if len(ties) > 1 else None

    @property
    def alpha(self):
        """α, the strength of the link, in bits.

        This is the integrated cause or effect information (Albantakis et al.
        2019, Eqs. 15-16).
        """
        return self._ria.alpha

    @property
    def phi(self):
        """The same as :attr:`alpha`."""
        return self.alpha

    @property
    def direction(self):
        """``CAUSE`` if the purview is an actual cause, ``EFFECT`` if it is an effect."""
        return self._ria.direction

    @property
    def mechanism(self):
        """The indices of the units in the occurrence."""
        return self._ria.mechanism

    @property
    def mechanism_label(self) -> str:
        """The labels of the mechanism."""
        return self._ria.mechanism_label

    @property
    def purview(self):
        """The indices of the units in the actual cause or effect.

        ``None`` if the occurrence has none. If several purviews tie and none
        contains another, the cause or effect is indeterminate (Albantakis et al.
        2019, Definitions 1-2). This is then the first of them by unit index,
        which gives it no causal priority; :attr:`extended_purview` has them all.
        """
        return self._ria.purview

    @property
    def purview_label(self) -> str:
        """The labels of the purview."""
        return self._ria.purview_label

    @property
    def _formatted_purview(self) -> str:
        if self.extended_purview:
            return fmt.fmt_extended_purview(self.extended_purview, self.unit_labels)
        return fmt.fmt_mechanism(self.purview, self.unit_labels)

    @property
    def _purview_key(self):
        # The purview as compared across links: the representative when the
        # actual cause or effect is unique, and every tied minimal purview,
        # sorted, when it is indeterminate.
        if self._extended_purview is not None and len(self._extended_purview) > 1:
            return tuple(sorted(self._extended_purview))
        return self.purview

    def _pandas_record(self):
        labels = self.unit_labels

        def labelled(nodes):
            if labels is None:
                return tuple(nodes)
            return tuple(labels.coerce_to_labels(nodes))

        return {
            "alpha": float(self.alpha),
            "direction": str(self.direction),
            "mechanism": labelled(self.mechanism),
            "purview": labelled(self.purview) if self.purview is not None else None,
            "extended_purview": (
                tuple(labelled(p) for p in self.extended_purview)
                if self.extended_purview is not None
                else None
            ),
        }

    @property
    def extended_purview(self):
        """All the purviews that tie for the actual cause or effect.

        A tuple with one purview when the cause or effect is unique, more when it
        is indeterminate, and ``None`` when there is none.
        """
        return self._extended_purview

    @property
    def purview_ties(
        self,
    ) -> tuple[AcRepertoireIrreducibilityAnalysis, ...] | None:
        """The analyses over the purviews that tie, or ``None`` if there is no tie.

        They correspond to :attr:`extended_purview` and include :attr:`ria`.
        """
        return self._purview_ties

    @property
    def ria(self):
        """The irreducibility analysis of the occurrence over the purview."""
        return self._ria

    def explain(self) -> Explanation:
        """Explain what determined α.

        Returns
        -------
        Explanation
            The purview, or all of them if several tie, and the partition for
            each; or why the occurrence has no actual cause or effect.
        """
        explanation = self._ria.explain()
        if not self.extended_purview or len(self.extended_purview) == 1:
            return explanation
        # The tied purviews and their partitions replace the representative's.
        findings = [
            finding
            for finding in explanation.findings
            if finding.kind not in {"purview", "winning_partition"}
        ]
        findings.append(
            Finding(kind="purview_ties", label="Purviews", value=self._formatted_purview)
        )
        findings.extend(
            Finding(
                kind="winning_partition",
                label=f"Partition for [{ria.purview_label}]",
                value=concise_partition(ria.partition),
            )
            for ria in self.purview_ties or (self.ria,)
            if ria.partition is not None
        )
        return Explanation(
            subject=explanation.subject,
            level=explanation.level,
            findings=tuple(findings),
        )

    def diff(self, other: object) -> ResultDiff:
        """Compare this causal link with another and return what changed.

        Parameters
        ----------
        other : CausalLink
            The causal link to compare with.

        Returns
        -------
        ResultDiff
            The change in α from this link to ``other`` (``delta_phi``), and
            whether the partition and the purview changed. If several purviews
            tie, all of them are compared.

        Raises
        ------
        TypeError
            If ``other`` is not a causal link or an analysis of one.
        """
        if not isinstance(other, CausalLink):
            return self._ria.diff(other)
        result = self._ria.diff(other.ria)
        changes = [c for c in result.changes if c.kind != "purview_changed"]
        if self._purview_key != other._purview_key:
            changes.append(
                Change(
                    "purview_changed",
                    str(self.direction),
                    self._purview_key,
                    other._purview_key,
                )
            )
        return dataclasses.replace(result, changes=tuple(changes))

    @property
    def unit_labels(self):
        """The labels of the units, as a :class:`~pyphi.labels.UnitLabels`."""
        return self._ria.unit_labels

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        unit_labels = self.unit_labels
        mechanism_str = fmt.fmt_mechanism(self.mechanism, unit_labels)
        purview_str = self._formatted_purview
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("α", self.alpha),
                        Row(
                            "Direction",
                            str(self.direction),
                            tone=tone_of(self.direction),
                        ),
                        Row("Mechanism", mechanism_str),
                        Row("Purview", purview_str),
                    ),
                ),
            ),
            compact=(
                f"{cls}(α={format_value(self.alpha)}, "
                f"{self.direction}, {mechanism_str}→{purview_str})"
            ),
        )

    def is_orderable_with(self, other: object) -> bool:
        """Return whether ``other`` is a causal link in the same direction."""
        return isinstance(other, CausalLink) and (self.direction == other.direction)

    def order_by(self):
        """Return the values that comparison operators use.

        Returns
        -------
        list
            α, the size of the mechanism, and minus the size of the purview.
        """
        return self.ria.order_by()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalLink):
            return NotImplemented
        return self.ria == other.ria and self._purview_key == other._purview_key

    def __hash__(self):
        return hash((self._ria, self._purview_key))

    def __bool__(self):
        """Return whether α > 0."""
        return numerics.is_positive(self.alpha)


class Event(namedtuple("Event", ["actual_cause", "actual_effect"])):
    """An occurrence together with its actual cause and its actual effect.

    :func:`pyphi.actual.events` and :func:`pyphi.actual.true_events` return these.

    Attributes
    ----------
    actual_cause : CausalLink
        The actual cause, at the time step before the occurrence.
    actual_effect : CausalLink
        The actual effect, at the time step after it.
    """

    @property
    def mechanism(self):
        """The indices of the units in the occurrence."""
        assert self.actual_cause.mechanism == self.actual_effect.mechanism
        return self.actual_cause.mechanism


class Account(Frozen, Displayable, Sequence, ToPandasMixin, Serializable):
    """The causal account of a transition, the set of its causal links.

    :func:`pyphi.actual.account` returns one. It is a sequence of
    :class:`CausalLink`. ``account[Direction.CAUSE, "A"]`` is the link from the
    occurrence of unit A to its actual cause; units can be given by label or by
    index, and several at once as in ``("A", "B")``. ``to_pandas()`` returns a table
    with a row for each link, and ``save()`` writes the account to a file.

    Two accounts are equal if they have the same links, in any order.

    Parameters
    ----------
    causal_links : Iterable[CausalLink]
        The links. A repeated link is kept once.

    Attributes
    ----------
    causal_links : tuple[CausalLink, ...]
        The links.

    Raises
    ------
    ValueError
        If two different links have the same direction and mechanism.
    """

    causal_links: tuple[CausalLink, ...]
    _by_key: FrozenMap[tuple[Direction, tuple[int, ...]], CausalLink]

    def __init__(self, causal_links):
        by_key = {}
        for link in causal_links:
            key = (link.direction, tuple(link.mechanism))
            previous = by_key.setdefault(key, link)
            if previous is not link and previous != link:
                raise ValueError(
                    f"Conflicting {link.direction} links for mechanism {link.mechanism}"
                )
        set_fields(self, causal_links=tuple(by_key.values()), _by_key=FrozenMap(by_key))

    def _to_pandas(self):
        rows = [link._pandas_record() for link in self]
        return records_to_frame(
            rows,
            columns=["alpha", "direction", "mechanism", "purview", "extended_purview"],
        )

    def _unit_labels(self) -> Any:
        if self.causal_links:
            return getattr(self.causal_links[0], "unit_labels", None)
        return None

    def _mechanism_indices(
        self, mechanism: Any, *, container_name: str
    ) -> tuple[int, ...]:
        from ._lookup import coerce_mechanism_key

        return coerce_mechanism_key(
            mechanism,
            self._unit_labels(),
            container_name=container_name,
            empty_reason="it has no causal links",
            has_items=bool(self.causal_links),
        )

    def _is_directed_key(self, key: Any) -> bool:
        return isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], Direction)

    def __len__(self):
        return len(self.causal_links)

    def __iter__(self):
        return iter(self.causal_links)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return self.__class__(self.causal_links[i])
        if isinstance(i, (int, np.integer)) and not isinstance(i, bool):
            return self.causal_links[i]
        if isinstance(i, tuple) and self._is_directed_key(i):
            direction, mech = i
            from ._lookup import format_missing_mechanism

            try:
                indices = self._mechanism_indices(mech, container_name="account")
            except ValueError as error:
                raise KeyError(
                    format_missing_mechanism(
                        mech,
                        self._unit_labels(),
                        container_name="account",
                        absent_reason=f"it has no {direction} causal link",
                        error=error,
                    )
                ) from None
            try:
                return self._by_key[(direction, indices)]
            except KeyError:
                raise KeyError(
                    format_missing_mechanism(
                        indices,
                        self._unit_labels(),
                        container_name="account",
                        absent_reason=f"it has no {direction} causal link",
                    )
                ) from None
        raise TypeError(
            "Account indices must be an int, slice, or (Direction, mechanism) "
            f"pair; got {i!r}"
        )

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the link for a direction and mechanism, or a default.

        Parameters
        ----------
        key : tuple[Direction, tuple of int or str]
            The direction, and the units of the mechanism by index or label, such
            as ``(Direction.CAUSE, "A")``.
        default : Any, optional
            What to return if there is no such link. ``None`` if not given.

        Returns
        -------
        CausalLink or Any
            The link, or ``default``.

        Raises
        ------
        TypeError
            If ``key`` is not such a pair.
        """
        if not self._is_directed_key(key):
            raise TypeError(
                "Account.get() expects a (Direction, mechanism) pair, such as "
                f"(Direction.CAUSE, 'A'); got {key!r}"
            )
        direction, mech = key
        try:
            indices = self._mechanism_indices(mech, container_name="account")
        except ValueError:
            return default
        return self._by_key.get((direction, indices), default)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, CausalLink):
            return item in self.causal_links
        if self._is_directed_key(item):
            direction, mech = item  # type: ignore[misc]
            try:
                indices = self._mechanism_indices(mech, container_name="account")
            except (TypeError, ValueError):
                return False
            return (direction, indices) in self._by_key
        return item in self.causal_links

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Account):
            return NotImplemented
        # An account is a set of causal links; the storage order is a
        # presentation detail and must not affect equality.
        return self._by_key == other._by_key

    def __hash__(self):
        return hash(self._by_key)

    def __add__(self, other: object) -> Account:
        if not isinstance(other, Account):
            return NotImplemented
        links = self.causal_links + other.causal_links
        if (
            isinstance(self, DirectedAccount)
            and isinstance(other, DirectedAccount)
            and (not self or not other or self._direction == other._direction)
        ):
            return DirectedAccount(links)
        return Account(links)

    def filter(self, predicate) -> Account:
        """Return an account with only the links that satisfy a condition.

        Parameters
        ----------
        predicate : Callable[[CausalLink], bool]
            A function that returns true for the links to keep.

        Returns
        -------
        Account or DirectedAccount
            An account of the same type.
        """
        return self.__class__(link for link in self if predicate(link))

    @property
    def irreducible_causes(self):
        """The links to actual causes, as a tuple."""
        return tuple(link for link in self if link.direction is Direction.CAUSE)

    @property
    def irreducible_effects(self):
        """The links to actual effects, as a tuple."""
        return tuple(link for link in self if link.direction is Direction.EFFECT)

    @property
    def _sum_alpha(self):
        """The sum of α over all links."""
        return math.fsum(link.alpha for link in self.causal_links)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        num_links = len(self.causal_links)
        headers = ("Direction", "Mechanism", "Purview", "α")
        table = capped_table(
            headers,
            self.causal_links,
            lambda link: (
                str(link.direction),
                fmt.fmt_mechanism(link.mechanism, link.unit_labels),
                link._formatted_purview,
                link.alpha,
            ),
            total=num_links,
            cell_tones=lambda link: (tone_of(link.direction), None, None, None),
        )
        return Description(
            title=cls,
            sections=(
                Section(
                    rows=(
                        Row("Causal links", num_links),
                        Row("Σα", self._sum_alpha),
                    ),
                ),
                Section(label="Causal links", body=(table,)),
            ),
            compact=(f"{cls}({num_links} links, Σα={format_value(self._sum_alpha)})"),
        )

    def explain(self) -> Explanation:
        """List the causal links with their α.

        Returns
        -------
        Explanation
            One finding for each link.
        """
        findings = [
            Finding(
                kind="link",
                label=(
                    f"{link.direction}: [{link.mechanism_label}] → "
                    f"{link._formatted_purview}"
                ),
                value=link.alpha,
                tone=tone_of(link.direction),
            )
            for link in self.causal_links
        ]
        return Explanation(
            subject=f"Account ({len(self.causal_links)} links)",
            level="system",
            findings=tuple(findings),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this account with another and return what changed.

        Parameters
        ----------
        other : Account
            The account to compare with.

        Returns
        -------
        ResultDiff
            The change in the sum of α from this account to ``other``
            (``delta_phi``), and the links that were gained, lost or changed. A
            link is identified by its direction, mechanism and purview, or by all
            its purviews if several tie, and is changed if its α differs. No
            differences in settings are listed, because an account does not
            record its settings.

        Raises
        ------
        TypeError
            If ``other`` is not an account.
        """
        from pyphi import numerics

        if not isinstance(other, Account):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )

        def key(link):
            return (str(link.direction), link.mechanism, link._purview_key)

        a_by = {key(link): link for link in self.causal_links}
        b_by = {key(link): link for link in other.causal_links}
        changes: list[Change] = []
        changes.extend(
            Change("link_lost", k, a_value=a_by[k].alpha)
            for k in a_by.keys() - b_by.keys()
        )
        changes.extend(
            Change("link_gained", k, b_value=b_by[k].alpha)
            for k in b_by.keys() - a_by.keys()
        )
        changes.extend(
            Change("link_changed", k, a_by[k].alpha, b_by[k].alpha)
            for k in a_by.keys() & b_by.keys()
            if not numerics.eq(a_by[k].alpha, b_by[k].alpha)
        )
        return ResultDiff(
            subject=f"ΔΣα ({len(self)} → {len(other)} links)",
            level="system",
            delta_phi=float(other._sum_alpha) - float(self._sum_alpha),
            mip_changed=False,
            changes=tuple(changes),
            config_diff={},
            substrate_note=None,
            delta_phi_label="ΔΣα",
        )


class DirectedAccount(Account):
    """The causal links of a transition in one direction.

    :func:`pyphi.actual.account` returns one if it is given ``Direction.CAUSE`` or
    ``Direction.EFFECT``. It works like an :class:`Account`, and a link can also be
    looked up by its mechanism alone: ``account["A"]``, ``account["A", "B"]`` or
    ``account[(0, 1)]``.

    Parameters
    ----------
    causal_links : Iterable[CausalLink]
        The links, all in the same direction.

    Raises
    ------
    ValueError
        If the links are not all in the same direction, or if two different
        links have the same mechanism.
    """

    _direction: Direction | None

    def __init__(self, causal_links):
        super().__init__(causal_links)
        direction = self.causal_links[0].direction if self.causal_links else None
        if any(link.direction != direction for link in self.causal_links):
            raise ValueError("Use Account for links in both directions")
        set_fields(self, _direction=direction)

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return self.__class__(self.causal_links[i])
        if isinstance(i, (int, np.integer)) and not isinstance(i, bool):
            return self.causal_links[i]
        if self._is_directed_key(i):
            return super().__getitem__(i)
        from ._lookup import format_missing_mechanism

        try:
            indices = self._mechanism_indices(i, container_name="directed account")
        except ValueError as error:
            raise KeyError(
                format_missing_mechanism(
                    i,
                    self._unit_labels(),
                    container_name="directed account",
                    absent_reason="it has no causal link",
                    error=error,
                )
            ) from None
        try:
            if self._direction is None:
                raise KeyError(indices)
            return self._by_key[self._direction, indices]
        except KeyError:
            raise KeyError(
                format_missing_mechanism(
                    indices,
                    self._unit_labels(),
                    container_name="directed account",
                    absent_reason="it has no causal link",
                )
            ) from None

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the link for a mechanism, or a default.

        Parameters
        ----------
        key : tuple of int or str
            The units of the mechanism, by index or label, such as ``"A"`` or
            ``(0, 1)``. A pair of a direction and a mechanism works too.
        default : Any, optional
            What to return if there is no such link. ``None`` if not given.

        Returns
        -------
        CausalLink or Any
            The link, or ``default``.
        """
        if self._is_directed_key(key):
            return super().get(key, default)
        try:
            indices = self._mechanism_indices(key, container_name="directed account")
        except ValueError:
            return default
        if self._direction is None:
            return default
        return self._by_key.get((self._direction, indices), default)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, CausalLink) or not isinstance(item, (str, Iterable)):
            return item in self.causal_links
        if self._is_directed_key(item):
            return super().__contains__(item)
        try:
            indices = self._mechanism_indices(item, container_name="directed account")
        except (TypeError, ValueError):
            return False
        return (self._direction, indices) in self._by_key


class AcSystemIrreducibilityAnalysis(
    HasProvenance, Displayable, cmp.Orderable, ToPandasMixin, Serializable
):
    """The irreducibility analysis of a transition, which gives 𝒜.

    :func:`pyphi.actual.sia` returns one, and :func:`pyphi.actual.causal_nexus`
    the one with the largest 𝒜 in a substrate. 𝒜 is the total α that the causal
    account loses under the minimum information partition of the transition
    (Albantakis et al. 2019, Appendix A). ``explain()`` says what determined it,
    ``diff()`` compares two analyses, and ``save()`` writes one to a file.

    An analysis is true in a boolean test when 𝒜 > 0. ``<``, ``>`` and ``max()``
    compare 𝒜, and then prefer the transition with more units. Only analyses in the
    same direction can be compared.

    Attributes
    ----------
    alpha : float
        𝒜, in bits: the sum of α over ``account`` minus the sum over
        ``partitioned_account``.
    direction : Direction
        ``BIDIRECTIONAL`` if ``account`` has both causes and effects, otherwise
        the one direction that it has.
    account : Account
        The causal links of the transition.
    partitioned_account : Account
        The causal links under the partition.
    partition : DirectedJointPartition
        The minimum information partition.
    before_state : tuple[int, ...]
        The state of the substrate before the transition.
    after_state : tuple[int, ...]
        The state of the substrate after the transition.
    size : int
        The number of units in the transition.
    unit_indices : tuple[int, ...]
        The indices of all units in the transition.
    cause_indices : tuple[int, ...]
        The indices of the units considered as causes, in ``before_state``.
    effect_indices : tuple[int, ...]
        The indices of the units considered as effects, in ``after_state``.
    unit_labels : UnitLabels
        The labels of the units.
    reasons : list[NullResultReason]
        Why 𝒜 is 0, if no partition was evaluated.
    config : ConfigSnapshot
        The settings used for the computation.
    provenance : Provenance
        The versions, time and duration of the computation.
    """

    alpha: float  # Override parent to allow None during init

    def __init__(
        self,
        alpha=None,
        direction=None,
        account=None,
        partitioned_account=None,
        partition=None,
        before_state=None,
        after_state=None,
        size=None,
        unit_indices=None,
        cause_indices=None,
        effect_indices=None,
        unit_labels=None,
        config=NO_DEFAULT,
        provenance=NO_DEFAULT,
        reasons=None,
    ):
        # Declared ``float``; ``None`` is accepted at construction.
        self.alpha = alpha  # pyright: ignore[reportAttributeAccessIssue]
        self.direction = direction
        self.account = account
        self.partitioned_account = partitioned_account
        self.partition = partition
        self.before_state = before_state
        self.after_state = after_state
        self.size = size
        self.unit_indices = unit_indices
        self.cause_indices = cause_indices
        self.effect_indices = effect_indices
        self.unit_labels = unit_labels
        self.reasons = reasons or []
        self.config, self.provenance = _result_metadata(config, provenance)
        self._partition_ties: tuple[AcSystemIrreducibilityAnalysis, ...] | None = None
        self._nexus_ties: tuple[AcSystemIrreducibilityAnalysis, ...] | None = None

    @property
    def partition_ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...]:
        """This analysis, and one for each other partition that ties with its own."""
        return self._partition_ties or (self,)

    @property
    def nexus_ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...] | None:
        """The analyses of all transitions that tie for the largest 𝒜.

        Includes this one. ``None`` if this analysis is not from
        :func:`pyphi.actual.causal_nexus`. Each of them has its own
        :attr:`partition_ties`.
        """
        return self._nexus_ties

    @property
    def ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...]:
        """All the analyses that tie with this one, including itself.

        These are the tied transitions (:attr:`nexus_ties`) if there are any, and
        the tied partitions (:attr:`partition_ties`) otherwise.
        """
        if self._nexus_ties is not None and len(self._nexus_ties) > 1:
            return self._nexus_ties
        return self.partition_ties

    def set_ties(self, ties: Sequence[AcSystemIrreducibilityAnalysis]) -> None:
        """Record the tied partitions on this analysis and on those tied with it.

        Parameters
        ----------
        ties : Sequence[AcSystemIrreducibilityAnalysis]
            The whole group, including this analysis. A group of one means that
            there is no tie.
        """
        tied = tuple(ties)
        if len(tied) <= 1:
            self._partition_ties = None
            return
        for member in tied:
            member._partition_ties = tied

    def set_nexus_ties(self, ties: Sequence[AcSystemIrreducibilityAnalysis]) -> None:
        """Record the tied transitions on this analysis and on those tied with it.

        Parameters
        ----------
        ties : Sequence[AcSystemIrreducibilityAnalysis]
            One analysis for each tied transition, including this one.
        """
        tied = tuple(ties)
        for member in tied:
            member._nexus_ties = tied

    def _pandas_record(self):
        return {
            "alpha": float(self.alpha),
            "direction": str(self.direction),
            "cause_indices": self.cause_indices,
            "effect_indices": self.effect_indices,
            "before_state": self.before_state,
            "after_state": self.after_state,
        }

    def _system_label(self) -> str | None:
        from pyphi.display.description import system_label

        return system_label(self)

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        account = self.account
        num_links = len(account) if account is not None else None
        sum_alpha = account._sum_alpha if account is not None else None
        partition_str = (
            concise_partition(self.partition) if self.partition is not None else None
        )
        before_str = (
            fmt.state(self.before_state) if self.before_state is not None else None
        )
        after_str = fmt.state(self.after_state) if self.after_state is not None else None
        sections = [
            Section(
                rows=(
                    Row("𝒜", self.alpha),
                    Row(
                        "Direction",
                        str(self.direction) if self.direction is not None else None,
                        tone=tone_of(self.direction),
                    ),
                    Row("System", self._system_label()),
                    Row("Before state", before_str),
                    Row("After state", after_str),
                    Row("Partition", partition_str),
                    Row("Causal links", num_links),
                    Row("Σα", sum_alpha),
                ),
            ),
        ]
        if verbosity >= PROVENANCE and self.provenance is not None:
            from pyphi.display.provenance import provenance_section

            sections.append(provenance_section(self.provenance))
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(𝒜={format_value(self.alpha)})",
        )

    def explain(self) -> Explanation:
        """Explain what determined 𝒜.

        Returns
        -------
        Explanation
            The partition, or why 𝒜 is 0. The partition that came second is not
            recorded in actual causation.
        """
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in (self.reasons or [])
        ]
        # A null short-circuit's partition is the trivial default, not a MIP;
        # only a computed result has a meaningful winning partition.
        if not self.reasons and self.partition is not None:
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="Partition",
                    value=concise_partition(self.partition),
                )
            )
        return Explanation(
            subject=f"𝒜 = {format_value(self.alpha)}",
            level="system",
            findings=tuple(findings),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this analysis with another and return what changed.

        Parameters
        ----------
        other : AcSystemIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The change in 𝒜 from this analysis to ``other`` (``delta_phi``),
            whether the partition changed, and which settings differ. To compare
            the causal links, use :meth:`Account.diff` on ``account``.

        Raises
        ------
        TypeError
            If ``other`` is not an analysis of this type.
        """
        if not isinstance(other, AcSystemIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"Δ𝒜 = {format_value(common['delta_phi'])}",
            level="system",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
            delta_phi_label="Δ𝒜",
        )

    def is_orderable_with(self, other: object) -> bool:
        """Return whether ``other`` is an analysis in the same direction."""
        return isinstance(other, AcSystemIrreducibilityAnalysis) and (
            self.direction == other.direction
        )

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "cut":
            message += ". PyPhi 2.0 renamed it `partition`"
        raise AttributeError(message)

    def order_by(self):
        """Return the values that comparison operators use.

        Returns
        -------
        list
            𝒜 and the number of units in the transition.
        """
        # Size is the secondary ordering key for equal transition-level 𝒜.
        return [self.alpha, self.size]

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        if not isinstance(other, AcSystemIrreducibilityAnalysis):
            return NotImplemented
        if self.direction != other.direction:
            return False
        if self.account != other.account:
            return False
        if self.partitioned_account != other.partitioned_account:
            return False
        if self.partition != other.partition:
            return False
        if self.before_state != other.before_state:
            return False
        if self.after_state != other.after_state:
            return False
        if self.size != other.size:
            return False
        if self.unit_indices != other.unit_indices:
            return False
        if self.cause_indices != other.cause_indices:
            return False
        if self.effect_indices != other.effect_indices:
            return False
        return numerics.eq(self.alpha, other.alpha)

    def __bool__(self):
        """Return whether 𝒜 > 0."""
        return numerics.is_positive(self.alpha)

    def __hash__(self) -> int:
        return hash(
            (
                self.direction,
                self.account,
                self.partitioned_account,
                self.partition,
                self.before_state,
                self.after_state,
                self.size,
                self.unit_indices,
                self.cause_indices,
                self.effect_indices,
            )
        )


def _null_ac_sia(transition, direction, alpha=0.0, reasons=None):
    """Return an analysis with 𝒜 = 0 and empty accounts.

    ``reasons`` is a list of :class:`~pyphi.models.explanation.NullResultReason`
    that says why.
    """
    return AcSystemIrreducibilityAnalysis(
        direction=direction,
        alpha=alpha,
        account=Account(()),
        partitioned_account=Account(()),
        partition=transition.partition,
        before_state=transition.before_state,
        after_state=transition.after_state,
        size=len(transition),
        unit_indices=transition.unit_indices,
        cause_indices=transition.cause_indices,
        effect_indices=transition.effect_indices,
        unit_labels=transition.substrate.unit_labels,
        reasons=reasons,
    )
