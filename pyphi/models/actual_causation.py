# models/actual_causation.py
"""Objects that represent structures used in actual causation."""

from __future__ import annotations

import dataclasses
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
from pyphi.serializable import Serializable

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
    """The irreducibility analysis of an actual cause or effect.

    Holds the minimum information partition of a mechanism over a purview and
    the resulting α, the integrated cause or effect information (Albantakis
    et al. 2019, Eqs. 15-16): how much more the occurrence specifies about its
    actual cause or effect than it does under that partition.

    These can be compared with the built-in Python comparison operators (``<``,
    ``>``, etc.). The ordering key is ``(α, mechanism size, -purview size)``,
    so α is compared first, ties are broken toward the larger mechanism, and
    remaining ties toward the smaller purview.

    Attributes
    ----------
    alpha : float
        α, the integrated cause or effect information. Derived from the
        unpartitioned and partitioned actual probabilities via the configured
        ``alpha_measure``.
    state : tuple[int, ...]
        The state of the mechanism in the specified temporal direction.
    direction : Direction
        Whether this analysis is computed with cause or effect repertoires.
    mechanism : tuple[int, ...]
        The mechanism analyzed.
    purview : tuple[int, ...]
        The purview over which the unpartitioned actual probability differs
        the least from the actual probability under the partition.
    partition : JointPartition or None
        The minimum information partition of the mechanism over the purview
        (``None`` for a null analysis).
    probability : float or decimal.Decimal
        The unpartitioned actual probability of the purview state. A
        positive value below the normal float range is a decimal.
    partitioned_probability : float or decimal.Decimal
        The probability under the partition, using the same convention.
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
        node_labels=None,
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
        self.node_labels = node_labels
        self.reasons = reasons or []
        self._partition_ties: tuple[AcRepertoireIrreducibilityAnalysis, ...] | None = (
            None
        )

    def _pandas_record(self):
        labels = self.node_labels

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
        """Tuple of AcRIAs tied with this one at the cascade's minimum α
        level over the MIP search, or ``None`` if no tie."""
        return self._partition_ties

    def set_partition_ties(
        self, ties: Sequence[AcRepertoireIrreducibilityAnalysis] | None
    ) -> None:
        """Attach a tied AcRIA set to this analysis. The tied set is
        shared by reference among peers; each tied member exposes the
        same tuple via ``.partition_ties``."""
        tied = tuple(ties) if ties is not None else ()
        if len(tied) <= 1:
            self._partition_ties = None
            return
        for member in tied:
            member._partition_ties = tied

    def is_orderable_with(self, other: object) -> bool:
        return isinstance(other, AcRepertoireIrreducibilityAnalysis) and (
            self.direction == other.direction
        )

    def order_by(self):
        # Here we enforce that ties are broken in favor of smaller purviews;
        # null analyses (purview None) sort as empty.
        purview_size = len(self.purview) if self.purview is not None else 0
        return [self.alpha, len(self.mechanism), -purview_size]

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        # TODO(slipperyhank): include 2nd state here?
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
        """An :class:`AcRepertoireIrreducibilityAnalysis` is ``True`` if it has
        α > 0.
        """
        return numerics.is_positive(self.alpha)

    @property
    def phi(self):
        """Alias for α for PyPhi utility functions."""
        return self.alpha

    @property
    def mechanism_label(self) -> str:
        """str: Formatted node labels of this analysis's mechanism."""
        return fmt.fmt_nodes(self.mechanism, node_labels=self.node_labels)

    @property
    def purview_label(self) -> str:
        """str: Formatted node labels of this analysis's purview."""
        if self.purview is None:
            return fmt.EMPTY_SET
        return fmt.fmt_nodes(self.purview, node_labels=self.node_labels)

    def explain(self) -> Explanation:
        """A typed account of why this actual cause/effect link's α came
        out as it did."""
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
        """Structured delta from this analysis to ``other`` (``a.diff(b)``)."""
        if not isinstance(other, AcRepertoireIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        changes = []
        if self.purview != other.purview:
            changes.append(
                Change("purview_changed", self.mechanism, self.purview, other.purview)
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
        mechanism_str = fmt.fmt_mechanism(self.mechanism, self.node_labels)
        purview_str = fmt.fmt_mechanism(self.purview, self.node_labels)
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
    node_labels=None,
):
    """The irreducibility AC analysis for a reducible causal link.

    ``reasons`` records why (a list of
    :class:`~pyphi.models.explanation.NullResultReason`).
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
        node_labels=node_labels,
    )


class CausalLink(Displayable, cmp.Orderable, ToPandasMixin, Serializable):
    """A maximally irreducible actual cause or effect.

    These can be compared with the built-in Python comparison operators (``<``,
    ``>``, etc.), using the same ordering key as the underlying
    :class:`AcRepertoireIrreducibilityAnalysis`: α is compared first, ties are
    broken toward the larger mechanism, and remaining ties toward the smaller
    purview.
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
        """float: The difference between the mechanism's unpartitioned and
        partitioned actual probabilities.
        """
        return self._ria.alpha

    @property
    def phi(self):
        """Alias for α for PyPhi utility functions."""
        return self.alpha

    @property
    def direction(self):
        """Direction: the causal direction, either ``CAUSE`` or ``EFFECT``."""
        return self._ria.direction

    @property
    def mechanism(self):
        """tuple[int, ...]: The mechanism for which the action is evaluated."""
        return self._ria.mechanism

    @property
    def mechanism_label(self) -> str:
        """str: Formatted node labels of this causal link's mechanism."""
        return self._ria.mechanism_label

    @property
    def purview(self):
        """The representative purview, or ``None`` for a null link.

        When the actual cause or effect is indeterminate, several minimal
        purviews tie (Albantakis et al. 2019, Definition 1) and
        :attr:`extended_purview` holds all of them. The representative is then
        the one whose sorted node indices come first lexicographically. This is
        a convention: it gives that purview no causal priority over the others.
        """
        return self._ria.purview

    @property
    def purview_label(self) -> str:
        """Formatted node labels of the representative purview."""
        return self._ria.purview_label

    @property
    def _formatted_purview(self) -> str:
        if self.extended_purview:
            return fmt.fmt_extended_purview(self.extended_purview, self.node_labels)
        return fmt.fmt_mechanism(self.purview, self.node_labels)

    @property
    def _purview_key(self):
        # The purview as compared across links: the representative when the
        # actual cause or effect is unique, and every tied minimal purview,
        # sorted, when it is indeterminate.
        if self._extended_purview is not None and len(self._extended_purview) > 1:
            return tuple(sorted(self._extended_purview))
        return self.purview

    def _pandas_record(self):
        labels = self.node_labels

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
        """tuple[tuple[int]]: The purviews over which this causal link is
        maximally irreducible.

        Notes
        -----
        There is more than one purview if and only if the actual cause or
        effect is undetermined: for example, two irreducible causes with the
        same α over different purviews.
        """
        return self._extended_purview

    @property
    def purview_ties(
        self,
    ) -> tuple[AcRepertoireIrreducibilityAnalysis, ...] | None:
        """Tuple of tied :class:`AcRepertoireIrreducibilityAnalysis`
        instances under symmetric over-determination — minimal candidates
        sharing alpha_max with non-comparable purviews (Albantakis et al.
        2019, Definition 1 outcome 2). ``None`` when the actual cause
        is unique."""
        return self._purview_ties

    @property
    def ria(self):
        """AcRepertoireIrreducibilityAnalysis: The irreducibility analysis for
        this mechanism.
        """
        return self._ria

    def explain(self) -> Explanation:
        """Explain the link's α and identify any alternative purviews."""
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
        """Structured delta from this causal link to ``other`` (``a.diff(b)``).

        Fields are compared as in :meth:`AcRepertoireIrreducibilityAnalysis.diff`,
        except the purview: it counts as changed when the sets of tied minimal
        purviews differ, whichever of them is the representative.
        """
        if not isinstance(other, CausalLink):
            return self._ria.diff(other)
        result = self._ria.diff(other.ria)
        changes = [c for c in result.changes if c.kind != "purview_changed"]
        if self._purview_key != other._purview_key:
            changes.append(
                Change(
                    "purview_changed",
                    self.mechanism,
                    self._purview_key,
                    other._purview_key,
                )
            )
        return dataclasses.replace(result, changes=tuple(changes))

    @property
    def node_labels(self):
        return self._ria.node_labels

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        node_labels = self.node_labels
        mechanism_str = fmt.fmt_mechanism(self.mechanism, node_labels)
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
        return isinstance(other, CausalLink) and (self.direction == other.direction)

    def order_by(self):
        return self.ria.order_by()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalLink):
            return NotImplemented
        return self.ria == other.ria and self._purview_key == other._purview_key

    def __hash__(self):
        return hash((self._ria, self._purview_key))

    def __bool__(self):
        """A :class:`CausalLink` is ``True`` if α > 0."""
        return numerics.is_positive(self.alpha)


class Event(namedtuple("Event", ["actual_cause", "actual_effect"])):
    """A mechanism which has both an actual cause and an actual effect.

    Attributes
    ----------
    actual_cause : CausalLink
        The actual cause of the mechanism.
    actual_effect : CausalLink
        The actual effect of the mechanism.
    """

    @property
    def mechanism(self):
        """The mechanism of the event."""
        assert self.actual_cause.mechanism == self.actual_effect.mechanism
        return self.actual_cause.mechanism


class Account(Frozen, Displayable, Sequence, ToPandasMixin, Serializable):
    """Causal links for an observed transition.

    A direction and mechanism identify one link. Repeated links count once,
    in order of first appearance. Conflicting links for the same key raise
    ``ValueError``. Signed accounts can also include negative strengths.

    In ``to_pandas()``, each link contributes one row and one α. The
    ``purview`` column holds the representative and ``extended_purview``
    contains all minimal alternatives as tuples of node labels.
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
            return getattr(self.causal_links[0], "node_labels", None)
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
        """Return the causal link for ``(direction, mechanism)``, or ``default``."""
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
        """Return an :class:`Account` keeping only links satisfying ``predicate``."""
        return self.__class__(link for link in self if predicate(link))

    @property
    def irreducible_causes(self):
        """The set of irreducible causes in this :class:`Account`."""
        return tuple(link for link in self if link.direction is Direction.CAUSE)

    @property
    def irreducible_effects(self):
        """The set of irreducible effects in this :class:`Account`."""
        return tuple(link for link in self if link.direction is Direction.EFFECT)

    @property
    def _sum_alpha(self):
        """Total alpha across all causal links."""
        return sum(link.alpha for link in self.causal_links)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        num_links = len(self.causal_links)
        headers = ("Direction", "Mechanism", "Purview", "α")
        table = capped_table(
            headers,
            self.causal_links,
            lambda link: (
                str(link.direction),
                fmt.fmt_mechanism(link.mechanism, link.node_labels),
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
        """A typed account listing each irreducible causal link with its
        α."""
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
        """Structured delta from this account to ``other`` (``a.diff(b)``).

        Causal links are keyed by direction, mechanism and purview, where the
        purview of an indeterminate link is the set of its tied minimal
        purviews. A link present in both is *changed* when its α differs. An
        account carries no :class:`ConfigSnapshot`, so ``config_diff`` is empty.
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
    """Causal links for one direction of a transition.

    Supports positional indexing, slicing, and mechanism lookup by unit
    labels or indices (``account["A"]``, ``account["A", "B"]``,
    ``account[(0, 1)]``, ``account.get("A")``, ``"A" in account``), matching
    :class:`~pyphi.models.distinctions.Distinctions`.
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
        """Return the causal link for ``key``, or ``default``.

        Accepts unit labels, unit indices, or a ``(Direction, mechanism)`` pair.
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


# TODO(slipperyhank): Check if we do the same, i.e. take the bigger system, or
# take the smaller?
class AcSystemIrreducibilityAnalysis(
    HasProvenance, Displayable, cmp.Orderable, ToPandasMixin, Serializable
):
    """An analysis of transition-level irreducibility (𝒜).

    Contains the 𝒜 value of the :class:`~pyphi.actual.Transition`, the causal
    account, and all the intermediate results obtained in the course of
    computing them.

    Attributes
    ----------
    alpha : float
        𝒜, the transition-level integrated cause-effect information: the
        distance between the unpartitioned account and this analysis's
        partitioned account.
    direction : Direction
        The causal direction the account is taken over.
    account : Account
        The account of the whole transition.
    partitioned_account : Account
        The account of the partitioned transition.
    partition : DirectedJointPartition
        The minimal partition.
    before_state : tuple[int, ...]
        The state of the substrate at time t-1.
    after_state : tuple[int, ...]
        The state of the substrate at time t.
    size : int
        Number of nodes in the transition.
    node_indices : tuple[int, ...]
        Indices of nodes in the transition.
    node_labels : NodeLabels
        Labels corresponding to ``node_indices``.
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
        node_indices=None,
        cause_indices=None,
        effect_indices=None,
        node_labels=None,
        config=None,
        provenance=None,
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
        self.node_indices = node_indices
        self.cause_indices = cause_indices
        self.effect_indices = effect_indices
        self.node_labels = node_labels
        self.reasons = reasons or []
        # ConfigSnapshot of the layered config at construction time.
        # Lazy-snapshot if None: callers that don't pass one still get a
        # recorded config (matching SystemIrreducibilityAnalysis).
        if config is None:
            from pyphi.conf import config as _global

            config = _global.snapshot()
        self.config = config
        if provenance is None:
            from pyphi.provenance import Provenance

            provenance = Provenance.capture()
        self.provenance = provenance
        self._partition_ties: tuple[AcSystemIrreducibilityAnalysis, ...] | None = None
        self._nexus_ties: tuple[AcSystemIrreducibilityAnalysis, ...] | None = None

    @property
    def partition_ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...]:
        """All minima for this transition, including this analysis."""
        return self._partition_ties or (self,)

    @property
    def nexus_ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...] | None:
        """All transitions tied for maximal 𝒜, or ``None`` outside a nexus result.

        Each member retains its own ``partition_ties``.
        """
        return self._nexus_ties

    @property
    def ties(self) -> tuple[AcSystemIrreducibilityAnalysis, ...]:
        """Compatibility view of the tied analyses, including this one.

        A tie between transitions takes precedence. Otherwise this reports
        the tied partitions, as before. Prefer ``partition_ties`` and
        ``nexus_ties`` to distinguish the two comparisons.
        """
        if self._nexus_ties is not None and len(self._nexus_ties) > 1:
            return self._nexus_ties
        return self.partition_ties

    def set_ties(self, ties: Sequence[AcSystemIrreducibilityAnalysis]) -> None:
        """Attach the minimum partitions of this transition to each peer."""
        tied = tuple(ties)
        if len(tied) <= 1:
            self._partition_ties = None
            return
        for member in tied:
            member._partition_ties = tied

    def set_nexus_ties(self, ties: Sequence[AcSystemIrreducibilityAnalysis]) -> None:
        """Attach the maximal transitions without replacing their partition ties."""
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
        node_indices = self.node_indices
        node_labels = self.node_labels
        if node_labels is not None and node_indices is not None:
            return ",".join(
                str(label) for label in node_labels.coerce_to_labels(node_indices)
            )
        if node_indices is not None:
            return ",".join(str(i) for i in node_indices)
        return None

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
                    Row("α", self.alpha),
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
            compact=f"{cls}(α={format_value(self.alpha)})",
        )

    def explain(self) -> Explanation:
        """A typed account of why this transition's 𝒜 came out as it
        did. A runner-up / α-gap is not retained for actual causation."""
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
            subject=f"α = {format_value(self.alpha)}",
            level="system",
            findings=tuple(findings),
        )

    def diff(self, other) -> ResultDiff:
        """Structured delta from this analysis to ``other`` (``a.diff(b)``)."""
        if not isinstance(other, AcSystemIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"Δα = {format_value(common['delta_phi'])}",
            level="system",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
            delta_phi_label="Δα",
        )

    def is_orderable_with(self, other: object) -> bool:
        return isinstance(other, AcSystemIrreducibilityAnalysis) and (
            self.direction == other.direction
        )

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "cut":
            message += ". PyPhi 2.0 renamed it `partition`"
        raise AttributeError(message)

    # TODO: shouldn't the minimal irreducible account be chosen?
    def order_by(self):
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
        if self.node_indices != other.node_indices:
            return False
        if self.cause_indices != other.cause_indices:
            return False
        if self.effect_indices != other.effect_indices:
            return False
        return numerics.eq(self.alpha, other.alpha)

    def __bool__(self):
        """An :class:`AcSystemIrreducibilityAnalysis` is ``True`` if it has
        𝒜 > 0.
        """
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
                self.node_indices,
                self.cause_indices,
                self.effect_indices,
            )
        )


def _null_ac_sia(transition, direction, alpha=0.0, reasons=None):
    """Return an :class:`AcSystemIrreducibilityAnalysis` with zero 𝒜 and
    empty accounts. ``reasons`` records why (a list of
    :class:`~pyphi.models.explanation.NullResultReason`).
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
        node_indices=transition.node_indices,
        cause_indices=transition.cause_indices,
        effect_indices=transition.effect_indices,
        node_labels=transition.substrate.node_labels,
        reasons=reasons,
    )
