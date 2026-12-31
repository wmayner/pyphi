# models/distinctions.py
"""Collections of distinctions.

A mechanism can have several causes, or several effects, that tie: more than
one purview with the same maximal φ, or more than one state that it specifies
equally strongly. Each possible answer is called a *reading* of the mechanism.
The two kinds of collection differ in how they treat readings:

- :class:`UnresolvedDistinctions` holds distinctions as first computed, each
  with all of its tied readings.
- :class:`ResolvedDistinctions` holds one cause and one effect for each
  mechanism, both congruent with the system's specified state. Relations
  depend on which units and states each cause and effect covers, so they are
  computed from these.

:meth:`Distinctions.resolve_congruence` turns the first into the second.

Notes
-----
IIT 3.0 calls distinctions *concepts* and specifies no states, so its
collections are resolved as computed (see :doc:`/howto/earlier-versions`).
"""

from __future__ import annotations

import itertools
import math
import os
import warnings
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from functools import cached_property
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

import numpy as np

from pyphi import utils
from pyphi._composition_evidence import CompositionEvidence
from pyphi._composition_evidence import Pair
from pyphi._composition_evidence import Reading
from pyphi._composition_evidence import ReadingOptions
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import capped_table
from pyphi.display.numbers import format_value
from pyphi.exceptions import UnresolvedCompositionError
from pyphi.provenance import _PACKAGE_ROOT
from pyphi.provenance import _use_recorded_precision
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.serializable import Serializable
from pyphi.warnings import PyPhiWarning

from . import _composition
from . import cmp
from ._lookup import coerce_mechanism_key
from ._lookup import format_missing_mechanism
from .distinction import Distinction
from .frozen import Frozen
from .frozen import set_fields
from .mice import MaximallyIrreducibleCause
from .mice import MaximallyIrreducibleCauseOrEffect
from .mice import MaximallyIrreducibleEffect
from .pandas import ToPandasMixin
from .pandas import records_to_frame
from .state_specification import SystemStateSpecification

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.labels import UnitLabels

_DISTINCTION_COLUMNS = [
    "phi",
    "mechanism",
    "mechanism_state",
    "cause_purview",
    "cause_state",
    "effect_purview",
    "effect_state",
]


def _concept_sort_key(concept):
    return (len(concept.mechanism), concept.mechanism)


_UNSET: Any = object()

# Unit index, specified cause position, specified effect position. Retaining
# the original StateSpecification objects would also keep their repertoires.
type _ResolutionState = tuple[tuple[int, int, int], ...]


def _resolution_state(system_state: SystemStateSpecification) -> _ResolutionState:
    cause, effect = system_state[Direction.CAUSE], system_state[Direction.EFFECT]
    if cause is None or effect is None:
        raise ValueError("congruence requires both a specified cause and effect")
    if cause.purview != effect.purview:
        raise ValueError("specified cause and effect must cover the same system units")
    return tuple(zip(cause.purview, cause.state, effect.state, strict=True))


class Distinctions(
    Frozen, Displayable, cmp.Orderable, Sequence, ToPandasMixin, Serializable
):
    """A collection of distinctions, ordered by mechanism.

    ``ces.distinctions`` and
    :meth:`System.distinctions() <pyphi.system.System.distinctions>` return one
    of its two subclasses. The causes and effects in a
    :class:`ResolvedDistinctions` are congruent with the system's specified
    state; those in an :class:`UnresolvedDistinctions` have not been compared
    with it.

    Iterate over a collection, or index it by position (``distinctions[0]``) or
    by mechanism, given as unit labels or a tuple of unit indices
    (``distinctions["A", "B"]``). Use ``to_pandas()`` for a table,
    :meth:`filter` to select distinctions, and ``save()`` to write them to a
    file.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions, in any order. They are sorted by the number of units
        in the mechanism, then by unit index. If this is itself a
        ``Distinctions``, the arguments below default to its values.
    scope : CESScope, optional
        The limits that were placed on the mechanisms and purviews considered.
    config : ConfigSnapshot, optional
        The settings used to compute the distinctions.
    resolution_state : tuple, optional
        The system state that the distinctions were filtered for, in the form
        given by :attr:`resolution_state`.
    system_fingerprint : str, optional
        Identifies the system that the distinctions were computed from. PyPhi
        uses it to refuse distinctions that belong to another system.

    Notes
    -----
    Two collections are equal when their distinctions are equal, whatever their
    settings, scope and class.
    """

    system_fingerprint: str | None
    _config: ConfigSnapshot | None
    _resolution_state: _ResolutionState | None
    _scope: CESScope | None
    _distinctions: tuple[Distinction, ...]

    def __init__(
        self,
        distinctions: Iterable = (),
        *,
        scope: CESScope | None = None,
        config: ConfigSnapshot | None = None,
        resolution_state: _ResolutionState | None = None,
        system_fingerprint: str | None = None,
    ):
        if isinstance(distinctions, Distinctions):
            if system_fingerprint is None:
                system_fingerprint = distinctions.system_fingerprint
            if scope is None:
                scope = distinctions.scope
            if config is None:
                config = distinctions.config
            if resolution_state is None:
                resolution_state = distinctions.resolution_state
        ordered = tuple(sorted(distinctions, key=_concept_sort_key))
        for one, other in itertools.pairwise(ordered):
            if one.mechanism == other.mechanism:
                raise ValueError(
                    "a mechanism specifies at most one distinction; got two for "
                    f"the units {tuple(one.mechanism)}"
                )
        set_fields(
            self,
            system_fingerprint=system_fingerprint,
            _config=config,
            _resolution_state=resolution_state,
            _scope=None if scope is not None and scope.is_unconstrained else scope,
            _distinctions=ordered,
        )

    @property
    def config(self) -> ConfigSnapshot | None:
        """The settings used to compute these distinctions, or ``None``.

        It is ``None`` for a collection assembled by hand.
        """
        return self._config

    @property
    def resolution_state(self) -> _ResolutionState | None:
        """The system state that these distinctions were filtered for, or ``None``.

        Each entry is a unit's index, its state in the system's specified cause,
        and its state in the specified effect. It is ``None`` if the collection
        has not been filtered for congruence, or if this was not recorded.
        """
        return self._resolution_state

    @property
    def scope(self) -> CESScope | None:
        """The limits placed on the mechanisms and purviews considered.

        ``None`` if there were none, or if they were not recorded.
        """
        return self._scope

    def __len__(self):
        return len(self._distinctions)

    def __iter__(self):
        return iter(self._distinctions)

    @property
    def unit_labels(self) -> UnitLabels | None:
        """The labels of the system's units, or ``None`` if there are no distinctions."""
        if self._distinctions:
            return getattr(self._distinctions[0], "unit_labels", None)
        return None

    def _mechanism_indices(
        self,
        mechanism: Any,
        *,
        unit_labels: Any = _UNSET,
        container_name: str = "collection of distinctions",
    ) -> tuple[int, ...]:
        """Return a mechanism, given as unit labels or indices, as its sorted
        index tuple.

        A string is a single unit label. Labels and indices are converted by
        :meth:`pyphi.labels.UnitLabels.coerce_to_indices`, the conversion
        every unit argument in the library goes through.

        Raises
        ------
        TypeError
            If ``mechanism`` is not a label or a sequence of units.
        ValueError
            If it names an unknown unit, or names a unit by label when no
            unit labels are available.
        """
        labels = self.unit_labels if unit_labels is _UNSET else unit_labels
        return coerce_mechanism_key(
            mechanism,
            labels,
            container_name=container_name,
            empty_reason="it has no distinctions",
            has_items=bool(self._distinctions),
        )

    @cached_property
    def _by_mechanism(self) -> dict[tuple[int, ...], Distinction]:
        return {tuple(d.mechanism): d for d in self._distinctions}

    def _not_a_member(
        self,
        mechanism: Any,
        error: ValueError | None = None,
        *,
        unit_labels: Any = _UNSET,
        container_name: str = "collection of distinctions",
    ) -> str:
        """The message for a mechanism that has no distinction here.

        ``mechanism`` is a sorted index tuple, or, with ``error``, the
        argument whose units could not be resolved.
        """
        labels = self.unit_labels if unit_labels is _UNSET else unit_labels
        return format_missing_mechanism(
            mechanism,
            labels,
            container_name=container_name,
            absent_reason="it specifies no distinction",
            error=error,
        )

    def _lookup(
        self,
        key: Any,
        *,
        unit_labels: Any = _UNSET,
        container_name: str = "collection of distinctions",
    ) -> Any:
        if isinstance(key, slice):
            return self._selection(self._distinctions[key])
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self._distinctions[key]
        try:
            mechanism = self._mechanism_indices(
                key, unit_labels=unit_labels, container_name=container_name
            )
        except ValueError as error:
            raise KeyError(
                self._not_a_member(
                    key, error, unit_labels=unit_labels, container_name=container_name
                )
            ) from None
        try:
            return self._by_mechanism[mechanism]
        except KeyError:
            raise KeyError(
                self._not_a_member(
                    mechanism, unit_labels=unit_labels, container_name=container_name
                )
            ) from None

    def _get_mechanism(
        self,
        mechanism: Any,
        default: Any = None,
        *,
        unit_labels: Any = _UNSET,
        container_name: str = "collection of distinctions",
    ) -> Any:
        try:
            return self._by_mechanism.get(
                self._mechanism_indices(
                    mechanism, unit_labels=unit_labels, container_name=container_name
                ),
                default,
            )
        except ValueError:
            return default

    def _contains_item(
        self,
        item: object,
        *,
        unit_labels: Any = _UNSET,
        container_name: str = "collection of distinctions",
    ) -> bool:
        if isinstance(item, Distinction) or not isinstance(item, (str, Iterable)):
            return item in self._distinctions
        try:
            return (
                self._mechanism_indices(
                    item, unit_labels=unit_labels, container_name=container_name
                )
                in self._by_mechanism
            )
        except (TypeError, ValueError):
            return False

    def __getitem__(self, value: Any) -> Any:
        """Index by position, slice, or mechanism (unit labels or indices).

        An integer selects by position in the collection; a slice returns a
        new collection of the same subtype. A string or a sequence of unit
        labels or indices (such as ``"A"``, ``("A", "B")``, or ``(0, 1)``)
        looks up the distinction specified by that mechanism, matching
        :class:`~pyphi.models.ces.CauseEffectStructure`.
        """
        return self._lookup(value)

    def get(self, mechanism: Any, default: Any = None) -> Any:
        """Return the distinction specified by a mechanism, or a default.

        Parameters
        ----------
        mechanism : str or Sequence[str or int]
            The mechanism, as unit labels or unit indices.
        default : Any, optional
            Returned when the mechanism specifies no distinction in this
            collection, including when it names no unit of the collection.

        Returns
        -------
        Distinction or Any
            The distinction, or ``default``.
        """
        return self._get_mechanism(mechanism, default)

    def __contains__(self, item: object) -> bool:
        return self._contains_item(item)

    def __getattr__(self, name: str):
        # Called only when normal attribute lookup fails.
        if name == "concepts":
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute 'concepts'. PyPhi "
                "2.0 removed it: the object is itself a sequence of distinctions, so "
                "iterate or index it directly"
            )
        return utils.missing_attribute(self, name)

    def _selection(self, selected: Sequence) -> Self:
        """Return the selected distinctions, recording their mechanisms in ``scope``.

        Limits on purviews in the current scope are kept.
        """
        scope = self.scope
        if len(selected) != len(self):
            from dataclasses import replace

            axis = AxisScope(
                explicit=tuple(
                    d.mechanism for d in sorted(selected, key=_concept_sort_key)
                )
            )
            scope = replace(scope or CESScope(), mechanisms=axis)
        return type(self)(
            selected,
            scope=scope,
            config=self.config,
            system_fingerprint=self.system_fingerprint,
            resolution_state=self.resolution_state,
        )

    def filter(self, predicate) -> Distinctions:
        """Return the distinctions that satisfy a condition.

        Parameters
        ----------
        predicate : Callable[[Distinction], bool]
            Called with each distinction. Those for which it returns true are
            kept.

        Returns
        -------
        Distinctions
            A collection of the same class. If any distinction was left out, its
            :attr:`scope` lists the mechanisms that remain.

        Examples
        --------
        >>> import pyphi
        >>> distinctions = pyphi.examples.basic_system().distinctions()
        >>> distinctions.filter(lambda d: len(d.cause_purview) > 1).mechanisms
        ((2,),)
        """
        return self._selection(tuple(d for d in self if predicate(d)))

    def _listing(self, label: str) -> tuple[Section, ...]:
        """Return a section with the table of the distinctions, if there are any."""
        if not self:
            return ()
        table = capped_table(
            ("Mechanism", "φ_d", "Cause purview", "Effect purview"),
            self,
            lambda d: (
                d.mechanism_label,
                d.phi,
                d.cause_purview_label,
                d.effect_purview_label,
            ),
            total=len(self),
            header_tones=(None, None, "cause", "effect"),
        )
        return (Section(label=label, body=(table,)),)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        number, sum_phi = len(self), self.sum_phi()
        return Description(
            title=cls,
            sections=(
                Section(rows=(Row("Distinctions", number), Row("Σφ_d", sum_phi))),
                *self._listing("Distinctions"),
            ),
            compact=f"{cls}({number} distinctions, Σφ_d={format_value(sum_phi)})",
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Distinctions):
            return NotImplemented
        return self._distinctions == other._distinctions

    def __hash__(self):
        return hash(self._distinctions)

    def order_by(self):
        """Return the distinctions, the value that comparison operators use."""
        return [self._distinctions]

    def _to_pandas(self):
        rows = [concept._pandas_record() for concept in self._distinctions]
        return records_to_frame(rows, columns=_DISTINCTION_COLUMNS)

    @property
    def flat(self):
        """An iterator over the cause and then the effect of each distinction."""
        return chain.from_iterable([concept.cause, concept.effect] for concept in self)

    def sum_phi(self) -> float:
        """Return Σφ_d, the sum of φ over the distinctions."""
        return self._sum_phi

    @cached_property
    def _sum_phi(self) -> float:
        return math.fsum(self.phis)

    @property
    def phis(self) -> tuple[float, ...]:
        """The φ_d of each distinction, in order."""
        return tuple(distinction.phi for distinction in self)

    @property
    def mechanisms(self) -> tuple[tuple[int, ...], ...]:
        """The mechanism of each distinction, as unit indices, in order."""
        return tuple(distinction.mechanism for distinction in self)

    def purviews(self, direction) -> tuple:
        """Return the cause or effect purview of each distinction.

        Parameters
        ----------
        direction : Direction or Iterable[Direction]
            ``Direction.CAUSE`` or ``Direction.EFFECT``, or several directions.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            The purviews, in the order of the distinctions. For several
            directions, all purviews in the first direction come before those in
            the next.
        """
        directions = direction if isinstance(direction, Iterable) else (direction,)
        return tuple(distinction.purview(d) for d in directions for distinction in self)

    @property
    def labeled_mechanisms(self):
        """The mechanism of each distinction, as a list of unit labels, in order.

        Unit indices are given as strings if the units have no labels.
        """
        labels = self.unit_labels
        if labels is not None:
            return tuple(list(labels.coerce_to_labels(m)) for m in self.mechanisms)
        # Fallback to numeric indices as strings
        return tuple(list(map(str, mechanism)) for mechanism in self.mechanisms)

    def resolve_congruence(
        self,
        system_state: SystemStateSpecification,
        current_state: tuple[int, ...] | None = None,
    ) -> ResolvedDistinctions:
        """Keep the distinctions that are congruent with the system's specified state.

        A cause or effect is congruent when the state it specifies agrees with
        the system's specified cause or effect on every unit of its purview. A
        distinction is kept when it has φ_d > 0 and both a congruent cause and a
        congruent effect (Albantakis et al. 2023, Eq. 48).

        A kept distinction can still have several congruent readings, that is,
        tied causes or effects. One is then chosen for each distinction, such
        that the combination gives the largest Φ (Albantakis et al. 2023, S1
        Text). If several combinations do, PyPhi takes the first in order of
        purview and state.

        :meth:`System.ces() <pyphi.system.System.ces>` does all of this itself.

        Parameters
        ----------
        system_state : SystemStateSpecification
            The cause and effect states that the system specifies, such as
            ``sia.system_state``.
        current_state : tuple[int, ...], optional
            The current state of the system's units. If several combinations of tied
            causes and effects give the largest Φ, it helps to tell whether their
            structures differ only in names (see
            :attr:`CauseEffectStructure.reading_status
            <pyphi.models.ces.CauseEffectStructure.reading_status>`). Without it, the
            current states of units that are in no mechanism are ignored.

        Returns
        -------
        ResolvedDistinctions
            The distinctions that were kept, with one cause and one effect each.
            Its ``resolution_method`` says how ties were resolved.

        Raises
        ------
        ValueError
            If this collection was already filtered for another system state, or
            if ``system_state`` lacks a cause or an effect, or they cover
            different units.
        UnresolvedCompositionError
            If the ties can be combined in so many ways that the search for the
            best combination reaches its limit, and
            ``config.infrastructure.allow_greedy_composition`` is off. The
            error's ``distinctions`` attribute holds the best combination that
            the search found. With that setting on, this combination is returned
            with a warning.

        Notes
        -----
        Tied readings have equal φ, so Σφ_d is the same for every combination
        and only Σφ_r has to be compared. Ties are judged at the precision the
        distinctions were computed with, if it was recorded.
        """
        state = _resolution_state(system_state)
        if self.resolution_state is not None and self.resolution_state != state:
            raise ValueError(
                "distinctions were filtered for a different specified system state. "
                "Pass system.all_distinctions() or omit distinctions."
            )
        if (
            isinstance(self, ResolvedDistinctions)
            and self.resolution_state == state
            and self.resolution_method is not None
        ):
            # The original alternatives may already have been filtered out.
            # Re-solving this representative cannot certify a stronger result.
            self.check_composition()
            return self
        with _use_recorded_precision(self):
            readings, method, evidence = _choose_congruent_readings(
                self, system_state, current_state
            )
        result = ResolvedDistinctions(
            readings,
            resolution_method=method,
            composition=evidence,
            scope=self.scope,
            config=self.config,
            system_fingerprint=self.system_fingerprint,
            resolution_state=state,
        )
        if method == "greedy":
            result.check_composition()
            warnings.warn(
                "The causes and effects of the distinctions tie in so many ways that "
                "the search for the combination with the largest Φ reached its limit. "
                "The structure has the best combination found. Another one may have a "
                "larger Φ",
                PyPhiWarning,
                skip_file_prefixes=(f"{_PACKAGE_ROOT}{os.sep}",),
            )
        return result


type _Pair = tuple[MaximallyIrreducibleCause, MaximallyIrreducibleEffect]


def _purview_and_state(mice: MaximallyIrreducibleCauseOrEffect) -> Reading:
    """Return the purview of a cause or effect, and the state it specifies for it."""
    assert mice.specified_state is not None
    return tuple(map(int, mice.purview)), mice.specified_state.state


def _reading_key(mice: MaximallyIrreducibleCauseOrEffect) -> tuple:
    """Return the sort key of a cause or effect: its purview, then its state."""
    purview, state = _purview_and_state(mice)
    return purview, repr(state)


type _Readings = tuple[
    Distinction, list[MaximallyIrreducibleCause], list[MaximallyIrreducibleEffect]
]


def _congruent_readings(
    distinctions: Iterable[Distinction], system_state: SystemStateSpecification
) -> list[_Readings]:
    """Return the distinctions of a structure, with their congruent causes and effects.

    A mechanism can have several causes or effects that tie: different purviews, and
    different states of the same purview. Only those that agree with the state that the
    system specifies can be part of its cause-effect structure. A distinction without a
    congruent cause or effect, or with φ_d = 0, is not part of it (Albantakis et al.
    2023, Eq. 48, S1 Text).
    """

    def congruent[M: MaximallyIrreducibleCauseOrEffect](mice: M) -> list[M]:
        state = system_state[mice.direction]
        ties = {id(tie): tie for tied in mice.purview_ties for tie in tied.state_ties}
        readings = [tie for tie in ties.values() if tie.is_congruent(state)]
        return sorted(readings, key=_reading_key)

    readings = (
        (distinction, congruent(distinction.cause), congruent(distinction.effect))
        for distinction in filter(None, distinctions)
    )
    return [row for row in readings if row[1] and row[2]]


def _contribution(
    cause: MaximallyIrreducibleCause, effect: MaximallyIrreducibleEffect
) -> _composition.Reading:
    """Return what the relations of a distinction with this cause and effect depend on.

    These are the units of the two purviews in their states, φ_d divided by their
    number, and the φ of the relation of the distinction with itself.
    """
    causes, effects = cause.purview_units, effect.purview_units
    union = causes | effects
    # numerics: exact — definition φ_d = min(φ_c, φ_e).
    density = float(min(cause.phi, effect.phi)) / len(union)
    return union, density, len(causes & effects) * density


def _reading(pair: _Pair) -> Pair:
    """Return the purviews and states of a cause and an effect."""
    cause, effect = pair
    return _purview_and_state(cause), _purview_and_state(effect)


def _choose_congruent_readings(
    distinctions: Distinctions,
    system_state: SystemStateSpecification,
    current_state: tuple[int, ...] | None,
) -> tuple[list[Distinction], str, CompositionEvidence | None]:
    """Choose one congruent cause and one congruent effect for each distinction.

    A tie in φ_d "may be resolved at the level of the cause-effect structure,
    by selecting the [cause or effect] that maximizes the system's structure
    integrated information Φ" (Albantakis et al. 2023, S1 Text). The relations
    of a distinction depend on the readings of the others, so the choice is
    made for all distinctions together. Combinations of readings are compared
    by the Σφ_r of the resulting structure, since Σφ_d is the same for all of
    them. If several give the largest value, the first in order of purview and
    state is taken.

    Parameters
    ----------
    distinctions : Distinctions
        The distinctions whose readings are to be resolved.
    system_state : SystemStateSpecification
        The system's specified cause and effect states, against which
        congruence is judged.
    current_state : tuple[int, ...] or None
        The current state of the system's units, if it is known.

    Returns
    -------
    list of Distinction
        One distinction for each given distinction that has a congruent cause
        and a congruent effect.
    str
        How the choice was made; see
        :attr:`ResolvedDistinctions.resolution_method`.
    CompositionEvidence or None
        A record of the readings and of the best combinations. None if no
        distinction has more than one reading.

    Notes
    -----
    Every combination whose Σφ_r equals the largest up to
    ``config.numerics.precision`` counts as one of the best.
    """
    from pyphi.automorphism import _StructureForm

    entries = [
        (d, list(itertools.product(causes, effects)))
        for d, causes, effects in _congruent_readings(distinctions, system_state)
    ]

    def build(pairs: Iterable[_Pair]) -> list[Distinction]:
        return [
            Distinction(d.mechanism, cause, effect)
            for (d, _), (cause, effect) in zip(entries, pairs, strict=True)
        ]

    tied = [i for i, (_, pairs) in enumerate(entries) if len(pairs) > 1]
    if not tied:
        return build(pairs[0] for _, pairs in entries), "unique", None

    # All readings of a mechanism have the same φ_d, apart from rounding. So those with
    # the same units in both purviews together, and with as many in common, give the
    # same Φ whatever the other readings are. Only the first of them is compared.
    readings: list[list[list[_Pair]]] = []
    for _, pairs in entries:
        same: defaultdict[Any, list[_Pair]] = defaultdict(list)
        for cause, effect in pairs:
            causes, effects = cause.purview_units, effect.purview_units
            same[causes | effects, len(causes & effects)].append((cause, effect))
        readings.append(list(same.values()))
    best = _composition.choose(
        [[_contribution(*group[0]) for group in groups] for groups in readings]
    )

    def pairs_of(choice: Sequence[int]) -> list[_Pair]:
        return [row[j][0] for row, j in zip(readings, choice, strict=True)]

    def alternatives() -> Iterable[list[_Pair]]:
        """Yield the other combinations with the largest Φ."""
        for maximizer in best.maximizers:
            pairs = pairs_of(maximizer)
            if maximizer != best.choice:
                yield pairs
            for i in tied:
                for equivalent in readings[i][maximizer[i]][1:]:
                    yield [*pairs[:i], equivalent, *pairs[i + 1 :]]

    selected = pairs_of(best.choice)

    def form_of(pairs: Iterable[_Pair]) -> _StructureForm:
        mice = chain.from_iterable(pairs)
        if current_state is None:
            return _StructureForm(mice)
        units = system_state.require(Direction.CAUSE).purview
        return _StructureForm(mice, units, current_state)

    # There can be very many alternatives. Look for a different structure only
    # among the first few of them.
    form = form_of(selected)
    witness = next(
        (
            tuple(_reading(pairs[i]) for i in tied)
            for pairs in itertools.islice(alternatives(), 8)
            if form_of(pairs) != form
        ),
        None,
    )
    evidence = CompositionEvidence(
        options=tuple(
            ReadingOptions(
                tuple(map(int, entries[i][0].mechanism)),
                tuple(tuple(map(_reading, group)) for group in readings[i]),
            )
            for i in tied
        ),
        selected=tuple(best.choice[i] for i in tied),
        maximizers=tuple(tuple(m[i] for i in tied) for m in best.maximizers),
        complete=best.method in ("equivalent", "exhaustive"),
        distinct_witness=witness,
        search_nodes=best.nodes,
        search_work=best.work,
        gap_upper_bound=best.gap,
    )
    return build(selected), best.method, evidence


class UnresolvedDistinctions(Distinctions):
    """Distinctions that have not been compared with the system's specified state.

    :meth:`System.all_distinctions() <pyphi.system.System.all_distinctions>`
    returns one. It holds the distinction of every mechanism that specifies an
    irreducible cause and an irreducible effect, congruent with the system or
    not, so it can hold more distinctions than the cause-effect structure.

    Each distinction shows one cause and one effect. If others tie with them,
    they are in ``purview_ties`` and ``state_ties`` of ``distinction.cause`` and
    ``distinction.effect``. Call :meth:`~Distinctions.resolve_congruence` before
    computing relations, which are defined for resolved distinctions only.

    The parameters are those of :class:`Distinctions`.
    """


class ResolvedDistinctions(Distinctions):
    """Distinctions whose causes and effects are congruent with the system.

    This is the ``distinctions`` of a
    :class:`~pyphi.models.ces.CauseEffectStructure`. To compute it without the
    relations, call ``pyphi.analyze(substrate, state, compute="distinctions")``
    or :meth:`System.distinctions() <pyphi.system.System.distinctions>`.
    :meth:`~Distinctions.resolve_congruence` makes one from unresolved
    distinctions, and :func:`pyphi.relations.relations` computes the relations of
    one.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions. They are taken to be congruent, without a check.
    resolution_method : str, optional
        How tied causes and effects were resolved; see
        :attr:`resolution_method`.
    composition : CompositionEvidence, optional
        The combinations of tied causes and effects that were compared, and
        which of them give the largest Φ. ``None`` if there was no choice to
        make or it was not recorded.
    scope, config, resolution_state, system_fingerprint : optional
        As for :class:`Distinctions`.
    """

    composition: CompositionEvidence | None
    _resolution_method: str | None

    def __init__(
        self,
        distinctions: Iterable = (),
        *,
        resolution_method: str | None = None,
        composition: CompositionEvidence | None = None,
        scope: CESScope | None = None,
        config: ConfigSnapshot | None = None,
        resolution_state: _ResolutionState | None = None,
        system_fingerprint: str | None = None,
    ):
        super().__init__(
            distinctions,
            scope=scope,
            config=config,
            resolution_state=resolution_state,
            system_fingerprint=system_fingerprint,
        )
        set_fields(self, _resolution_method=resolution_method, composition=composition)

    def check_composition(self, *, selection: bool = False) -> None:
        """Raise an error if tied causes and effects were resolved approximately.

        Does nothing unless :attr:`resolution_method` is ``"greedy"``.

        Parameters
        ----------
        selection : bool, optional
            If True, raise the error even when
            ``config.infrastructure.allow_greedy_composition`` is on. PyPhi does
            this when the structure's Φ is about to decide between candidate
            systems or states.

        Raises
        ------
        UnresolvedCompositionError
            If the choice was greedy, and either ``selection`` is True or the
            setting is off.
        """
        if self.resolution_method == "greedy" and (
            selection or not config.infrastructure.allow_greedy_composition
        ):
            raise UnresolvedCompositionError(self)

    @property
    def resolution_method(self) -> str | None:
        """How one cause and one effect were chosen for each distinction.

        - ``"unique"``: no distinction had more than one congruent cause and
          effect.
        - ``"equivalent"``: every combination of tied causes and effects gives
          the same Φ.
        - ``"exhaustive"``: the Φ of every combination was compared.
        - ``"exact"``: a search proved which combination gives the largest Φ
          without comparing them all.
        - ``"greedy"``: the search reached its limit. This is the best
          combination that it found, and another one may give a larger Φ.
        - ``None``: not recorded.

        See :doc:`/howto/tie-breaking`.
        """
        return self._resolution_method
