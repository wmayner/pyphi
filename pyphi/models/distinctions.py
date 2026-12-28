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
import warnings
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from itertools import chain
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

import numpy as np

from pyphi import utils
from pyphi._composition_evidence import CompositionEvidence
from pyphi._composition_evidence import Pair
from pyphi._composition_evidence import ReadingOptions
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.provenance import _use_recorded_precision
from pyphi.serializable import Serializable
from pyphi.warnings import PyPhiWarning

from . import _composition
from . import cmp
from .distinction import Distinction
from .mice import MaximallyIrreducibleCause
from .mice import MaximallyIrreducibleCauseOrEffect
from .mice import MaximallyIrreducibleEffect
from .pandas import ToPandasMixin
from .pandas import records_to_frame
from .state_specification import SystemStateSpecification

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.scope import CESScope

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


def defaultdict_set():
    """Return a dictionary in which every missing key maps to a new empty set."""
    return defaultdict(set)


def _find_multiplicities(func, distinctions):
    """Return a mapping from purviews to multiplicities of the values of ``func``."""
    multiplicities = defaultdict_set()
    for d in distinctions:
        for direction in Direction.both():
            multiplicities[d.purview(direction)].add(func(d.mice(direction)))
    return multiplicities


def _get_mechanism(mice):
    return mice.mechanism


def _get_state(mice):
    return mice.specified_state.state


DISTINCTION_HEADERS = ("Mechanism", "φ_d", "Cause purview", "Effect purview")
DISTINCTION_HEADER_TONES = (None, None, "cause", "effect")


def distinction_table_row(d: Any) -> tuple[Any, ...]:
    """Return a distinction's row in a displayed table.

    Parameters
    ----------
    d : Distinction
        The distinction.

    Returns
    -------
    tuple
        Its mechanism, φ_d, cause purview and effect purview, with units shown
        as labels when they are known.
    """
    return (
        getattr(d, "mechanism_label", None) or str(getattr(d, "mechanism", "")),
        getattr(d, "phi", None),
        getattr(d, "cause_purview_label", None) or str(getattr(d, "cause_purview", "")),
        getattr(d, "effect_purview_label", None)
        or str(getattr(d, "effect_purview", "")),
    )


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


class Distinctions(Displayable, cmp.Orderable, Sequence, ToPandasMixin, Serializable):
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
        self.system_fingerprint = system_fingerprint
        self._config = config
        self._resolution_state = resolution_state
        self._scope = None if scope is not None and scope.is_unconstrained else scope
        # Normalize the order of the distinctions.
        self._distinctions = tuple(sorted(distinctions, key=_concept_sort_key))
        self._specifiers = None
        self._sum_phi = None
        self._by_mechanism_cache: dict[tuple[int, ...], Any] | None = None

    @property
    def config(self) -> ConfigSnapshot | None:
        """The settings used to compute these distinctions, or ``None``.

        It is ``None`` for a collection assembled by hand, or loaded from a file
        that does not record them.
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

    def _unit_labels(self) -> Any:
        """The labels of the distinctions' units, or ``None``."""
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
        from ._lookup import coerce_mechanism_key

        labels = self._unit_labels() if unit_labels is _UNSET else unit_labels
        return coerce_mechanism_key(
            mechanism,
            labels,
            container_name=container_name,
            empty_reason="it has no distinctions",
            has_items=bool(self._distinctions),
        )

    def _by_mechanism(self) -> dict[tuple[int, ...], Any]:
        if self._by_mechanism_cache is None:
            self._by_mechanism_cache = {
                tuple(d.mechanism): d for d in self._distinctions
            }
        return self._by_mechanism_cache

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
        from ._lookup import format_missing_mechanism

        labels = self._unit_labels() if unit_labels is _UNSET else unit_labels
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
            return self._by_mechanism()[mechanism]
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
            return self._by_mechanism().get(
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
        from .distinction import Distinction

        if isinstance(item, Distinction) or not isinstance(item, (str, Iterable)):
            return item in self._distinctions
        try:
            return (
                self._mechanism_indices(
                    item, unit_labels=unit_labels, container_name=container_name
                )
                in self._by_mechanism()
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

            from pyphi.scope import AxisScope
            from pyphi.scope import CESScope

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

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        num_d = len(self)
        sum_phi_d = self.sum_phi()
        table = capped_table(
            DISTINCTION_HEADERS,
            self,
            distinction_table_row,
            total=num_d,
            header_tones=DISTINCTION_HEADER_TONES,
        )
        return Description(
            title=cls,
            sections=(
                Section(rows=(Row("Distinctions", num_d), Row("Σφ_d", sum_phi_d))),
                Section(label="Distinctions", body=(table,)),
            ),
            compact=f"{cls}({num_d} distinctions, Σφ_d={format_value(sum_phi_d)})",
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

    def sum_phi(self):
        """Return Σφ_d, the sum of φ over the distinctions."""
        if self._sum_phi is None:
            self._sum_phi = math.fsum(d.phi for d in self._distinctions)
        return self._sum_phi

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
        labels = self._unit_labels()
        if labels is not None:
            return tuple(list(labels.indices2labels(m)) for m in self.mechanisms)
        # Fallback to numeric indices as strings
        return tuple(list(map(str, mechanism)) for mechanism in self.mechanisms)

    def mechanism_multiplicities(self):
        """Return the mechanisms that have each purview as their cause or effect.

        Returns
        -------
        dict[tuple[int, ...], set[tuple[int, ...]]]
            A mapping from each purview to a set of mechanisms. Causes and
            effects are counted together.
        """
        return _find_multiplicities(_get_mechanism, self)

    def state_multiplicities(self):
        """Return the states that the distinctions specify for each purview.

        Returns
        -------
        dict[tuple[int, ...], set[tuple[int, ...]]]
            A mapping from each purview to a set of states. Causes and effects
            are counted together.
        """
        return _find_multiplicities(_get_state, self)

    def resolve_congruence(
        self, system_state: SystemStateSpecification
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
            If more than 4,096 combinations of tied readings have to be compared,
            the exact search does not find the best one within its budget, and
            ``config.infrastructure.allow_greedy_composition`` is off. The
            error's ``distinctions`` attribute holds an approximate choice. With
            that setting on, the approximate choice is returned with a warning.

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
                "Pass unfiltered system.distinctions() or omit distinctions."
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
            readings, method, evidence = _choose_congruent_readings(self, system_state)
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
        return result


type _Pair = tuple[MaximallyIrreducibleCause, MaximallyIrreducibleEffect]

# Up to this many combinations of readings are compared one by one.
_JOINT_READING_BOUND = 4096


def _reading_key(mice: MaximallyIrreducibleCauseOrEffect) -> tuple:
    """Return the sort key of a cause or effect: its purview, then its state."""
    return tuple(mice.purview), repr(mice.specified_state.state)


def _congruent_pairs(
    distinction: Distinction, system_state: SystemStateSpecification
) -> list[_Pair]:
    """Return each pair of a congruent cause and a congruent effect, in order.

    If there is none, the distinction is not part of the structure.
    """
    from pyphi.resolve_ties import congruent_distinction_readings

    causes, effects = (
        sorted(
            congruent_distinction_readings(
                mice.state_ties, mice.purview_ties, system_state[direction]
            ),
            key=_reading_key,
        )
        for direction, mice in (
            (Direction.CAUSE, distinction.cause),
            (Direction.EFFECT, distinction.effect),
        )
    )
    return list(itertools.product(causes, effects))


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
    cause, effect = (
        (
            tuple(map(int, mice.purview)),
            tuple(map(int, mice.specified_state.state)),
        )
        for mice in pair
    )
    return cause, effect


def _unit_profiles(distinctions: list[Distinction]) -> list:
    """Return in what each unit of a structure takes part, without naming the units.

    Structures that differ only in the names of their units have the same profiles.
    """
    from pyphi.automorphism import _unit_structure_profiles

    units = {
        unit
        for d in distinctions
        for part in (d.mechanism, d.cause.purview, d.effect.purview)
        for unit in part
    }
    structure = SimpleNamespace(distinctions=distinctions)
    return sorted(_unit_structure_profiles(structure, tuple(units)).values())


def _choose_congruent_readings(
    distinctions: Distinctions, system_state: SystemStateSpecification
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
    Every combination whose Σφ_r equals the exact maximum up to
    ``config.numerics.precision`` counts as one of the best. :mod:`._composition`
    describes how they are found.
    """
    # A distinction with φ_d = 0 is not part of a structure either
    # (Albantakis et al. 2023, Eq. 48).
    entries = [
        (distinction, pairs)
        for distinction in filter(None, distinctions)
        if (pairs := _congruent_pairs(distinction, system_state))
    ]

    def build(pairs: Iterable[_Pair]) -> list[Distinction]:
        return [
            Distinction(d.mechanism, cause, effect)
            for (d, _), (cause, effect) in zip(entries, pairs, strict=True)
        ]

    tied = [i for i, (_, pairs) in enumerate(entries) if len(pairs) > 1]
    if not tied:
        return build(pairs[0] for _, pairs in entries), "unique", None

    # Readings with the same contribution give the same Φ whatever the other
    # readings are, so only the first of them is compared.
    groups: list[list[list[_Pair]]] = []
    rows: list[list[_composition.Reading]] = []
    for _, pairs in entries:
        by_contribution: defaultdict[_composition.Reading, list[_Pair]]
        by_contribution = defaultdict(list)
        for pair in pairs:
            by_contribution[_contribution(*pair)].append(pair)
        rows.append(list(by_contribution))
        groups.append(list(by_contribution.values()))
    combinations = math.prod(map(len, rows))

    stats, gap = None, None
    if combinations <= _JOINT_READING_BOUND:
        method = "exhaustive" if combinations > 1 else "equivalent"
        maximizers = _composition.maximizers(rows)
        choice = maximizers[0]
    else:
        stats = _composition.SearchStats()
        choice = _composition.select(rows, stats=stats)
        if choice is not None:
            method, maximizers = "exact", [choice]
        else:
            warnings.warn(
                "Exact joint resolution could not certify a choice among "
                f"{combinations} tied reading combinations. PyPhi is resolving "
                "greedily per distinction, which may not attain the Φ-maximal "
                "structure",
                PyPhiWarning,
                stacklevel=3,
            )
            method, maximizers = "greedy", []
            choice, total = _composition.one_at_a_time(rows)
            gap = stats.gap(total)

    def pairs_of(choice: Sequence[int]) -> list[_Pair]:
        return [group[j][0] for group, j in zip(groups, choice, strict=True)]

    def alternatives() -> Iterable[list[_Pair]]:
        """Yield the other combinations with the largest Φ."""
        for maximizer in maximizers:
            pairs = pairs_of(maximizer)
            if maximizer != choice:
                yield pairs
            for i in tied:
                for equivalent in groups[i][maximizer[i]][1:]:
                    yield [*pairs[:i], equivalent, *pairs[i + 1 :]]

    resolved = build(pairs_of(choice))
    # There can be very many alternatives. Look for a different structure only
    # among the first few of them.
    profiles = _unit_profiles(resolved)
    witness = next(
        (
            tuple(_reading(pairs[i]) for i in tied)
            for pairs in itertools.islice(alternatives(), 8)
            if _unit_profiles(build(pairs)) != profiles
        ),
        None,
    )
    evidence = CompositionEvidence(
        options=tuple(
            ReadingOptions(
                tuple(map(int, entries[i][0].mechanism)),
                tuple(tuple(map(_reading, group)) for group in groups[i]),
            )
            for i in tied
        ),
        selected=tuple(choice[i] for i in tied),
        maximizers=tuple(tuple(m[i] for i in tied) for m in maximizers),
        complete=method in ("equivalent", "exhaustive"),
        distinct_witness=witness,
        search_nodes=None if stats is None else stats.nodes,
        search_work=None if stats is None else stats.work,
        gap_upper_bound=gap,
    )
    return resolved, method, evidence


class UnresolvedDistinctions(Distinctions):
    """Distinctions that have not been compared with the system's specified state.

    :meth:`System.distinctions() <pyphi.system.System.distinctions>` returns one.
    It holds the distinction of every mechanism that specifies an irreducible
    cause and an irreducible effect, congruent with the system or not, so it can
    hold more distinctions than the cause-effect structure.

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
    or ``System.distinctions(congruent=True)``.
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
        self._resolution_method = resolution_method
        self.composition = composition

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
        from pyphi.conf import config
        from pyphi.exceptions import UnresolvedCompositionError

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
        - ``"greedy"``: ties were resolved one distinction at a time, so another
          combination may give a larger Φ.
        - ``None``: not recorded.

        See :doc:`/howto/tie-breaking`.
        """
        return self._resolution_method


def _null_ces(system=None) -> ResolvedDistinctions:  # noqa: ARG001 - retained for backward-compatible signature
    """Return an empty :class:`ResolvedDistinctions`."""
    return ResolvedDistinctions(())
