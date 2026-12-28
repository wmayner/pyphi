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

import bisect
import math
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Sequence
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

import numpy as np

from pyphi import utils
from pyphi._composition_evidence import CompositionEvidence
from pyphi.conf import fallback
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.provenance import _use_recorded_precision
from pyphi.serializable import Serializable

from . import cmp
from .pandas import ToPandasMixin
from .pandas import records_to_frame
from .state_specification import SystemStateSpecification

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.scope import CESScope

    from ._composition import SearchStats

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


def _purview_inclusion(distinction_attr, distinctions, min_order, max_order):
    purview_inclusion_by_order = defaultdict(defaultdict_set)
    for distinction in distinctions:
        for subset in map(
            frozenset,
            utils.powerset(
                getattr(distinction, distinction_attr),
                nonempty=True,
                min_size=min_order,
                max_size=max_order,
            ),
        ):
            purview_inclusion_by_order[len(subset)][subset].add(distinction)
    return purview_inclusion_by_order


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
        self._purview_inclusion_by_order = defaultdict(defaultdict_set)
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
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "concepts":
            message += (
                ". PyPhi 2.0 removed it: the object is itself a sequence of "
                "distinctions, so iterate or index it directly"
            )
        raise AttributeError(message)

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

    def purview_inclusion_of_intersection(self, min_order, max_order):
        """Return the distinctions whose cause and effect both contain each set of units.

        A unit counts only if the cause and the effect specify the same state
        for it.

        Parameters
        ----------
        min_order : int
            The smallest number of units in a set.
        max_order : int
            The largest number of units in a set.

        Returns
        -------
        dict[int, dict[frozenset[UnitState], set[Distinction]]]
            For each number of units, a mapping from each set of that size to the
            distinctions that contain it.
        """
        return _purview_inclusion(
            "purview_intersection",
            distinctions=self,
            min_order=min_order,
            max_order=max_order,
        )

    def _purview_inclusion_of_union(self, min_order, max_order):
        return _purview_inclusion(
            "purview_union", distinctions=self, min_order=min_order, max_order=max_order
        )

    def purview_inclusion(self, max_order=None):
        """Yield each set of units in a cause or effect, with its distinctions.

        A set belongs to a distinction when each of its units, in the given
        state, is in the distinction's cause or its effect.

        Parameters
        ----------
        max_order : int, optional
            The largest number of units in a set. By default there is no limit,
            and the number of sets grows exponentially with purview size.

        Yields
        ------
        tuple[frozenset[UnitState], set[Distinction]]
            The set of units with their states, and the distinctions it belongs
            to.
        """
        if max_order is None or max_order not in self._purview_inclusion_by_order:
            self._purview_inclusion_by_order.update(
                # NOTE: We use the union of the cause/effect purviews
                self._purview_inclusion_of_union(
                    min_order=max(self._purview_inclusion_by_order, default=0) + 1,
                    max_order=max_order,
                )
            )
        max_order = fallback(max_order, float("inf"))
        for order, mapping in self._purview_inclusion_by_order.items():
            if order <= max_order:
                yield from mapping.items()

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
        distinction is kept when it has both a congruent cause and a congruent
        effect.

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
            records: list[CompositionEvidence] = []
            readings, method = _choose_congruent_readings(
                list(self), system_state, records=records
            )
        result = ResolvedDistinctions(
            readings,
            resolution_method=method,
            composition=records[0] if records else None,
            scope=self.scope,
            config=self.config,
            system_fingerprint=self.system_fingerprint,
            resolution_state=state,
        )
        if method == "greedy":
            result.check_composition()
        return result


# Limit exhaustive enumeration of distinct contributions to the joint score.
# A symmetric system can have many readings with the same contribution.
_JOINT_READING_BOUND = 4096


def _reading_key(reading: Any) -> tuple:
    """Return the sort key of a cause or effect: its purview, then its state."""
    spec = getattr(reading, "specified_state", None)
    state = getattr(spec, "state", None) if spec is not None else None
    return (tuple(reading.purview), repr(state))


def _pair_key(pair: tuple) -> tuple:
    """Return the sort key of a cause and effect pair: the cause's, then the effect's."""
    cause, effect = pair
    return (_reading_key(cause), _reading_key(effect))


def _congruent_reading_options(
    distinction: Any, system_state: SystemStateSpecification
) -> tuple[list, list] | None:
    """Return the distinction's congruent causes and congruent effects, in order.

    Returns ``None`` when it has no congruent cause or no congruent effect, in
    which case the distinction is not part of the structure.
    """
    from pyphi.resolve_ties import congruent_distinction_readings

    options = {}
    for direction in Direction.both():
        mice = distinction.mice(direction)
        if mice is None:
            return None
        readings = congruent_distinction_readings(
            mice.state_ties, mice.purview_ties, system_state[direction]
        )
        if not readings:
            return None
        options[direction] = sorted(readings, key=_reading_key)
    return options[Direction.CAUSE], options[Direction.EFFECT]


def _build_reading_stats(
    entries: Sequence[tuple[Any, list[tuple[Any, Any]]]],
) -> list[list[tuple[frozenset[Any], float, float]]]:
    """Return what each reading of each distinction contributes to Σφ_r.

    A contribution is the set of units in the cause or effect, φ_d divided by
    their number, and the φ of the relation of the distinction with itself.
    """
    result: list[list[tuple[frozenset[Any], float, float]]] = []
    for _, pairs in entries:
        stats_for_entry: list[tuple[frozenset[Any], float, float]] = []
        for cause, effect in pairs:
            cause_units = frozenset(cause.purview_units)
            effect_units = frozenset(effect.purview_units)
            union = cause_units | effect_units
            if union:
                # numerics: exact — definition φ_d = min(φ_c, φ_e).
                phi_d = float(min(cause.phi, effect.phi))
                density = phi_d / len(union)
                overlap_len = len(cause_units & effect_units)
                self_phi = float(overlap_len * density) if overlap_len else 0.0
            else:
                density = 0.0
                self_phi = 0.0
            stats_for_entry.append((union, density, self_phi))
        result.append(stats_for_entry)
    return result


def _merge_equivalent_readings(
    entries: list[tuple[Any, list[tuple[Any, Any]]]],
    reading_stats: list[list[tuple[frozenset[Any], float, float]]],
    variable: Sequence[int],
) -> list[int]:
    """Keep canonical representatives in place and return the variable indices."""
    # Every cross-relation term depends only on atom membership and
    # density. The remaining term is the self-relation. Equal triples
    # therefore give equal scores in every context. Pairs are sorted by
    # the determinism key, so keep the first member of each exact class.
    # A tolerance comparison here would be unsafe across many relations.
    for i in variable:
        distinct: dict[tuple[frozenset[Any], float, float], int] = {}
        for pos, stats in enumerate(reading_stats[i]):
            distinct.setdefault(stats, pos)
        if len(distinct) < len(reading_stats[i]):
            d, pairs = entries[i]
            entries[i] = (d, [pairs[pos] for pos in distinct.values()])
            reading_stats[i] = list(distinct)
    return [i for i in variable if len(entries[i][1]) > 1]


def _atom_scaled(densities: Sequence[float]) -> tuple[float, int]:
    """Return ``(mantissa, exponent)`` for one atom's subset-minimum sum."""
    if len(densities) < 2:
        return (0.0, 0)
    from pyphi import combinatorics

    atom_sum = combinatorics.ScaledSum()
    combinatorics.accumulate_minimum_among_subsets(atom_sum, densities)
    return atom_sum.result()


def _combine_scaled(
    atom_terms: Iterable[tuple[float, int]], self_phi_sum: float
) -> tuple[float, int]:
    """Combine per-atom ``(mantissa, exponent)`` terms and self-relation φ."""
    from pyphi import combinatorics

    total = combinatorics.ScaledSum()
    mantissas: list[float] = []
    exponents: list[int] = []
    for mantissa, exponent in atom_terms:
        if mantissa != 0.0:
            mantissas.append(mantissa)
            exponents.append(exponent)
    if mantissas:
        total.add(mantissas, shifts=exponents)
    if self_phi_sum > 0.0:
        total.add([self_phi_sum])
    return total.result()


def _resolve_greedy_incremental(
    entries: Sequence[tuple[Any, list[tuple[Any, Any]]]],
    reading_stats: Sequence[Sequence[tuple[frozenset[Any], float, float]]],
    canonical: Sequence[int],
    variable: Sequence[int],
) -> list[int]:
    """Pick indices greedily using incremental atom sums."""
    import math

    from pyphi.resolve_ties import _tied_with_extremum

    choice_indices = [0] * len(entries)
    atom_densities: defaultdict[Any, list[float]] = defaultdict(list)
    self_phis = [0.0] * len(entries)
    for idx in canonical:
        union, density, self_phi = reading_stats[idx][0]
        for atom in union:
            bisect.insort(atom_densities[atom], density)
        self_phis[idx] = self_phi
    atom_scaled: dict[Any, tuple[float, int]] = {
        atom: _atom_scaled(densities) for atom, densities in atom_densities.items()
    }
    for i in variable:
        pairs = entries[i][1]
        old_union, old_density, _ = reading_stats[i][choice_indices[i]]
        for atom in old_union:
            densities = atom_densities[atom]
            densities.pop(bisect.bisect_left(densities, old_density))
            atom_scaled[atom] = _atom_scaled(densities)
        self_phis[i] = 0.0
        base_self_phi = math.fsum(self_phis)

        scaled_values = []
        for r_idx in range(len(pairs)):
            u_r, d_r, sp_r = reading_stats[i][r_idx]
            overrides: dict[Any, tuple[float, int]] = {}
            for atom in u_r:
                base = atom_densities.get(atom)
                if base:
                    trial = list(base)
                    bisect.insort(trial, d_r)
                    overrides[atom] = _atom_scaled(trial)
                else:
                    overrides[atom] = (0.0, 0)
            terms = [overrides.get(atom, scaled) for atom, scaled in atom_scaled.items()]
            scaled_values.append(_combine_scaled(terms, base_self_phi + sp_r))
        from pyphi.combinatorics import comparable_scores

        values = comparable_scores(scaled_values)
        # numerics: tolerant — selection among readings.
        tied_indices = _tied_with_extremum(list(range(len(pairs))), values, max(values))
        win_idx = min(
            tied_indices,
            key=lambda r_idx: (
                _reading_key(pairs[r_idx][0]),
                _reading_key(pairs[r_idx][1]),
            ),
        )
        choice_indices[i] = win_idx
        win_union, win_density, win_sp = reading_stats[i][win_idx]
        for atom in win_union:
            densities = atom_densities[atom]
            bisect.insort(densities, win_density)
            atom_scaled[atom] = _atom_scaled(densities)
        self_phis[i] = win_sp
    return choice_indices


def _try_exact_joint(
    entries: Sequence[tuple[Any, list[tuple[Any, Any]]]],
    reading_stats: list[list[tuple[frozenset[Any], float, float]]],
    canonical: Sequence[int],
    variable: Sequence[int],
    stats: SearchStats,
) -> list | None:
    """Search standard readings in canonical order and restore input order."""
    import itertools

    from . import _composition

    # Prefix search works in index order. Require that this agrees
    # strictly with the exhaustive tie key after merging representatives.
    if not all(
        _pair_key(a) < _pair_key(b)
        for i in variable
        for a, b in itertools.pairwise(entries[i][1])
    ):
        return None
    selected = _composition.select([reading_stats[i] for i in canonical], stats=stats)
    if selected is None:
        return None
    indices = dict(zip(canonical, selected, strict=True))
    return [pairs[indices[i]] for i, (_, pairs) in enumerate(entries)]


def _resolve_congruence_jointly(
    distinctions: Sequence, system_state: SystemStateSpecification
) -> list:
    """Return the chosen readings in input order."""
    return _choose_congruent_readings(distinctions, system_state)[0]


def _owned_reading(reading, source):
    from .mice import MaximallyIrreducibleCauseOrEffect

    if isinstance(reading, MaximallyIrreducibleCauseOrEffect):
        return reading._owned_copy(source.purview_margin)
    return reading


def _reading_groups(entries, variable, reading_stats):
    # Keep score classes separate from structural identity. Retain the
    # original pairs only for variable rows, before the optimizer merges them.
    original = {}
    for i in variable:
        grouped = {}
        for j, pair in enumerate(entries[i][1]):
            key = reading_stats[i][j] if reading_stats else j
            grouped.setdefault(key, []).append(pair)
        original[i] = tuple(grouped.values())
    return original


def _composition_record(
    entries, original, variable, selected, method, maxima, resolved, build, stats, gap
):
    """Describe joint alternatives without expanding their Cartesian product."""
    from itertools import chain

    from pyphi._composition_evidence import ReadingOptions
    from pyphi.automorphism import _unit_structure_profiles

    def reading(mice):
        state = getattr(getattr(mice, "specified_state", None), "state", None)
        return tuple(map(int, mice.purview)), None if state is None else tuple(
            map(int, state)
        )

    def identity(pair):
        return reading(pair[0]), reading(pair[1])

    options = tuple(
        ReadingOptions(
            tuple(map(int, entries[i][0].mechanism)),
            tuple(tuple(map(identity, group)) for group in groups),
        )
        for i, groups in original.items()
    )
    choice = tuple(
        next(j for j, group in enumerate(groups) if group[0] is selected[i])
        for i, groups in original.items()
    )
    if maxima is None:
        winners = () if method == "greedy" else (choice,)
    else:
        position = dict(zip(variable, range(len(variable)), strict=True))
        winners = tuple(
            tuple(combo[position[i]] if i in position else 0 for i in original)
            for combo in maxima
        )

    def alternatives():
        for winner in winners:
            pairs = list(selected)
            for i, j in zip(original, winner, strict=True):
                pairs[i] = original[i][j][0]
            if choice != winner:
                yield pairs
            for i, j in zip(original, winner, strict=True):
                for peer in original[i][j][1:]:
                    yield [*pairs[:i], peer, *pairs[i + 1 :]]

    # A necessary invariant for isomorphism supplies cheap, conclusive
    # witnesses. Bound this diagnostic independently of the score search.
    from itertools import islice
    from types import SimpleNamespace

    def profile(items):
        units = tuple(
            sorted(
                set(
                    chain.from_iterable(
                        (*d.mechanism, *d.cause.purview, *d.effect.purview)
                        for d in items
                    )
                )
            )
        )
        return sorted(
            _unit_structure_profiles(SimpleNamespace(distinctions=items), units).values()
        )

    witness = None
    from .distinction import Distinction

    if resolved and isinstance(resolved[0], Distinction):
        reference = None
        for pairs in islice(alternatives(), 8):
            if reference is None:
                reference = profile(resolved)
            if profile(build(pairs)) != reference:
                witness = tuple(identity(pairs[i]) for i in original)
                break
    return CompositionEvidence(
        options,
        choice,
        winners,
        method in ("equivalent", "exhaustive"),
        witness,
        search_nodes=None if stats is None else stats.nodes,
        search_work=None if stats is None else stats.work,
        gap_upper_bound=gap,
    )


def _congruent_entries(distinctions, system_state):
    """Collect eligible pairs, excluding mechanisms lacking either direction."""
    entries = []
    for distinction in distinctions:
        options = _congruent_reading_options(distinction, system_state)
        if options is None:
            continue  # no congruent reading: excluded from the structure
        causes, effects = options
        entries.append((distinction, [(c, e) for c in causes for e in effects]))

    return entries


def _choose_congruent_readings(
    distinctions: Sequence,
    system_state: SystemStateSpecification,
    *,
    records: list[CompositionEvidence] | None = None,
) -> tuple[list, str]:
    """Choose one congruent cause and one congruent effect for each distinction.

    A tie in φ_d "may be resolved at the level of the cause-effect structure,
    by selecting the [cause or effect] that maximizes the system's structure
    integrated information Φ" (Albantakis et al. 2023, S1 Text). The relations
    of a distinction depend on the readings of the others, so the choice is
    made over all combinations of tied readings at once. Combinations are
    compared by the Σφ_r of the resulting structure, since Σφ_d is the same for
    all of them. If several give the largest value, the first in order of
    purview and state is taken.

    Parameters
    ----------
    distinctions : Sequence
        The distinctions whose readings are to be resolved.
    system_state : SystemStateSpecification
        The system's specified cause and effect states, against which
        congruence is judged.
    records : list[CompositionEvidence], optional
        A list to which a record of the alternatives is appended.

    Returns
    -------
    list
        One distinction per input distinction that has a congruent reading
        in both directions, in the order of ``distinctions``.
    str
        How the choice was made; see
        :attr:`ResolvedDistinctions.resolution_method`.

    Notes
    -----
    The selection does not depend on the order in which ``distinctions``
    is listed. Candidates are formed, scored and compared with the
    distinctions sorted by mechanism (by size, then lexicographically), so
    the same combination always has the same score and the same sort key. The
    tied combinations are those whose score is within
    ``config.numerics.precision`` of the exact maximum
    (:func:`pyphi.resolve_ties._tied_with_extremum`). Comparing with the exact
    maximum guarantees that the Σφ_r of the selected structure is within
    tolerance of it, which comparing with the first score encountered would
    not.

    With more than :data:`_JOINT_READING_BOUND` combinations, a branch and
    bound search can find the same maximum and the same choice without scoring
    them all. If its work budget runs out, a single pass resolves one
    distinction at a time by the same rule. That result does not depend on the
    order of the input either, but it need not attain the maximum.
    """
    import itertools
    import math
    import warnings

    entries = _congruent_entries(distinctions, system_state)

    def build(choice_list: list, order: Sequence[int] | None = None) -> list:
        indices = range(len(entries)) if order is None else order
        return [
            type(entries[i][0])(
                mechanism=entries[i][0].mechanism,
                cause=_owned_reading(choice_list[i][0], entries[i][0].cause),
                effect=_owned_reading(choice_list[i][1], entries[i][0].effect),
            )
            for i in indices
        ]

    choices = [pairs[0] for _, pairs in entries]

    # The canonical order of the distinctions: by mechanism size, then
    # lexicographically (position breaks a tie between equal mechanisms).
    def mechanism_key(i: int) -> tuple:
        mechanism = tuple(entries[i][0].mechanism)
        return (len(mechanism), mechanism, i)

    canonical = sorted(range(len(entries)), key=mechanism_key)
    variable = [i for i in canonical if len(entries[i][1]) > 1]
    if not variable:
        return build(choices), "unique"

    from pyphi import combinatorics
    from pyphi.relations import AnalyticalRelations
    from pyphi.resolve_ties import _tied_with_extremum

    # When using the standard AnalyticalRelations over unique-mechanism
    # distinctions with standard RIA readings (always true for
    # all_distinctions), score candidate readings directly over per-atom
    # densities using the exact same ScaledSum accumulation as
    # AnalyticalRelations.sum_phi() — avoiding rebuilding Distinction and
    # AnalyticalRelations objects (and hashing RIA pairs) on every candidate.
    use_direct = (
        AnalyticalRelations.__module__ == "pyphi.relations"
        and AnalyticalRelations.__name__ == "AnalyticalRelations"
        and len({tuple(d.mechanism) for d, _ in entries}) == len(entries)
        and all(
            hasattr(c, "purview_units")
            and hasattr(e, "purview_units")
            and hasattr(c, "phi")
            and hasattr(e, "phi")
            for _, pairs in entries
            for c, e in pairs
        )
    )
    reading_stats = _build_reading_stats(entries) if use_direct else []
    original = (
        _reading_groups(entries, variable, reading_stats) if records is not None else {}
    )

    def finish(selected, method, maxima=None, *, stats=None, gap=None):
        resolved = build(selected)
        if records is not None:
            records.append(
                _composition_record(
                    entries,
                    original,
                    variable,
                    selected,
                    method,
                    maxima,
                    resolved,
                    build,
                    stats,
                    gap,
                )
            )
        return resolved, method

    if use_direct:
        variable = _merge_equivalent_readings(entries, reading_stats, variable)
        if not variable:
            return finish(choices, "equivalent")

    def score_indices(choice_indices: Sequence[int]) -> combinatorics.Score:
        if use_direct:
            by_atom: defaultdict[Any, list[float]] = defaultdict(list)
            self_phis: list[float] = []
            for idx in canonical:
                union, density, self_phi = reading_stats[idx][choice_indices[idx]]
                for atom in union:
                    by_atom[atom].append(density)
                if self_phi > 0.0:
                    self_phis.append(self_phi)
            total = combinatorics.ScaledSum()
            for densities in by_atom.values():
                combinatorics.accumulate_minimum_among_subsets(total, densities)
            total.add(self_phis)
            return total.result()
        choice_pairs = [entries[k][1][choice_indices[k]] for k in range(len(entries))]
        resolved = ResolvedDistinctions(build(choice_pairs, canonical))
        return float(AnalyticalRelations(resolved).sum_phi())

    choice_indices = [0] * len(entries)
    n_combos = math.prod(len(entries[i][1]) for i in variable)
    if n_combos > _JOINT_READING_BOUND:
        from pyphi.warnings import PyPhiWarning

        from ._composition import SearchStats

        stats = SearchStats() if use_direct else None
        if stats is not None:
            selected = _try_exact_joint(
                entries, reading_stats, canonical, variable, stats
            )
            if selected is not None:
                return finish(selected, "exact", stats=stats)

        warnings.warn(
            "Exact joint resolution could not certify a choice among "
            f"{n_combos} tied reading combinations. PyPhi is resolving greedily "
            "per distinction, which may not attain the Φ-maximal structure",
            PyPhiWarning,
            stacklevel=4,
        )
        if stats is not None:
            greedy = _resolve_greedy_incremental(
                entries, reading_stats, canonical, variable
            )
            gap = None
            if records is not None and stats.upper is not None:
                # The incremental greedy scores round individual atoms first.
                # Evaluate the reported choice once with the analytical sum.
                score = score_indices(greedy)
                assert isinstance(score, tuple)
                gap = stats.gap(combinatorics.scaled_to_float(*score))
            return finish(
                [pairs[j] for (_, pairs), j in zip(entries, greedy, strict=True)],
                "greedy",
                stats=stats,
                gap=gap,
            )
        for i in variable:
            pairs = entries[i][1]
            values = []
            for r_idx in range(len(pairs)):
                candidate_indices = list(choice_indices)
                candidate_indices[i] = r_idx
                values.append(score_indices(candidate_indices))
            values = combinatorics.comparable_scores(values)
            # numerics: tolerant — selection among readings.
            tied_indices = _tied_with_extremum(
                list(range(len(pairs))), values, max(values)
            )
            win_idx = min(tied_indices, key=lambda r_idx: _pair_key(pairs[r_idx]))
            choice_indices[i] = win_idx
            choices[i] = pairs[win_idx]
        return finish(choices, "greedy")

    def combo_key(combo: tuple[int, ...]) -> tuple:
        return tuple(
            _pair_key(entries[i][1][r_idx])
            for i, r_idx in zip(variable, combo, strict=True)
        )

    from pyphi import _work

    _work.charge("Composition work units", n_combos * len(entries))
    combos = list(itertools.product(*(range(len(entries[i][1])) for i in variable)))
    scores = []
    for combo in combos:
        candidate_indices = list(choice_indices)
        for i, r_idx in zip(variable, combo, strict=True):
            candidate_indices[i] = r_idx
        scores.append(score_indices(candidate_indices))
    # numerics: tolerant — Φ-tier membership is a selection.
    scores = combinatorics.comparable_scores(scores)
    tied = _tied_with_extremum(combos, scores, max(scores))
    winner = min(tied, key=combo_key)
    for i, r_idx in zip(variable, winner, strict=True):
        choices[i] = entries[i][1][r_idx]
    return finish(choices, "exhaustive", tied)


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
