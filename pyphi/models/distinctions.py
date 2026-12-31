# models/distinctions.py
"""``Distinctions`` — a collection of distinctions.

In the terminology of Albantakis et al. (2023), the cause-effect structure of
any candidate system is *distinctions + relations* — that compound object is
:class:`~pyphi.models.ces.CauseEffectStructure`. This module holds just the
bag-of-distinctions side.

The collection comes in two concrete subtypes that encode whether
ties on the per-distinction specified states have been disambiguated:

- :class:`UnresolvedDistinctions` — the default form returned by raw
  computation. Per-distinction specified states may still be tied, and
  no SIA-level ``system_state`` has been used to pick among them.
- :class:`ResolvedDistinctions` — the form after
  :meth:`UnresolvedDistinctions.resolve_congruence` has filtered each
  distinction's tied states down to the ones congruent with a SIA
  ``system_state``. Functions like :func:`pyphi.relations.relations` and
  :class:`~pyphi.models.ces.CauseEffectStructure` accept only this
  subtype, so passing unresolved distinctions is a static type error.

Computed collections record their configuration. A collection filtered
for congruence also records the specified states that determined which
mechanisms it retained. Slices and filters preserve both records.

Notes
-----
For results computed under an earlier version of IIT (see
:doc:`/howto/earlier-versions`): IIT 3.0 calls distinctions *concepts* and
has no specified-state ties to resolve. Its cause-effect structure wraps
the computed collection in :class:`ResolvedDistinctions` directly.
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
    """Display-table row for a distinction: mechanism, φ_d, cause/effect purviews."""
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
    """Base class for a collection of distinctions.

    Holds the read-only operations shared by :class:`UnresolvedDistinctions`
    and :class:`ResolvedDistinctions`. Instantiable directly for the rare
    cases where the resolution status is genuinely unknown (e.g. deserializing
    a stored fixture); construct one of the marker subtypes instead so that
    passing the result to a function requiring a specific resolution status is
    checked at the type level.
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
        """Settings used to compute these distinctions, when recorded.

        Manually assembled collections and older files may lack a snapshot.
        Like scope, it has no effect on equality or hashing.
        """
        return self._config

    @property
    def resolution_state(self) -> _ResolutionState | None:
        """Specified states used to filter these distinctions for congruence.

        Each entry gives a unit index and its cause and effect state positions.
        Unfiltered collections and files without this information return None.
        """
        return self._resolution_state

    @property
    def scope(self) -> CESScope | None:
        """Mechanism and purview restrictions, or ``None`` if none are recorded.

        Scope is metadata. Equality and hashing compare the distinctions.
        """
        return self._scope

    def __len__(self):
        return len(self._distinctions)

    def __iter__(self):
        return iter(self._distinctions)

    def _unit_labels(self) -> Any:
        """The node labels carried by the distinctions, or ``None``."""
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
            node labels are available.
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
        """Return the distinction specified by ``mechanism``, or ``default``.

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
        """Narrow the mechanism axis while keeping the original purview limits."""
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
        """Return the distinctions satisfying ``predicate``.

        Preserves the runtime subtype. A proper subset records the retained
        mechanisms explicitly and keeps the original purview restrictions.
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
        return [self._distinctions]

    def _to_pandas(self):
        rows = [concept._pandas_record() for concept in self._distinctions]
        return records_to_frame(rows, columns=_DISTINCTION_COLUMNS)

    @property
    def flat(self):
        """An iterator over causes and effects (one ``MICE`` per direction
        per concept), for callers that want to operate at the MICE level
        rather than the concept level.
        """
        return chain.from_iterable([concept.cause, concept.effect] for concept in self)

    def sum_phi(self):
        if self._sum_phi is None:
            self._sum_phi = math.fsum(d.phi for d in self._distinctions)
        return self._sum_phi

    @property
    def phis(self) -> tuple[float, ...]:
        """tuple[float, ...]: The φ of each distinction, in order."""
        return tuple(distinction.phi for distinction in self)

    @property
    def mechanisms(self) -> tuple[tuple[int, ...], ...]:
        """tuple: The mechanism of each distinction, in order."""
        return tuple(distinction.mechanism for distinction in self)

    def purviews(self, direction) -> tuple:
        """Return the purview of each distinction in the given direction.

        Parameters
        ----------
        direction : Direction or Iterable[Direction]
            The direction, or several directions, whose purviews to collect.

        Returns
        -------
        tuple
            The purviews in distinction order; for several directions, all
            purviews of the first direction, then all of the next.
        """
        directions = direction if isinstance(direction, Iterable) else (direction,)
        return tuple(distinction.purview(d) for d in directions for distinction in self)

    @property
    def labeled_mechanisms(self):
        """The labeled mechanism of each concept."""
        labels = self._unit_labels()
        if labels is not None:
            return tuple(list(labels.indices2labels(m)) for m in self.mechanisms)
        # Fallback to numeric indices as strings
        return tuple(list(map(str, mechanism)) for mechanism in self.mechanisms)

    def purview_inclusion_of_intersection(self, min_order, max_order):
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
        """Return a mapping:

        {order: {frozenset[Unit]: {distinctions whose cause/effect purview
                                   union includes those Units}}}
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
        return _find_multiplicities(_get_mechanism, self)

    def state_multiplicities(self):
        return _find_multiplicities(_get_state, self)

    def resolve_congruence(
        self, system_state: SystemStateSpecification
    ) -> ResolvedDistinctions:
        """Resolve each distinction's tied readings against ``system_state``,
        per the Albantakis et al. 2023 S1 Text.

        Congruence with the system's specified cause-effect state is a
        requirement: non-congruent readings are dropped, and a distinction
        with no congruent reading in either direction is excluded from the
        structure. Ties among congruent readings are resolved jointly
        across distinctions by the Composition appeal — selecting the
        combination of readings that maximizes the structure integrated
        information Φ (Σφ_d is invariant across readings, so the
        comparison is over the analytical Σφ_r) — with residual Φ-ties
        closed by the Determinism convention (lexicographic purviews and
        states). Readings with identical contributions to every relation
        sum share one representative. Beyond :data:`_JOINT_READING_BOUND`
        distinct combinations, a bounded exact search attempts to certify
        the same choice. If it cannot, a greedy pass approximates the
        maximum. By default :class:`~pyphi.exceptions.UnresolvedCompositionError`
        carries that feasible representative. With ``allow_greedy_composition``
        enabled it is returned with a warning and marked uncertified.

        Returns a :class:`ResolvedDistinctions`. Filtering can remove entire
        mechanisms. A different specified state therefore requires the
        original unfiltered collection. Ties are resolved at the collection's
        recorded precision when available.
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
    """Deterministic lexicographic key for a reading (Determinism convention)."""
    spec = getattr(reading, "specified_state", None)
    state = getattr(spec, "state", None) if spec is not None else None
    return (tuple(reading.purview), repr(state))


def _pair_key(pair: tuple) -> tuple:
    """Determinism key for a congruent cause and effect."""
    cause, effect = pair
    return (_reading_key(cause), _reading_key(effect))


def _congruent_reading_options(
    distinction: Any, system_state: SystemStateSpecification
) -> tuple[list, list] | None:
    """The distinction's congruent readings per direction, in canonical order.

    Returns ``None`` when either direction has no congruent reading (the
    distinction is excluded from the structure).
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
    """Precompute ``(union_atoms, density, self_phi)`` per distinction reading."""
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
    """Select each distinction's reading by the Composition appeal.

    Ties in φ_d (and thus in the cause-effect state of a distinction) "may
    be resolved at the level of the cause-effect structure, by selecting
    the [reading] that maximizes the system's structure integrated
    information Φ" (Albantakis et al. 2023 S1 Text). A reading's relation
    support depends on the other distinctions' readings, so the
    maximization is joint: over the product of the multi-reading
    distinctions' congruent (cause, effect) pairs, scored by the
    analytical Σφ_r of the resulting structure (Σφ_d is invariant across
    readings). Residual Φ-ties resolve by the Determinism convention.

    Parameters
    ----------
    distinctions : Sequence
        The distinctions whose readings are to be resolved.
    system_state : SystemStateSpecification
        The system's specified cause and effect states, against which
        congruence is judged.

    Returns
    -------
    list
        One distinction per input distinction that has a congruent reading
        in both directions, in the order of ``distinctions``.
    str
        The resolution method retained on the output collection.

    Notes
    -----
    The selection does not depend on the order in which ``distinctions``
    is listed. Candidates are formed, scored and keyed with the
    distinctions sorted by mechanism (by size, then lexicographically), so
    the same joint reading always has the same score and the same
    lexicographic key. The tied family is every joint reading whose score
    is within ``config.numerics.precision`` of the exact maximum
    (:func:`pyphi.resolve_ties._tied_with_extremum`), and the winner is the
    member with the smallest key. Anchoring the family on the exact maximum
    guarantees that the selected structure's Σφ_r is within tolerance of
    the maximum, which a family anchored on the first score encountered
    does not.

    Above :data:`_JOINT_READING_BOUND` joint readings, dominance and
    branch and bound can establish the same maximum and canonical winner
    without enumeration. If the search cannot certify both, a single
    greedy pass applies the same rule to each distinction in turn. Its
    result is canonical but need not attain the maximum.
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
    """Distinctions whose per-distinction tied states have not been disambiguated.

    Returned by raw computation paths that don't carry a SIA
    ``system_state``. Cannot be passed to functions that require a
    canonical specified state per distinction (relations,
    CauseEffectStructure construction); call :meth:`resolve_congruence`
    first.
    """


class ResolvedDistinctions(Distinctions):
    """Distinctions whose tied states have been disambiguated.

    Either constructed directly when no resolution is needed (IIT 3.0,
    where there are no tied states), or returned by
    :meth:`Distinctions.resolve_congruence` after the SIA determines a
    system-level ``system_state``. Required for
    :func:`pyphi.relations.relations` and the ``distinctions`` field of
    :class:`~pyphi.models.ces.CauseEffectStructure`.

    ``resolution_method`` records whether the readings were unique,
    equivalent in every relation score, searched exhaustively, certified
    by the bounded exact search, or selected greedily. Direct construction
    and older files default to ``None``.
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
        """Require a certified choice for selection or strict reporting."""
        from pyphi.conf import config
        from pyphi.exceptions import UnresolvedCompositionError

        if self.resolution_method == "greedy" and (
            selection or not config.infrastructure.allow_greedy_composition
        ):
            raise UnresolvedCompositionError(self, selection=selection)

    @property
    def resolution_method(self) -> str | None:
        """One of unique, equivalent, exhaustive, exact, greedy, or None if unknown."""
        return self._resolution_method


def _null_ces(system=None) -> ResolvedDistinctions:  # noqa: ARG001 - retained for backward-compatible signature
    """Return an empty CES.

    The empty case is vacuously resolved — there are no tied states to
    disambiguate — so the return type is :class:`ResolvedDistinctions`,
    suitable for any downstream function that requires resolved input.
    """
    return ResolvedDistinctions(())
