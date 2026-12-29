"""Comparison of substrates and cause-effect structures up to the order of units.

Two substrates are isomorphic if reordering the units of one gives the other,
with the same connectivity, transition probabilities and numbers of states. An
automorphism of a substrate is an order of its units that leaves all three
unchanged. Units with the same connections but different mechanisms are therefore
never exchanged.

- :func:`are_substrates_isomorphic` and :func:`are_structures_isomorphic` compare
  two substrates or two cause-effect structures.
- :func:`substrate_automorphisms` lists a substrate's symmetries.
- :func:`substrate_canonical_form` and :func:`canonical_state` give one
  representative for all isomorphic substrates, and for all equivalent states.

An order of the units is written as a tuple ``perm``. Unit ``i`` in the new order is
unit ``perm[i]`` in the old one.

Notes
-----
A substrate's transition probabilities are sorted, and neighbors that differ by at
most 10⁻ᵖ count as equal, where p is ``config.numerics.precision``. Otherwise the
comparison is exact. The units are divided into classes by color refinement (the
one-dimensional Weisfeiler-Leman algorithm for directed graphs), starting from each
unit's connections and transition probabilities. Then one unit after another gets a
class of its own. If many units are interchangeable, the number of automorphisms can
grow as the factorial of their number. Only :func:`substrate_automorphisms` lists them
all. The other functions need just a few, from which all others follow.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import numpy as np

from pyphi import _symmetry
from pyphi import cache as caches
from pyphi import numerics
from pyphi._symmetry import CanonicalOrder
from pyphi._symmetry import RankedTPM
from pyphi._symmetry import UnitGraph
from pyphi._symmetry import canonical_order
from pyphi._symmetry import orbit
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.substrate import Substrate

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.system import System

# A candidate (cause state, effect state) pair. ``None`` marks a direction
# that was not evaluated.
type _StatePair = tuple[tuple[int, ...] | None, tuple[int, ...] | None]

MAX_EQUIVALENT = 1 << 16
"""How many equivalent partitions are compared to find the first of them."""

_ORDERS = caches.ObjectCache("automorphism.orders")


def _ranked(tpm: FactoredTPM, precision: int) -> RankedTPM:
    """Return the transition probabilities, as equal if they differ by rounding only."""
    return RankedTPM.of(tpm, absolute=numerics.tolerance(precision))


def _reordered(state: tuple[int, ...], order: Sequence[int]) -> tuple[int, ...]:
    """Return the states of the units in another order."""
    return tuple([state[unit] for unit in order])


# ---- substrates ----


def substrate_automorphisms(
    substrate: Substrate,
) -> tuple[tuple[int, ...], ...]:
    """Return every order of a substrate's units that leaves the substrate unchanged.

    Parameters
    ----------
    substrate : Substrate
        The substrate.

    Returns
    -------
    tuple of tuple of int
        The automorphisms. In each, unit ``i`` takes the place of unit ``perm[i]``.
        The original order ``(0, 1, ..., n - 1)`` is always one of them.

    Examples
    --------
    Two units that copy each other can be exchanged:

    >>> import pyphi
    >>> copies = pyphi.Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> substrate_automorphisms(copies)
    ((0, 1), (1, 0))
    """
    graph = UnitGraph([_ranked(substrate.tpm, config.numerics.precision)], substrate.cm)
    found = _symmetry.generators(graph, substrate.tpm.alphabet_sizes)
    return tuple(sorted(orbit(substrate.unit_indices, found, _reordered)))


class _CanonicalForm(NamedTuple):
    """A canonical order of a substrate's units, and what the substrate is in it.

    The probabilities are not part of the ``key``, because they can be compared only
    within a tolerance. It holds their ranks.
    """

    key: tuple[Any, ...]
    probabilities: NDArray[np.float64]
    order: tuple[int, ...]
    automorphisms: tuple[tuple[int, ...], ...]


# Bounded: entries pin Substrates (and their TPM arrays) for the cache's
# lifetime, so an unbounded cache grows without limit across long sweeps.
# Keyed on ``precision`` too: the canonical form depends on it, so a value
# cached under one configured precision must not be served back after the
# precision changes.
@caches.cache(maxsize=64)
def _canonical(substrate: Substrate, precision: int) -> _CanonicalForm:
    """Return the canonical form of a substrate."""
    ranked = _ranked(substrate.tpm, precision)
    graph = UnitGraph([ranked], substrate.cm)
    sizes = substrate.tpm.alphabet_sizes
    order, automorphisms = canonical_order(graph, sizes)
    key = _reordered(sizes, order), *graph.key(order)
    return _CanonicalForm(key, ranked.probabilities, order, automorphisms)


def substrate_canonical_form(
    substrate: Substrate,
) -> tuple[Substrate, tuple[int, ...]]:
    """Return the substrate with its units in a canonical order, and that order.

    All substrates that differ only in the order of their units have the same
    canonical form.

    Parameters
    ----------
    substrate : Substrate
        The substrate.

    Returns
    -------
    canonical : Substrate
        The reordered substrate. Each unit keeps its label.
    perm : tuple of int
        The order. Unit ``i`` of ``canonical`` is unit ``perm[i]`` of ``substrate``.
    """
    order = _canonical(substrate, config.numerics.precision).order
    return Substrate(substrate.tpm.permute_units(order)), order


def are_substrates_isomorphic(s1: Substrate, s2: Substrate) -> bool:
    """Return whether two substrates differ only in the order of their units.

    Parameters
    ----------
    s1, s2 : Substrate
        The substrates to compare. Their unit labels are ignored.

    Returns
    -------
    bool
        True if some order of the units of ``s1`` gives the connectivity, transition
        probabilities and numbers of states of ``s2``.

    Examples
    --------
    In both substrates one unit copies the other, which negates it:

    >>> import pyphi
    >>> s1 = pyphi.Substrate([[0, 1], [0, 0], [1, 1], [1, 0]])
    >>> s2 = pyphi.Substrate([[1, 0], [1, 1], [0, 0], [0, 1]])
    >>> are_substrates_isomorphic(s1, s2)
    True
    """
    if sorted(s1.tpm.alphabet_sizes) != sorted(s2.tpm.alphabet_sizes):
        return False
    precision = config.numerics.precision
    first, second = (_canonical(substrate, precision) for substrate in (s1, s2))
    return first.key == second.key and _all_close(
        first.probabilities, second.probabilities
    )


def canonical_state(substrate: Substrate, state: tuple[int, ...]) -> tuple[int, ...]:
    """Return a representative of all states that are equivalent to a given state.

    Two states of a substrate are equivalent if one of its automorphisms turns one into
    the other. States of two isomorphic substrates are equivalent if some reordering
    turns one substrate and its state into the other.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple of int
        The state of each unit.

    Returns
    -------
    tuple of int
        The same state for all equivalent states: the lexicographically smallest
        one, in the unit order of :func:`substrate_canonical_form`.

    Examples
    --------
    >>> import pyphi
    >>> copies = pyphi.Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> canonical_state(copies, (1, 0)) == canonical_state(copies, (0, 1))
    True
    """
    form = _canonical(substrate, config.numerics.precision)
    equivalent = orbit(tuple(state), form.automorphisms, _reordered)
    return min(_reordered(each, form.order) for each in equivalent)


# ---- systems ----


def _roles(system: System, *states: Sequence[int]) -> list[tuple[int, ...]]:
    """Return for each unit what an automorphism has to keep.

    This is its number of states, its current state, and its place in each of
    ``states``.
    """
    sizes = system.proper_effect_marginal.alphabet_sizes
    return list(zip(sizes, system.proper_state, *states, strict=True))


def _in_current_state(system: System) -> tuple[UnitGraph, CanonicalOrder]:
    """Return a system's transition probabilities and connections, for comparison, and a
    canonical order of its units."""
    precision = config.numerics.precision

    def compute() -> tuple[UnitGraph, CanonicalOrder]:
        # The order of keys is that of the TPMs. If both are the same, once is enough.
        tpms = {system.proper_effect_marginal: None}
        # The TPM for causes can take too long to compute, if there are causes at all.
        with contextlib.suppress(ValueError):
            tpms[system.proper_cause_marginal] = None
        graph = UnitGraph([_ranked(tpm, precision) for tpm in tpms], system.proper_cm)
        return graph, canonical_order(graph, _roles(system))

    background = system._resolved_background_conditioning()
    return _ORDERS.get(system, (precision, background), compute)


def canonical_state_pair(system: System, pairs: Sequence[_StatePair]) -> _StatePair:
    """Choose one of several tied cause and effect states, independently of unit order.

    PyPhi uses this when several states of a system have the same intrinsic
    information, so that the choice does not depend on how the units are numbered.

    Parameters
    ----------
    system : System
        The system that specifies the states.
    pairs : sequence of tuple
        The candidates, each a cause state and an effect state of the system's
        units. ``None`` marks a direction that was not evaluated.

    Returns
    -------
    tuple
        Of each candidate, the units' current, cause and effect states are compared in
        ascending order. The smallest are chosen. If this does not decide, the
        connections and transition probabilities are compared in a canonical order. If
        candidates still tie, symmetries of the system turn them into each other, and
        the structures they lead to are isomorphic. The first of them is returned.
    """
    if not pairs:
        raise ValueError("at least one candidate state pair is required")
    if len(pairs) == 1:
        return pairs[0]
    current = system.proper_state
    # A direction without a state gets the same one in every pair.
    roles = {pair: _roles(system, *(s or current for s in pair)) for pair in pairs}
    least = min(map(sorted, roles.values()))
    tied = [pair for pair in roles if sorted(roles[pair]) == least]
    if len(tied) == 1:
        return tied[0]
    graph, _ = _in_current_state(system)
    return min(tied, key=lambda p: graph.key(canonical_order(graph, roles[p]).order))


def _flat_positions(order: Sequence[int]) -> NDArray[np.intp]:
    """Return which entries of a flattened matrix an order of the units takes."""
    units = np.array(order, dtype=np.intp)
    return (units[:, np.newaxis] * len(units) + units).ravel()


class CanonicalPartitionKey:
    """A sort key for partitions that does not depend on how the units are numbered.

    A partition is compared by the connections it cuts, after the units are put in a
    canonical order. If symmetries turn several partitions into each other, all of them
    have the first of their keys, and the numbering of the units decides between them.
    So it does if more than :data:`MAX_EQUIVALENT` are equivalent.

    The canonical order is found when the key is first used. Most searches never use it,
    because no partitions tie.
    """

    def __init__(
        self, units: tuple[int, ...], find_order: Callable[[], CanonicalOrder]
    ) -> None:
        self._units = units
        self._find_order = find_order
        self._known: dict[bytes, bytes] = {}

    @cached_property
    def _positions(self) -> tuple[NDArray[np.intp], ...]:
        """Where the connections are in a flattened matrix, for the canonical order, and
        then for each automorphism."""
        order, automorphisms = self._find_order()
        return tuple(map(_flat_positions, (order, *automorphisms)))

    def __getstate__(self) -> dict[str, Any]:
        # A worker process gets the order and not the system.
        return {"_units": self._units, "_positions": self._positions, "_known": {}}

    def _cut(self, partition: Any) -> NDArray[np.uint8]:
        """Return a flattened matrix of the connections that a partition cuts."""
        matrix = getattr(partition, "_cut_matrix", None)
        if (
            matrix is not None
            and getattr(partition, "unit_indices", None) == self._units
        ):
            return np.asarray(matrix, dtype=np.uint8).ravel()
        n = len(self._units)
        cut = np.zeros((n, n), dtype=np.uint8)
        place = {unit: i for i, unit in enumerate(self._units)}
        for source, target in partition.removed_edges():
            if source in place and target in place:
                cut[place[source], place[target]] = 1
        return cut.ravel()

    def _first(self, cut: NDArray[np.uint8]) -> bytes:
        """Return the first of all cuts that are equivalent to this one."""
        if (known := self._known.get(cut.tobytes())) is not None:
            return known
        to_order, *automorphisms = self._positions
        equivalent = {cut.tobytes(): cut}
        reached = [cut]
        first = None
        for member in reached:
            if len(reached) > MAX_EQUIVALENT:
                # This comes after every cut, whose entries are 0 and 1.
                first = b"\2"
            if first is not None:
                break
            for positions in automorphisms:
                image = member[positions]
                key = image.tobytes()
                if key not in equivalent:
                    equivalent[key] = image
                    reached.append(image)
                    first = first or self._known.get(key)
        first = first or min([member[to_order].tobytes() for member in reached])
        self._known |= dict.fromkeys(equivalent, first)
        return first

    def __call__(self, partition: Any) -> Any:
        by_number = partition.lex_key()
        if partition.is_null or not self._units:
            return b"", by_number
        return self._first(self._cut(partition)), by_number


def canonical_partition_key_fn(
    system: System,
    *,
    state_pair: _StatePair = (None, None),
    mechanism: tuple[int, ...] | None = None,
    purview: tuple[int, ...] | None = None,
    specified_state: Any = None,
) -> CanonicalPartitionKey:
    """Return the key that ``"PARTITION_LEX"`` uses to order the partitions of a system.

    Parameters
    ----------
    system : System
        The system.
    state_pair : tuple, optional
        The cause and effect states that the system specifies, if the partitions are
        partitions of the system.
    mechanism, purview : tuple[int, ...], optional
        The mechanism and purview, if the partitions are partitions of these.
    specified_state : StateSpecification or tuple[int, ...], optional
        The state that the mechanism specifies, as the state of each unit in
        ``purview``.

    Returns
    -------
    CanonicalPartitionKey
        A function of a partition.
    """
    units = tuple(system.unit_indices)
    states: list[Sequence[int]] = [state for state in state_pair if state is not None]
    states += [
        [unit in members for unit in units]
        for members in (mechanism, purview)
        if members is not None
    ]
    if purview is not None and specified_state is not None:
        state = getattr(specified_state, "state", specified_state)
        by_unit = dict(zip(purview, state, strict=True))
        states.append([by_unit.get(unit, -1) for unit in units])

    def find_order() -> CanonicalOrder:
        graph, order = _in_current_state(system)
        if states and order.automorphisms:
            return canonical_order(graph, _roles(system, *states))
        return order

    return CanonicalPartitionKey(units, find_order)


type _UnitState = tuple[int, Any]
type _UnitStates = tuple[_UnitState, ...]


def _unit_states(units, state) -> _UnitStates:
    """Return each unit with its state, which is None if ``state`` is."""
    return tuple(zip(units, state or (None,) * len(units), strict=True))


def _describe(
    mice: MaximallyIrreducibleCauseOrEffect,
) -> tuple[Direction, float, _UnitStates, _UnitStates]:
    """Return the direction and φ of a cause or effect, its mechanism and its purview."""
    specified = mice.specified_state
    state = None if specified is None else specified.state
    mechanism = _unit_states(mice.mechanism, mice.mechanism_state)
    return mice.direction, float(mice.phi), mechanism, _unit_states(mice.purview, state)


class _StructureForm:
    """The causes and effects of a structure, apart from the names of units and states.

    Two are equal if renaming the units, and the states of each unit, turns one into the
    other. A unit keeps one name for each of its states in its current state, in
    mechanisms, in causes and in effects. The φ values have to be equal to within
    ``config.numerics.precision``.

    Parameters
    ----------
    causes_and_effects : Iterable[MaximallyIrreducibleCauseOrEffect]
        The causes and effects, such as ``ces.distinctions.flat``. A mechanism can have
        several of each.
    units, current_state : tuple[int, ...], optional
        The units of the system and their current states.

    Notes
    -----
    To compare two, each state of a unit gets a color. At first, all have the same. Then
    the color comes to depend on which causes, effects and mechanisms contain the unit in
    this state, and on the colors of the other units in them, until no more can be told
    apart (color refinement). If several still have the same color, one of them gets a
    color of its own, and is matched in turn with each that has this color in the other
    structure. So the time hardly depends on how the units are numbered.
    """

    def __init__(
        self,
        causes_and_effects: Iterable[MaximallyIrreducibleCauseOrEffect],
        units: tuple[int, ...] = (),
        current_state: tuple[int, ...] = (),
    ) -> None:
        parts = [
            (None, 0.0, _unit_states(units, current_state), ()),
            *map(_describe, causes_and_effects),
        ]
        # Values that are equal at the precision get the same number.
        number: dict[float, int] = {}
        self._phis: list[float] = []
        previous = None
        # numerics: exact — the order only brings equal values together.
        for phi in sorted({phi for _, phi, _, _ in parts}):
            if previous is None or not numerics.eq(previous, phi):
                self._phis.append(phi)
            number[phi] = len(self._phis)
            previous = phi
        self._parts: list[tuple[Any, frozenset[_UnitState], frozenset[_UnitState]]] = [
            (
                (direction, number[phi], len(mechanism), len(purview)),
                frozenset(mechanism),
                frozenset(purview),
            )
            for direction, phi, mechanism, purview in parts
        ]
        self._states = frozenset().union(*(m | p for _, m, p in self._parts))
        # The states of a unit belong together.
        by_unit: defaultdict[int, set[_UnitState]] = defaultdict(set)
        for unit, state in self._states:
            by_unit[unit].add((unit, state))
        self._parts += [
            (("unit", len(own)), frozenset(own), frozenset()) for own in by_unit.values()
        ]
        # How many parts there are of each kind, in a form that has a hash.
        self._summary = frozenset(Counter(kind for kind, _, _ in self._parts).items())

    def _refine(
        self, colors: dict[_UnitState, int], numbers: dict[Any, int]
    ) -> dict[_UnitState, int]:
        """Let the color of each unit state depend on the colors in all of its parts.

        ``numbers`` has the number of each description so far. The new colors of two
        structures can be compared if they share it.
        """
        places: dict[_UnitState, list[tuple]] = {own: [] for own in colors}
        for kind, mechanism, purview in self._parts:
            seen = (tuple(sorted(colors[u] for u in x)) for x in (mechanism, purview))
            part = numbers.setdefault((kind, *seen), len(numbers))
            for own in mechanism | purview:
                places[own].append((part, own in mechanism, own in purview))
        return {
            own: numbers.setdefault((colors[own], *sorted(found)), len(numbers))
            for own, found in places.items()
        }

    def _can_match(
        self,
        other: _StructureForm,
        colors: dict[_UnitState, int],
        others: dict[_UnitState, int],
    ) -> bool:
        """Return whether each unit state can be matched with one of the same color in
        ``other``, so that the structures are the same.
        """
        count, sizes = 0, Counter(colors.values())
        while len(sizes) > count:
            count = len(sizes)
            numbers: dict[Any, int] = {}
            colors = self._refine(colors, numbers)
            others = other._refine(others, numbers)
            sizes = Counter(colors.values())
            if sizes != Counter(others.values()):
                return False
        if count == len(colors):
            return True
        unit = next(own for own, color in colors.items() if sizes[color] > 1)
        return any(
            self._can_match(other, colors | {unit: -1}, others | {match: -1})
            for match, color in others.items()
            if color == colors[unit]
        )

    def __hash__(self) -> int:
        return hash(self._summary)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StructureForm):
            return NotImplemented
        return (
            self._summary == other._summary
            and _all_close(self._phis, other._phis)
            and self._can_match(
                other,
                dict.fromkeys(self._states, 0),
                dict.fromkeys(other._states, 0),
            )
        )


class StructureSignature:
    """The contents of a cause-effect structure, for comparing it with another.

    :func:`structure_signature` returns one. Two are equal when they have the same
    distinctions and relations, with φ values that are equal to within
    ``config.numerics.precision``.

    Attributes
    ----------
    records : tuple
        The direction of each cause and effect, and the units in its mechanism and in
        its purview with their states. Then the number of relations.
    phis : tuple of float
        The φ of each cause and effect, in the same order. Then Σφ_r.

    Notes
    -----
    The φ values are compared directly rather than after rounding, because two values
    that differ only by floating-point error can round to different numbers. Equality
    within a tolerance is not transitive, so neither is equality of signatures. The
    hash depends only on ``records``, so equal signatures have equal hashes.
    """

    __slots__ = ("phis", "records")

    def __init__(self, records: tuple, phis: tuple[float, ...]) -> None:
        self.records = records
        self.phis = phis

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructureSignature):
            return NotImplemented
        return (
            self.records == other.records
            and len(self.phis) == len(other.phis)
            and _all_close(self.phis, other.phis)
        )

    def __hash__(self) -> int:
        return hash(self.records)

    def __repr__(self) -> str:
        return f"StructureSignature(records={self.records!r}, phis={self.phis!r})"


def _all_close(values1, values2) -> bool:
    """Return whether two sequences of equal length are equal to within the precision."""
    return all(numerics.eq(a, b) for a, b in zip(values1, values2, strict=True))


def structure_signature(ces) -> StructureSignature:
    """Return the contents of a cause-effect structure in a form that can be compared.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.

    Returns
    -------
    StructureSignature
        The structure's distinctions with their φ values, and the number of relations
        and Σφ_r. Repertoires and partitions are not included.

    Notes
    -----
    The relations are not listed, because the distinctions determine them.
    """
    parts = [_describe(mice) for mice in ces.distinctions.flat]
    records = [(direction, *units) for direction, _, *units in parts]
    phis = [phi for _, phi, _, _ in parts]
    relations = ces.relations
    return StructureSignature(
        (*records, relations.num_relations()), (*phis, float(relations.sum_phi()))
    )


def _form(ces) -> _StructureForm:
    """Return the form of a structure."""
    sia = ces.sia
    return _StructureForm(ces.distinctions.flat, sia.unit_indices, sia.current_state)


def are_structures_isomorphic(ces1, ces2) -> bool:
    """Return whether two cause-effect structures have the same form.

    They do if they differ only in how the units and the states of each unit are named.

    Parameters
    ----------
    ces1, ces2 : CauseEffectStructure
        The structures to compare.

    Returns
    -------
    bool
        True if some renumbering of the units of ``ces1``, together with some renaming
        of each unit's states, gives the same distinctions as ``ces2``, and both have as
        many relations and the same Σφ_r. The φ values have to be equal to within
        ``config.numerics.precision``.

    Notes
    -----
    The states of a unit are renamed in the same way in its current state, in the
    states of mechanisms and in the specified cause and effect states.

    The relations are not compared one by one, because the distinctions determine them.
    """
    relations1, relations2 = ces1.relations, ces2.relations
    return (
        relations1.num_relations() == relations2.num_relations()
        and numerics.eq(relations1.sum_phi(), relations2.sum_phi())
        and _form(ces1) == _form(ces2)
    )
