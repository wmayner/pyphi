# pyright: strict
"""Automorphisms of a system, and the orbits of what is computed for it.

An *automorphism* of a system assigns each unit to another one so that the transition
probabilities, the connections and the current state stay the same. In a ring of equal
units that are all in the same state, for example, the rotations and reflections are
automorphisms. If one turns a mechanism into another, both have the same φ. So PyPhi
computes one mechanism of each *orbit*, which is a set of mechanisms that automorphisms
turn into each other, and renumbers the units in the result to get the others
(:mod:`pyphi.relabel`). The same holds for the specified states of a system that tie, and
for the candidate systems of a substrate.

Automorphisms are found by color refinement (the one-dimensional Weisfeiler-Leman
algorithm) and a search that fixes one unit after another. They are not listed, because
*n* equal units have *n*! of them. The search finds a few, the *generators*, from which
all others follow.

Notes
-----
Two probabilities count as equal here if they differ by at most :data:`TOLERANCE` of
their size, which allows for the rounding of both. If units are meant to be equal but
their probabilities differ by more, each of them is computed. Even such a difference can
decide whether a φ is above 0.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import numpy as np

from pyphi.conf import config
from pyphi.conf.registered import is_part_of_pyphi
from pyphi.conf.registered import registered_entries

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.substrate import Substrate
    from pyphi.system import System

    type _Ints = NDArray[np.int64]

TOLERANCE = 1e-15
"""Relative difference up to which two probabilities count as equal."""

MAX_FAILURES = 100
"""How many assignments the search for the automorphisms of a system can try in vain.

It then ends with those that it has found. This only limits the time that the search
takes: more candidates are then computed than necessary.
"""

type Assignment = Mapping[int, int]
"""For each unit, the unit that it is assigned to."""

_ALLOWED: ContextVar[bool] = ContextVar("pyphi_symmetry", default=True)


@contextlib.contextmanager
def disabled() -> Iterator[None]:
    """Compute every candidate, even if an automorphism turns another one into it.

    The results are the same, so that the two methods can be compared. This applies to
    the calling thread, and not to the worker processes of a parallel computation.
    """
    token = _ALLOWED.set(False)
    try:
        yield
    finally:
        _ALLOWED.reset(token)


_DEPEND_ON_NUMBERING = {
    "iit.system_partition_scheme": "DIRECTED_BIPARTITION_SEQUENTIAL",
    "iit.state_tie_resolution": "PARTITION_LEX",
    "iit.purview_tie_resolution": "PARTITION_LEX",
}
"""For some options, the value with which results depend on how units are numbered.

For ``PARTITION_LEX``, this is not so in the options for partitions. They put them in an
order in which the numbers of the units don't matter
(:func:`~pyphi.automorphism.canonical_partition_key_fn`).
"""


def applies() -> bool:
    """Whether the configuration allows the use of automorphisms.

    Nearly all of PyPhi's own measures, partition schemes and rules for ties treat all
    units alike. One that a user registers may not.
    """
    return _ALLOWED.get() and all(
        is_part_of_pyphi(entry) and name != _DEPEND_ON_NUMBERING.get(option)
        for option, _, name, entry in registered_entries(config.formalism)
    )


# ---- transition probabilities that can be compared exactly ----


@dataclass(frozen=True)
class RankedTPM:
    """Transition probabilities, each replaced by its rank among the distinct ones.

    A parent whose state makes no difference to a unit is dropped. So two TPMs are equal
    exactly when they have the same numbers of states, remaining parents, tables and
    distinct probabilities, whether they were built from one joint array or from a table
    per unit.

    Attributes
    ----------
    parents : tuple[tuple[int, ...], ...]
        For each unit, the parents that matter.
    tables : tuple[numpy.ndarray, ...]
        For each unit, the ranks of its transition probabilities. There is one axis for
        each of these parents, and a last one for the unit's own next state.
    probabilities : numpy.ndarray
        The distinct probabilities in ascending order.
    """

    parents: tuple[tuple[int, ...], ...]
    tables: tuple[NDArray[np.int64], ...]
    probabilities: NDArray[np.float64]

    @classmethod
    def of(
        cls, tpm: FactoredTPM, *, absolute: float = 0.0, relative: float = 0.0
    ) -> RankedTPM:
        """Rank the probabilities of a TPM.

        Neighbors in ascending order count as one probability if they differ by at most
        ``absolute``, or by at most ``relative`` of their size. Rounding would not do,
        because two probabilities that differ only by floating-point error can round to
        different decimals.
        """
        units = range(tpm.n_units)
        values = np.unique(
            np.concatenate([tpm.compact_factor(u).ravel() for u in units])
        )
        steps = np.diff(values, prepend=-np.inf)
        distinct = values[steps > np.maximum(absolute, relative * values)]
        parents: list[tuple[int, ...]] = []
        tables: list[NDArray[np.int64]] = []
        for unit in units:
            table = np.searchsorted(distinct[1:], tpm.compact_factor(unit), side="right")
            matters = [
                bool((table != table.take([0], axis=axis)).any())
                for axis in range(table.ndim - 1)
            ]
            table = table[tuple(slice(None) if keep else 0 for keep in matters)]
            # The bytes are compared. They are the same on every machine this way.
            tables.append(np.ascontiguousarray(table, dtype="<i8"))
            inputs = zip(tpm.parents(unit), matters, strict=True)
            parents.append(tuple(parent for parent, keep in inputs if keep))
        return cls(tuple(parents), tuple(tables), distinct)

    def key(self, order: Sequence[int]) -> tuple[Any, bytes]:
        """Return a key for the TPM with its units in the given order.

        Unit ``order[i]`` becomes unit ``i``. Two orders with equal keys give the same
        TPM.
        """
        position = {unit: i for i, unit in enumerate(order)}
        parents: list[tuple[int, ...]] = []
        tables: list[bytes] = []
        for unit in order:
            moved = [position[parent] for parent in self.parents[unit]]
            axes = sorted(range(len(moved)), key=moved.__getitem__)
            parents.append(tuple(moved[axis] for axis in axes))
            tables.append(self.tables[unit].transpose((*axes, len(axes))).tobytes())
        return tuple(parents), b"".join(tables)


# ---- the search for automorphisms and for a canonical order ----


type Order = tuple[int, ...]
"""An order of some units, in which unit ``order[i]`` is the ``i``-th.

An automorphism is written in the same way. It assigns unit ``i`` to unit ``order[i]``.
"""


def _places(keys: Sequence[Any]) -> list[int]:
    """Return the place of each key among the distinct ones in ascending order."""
    place = {key: i for i, key in enumerate(sorted(set(keys)))}
    return [place[key] for key in keys]


def _scrambled(values: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Return a pseudorandom number for each value, the same for equal values.

    A sum of such numbers is a summary of the values that doesn't depend on their order.
    This is the last step of the generator SplitMix64.
    """
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _summary(table: _Ints, colors: Sequence[int]) -> list[tuple[int, ...]]:
    """Summarize a unit's table of transition probabilities.

    Each entry gets a number that depends on the probability and on how many inputs of
    each color are in each state. The summary has the sums of these numbers.

    Parameters
    ----------
    table : numpy.ndarray
        The ranks of the probabilities, as in :class:`RankedTPM`.
    colors : Sequence[int]
        A color for each input.

    Returns
    -------
    list
        For each input, the sums over the entries with each of its states. The last item
        has the sums over all entries. There is one for each next state of the unit.
    """
    *sizes, own = table.shape
    kinds = np.array(colors, dtype=np.uint64)[:, np.newaxis] << np.uint64(32)
    numbers = _scrambled(
        kinds + np.arange(1, max(sizes, default=0) + 1, dtype=np.uint64)
    )
    # One number for each joint state of the inputs, in the order of the table.
    states = np.zeros(1, dtype=np.uint64)
    for axis, size in enumerate(sizes):
        states = np.add.outer(states, numbers[axis, :size]).ravel()
    ranks = table.reshape(-1, own).astype(np.uint64)
    entries = _scrambled(states[:, np.newaxis] + ranks)
    sums: list[NDArray[np.uint64]] = []
    for size in sizes:
        entries = entries.reshape(size, -1, own)
        sums.append(entries.sum(axis=1))
        entries = entries.sum(axis=0)
    return [tuple(each.ravel().tolist()) for each in (*sums, entries)]


class UnitGraph:
    """Units with the transition probabilities and connections between them.

    This is what an automorphism has to leave unchanged.

    Parameters
    ----------
    tpms : Iterable[RankedTPM]
        The transition probabilities.
    cm : numpy.ndarray
        The connections.

    Attributes
    ----------
    pairs : numpy.ndarray
        A number for each two units, their *color*. It depends on the connections
        between them and on how each affects the other. If an automorphism turns two
        units into two others, both pairs have the same color, but the opposite need
        not hold. The diagonal has a color for each unit.
    """

    def __init__(self, tpms: Iterable[RankedTPM], cm: NDArray[Any]) -> None:
        self._tpms = tuple(tpms)
        self._cm = np.asarray(cm).astype(bool)
        self.pairs: _Ints = 2 * self._cm.astype(np.int64) + self._cm.T
        tables = [(i, unit) for i in range(len(self._tpms)) for unit in range(len(cm))]
        sizes = [table.shape[-1] for table in self._tpms[0].tables]
        self.pairs = self._compare(tables, [sizes])[0]
        # In which way a unit depends on two others is clear from this. The tables of
        # units with more inputs can show more once some of these have been told apart.
        self._tables = [
            (i, unit)
            for i, unit in tables
            if len({unit, *self._tpms[i].parents[unit]}) > 3
        ]

    def pairs_given(self, colorings: _Ints) -> _Ints:
        """Return a color for each pair of units, given the colors of all units.

        It also depends on how the two act together with all units of each color. Each
        row of ``colorings`` has the colors of all units. The result has one matrix for
        each row, and their colors can be compared.
        """
        return self._compare(self._tables, colorings.tolist())

    def _compare(
        self, tables: Sequence[tuple[int, int]], colorings: Sequence[Sequence[int]]
    ) -> _Ints:
        """Tell pairs of units apart by some of the tables, given colors of all units.

        ``tables`` has the number of a TPM and of a unit for each table.
        """
        n = len(self._cm)
        pairs = self.pairs.tolist()
        keys: list[Any] = []
        for coloring in colorings:
            effects: list[list[tuple[int, ...]]] = [[()] * n for _ in range(n)]
            for number, unit in tables:
                inputs = self._tpms[number].parents[unit]
                # The unit's own state is told apart from those of its other inputs.
                colors = [2 * coloring[i] + (i == unit) for i in inputs]
                sums = _summary(self._tpms[number].tables[unit], colors)
                for source, each in zip((*inputs, unit), sums, strict=True):
                    effects[source][unit] += (number, *each)
            keys += [
                (pairs[u][v], effects[u][v], effects[v][u])
                for u in range(n)
                for v in range(n)
            ]
        return np.array(_places(keys), dtype=np.int64).reshape(-1, n, n)

    def key(self, order: Sequence[int]) -> tuple[Any, ...]:
        """Return a key for the units in this order.

        Two orders have the same key exactly if they give the same connections and
        transition probabilities.
        """
        connections = self._cm[np.ix_(order, order)].tobytes()
        return connections, *[tpm.key(order) for tpm in self._tpms]


def _refine(pairs: _Ints, colorings: _Ints) -> _Ints:
    """Divide units of the same color by the colors of the units they are paired with.

    This is repeated until units of the same color can't be told apart in this way. Each
    row of ``colorings`` has the colors of all units. The rows are refined together, so
    that their new colors can be compared. ``pairs`` has a matrix for each row, or one
    for all of them. Colors keep their order.
    """
    n = colorings.shape[1]
    width = int(pairs.max()) + 1
    keys: list[Any] = colorings.ravel().tolist()
    count = 0
    while True:
        colors = _places(keys)
        colorings = np.array(colors, dtype=np.int64).reshape(-1, n)
        size = max(colors) + 1
        if size == count or size >= n:
            return colorings
        count = size
        seen = np.sort(colorings[:, np.newaxis, :] * width + pairs, axis=2)
        rows = seen.reshape(-1, n).tolist()
        keys = [(color, *row) for color, row in zip(colors, rows, strict=True)]


def _with_own_color(coloring: _Ints, unit: int) -> _Ints:
    """Return the coloring with a color for one unit alone."""
    changed = coloring.copy()
    changed[unit] = coloring.max() + 1
    return changed


class _TooManyFailuresError(Exception):
    """The search has tried more assignments in vain than it may."""


class _Step(NamedTuple):
    """A step of the search in which units have the same color but aren't all equivalent.

    Attributes
    ----------
    coloring : numpy.ndarray
        The colors.
    units : list
        The units of this color.
    automorphisms : tuple
        Automorphisms that keep the coloring, from which all others of these follow.
    """

    coloring: _Ints
    units: list[int]
    automorphisms: tuple[Order, ...]


class _Search:
    """A search through the orders of some units.

    It gives one unit after another a color of its own, and refines the coloring each
    time, until all colors differ.

    Pairs of units are enough to do this in most networks. In others, a unit combines
    its inputs in a way that no two of them show, such as (A and B) or (C and D). Pairs
    are then compared again for each coloring (:meth:`UnitGraph.pairs_given`), which
    takes longer.

    Parameters
    ----------
    graph : UnitGraph
        The units.
    roles : Sequence
        What each unit has to have in common with the unit it is assigned to, such as
        its current state.
    limit : int, optional
        How many assignments to try in vain.
    """

    def __init__(
        self, graph: UnitGraph, roles: Sequence[Any], limit: int | None = None
    ) -> None:
        self._graph = graph
        self._limit = limit
        self._failures = 0
        self._identity = graph.key(range(len(roles)))
        colors = _places(list(zip(roles, graph.pairs.diagonal().tolist(), strict=True)))
        self.coloring: _Ints = np.array(colors, dtype=np.int64)

    def _refine(self, colorings: _Ints, *, closely: bool) -> _Ints:
        """Refine colorings together, and compare pairs again if ``closely`` is set."""
        colorings = _refine(self._graph.pairs, colorings)
        while closely and (count := colorings.max()) < colorings.shape[1] - 1:
            colorings = _refine(self._graph.pairs_given(colorings), colorings)
            if colorings.max() == count:
                break
        return colorings

    def _exchange(self, one: int, other: int) -> Order | None:
        """Return the exchange of two units if it is an automorphism."""
        pairs = self._graph.pairs
        order = list(range(len(pairs)))
        order[one], order[other] = other, one
        # The color of a pair also shows that of the same two units the other way round,
        # so a row is enough.
        if not np.array_equal(pairs[one, order], pairs[other]):
            return None
        return tuple(order) if self._graph.key(order) == self._identity else None

    def _find(self, colorings: _Ints) -> Order | None:
        """Find an automorphism that assigns each unit to one of the same color.

        The first row has the colors of the units, and the second one those of the units
        that they are assigned to.
        """
        # An assignment that fails shows that pairs aren't enough.
        first, second = self._refine(colorings, closely=self._failures > 0)
        counts = np.bincount(first, minlength=colorings.size)
        if not np.array_equal(counts, np.bincount(second, minlength=colorings.size)):
            return None
        shared = np.flatnonzero(counts > 1)
        if len(shared):
            unit = int(np.flatnonzero(first == shared[0])[0])
            changed = _with_own_color(first, unit)
            for other in np.flatnonzero(second == shared[0]).tolist():
                found = self._find(np.stack([changed, _with_own_color(second, other)]))
                if found is not None:
                    return found
            return None
        images = np.empty(len(first), dtype=np.int64)
        images[np.argsort(first)] = np.argsort(second)
        order = tuple(images.tolist())
        if self._graph.key(order) == self._identity:
            return order
        self._failures += 1
        if self._limit is not None and self._failures > self._limit:
            raise _TooManyFailuresError
        return None

    def explore(self, coloring: _Ints, found: list[Order]) -> tuple[Order, _Step | None]:
        """Find the automorphisms that keep a coloring, and an order of the units.

        Once a unit has its own color, only automorphisms that leave it alone are left.
        They are found first, so the search goes from the last step to the first. In
        each, it looks for an automorphism that assigns the unit to each other one of
        the same color, unless those found already do. (The result is a strong
        generating set, as in the Schreier-Sims algorithm.)

        Parameters
        ----------
        coloring : numpy.ndarray
            The colors.
        found : list
            The search adds automorphisms to it from which all others follow.

        Returns
        -------
        order : Order
            The units in the order of their colors after the last step.
        step : _Step or None
            The first step in which the units of one color aren't all equivalent. The
            order then depends on how the units are numbered. If there is no such step,
            it is canonical.
        """
        steps: list[tuple[_Ints, list[int]]] = []
        while True:
            coloring = _refine(self._graph.pairs, coloring[np.newaxis])[0]
            shared = np.flatnonzero(np.bincount(coloring) > 1)
            if not len(shared):
                break
            units = np.flatnonzero(coloring == shared[0]).tolist()
            steps.append((coloring, units))
            coloring = _with_own_color(coloring, units[0])
        order = tuple(np.argsort(coloring).tolist())
        undecided = None
        for coloring, units in reversed(steps):
            alone = _with_own_color(coloring, units[0])
            reached = {units[0]}
            for other in units[1:]:
                if other in reached:
                    continue
                # It is often enough to exchange these two, which is checked quickly.
                image = self._exchange(units[0], other)
                if image is None:
                    both = np.stack([alone, _with_own_color(coloring, other)])
                    image = self._find(both)
                if image is not None:
                    found.append(image)
                    reached = set(orbit(units[0], found, _image))
            if not reached.issuperset(units):
                undecided = _Step(coloring, units, tuple(found))
        return order, undecided

    def canonical(self, coloring: _Ints, found: list[Order]) -> Order:
        """Return a canonical order of the units, given a coloring.

        The parameters are as for :meth:`explore`.
        """
        order, step = self.explore(coloring, found)
        if step is None:
            return order
        # These units should have had different colors.
        (closer,) = self._refine(step.coloring[np.newaxis], closely=True)
        if closer.max() > step.coloring.max():
            return self.canonical(closer, [])
        # They can't be told apart in this way. Each kind of them leads to an order.
        orders: list[Order] = []
        reached: set[int] = set()
        for unit in step.units:
            if unit not in reached:
                reached.update(orbit(unit, step.automorphisms, _image))
                orders.append(self.canonical(_with_own_color(step.coloring, unit), []))
        return min(orders, key=self._graph.key)


def _image(unit: int, automorphism: Order) -> int:
    """Return the unit that an automorphism assigns a unit to."""
    return automorphism[unit]


def generators(
    graph: UnitGraph, roles: Sequence[Any], limit: int | None = None
) -> tuple[Order, ...]:
    """Return automorphisms of some units from which all others follow.

    Parameters
    ----------
    graph : UnitGraph
        The units.
    roles : Sequence
        What each unit has to have in common with the unit it is assigned to. It must be
        possible to sort them.
    limit : int, optional
        How many assignments to try in vain. The search then ends with the automorphisms
        that it has found.
    """
    search = _Search(graph, roles, limit)
    found: list[Order] = []
    with contextlib.suppress(_TooManyFailuresError):
        search.explore(search.coloring, found)
    return tuple(found)


class CanonicalOrder(NamedTuple):
    """An order of some units that doesn't depend on how they are numbered.

    If the units have automorphisms, several orders are canonical. Automorphisms turn
    one into another, and all give the same transition probabilities, connections and
    roles.
    """

    order: Order
    """One of these orders."""
    automorphisms: tuple[Order, ...]
    """Automorphisms from which all others follow."""


def canonical_order(graph: UnitGraph, roles: Sequence[Any]) -> CanonicalOrder:
    """Return a canonical order of some units, with their automorphisms.

    The parameters are as for :func:`generators`.
    """
    search = _Search(graph, roles)
    found: list[Order] = []
    return CanonicalOrder(search.canonical(search.coloring, found), tuple(found))


def _generators(
    tpms: Iterable[FactoredTPM],
    cm: NDArray[Any],
    roles: Sequence[Any],
    units: tuple[int, ...],
) -> tuple[Assignment, ...]:
    """Return the generators for units with these transition probabilities and roles."""
    # If the TPM for causes is the same as that for effects, once is enough.
    distinct = dict.fromkeys(tpms)
    graph = UnitGraph((RankedTPM.of(tpm, relative=TOLERANCE) for tpm in distinct), cm)
    sizes = next(iter(distinct)).alphabet_sizes
    found = generators(graph, list(zip(sizes, roles, strict=True)), MAX_FAILURES)
    return tuple({units[i]: units[j] for i, j in enumerate(order)} for order in found)


def of_system(system: System) -> tuple[Assignment, ...]:
    """Return automorphisms of a system from which all others follow.

    An automorphism assigns each unit of the system to one of its units so that both
    have the same current state, and so that the connections and the transition
    probabilities of the system for causes and for effects stay the same. All that is
    computed for the system depends on these alone. The identity is not returned, so
    the result is empty if there is no other automorphism, or if :func:`applies` is
    false.

    Parameters
    ----------
    system : pyphi.system.System
        The system. Its partition is taken into account.
    """
    if not applies() or len(system) < 2:
        return ()
    try:
        tpms = system.proper_effect_marginal, system.proper_cause_marginal
    except ValueError:
        # There are no causes, or it would take too long to find them.
        return ()
    return _generators(tpms, system.proper_cm, system.proper_state, system.unit_indices)


def of_substrate(
    substrate: Substrate,
    state: tuple[int, ...],
    subset: tuple[int, ...] | None = None,
) -> tuple[Assignment, ...]:
    """Return automorphisms of a substrate in a state from which all others follow.

    They turn each system of the substrate into one with the same φₛ and Φ, except that
    Φ of IIT 3.0 can depend on the order of the units if purviews tie. The result is
    empty in the same cases as for :func:`of_system`.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple[int, ...]
        The current state of each unit.
    subset : tuple[int, ...], optional
        The units of a system. If they are given, only automorphisms that turn this
        system into itself are returned.
    """
    if not applies() or len(substrate) < 2:
        return ()
    units = substrate.unit_indices
    members = frozenset(units if subset is None else subset)
    roles = [(value, unit in members) for unit, value in enumerate(state)]
    return _generators([substrate.tpm], substrate.cm, roles, units)


# ---- orbits ----


def assigned_units(units: tuple[int, ...], assignment: Assignment) -> tuple[int, ...]:
    """Return the units that some units are assigned to, in ascending order."""
    return tuple(sorted([assignment[unit] for unit in units]))


def assigned_state(state: tuple[int, ...], assignment: Assignment) -> tuple[int, ...]:
    """Return a state of the system in which each unit's state is that of the unit
    assigned to it.

    A state has the states of all units in ascending order of their indices.
    """
    units = sorted(assignment)
    moved = sorted(zip([assignment[unit] for unit in units], state, strict=True))
    return tuple([value for _, value in moved])


@dataclass(frozen=True)
class Orbit[T]:
    """All that automorphisms turn one item into, such as a mechanism.

    Attributes
    ----------
    representative : object
        The item.
    steps : dict
        For each item of the orbit, the item from which it was first reached and the
        generator that turns that one into it. ``None`` for the representative.
    """

    representative: T
    steps: Mapping[T, tuple[T, Assignment] | None]

    def assignment(self, item: T) -> Assignment | None:
        """Return an automorphism that turns the representative into the item.

        It is ``None`` for the representative itself.
        """
        path: list[Assignment] = []
        while (step := self.steps[item]) is not None:
            item, generator = step
            path.append(generator)
        if not path:
            return None
        assignment = path.pop()
        while path:
            generator = path.pop()
            assignment = {unit: generator[to] for unit, to in assignment.items()}
        return assignment


def orbit[T, G](
    item: T, generators: Sequence[G], act: Callable[[T, G], T]
) -> dict[T, tuple[T, G] | None]:
    """Find everything that the generators turn an item into.

    Parameters
    ----------
    item : object
        The item.
    generators : Sequence
        The generators.
    act : Callable
        A function of an item and a generator that returns what the generator turns it
        into.

    Returns
    -------
    dict
        As :attr:`Orbit.steps`.
    """
    steps: dict[T, tuple[T, G] | None] = {item: None}
    reached = [item]
    for known in reached:
        for generator in generators:
            image = act(known, generator)
            if image not in steps:
                steps[image] = known, generator
                reached.append(image)
    return steps


def orbits[T](
    items: Iterable[T],
    generators: Sequence[Assignment],
    act: Callable[[T, Assignment], T],
) -> dict[T, Orbit[T]]:
    """Return the orbit of each item.

    The first item of an orbit is its representative. The parameters are as for
    :func:`orbit`. An orbit can have more members than were given.
    """
    found: dict[T, Orbit[T]] = {}
    for item in items:
        if item not in found:
            members = orbit(item, generators, act)
            found.update(dict.fromkeys(members, Orbit(item, members)))
    return found
