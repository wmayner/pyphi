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
their size, which is about the rounding error of an analysis. If two units are meant to
be equal but their probabilities differ by more, each of them is computed.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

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

TOLERANCE = 1e-14
"""Relative difference up to which two probabilities count as equal."""

MAX_FAILURES = 100
"""How many times the search for automorphisms can try an assignment in vain.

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


def applies() -> bool:
    """Whether the configuration allows the use of automorphisms.

    PyPhi's own measures, partition schemes and rules for ties treat all units alike.
    One that a user registers may not.
    """
    entries = registered_entries(config.formalism)
    return _ALLOWED.get() and all(is_part_of_pyphi(entry.entry) for entry in entries)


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


# ---- the search for automorphisms ----


def _numbers(keys: Sequence[Hashable]) -> list[int]:
    """Number the distinct keys, and return the number of each."""
    number: dict[Hashable, int] = {}
    return [number.setdefault(key, len(number)) for key in keys]


def _refine(pairs: _Ints, colorings: _Ints) -> _Ints:
    """Divide units of the same color by the colors of the units they are paired with.

    This is repeated until units of the same color can't be told apart in this way. Each
    row of ``colorings`` has the colors of all units. The rows are refined together, so
    that their new colors can be compared.
    """
    count = 0
    while True:
        _, first = np.unique(colorings, return_inverse=True)
        colors = first.reshape(colorings.shape)
        size = int(colors.max()) + 1
        if size == count:
            return colors
        count = size
        seen = np.sort(colors[:, np.newaxis, :] * (int(pairs.max()) + 1) + pairs, axis=2)
        keys = np.concatenate([colors[:, :, np.newaxis], seen], axis=2)
        rows = keys.reshape(-1, keys.shape[2])
        _, inverse = np.unique(rows, axis=0, return_inverse=True)
        colorings = inverse.reshape(colorings.shape)


def _with_own_color(coloring: _Ints, unit: int) -> _Ints:
    """Return the coloring with a color for one unit alone."""
    changed = coloring.copy()
    changed[unit] = coloring.max() + 1
    return changed


class _TooManyFailuresError(Exception):
    """The search has tried more than :data:`MAX_FAILURES` assignments in vain."""


class _AutomorphismSearch:
    """The search for assignments that leave some TPMs and connections unchanged.

    Parameters
    ----------
    tpms : Sequence[RankedTPM]
        The transition probabilities.
    cm : numpy.ndarray
        The connections.
    roles : Sequence[Hashable]
        What each unit has to have in common with the unit it is assigned to.
    limit : int or None
        The most assignments to try in vain.
    """

    def __init__(
        self,
        tpms: Sequence[RankedTPM],
        cm: NDArray[Any],
        roles: Sequence[Hashable],
        limit: int | None = MAX_FAILURES,
    ) -> None:
        self.tpms = tpms
        self.n = len(roles)
        self.limit = limit
        self.failures = 0
        self._identity = [tpm.key(range(self.n)) for tpm in tpms]
        units = range(self.n)
        self.coloring = np.array(
            _numbers(
                [
                    (
                        role,
                        *(
                            np.sort(tpm.tables[unit], axis=None).tobytes()
                            for tpm in tpms
                        ),
                    )
                    for unit, role in enumerate(roles)
                ]
            ),
            dtype=np.int64,
        )
        # What each unit contributes to the probabilities of each other one.
        effects: dict[tuple[int, int], list[Hashable]] = {
            (source, target): [bool(cm[source, target])]
            for source in units
            for target in units
        }
        for number, tpm in enumerate(tpms):
            for target in units:
                table = tpm.tables[target]
                for axis, source in enumerate(tpm.parents[target]):
                    rows = np.moveaxis(table, axis, 0).reshape(table.shape[axis], -1)
                    summary = rows.sum(axis=1), (rows * rows).sum(axis=1)
                    effects[source, target] += [number, *(s.tobytes() for s in summary)]
        connections = {pair: tuple(effect) for pair, effect in effects.items()}
        self.pairs = np.array(
            _numbers(
                [(connections[u, v], connections[v, u]) for u in units for v in units]
            ),
            dtype=np.int64,
        ).reshape(self.n, self.n)

    def _is_automorphism(self, order: _Ints) -> bool:
        units = order.tolist()
        return np.array_equal(self.pairs[np.ix_(order, order)], self.pairs) and all(
            tpm.key(units) == same
            for tpm, same in zip(self.tpms, self._identity, strict=True)
        )

    def _find(self, colorings: _Ints) -> _Ints | None:
        """Find an automorphism that assigns each unit to one of the same color.

        The first row has the colors of the units, and the second one those of the units
        that they are assigned to.
        """
        colorings = _refine(self.pairs, colorings)
        first, second = colorings
        counts = np.bincount(first, minlength=self.n)
        if not np.array_equal(counts, np.bincount(second, minlength=self.n)):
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
        order = np.empty(self.n, dtype=np.int64)
        order[np.argsort(first)] = np.argsort(second)
        if self._is_automorphism(order):
            return order
        self.failures += 1
        if self.limit is not None and self.failures > self.limit:
            raise _TooManyFailuresError
        return None

    def generators(self) -> list[tuple[int, ...]]:
        """Return automorphisms from which all others follow.

        The search fixes units until no automorphism is left but the identity. Then it
        frees them again, the last one first. For each it looks for an automorphism that
        assigns the unit to every other one, unless those found already do, and that
        leaves the units alone that are still fixed. (These are the strong generators of
        the Schreier-Sims algorithm.)
        """
        coloring = _refine(self.pairs, self.coloring[np.newaxis])[0]
        steps: list[tuple[_Ints, int]] = []
        while True:
            shared = np.flatnonzero(np.bincount(coloring) > 1)
            if not len(shared):
                break
            unit = int(np.flatnonzero(coloring == shared[0])[0])
            steps.append((coloring, unit))
            fixed = _with_own_color(coloring, unit)
            coloring = _refine(self.pairs, fixed[np.newaxis])[0]
        found: list[tuple[int, ...]] = []
        with contextlib.suppress(_TooManyFailuresError):
            for coloring, unit in reversed(steps):
                reached = {unit}
                for other in np.flatnonzero(coloring == coloring[unit]).tolist():
                    if other in reached:
                        continue
                    changed = [_with_own_color(coloring, u) for u in (unit, other)]
                    order = self._find(np.stack(changed))
                    if order is not None:
                        found.append(tuple(order.tolist()))
                        reached = set(orbit(unit, found, lambda u, image: image[u]))
        return found


def _generators(
    tpms: Iterable[FactoredTPM],
    cm: NDArray[Any],
    state: tuple[int, ...],
    units: tuple[int, ...],
) -> tuple[Assignment, ...]:
    """Return the generators for units with these transition probabilities and state."""
    distinct = set(tpms)
    ranked = [RankedTPM.of(tpm, relative=TOLERANCE) for tpm in distinct]
    roles = list(zip(distinct.pop().alphabet_sizes, state, strict=True))
    return tuple(
        {units[i]: units[j] for i, j in enumerate(order)}
        for order in _AutomorphismSearch(ranked, cm, roles).generators()
    )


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


def of_substrate(substrate: Substrate, state: tuple[int, ...]) -> tuple[Assignment, ...]:
    """Return automorphisms of a substrate in a state from which all others follow.

    They turn each system of the substrate into one with the same φₛ and Φ. The result
    is empty in the same cases as for :func:`of_system`.
    """
    if not applies() or len(substrate) < 2:
        return ()
    return _generators([substrate.tpm], substrate.cm, state, substrate.unit_indices)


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
