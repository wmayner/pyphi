"""Macro units, and the mappings that give them their state.

Create a macro unit with :class:`MacroUnit`, and its mapping with
:func:`coarse_grain` or :func:`blackbox`. :func:`micro_unit` represents a micro
unit in the same way, for systems that have units of both kinds.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import batched
from itertools import chain
from itertools import product
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from pyphi._units import as_integer
from pyphi.convert import state2le_index
from pyphi.core.tpm import marginalization
from pyphi.serializable import Serializable
from pyphi.utils import all_states


def _canonical_table(table: tuple[int, ...]) -> tuple[int, ...]:
    """The representative of a mapping and its opposite.

    Which of the two states of a macro unit is called 1 is a convention, and the
    analysis does not depend on it. The representative is the mapping that gives 0 when
    everything it reads is 0 throughout.
    """
    return tuple(1 - entry for entry in table) if table[0] == 1 else table


@dataclass(frozen=True)
class MacroUnit(Serializable):
    """A unit made of finer units, whose state is a function of their states.

    It is the tuple J = (Uᴶ, Vᴶ, τ′_J, g′_J, Wᴶ) of Marshall et al. (2026), Eq. 12:

    - Its *constituents* Vᴶ are the units that it is directly made of. They are micro
      units, which are the units of the substrate, or other macro units.
    - Its *micro constituents* Uᴶ are all the micro units that it is ultimately made of.
    - Its *update grain* τ′_J is the number of updates of its constituents that make up
      one update of its own.
    - Its *mapping* g′_J gives its state, 0 or 1, for each sequence of states that its
      constituents can go through in those updates.
    - Its *background apportionment* Wᴶ matters only for units that take several micro
      updates (see Notes).

    :meth:`MacroSystem.from_micro() <pyphi.macro.system.MacroSystem.from_micro>`
    combines macro units into a system that can be analyzed.

    Parameters
    ----------
    constituents : tuple of int or MacroUnit
        The constituents: the index of each micro unit, and each macro unit itself. No
        two can have a micro constituent in common, and all must have the same
        :attr:`micro_grain`.
    update_grain : int
        The update grain, at least 1.
    mapping : tuple of int
        The mapping, as a 0 or 1 for each sequence of constituent states. Both must
        occur. :func:`coarse_grain` and :func:`blackbox` make the two usual kinds. The
        entry at index i is for the sequence given by the binary digits of i, least
        significant first: the state of each constituent, in order, at the oldest
        update, then at the next update, and so on.
    background_apportionment : tuple of int, optional
        The indices of the background units apportioned to this unit. By default, there
        are none.

    Raises
    ------
    ValueError
        If two constituents have a micro constituent in common or a different micro
        grain, if the mapping has the wrong length or only one value, or if an
        apportioned background unit is also a micro constituent.
    TypeError
        If a constituent is neither an integer nor a MacroUnit.

    Notes
    -----
    Micro units outside the system are its *background*. In the course of several micro
    updates, a background unit can pass the effect of one macro unit on to another. So
    that no effect is counted twice, each background unit can be apportioned to only one
    macro unit of a system. It then responds only to the micro constituents of that unit
    and to the background units apportioned to it (Eq. 29). A background unit that is
    not apportioned passes nothing on, because its inputs are replaced by noise (Eq.
    28). In a system whose units all have a micro grain of 1, apportionment makes no
    difference to the TPMs.

    Examples
    --------
    A unit that is 1 when both of its constituents are:

    >>> unit = MacroUnit((0, 1), update_grain=1, mapping=coarse_grain(2, [2]))
    >>> unit.mapping
    (0, 0, 0, 1)
    >>> unit.state_from([(1, 0)])
    0
    """

    constituents: tuple[MacroUnit | int, ...]
    update_grain: int
    mapping: tuple[int, ...]
    background_apportionment: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not set(self.mapping) <= {0, 1}:
            raise ValueError("mapping entries must be 0 or 1")
        # NumPy integers can overflow, and are not of the types that a file declares.
        constituents = tuple(
            c
            if isinstance(c, MacroUnit)
            else as_integer("a constituent that is not a MacroUnit", c, minimum=0)
            for c in self.constituents
        )
        background = tuple(
            as_integer("an apportioned background unit", index, minimum=0)
            for index in self.background_apportionment
        )
        update_grain = as_integer("update_grain", self.update_grain, minimum=1)
        object.__setattr__(self, "constituents", constituents)
        object.__setattr__(self, "update_grain", update_grain)
        object.__setattr__(self, "mapping", tuple(map(int, self.mapping)))
        object.__setattr__(self, "background_apportionment", background)
        if not self.constituents:
            raise ValueError("a macro unit requires at least one constituent")
        micro_sets = []
        grains = set()
        for c in self.constituents:
            if isinstance(c, MacroUnit):
                micro_sets.append(set(c.micro_constituents))
                grains.add(c.micro_grain)
            else:
                micro_sets.append({c})
                grains.add(1)
        union: set[int] = set()
        for s in micro_sets:
            if union & s:
                raise ValueError(
                    "constituents overlap in their micro constituents: "
                    f"{sorted(union & s)}"
                )
            union |= s
        if len(grains) > 1:
            raise ValueError(
                f"constituents must share a single micro grain; got {sorted(grains)}"
            )
        expected = 2 ** (len(self.constituents) * self.update_grain)
        if len(self.mapping) != expected:
            raise ValueError(
                f"mapping must have {expected} entries for "
                f"{len(self.constituents)} constituents at update grain "
                f"{self.update_grain}; got {len(self.mapping)}"
            )
        if 0 not in self.mapping or 1 not in self.mapping:
            raise ValueError("mapping must produce both macro states")
        apportionment = self.background_apportionment
        if len(set(apportionment)) != len(apportionment):
            raise ValueError(f"duplicate background apportionment: {apportionment}")
        if set(apportionment) & union:
            raise ValueError(
                "background apportionment overlaps the unit's micro "
                f"constituents: {sorted(set(apportionment) & union)}"
            )

    @cached_property
    def micro_constituents(self) -> tuple[int, ...]:
        """Uᴶ, the indices of the micro units that the unit is ultimately made of.

        They are in increasing order.
        """
        out: set[int] = set()
        for c in self.constituents:
            if isinstance(c, MacroUnit):
                out |= set(c.micro_constituents)
            else:
                out.add(c)
        return tuple(sorted(out))

    @cached_property
    def constituent_micro_grain(self) -> int:
        """The number of micro updates in one update of the constituents."""
        first = self.constituents[0]
        return first.micro_grain if isinstance(first, MacroUnit) else 1

    @cached_property
    def micro_grain(self) -> int:
        """τ_J, the number of micro updates in one update of the unit.

        It is the update grain of the unit times the micro grain of its constituents.
        """
        return self.update_grain * self.constituent_micro_grain

    def state_from(self, history) -> int:
        """Return the state of the unit, given the recent states of its micro units.

        See Marshall et al. (2026), Eq. 22.

        Parameters
        ----------
        history : sequence of tuple of int
            The last :attr:`micro_grain` states, oldest first. Each one gives the state,
            0 or 1, of every unit in :attr:`micro_constituents`, in that order.

        Returns
        -------
        int
            The state, 0 or 1.

        Raises
        ------
        ValueError
            If ``history`` has another length, or one of its entries is not such a
            state.
        """
        history = tuple(tuple(s) for s in history)
        if len(history) != self.micro_grain:
            raise ValueError(
                f"history must have {self.micro_grain} entries; got {len(history)}"
            )
        n = len(self.micro_constituents)
        for s in history:
            if len(s) != n or not set(s) <= {0, 1}:
                raise ValueError(
                    f"each history state must be a binary tuple of length {n}; got {s}"
                )
        position = {u: i for i, u in enumerate(self.micro_constituents)}
        child_grain = self.constituent_micro_grain
        digits = []
        for k in range(self.update_grain):
            window = history[k * child_grain : (k + 1) * child_grain]
            for c in self.constituents:
                if isinstance(c, MacroUnit):
                    sub = tuple(
                        tuple(s[position[u]] for u in c.micro_constituents)
                        for s in window
                    )
                    digits.append(c.state_from(sub))
                else:
                    # micro constituents imply child_grain == 1
                    digits.append(window[0][position[c]])
        return self.mapping[state2le_index(digits)]

    @cached_property
    def _nested_units(self) -> tuple[MacroUnit, ...]:
        """All macro units inside this one, each after those inside it, then this one."""
        inner = (c._nested_units for c in self.constituents if isinstance(c, MacroUnit))
        return (*chain(*inner), self)

    def _state_tables(self, n: int) -> list[tuple[NDArray[np.int64], tuple[int, ...]]]:
        """Return tables that give the unit's state for each sequence of micro states.

        There is one table for the unit's mapping, and one for that of each nested unit
        at each update that matters. An entry is 1 if the mapping leads from the states
        of the constituents to the state on the last axis, and 0 otherwise. States that
        make no difference have no axis.

        Parameters
        ----------
        n : int
            The number of micro units in the substrate.

        Returns
        -------
        list of tuple
            Each table with the labels of its axes, in ascending order. After ``t`` micro
            updates, the state of micro unit ``i`` has the label ``t * m + i``, and that
            of the k-th nested unit has the label ``t * m + n + k``, where ``m`` is ``n``
            plus the number of nested units. The unit itself comes last.
        """
        nested = self._nested_units
        stride = n + len(nested)
        tables = []

        def add(unit: MacroUnit, time: int) -> int:
            """Add the tables for the state of ``unit`` after ``time`` micro updates."""
            grain = unit.constituent_micro_grain
            times = range(time - unit.micro_grain + grain, time + 1, grain)
            shape = (2,) * (len(unit.constituents) * unit.update_grain)
            on = np.reshape(unit.mapping, shape, order="F")
            labels = []
            for axis, (t, c) in enumerate(product(times, unit.constituents)):
                first = on.take([0], axis)
                if np.array_equal(first, on.take([1], axis)):
                    on = first  # The state makes no difference.
                elif isinstance(c, MacroUnit):
                    labels.append(add(c, t))
                else:
                    labels.append(t * stride + c)
            on = on.squeeze().transpose(np.argsort(labels))
            label = time * stride + n + nested.index(unit)
            tables.append((np.stack([1 - on, on], axis=-1), (*sorted(labels), label)))
            return label

        add(self, self.micro_grain)
        return tables

    @cached_property
    def micro_mapping(self) -> tuple[int, ...]:
        """g_J, the mapping from the states of the micro units to that of the unit.

        It combines ``mapping`` with the mappings of the constituents (Marshall et
        al. 2026, Eq. 15). Its entries are in the same order as those of
        ``mapping``, with the micro constituents in place of the constituents and
        micro updates in place of their updates. A unit with n micro constituents has
        2^(n·τ_J) entries.
        """
        n = len(self.micro_constituents)
        return tuple(
            self.state_from(batched(states, n, strict=True))
            for states in all_states(n * self.micro_grain)
        )

    @cached_property
    def _micro_terms(self) -> tuple[tuple[int, ...], int, tuple, tuple[int, ...]]:
        """(Uᴶ, τ_J, g_J): the unit in terms of its micro units and their updates.

        The TPMs of a system depend on its units only through these and their background
        apportionment (Marshall et al. 2026, Eqs. 26-40). They are the same for a unit
        however it is divided into constituents, and whichever of its states is called 1.

        g_J is given as the micro states that make a difference to it, each as an update
        and a micro unit, and its values for them.
        """
        n = self.micro_constituents[-1] + 1
        tables = self._state_tables(n)
        stride = n + len(self._nested_units)
        micro = {u for _, labels in tables for u in labels if u % stride < n}
        table, (*labels, _) = marginalization._multiply(
            marginalization._eliminate(tables, {*micro, tables[-1][1][-1]})
        )
        sites = tuple(divmod(u, stride) for u in labels)
        values = _canonical_table(tuple(table[..., 1].ravel().tolist()))
        return self.micro_constituents, self.micro_grain, sites, values


def micro_unit(index: int, background_apportionment=()) -> MacroUnit:
    """Represent a micro unit as a MacroUnit.

    Use it for the micro units of a system that also has macro units.

    Parameters
    ----------
    index : int
        The index of the micro unit in the substrate.
    background_apportionment : tuple of int, optional
        The background units apportioned to it (see :class:`MacroUnit`). By default,
        there are none.

    Returns
    -------
    MacroUnit
        A unit with an update grain of 1 whose only constituent is the micro unit. Its
        state is the state of the micro unit.
    """
    return MacroUnit(
        constituents=(index,),
        update_grain=1,
        mapping=(0, 1),
        background_apportionment=background_apportionment,
    )


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be >= 1; got {number}")
    return number


def coarse_grain(num_constituents: int, on_counts) -> tuple[int, ...]:
    """Make a mapping by which a unit's state depends on how many constituents are 1.

    This is *coarse-graining*. The mapping is for a unit with an update grain of 1.

    Parameters
    ----------
    num_constituents : int
        The number of constituents of the unit.
    on_counts : iterable of int
        The unit is 1 when the number of its constituents that are 1 is among these.

    Returns
    -------
    tuple of int
        The mapping, for the ``mapping`` argument of :class:`MacroUnit`.

    Raises
    ------
    ValueError
        If ``num_constituents`` is not a positive integer, or if a count is not
        an integer between 0 and ``num_constituents``.

    Examples
    --------
    The mapping of a unit that is 1 when at least one of its two constituents is:

    >>> coarse_grain(2, [1, 2])
    (0, 1, 1, 1)
    """
    num_constituents = _validate_positive_int("num_constituents", num_constituents)
    raw_counts = tuple(on_counts)
    if any(
        isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral)
        for count in raw_counts
    ):
        raise ValueError(
            f"on_counts must be integers in 0..{num_constituents}; got {raw_counts}"
        )
    on_counts = frozenset(int(count) for count in raw_counts)
    if not on_counts <= set(range(num_constituents + 1)):
        raise ValueError(
            f"on_counts must be counts in 0..{num_constituents}; got {sorted(on_counts)}"
        )
    return tuple(int(sum(state) in on_counts) for state in all_states(num_constituents))


def blackbox(
    num_constituents: int, update_grain: int, output_constituents
) -> tuple[int, ...]:
    """Make a mapping by which a unit's state depends only on its output constituents.

    This is *black-boxing*. The unit is 1 when all the output constituents are 1 at the
    last update. The mapping ignores the other constituents and the earlier updates.

    Parameters
    ----------
    num_constituents : int
        The number of constituents of the unit.
    update_grain : int
        The update grain of the unit.
    output_constituents : iterable of int
        The output constituents, by position among the constituents, starting at 0.

    Returns
    -------
    tuple of int
        The mapping, for the ``mapping`` argument of :class:`MacroUnit`.

    Raises
    ------
    ValueError
        If ``num_constituents`` or ``update_grain`` is not a positive integer, or if
        ``output_constituents`` is empty, has repeats, contains a non-integer or
        boolean, or has a position that does not exist.

    Examples
    --------
    The mapping of a unit that is 1 when the first of its two constituents is:

    >>> blackbox(2, 1, [0])
    (0, 1, 0, 1)
    """
    num_constituents = _validate_positive_int("num_constituents", num_constituents)
    update_grain = _validate_positive_int("update_grain", update_grain)
    raw_outputs = tuple(output_constituents)
    if any(isinstance(output, (bool, np.bool_)) for output in raw_outputs):
        raise ValueError(
            "output_constituents must be integer local indices, not bool; "
            f"got {raw_outputs}"
        )
    if any(not isinstance(output, Integral) for output in raw_outputs):
        raise ValueError(
            f"output_constituents must be integer local indices; got {raw_outputs}"
        )
    outputs = tuple(int(output) for output in raw_outputs)
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError(
            f"output_constituents must be nonempty and unique; got {outputs}"
        )
    if not set(outputs) <= set(range(num_constituents)):
        raise ValueError(
            f"output_constituents must be local indices in "
            f"0..{num_constituents - 1}; got {outputs}"
        )
    last = (update_grain - 1) * num_constituents
    return tuple(
        int(all(states[last + output] for output in outputs))
        for states in all_states(num_constituents * update_grain)
    )
