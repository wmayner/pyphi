"""Macro unit value objects (Marshall et al. 2026, Eq. 12).

A macro unit ``J = (U^J, V^J, tau'_J, g'_J, W^J)`` is specified by its
direct constituents ``V^J`` (micro unit indices or meso ``MacroUnit``
objects), an update grain ``tau'_J`` counted in constituent updates, a
state mapping ``g'_J``, and a background apportionment ``W^J``. The
micro constituents ``U^J`` are derived recursively.

Truth-table indexing convention: the mapping is a flat tuple over the
joint sequence-states of the direct constituents. Within an update the
first constituent varies fastest (little-endian, matching pyphi's state
convention); updates are ordered oldest first, with newer updates
varying slower.

All index arithmetic is mixed-radix, keyed to per-constituent alphabet
tuples. Binary alphabets are enforced by validation at both the micro
and macro level.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import cached_property

from pyphi.serializable import Serializable


def _mixed_radix_index(digits, radices):
    """Index of mixed-radix ``digits``; the first digit varies fastest."""
    index = 0
    for digit, radix in zip(reversed(digits), reversed(radices), strict=True):
        if not 0 <= digit < radix:
            raise ValueError(f"digit {digit} out of range for radix {radix}")
        # A NumPy digit can narrow the entire accumulated index.
        index = index * radix + int(digit)
    return index


def _mixed_radix_digits(index, radices):
    """Digits of ``index`` in mixed radix; the first digit varies fastest."""
    digits = []
    for radix in radices:
        digits.append(index % radix)
        index //= radix
    return tuple(digits)


@dataclass(frozen=True)
class MacroUnit(Serializable):
    """A macro unit ``J = (U^J, V^J, tau'_J, g'_J, W^J)`` (Eq. 12).

    Parameters
    ----------
    constituents : tuple[MacroUnit | int, ...]
        Direct constituents ``V^J`` — micro unit indices or meso
        ``MacroUnit`` objects. Order fixes the truth-table digit order.
    update_grain : int
        ``tau'_J`` — constituent updates per unit update.
    mapping : tuple[int, ...]
        ``g'_J`` as a flat truth table of 0/1 entries over the
        ``prod(alphabets) ** update_grain`` joint sequence-states of the
        constituents (see module docstring for digit order).
    background_apportionment : tuple[int, ...]
        ``W^J`` — universe indices apportioned to this unit.
    """

    constituents: tuple[MacroUnit | int, ...]
    update_grain: int
    mapping: tuple[int, ...]
    background_apportionment: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "constituents", tuple(self.constituents))
        object.__setattr__(self, "mapping", tuple(self.mapping))
        # Composed grains and preimage counts can overflow a NumPy scalar.
        object.__setattr__(self, "update_grain", operator.index(self.update_grain))
        object.__setattr__(
            self,
            "background_apportionment",
            tuple(self.background_apportionment),
        )
        if not self.constituents:
            raise ValueError("a macro unit requires at least one constituent")
        if self.update_grain < 1:
            raise ValueError(f"update grain must be >= 1; got {self.update_grain}")
        micro_sets = []
        grains = set()
        for c in self.constituents:
            if isinstance(c, MacroUnit):
                micro_sets.append(set(c.micro_constituents))
                grains.add(c.micro_grain)
            elif isinstance(c, int) and not isinstance(c, bool):
                if c < 0:
                    raise ValueError(f"negative micro unit index: {c}")
                micro_sets.append({c})
                grains.add(1)
            else:
                raise TypeError(f"constituents must be ints or MacroUnits; got {c!r}")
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
        expected = 1
        for size in self.constituent_alphabet_sizes:
            expected *= size
        expected **= self.update_grain
        if len(self.mapping) != expected:
            raise ValueError(
                f"mapping must have {expected} entries for "
                f"{len(self.constituents)} constituents at update grain "
                f"{self.update_grain}; got {len(self.mapping)}"
            )
        if not set(self.mapping) <= {0, 1}:
            raise ValueError("mapping entries must be 0 or 1")
        if 0 not in self.mapping or 1 not in self.mapping:
            raise ValueError("mapping must produce both macro states")
        apportionment = self.background_apportionment
        if any(i < 0 for i in apportionment):
            raise ValueError(
                "negative background apportionment index: "
                f"{sorted(i for i in apportionment if i < 0)}"
            )
        if len(set(apportionment)) != len(apportionment):
            raise ValueError(f"duplicate background apportionment: {apportionment}")
        if set(apportionment) & union:
            raise ValueError(
                "background apportionment overlaps the unit's micro "
                f"constituents: {sorted(set(apportionment) & union)}"
            )

    @property
    def alphabet_size(self) -> int:
        """Number of unit states (binary)."""
        return 2

    @cached_property
    def constituent_alphabet_sizes(self) -> tuple[int, ...]:
        """Alphabet size of each direct constituent."""
        return tuple(
            c.alphabet_size if isinstance(c, MacroUnit) else 2 for c in self.constituents
        )

    @cached_property
    def micro_constituents(self) -> tuple[int, ...]:
        """``U^J``: the sorted union of micro constituents."""
        out: set[int] = set()
        for c in self.constituents:
            if isinstance(c, MacroUnit):
                out |= set(c.micro_constituents)
            else:
                out.add(c)
        return tuple(sorted(out))

    @cached_property
    def constituent_micro_grain(self) -> int:
        """The common micro grain of the direct constituents."""
        first = self.constituents[0]
        return first.micro_grain if isinstance(first, MacroUnit) else 1

    @cached_property
    def micro_grain(self) -> int:
        """``tau_J``: micro updates spanned by one update of this unit."""
        return self.update_grain * self.constituent_micro_grain

    def state_from(self, history) -> int:
        """The unit's state given a micro-state window of ``U^J`` (Eq. 22).

        Parameters
        ----------
        history : sequence of tuple[int, ...]
            Sequence of length :attr:`micro_grain` of micro states of
            ``U^J`` (each a tuple of 0/1 values ordered by ascending
            micro index), oldest first.

        Returns
        -------
        int
            The macro state ``j = g_J`` applied to the window.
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
        radices = self.constituent_alphabet_sizes * self.update_grain
        return self.mapping[_mixed_radix_index(tuple(digits), radices)]

    @cached_property
    def _step_classes(self) -> tuple[int, ...] | None:
        """Joint constituent letter of each micro state when it shortens a history.

        Each constituent must read just one frame. The letter uses the
        supplied constituent order even when their micro indices interleave.
        """
        if (
            self.update_grain == 1
            or self.constituent_micro_grain != 1
            or len(self.constituents) == len(self.micro_constituents)
            or self._final_mapping is not None
        ):
            return None
        return self._constituent_letters()

    @cached_property
    def _final_mapping(self) -> tuple[int, ...] | None:
        """Output by final micro state if this whole hierarchy reads only that frame."""
        if self.micro_grain == 1:
            return self.micro_mapping
        # All older digits vary faster than the final constituent letter.
        width = len(self.mapping) // (1 << len(self.constituents))
        final = self.mapping[::width]
        if any(v != final[i // width] for i, v in enumerate(self.mapping)):
            return None
        if self.constituents == self.micro_constituents:
            return final
        letters = self._constituent_letters()
        if letters is None:
            return None
        return tuple(final[a] for a in letters)

    def _constituent_letters(self) -> tuple[int, ...] | None:
        """Compose the constituents' final-state maps in local digit order."""
        positions = {u: i for i, u in enumerate(self.micro_constituents)}
        letters = [0] * (1 << len(positions))
        for j, child in enumerate(self.constituents):
            if isinstance(child, MacroUnit):
                indices = tuple(positions[u] for u in child.micro_constituents)
                values = child._final_mapping
                if values is None:
                    return None
            else:
                indices = (positions[child],)
                values = (0, 1)
            for state in range(len(letters)):
                local = sum(((state >> u) & 1) << k for k, u in enumerate(indices))
                letters[state] |= int(values[local]) << j
        return tuple(letters)

    @cached_property
    def micro_mapping(self) -> tuple[int, ...]:
        """``g_J``: the composed truth table over micro windows (Eq. 15).

        Indexed with the same convention as :attr:`mapping`, with the
        micro constituents of ``U^J`` in ascending order as the
        within-update digits.
        """
        n = len(self.micro_constituents)
        tau = self.micro_grain
        radices = (2,) * (n * tau)
        table = []
        for index in range(2 ** (n * tau)):
            digits = _mixed_radix_digits(index, radices)
            history = tuple(digits[t * n : (t + 1) * n] for t in range(tau))
            table.append(self.state_from(history))
        return tuple(table)


def micro_unit(index: int, background_apportionment=()) -> MacroUnit:
    """An identity macro unit over a single micro unit."""
    return MacroUnit(
        constituents=(index,),
        update_grain=1,
        mapping=(0, 1),
        background_apportionment=background_apportionment,
    )


def coarse_grain(num_constituents: int, on_counts) -> tuple[int, ...]:
    """A coarse-graining truth table (update grain 1).

    The macro state is 1 when the number of ON constituents is in
    ``on_counts``.
    """
    num_constituents = operator.index(num_constituents)
    on_counts = frozenset(on_counts)
    if not on_counts <= set(range(num_constituents + 1)):
        raise ValueError(
            f"on_counts must be counts in 0..{num_constituents}; got {sorted(on_counts)}"
        )
    radices = (2,) * num_constituents
    return tuple(
        1 if sum(_mixed_radix_digits(i, radices)) in on_counts else 0
        for i in range(2**num_constituents)
    )


def blackbox(
    num_constituents: int, update_grain: int, output_constituents
) -> tuple[int, ...]:
    """A black-boxing truth table.

    The macro state is 1 when every designated output constituent is ON
    at the final update of the window; all other constituents and
    updates are ignored.
    """
    num_constituents = operator.index(num_constituents)
    update_grain = operator.index(update_grain)
    outputs = tuple(output_constituents)
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError(
            f"output_constituents must be nonempty and unique; got {outputs}"
        )
    if not set(outputs) <= set(range(num_constituents)):
        raise ValueError(
            f"output_constituents must be local indices in "
            f"0..{num_constituents - 1}; got {outputs}"
        )
    radices = (2,) * (num_constituents * update_grain)
    table = []
    for i in range(2 ** (num_constituents * update_grain)):
        digits = _mixed_radix_digits(i, radices)
        final = digits[(update_grain - 1) * num_constituents :]
        table.append(1 if all(final[o] for o in outputs) else 0)
    return tuple(table)
