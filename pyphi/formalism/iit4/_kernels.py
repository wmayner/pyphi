"""Per-unit factor tables for the exact IIT 4.0 partition searches.

A partition of a system, or of a mechanism and purview, changes a
probability only by replacing some inputs of some units with independent
noise. Because the units of a substrate are conditionally independent given
the previous state, the probability under any partition is a product of one
factor per unit, and the factor of a unit depends on the partition only
through the set of that unit's inputs that the partition replaces with noise.
A unit with m inputs therefore has 2ᵐ possible factors, whatever the number
of partitions. This module tabulates them, so that a partition search reads
its probabilities from tables instead of building a partitioned system for
each partition.

For a system partition θ (Albantakis et al. 2023, Eq. 15), Eqs. 17 and 18
give the partitioned effect probability as

.. math::
    p^θ_e(s' \\mid s) = \\prod_j \\frac{1}{|Ω_{X_j}|}
    \\sum_{x \\in Ω_{X_j}} p_e(s'_j \\mid x, s_{S \\setminus X_j}),

where :math:`X_j` is the set of units whose connections to unit j are
severed (Eq. 16), and likewise for the cause probability. For a partition of
a mechanism M and purview Z (Eq. 38), Eq. 39 gives the partitioned
probability as a product over parts, and each part's probability is again a
product over its units in which the mechanism units outside the part are
averaged.

The tables reproduce the general calculation. Each entry is computed by the
same operations, in the same order, as the corresponding quantity in
:mod:`pyphi.core.repertoire_algebra` evaluated on a partitioned system:
inputs are averaged one at a time in ascending unit order, and the remaining
inputs are fixed at their state.

Background units need no special treatment here. The cause and effect
conditionals of a :class:`~pyphi.system.System` already have the background
either fixed at its state or causally marginalized (Albantakis et al. 2023,
Eq. 4), according to the system's background convention, so the tables hold
only the system's own units.
"""

from __future__ import annotations

import contextlib
import functools
import math
import sys
import weakref
from collections.abc import Iterator
from collections.abc import Sequence
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.conf import config
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm import _unit_ops
from pyphi.direction import Direction
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.distribution import pointwise_mutual_information_vector
from pyphi.numerics import SMALLEST_NORMAL
from pyphi.system import System

from ._phi_terms import PhiTerms

_ENABLED: ContextVar[bool] = ContextVar("pyphi_iit4_exact_kernels", default=True)


@contextlib.contextmanager
def disabled() -> Iterator[None]:
    """Search partitions by evaluating each one on a partitioned system.

    Within this scope the system and mechanism partition searches of IIT 4.0
    do not use the factor tables of this module. Results are the same either
    way; the scope exists so that the two routes can be compared.

    Scoped to the calling thread (and to the current task under asyncio).
    Worker processes of a parallel computation are not affected.
    """
    token = _ENABLED.set(False)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def enabled() -> bool:
    """Whether the partition searches may use the factor tables."""
    return _ENABLED.get()


def subset_table(
    conditional: NDArray[np.float64], kept_state: Sequence[int]
) -> NDArray[np.float64]:
    """Tabulate a conditional over every subset of its inputs being averaged.

    Parameters
    ----------
    conditional : numpy.ndarray
        An array whose first ``m = len(kept_state)`` axes index the states
        of m inputs, in ascending unit order. Any further axes are carried
        through.
    kept_state : Sequence[int]
        The state at which each input is fixed when it is not averaged.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(2**m, ...)``. Entry ``a`` has input ``t``
        averaged uniformly over its states when bit ``t`` of ``a`` is set,
        and fixed at ``kept_state[t]`` otherwise.

    Notes
    -----
    The inputs are processed in ascending order. Each step replaces one
    input axis by two slots, the conditional at the kept state and its mean
    over the axis, so an entry with several inputs averaged is a nested mean
    taken in ascending input order. This is the order in which
    :func:`pyphi.core.tpm._unit_ops.marginalize_out` averages. The terms of each
    mean are also added in the same order, whether or not there is an output axis.

    The largest intermediate array is no larger than ``conditional``.
    """
    table = np.asarray(conditional, dtype=float)
    n_inputs = len(kept_state)
    for axis, state in enumerate(kept_state):
        if table.shape[axis] == 2:
            # Write both slots directly. Keep the axis even for a single
            # input, so the sum is always an array and can be scaled in place.
            pair = table.swapaxes(0, axis)
            table = np.empty_like(table)
            result = table.swapaxes(0, axis)
            result[0] = pair[int(state)]
            np.add(pair[:1], pair[1:], out=result[1:])
            result[1:] *= 0.5
            continue
        kept = np.take(table, state, axis=axis)
        if table.shape[axis] < _unit_ops.PAIRWISE_MIN:
            averaged = table.mean(axis=axis)
        else:
            averaged = _unit_ops.marginalize_out(table, (axis,)).squeeze(axis=axis)
        table = np.stack([kept, averaged], axis=axis)
    # Reverse the input axes so that input ``t`` is bit ``t`` of the flat
    # index (the first input is the least significant bit).
    order = (*reversed(range(n_inputs)), *range(n_inputs, table.ndim))
    return np.ascontiguousarray(
        table.transpose(order).reshape(2**n_inputs, *table.shape[n_inputs:])
    )


class FactorTables:
    """The factors of each unit of a system, for every subset of its inputs.

    Parameters
    ----------
    system : pyphi.system.System
        The system. Its partition must be the null cut.

    Attributes
    ----------
    units : tuple[int, ...]
        The system's unit indices, ascending.
    effect_inputs, cause_inputs : dict[int, tuple[int, ...]]
        For each unit, the system units that are its inputs, ascending. The two
        can differ only in a macro system.
    inputs : dict[int, tuple[int, ...]]
        The same as ``effect_inputs``.
    alphabet_sizes : tuple[int, ...]
        The number of states of each substrate unit, indexed by unit.

    Notes
    -----
    A table for a unit with m inputs has 2ᵐ entries, indexed by a bitmask in
    which bit ``t`` stands for the unit's ``t``-th input. A set bit means
    that the input is averaged (replaced by independent noise); a clear bit
    means that it is fixed at a state.

    For effects the inputs that are not averaged are fixed at the system's
    current state, and the table is indexed further by the unit's next
    state (:meth:`effect_table`). For causes the unit itself is at its
    current state and the inputs that are not averaged are fixed at a
    candidate cause state (:meth:`cause_table`).
    """

    def __init__(self, system: Any) -> None:
        self.units: tuple[int, ...] = tuple(system.unit_indices)
        self._full_system = not system.external_indices
        self.alphabet_sizes: tuple[int, ...] = tuple(
            int(k) for k in system.substrate.factored_tpm.alphabet_sizes
        )
        # Over how many background states cause probabilities are averaged (Eq. 4 of
        # Albantakis et al. 2023). Those of macro units are taken as they are.
        self.averaged_states = 1
        if type(system) is System and (
            _resolved_background_conditioning(system) == "CAUSAL_MARGINALIZATION"
        ):
            self.averaged_states = math.prod(
                self.alphabet_sizes[i] for i in system.external_indices
            )
        self.state: tuple[int, ...] = tuple(system.state)
        self.effect_inputs: dict[int, tuple[int, ...]] = {}
        self.cause_inputs: dict[int, tuple[int, ...]] = {}
        self.inputs: dict[int, tuple[int, ...]] = self.effect_inputs
        self._effect: dict[int, NDArray[np.float64]] = {}
        self._cause: dict[int, NDArray[np.float64]] = {}
        # Exact means of a unit's probabilities, by its next state (None for causes) and
        # the state of each input that is not averaged. Every mechanism can use them.
        self.means: dict[
            tuple[int, int | None, tuple[int | slice, ...]], tuple[int, int]
        ] = {}
        self.exact_means: dict[
            tuple[int, int | None, tuple[int | slice, ...]], Fraction
        ] = {}
        self._dyadic_means: dict[
            tuple[int, int | None, tuple[int | slice, ...]], tuple[int, int]
        ] = {}
        self._state_map: dict[int, int] = dict(enumerate(self.state))
        self.exact: dict[
            tuple[Direction, int, int | None], tuple[NDArray[Any], int]
        ] = {}
        self.background_weights: dict[tuple[int, ...], NDArray[np.object_] | None] = {}
        self.cause_counts: dict[int, tuple[NDArray[np.object_], int] | None] = {}
        self.cause_tails: dict[int, tuple[NDArray[np.float64], NDArray[np.int64]]] = {}
        self._effect_tables: dict[int, NDArray[np.float64]] = {}
        self._cause_key_axes: dict[int, tuple[int, ...] | None] = {}
        self._cause_tables: dict[tuple[int, tuple[int, ...]], NDArray[np.float64]] = {}
        self._unconstrained_cause: dict[int, float] = {}
        self._averaged: dict[
            tuple[tuple[int, ...], tuple[int, ...], bool], NDArray[np.intp]
        ] = {}
        # Filled by pyphi.formalism.iit4._dependence: the sources that each
        # unit depends on for every retained subset of its inputs, and the
        # candidate purviews of the last mechanism asked about.
        self.dependence: dict[
            tuple[Direction, int], tuple[tuple[int, ...], NDArray[np.int64] | None]
        ] = {}
        self.candidates: dict[
            Direction,
            tuple[tuple[int, ...], tuple[tuple[tuple[int, ...], ...], bool]],
        ] = {}
        from pyphi.core import repertoire_algebra as ra

        extracted = ra.compact_unit_factors(system)
        if extracted is not None:
            # Compact per-unit factors avoid NumPy's 64-axis limit so sparse
            # systems scale past 63 units (full-substrate or conditioned bg).
            tables, inputs = extracted
            for unit in self.units:
                eff = tables[unit]
                inps = inputs[unit]
                self.effect_inputs[unit] = inps
                self.cause_inputs[unit] = inps
                self._effect[unit] = eff
                self._cause[unit] = eff[..., self.state[unit]]
            if not supports(system):
                self._keep_cause_tails(system)
            return

        if len(self.alphabet_sizes) > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE:
            directional = ra.compact_directional_unit_factors(system)
            if directional is not None:
                eff_tables, eff_inputs, cause_tables, cause_inputs = directional
                for unit in self.units:
                    self.effect_inputs[unit] = eff_inputs[unit]
                    self.cause_inputs[unit] = cause_inputs[unit]
                    self._effect[unit] = eff_tables[unit]
                    self._cause[unit] = cause_tables[unit][..., self.state[unit]]
                self._keep_cause_tails(system)
                return

        nodes = system._index2unit
        for unit in self.units:
            node = nodes[unit]
            effect = node.effect_marginal
            cause = node.cause_marginal[..., node.state]
            # An axis of size one is a unit that is not an input, or a
            # background unit that is already fixed or marginalized. Macro
            # systems can have distinct cause and effect input sets because
            # their cause and effect background conventions differ.
            eff_in = tuple(i for i in self.units if effect.shape[i] != 1)
            cause_in = tuple(i for i in self.units if cause.shape[i] != 1)
            eff_sizes = [self.alphabet_sizes[i] for i in eff_in]
            cause_sizes = [self.alphabet_sizes[i] for i in cause_in]
            self.effect_inputs[unit] = eff_in
            self.cause_inputs[unit] = cause_in
            self._effect[unit] = effect.reshape(*eff_sizes, effect.shape[-1])
            self._cause[unit] = cause.reshape(cause_sizes)

        self._keep_cause_tails(system)

    @functools.cached_property
    def exact_products(self) -> bool:
        """Whether every partition probability is represented without rounding.

        This holds when the system is a whole substrate of at most seven deterministic
        binary units. Each uniform mean has at most one denominator bit per input, and
        the sum of those widths bounds every partial and final product, whatever the
        grouping.
        """
        return (
            self._full_system
            and len(self.units) <= 7
            and not self.cause_tails
            and all(k == 2 for k in self.alphabet_sizes)
            and all(
                np.all((f == 0) | (f == 1))
                for f in (*self._effect.values(), *self._cause.values())
            )
        )

    @functools.cached_property
    def max_roundings(self) -> int:
        """The largest number of rounded operations that a factor goes through."""
        # It is averaged over the states of each unit at most once, and halving a sum of
        # two is exact.
        most = sum(1 if size == 2 else size for size in self.alphabet_sizes)
        n = self.averaged_states
        if n > 1:
            # The weight of a background state is a sum of products. Each unit has a
            # factor in it, and its states are summed over. Both are scaled and
            # multiplied into the rest. The weights are added up, on their own and with
            # the probabilities. NumPy adds up to 128 numbers in eight running sums,
            # and more of them in pairs of blocks.
            most += sum(size + 3 for size in self.alphabet_sizes)
            most += 3 * min(n - 1, 24 + n.bit_length()) + 2
        return most

    def _keep_cause_tails(self, system: Any) -> None:
        """Keep cause factors that rounding could lose, as mantissas and exponents."""
        from pyphi.core import repertoire_algebra as ra

        if getattr(system, "_cause_tails", None) or not supports(system):
            for u in self.units:
                extra = ra._cause_tail(system, u, self.state[u])
                if extra is not None:
                    m, e, inputs = extra
                    assert inputs == self.cause_inputs[u]
                    self.cause_tails[u] = m, e

    def cause_subset_powers(
        self, unit: int, kept: tuple[int, ...]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Tabulate the cause factors of a unit as separate mantissas and exponents.

        Used where an average is too small for a float. The entries are those of
        :meth:`cause_table`, and ``kept`` is the state of each of the unit's inputs.
        """
        from pyphi.core.tpm.marginalization import _frexp_sum

        m, e = self.cause_tails[unit]
        for axis, value in enumerate(kept):
            sums, shifts = _frexp_sum(m, e, axis)
            means, carry = np.frexp(sums / m.shape[axis])
            m = np.stack((np.take(m, value, axis), means), axis)
            e = np.stack((np.take(e, value, axis), shifts + carry), axis)
        return m.ravel(order="F"), e.ravel(order="F")

    def effect_table(self, unit: int) -> NDArray[np.float64]:
        """Return the effect factors of a unit.

        Parameters
        ----------
        unit : int
            A unit of the system.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(2**m, k)`` for a unit with m inputs and k
            states. Entry ``[a, x]`` is the probability that the unit is
            next in state ``x``, with the inputs in ``a`` averaged and the
            others fixed at the system's current state.
        """
        table = self._effect_tables.get(unit)
        if table is None:
            kept = [self.state[i] for i in self.effect_inputs[unit]]
            table = subset_table(self._effect[unit], kept)
            self._effect_tables[unit] = table
        return table

    def cause_table(self, unit: int, kept_state: tuple[int, ...]) -> NDArray[np.float64]:
        """Return the cause factors of a unit.

        Parameters
        ----------
        unit : int
            A unit of the system.
        kept_state : tuple[int, ...]
            A state for each of the unit's inputs, in the order of
            ``cause_inputs[unit]``.

        Returns
        -------
        numpy.ndarray
            An array of length ``2**m`` for a unit with m inputs. Entry
            ``a`` is the probability of the unit's current state, with the
            inputs in ``a`` averaged and the others fixed at ``kept_state``.
        """
        # A dense declaration can hide a sparse likelihood. If the two
        # slices are bitwise identical, every earlier binary mean leaves
        # them identical and every later mean sees the same inputs. Drop
        # such axes only from the cache key, never from the mask or table.
        # Below eight inputs even 128 distinct binary tables fit in 128 KiB.
        key_state = kept_state
        if len(kept_state) >= 8:
            axes = self._cause_key_axes
            if unit not in axes:
                raw = self._cause[unit]
                varying = None
                if all(k == 2 for k in raw.shape):
                    compact = _dyadic.compact(raw.view(np.uint64))
                    if compact.shape != raw.shape:
                        varying = tuple(i for i, k in enumerate(compact.shape) if k > 1)
                axes[unit] = varying
            active = axes[unit]
            if active is not None:
                key_state = tuple(kept_state[i] for i in active)
        key = unit, key_state
        table = self._cause_tables.get(key)
        if table is None:
            table = subset_table(self._cause[unit], kept_state)
            self._cause_tables[key] = table
        return table

    def cause_likelihood(self, unit: int) -> NDArray[np.float64]:
        """Return the probability of a unit's current state given each input state.

        Parameters
        ----------
        unit : int
            A unit of the system.

        Returns
        -------
        numpy.ndarray
            One axis per unit in ``cause_inputs[unit]``, indexed by its state at the
            previous time.
        """
        return self._cause[unit]

    def effect_likelihood(self, unit: int, next_state: int) -> NDArray[np.float64]:
        """Return the probability of one next state of a unit given each input state.

        Parameters
        ----------
        unit : int
            A unit of the system.
        next_state : int
            The next state of ``unit``.

        Returns
        -------
        numpy.ndarray
            One axis per unit in ``effect_inputs[unit]``, indexed by its current
            state.
        """
        return self._effect[unit][..., next_state]

    def unconstrained_effect(self, unit: int) -> NDArray[np.float64]:
        """Return the probability of each next state of a unit, all inputs averaged.

        At the specified state it is column 0 of :meth:`intact_factors`.
        """
        return self.effect_table(unit)[-1]

    def unconstrained_cause(self, unit: int) -> float:
        """Return the probability of a unit's current state, all inputs averaged.

        It is column 0 of :meth:`intact_factors`.
        """
        val = self._unconstrained_cause.get(unit)
        if val is None:
            zeros = (0,) * len(self.cause_inputs[unit])
            val = float(self.cause_table(unit, zeros)[-1])
            self._unconstrained_cause[unit] = val
        return val

    def averaged_inputs(
        self,
        unit: int,
        over: Sequence[int],
        *,
        severed: bool,
        direction: Direction = Direction.EFFECT,
    ) -> NDArray[np.intp]:
        """Map subsets of ``over`` to the inputs of ``unit`` they average.

        Parameters
        ----------
        unit : int
            A unit of the system.
        over : Sequence[int]
            Distinct units of the system. A subset of them is a bitmask in
            which bit ``p`` stands for ``over[p]``.
        severed : bool
            If true, a subset lists the units whose connection to ``unit``
            is severed: those inputs are averaged and every other input is
            kept. If false, a subset lists the units whose connection to
            ``unit`` is intact: every input outside the subset is averaged,
            including inputs that are not in ``over``.
        direction : Direction, optional
            Whether to use ``effect_inputs[unit]``, the default, or
            ``cause_inputs[unit]``.

        Returns
        -------
        numpy.ndarray
            For each of the ``2**len(over)`` subsets, the index into the
            unit's table (a bitmask over the unit's inputs for ``direction``).
        """
        inputs = (
            self.effect_inputs[unit]
            if direction == Direction.EFFECT
            else self.cause_inputs[unit]
        )
        key = (inputs, tuple(over), severed)
        cached = self._averaged.get(key)
        if cached is not None:
            return cached
        subsets = np.arange(2 ** len(over), dtype=np.intp)
        position = {other: p for p, other in enumerate(over)}
        named = np.zeros_like(subsets)
        for bit, source in enumerate(inputs):
            if source in position:
                named |= ((subsets >> position[source]) & 1) << bit
        averaged = named if severed else (2 ** len(inputs) - 1) ^ named
        averaged.setflags(write=False)
        self._averaged[key] = averaged
        return averaged

    def system_likelihood(
        self, unit: int, direction: Direction, specified: dict[int, int]
    ) -> tuple[NDArray[np.float64], tuple[int, ...], tuple[int, ...]]:
        """Return a unit's unaveraged probabilities, its inputs and the inputs' states.

        The inputs are at the current state for effects and at the state in
        ``specified`` for causes. For effects ``specified`` gives the unit's next state.
        """
        if direction == Direction.CAUSE:
            inputs = self.cause_inputs[unit]
            raw = self.cause_likelihood(unit)
            return raw, inputs, tuple(specified[i] for i in inputs)
        inputs = self.effect_inputs[unit]
        raw = self.effect_likelihood(unit, specified[unit])
        return raw, inputs, tuple(self.state[i] for i in inputs)

    def intact_factors(
        self,
        direction: Direction,
        mechanism: Sequence[int],
        purview: Sequence[int],
        purview_state: Sequence[int],
        *,
        rescale: bool = False,
    ) -> NDArray[np.float64]:
        """Tabulate each target's factor for every set of sources that it keeps.

        The sources are the units at the earlier end of the connections, which are the
        mechanism for effects and the purview for causes. The targets are the units at
        the later end.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        mechanism : Sequence[int]
            The mechanism units, ascending.
        purview : Sequence[int]
            The purview units, ascending. For the whole system, both are its units.
        purview_state : Sequence[int]
            The specified state of the purview, one entry per purview unit.
        rescale : bool, optional
            Whether to multiply the factors of each target by a power of two that
            brings the largest of its probabilities close to one. Ratios between them
            stay the same, and very small ones are not rounded.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(targets, 2**sources)``. For effects, entry ``[p, a]``
            is the probability that purview unit ``purview[p]`` takes its specified
            state when only the mechanism units in ``a`` keep their connection to it
            (bit ``q`` of ``a`` stands for ``mechanism[q]``). For causes, entry
            ``[q, b]`` is the probability of the current state of mechanism unit
            ``mechanism[q]`` when only the purview units in ``b`` keep their connection
            to it.

        Notes
        -----
        Every input that does not keep its connection is averaged, whether or not it is
        one of the sources. A part of a partition of a mechanism and a purview
        (Albantakis et al. 2023, Eq. 38) with mechanism part ``a`` and purview part
        ``b`` contributes the product of entries ``[p, a]`` over the purview units p in
        ``b`` for effects (Eq. 39), and the product of entries ``[q, b]`` over the
        mechanism units q in ``a`` for causes. Over a partition of the system, the
        product of one entry per unit is the partitioned probability of Eqs. 17 and 18.
        """
        sources, targets = direction.order(mechanism, purview)
        state_of = dict(zip(purview, purview_state, strict=True))
        factors = np.empty((len(targets), 2 ** len(sources)))
        for row, unit in enumerate(targets):
            averaged = self.averaged_inputs(
                unit, sources, severed=False, direction=direction
            )
            if rescale:
                table = self._rescaled_table(direction, unit, state_of)
            elif direction == Direction.EFFECT:
                table = self.effect_table(unit)[:, state_of[unit]]
            else:
                # Inputs outside the purview are always averaged, so the state
                # at which they would be kept is never read.
                kept = tuple([state_of.get(i, 0) for i in self.cause_inputs[unit]])
                table = self.cause_table(unit, kept)
            factors[row] = table[averaged]
        return factors

    def _rescaled_table(
        self, direction: Direction, unit: int, specified: dict[int, int]
    ) -> NDArray[np.float64]:
        """Return a unit's factors times a power of two (:meth:`intact_factors`)."""
        if direction == Direction.EFFECT:
            kept = tuple([self.state[i] for i in self.effect_inputs[unit]])
            raw = self.effect_likelihood(unit, specified[unit])
        else:
            kept = tuple([specified.get(i, 0) for i in self.cause_inputs[unit]])
            raw = self.cause_likelihood(unit)
            if unit in self.cause_tails:
                m, e = self.cause_subset_powers(unit, kept)
                peak = int(e[m > 0].max()) if m.any() else 0
                return np.ldexp(m, np.where(m > 0, e - peak, 0))
        shift = max(0, -math.frexp(float(raw.max()))[1])
        return subset_table(np.ldexp(raw, shift), kept)


MAX_EXACT_MEANS = 1 << 16
"""Number of exact means to keep for a system."""

_EVERY_STATE = slice(None)


class ExactFactors:
    """The factors of one direction as exact fractions, each computed when needed.

    A stored probability is an integer divided by a power of two, so its mean over
    any inputs and the product of several means are fractions
    (:func:`exact_likelihood`).

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : Sequence[int]
        The mechanism and the purview. For the whole system, both are its units.
    specified_state : Sequence[int]
        The specified state of the purview.
    """

    def __init__(
        self,
        system: Any,
        direction: Direction,
        mechanism: Sequence[int],
        purview: Sequence[int],
        specified_state: Sequence[int],
    ) -> None:
        self._system = system
        self._direction = direction
        self._cause = direction == Direction.CAUSE
        self._specified = dict(zip(purview, specified_state, strict=True))
        self._sources, self._targets = direction.order(mechanism, purview)

    @functools.cached_property
    def _tables(self) -> FactorTables:
        return factor_tables(self._system)

    @functools.cached_property
    def _bits(self) -> list[list[tuple[int, int]]]:
        """For each target, its inputs and the bit of each in a set of sources.

        An input that is no source has no bit, and is always averaged.
        """
        tables = self._tables
        inputs = tables.cause_inputs if self._cause else tables.effect_inputs
        bits = {unit: 1 << i for i, unit in enumerate(self._sources)}
        return [[(i, bits.get(i, 0)) for i in inputs[u]] for u in self._targets]

    @functools.cached_property
    def _inputs(self) -> list[int]:
        """For each target, the sources that are its inputs, as a bitmask."""
        return [sum(bit for _, bit in pairs) for pairs in self._bits]

    def __call__(self, target: int, kept: int) -> tuple[int, int]:
        """Return the ratio of a target's unpartitioned to its partitioned probability.

        Parameters
        ----------
        target : int
            The number of the target.
        kept : int
            The sources from which it keeps its connection, as a bitmask.

        Returns
        -------
        tuple[int, int]
            Two integers whose ratio is that of the probabilities.
        """
        inputs = self._inputs[target]
        if kept & inputs == inputs:
            return 1, 1
        whole = self._mean(target, inputs)
        part = self._mean(target, kept & inputs)
        return whole[0] * part[1], whole[1] * part[0]

    def _mean(self, target: int, kept: int) -> tuple[int, int]:
        """Return a target's probability, averaged over the inputs that it loses."""
        unit = self._targets[target]
        state = self._specified if self._cause else self._tables.state
        index = tuple(
            [state[i] if kept & bit else _EVERY_STATE for i, bit in self._bits[target]]
        )
        key = unit, None if self._cause else self._specified[unit], index
        known = self._tables.means
        mean = known.get(key)
        if mean is None:
            if len(known) >= MAX_EXACT_MEANS:
                known.clear()
            known[key] = mean = self._average(*key)
        return mean

    def _average(
        self, unit: int, next_state: int | None, index: tuple[int | slice, ...]
    ) -> tuple[int, int]:
        """Return the mean of some of a unit's probabilities."""
        cells, denominator = exact_likelihood(
            self._system, self._direction, unit, next_state
        )
        cells = np.asarray(cells[index], dtype=cells.dtype)
        if cells.dtype == object:
            return int(cells.sum()), denominator * cells.size
        total, bits = _dyadic.exact_sum(cells)
        return total, cells.size << bits


def exact_likelihood(
    system: Any, direction: Direction, unit: int, next_state: int | None = None
) -> tuple[NDArray[Any], int]:
    """Return a unit's probabilities given its inputs, without rounding.

    The factor tables start from floats that can be rounded: averages over the
    background (Albantakis et al. 2023, Eq. 4) or over units that aren't inputs.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`supports` holds.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    unit : int
        A unit of the system.
    next_state : int, optional
        For effects, the unit's next state. For causes, the unit is in its current
        state.

    Returns
    -------
    cells : numpy.ndarray
        One axis for each input, in the order of ``cause_inputs[unit]`` or
        ``effect_inputs[unit]`` of the tables. The entries are floats or integers. If
        there are more axes, the probability is the mean over them.
    denominator : int
        The common denominator of the entries, 1 for floats.

    Notes
    -----
    The probabilities of macro units are taken as they are. So are averages over the
    background whose exact sums would be too large.
    """
    tables = factor_tables(system)
    place = direction, unit, next_state
    found = tables.exact.get(place)
    if found is None:
        found = _exact_likelihood(system, tables, *place)
        tables.exact[place] = found
    return found


def _exact_likelihood(
    system: Any,
    tables: FactorTables,
    direction: Direction,
    unit: int,
    next_state: int | None,
) -> tuple[NDArray[Any], int]:
    """Compute :func:`exact_likelihood`."""
    cause = direction == Direction.CAUSE
    inputs = (tables.cause_inputs if cause else tables.effect_inputs)[unit]
    if type(system) is not System:
        if next_state is None:
            return tables.cause_likelihood(unit), 1
        return tables.effect_likelihood(unit, next_state), 1

    tpm, state = system.substrate.factored_tpm, system.state
    parents = tpm.parents(unit)
    cells = tpm.compact_factor(unit)
    cells = cells[..., state[unit] if next_state is None else next_state]
    denominator = 1
    matters = {i for axis, i in enumerate(parents) if _varies(cells, axis)}
    index: dict[int, int | slice] = dict.fromkeys(parents, 0)
    if cause and tables.averaged_states > 1:
        averaged = tuple(sorted(matters.difference(system.unit_indices)))
        if averaged:
            known = tables.background_weights
            if averaged not in known:
                known[averaged] = _background_weights(system, averaged)
            weights = known[averaged]
            if weights is None:
                return _rounded_cause_likelihood(tables, unit)
            cells, denominator = _dyadic.integers(cells)
            axes = tuple(axis for axis, i in enumerate(parents) if i in averaged)
            shape = [size if i in axes else 1 for i, size in enumerate(cells.shape)]
            cells = np.sum(cells * weights.reshape(shape), axis=axes, keepdims=True)
            denominator *= int(weights.sum())
    else:
        index.update({i: state[i] for i in system.external_indices if i in parents})
    others = [i for i in system.unit_indices if i in matters and i not in inputs]
    index.update(dict.fromkeys((*inputs, *others), _EVERY_STATE))
    cells = np.asarray(cells[tuple(index.values())], dtype=cells.dtype)
    # Put units that aren't inputs last.
    left = [i for i in parents if index[i] == _EVERY_STATE]
    return cells.transpose([left.index(i) for i in (*inputs, *others)]), denominator


def _varies(cells: NDArray[Any], axis: int) -> bool:
    """Whether a table depends on the index along an axis."""
    return bool(np.any(cells != cells.take([0], axis=axis)))


def _rounded_cause_likelihood(
    tables: FactorTables, unit: int
) -> tuple[NDArray[Any], int]:
    """Return a unit's cause probabilities as averaged in floating point."""
    if unit not in tables.cause_tails:
        return tables.cause_likelihood(unit), 1
    mantissas, exponents = tables.cause_tails[unit]
    exponents = np.where(mantissas > 0, exponents, 0)
    lowest = min(int(exponents.min()), 0)
    cells, denominator = _dyadic.integers(mantissas)
    return cells << (exponents - lowest).astype(object), denominator << -lowest


def _background_weights(
    system: Any, units: tuple[int, ...]
) -> NDArray[np.object_] | None:
    """Return how likely each previous state of some background units is.

    This is the probability of the substrate's current state, summed over the previous
    states of all other units (Albantakis et al. 2023, Eq. 4). Units that are not
    connected with these ones cancel, so the sums stay small in a sparse substrate.

    Returns
    -------
    numpy.ndarray or None
        Integers in proportion to the probabilities, with one axis for each of the
        units. ``None`` if the sums would be too large.
    """
    tpm = system.substrate.factored_tpm
    factors = []
    for unit in range(tpm.n_units):
        cells = tpm.compact_factor(unit)[..., system.state[unit]]
        axes = [axis for axis in range(cells.ndim) if _varies(cells, axis)]
        index = tuple(_EVERY_STATE if a in axes else 0 for a in range(cells.ndim))
        parents = tpm.parents(unit)
        factors.append((tuple(parents[axis] for axis in axes), cells[index]))
    connected = _dyadic.connected_outputs((scope for scope, _ in factors), units)
    factors = [factors[unit] for unit in connected]
    labels = sorted({i for scope, _ in factors for i in scope})
    sizes = tuple(tpm.alphabet_sizes[i] for i in labels)
    if all(size == 2 for size in sizes):
        result = _dyadic.sum_product(factors, units)
        return None if result is None else result[0]
    if not _dyadic.fits(sizes, 1):
        return None
    weights = np.ones(sizes, dtype=object)
    for scope, cells in factors:
        shape = [
            size if i in scope else 1 for i, size in zip(labels, sizes, strict=True)
        ]
        weights *= _dyadic.integers(cells)[0].reshape(shape)
    others = tuple(axis for axis, i in enumerate(labels) if i not in units)
    return np.asarray(weights.sum(axis=others), dtype=object)


_TABLES: dict[tuple[int, str], FactorTables] = {}


def _resolved_background_conditioning(system: Any) -> str:
    pinned = system.background_conditioning
    if pinned is not None:
        return pinned
    return config.formalism.iit.background_conditioning


def factor_tables(system: Any) -> FactorTables:
    """Return the factor tables of a system, building them on first use.

    The tables are kept for as long as the system object is alive, one set
    per background convention, because a system that does not pin its
    convention follows the configured one.
    """
    key = (id(system), _resolved_background_conditioning(system))
    tables = _TABLES.get(key)
    if tables is None:
        tables = FactorTables(system)
        _TABLES[key] = tables
        weakref.finalize(system, _TABLES.pop, key, None)
    return tables


def _is_supported_system_type(system: Any) -> bool:
    """Whether ``system`` is a plain :class:`System` or :class:`MacroSystem`."""
    cls = type(system)
    if cls is System:
        return True
    macro_mod = sys.modules.get("pyphi.macro.system")
    return macro_mod is not None and cls is getattr(macro_mod, "MacroSystem", None)


def supports(system: Any) -> bool:
    """Whether the factor tables describe ``system``.

    They describe a plain :class:`~pyphi.system.System` or
    :class:`~pyphi.macro.system.MacroSystem` with no partition applied, whose
    background is every substrate unit outside the system, fixed or
    marginalized at the system's own state.
    """
    return (
        _is_supported_system_type(system)
        and not system.is_partitioned
        and system.background_state is None
        and set(system.external_indices).isdisjoint(system.unit_indices)
        and len(system.external_indices) + len(system.unit_indices)
        == system.substrate.size
        and tuple(system.unit_indices) == tuple(sorted(system.unit_indices))
    )


def system_log_ratio(
    system: Any, direction: Direction, state: tuple[int, ...], partition: Any
) -> float:
    """Return log₂ of a system's intact over its partitioned probability.

    The ratios are taken unit by unit and their logarithms added, so nothing is
    lost when the probabilities themselves are too small for a float. The result
    is zero if the intact probability is zero.

    Parameters
    ----------
    system : pyphi.system.System
        An unpartitioned system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    state : tuple[int, ...]
        The specified state of the system in that direction.
    partition : partition
        The partition of the system.

    Notes
    -----
    A partition averages cells that include the intact one, so a positive intact
    probability implies a positive partitioned one. The ratio of p to the mean of
    the cells is computed as (p · size) / sum(cells), because the mean itself can
    round to zero when p is among the smallest subnormal numbers.
    """
    tables = factor_tables(system)
    specified = dict(zip(tables.units, state, strict=True))
    removed = partition.removed_edges()
    terms: list[float] = []
    for unit in tables.units:
        raw, inputs, kept = tables.system_likelihood(unit, direction, specified)
        index = tuple(
            slice(None) if (i, unit) in removed else x
            for i, x in zip(inputs, kept, strict=True)
        )
        if direction == Direction.CAUSE and unit in tables.cause_tails:
            from pyphi.core.tpm.marginalization import _frexp_sum_all

            m, e = tables.cause_tails[unit]
            if not m[kept]:
                return 0.0
            if index != kept:
                total, shift = _frexp_sum_all(m[index], e[index])
                terms.append(
                    pointwise_mutual_information(float(m[kept]) * m[index].size, total)
                    + (int(e[kept]) - shift)
                )
            continue
        p = float(raw[kept])
        if p == 0.0:
            return 0.0
        if index != kept:
            cells = raw[index]
            terms.append(
                pointwise_mutual_information(p * cells.size, float(cells.sum()))
            )
    return math.fsum(terms)


def integrated_information(
    selectivity: float,
    probability: float,
    partitioned_probability: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Signed integrated information of each of many partitions.

    Parameters
    ----------
    selectivity : float
        The probability of the specified state given the current state: for
        effects the forward probability itself, for causes the posterior
        probability of the specified cause state.
    probability : float
        The forward probability without a partition.
    partitioned_probability : numpy.ndarray
        The forward probability under each partition.

    Returns
    -------
    numpy.ndarray
        ``selectivity · log₂(probability / partitioned_probability)`` per
        partition: the quantity inside the positive-part operator of
        Albantakis et al. (2023), Eqs. 19 and 20 (systems) and Eqs. 41 and
        44 (mechanisms). Zero where a probability is zero.

    Notes
    -----
    Evaluates the same expression as
    :func:`pyphi.measures.distribution.generalized_intrinsic_difference`,
    elementwise.
    """
    return np.asarray(selectivity) * pointwise_mutual_information_vector(
        probability, partitioned_probability
    )


@functools.lru_cache(maxsize=64)
def severed_weight(alphabet_sizes: tuple[int, ...]) -> NDArray[np.float64]:
    """Return what a target adds to the maximum possible φ for each set it keeps.

    This is the sum of log₂ of the number of states over the sources that it loses
    (Albantakis et al. 2023, Eqs. 23 and 43), which for binary sources is their number.

    Parameters
    ----------
    alphabet_sizes : tuple[int, ...]
        The number of states of each source.
    """
    weight = np.zeros(1)
    for size in alphabet_sizes:
        weight = np.concatenate([weight + math.log2(size), weight])
    weight.setflags(write=False)
    return weight


def phi_terms(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
    selectivity: float,
) -> PhiTerms | None:
    """Return the terms of φ in one direction, for one specified state.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview, ascending. For the whole system, both are its
        units.
    state : tuple[int, ...]
        The specified state of the purview.
    selectivity : float
        The probability of that state in the cause or effect repertoire.

    Returns
    -------
    PhiTerms or None
        ``None`` if a probability is too small for a float to hold in full, even
        relative to the largest one of the same unit.
    """
    tables = factor_tables(system)
    factors = tables.intact_factors(direction, mechanism, purview, state)
    if selectivity and factors.min() < SMALLEST_NORMAL:
        factors = tables.intact_factors(
            direction, mechanism, purview, state, rescale=True
        )
    if not (selectivity and factors[:, -1].all()):
        # An impossible state makes φ zero over every partition.
        return PhiTerms.zero(*factors.shape)
    if factors.min() < SMALLEST_NORMAL:
        return None
    return PhiTerms.from_factors(
        factors,
        selectivity,
        tables.max_roundings,
        ExactFactors(system, direction, mechanism, purview, state),
    )


def partition_measure(name: str) -> Any:
    """Return the measure that compares partitions when a φ measure is configured."""
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    measure = composite_measures.get(name) or state_aware_measures.get(name)
    return getattr(measure, "partition_measure", None) or measure
