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
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.conf import config
from pyphi.core.repertoire_algebra import _SMALLEST_NORMAL
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm import _unit_ops
from pyphi.direction import Direction
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.distribution import pointwise_mutual_information_vector
from pyphi.system import System

from . import _partition_scores as scores

# Regrouping a product by parts can move it across the smallest normal
# float. Leave a factor of two for roundoff and replay such cuts in the
# scalar sweep, including its stopping rule.
MIN_REORDERED_PRODUCT = 2 * _SMALLEST_NORMAL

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
        self.state: tuple[int, ...] = tuple(system.state)
        self.effect_inputs: dict[int, tuple[int, ...]] = {}
        self.cause_inputs: dict[int, tuple[int, ...]] = {}
        self.inputs: dict[int, tuple[int, ...]] = self.effect_inputs
        self._effect: dict[int, NDArray[np.float64]] = {}
        self._cause: dict[int, NDArray[np.float64]] = {}
        # A target's exact mean depends on the output letter (None for
        # causes) and the fixed or averaged inputs, even across mechanisms.
        self.exact_means: dict[
            tuple[int, int | None, tuple[int | slice, ...]], Fraction
        ] = {}
        self._dyadic_means: dict[
            tuple[int, int | None, tuple[int | slice, ...]], tuple[int, int]
        ] = {}
        self._state_map: dict[int, int] = dict(enumerate(self.state))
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

    def severed_factors(
        self,
        direction: Direction,
        specified_state: Sequence[int],
        *,
        rescale: bool = False,
    ) -> NDArray[np.float64]:
        """Tabulate each unit's factor under a system partition.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        specified_state : Sequence[int]
            The specified cause or effect state of the system, one entry per
            unit in the order of ``units``.
        rescale : bool, optional
            Scale each unit by a power of two before averaging. Use this
            only for ratios between columns, where the scale cancels.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(n, 2**n)`` for a system of n units. Entry
            ``[p, x]`` is the factor of unit ``units[p]`` when the
            connections to it from the units in ``x`` are severed, where bit
            ``q`` of ``x`` stands for ``units[q]``.

        Notes
        -----
        By default the product over units is the partitioned probability
        of Albantakis et al. (2023), Eqs. 17 and 18. For effects this is
        the probability of the specified effect given the current state.
        For causes it is the probability of the current state given the
        specified cause. Rescaling multiplies every partitioned probability
        and the intact probability by the same constant.
        """
        state_of = dict(zip(self.units, specified_state, strict=True))
        factors = np.empty((len(self.units), 2 ** len(self.units)))
        for row, unit in enumerate(self.units):
            averaged = self.averaged_inputs(
                unit, self.units, severed=True, direction=direction
            )
            if rescale:
                raw, _, kept = self.system_likelihood(unit, direction, state_of)
                if direction == Direction.CAUSE and unit in self.cause_tails:
                    m, e = self.cause_subset_powers(unit, kept)
                    peak = int(e[m > 0.0].max()) if m.any() else 0
                    factors[row] = np.ldexp(m, np.where(m > 0.0, e - peak, 0))[averaged]
                    continue
                # Bring each peak into [0.5, 1] without rounding a
                # positive cell down. The uncut column scales with it.
                shift = max(0, -math.frexp(float(raw.max()))[1])
                table = subset_table(np.ldexp(raw, shift), kept)
            elif direction == Direction.EFFECT:
                table = self.effect_table(unit)[:, state_of[unit]]
            else:
                kept = tuple(state_of[i] for i in self.cause_inputs[unit])
                table = self.cause_table(unit, kept)
            factors[row] = table[averaged]
        return factors

    def intact_factors(
        self,
        direction: Direction,
        mechanism: Sequence[int],
        purview: Sequence[int],
        purview_state: Sequence[int],
    ) -> NDArray[np.float64]:
        """Tabulate each unit's factor under a mechanism partition.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        mechanism : Sequence[int]
            The mechanism units, ascending.
        purview : Sequence[int]
            The purview units, ascending.
        purview_state : Sequence[int]
            The specified state of the purview, one entry per purview unit.

        Returns
        -------
        numpy.ndarray
            For effects, an array of shape ``(|Z|, 2**|M|)``: entry
            ``[p, a]`` is the probability that purview unit ``purview[p]``
            takes its specified state when only the mechanism units in ``a``
            keep their connection to it (bit ``q`` of ``a`` stands for
            ``mechanism[q]``). For causes, an array of shape
            ``(|M|, 2**|Z|)``: entry ``[q, b]`` is the probability of the
            current state of mechanism unit ``mechanism[q]`` when only the
            purview units in ``b`` keep their connection to it.

        Notes
        -----
        Every input that does not keep its connection is averaged, whether
        or not it belongs to the mechanism (for effects) or the purview (for
        causes). A part of a partition (Albantakis et al. 2023, Eq. 38)
        with mechanism part ``a`` and purview part ``b`` contributes the
        product of entries ``[p, a]`` over the purview units p in ``b`` for
        effects (Eq. 39), and the product of entries ``[q, b]`` over the
        mechanism units q in ``a`` for causes.
        """
        if direction == Direction.EFFECT:
            factors = np.empty((len(purview), 2 ** len(mechanism)))
            for row, (unit, state) in enumerate(
                zip(purview, purview_state, strict=True)
            ):
                averaged = self.averaged_inputs(
                    unit, mechanism, severed=False, direction=Direction.EFFECT
                )
                factors[row] = self.effect_table(unit)[:, state][averaged]
            return factors
        state_of = dict(zip(purview, purview_state, strict=True))
        factors = np.empty((len(mechanism), 2 ** len(purview)))
        for row, unit in enumerate(mechanism):
            averaged = self.averaged_inputs(
                unit, purview, severed=False, direction=Direction.CAUSE
            )
            # Inputs outside the purview are always averaged, so the state
            # at which they would be kept is never read.
            kept = tuple([state_of.get(i, 0) for i in self.cause_inputs[unit]])
            factors[row] = self.cause_table(unit, kept)[averaged]
        return factors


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


def subset_minima(costs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return, for each set, the least cost over all its subsets.

    Sets are bitmasks on the last axis. The result has the same shape as
    ``costs``.
    """
    minima = costs.copy()
    width = 1
    while width < costs.shape[-1]:
        halves = minima.reshape(-1, 2, width)
        np.minimum(halves[:, 0], halves[:, 1], out=halves[:, 1])
        width *= 2
    return minima


def binary_source_weights(n: int) -> NDArray[np.float64]:
    """Return, for each set of ``n`` sources, the number of sources outside it."""
    masks = np.arange(1 << n, dtype=np.uint32)
    return np.bitwise_count(masks)[::-1].astype(np.float64)


def subset_weights(alphabet_sizes: Sequence[int]) -> NDArray[np.float64]:
    """Return, for each set of units, the sum of log₂ of their numbers of states.

    Sets are bitmasks. The work is linear in the number of sets.
    """
    weights = np.empty(1 << len(alphabet_sizes), dtype=np.float64)
    weights[0] = 0.0
    for unit, size in enumerate(alphabet_sizes):
        bit = 1 << unit
        weights[bit : 2 * bit] = weights[:bit] + math.log2(size)
    return weights


def mixed_cut_weights(
    masks: NDArray[np.integer], alphabet_sizes: Sequence[int], *, retained: bool
) -> NDArray[np.float64]:
    """Return the maximum possible φ over each partition, for any alphabet sizes.

    Parameters
    ----------
    masks : numpy.ndarray
        Shape ``(rows, targets)``: a bitmask of sources for each target.
    alphabet_sizes : Sequence[int]
        The number of states of each source.
    retained : bool
        Whether a mask holds the sources that the target keeps, rather than those
        whose connection to it is severed.

    Notes
    -----
    Connections are counted per alphabet size, and the terms are added in order of
    alphabet size, as the partition classes do.
    """
    sizes = sorted(set(alphabet_sizes))
    counts = np.empty((len(masks), len(sizes)), dtype=np.int64)
    for column, size in enumerate(sizes):
        mask = sum(1 << u for u, k in enumerate(alphabet_sizes) if k == size)
        total = np.bitwise_count(masks & mask).sum(axis=1, dtype=np.int64)
        if retained:
            total = mask.bit_count() * masks.shape[1] - total
        counts[:, column] = total
    patterns, inverse = np.unique(counts, axis=0, return_inverse=True)
    logs = [math.log2(size) for size in sizes]
    maxima = np.array(
        [
            math.fsum(
                int(count) * weight for weight, count in zip(logs, pattern, strict=True)
            )
            for pattern in patterns
        ]
    )
    return maxima[inverse.ravel()]


@dataclass(frozen=True)
class MechanismFactors:
    """What determines φ over every partition of one mechanism and purview.

    A connection between a mechanism unit and a purview unit runs from its
    *source*, the unit at the earlier time, to its *target*: from mechanism
    to purview for effects, from purview to mechanism for causes. The
    partitioned probability is a product of one factor per target, and a
    target's factor depends on the partition only through the set of sources
    that share its part (Albantakis et al. 2023, Eq. 39).

    A partition is described here by one row of bitmasks, one per target:
    the set of sources in the target's part, bit ``q`` standing for the
    ``q``-th source.

    Attributes
    ----------
    factors : numpy.ndarray
        Shape ``(targets, 2**sources)``: each target's factor for every set
        of sources (:meth:`FactorTables.intact_factors`).
    selectivity : float
        The probability of the specified purview state given the mechanism
        state: the value of the cause or effect repertoire there.
    probability : float
        The forward probability without a partition.
    source_sizes : tuple[int, ...] or None
        The number of states of each source, or ``None`` when every unit of
        the substrate is binary.
    """

    factors: NDArray[np.float64]
    selectivity: float
    probability: float
    source_sizes: tuple[int, ...] | None

    @property
    def n_targets(self) -> int:
        """The number of targets."""
        return int(self.factors.shape[0])

    @property
    def n_sources(self) -> int:
        """The number of sources."""
        return int(self.factors.shape[1]).bit_length() - 1

    def log_costs(self) -> tuple[float, NDArray[np.float64]]:
        """Return an offset, and a cost for each target and set of retained sources.

        The offset plus the targets' costs is signed φ over a partition, up to
        rounding. The searches use it to rank partitions, and evaluate the selected
        ones with :meth:`signed_phi`.

        Returns
        -------
        tuple[float, numpy.ndarray]
            The offset, and an array of shape ``(targets, 2**sources)``.

        Notes
        -----
        Unless a probability is zero or subnormal, each cost is relative to the
        target's intact probability, so that a common scale cancels before the
        logarithm is taken. This matters for a rare cause whose selectivity is near
        one. The offset accounts for any difference between the given forward
        probability and the product of the intact factors.
        """
        intact = self.factors[:, -1]
        reference = math.prod(intact.tolist())
        if reference >= _SMALLEST_NORMAL and self.factors.min() >= _SMALLEST_NORMAL:
            costs = pointwise_mutual_information_vector(intact[:, None], self.factors)
            costs *= self.selectivity
        else:
            # The heuristic also admits zeros and subnormal factors.
            # Keep its uncentered costs when a ratio could overflow.
            reference = 1.0
            costs = np.full_like(self.factors, -np.inf)
            np.log2(self.factors, out=costs, where=self.factors > 0)
            costs *= -self.selectivity
        offset = self.selectivity * pointwise_mutual_information(
            self.probability, reference
        )
        return offset, costs

    def partitioned_probabilities(
        self, shared: NDArray[np.integer]
    ) -> NDArray[np.float64] | None:
        """Return the partitioned probability under each partition.

        Parameters
        ----------
        shared : numpy.ndarray
            Shape ``(rows, targets)``: one row of bitmasks per partition.

        Returns
        -------
        numpy.ndarray or None
            The product over targets of their factors (Albantakis et al.
            2023, Eq. 39), or ``None`` if some product of positive factors
            is close to or below the smallest normal float. The general
            search checks for underflow in part order
            (:func:`pyphi.core.repertoire_algebra._probability_product`).
        """
        probability = self.factors[0][shared[:, 0]]
        # A later cut may underflow after the scalar sweep would have
        # stopped. Treat these products as provisional until checked below.
        with np.errstate(under="ignore"):
            for target in range(1, shared.shape[1]):
                probability *= self.factors[target][shared[:, target]]
        tiny = probability < MIN_REORDERED_PRODUCT
        if tiny.any():
            # A zero intact probability and a zero marginal can have
            # different causes. The latter might have rounded down from
            # a positive mean. Check the original slices in the sweep.
            if self.probability == 0.0:
                return None
            rows = np.flatnonzero(tiny)
            has_zero = np.zeros(len(rows), dtype=bool)
            for target in range(shared.shape[1]):
                has_zero |= self.factors[target][shared[rows, target]] == 0.0
            if not has_zero.all():
                return None
        return probability

    def signed_phi(self, shared: NDArray[np.integer]) -> NDArray[np.float64] | None:
        """Return φ over each partition before the positive-part operator.

        ``None`` where :meth:`partitioned_probabilities` is.
        """
        partitioned = self.partitioned_probabilities(shared)
        if partitioned is None:
            return None
        return integrated_information(self.selectivity, self.probability, partitioned)

    def source_weights(self) -> NDArray[np.float64]:
        """Return, for every set of sources, the weight of the sources outside it.

        The weight of a source is log₂ of its number of states, which is 1
        for a binary unit, so over binary units the weight of a set is its
        size. Entry ``a`` is the weight a target contributes to the maximum
        possible φ when the sources in ``a`` share its part.
        """
        if self.source_sizes is None:
            return binary_source_weights(self.n_sources)
        inside = subset_weights(self.source_sizes)
        return math.fsum(math.log2(size) for size in self.source_sizes) - inside

    def maximum_possible_phi(self, shared: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return the maximum possible φ over each partition.

        Parameters
        ----------
        shared : numpy.ndarray
            Shape ``(rows, targets)``: one row of bitmasks per partition.

        Returns
        -------
        numpy.ndarray
            Per partition, the sum over severed connections of log₂ of the
            number of states of the source: the denominator of Albantakis et
            al. (2023), Eq. 43, which over binary units is the number of
            severed connections.

        Notes
        -----
        A connection is severed when its source and target are in different
        parts. Matches
        :meth:`pyphi.models.partitions.JointPartition.max_possible_phi`
        exactly: connections are counted per alphabet size and the terms are
        added in order of alphabet size with :func:`math.fsum`.
        """
        if self.source_sizes is None:
            intact = np.bitwise_count(shared).sum(axis=1, dtype=np.int64)
            return (shared.shape[1] * self.n_sources - intact).astype(float)
        return mixed_cut_weights(shared, self.source_sizes, retained=True)

    def signed_normalized_phi(
        self, signed_phi: NDArray[np.float64], shared: NDArray[np.integer]
    ) -> NDArray[np.float64]:
        """Return each partition's φ over its maximum possible φ.

        The quantity minimized by the minimum partition (Albantakis et al.
        2023, Eq. 43), before the positive-part operator.

        Notes
        -----
        Over binary units the analysis multiplies by the reciprocal of the
        number of severed connections; otherwise it divides by the maximum.
        The two differ in the last bit, and each is reproduced.
        """
        maximum = self.maximum_possible_phi(shared)
        if self.source_sizes is None:
            return signed_phi * (1.0 / maximum)
        return signed_phi / maximum


# ---- selection among tabulated partitions ----


@dataclass(frozen=True, eq=False)
class Neighbors:
    """The partitions that may set the margin, built each time they are iterated over."""

    rows: NDArray[np.intp]
    partition: Callable[[int], Any]

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Any]:
        return (self.partition(int(row)) for row in self.rows)


@dataclass(frozen=True)
class Selection:
    """The partitions that a search selects, with the values it read.

    Attributes
    ----------
    ties : tuple
        The partitions that tie as the minimum partition under the
        applicable tie-resolution strategy, the first of them being the one
        reported. If ``symbolic_ties`` is set, only the first.
    signed_phi : tuple[float, ...]
        Integrated information of each tied partition before the
        positive-part operator, as computed from the tables.
    runner_up : partition or None
        The partition ranked next after the minimum partition, when the search
        covered every partition and one exists.
    nearest : iterable
        The partitions, other than the reported one, whose normalized φ is
        least, up to rounding in the tables; the least of their evaluated
        values is the one the partition margin is measured to. Empty unless
        the search covered every partition and another exists.
    complete : bool
        Whether the search covered every partition. False if it stopped at a
        partition over which signed φ is zero or negative, or if it was not
        exhaustive.
    symbolic_ties : PartitionFamily or None
        All the partitions that tie when each has φ of exactly zero, described by
        a rule instead of a list.
    replay : Replay or None
        Recomputes the φ of a partition exactly.
    runner_up_gap : float or None
        How much the runner-up exceeds the minimum partition on the criterion that
        ranks it, if that had to be recomputed exactly.
    zero_margin : bool
        Whether another partition is proved to have the same normalized φ, so that
        the partition margin is zero.
    """

    ties: tuple[Any, ...]
    signed_phi: tuple[float, ...]
    runner_up: Any | None
    nearest: Iterable[Any]
    complete: bool
    symbolic_ties: Any | None = None
    replay: Any | None = None
    runner_up_gap: float | None = None
    zero_margin: bool = False


def partition_margin(winner: float, others: Iterable[float]) -> float | None:
    """Return the distance from the winner's value to the nearest other value.

    ``None`` if there is no other. Zero as soon as a value does not exceed the
    winner's.
    """
    nearest = None
    for value in others:
        # Selection is complete. A nonpositive gap fixes the margin at zero.
        if value <= winner:
            return 0.0
        if nearest is None or value < nearest:
            nearest = value
    return None if nearest is None else max(0.0, nearest - winner)


def first_reducible(phi: NDArray[np.float64]) -> int | None:
    """Return the index of the first φ that is zero or negative, or ``None``.

    Values whose sign is in doubt must already have been recomputed exactly.
    """
    # numerics: exact — ambiguous signs have already been recomputed.
    reducible = phi <= 0
    index = int(np.argmax(reducible))
    return index if reducible[index] else None


def resolve_rows(
    strategy: str | Sequence[str],
    n_rows: int,
    keys: Mapping[str, Callable[[NDArray[np.intp]], Any]],
    *,
    replay: Callable[[int], scores.Loss] | None = None,
    guard: float = scores.GUARD,
) -> NDArray[np.intp]:
    """Select the rows that are extremal under a tie-resolution strategy.

    The array counterpart of :func:`pyphi.resolve_ties.resolve`: the
    components of ``strategy`` apply in order, each keeping the rows whose
    key ties the exact extremum of that key over the rows that remain.

    Parameters
    ----------
    strategy : str or Sequence[str]
        A tie-resolution strategy name or a sequence of names.
    n_rows : int
        The number of candidate rows.
    keys : Mapping[str, Callable]
        For each strategy name, a function from an array of row indices to
        the keys of those rows, a float array or a list of exact keys.
    replay : callable, optional
        Returns the exact φ of a row. It decides between rows whose values are
        close.
    guard : float, optional
        How close to the extremum a value must be to be recomputed exactly.

    Returns
    -------
    numpy.ndarray
        The indices of the surviving rows, ascending.
    """
    survivors = np.arange(n_rows, dtype=np.intp)
    if strategy == "NONE":
        return survivors
    for name in (strategy,) if isinstance(strategy, str) else tuple(strategy):
        if survivors.size == 1:
            break
        if name == "NONE":
            continue
        row_keys = keys[name](survivors)
        if isinstance(row_keys, np.ndarray) and replay is not None:
            survivors = scores.refine_minimum(
                survivors, row_keys, name, replay, guard=guard
            )
        elif isinstance(row_keys, np.ndarray):
            # A standalone table has only the supplied scores.
            least = float(row_keys.min())
            if least == 0.0:
                mask = row_keys == 0.0
            elif not math.isfinite(least):
                mask = row_keys == least
            else:
                same_sign = (row_keys < 0.0) == (least < 0.0)
                mask = (
                    same_sign
                    & (row_keys != 0.0)
                    & ((row_keys - least) <= scores.REL_TIE_TOL * abs(least))
                )
            survivors = survivors[mask]
        else:
            extremum = min(row_keys)
            survivors = survivors[[key == extremum for key in row_keys]]
    return survivors


_ROUNDING = 1e-13
"""Bound on the difference between a normalized φ read from the tables and the
same quantity evaluated on a partitioned system.

Both evaluate ``log₂(p / q)`` from probabilities that agree to a few units in
the last place, so the logarithms differ by a few times 10⁻¹⁶ in absolute
terms, whatever their size."""


def nearest_rows(
    signed_normalized: NDArray[np.float64], winner: int, *, roundoff: float = _ROUNDING
) -> NDArray[np.intp]:
    """Return the rows that may hold the least normalized φ besides the winner's.

    The partition margin is the least normalized φ over every partition but
    the reported one, minus the reported one's. Values read from the tables
    locate that partition only up to rounding, so every row within rounding
    of the least is returned, for the caller to evaluate and compare.

    Parameters
    ----------
    signed_normalized : numpy.ndarray
        Normalized φ of every partition before the positive-part operator.
    winner : int
        The row of the reported partition.
    roundoff : float, optional
        Absolute guard for comparing scores. Large input alphabets can
        change the order in which the partitioned probabilities are summed.

    Returns
    -------
    numpy.ndarray
        The candidate rows. Empty when there is no other row. A single row
        when some other row is negative beyond rounding: its normalized φ is
        then exactly zero, which no partition can undercut.
    """
    roundoff = max(_ROUNDING, roundoff)
    others = np.ones(len(signed_normalized), dtype=bool)
    others[winner] = False
    if not others.any():
        return np.empty(0, dtype=np.intp)
    negative = np.flatnonzero(others & (signed_normalized < -roundoff))
    if negative.size:
        return negative[:1]
    normalized = np.where(others, np.maximum(signed_normalized, 0.0), np.inf)
    least = float(normalized.min())
    return np.flatnonzero(normalized <= least + roundoff + 1e-12 * abs(least))
