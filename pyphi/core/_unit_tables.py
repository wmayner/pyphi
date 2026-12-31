# pyright: strict
"""The transition probabilities of a system's units, as repertoires need them.

A repertoire is a product with one factor per unit. A unit's factor depends only on
its inputs in the mechanism or purview. Its other inputs, and those whose connection a
partition cuts, are replaced by independent noise: the unit's transition probabilities
are averaged over the states of these inputs, all with the same weight (Albantakis et
al. 2023, Eqs. 18 and 28).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.core.tpm import _dyadic
from pyphi.core.tpm._unit_ops import marginalize_out
from pyphi.core.tpm._unit_ops import subset_table
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.marginalization import CauseMarginals
from pyphi.core.tpm.marginalization import ExactTable

type Scaled = tuple[NDArray[np.float64], NDArray[np.int64]]
"""Numbers as mantissas and binary exponents, capable of representing values too small
for floats."""

# Stands for an input whose connection is cut. No unit has this index.
_CUT = -1

# Keep at most 32,768 results with at most 256 entries each (64 MiB).
_MAX_CACHED = 2**15
_MAX_CACHED_ENTRIES = 2**8

# The number of exact averages to keep.
_MAX_FRACTIONS = 2**16

# A product of probabilities above this bound can be divided by the number of
# states of a repertoire, at most 2**24, and still be a normal float.
_SAFE_PRODUCT = 2.0**-990


class UnitTables:
    """The transition probabilities of a system's units in one direction of time.

    Parameters
    ----------
    source : CauseMarginals or FactoredTPM
        The transition probabilities before any connection is cut.
    units : sequence of int
        The units of the system.
    cm : numpy.ndarray
        The connectivity matrix of the substrate, without the connections that are cut.
    cache : dict
        Where to keep results. Systems that differ only in their partition can share it.

    Attributes
    ----------
    derived : dict
        Derived quantities cached by other modules for these tables. It is not shared
        across systems.
    """

    __slots__ = (
        "_cache",
        "_exact",
        "_fractions",
        "_inputs",
        "_roundings",
        "_source",
        "derived",
    )

    def __init__(
        self,
        source: CauseMarginals | FactoredTPM,
        units: Sequence[int],
        cm: NDArray[Any],
        cache: dict[Any, Any],
    ) -> None:
        self._source = source
        self._exact = source.exact if isinstance(source, CauseMarginals) else {}
        self._cache = cache
        self._fractions: dict[Any, tuple[int, int]] = cache.setdefault("fractions", {})
        self._roundings: int | None = None
        self.derived: dict[Any, Any] = {}
        self._inputs = {
            i: tuple(p if cm[p, i] else _CUT for p in source.parents(i)) for i in units
        }

    def inputs(self, unit: int) -> frozenset[int]:
        """Return the inputs a unit depends on, excluding cut connections."""
        return frozenset(self._inputs[unit]) - {_CUT}

    def distribution(self, unit: int, given: Mapping[int, int]) -> NDArray[np.float64]:
        """Return the probability of each state of a unit, given the states of others.

        ``given`` can include units that are not inputs. The inputs that it leaves out
        are averaged over.
        """
        states = tuple(map(given.get, self._inputs[unit]))
        key = unit, states
        table = self._cache.get(key)
        if table is None:
            index = tuple(slice(None) if s is None else s for s in states)
            table = self._source.compact_factor(unit)[index]
            table = marginalize_out(table, range(table.ndim - 1)).reshape(-1)
            self._keep(key, table)
        return table

    def average(
        self, unit: int, kept: Collection[int]
    ) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """Return a unit's probabilities given some of its inputs, and these inputs.

        The table has one axis per input in ``kept``, in ascending order, and a last
        axis for the unit's own state. The other inputs are averaged over.
        """
        inputs = self._inputs[unit]
        left = tuple(p for p in inputs if p in kept)
        key = unit, None, left
        table = self._cache.get(key)
        if table is None:
            table = self._source.compact_factor(unit)
            others = tuple(axis for axis, p in enumerate(inputs) if p not in left)
            table = np.ascontiguousarray(marginalize_out(table, others).squeeze(others))
            self._keep(key, table)
        return table, left

    @property
    def roundings(self) -> int:
        """Upper bound on the number of rounded operations in an averaged probability.

        This bound holds across all units and any subset of their inputs.
        """
        if self._roundings is None:
            source = self._source
            background = source.roundings if isinstance(source, CauseMarginals) else 0
            # Each input is averaged over at most once. Halving a sum of two is exact.
            shapes = [source.compact_factor(unit).shape[:-1] for unit in self._inputs]
            self._roundings = background + max(
                (sum(1 if size == 2 else size for size in shape) for shape in shapes),
                default=0,
            )
        return self._roundings

    def subsets(
        self, unit: int, state: int, given: Mapping[int, int]
    ) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """Return a unit's state probability for every subset of specified inputs.

        The second return value gives the unit's inputs in ``given``, in ascending
        order. In entry ``kept`` of the table, inputs whose bits are set in ``kept``
        are fixed to their states in ``given``, and all other inputs are averaged over.
        """
        inputs = self._inputs[unit]
        states = tuple(map(given.get, inputs))
        key = "subsets", unit, state, states
        table = self._cache.get(key)
        if table is None:
            table = self._source.compact_factor(unit)[..., state]
            others = tuple(axis for axis, s in enumerate(states) if s is None)
            table = marginalize_out(table, others).squeeze(others)
            table = subset_table(table, [s for s in states if s is not None])
            self._keep(key, table)
        return table, tuple(p for p in inputs if p in given)

    def exact_average(
        self, unit: int, state: int, kept: Collection[int]
    ) -> tuple[NDArray[np.object_], int]:
        """Return the probability of a unit's state given some of its inputs, exactly.

        The table has one axis per input in ``kept``, in ascending order. It holds
        integers, and the second return value is their common divisor. The other inputs
        are averaged over.
        """
        table, divisor = self._exact_table(unit, state)
        if table.dtype != object:
            table, divisor = _dyadic.integers(table)
        outside = tuple(self._outside(unit, kept))
        divisor *= math.prod(table.shape[axis] for axis in outside)
        return np.asarray(table.sum(axis=outside), dtype=object), divisor

    def fraction(
        self, unit: int, state: int, given: Mapping[int, int]
    ) -> tuple[int, int]:
        """Return a probability of :meth:`distribution` before any rounding.

        The result is a numerator and a denominator, which can have common factors.
        """
        states = tuple(map(given.get, self._inputs[unit]))
        key = unit, state, states
        fraction = self._fractions.get(key)
        if fraction is None:
            table, divisor = self._exact_table(unit, state)
            index = tuple(slice(None) if s is None else s for s in states)
            cells = np.asarray(table[index], dtype=table.dtype)
            if cells.dtype == object:
                fraction = int(cells.sum()), divisor * cells.size
            else:
                total, bits = _dyadic.exact_sum(cells)
                fraction = total, cells.size << bits
            if len(self._fractions) >= _MAX_FRACTIONS:
                self._fractions.clear()
            self._fractions[key] = fraction
        return fraction

    def _exact_table(self, unit: int, state: int) -> ExactTable:
        """Return the probability of a unit's state given all inputs, before rounding.

        These are floats, with the divisor 1, unless they are averages themselves.
        """
        source = self._source
        if isinstance(source, CauseMarginals):
            table, divisor = source.exact_factor(unit)
        else:
            table, divisor = source.compact_factor(unit), 1
        return table[..., state], divisor

    def averages(
        self, units: Sequence[int], given: Collection[int]
    ) -> list[tuple[NDArray[np.float64], tuple[int, ...]]]:
        """Return the units' probabilities given the inputs shared by multiple units.

        These are the inputs in ``given`` on which at least two of the units depend;
        all other inputs are averaged over. Because each non-shared input affects only
        one table, this does not change the average of the product over all states of
        ``given``. See :meth:`average` for the layout.
        """
        inputs = [self.inputs(unit).intersection(given) for unit in units]
        uses = Counter(p for own in inputs for p in own)
        shared = {p for p, n in uses.items() if n > 1}
        return [self.average(unit, shared) for unit in units]

    def likelihood(
        self, unit: int, state: int, purview: tuple[int, ...]
    ) -> NDArray[np.float64]:
        """Return the probability of a unit's state given each state of a purview.

        The table has one axis per purview unit, with size 1 if the unit does not
        depend on that purview unit. Inputs outside the purview are averaged over.
        """
        key = unit, state, purview, self._inputs[unit]
        table = self._cache.get(key)
        if table is None:
            table = self._source.compact_factor(unit)[..., state]
            table = marginalize_out(table, self._outside(unit, purview))
            table = np.asarray(self._align(table, unit, purview), order="C")
            self._keep(key, table)
        return table

    def scaled_likelihood(
        self, unit: int, state: int, purview: tuple[int, ...]
    ) -> Scaled:
        """Return :meth:`likelihood` in a form that cannot round a probability to 0."""
        inputs = self._inputs[unit]
        within = [p if p in purview else _CUT for p in inputs]
        sizes = dict(zip(within, self._source.compact_factor(unit).shape, strict=False))
        shape = [sizes.get(p, 1) for p in purview]
        if unit in self._exact:
            mantissas, exponents = _dyadic.scaled(
                *self.exact_average(unit, state, purview)
            )
        else:
            table = self._source.compact_factor(unit)[..., state]
            outside = self._outside(unit, purview)
            count = math.prod(table.shape[axis] for axis in outside)
            for axis in outside:
                table = table.sum(axis=axis, keepdims=True)
            mantissas, exponents = np.frexp(table)
            mantissas, shifts = np.frexp(mantissas / count)
            exponents = np.add(exponents, shifts, dtype=np.int64)
        return mantissas.reshape(shape), exponents.reshape(shape)

    def possible(self, unit: int, state: int, given: Mapping[int, int]) -> bool:
        """Return whether the probability of a state is positive before any rounding."""
        exact = self._exact.get(unit)
        table = self._source.compact_factor(unit) if exact is None else exact[0]
        index = [given.get(p, slice(None)) for p in self._inputs[unit]]
        return bool(np.any(table[(*index, state)] != 0))

    def smallest(self, unit: int, state: int) -> float:
        """Return the smallest positive probability of a state over a unit's inputs."""
        key = "smallest", unit, state
        found = self._cache.get(key)
        if found is None:
            table = self._source.compact_factor(unit)[..., state]
            found = float(table.min(initial=1.0, where=table > 0))
            self._cache[key] = found
        return found

    def product_is_safe(self, units: Sequence[int], states: Sequence[int]) -> bool:
        """Return whether no product of likelihoods can underflow a float.

        This considers any product of :meth:`likelihood` for these units in these
        states, regardless of the purview.
        """
        return math.prod(map(self._least, units, states)) > _SAFE_PRODUCT

    def _least(self, unit: int, state: int) -> float:
        """Return a lower bound on any positive entry of :meth:`likelihood`."""
        key = "least", unit, state
        bound = self._cache.get(key)
        if bound is None:
            # An average is at least one of its terms divided by their number.
            size = self._source.compact_factor(unit)[..., state].size
            bound = 0.0 if unit in self._exact else self.smallest(unit, state) / size
            self._cache[key] = bound
        return bound

    def _outside(self, unit: int, purview: Collection[int]) -> list[int]:
        """Return the axes of the inputs to average over."""
        return [a for a, p in enumerate(self._inputs[unit]) if p not in purview]

    def _align(
        self, table: NDArray[Any], unit: int, purview: tuple[int, ...]
    ) -> NDArray[Any]:
        """Return a table over a unit's inputs with one axis per purview unit instead."""
        sizes = dict(zip(self._inputs[unit], table.shape, strict=True))
        return table.reshape([sizes.get(u, 1) for u in purview])

    def _keep(self, key: Any, table: NDArray[np.float64]) -> None:
        """Make a result read-only, and store it if it is small."""
        table.setflags(write=False)
        if table.size <= _MAX_CACHED_ENTRIES and len(self._cache) < _MAX_CACHED:
            self._cache[key] = table
