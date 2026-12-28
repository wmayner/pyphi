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

from pyphi.core.tpm._unit_ops import marginalize_out
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.core.tpm.marginalization import CauseMarginals

type Scaled = tuple[NDArray[np.float64], NDArray[np.int64]]
"""Numbers as mantissas and binary exponents, which can be too small for floats."""

# Stands for an input whose connection is cut. No unit has this index.
_CUT = -1

# Keep at most 32,768 results with at most 256 entries each (64 MiB).
_MAX_CACHED = 2**15
_MAX_CACHED_ENTRIES = 2**8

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
    """

    __slots__ = ("_cache", "_exact", "_inputs", "_source")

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
        self._inputs = {
            i: tuple(p if cm[p, i] else _CUT for p in source.parents(i)) for i in units
        }

    def inputs(self, unit: int) -> frozenset[int]:
        """Return the units that a unit's probabilities depend on, without those cut."""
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

    def averages(
        self, units: Sequence[int], given: Collection[int]
    ) -> list[tuple[NDArray[np.float64], tuple[int, ...]]]:
        """Return the units' probabilities given those inputs that some of them share.

        These are the inputs in ``given`` that at least two of the units depend on. The
        others are averaged over. Each of those affects only one table, so this does not
        change the average of the tables' product over all states of ``given``. See
        :meth:`average` for the layout.
        """
        inputs = [self.inputs(unit).intersection(given) for unit in units]
        uses = Counter(p for own in inputs for p in own)
        shared = {p for p, n in uses.items() if n > 1}
        return [self.average(unit, shared) for unit in units]

    def likelihood(
        self, unit: int, state: int, purview: tuple[int, ...]
    ) -> NDArray[np.float64]:
        """Return the probability of a unit's state given each state of a purview.

        The table has one axis per purview unit. It has size 1 if the unit does not
        depend on that one. The unit's inputs outside the purview are averaged over.
        """
        key = unit, state, purview, self._inputs[unit]
        table = self._cache.get(key)
        if table is None:
            table = self._source.compact_factor(unit)[..., state]
            table = marginalize_out(table, self._outside(unit, purview))
            table = np.ascontiguousarray(self._align(table, unit, purview))
            self._keep(key, table)
        return table

    def scaled_likelihood(
        self, unit: int, state: int, purview: tuple[int, ...]
    ) -> Scaled:
        """Return a multiple of :meth:`likelihood` that no rounding can turn into 0.

        The inputs outside the purview are summed over instead of averaged over.
        """
        outside = self._outside(unit, purview)
        if unit not in self._exact:
            table = self._source.compact_factor(unit)[..., state]
            for axis in outside:
                table = table.sum(axis=axis, keepdims=True)
            mantissa, exponent = np.frexp(self._align(table, unit, purview))
            return mantissa, exponent.astype(np.int64)
        numerators = self._exact[unit][0][..., state]
        for axis in outside:
            numerators = numerators.sum(axis=axis, keepdims=True)
        numerators = self._align(np.asarray(numerators, object), unit, purview)
        sizes = [int(x).bit_length() for x in numerators.flat]
        parts = [
            int(x) / (1 << size) for x, size in zip(numerators.flat, sizes, strict=True)
        ]
        shape = numerators.shape
        return np.array(parts).reshape(shape), np.array(sizes, np.int64).reshape(shape)

    def possible(self, unit: int, state: int, given: Mapping[int, int]) -> bool:
        """Return whether the probability of a state is positive before any rounding."""
        exact = self._exact.get(unit)
        table = self._source.compact_factor(unit) if exact is None else exact[0]
        index = [given.get(p, slice(None)) for p in self._inputs[unit]]
        return bool(np.any(table[(*index, state)] != 0))

    def product_is_safe(self, units: Sequence[int], states: Sequence[int]) -> bool:
        """Return whether no product of likelihoods can be too small for a float.

        This considers any product of :meth:`likelihood` for these units in these
        states, whatever the purview.
        """
        return math.prod(map(self._least, units, states)) > _SAFE_PRODUCT

    def _least(self, unit: int, state: int) -> float:
        """Return a lower bound on any positive entry of :meth:`likelihood`."""
        key = "least", unit, state
        bound = self._cache.get(key)
        if bound is None:
            table = self._source.compact_factor(unit)[..., state]
            least = float(table.min(initial=1.0, where=table > 0))
            # An average is at least one of its terms divided by their number.
            bound = 0.0 if unit in self._exact else least / table.size
            self._cache[key] = bound
        return bound

    def _outside(self, unit: int, purview: tuple[int, ...]) -> list[int]:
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
