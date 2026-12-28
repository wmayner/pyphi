# pyright: strict
"""A system's transition probabilities with its background units accounted for.

The units of a substrate outside a candidate system are its background. They
contribute nothing to the system's cause-effect power, so their influence is
removed from the transition probabilities first:

- For effects, the background units are held in their current states (Albantakis et
  al. 2023, Eq. 3). This is
  :meth:`FactoredTPM.condition <pyphi.core.tpm.factored.FactoredTPM.condition>`.
- For causes, :func:`cause_marginal` averages over the previous states of the
  background units, weighted by their probability given the current state of the
  whole substrate (Eq. 4). :func:`cause_conditioned` instead holds them in given
  states, the convention used for IIT 3.0.

All of these are forward probabilities, of a unit's state given the preceding
state. The backward probabilities of a cause repertoire follow from them by
Bayes' rule (:func:`pyphi.core.repertoire_algebra.cause_repertoire`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions
from pyphi.numerics import SMALLEST_NORMAL

from . import _dyadic
from ._support import require_predecessor
from .factored import FactoredTPM

# Cap on any single intermediate array in the sum-product contraction
# (~1 GiB of float64). Densely coupled substrates whose cheapest elimination
# step exceeds this fail fast with an informative error instead of OOM.
_MAX_INTERMEDIATE_ELEMENTS = 2**27

# The same for exact integers. Each can take a kilobyte or more.
_MAX_INTEGER_ELEMENTS = 2**18

# A product of up to this many entries is formed at once. Planning a better
# order of the sums would take longer.
_SMALL_PRODUCT = 2**12

type _Table = tuple[NDArray[Any], tuple[int, ...]]
"""An array, and the units whose states its axes stand for, in ascending order."""

type ExactTable = tuple[NDArray[Any], int]
"""Probabilities as exact integers, and the integer to divide them by."""


class CauseMarginals:
    """Each system unit's transition probabilities given the system's previous state.

    :attr:`System.cause_marginal <pyphi.system.System.cause_marginal>` returns one.
    ``factor(i)[(*s, v)]`` is the probability that unit ``i`` is in state ``v``
    when the previous state was ``s``, with the background units accounted for
    as in :func:`cause_marginal` or :func:`cause_conditioned`. Only the system's
    units have a factor.

    Parameters
    ----------
    tables : mapping of int to numpy.ndarray
        For each unit of the system, its transition probabilities, with one axis per
        parent and a last axis for the unit's own state.
    parents : mapping of int to tuple of int
        For each unit of the system, its parents, in ascending order.
    n_units : int
        The number of units of the substrate.
    exact : mapping of int to tuple, optional
        The probabilities of those units for which some are too small to be stored
        accurately as floats, as integers and their common divisor.
    average : callable, optional
        Returns the tables that are averages over the background units in the form of
        ``exact``. It is called when :meth:`exact_factor` first needs one of them.
    roundings : int, optional
        The largest number of rounded operations by which such an average was computed.
    """

    __slots__ = (
        "_average",
        "_averages",
        "_n_units",
        "_parents",
        "_tables",
        "exact",
        "roundings",
    )

    def __init__(
        self,
        tables: Mapping[int, NDArray[np.float64]],
        parents: Mapping[int, tuple[int, ...]],
        n_units: int,
        exact: Mapping[int, ExactTable] | None = None,
        average: Callable[[], Mapping[int, ExactTable]] | None = None,
        roundings: int = 0,
    ) -> None:
        self._tables = dict(tables)
        self._parents = dict(parents)
        self._n_units = n_units
        self.exact = dict(exact or {})
        self.roundings = roundings
        self._average = average
        self._averages: Mapping[int, ExactTable] = {}

    @property
    def indices(self) -> tuple[int, ...]:
        """The units of the system, in ascending order."""
        return tuple(sorted(self._tables))

    def parents(self, i: int) -> tuple[int, ...]:
        """Return the units that unit ``i``'s probabilities are conditional on.

        Parameters
        ----------
        i : int
            The index of the unit, one of :attr:`indices`.

        Returns
        -------
        tuple of int
            Units of the system, in ascending order. They index the axes of
            :meth:`compact_factor`.
        """
        return self._parents[i]

    def compact_factor(self, i: int) -> NDArray[np.float64]:
        """Return unit ``i``'s probabilities, as a table over its parents.

        Parameters
        ----------
        i : int
            The index of the unit, one of :attr:`indices`.

        Returns
        -------
        numpy.ndarray
            An array with one axis for each of :meth:`parents`, for its previous state,
            and a last axis for unit ``i``'s own state.
        """
        return self._tables[i]

    def exact_factor(self, i: int) -> ExactTable:
        """Return unit ``i``'s probabilities without the rounding of any average.

        Parameters
        ----------
        i : int
            The index of the unit, one of :attr:`indices`.

        Returns
        -------
        table : numpy.ndarray
            The probabilities, multiplied by the divisor and laid out as in
            :meth:`compact_factor`. Averages over the background are integers. If their
            exact sums would be too large, and if there is nothing to average, this is
            the table of floats.
        divisor : int
            The number to divide the entries by.
        """
        if i in self.exact:
            return self.exact[i]
        average = self._average
        if average is not None:
            try:
                self._averages = average()
            except exceptions.IntractableCauseInversionError:
                self._averages = {}
            self._average = None
        return self._averages.get(i, (self._tables[i], 1))

    def factor(self, i: int) -> NDArray[np.float64]:
        """Return unit ``i``'s probabilities given the previous state of the system.

        Parameters
        ----------
        i : int
            The index of the unit, one of :attr:`indices`.

        Returns
        -------
        numpy.ndarray
            A view of :meth:`compact_factor` with one axis per unit of the substrate,
            for its previous state, and a last axis for unit ``i``'s own state. The axes
            of the background units, and of units that unit ``i`` does not depend on,
            have size 1. A substrate of more than 63 units has too many for this.
        """
        table = self._tables[i]
        shape = [1] * self._n_units
        for parent, size in zip(self._parents[i], table.shape, strict=False):
            shape[parent] = size
        return table.reshape((*shape, table.shape[-1]))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CauseMarginals):
            return NotImplemented
        return self._parents == other._parents and all(
            np.array_equal(table, other._tables[i]) for i, table in self._tables.items()
        )

    def __hash__(self) -> int:
        return hash(
            tuple(
                (i, self._parents[i], (self._tables[i] + 0.0).tobytes())
                for i in self.indices
            )
        )


def _multiply(tables: Sequence[_Table]) -> _Table:
    """Return the product of some tables, as a table over all of their units."""
    units = tuple(sorted({u for _, own in tables for u in own}))
    product: Any = None
    for array, own in tables:
        sizes = iter(array.shape)
        aligned = array.reshape([next(sizes) if u in own else 1 for u in units])
        product = aligned if product is None else product * aligned
    # An operation on integer arrays without axes returns a bare integer.
    return np.asarray(product, dtype=tables[0][0].dtype), units


def _eliminate(tables: Sequence[_Table], keep: Collection[int]) -> list[_Table]:
    """Multiply tables and sum the product over the states of all units not in ``keep``.

    The units are summed over one at a time: the tables that depend on the unit are
    multiplied, and their product is replaced by its sum. The next unit is always the one
    for which this product is smallest. If the product of all tables is small, it is
    formed at once.

    Returns
    -------
    list of tuple
        Tables whose product is the result. They are not multiplied because the product
        could be large.

    Raises
    ------
    pyphi.exceptions.IntractableCauseInversionError
        If a product would have too many entries.
    """
    sizes = {
        u: size
        for array, units in tables
        for u, size in zip(units, array.shape, strict=True)
    }
    drop = sorted(sizes.keys() - set(keep))
    if not drop:
        return list(tables)
    dtype = tables[0][0].dtype
    if math.prod(sizes.values()) <= _SMALL_PRODUCT and not dtype.hasobject:
        array, units = _multiply(tables)
        for u in drop:
            array, units = _sum_out(array, units, u)
        return [(array, units)]

    # Plan all sums first, so that a network that is too dense is refused at once.
    near: dict[int, set[int]] = {u: set() for u in sizes}
    for _, units in tables:
        for u in units:
            near[u].update(units)

    def entries(unit: int) -> int:
        return math.prod(sizes[u] for u in near[unit])

    cost = {u: entries(u) for u in drop}
    order: list[int] = []
    while cost:
        unit = min(cost, key=cost.__getitem__)
        _check_intermediate(cost.pop(unit), dtype)
        order.append(unit)
        linked = near.pop(unit) - {unit}
        for u in linked:
            near[u] = (near[u] | linked) - {unit}
            if u in cost:
                cost[u] = entries(u)

    left = dict(enumerate(tables))
    users: dict[int, list[int]] = {u: [] for u in sizes}
    for k, (_, units) in left.items():
        for u in units:
            users[u].append(k)
    for new, unit in enumerate(order, start=len(tables)):
        product = _multiply([left.pop(k) for k in users[unit] if k in left])
        left[new] = _sum_out(*product, unit)
        for u in left[new][1]:
            users[u].append(new)
    return list(left.values())


def _sum_out(array: NDArray[Any], units: tuple[int, ...], unit: int) -> _Table:
    """Sum a table over the states of one of its units."""
    axis = units.index(unit)
    summed = np.asarray(array.sum(axis=axis), dtype=array.dtype)
    return summed, units[:axis] + units[axis + 1 :]


def _check_intermediate(size: int, dtype: np.dtype[Any]) -> None:
    """Raise an error if a table would have too many entries."""
    exact = " of exact integers" if dtype.hasobject else ""
    limit = _MAX_INTEGER_ELEMENTS if exact else _MAX_INTERMEDIATE_ELEMENTS
    if size > limit:
        raise exceptions.IntractableCauseInversionError(
            f"cause inversion would materialize an intermediate of {size} "
            f"elements{exact} (cap: {limit}); the substrate's "
            f"coupling is too dense for the reduced inversion"
        )


def joint_weights(
    likelihoods: Sequence[NDArray[np.float64]], keep: Collection[int]
) -> NDArray[Any]:
    """Return a multiple of the likelihood of each state of some inputs.

    Parameters
    ----------
    likelihoods : sequence of numpy.ndarray
        For each observed unit, the probability of its state given the previous state of
        the substrate. Each array has one axis per unit of the substrate, with size 1 if
        the observed unit does not depend on it.
    keep : collection of int
        The units whose states to tell apart. The product of the likelihoods is summed
        over the states of all others.

    Returns
    -------
    numpy.ndarray
        One axis per unit in ``keep``, in ascending order. The entries are floats, or
        exact integers if a product was too small for a float.
    """
    tables: list[_Table] = [
        (table.squeeze(), tuple(u for u, size in enumerate(table.shape) if size > 1))
        for table in likelihoods
    ]
    try:
        with np.errstate(under="raise"):
            return _multiply(_eliminate(tables, keep))[0]
    except FloatingPointError:
        exact = [(_dyadic.integers(table)[0], units) for table, units in tables]
        return _multiply(_eliminate(exact, keep))[0]


def _sum_background(
    table: NDArray[Any], axes: Sequence[int], weight: NDArray[Any]
) -> NDArray[Any]:
    """Sum a unit's table over some inputs, each state multiplied by its weight."""
    inputs = [a for a in range(table.ndim - 1) if a not in axes]
    # With the unit's own state before the other inputs, NumPy's innermost
    # loop is long even if the unit has only two states.
    ordered = table.transpose([*axes, table.ndim - 1, *inputs])
    rows = np.ascontiguousarray(ordered).reshape(weight.size, -1)
    total = (rows * weight.reshape(-1, 1)).reshape(*weight.shape, -1)
    # One input at a time, as in a pairwise summation, for a small rounding error.
    for _ in axes:
        total = total.sum(axis=0)
    total = total.reshape(ordered.shape[len(axes) :])
    return total.transpose([*range(1, total.ndim), 0])


def _weighted_sums(
    tables: Mapping[int, NDArray[Any]],
    likelihoods: Sequence[_Table],
    parents: Mapping[int, tuple[int, ...]],
    system: Collection[int],
) -> dict[int, tuple[NDArray[Any], Any]]:
    """Return the numerator and the denominator of Eq. 4 for each unit in ``tables``.

    ``likelihoods`` holds the probability of each observed unit's current state given its
    inputs. The entries may be floats or exact integers.
    """
    background = {i: tuple(p for p in parents[i] if p not in system) for i in tables}
    weights = _eliminate(likelihoods, {p for own in background.values() for p in own})
    scopes = [units for _, units in weights]
    joint: dict[tuple[int, ...], NDArray[Any]] = {}
    sums: dict[int, tuple[NDArray[Any], Any]] = {}
    for i, own in background.items():
        if own not in joint:
            linked = _dyadic.connected_outputs(scopes, own) if len(scopes) > 1 else [0]
            joint[own], _ = _multiply(_eliminate([weights[k] for k in linked], own))
        axes = [axis for axis, p in enumerate(parents[i]) if p in own]
        sums[i] = _sum_background(tables[i], axes, joint[own]), joint[own].sum()
    return sums


def _observed(
    parents: Mapping[int, tuple[int, ...]], units: Iterable[int], system: Collection[int]
) -> list[int]:
    """Return the units whose current state bears on the background inputs of ``units``.

    Any other would multiply the weights of all background states by the same factor.
    """
    inputs = {p for i in units for p in parents[i] if p not in system}
    return _dyadic.connected_outputs(parents.values(), tuple(inputs))


def _count_roundings(tpm: FactoredTPM, system: Collection[int]) -> int:
    """Return how many rounded operations an average over the background takes at most.

    The average is a weighted sum divided by the sum of the weights. To compute the
    weights, one probability of each unit is multiplied into a product, and the states of
    each unit are summed over. The errors of the weights count in both sums. The weights
    are summed in blocks of 128 numbers, in eight running sums each, and the blocks in
    pairs.
    """
    sizes = tpm.alphabet_sizes
    states = math.prod(size for i, size in enumerate(sizes) if i not in system)
    weights = sum(size + 1 for size in sizes)
    total = min(states - 1, 24 + states.bit_length())
    return 2 * weights + sum(sizes) + total + 2


def _exact_averages(
    tpm: FactoredTPM,
    state: tuple[int, ...],
    units: Sequence[int],
    system: Collection[int],
) -> dict[int, ExactTable]:
    """Average units' tables over their background inputs without rounding.

    This is :func:`_average_background` with exact integers.
    """
    parents = {i: tpm.parents(i) for i in range(tpm.n_units)}
    tables = {i: _dyadic.integers(tpm.compact_factor(i)) for i in units}
    observed = {
        k: tpm.compact_factor(k)[..., state[k]]
        for k in _observed(parents, units, system)
    }
    sums = _weighted_sums(
        {i: table for i, (table, _) in tables.items()},
        [(_dyadic.integers(table)[0], parents[k]) for k, table in observed.items()],
        parents,
        system,
    )
    return {i: (total, tables[i][1] * weight) for i, (total, weight) in sums.items()}


def _average_background(
    tpm: FactoredTPM,
    state: tuple[int, ...],
    units: Sequence[int],
    system: Collection[int],
) -> tuple[dict[int, NDArray[np.float64]], dict[int, ExactTable]]:
    """Average units' tables over their background inputs, for :func:`cause_marginal`.

    The averages are computed with floats. Those of a unit are computed again with exact
    integers, and rounded once, if one of them could be inaccurate or is close to the
    smallest float.

    Returns
    -------
    averages : dict of int to numpy.ndarray
        The averages for each unit in ``units``.
    exact : dict of int to tuple
        All averages of those units for which one is too small for a float.
    """
    parents = {i: tpm.parents(i) for i in range(tpm.n_units)}
    outputs = _observed(parents, units, system)
    underflow: list[str] = []
    averages: dict[int, NDArray[np.float64]] = {}
    doubtful: list[int] = []
    try:
        with np.errstate(
            under="call", over="raise", call=lambda kind, _: underflow.append(kind)
        ):
            sums = _weighted_sums(
                {i: tpm.compact_factor(i) for i in units},
                [(tpm.compact_factor(k)[..., state[k]], parents[k]) for k in outputs],
                parents,
                system,
            )
    except FloatingPointError:
        doubtful = list(units)
    else:
        # A product of two floats that underflows is off by at most half of the
        # smallest float. Each such error enters a sum at most once per state of
        # the inputs. A sum above this bound is still accurate to a float's
        # precision.
        states = math.prod(
            tpm.alphabet_sizes[p] for p in {p for k in outputs for p in parents[k]}
        )
        least = min((states * (len(outputs) + 1)).bit_length() - 1018, 1023)
        for i, (total, weight) in sums.items():
            if underflow and total.min() < math.ldexp(1.0, least):
                doubtful.append(i)
                continue
            average = averages[i] = total / weight
            if ((average < 2 * SMALLEST_NORMAL) & (total > 0)).any():
                doubtful.append(i)
    if not doubtful:
        return averages, {}

    exact: dict[int, ExactTable] = {}
    for i, (total, divisor) in _exact_averages(tpm, state, doubtful, system).items():
        average = averages[i] = np.asarray(total / divisor, dtype=np.float64)
        if ((average < SMALLEST_NORMAL) & (total != 0)).any():
            exact[i] = total, divisor
    return averages, exact


def cause_marginal(
    tpm: FactoredTPM, state: tuple[int, ...], unit_indices: tuple[int, ...]
) -> CauseMarginals:
    """Return each unit's transition probabilities given the system's previous state.

    The previous states of the background units are averaged out, weighted by
    their probability given the current state of the whole substrate, with a
    uniform prior (Albantakis et al. 2023, Eq. 4).

    Parameters
    ----------
    tpm : FactoredTPM
        The TPM of the substrate.
    state : tuple of int
        The current state of the whole substrate, one entry per unit.
    unit_indices : tuple of int
        The units of the system. All other units are background.

    Returns
    -------
    CauseMarginals
        One table per system unit. The product of their entries for the system's
        current state is the probability that a given previous state of the system
        leads to it.

    Raises
    ------
    pyphi.exceptions.StateUnreachableBackwardsError
        If no previous state of the substrate leads to ``state``.
    pyphi.exceptions.IntractableCauseInversionError
        If an intermediate array would be too large because the units are too
        densely connected.

    Notes
    -----
    For a unit ``i``, a previous state ``s`` of the system and a state ``v`` of the
    unit, the probability is::

        Σ_w P(s_i = v | s, w) · weight(w) / Σ_w weight(w)

    where ``w`` runs over the previous states of the background units and
    ``weight(w)`` is the probability of the substrate's current state, summed over the
    previous states of the system. The sums are over one unit at a time (variable
    elimination), so there is never a table of all states of the substrate.
    """
    require_predecessor(tpm, state)
    system = frozenset(unit_indices)
    tables = {i: tpm.compact_factor(i) for i in unit_indices}
    parents = {i: tuple(p for p in tpm.parents(i) if p in system) for i in unit_indices}
    affected = [i for i in unit_indices if not system.issuperset(tpm.parents(i))]
    if not affected:
        return CauseMarginals(tables, parents, tpm.n_units)
    averages, exact = _average_background(tpm, state, affected, system)
    return CauseMarginals(
        {**tables, **averages},
        parents,
        tpm.n_units,
        exact,
        average=partial(_exact_averages, tpm, state, affected, system),
        roundings=_count_roundings(tpm, system),
    )


def cause_conditioned(
    tpm: FactoredTPM,
    unit_indices: tuple[int, ...],
    background: Mapping[int, int],
) -> CauseMarginals:
    """Return each unit's transition probabilities with the background held fixed.

    This replaces :func:`cause_marginal` when
    ``config.formalism.iit.background_conditioning`` is
    ``"CONDITION_CURRENT_STATE"``, the convention of PyPhi 1.x and IIT 3.0. The
    previous states of the background units are taken to be the given ones instead
    of being averaged over.

    Parameters
    ----------
    tpm : FactoredTPM
        The TPM of the substrate.
    unit_indices : tuple of int
        The units of the system.
    background : mapping of int to int
        The background units, each with the state to hold it in.

    Returns
    -------
    CauseMarginals
        One table per system unit, laid out as for :func:`cause_marginal`.
    """
    conditioned = tpm.condition(background)
    return CauseMarginals(
        {i: conditioned.compact_factor(i) for i in unit_indices},
        {i: conditioned.parents(i) for i in unit_indices},
        tpm.n_units,
    )
