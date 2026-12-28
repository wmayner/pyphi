# pyright: strict
"""Exact integer arithmetic for transition probabilities near the smallest float.

A float is an integer divided by a power of two, so sums and products of
probabilities can be computed exactly with Python integers and rounded once at
the end. The integers can be long, so each calculation has a size limit.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions

# A binary64 probability can cost 1,074 bits per factor. Limit
# each integer product separately and keep sparse input axes compact.
_MAX_CELLS = 4096
_SLICE_BITS = 20


def fits(alphabet: tuple[int, ...], output_size: int) -> bool:
    """Return whether a table over all inputs and outputs is within the size limit."""
    return len(alphabet) < _MAX_CELLS.bit_length() and (
        math.prod(alphabet) * output_size <= _MAX_CELLS
    )


def compact[T: np.generic](table: NDArray[T], *, outputs: int = 0) -> NDArray[T]:
    """Reduce the input axes that a table does not vary along to size 1."""
    for i, size in enumerate(table.shape[: table.ndim - outputs]):
        if size > 1 and np.array_equal(table.take(0, axis=i), table.take(1, axis=i)):
            table = table.take([0], axis=i)
    return table


def normalized_binary(table: NDArray[np.float64], unit: int) -> NDArray[np.float64]:
    """Divide each row of a binary table by its sum, once, keeping both probabilities."""
    total = table[..., :1] + table[..., 1:]
    if np.all(total == 1.0):
        return table
    if np.any(total <= 0.0):
        raise exceptions.InvalidTPM(f"unit {unit} has a zero-mass transition row")
    return table / total


def binary_ratio(selected: float, other: float) -> tuple[int, int]:
    """Return a probability as an exact fraction, given it and its complement as floats.

    The smaller of the two is converted exactly, and the other is its complement.
    """
    if selected <= other:
        return selected.as_integer_ratio()
    numerator, divisor = other.as_integer_ratio()
    return divisor - numerator, divisor


@dataclass(frozen=True, slots=True)
class Binary:
    """The probabilities of a binary unit's two states, as a pair of arrays.

    If one of them is very small, the float nearest to the other is 1. With both at hand,
    the larger one can still be computed exactly, as 1 minus the smaller
    (:func:`binary_ratio`).

    Attributes
    ----------
    selected : numpy.ndarray
        The probabilities that a calculation uses.
    other : numpy.ndarray
        The probability of the other state for each entry of ``selected``.
    """

    selected: NDArray[np.float64]
    other: NDArray[np.float64]

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of ``selected``, which is also that of ``other``."""
        return self.selected.shape

    def squeeze(self) -> Binary:
        """Return the pair without the axes of size 1."""
        return Binary(self.selected.squeeze(), self.other.squeeze())


def binary(table: NDArray[np.float64], letter: int | None = None) -> Binary:
    """Return the probabilities in a binary table together with those of the other state.

    ``letter`` chooses one next state, which removes the last axis. By default both next
    states are included.
    """
    if letter is None:
        return Binary(table, table[..., ::-1])
    return Binary(np.asarray(table[..., letter]), np.asarray(table[..., 1 - letter]))


type Likelihood = NDArray[np.float64] | Binary
type _Source = NDArray[np.generic] | Binary


def _slice(source: _Source, index: tuple[slice | int, ...]) -> _Source:
    if isinstance(source, Binary):
        return Binary(
            np.asarray(source.selected[index]), np.asarray(source.other[index])
        )
    return np.asarray(source[index])


def integers(values: Likelihood) -> tuple[NDArray[np.object_], int]:
    """Return floats as exact integers with a common divisor, which is a power of two."""
    # A compact factor can have many singleton axes. NumPy's flat
    # iterator rejects more than 32 dimensions even on a two-entry row.
    if isinstance(values, Binary):
        ratios = [
            binary_ratio(float(a), float(b))
            for a, b in zip(
                values.selected.reshape(-1), values.other.reshape(-1), strict=True
            )
        ]
    else:
        ratios = [float(value).as_integer_ratio() for value in values.reshape(-1)]
    divisor = max(d for _, d in ratios)
    numerators = [n * (divisor // d) for n, d in ratios]
    return np.array(numerators, dtype=object).reshape(values.shape), divisor


def exact_sum(values: NDArray[np.float64]) -> tuple[int, int]:
    """Return the sum of numbers between -1 and 1 without rounding.

    Returns
    -------
    tuple[int, int]
        Integers a and k such that the sum is a / 2ᵏ.
    """
    if values.size < 32:
        ratios = [value.as_integer_ratio() for value in values.ravel().tolist()]
        bits = max(d.bit_length() for _, d in ratios)
        return sum(n << (bits - d.bit_length()) for n, d in ratios), bits - 1
    mantissas, exponents = np.frexp(values.ravel())
    # Each number is an integer below 2⁵³ times a power of two. The halves of these
    # integers can be added as floats without rounding, for up to 2²⁶ numbers.
    high, low = np.divmod(np.ldexp(mantissas, 53), 2.0**27)
    lowest = int(exponents.min())
    total = 0
    for halves, shift in (high, 27), (low, 0):
        sums = np.bincount(exponents - lowest, weights=halves)
        total += sum(int(part) << (i + shift) for i, part in enumerate(sums.tolist()))
    return total, 53 - lowest


def background_weights(
    likelihoods: Iterable[Likelihood],
    alphabet: tuple[int, ...],
    system: tuple[int, ...],
) -> NDArray[np.object_]:
    """Return the likelihood of each background state, as exact integers up to a scale.

    The likelihoods are multiplied and summed over the system's inputs, keeping all
    axes. The scale cancels when the weights are normalized. Call this only after
    :func:`fits` has bounded the size of the full input space.
    """
    weights = np.ones(alphabet, dtype=object)
    for likelihood in likelihoods:
        weights *= integers(likelihood)[0]
    return weights.sum(axis=system, keepdims=True)


type _Scopes = tuple[int, ...]
type Factor = tuple[_Scopes, _Source]
type _Table = tuple[_Scopes, NDArray[np.object_]]


def _product(tables: list[_Table]) -> _Table:
    """Multiply tables of binary variables, with their axes matched by variable."""
    if len(tables) == 1:
        return tables[0]
    scope = tuple(sorted({i for axes, _ in tables for i in axes}))
    result = np.ones((2,) * len(scope), dtype=object)
    for axes, table in tables:
        result *= table.reshape(tuple(2 if i in axes else 1 for i in scope))
    return scope, result


def _joint_block(
    factors: list[Factor], order: list[int], fixed: dict[int, int]
) -> tuple[NDArray[np.object_], int]:
    """Multiply factors and sum over the variables in ``order``, with others held fixed.

    ``fixed`` gives the value of each variable that is held. Returns the sums as integers
    and their common divisor.
    """
    tables: list[_Table] = []
    divisor = 1
    for labels, source in factors:
        axes = labels
        rows = source
        if fixed:
            index = tuple(fixed.get(i, slice(None)) for i in axes)
            rows = _slice(source, index)
            axes = tuple(i for i in axes if i not in fixed)
        if isinstance(rows, Binary):
            factor, scale = integers(rows)
            divisor *= scale
        elif rows.dtype == np.float64:
            factor, scale = integers(np.asarray(rows, dtype=np.float64))
            divisor *= scale
        else:
            factor = np.asarray(rows, dtype=object)
        tables.append((axes, factor))
    for axis in order:
        touched = [t for t in tables if axis in t[0]]
        tables = [t for t in tables if axis not in t[0]]
        scope, product = _product(touched)
        reduced = product.sum(axis=scope.index(axis))
        other = tuple(i for i in scope if i != axis)
        tables.append((other, np.asarray(reduced, dtype=object)))
    return _product(tables)[1], divisor


def sum_product(
    factors: list[Factor],
    keep: tuple[int, ...] = (),
    *,
    retry: bool = True,
    extra_work: int = 0,
) -> tuple[NDArray[np.object_], int] | None:
    """Multiply binary factors and sum over all variables except ``keep``, exactly.

    Parameters
    ----------
    factors : list of tuple
        The factors. Each is a tuple of variables, in ascending order, and a table with
        one axis of size 2 for each of them. The entries are probabilities or integers.
    keep : tuple of int, optional
        The variables that are not summed over. Each must occur in a factor.
    retry : bool, optional
        Whether to compute the sum in parts if a table would be too large. Each part
        holds some of the variables at given values.
    extra_work : int, optional
        A number of table entries. A large one allows more parts.

    Returns
    -------
    tuple or None
        The sums as integers, with one axis for each variable in ``keep``, and their
        common divisor. ``None`` if a table would be too large.
    """
    from pyphi.core.repertoire_algebra import (
        _elimination_order,  # pyright: ignore[reportPrivateUsage]
    )

    if not factors:
        return np.ones((), dtype=object), 1
    if 1 << len(keep) > _MAX_CELLS:
        return None
    scopes = [tuple(("z" if i in keep else "m", i) for i in axes) for axes, _ in factors]
    sizes = {v: 2 for scope in scopes for v in scope}
    # A joint numerator can carry 1,074 bits per probability factor.
    limit = min(_MAX_CELLS, _MAX_CELLS * 11 // len(factors))
    if retry:
        limit = min(_MAX_CELLS, max(limit, 1 << len(keep)))
    # Limit block count times maximum block size to a million cells
    # or the larger of the supplied budget and the largest existing
    # table. Unaffected factors may recur.
    width = limit.bit_length() - 1
    splits = (
        max(width, _SLICE_BITS, extra_work.bit_length() - 1, *map(len, scopes)) - width
    )
    fixed: list[int] = []
    while (plan := _elimination_order(scopes, sizes, limit)) is None:
        if not retry or len(fixed) == splits:
            return None
        # Prefer an input shared by wide tables. Every slice uses the
        # same shapes, so all branches share the elimination order.
        scores: dict[tuple[str, int], int] = {}
        for scope in scopes:
            for v in scope:
                if v[0] == "m":
                    scores[v] = scores.get(v, 0) + (1 << len(scope))
        if not scores:
            return None
        pivot = max(scores, key=scores.__getitem__)
        fixed.append(pivot[1])
        scopes = [tuple(v for v in scope if v != pivot) for scope in scopes]

    order = [i for _, i in plan]
    if not fixed:
        return _joint_block(factors, order, {})

    # A slice can have a smaller binary denominator than its sibling.
    # Restore those relative factors before adding the branch totals.
    weights = np.zeros((2,) * len(keep), dtype=object)
    common = 1
    for state in range(1 << len(fixed)):
        bits = {i: (state >> j) & 1 for j, i in enumerate(fixed)}
        part, divisor = _joint_block(factors, order, bits)
        if divisor > common:
            weights *= divisor // common
            common = divisor
        weights += part * (common // divisor)
    return weights, common


def connected_outputs(
    parents: Iterable[tuple[int, ...]], keep: tuple[int, ...]
) -> list[int]:
    """Return which outputs are connected to any of the inputs in ``keep``.

    An output is connected if it depends on one of these inputs, or if it shares any
    input with a connected output. ``parents`` gives the inputs of each output.
    """
    uses: dict[int, list[int]] = {}
    scopes = list(parents)
    for i, scope in enumerate(scopes):
        for p in scope:
            uses.setdefault(p, []).append(i)
    pending = list(keep)
    relevant: set[int] = set()
    while pending:
        for i in uses.pop(pending.pop(), ()):
            if i not in relevant:
                relevant.add(i)
                pending.extend(scopes[i])
    return sorted(relevant)


def observed_factors(likelihoods: Iterable[Likelihood]) -> list[Factor]:
    """Return likelihoods as factors, each with the inputs that it depends on.

    An axis of size 1 means that a likelihood does not depend on that input.
    """
    return [
        (tuple(i for i, s in enumerate(row.shape) if s > 1), row.squeeze())
        for row in likelihoods
    ]


def _hidden_components(
    factors: list[Factor], keep: tuple[int, ...]
) -> Iterable[list[Factor]]:
    """Yield groups of factors that share no variables except those in ``keep``."""
    uses: dict[int, list[int]] = {}
    for j, (scope, _) in enumerate(factors):
        for i in scope:
            if i not in keep:
                uses.setdefault(i, []).append(j)
    seen: set[int] = set()
    for j in range(len(factors)):
        if j in seen:
            continue
        component: list[Factor] = []
        todo = [j]
        while todo:
            k = todo.pop()
            if k not in seen:
                seen.add(k)
                component.append(factors[k])
                for i in factors[k][0]:
                    todo.extend(uses.pop(i, ()))
        yield component


def _posterior_product(
    factors: list[Factor], keep: tuple[int, ...]
) -> tuple[NDArray[np.object_], int] | None:
    """Return :func:`sum_product`, trying further ways if a table would be too large.

    The first is to allow more parts, as many as a calculation with floats would need.
    The second is to hold variables that several factors share, until the factors
    separate into groups (:func:`_hidden_components`). Each group is then summed by
    itself, and the results are multiplied. ``None`` is returned if this fails too.
    """
    from pyphi.core.repertoire_algebra import elimination_work_entries
    from pyphi.core.tpm.marginalization import (
        _MAX_INTERMEDIATE_ELEMENTS,  # pyright: ignore[reportPrivateUsage]
    )

    result = sum_product(factors, keep)
    if result is not None or 1 << len(keep) > _MAX_CELLS:
        return result

    scopes = [tuple(("z" if i in keep else "m", i) for i in axes) for axes, _ in factors]
    sizes = {v: 2 for scope in scopes for v in scope}
    entries = elimination_work_entries(scopes, sizes, _MAX_INTERMEDIATE_ELEMENTS)
    work = min(entries or 0, _MAX_INTERMEDIATE_ELEMENTS)
    if work >= 2 << _SLICE_BITS:
        result = sum_product(factors, keep, extra_work=work)
        if result is not None:
            return result

    # Keep shared inputs as temporary labels while contracting the
    # separated components. Each recursive call has fewer factors.
    uses = Counter(i for axes, _ in factors for i in axes if i not in keep)
    shared = [i for i, count in uses.most_common() if count > 1]
    labels = set(keep)
    parts = list(_hidden_components(factors, keep))
    for i in shared:
        if len(parts) > 1 or 2 << len(labels) > _MAX_CELLS:
            break
        labels.add(i)
        parts = list(_hidden_components(factors, tuple(labels)))
    if len(parts) <= 1:
        return None
    tables: list[_Table] = []
    divisor = 1
    for part in parts:
        scope = tuple(sorted({i for axes, _ in part for i in axes if i in labels}))
        term = _posterior_product(part, scope)
        if term is None:
            return None
        table, scale = term
        divisor *= scale
        tables.append((scope, table))
    order, product = _product(tables)
    temporary = tuple(j for j, i in enumerate(order) if i not in keep)
    if temporary:
        product = np.asarray(product.sum(axis=temporary), dtype=object)
    return product, divisor


def weight_blocks(
    likelihoods: Iterable[Likelihood], keep: tuple[int, ...]
) -> Iterable[tuple[tuple[tuple[int, int], ...], int] | None]:
    """Yield the likelihood of each state of the inputs in ``keep``, one block at a time.

    Each block is a tuple of pairs and a divisor. A pair is the number of a state, in
    little-endian order, and its likelihood times the divisor, as an integer. States with
    a likelihood of 0 are left out. Each block has its own divisor. If a table would be
    too large, the last item is ``None``.
    """
    yield from factor_blocks(observed_factors(likelihoods), keep)


def factor_blocks(
    factors: list[Factor], keep: tuple[int, ...]
) -> Iterable[tuple[tuple[tuple[int, int], ...], int] | None]:
    """Yield the blocks of :func:`weight_blocks` for likelihoods given as factors."""
    width = min(len(keep), _MAX_CELLS.bit_length() - 1)
    block = 0
    while block < 1 << (len(keep) - width):
        bits = {i: (block >> j) & 1 for j, i in enumerate(keep[width:])}
        rows: list[Factor] = []
        for axes, table in factors:
            index = tuple(bits.get(i, slice(None)) for i in axes)
            rows.append((tuple(i for i in axes if i not in bits), _slice(table, index)))
        result = _posterior_product(rows, keep[:width])
        if result is None:
            if block == 0 and width > 0:
                width -= 1
                continue
            yield None
            return
        weights, divisor = result
        yield (
            tuple(
                ((block << width) + j, int(w))
                for j, w in enumerate(weights.ravel(order="F"))
                if w
            ),
            divisor,
        )
        block += 1


def projected_weights(
    likelihoods: Iterable[Likelihood],
    keep: tuple[int, ...],
    *,
    retry: bool = False,
) -> NDArray[np.object_] | None:
    """Return the likelihood of each state of the inputs in ``keep``, as integers.

    The result has one axis, with the states in little-endian order. The likelihoods have
    a common divisor, which is not returned. ``retry`` allows the slower ways of
    :func:`_posterior_product`. ``None`` is returned if a table would be too large.
    """
    factors = observed_factors(likelihoods)
    result = (
        _posterior_product(factors, keep)
        if retry
        else sum_product(factors, keep, retry=False)
    )
    return None if result is None else result[0].ravel(order="F")


@dataclass(slots=True)
class DyadicSum:
    """An exact sum of fractions whose divisors are powers of two.

    Of two such divisors one is always a multiple of the other, so fractions can be added
    without finding a greatest common divisor.
    """

    numerator: int = 0
    divisor: int = 1

    def add(self, value: int, scale: int) -> None:
        """Add ``value / scale`` to the sum, where ``scale`` is a power of two."""
        if not value:
            return
        shift = scale.bit_length() - self.divisor.bit_length()
        if shift > 0:
            self.numerator <<= shift
            self.divisor = scale
        else:
            value <<= -shift
        self.numerator += value

    def normalized(self, mass: DyadicSum, count: int = 1) -> float:
        """Return the sum divided by ``mass`` and by ``count``, rounded once."""
        return (self.numerator * mass.divisor) / (self.divisor * mass.numerator * count)


def average_cells(
    factors: list[Factor],
    keep: tuple[int, ...],
    parents: tuple[int, ...],
    forward: NDArray[np.float64],
    result: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> None:
    """Compute some entries of an average of transition probabilities, exactly.

    This is for a table that is too large to be converted to integers as a whole. The
    average is over the states of the inputs in ``keep``, weighted by their likelihoods
    (:func:`factor_blocks`). The entries that ``mask`` marks are computed one by one,
    rounded once and written to ``result``.

    Raises
    ------
    pyphi.exceptions.IntractableCauseInversionError
        If the likelihoods cannot be computed because a table would be too large.
    """
    from itertools import batched

    # Positive rows in an explicit forward table cost at least this
    # many cells already. Limit the exact accumulators to one batch.
    shape = (2,) * (len(parents) - len(keep) + 1)
    bits = tuple(keep.index(p) if p in keep else -1 for p in parents)
    marked = mask.reshape(shape)
    selected = (idx for idx in np.ndindex(shape) if marked[idx])
    for cells in batched(selected, _MAX_CELLS, strict=False):
        partial = [DyadicSum() for _ in cells]
        mass = DyadicSum()
        for block in factor_blocks(factors, keep):
            if block is None:
                raise exceptions.IntractableCauseInversionError(
                    "cannot resolve a cause probability near the subnormal range "
                    "within the integer posterior budget"
                )
            posterior, scale = block
            mass.add(sum(w for _, w in posterior), scale)
            for j, cell in enumerate(cells):
                letter = cell[-1]
                for exterior, weight in posterior:
                    fixed = iter(cell[:-1])
                    index = tuple(
                        next(fixed) if b < 0 else (exterior >> b) & 1 for b in bits
                    )
                    row = forward[index]
                    num, den = binary_ratio(float(row[letter]), float(row[1 - letter]))
                    partial[j].add(num * weight, den * scale)
        for cell, value in zip(cells, partial, strict=True):
            # The full-rank layout has extra singleton axes.
            indices = iter(cell)
            location = tuple(next(indices) if size > 1 else 0 for size in result.shape)
            result[location] = value.normalized(mass)


def replace(
    result: NDArray[np.float64],
    mask: NDArray[np.bool_],
    numerator: NDArray[np.object_],
    divisor: int,
) -> None:
    """Write ``numerator / divisor`` to the entries that ``mask`` marks, rounded once."""
    selected = numerator.reshape(result.shape)[mask]
    result[mask] = [int(n) / divisor for n in selected]
