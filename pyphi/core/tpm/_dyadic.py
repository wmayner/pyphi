# pyright: strict
"""Bounded integer arithmetic for rare transition probabilities."""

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
    """Return whether the full input and output table fits the replay budget."""
    return len(alphabet) < _MAX_CELLS.bit_length() and (
        math.prod(alphabet) * output_size <= _MAX_CELLS
    )


def compact[T: np.generic](table: NDArray[T], *, outputs: int = 0) -> NDArray[T]:
    """Retain a singleton axis for every input bit that leaves the table unchanged."""
    for i, size in enumerate(table.shape[: table.ndim - outputs]):
        if size > 1 and np.array_equal(table.take(0, axis=i), table.take(1, axis=i)):
            table = table.take([0], axis=i)
    return table


def normalized_binary(table: NDArray[np.float64], unit: int) -> NDArray[np.float64]:
    """Apply the binary64 row normalization once, preserving both tails."""
    total = table[..., :1] + table[..., 1:]
    if np.all(total == 1.0):
        return table
    if np.any(total <= 0.0):
        raise exceptions.InvalidTPM(f"unit {unit} has a zero-mass transition row")
    return table / total


def binary_ratio(selected: float, other: float) -> tuple[int, int]:
    """Keep the smaller binary64 probability and complement it exactly."""
    if selected <= other:
        return selected.as_integer_ratio()
    numerator, divisor = other.as_integer_ratio()
    return divisor - numerator, divisor


@dataclass(frozen=True, slots=True)
class Binary:
    """Keep both sides of a binary row until a bounded block is available.

    The arrays are views of normalized binary64 probabilities. The exact
    complement of a positive tail may itself round to one, so it cannot
    be stored as a float before multiplication.
    """

    selected: NDArray[np.float64]
    other: NDArray[np.float64]

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the selected probabilities."""
        return self.selected.shape

    def squeeze(self) -> Binary:
        """Drop unit axes from both views."""
        return Binary(self.selected.squeeze(), self.other.squeeze())


def binary(table: NDArray[np.float64], letter: int | None = None) -> Binary:
    """Pair either the full normalized binary table or one observed column."""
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
    """Express a binary64 array as integers with a common power-of-two divisor."""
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


def background_weights(
    likelihoods: Iterable[Likelihood],
    alphabet: tuple[int, ...],
    system: tuple[int, ...],
) -> NDArray[np.object_]:
    """Sum joint integer likelihoods over system inputs, keeping all axes.

    The omitted divisor of each factor cancels in posterior normalization.
    Call only after :func:`fits` has bounded the full input space.
    """
    weights = np.ones(alphabet, dtype=object)
    for likelihood in likelihoods:
        weights *= integers(likelihood)[0]
    return weights.sum(axis=system, keepdims=True)


type _Scopes = tuple[int, ...]
type Factor = tuple[_Scopes, _Source]
type _Table = tuple[_Scopes, NDArray[np.object_]]


def _product(tables: list[_Table]) -> _Table:
    """Multiply binary tables on a shared set of sorted variable labels."""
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
    """Sum a slice of the product. Only active axes consume array dimensions."""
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
    """Exactly sum binary factors except over the retained variables.

    Each input has one axis per label, sorted by ascending label.
    Entries are binary64 probabilities or integer counts. Return the
    numerator and its common binary divisor, or None when elimination
    would exceed the budget. Every retained label must occur.
    ``extra_work`` can raise the slice budget for a large posterior.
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
    """Find the observations connected to any retained input."""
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
    """Label the nontrivial axes of compact binary likelihoods."""
    return [
        (tuple(i for i, s in enumerate(row.shape) if s > 1), row.squeeze())
        for row in likelihoods
    ]


def _hidden_components(
    factors: list[Factor], keep: tuple[int, ...]
) -> Iterable[list[Factor]]:
    """Separate products linked only through known or retained inputs."""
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
    """Retry large likelihood products one hidden component at a time.

    If a floating-point contraction already required a large product,
    allow enough slices to cover that width. The integer table limit
    is unchanged. Different components may share retained inputs. Their
    weights must be multiplied before normalizing the joint posterior.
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
    """Stream nonzero exterior weights, retaining each block's divisor.

    The low bits index a block, the high bits select one. On a refusal
    use fewer low bits to leave space for temporary labels. Only the
    first block needs this search because the scopes are identical.
    The weights share a scale only within a block.
    """
    yield from factor_blocks(observed_factors(likelihoods), keep)


def factor_blocks(
    factors: list[Factor], keep: tuple[int, ...]
) -> Iterable[tuple[tuple[tuple[int, int], ...], int] | None]:
    """Stream posterior blocks with explicit input labels, including at large n."""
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
    """Unnormalized joint likelihood on selected inputs in little-endian order."""
    factors = observed_factors(likelihoods)
    result = (
        _posterior_product(factors, keep)
        if retry
        else sum_product(factors, keep, retry=False)
    )
    return None if result is None else result[0].ravel(order="F")


@dataclass(slots=True)
class DyadicSum:
    """Sum numerators at different binary scales without general GCDs."""

    numerator: int = 0
    divisor: int = 1

    def add(self, value: int, scale: int) -> None:
        """Accumulate the ratio of an integer and a power of two."""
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
        """Divide by a posterior mass and an arbitrary endpoint count once."""
        return (self.numerator * mass.divisor) / (self.divisor * mass.numerator * count)


def average_cells(
    factors: list[Factor],
    keep: tuple[int, ...],
    parents: tuple[int, ...],
    forward: NDArray[np.float64],
    result: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> None:
    """Round individual readings when a full integer forward table is too large."""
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
    """Round selected ratios once, including ties to even at zero."""
    selected = numerator.reshape(result.shape)[mask]
    result[mask] = [int(n) / divisor for n in selected]
