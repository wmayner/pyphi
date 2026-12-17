"""Integer replay of temporal macro probabilities near the subnormal range."""

from __future__ import annotations

import math

import numpy as np

from pyphi import exceptions
from pyphi.core.tpm import _dyadic


def _reduce(table, divisor):
    """Remove common powers of two before the next update."""
    scale = divisor
    for value in table.ravel():
        if value:
            scale = min(scale, value & -value)
            if scale == 1:
                return table, divisor
    shift = scale.bit_length() - 1
    return table >> shift, divisor >> shift


def _check_size(size):
    if size > _dyadic._MAX_CELLS:
        raise exceptions.IntractableMacroTransitionError(
            "cannot resolve a temporal macro probability near the subnormal range "
            f"within the integer budget of {_dyadic._MAX_CELLS} entries"
        )


def _discounted_factor(row, keep, i, n):
    """Discount extrinsic inputs exactly on the compact factor."""
    row = _dyadic.compact(row, outputs=1)
    axes = tuple(j for j, size in enumerate(row.shape[:-1]) if size > 1)
    parents = tuple(j for j in axes if j in keep)
    labels = (*parents, n + i)
    if parents == axes and row.size > _dyadic._MAX_CELLS:
        # The contraction can slice the float factor before conversion.
        return (labels, _dyadic.binary(row.squeeze())), 1
    factor = ((*axes, n + i), _dyadic.binary(row.squeeze()))
    product = _dyadic.sum_product([factor], labels)
    if product is None:
        raise exceptions.IntractableMacroTransitionError(
            "discounted temporal factor exceeds the integer replay budget"
        )
    columns, divisor = product
    divisor <<= len(axes) - len(parents)
    columns = _dyadic.compact(columns, outputs=1)
    scope = tuple(j for k, j in enumerate(parents) if columns.shape[k] > 1)
    columns, divisor = _reduce(columns, divisor)
    return ((*scope, n + i), columns.squeeze()), divisor


def _advance(future, divisor, updates):
    """Integrate the future law against the product of the relevant outputs."""
    n = future.ndim
    needed = tuple(i for i, size in enumerate(future.shape) if size > 1)
    if not needed:
        return future, divisor
    terms = [(tuple(n + i for i in needed), future.squeeze())]
    parents = set()
    for i in needed:
        factor, scale = updates[i]
        terms.append(factor)
        parents.update(factor[0][:-1])
        divisor *= scale
    keep = tuple(sorted(parents))
    product = _dyadic.sum_product(terms, keep, extra_work=1 << (2 * n))
    if product is None:
        raise exceptions.IntractableMacroTransitionError(
            "temporal integer transition exceeds the elimination budget"
        )
    weights, scale = product
    divisor *= scale
    shape = tuple(2 if i in parents else 1 for i in range(n))
    return _reduce(_dyadic.compact(weights.reshape(shape)), divisor)


def _select(previous, group, labels) -> tuple[np.ndarray, int]:
    """At each next state take the suffix law for its observed letter."""
    child = group[labels]
    choices = np.unique(child)
    if len(choices) == 1:
        return previous[choices[0]]
    child = _dyadic.compact(child)
    divisor = max(previous[j][1] for j in choices)
    shape = np.broadcast_shapes(child.shape, *(previous[j][0].shape for j in choices))
    _check_size(math.prod(shape))
    table = np.empty(shape, dtype=object)
    for j in choices:
        value, scale = previous[j]
        shift = divisor.bit_length() - scale.bit_length()
        np.copyto(table, value << shift, where=child == j)
    return _dyadic.compact(table), divisor


def _repeat(future, divisor, updates, steps):
    """Apply a final-frame transition, collapsing a closed binary chain."""
    for left in range(steps, 0, -1):
        if future.size == 1:
            break
        if future.size == 2 and left > 1:
            i = future.shape.index(2)
            (axes, rows), d = updates[i]
            if axes[:-1] == (i,) and not isinstance(rows, _dyadic.Binary):
                # The two crossing probabilities a/d and b/d have a
                # common geometric sum with ratio 1 - (a + b)/d.
                a, b = rows[0, 1], rows[1, 0]
                if a + b == 0:
                    break
                scale = d**left
                series = (scale - (d - a - b) ** left) // (a + b)
                lo, hi = future.ravel()
                change = (hi - lo) * series
                values = np.array(
                    [lo * scale + a * change, hi * scale - b * change], dtype=object
                )
                return _reduce(values.reshape(future.shape), divisor * scale)
        future, divisor = _advance(future, divisor, updates)
    return future, divisor


def _column(mapping, base, labels, tau, final, updates, target):
    """Propagate each distinct remaining truth table backward by one update."""
    code = (np.asarray(mapping) == target).astype(np.intp)
    values = [(np.full((1,) * labels.ndim, b, dtype=object), 1) for b in (0, 1)]
    if final:
        return _repeat(*_select(values, code, labels), updates, tau)
    for _ in range(tau):
        # The latest letter is the most significant digit. Each row
        # gives one continuation per letter after a fixed older prefix.
        rows = code.reshape(-1, base, order="F")
        if len(rows) == 1:
            groups = rows
        else:
            groups, code = np.unique(rows, axis=0, return_inverse=True)
        values = [_advance(*_select(values, group, labels), updates) for group in groups]
    return values[0]


def integer_columns(unit, rows, patron_inputs, targets):
    """Return compact integer probabilities and binary divisors by output."""
    n = len(rows)
    sites = unit.micro_constituents
    updates = [
        _discounted_factor(p, range(n) if i in sites else patron_inputs.get(i, ()), i, n)
        for i, p in enumerate(rows)
    ]
    shape = tuple(2 if i in sites else 1 for i in range(n))
    final = unit._final_mapping is not None
    if unit._step_classes is not None:
        labels = np.asarray(unit._step_classes)
        mapping = unit.mapping
        base = 1 << len(unit.constituents)
    else:
        base = 1 << len(sites)
        labels = np.arange(base)
        mapping = unit._final_mapping if final else unit.micro_mapping
    labels = labels.reshape(shape, order="F")
    return {
        t: _column(mapping, base, labels, unit.micro_grain, final, updates, t)
        for t in targets
    }
