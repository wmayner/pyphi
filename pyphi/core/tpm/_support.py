"""Exact predecessor checks for observed states of factored TPMs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi import exceptions

# Limit the size of a Boolean union formed during variable elimination.
# Wider steps use a search over views of the participating tables.
_MAX_UNION_SIZE = 2**22
type _Factor = tuple[tuple[int, ...], np.ndarray]

# For one input, record the table index and the slices preceding its axis.
type _Uses = list[tuple[int, tuple[slice, ...]]]


def _split(
    rows: list[np.ndarray], uses: dict[int, _Uses]
) -> tuple[_Uses, tuple[int, ...]]:
    """Choose an input and order its even and odd remaining labels.

    Only a zero local support count rules out a branch. Products of these
    counts rank the choices but need not count compatible assignments.
    """
    # NumPy counts can be fixed-width. Their products can exceed 2**64.
    totals = [int(np.count_nonzero(row)) for row in rows]
    chosen: _Uses = []
    order: tuple[int, ...] = ()
    best, least = 0, 1
    for occurrences in uses.values():
        i, prefix = occurrences[0]
        if rows[i].shape[len(prefix)] == 1:
            continue
        even = odd = 1
        for i, prefix in occurrences:
            count = int(np.count_nonzero(rows[i][(*prefix, slice(None, None, 2))]))
            even *= count
            odd *= totals[i] - count
        if not even or not odd:
            # A forced split, or a contradiction if neither side works.
            return occurrences, (0,) if even else (1,) if odd else ()
        # Split the most biased input, visiting its better side first.
        more, less = max(even, odd), min(even, odd)
        if more * least > less * best:
            best, least = more, less
            chosen = occurrences
            order = (1, 0) if even >= odd else (0, 1)
    # The search pops from the end, so the preferred parity comes last.
    return chosen, order


def _search(factors: list[_Factor]) -> bool:
    """Search partial assignments without forming a joint table.

    Every split restricts one input identically in all its tables. The
    branches partition its remaining values, including for odd alphabet
    sizes. A nonempty row in every table at a leaf gives a common input.
    Views share the original data. Worst-case running time is exponential.
    """
    uses: dict[int, _Uses] = {}
    for i, (scope, _) in enumerate(factors):
        for axis, var in enumerate(scope):
            uses.setdefault(var, []).append((i, (slice(None),) * axis))
    pending = [[support for _, support in factors]]
    while pending:
        rows = pending.pop()
        chosen, order = _split(rows, uses)
        if not chosen:
            return True
        for side in order:
            trial = rows.copy()
            for i, prefix in chosen:
                trial[i] = rows[i][(*prefix, slice(side, None, 2))]
            pending.append(trial)
    return False


def _eliminate(factors: list[_Factor]) -> bool:
    """Conjoin factors sharing an input, then quantify it with an OR reduction."""
    sizes = {
        var: size
        for scope, support in factors
        for var, size in zip(scope, support.shape, strict=True)
    }
    while factors:
        neighbors: dict[int, set[int]] = {}
        for scope, _ in factors:
            for var in scope:
                neighbors.setdefault(var, set()).update(scope)
        pivot = min(neighbors, key=lambda var: len(neighbors[var]))
        union = sorted(neighbors[pivot])
        if math.prod(sizes[v] for v in union) > _MAX_UNION_SIZE:
            return _search(factors)
        rest = []
        combined = np.array(True)
        for scope, support in factors:
            if pivot not in scope:
                rest.append((scope, support))
                continue
            # Compact axes follow their parent order. Align them by input ID.
            positions = [scope.index(v) for v in union if v in scope]
            shape = tuple(sizes[v] if v in scope else 1 for v in union)
            combined = combined & support.transpose(positions).reshape(shape)
        reduced = combined.any(axis=union.index(pivot))
        if not reduced.any():
            return False
        if not reduced.all():
            rest.append((tuple(v for v in union if v != pivot), reduced))
        factors = rest
    return True


def has_predecessor(tpm: Any, state: Sequence[int]) -> bool:
    """Return whether one input simultaneously supports every observed output."""
    compact = getattr(tpm, "compact_factor", None)
    parents = getattr(tpm, "parents", None)
    if compact is None and not hasattr(tpm, "factor"):
        # JointTPM has explicit unit and output-state axes.
        joint = np.asarray(tpm)
        return bool(np.all(joint[..., np.arange(len(state)), state] > 0, axis=-1).any())

    if compact is not None:
        # Try two whole input assignments before constructing support tables.
        # Tuple indexing works even when a flat iterator would exceed 32 axes.
        first = last = True
        for unit, outcome in enumerate(state):
            f = compact(unit)
            first = first and bool(f[(0,) * (f.ndim - 1) + (outcome,)] > 0)
            last = last and bool(f[(-1,) * (f.ndim - 1) + (outcome,)] > 0)
            if not first and not last:
                break
        else:
            return True

    factors = []
    for unit, outcome in enumerate(state):
        if compact is not None:
            scope = tuple(tpm.parents(unit))
            support = compact(unit)[..., outcome] > 0
        else:
            values = tpm.factor(unit)[..., outcome]
            scope = (
                tuple(sorted(parents(unit)))
                if parents is not None
                else tuple(i for i, size in enumerate(values.shape) if size > 1)
            )
            indices = tuple(slice(None) if i in scope else 0 for i in range(values.ndim))
            support = values[indices] > 0
        if not support.any():
            return False
        if not support.all():
            factors.append((scope, support))
    return _eliminate(factors)


def require_predecessor(tpm: Any, state: Sequence[int]) -> None:
    """Reject a zero normalizer before cancelling an unused background."""
    from pyphi.validate import state_length

    state_length(state, tpm.n_nodes)
    if not has_predecessor(tpm, state):
        raise exceptions.StateUnreachableBackwardsError(tuple(state))
