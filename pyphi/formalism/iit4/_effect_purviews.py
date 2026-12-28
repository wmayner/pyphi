"""Effect repertoires of one mechanism over many purviews at once.

Each candidate purview needs its effect repertoire and the unconstrained
repertoire with which that is compared. This module computes the factors of each
purview unit once and shares them among the purviews.

The results equal those computed for each purview alone in every bit, because
products and averages are taken in the same order. Taking a marginal of a larger
repertoire instead can change the last bit, which is enough to change a tie
between states or purviews.

Mechanisms and purviews must be nonempty and in ascending order, and repertoires
have one axis per substrate unit.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi.core import repertoire_algebra as ra
from pyphi.data_structures import FrozenMap
from pyphi.direction import Direction

type EffectPair = Callable[[tuple[int, ...]], tuple[Any, Any]]

# At most 32 MiB of binary64 values in a single product.
_MAX_PRODUCT_ENTRIES = 1 << 22


def _fits_binary(
    sizes: Sequence[int],
    mechanism: tuple[int, ...],
    targets: tuple[int, ...],
    limit: int,
) -> bool:
    return (1 << (len(mechanism) + len(targets))) <= limit and all(
        sizes[u] == 2 for u in mechanism + targets
    )


def _padded(
    system: Any,
    mechanism: tuple[int, ...],
    targets: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
) -> Any | None:
    """Compute the unconstrained repertoires of purviews with the same shared inputs.

    A leading entry of one in every output vector skips that purview unit, so the
    repertoire of any purview is a slice of one product. The slice keeps the
    order of multiplication of the direct computation. Summing over the unit's
    states could change the last bit.
    """
    sizes = system.substrate.factored_tpm.alphabet_sizes
    output = tuple(1 + sizes[u] for u in targets)
    states = math.prod(output)
    limit = min(_MAX_PRODUCT_ENTRIES, ra._MAX_FORWARD_ARRAY_ENTRIES)
    if states > limit or len(targets) < 2:
        return None
    seen: set[int] = set()
    shared: set[int] = set()
    inputs = [system._index2unit[u].inputs for u in targets]
    for parents in inputs:
        shared.update(seen.intersection(parents))
        seen.update(parents)
    common = frozenset(mechanism).intersection(shared)
    # Every repeated mechanism input must occur in every target, so the
    # same inputs are shared in every nonsingleton purview.
    if not common or any(not common <= parents for parents in inputs):
        return None
    entries = states * math.prod(sizes[m] for m in common)
    # A binary product may fit without padding. Fixing leading output
    # coordinates gives smaller products in exactly the same input order.
    split = 0
    if entries > limit:
        if not _fits_binary(sizes, mechanism, targets, limit):
            return None
        while entries > limit:
            entries //= output[split]
            split += 1
    if states > 2 * sum(math.prod(sizes[u] for u in p) for p in purviews if len(p) > 1):
        return None

    # Every input has equal elimination cost, so direct elimination
    # multiplies the targets in purview order then averages successive
    # leading input axes in ascending order.
    factors = []
    for u in targets:
        factor = ra._marginalized_effect_factor(system, u, common)[0]
        padded = np.empty((*factor.shape[:-1], factor.shape[-1] + 1), dtype=factor.dtype)
        padded[..., 0] = 1
        padded[..., 1:] = factor
        factors.append(padded)

    def product(prefix: tuple[int, ...]) -> Any:
        result: Any = None
        for i, factor in enumerate(factors):
            term = factor
            if i < len(prefix):
                j = prefix[i]
                term = factor[..., j : j + 1]
            # Prepend the new output axis so the inner loop multiplies
            # a contiguous row of earlier outputs by a single entry.
            if result is None:
                result = term
            else:
                shape = (*term.shape[:-1], 1, -1)
                result = result.reshape(shape) * term[..., None]
        for _ in common:
            result = result.mean(axis=0)
        return result.reshape(output[len(prefix) :][::-1]).T

    if not split:
        return ra._freeze(product(()))
    table = np.empty(output, dtype=np.result_type(*factors))
    for prefix in np.ndindex(output[:split]):
        table[prefix] = product(prefix)
    return ra._freeze(table)


def _aligned_binary(
    system: Any,
    mechanism: tuple[int, ...],
    targets: tuple[int, ...],
) -> Callable[[tuple[int, ...], tuple[int, ...]], Any] | None:
    """Return a function computing unconstrained repertoires of binary purviews.

    It follows the elimination order of the direct computation. Factors keep fixed
    input and output axes between eliminations. A bit in a factor's mask marks an
    axis of length two; absent variables have length one and broadcast. Each mean
    has only two terms, so moving axes preserves its result.
    """
    sizes = system.substrate.factored_tpm.alphabet_sizes
    axes = len(mechanism) + len(targets)
    limit = min(_MAX_PRODUCT_ENTRIES, ra._MAX_FORWARD_ARRAY_ENTRIES)
    if not _fits_binary(sizes, mechanism, targets, limit):
        return None
    inputs = {
        u: sum(
            1 << i for i, m in enumerate(mechanism) if m in system._index2unit[u].inputs
        )
        for u in targets
    }
    outputs = {u: 1 << i for i, u in enumerate(targets, start=len(mechanism))}
    views: dict[int, Any] = {}

    def evaluate(purview: tuple[int, ...], shape: tuple[int, ...]) -> Any:
        shared = seen = 0
        for u in purview:
            shared |= inputs[u] & seen
            seen |= inputs[u]
        factors = []
        for u in purview:
            scope = outputs[u] | (shared & inputs[u])
            if scope not in views:
                kept = frozenset(m for i, m in enumerate(mechanism) if scope & (1 << i))
                array = ra._marginalized_effect_factor(system, u, kept)[0]
                layout = tuple(2 if scope & (1 << i) else 1 for i in range(axes))
                views[scope] = array.reshape(layout)
            factors.append((scope, views[scope]))

        while shared:
            # The smallest product wins, ties broken by lowest input index.
            pending = shared
            best = axes + 1
            selected = merged = 0
            while pending:
                bit = pending & -pending
                pending ^= bit
                scope = 0
                for mask, _ in factors:
                    if mask & bit:
                        scope |= mask
                if scope.bit_count() < best:
                    best, selected, merged = scope.bit_count(), bit, scope
            shared ^= selected
            product: Any = None
            rest = []
            for mask, array in factors:
                if mask & selected:
                    product = array if product is None else product * array
                else:
                    rest.append((mask, array))
            mean = product.sum(axis=selected.bit_length() - 1, keepdims=True) * 0.5
            rest.append((merged ^ selected, mean))
            factors = rest

        result = functools.reduce(np.multiply, (a for _, a in factors))
        return ra._freeze(np.ascontiguousarray(result).reshape(shape))

    return evaluate


def by_purview(
    system: Any,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
) -> EffectPair:
    """Return a function giving a purview's effect and unconstrained repertoires."""
    targets = tuple(sorted({u for p in purviews for u in p}))
    condition = FrozenMap((m, system.state[m]) for m in mechanism)
    conditioned = {
        u: ra._single_unit_effect_repertoire(system, condition, u, Direction.EFFECT)
        for u in targets
    }
    padded = _padded(system, mechanism, targets, purviews)
    aligned = _aligned_binary(system, mechanism, targets) if padded is None else None

    def repertoires(purview: tuple[int, ...]) -> tuple[Any, Any]:
        rep = ra._freeze(
            functools.reduce(np.multiply, map(conditioned.__getitem__, purview))
        )
        # A singleton has no shared inputs. Its direct marginal can use a
        # different order of operations from a sequence of means.
        if padded is not None and len(purview) > 1:
            key = tuple(slice(1, None) if u in purview else 0 for u in targets)
            ue = ra._freeze(np.ascontiguousarray(padded[key]).reshape(rep.shape))
        elif aligned is not None:
            ue = aligned(purview, rep.shape)
        else:
            ue = ra.unconstrained_forward_effect_repertoire(system, mechanism, purview)
        return rep, ue

    return repertoires
