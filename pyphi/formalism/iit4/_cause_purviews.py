"""Forward cause probabilities of one mechanism over many purviews at once.

Each candidate purview needs the probability of the mechanism's state given
every state of the purview, with the remaining inputs averaged. For binary
inputs a single table serves all of them. It has three entries per input, one
for its average and one for each of its two states, and the probabilities over a
purview are a slice of it.

Each unit is averaged over its inputs separately, before the units' factors are
multiplied in mechanism order. Averaging the product instead would give the
omitted inputs shared noise.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi.core import repertoire_algebra as ra

type ForwardCause = Callable[[tuple[int, ...]], Any]

# The product and each padded factor fit in 8 MiB apiece.
_MAX_ENTRIES = 1 << 20


@ra._memoize
def _padded_cause_factor(system: Any, unit: int) -> Any:
    """Return one unit's likelihood with an added entry for each input's average."""
    node = system._index2unit[unit]
    factor = node.cause_marginal[..., node.state]
    # Match marginalize_out's ascending axis order. Each binary mean
    # uses the same two terms regardless of strides or padding.
    for axis in sorted(node.inputs):
        mean = factor.mean(axis=axis, keepdims=True)
        factor = np.concatenate((mean, factor), axis=axis)
    return factor


def by_purview(
    system: Any,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
) -> ForwardCause | None:
    """Return a function giving a mechanism's forward cause probabilities by purview.

    The function takes any of the nonempty ``purviews``. Returns ``None`` if some
    input is not binary, or if the table would be too large or mostly unused.
    """
    sizes = system.substrate.factored_tpm.alphabet_sizes
    sources = frozenset(u for p in purviews for u in p)
    # Limit both peak memory and unused combinations. A hand-picked
    # list of purviews often needs only a small part of the table.
    entries = 3 ** len(sources)
    if (
        entries > min(_MAX_ENTRIES, ra._MAX_FORWARD_ARRAY_ENTRIES)
        or entries > 2 * sum(1 << len(p) for p in purviews)
        or any(sizes[u] != 2 for u in sources)
    ):
        return None

    axes = range(len(sizes))
    for unit in mechanism:
        node = system._index2unit[unit]
        # Only pad a unit when every input has a slot in the product.
        if not sources.issuperset(node.inputs):
            return None
        shape = tuple(2 if u in node.inputs else 1 for u in axes)
        if (
            node.cause_marginal.dtype != np.float64
            or node.cause_marginal.shape[:-1] != shape
        ):
            return None
    joint = np.ones(tuple(3 if u in sources else 1 for u in axes))
    for unit in mechanism:
        joint *= _padded_cause_factor(system, unit)

    averaged = [slice(0, 1)] * len(sizes)
    fixed = slice(1, None)

    def forward(purview: tuple[int, ...]) -> Any:
        # Own only this purview's cells, in the ordinary repertoire layout.
        key = averaged.copy()
        for unit in purview:
            key[unit] = fixed
        return ra._freeze(joint[tuple(key)].copy())

    return forward
