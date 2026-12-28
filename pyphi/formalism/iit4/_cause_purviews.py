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
from pyphi.direction import Direction

type ForwardCause = Callable[[tuple[int, ...]], Any]

# The product and each padded factor fit in 8 MiB apiece.
_MAX_ENTRIES = 1 << 20


@ra._memoize
def _padded_likelihood(system: Any, unit: int) -> Any:
    """Return one unit's likelihood with an added entry for each input's average.

    The table has one axis per input, in ascending order.
    """
    tables = system._unit_tables(Direction.CAUSE)
    inputs = tuple(sorted(tables.inputs(unit)))
    table = tables.likelihood(unit, system.state[unit], inputs)
    # Averages are taken in ascending order of the inputs everywhere. Each
    # binary mean uses the same two terms regardless of padding.
    for axis in range(table.ndim):
        table = np.concatenate((table.mean(axis=axis, keepdims=True), table), axis=axis)
    return table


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
    sources = tuple(sorted({u for p in purviews for u in p}))
    # Limit both peak memory and unused combinations. A hand-picked
    # list of purviews often needs only a small part of the table.
    entries = 3 ** len(sources)
    if (
        entries > min(_MAX_ENTRIES, ra._MAX_FORWARD_ARRAY_ENTRIES)
        or entries > 2 * sum(1 << len(p) for p in purviews)
        or any(sizes[u] != 2 for u in sources)
    ):
        return None

    inputs = {u: system._unit_tables(Direction.CAUSE).inputs(u) for u in mechanism}
    # Only pad a unit when every input has a slot in the product.
    if not all(own.issubset(sources) for own in inputs.values()):
        return None
    joint = np.ones((3,) * len(sources))
    for unit in mechanism:
        shape = [3 if u in inputs[unit] else 1 for u in sources]
        joint *= _padded_likelihood(system, unit).reshape(shape)

    def forward(purview: tuple[int, ...]) -> Any:
        # Own only this purview's cells, in the ordinary repertoire layout.
        entries = joint[tuple(slice(1, None) if u in purview else 0 for u in sources)]
        shape = ra._shape(system, purview, "forward cause repertoire over purview")
        return ra._freeze(entries.copy().reshape(shape))

    return forward
