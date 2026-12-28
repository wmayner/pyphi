"""Comparison of substrates and cause-effect structures up to the order of units.

Two substrates are isomorphic if reordering the units of one gives the other,
with the same connectivity, transition probabilities and numbers of states. An
automorphism of a substrate is an order of its units that leaves all three
unchanged. Units with the same connections but different mechanisms are therefore
never exchanged.

- :func:`are_substrates_isomorphic` and :func:`are_structures_isomorphic` compare
  two substrates or two cause-effect structures.
- :func:`substrate_automorphisms` lists a substrate's symmetries.
- :func:`substrate_canonical_form` and :func:`canonical_state` give one
  representative for all isomorphic substrates, and for all equivalent states.

An order of the units is written as a tuple ``perm``. Unit ``i`` in the new order is
unit ``perm[i]`` in the old one.

Notes
-----
A substrate's transition probabilities are sorted, and neighbors that differ by at
most 10⁻ᵖ count as equal, where p is ``config.numerics.precision``. Otherwise the
comparison is exact. It first divides the units into classes by color refinement
(the one-dimensional Weisfeiler-Leman algorithm for directed graphs), starting from
each unit's connections and transition probabilities, and then searches the orders
that respect these classes. If many units are interchangeable, the number of
equivalent orders can grow as the factorial of their number.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from functools import cache
from functools import cached_property
from functools import partial
from itertools import permutations
from operator import itemgetter
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import cache as caches
from pyphi import numerics
from pyphi.conf import config
from pyphi.core import repertoire_algebra
from pyphi.direction import Direction
from pyphi.substrate import Substrate
from pyphi.warnings import StateTieFallbackWarning

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.system import System

# The most tied relabelings compared when choosing among tied states: every
# order of seven interchangeable units.
_MAX_TIE_RELABELINGS = 5040

# A candidate (cause state, effect state) pair. ``None`` marks a direction
# that was not evaluated.
type _StatePair = tuple[tuple[int, ...] | None, tuple[int, ...] | None]


class _TooManyRelabelingsError(Exception):
    """More orders of the units are equivalent than the caller allows."""


def _distinct_probabilities(ftpm: Any, precision: int) -> np.ndarray:
    """Return the distinct transition probabilities in a TPM, in ascending order.

    Neighbors that differ by at most ``10**-precision`` count as one, of which the
    smallest is returned. Rounding would not do, because two probabilities that differ
    only by floating-point error can round to different decimals.
    """
    values = np.unique(
        np.concatenate([np.ravel(ftpm.compact_factor(u)) for u in range(ftpm.n_units)])
    )
    return values[np.diff(values, prepend=-np.inf) > numerics.tolerance(precision)]


def _ranks(probabilities: np.ndarray, distinct: np.ndarray) -> np.ndarray:
    """Return the rank of each probability among the ``distinct`` ones."""
    return np.searchsorted(distinct[1:], probabilities, side="right")


def _essential_factors(
    ftpm: Any, precision: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[np.ndarray, ...]]:
    """Return each unit's parents that matter, and its transition table over them.

    In the tables, each probability is replaced by its rank among the
    :func:`_distinct_probabilities`. A parent whose state makes no difference to them is
    dropped. Two TPMs are then equal exactly when they have the same numbers of states,
    the same remaining parents, the same tables and the same distinct probabilities,
    whether they were built from one joint array or from a table per unit.
    """
    distinct = _distinct_probabilities(ftpm, precision)
    ess_parents: list[tuple[int, ...]] = []
    reduced: list[np.ndarray] = []
    for u in range(ftpm.n_units):
        table = _ranks(ftpm.compact_factor(u), distinct)
        unit_parents = ftpm.parents(u)
        keep: list[int] = []
        index: list[slice | int] = []
        for axis, parent in enumerate(unit_parents):
            base = table.take(0, axis=axis)
            if all(
                np.array_equal(table.take(idx, axis=axis), base)
                for idx in range(1, table.shape[axis])
            ):
                index.append(0)
            else:
                keep.append(parent)
                index.append(slice(None))
        ess_parents.append(tuple(keep))
        sub = table[tuple(index)] if len(keep) < len(unit_parents) else table
        # The bytes determine both the initial colors and the final order.
        # Use the same representation on little- and big-endian hosts.
        reduced.append(np.ascontiguousarray(sub, dtype="<i8"))
    return tuple(ess_parents), tuple(reduced)


def _refine_colors(cm: np.ndarray, initial_keys: Sequence[Any]) -> list[int]:
    """Divide units into classes by the classes of the units they connect to.

    This is one-dimensional Weisfeiler-Leman color refinement for a directed graph,
    starting from ``initial_keys``. Returns the class of each unit. Classes are numbered
    in the order of their keys, so corresponding units of isomorphic substrates have the
    same number.
    """
    units = range(len(initial_keys))
    inputs = [np.flatnonzero(cm[:, u]).tolist() for u in units]
    outputs = [np.flatnonzero(cm[u]).tolist() for u in units]
    keys = initial_keys
    colors: list[int] = []
    while len(distinct := sorted(set(keys))) > len(set(colors)):
        number = {key: i for i, key in enumerate(distinct)}
        colors = [number[key] for key in keys]
        keys = [
            (
                colors[u],
                tuple(sorted(colors[v] for v in inputs[u])),
                tuple(sorted(colors[v] for v in outputs[u])),
            )
            for u in units
        ]
    return colors


def _behavior_colors(
    cm: np.ndarray,
    alphabet: tuple[int, ...],
    ess_parents: tuple[tuple[int, ...], ...],
    reduced_tables: tuple[np.ndarray, ...],
) -> list[int]:
    """Return classes of units with matching connections and transition probabilities.

    The arguments ``ess_parents`` and ``reduced_tables`` come from
    :func:`_essential_factors`. See :func:`_refine_colors` for the return value.
    """
    in_deg = cm.sum(axis=0)
    out_deg = cm.sum(axis=1)
    init = [
        (
            alphabet[u],
            int(in_deg[u] + out_deg[u]),
            int(out_deg[u]),
            int(cm[u, u]),
            len(ess_parents[u]),
            u in ess_parents[u],
            # The rows of the table, in an order that does not depend on the parents'.
            tuple(sorted(map(tuple, table.reshape(-1, alphabet[u]).tolist()))),
        )
        for u, table in enumerate(reduced_tables)
    ]
    return _refine_colors(cm, init)


def _backtrack_cm_automorphisms(
    cm: np.ndarray, colors: list[int]
) -> tuple[tuple[int, ...], ...]:
    """Return every order of the units that preserves the connections and the classes.

    Units are placed one at a time, those in small classes and with many connections to
    units already placed first. A mismatch in a sparse symmetric graph, such as a ring
    or a grid, is then found early.
    """
    n = len(colors)
    buckets: dict[int, list[int]] = {}
    for u, c in enumerate(colors):
        buckets.setdefault(c, []).append(u)

    cm_rows = [[int(cm[i, j]) for j in range(n)] for i in range(n)]
    # Build a greedy search order: prefer vertices in smaller color buckets
    # with the most edges to already-ordered vertices.
    remaining = set(range(n))
    order: list[int] = []
    while remaining:
        if not order:
            nxt = min(remaining, key=lambda u: (len(buckets[colors[u]]), u))
        else:
            nxt = min(
                remaining,
                key=lambda u: (
                    len(buckets[colors[u]]) > 1,
                    -sum(1 for v in order if cm_rows[u][v] or cm_rows[v][u]),
                    len(buckets[colors[u]]),
                    u,
                ),
            )
        order.append(nxt)
        remaining.remove(nxt)

    perm = [0] * n
    used = [False] * n
    results: list[tuple[int, ...]] = []

    def dfs(step: int) -> None:
        if step == n:
            results.append(tuple(perm))
            return
        pos = order[step]
        pos_row = cm_rows[pos]
        for cand in buckets[colors[pos]]:
            if used[cand]:
                continue
            cand_row = cm_rows[cand]
            ok = True
            for prev_step in range(step):
                j = order[prev_step]
                pj = perm[j]
                if cand_row[pj] != pos_row[j] or cm_rows[pj][cand] != cm_rows[j][pos]:
                    ok = False
                    break
            if ok:
                perm[pos] = cand
                used[cand] = True
                dfs(step + 1)
                used[cand] = False

    dfs(0)
    results.sort()
    return tuple(results)


def _factored_essential_key(
    ess_parents: tuple[tuple[int, ...], ...],
    reduced_tables: tuple[np.ndarray, ...],
    perm: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], bytes]:
    """Return a key for the transition probabilities of the units in the order ``perm``.

    Two orders with equal keys give the same TPM. :func:`_essential_factors` provides
    the other two arguments.
    """
    n = len(perm)
    inv_perm = [0] * n
    for dst, src in enumerate(perm):
        inv_perm[src] = dst
    mapped_parents: list[tuple[int, ...]] = []
    parts: list[bytes] = []
    for dst in range(n):
        src = perm[dst]
        src_parents = ess_parents[src]
        table = reduced_tables[src]
        if len(src_parents) == 0:
            mapped_parents.append(())
        elif len(src_parents) == 1:
            mapped_parents.append((inv_perm[src_parents[0]],))
        else:
            mapped = [inv_perm[p] for p in src_parents]
            order = sorted(range(len(mapped)), key=mapped.__getitem__)
            mapped_parents.append(tuple(mapped[k] for k in order))
            if order != list(range(len(mapped))):
                table = np.ascontiguousarray(table.transpose((*order, len(mapped))))
        parts.append(table.tobytes())
    return tuple(mapped_parents), b"".join(parts)


def substrate_automorphisms(
    substrate: Substrate,
) -> tuple[tuple[int, ...], ...]:
    """Return every order of a substrate's units that leaves the substrate unchanged.

    Parameters
    ----------
    substrate : Substrate
        The substrate.

    Returns
    -------
    tuple of tuple of int
        The automorphisms. In each, unit ``i`` takes the place of unit ``perm[i]``.
        The original order ``(0, 1, ..., n - 1)`` is always one of them.

    Examples
    --------
    Two units that copy each other can be exchanged:

    >>> import pyphi
    >>> copies = pyphi.Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> substrate_automorphisms(copies)
    ((0, 1), (1, 0))
    """
    precision = config.numerics.precision
    cm = substrate.cm
    ftpm = substrate.tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    ess_parents, reduced_tables = _essential_factors(ftpm, precision)
    colors = _behavior_colors(cm, alphabet, ess_parents, reduced_tables)
    candidates = _backtrack_cm_automorphisms(cm, colors)
    n = substrate.size
    identity = tuple(range(n))
    if len(candidates) == 1:
        return (identity,)

    base_key = _factored_essential_key(ess_parents, reduced_tables, identity)
    return tuple(
        perm
        for perm in candidates
        if perm == identity
        or _factored_essential_key(ess_parents, reduced_tables, perm) == base_key
    )


def _best_color_ordered_cm_perms(
    cm: np.ndarray, colors: list[int], limit: int | None = None
) -> list[tuple[int, ...]]:
    """Return every order of the units that gives the largest connectivity matrix.

    Units are placed class by class. Matrices are compared one unit at a time, by the
    connections between that unit and those already placed, where a connection counts
    as larger than none. Following connections in this way avoids comparing many large
    sets of unconnected units. A ring of 20 units, for example, then leaves a number of
    orders proportional to 20, not to the factorial of 10. Raises
    :class:`_TooManyRelabelingsError` if more than ``limit`` orders tie.
    """
    n = len(colors)
    classes_by_color: dict[int, list[int]] = {}
    for u, c in enumerate(colors):
        classes_by_color.setdefault(c, []).append(u)
    ordered_colors = sorted(classes_by_color)
    # Position ``pos`` must be drawn from ``slot_candidates[pos]``.
    slot_candidates: list[list[int]] = []
    for c in ordered_colors:
        members = classes_by_color[c]
        slot_candidates.extend([members] * len(members))

    cm_rows = [[int(cm[i, j]) for j in range(n)] for i in range(n)]
    perm = [0] * n
    used = [False] * n
    best_shells: list[tuple[int, ...]] | None = None
    best_perms: list[tuple[int, ...]] = []
    cur_shells: list[tuple[int, ...]] = [()] * n

    def dfs(pos: int, tied_with_best: bool) -> None:
        nonlocal best_shells, best_perms
        if pos == n:
            if best_shells is None or not tied_with_best:
                best_shells = list(cur_shells)
                best_perms = [tuple(perm)]
            else:
                best_perms.append(tuple(perm))
                if limit is not None and len(best_perms) > limit:
                    raise _TooManyRelabelingsError
            return

        # Compute each available candidate's shell and visit highest shells
        # first so ``best_shells`` tightens immediately on the first branch.
        scored: list[tuple[tuple[int, ...], int]] = []
        for cand in slot_candidates[pos]:
            if used[cand]:
                continue
            cand_row = cm_rows[cand]
            shell = (
                *(cm_rows[perm[j]][cand] for j in range(pos)),
                *(cand_row[perm[j]] for j in range(pos)),
                cand_row[cand],
            )
            scored.append((shell, cand))
        if not scored:
            return
        max_shell = max(s for s, _ in scored)
        if best_shells is not None and tied_with_best and max_shell < best_shells[pos]:
            return
        cur_shells[pos] = max_shell
        # The first maximal-shell candidate determines whether we beat
        # ``best_shells`` at ``pos``; once its subtree finishes,
        # ``best_shells[: pos + 1] == cur_shells[: pos + 1]`` holds, so every
        # tied sibling at ``pos`` compares with ``tied_with_best=True``.
        first_tied = (
            best_shells is not None and tied_with_best and max_shell == best_shells[pos]
        )
        first = True
        for shell, cand in scored:
            if shell != max_shell:
                continue
            perm[pos] = cand
            used[cand] = True
            dfs(pos + 1, first_tied if first else True)
            used[cand] = False
            first = False

    dfs(0, False)
    return best_perms


# Bounded: entries pin Substrates (and their TPM arrays) for the cache's
# lifetime, so an unbounded cache grows without limit across long sweeps.
# Keyed on ``precision`` too: the canonical form depends on it, so a value
# cached under one configured precision must not be served back after the
# precision changes.
@caches.cache(maxsize=64)
def _canonical(
    substrate: Substrate, precision: int, limit: int | None = None
) -> tuple[tuple, tuple[tuple[int, ...], ...]]:
    """Return a substrate's canonical key and every order of its units that attains it.

    The key is the smallest over the orders of :func:`_best_color_ordered_cm_perms`,
    whose number ``limit`` bounds. It holds the ranks of the transition probabilities
    and not their values, which can be compared only within a tolerance.
    """
    cm = substrate.cm
    ftpm = substrate.tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    n = substrate.size
    ess_parents, reduced_tables = _essential_factors(ftpm, precision)
    colors = _behavior_colors(cm, alphabet, ess_parents, reduced_tables)
    candidates = _best_color_ordered_cm_perms(cm, colors, limit)

    best_key: tuple[Any, ...] | None = None
    achievers: list[tuple[int, ...]] = []
    for perm in candidates:
        alpha_p = tuple(alphabet[perm[i]] for i in range(n))
        cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)]).tobytes()
        tpm_p = _factored_essential_key(ess_parents, reduced_tables, perm)
        key: tuple[Any, ...] = (alpha_p, cm_p, tpm_p)
        if best_key is None or key < best_key:
            best_key, achievers = key, [perm]
        elif key == best_key:
            achievers.append(perm)

    assert best_key is not None
    return best_key, tuple(achievers)


def substrate_canonical_form(
    substrate: Substrate,
) -> tuple[Substrate, tuple[int, ...]]:
    """Return the substrate with its units in a canonical order, and that order.

    All substrates that differ only in the order of their units have the same
    canonical form.

    Parameters
    ----------
    substrate : Substrate
        The substrate.

    Returns
    -------
    canonical : Substrate
        The reordered substrate. Each unit keeps its label.
    perm : tuple of int
        The order. Unit ``i`` of ``canonical`` is unit ``perm[i]`` of ``substrate``.
    """

    _, achievers = _canonical(substrate, config.numerics.precision)
    perm = min(achievers)
    return Substrate(substrate.tpm.permute_units(perm)), perm


def are_substrates_isomorphic(s1: Substrate, s2: Substrate) -> bool:
    """Return whether two substrates differ only in the order of their units.

    Parameters
    ----------
    s1, s2 : Substrate
        The substrates to compare. Their unit labels are ignored.

    Returns
    -------
    bool
        True if some order of the units of ``s1`` gives the connectivity, transition
        probabilities and numbers of states of ``s2``.

    Examples
    --------
    In both substrates one unit copies the other, which negates it:

    >>> import pyphi
    >>> s1 = pyphi.Substrate([[0, 1], [0, 0], [1, 1], [1, 0]])
    >>> s2 = pyphi.Substrate([[1, 0], [1, 1], [0, 0], [0, 1]])
    >>> are_substrates_isomorphic(s1, s2)
    True
    """
    if sorted(s1.tpm.alphabet_sizes) != sorted(s2.tpm.alphabet_sizes):
        return False
    precision = config.numerics.precision
    return _canonical(s1, precision)[0] == _canonical(s2, precision)[0] and _all_close(
        _distinct_probabilities(s1.tpm, precision),
        _distinct_probabilities(s2.tpm, precision),
    )


def canonical_state(substrate: Substrate, state: tuple[int, ...]) -> tuple[int, ...]:
    """Return a representative of all states that are equivalent to a given state.

    Two states of a substrate are equivalent if one of its automorphisms turns one into
    the other. States of two isomorphic substrates are equivalent if some reordering
    turns one substrate and its state into the other.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple of int
        The state of each unit.

    Returns
    -------
    tuple of int
        The same state for all equivalent states: the lexicographically smallest
        one, in the unit order of :func:`substrate_canonical_form`.

    Examples
    --------
    >>> import pyphi
    >>> copies = pyphi.Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> canonical_state(copies, (1, 0)) == canonical_state(copies, (0, 1))
    True
    """
    _, achievers = _canonical(substrate, config.numerics.precision)
    return min(tuple(state[perm[i]] for i in range(len(perm))) for perm in achievers)


def _sorted_state_pair_key(
    current: tuple[int, ...], pair: tuple[tuple[int, ...], ...]
) -> list[tuple[int, ...]]:
    """Return the units' current, cause and effect states, sorted to lose unit order."""
    return sorted(zip(current, *pair, strict=True))


def _fallback_state_pair(
    filled: dict[tuple[tuple[int, ...], ...], _StatePair],
    current: tuple[int, ...],
) -> tuple[_StatePair, bool]:
    """Choose a state pair by its units' sorted states, and then by input order.

    Returns the pair and whether several pairs shared the smallest key, in which case
    the choice depends on the input order.
    """
    candidates = iter(filled.items())
    first, chosen = next(candidates)
    least = _sorted_state_pair_key(current, first)
    unresolved = False
    for pair, original in candidates:
        key = _sorted_state_pair_key(current, pair)
        if key < least:
            chosen, least, unresolved = original, key, False
        elif key == least:
            unresolved = True
    return chosen, unresolved


def _effect_perms(system: System) -> tuple[tuple[int, ...], ...] | None:
    """Return the canonical orders of a system's units according to its effect TPM.

    Returns ``None`` if there are more than ``_MAX_TIE_RELABELINGS``, or if the TPM is
    too large.
    """

    units = system.unit_indices
    sizes = system.substrate.tpm.alphabet_sizes
    if not units or math.prod(sizes[u] for u in units) > (
        repertoire_algebra.MAX_FORWARD_ARRAY_ENTRIES
    ):
        return None
    substrate = Substrate(system.proper_effect_marginal)
    try:
        return _canonical(substrate, config.numerics.precision, _MAX_TIE_RELABELINGS)[1]
    except _TooManyRelabelingsError:
        return None


def _canonical_state_pair_choice(
    system: System, pairs: Sequence[_StatePair]
) -> tuple[_StatePair, bool]:
    """Return :func:`canonical_state_pair`, and whether input order decided it."""
    if not pairs:
        raise ValueError("at least one candidate state pair is required")
    if len(pairs) == 1:
        return pairs[0], False
    current = system.proper_state
    # A direction without a state gets the same one in every pair.
    filled = {tuple(s or current for s in pair): pair for pair in pairs}
    perms = _effect_perms(system)
    if perms is None:
        return _fallback_state_pair(filled, current)
    images = [itemgetter(*perm) for perm in perms]

    @cache
    def canonical(state):
        return min(image(state) for image in images)

    canonicals = {pair: tuple(map(canonical, pair)) for pair in filled}
    least = min(canonicals.values())
    tied = [pair for pair in filled if canonicals[pair] == least]
    if len(tied) == 1:
        return filled[tied[0]], False

    perms = _canonical_frame_perms(system)
    assert perms is not None
    fixed = [itemgetter(*perm) for perm in perms]
    first = min(tied, key=lambda pair: min(tuple(map(i, pair)) for i in fixed))
    return filled[first], False


def canonical_state_pair_unresolved(system: System, pairs: Sequence[_StatePair]) -> bool:
    """Return whether :func:`canonical_state_pair` must choose by input order.

    This happens when too many orders of the units are equivalent to compare them all,
    and several candidates also have the same current, cause and effect states apart from
    the order of the units. The choice can then change Φ.

    Parameters
    ----------
    system : System
        The system that specifies the states.
    pairs : sequence of tuple
        The candidates, as for :func:`canonical_state_pair`.

    Returns
    -------
    bool
    """
    _, unresolved = _canonical_state_pair_choice(system, pairs)
    return unresolved


def canonical_state_pair(system: System, pairs: Sequence[_StatePair]) -> _StatePair:
    """Choose one of several tied cause and effect states, independently of unit order.

    PyPhi uses this when several states of a system have the same intrinsic
    information, so that the choice does not depend on how the units are numbered.

    Parameters
    ----------
    system : System
        The system that specifies the states.
    pairs : sequence of tuple
        The candidates, each a cause state and an effect state of the system's
        units. ``None`` marks a direction that was not evaluated.

    Returns
    -------
    tuple
        The candidate whose cause state has the smallest :func:`canonical_state`,
        and then whose effect state has, for the connections that the effect TPM
        uses.

    Warns
    -----
    pyphi.warnings.StateTieFallbackWarning
        If the choice depends on the order of ``pairs``
        (:func:`canonical_state_pair_unresolved`).

    Notes
    -----
    Candidates that still tie are compared together with the system's current state,
    cause TPM and connectivity. Any that remain tied after that are related by a symmetry
    of the whole system, so the structures they lead to are isomorphic.

    If more than 5,040 orders of the units are equivalent, or the TPM is too large, the
    candidates are compared by each unit's current, cause and effect states instead,
    sorted so that the order of the units does not matter. If this does not decide, the
    first remaining candidate is returned.
    """
    chosen, unresolved = _canonical_state_pair_choice(system, pairs)
    if unresolved:
        warnings.warn(
            f"The canonical search (up to {_MAX_TIE_RELABELINGS:,} relabelings) "
            "exceeded its limits, and the fallback "
            "invariants cannot distinguish the remaining specified-state "
            "candidates. PyPhi is choosing by input order, which can change Φ.",
            StateTieFallbackWarning,
            stacklevel=2,
        )
    return chosen


def _canonical_frame_perms(
    system: System,
    *,
    state_pair: _StatePair = (None, None),
    mechanism: tuple[int, ...] | None = None,
    purview: tuple[int, ...] | None = None,
    specified_state: Any = None,
) -> NDArray[np.intp] | None:
    """Return the unit orders that bring a system to its canonical form, one in each row.

    There are several if the system has symmetries. The specified states, mechanism,
    purview and state of a query narrow them down. Returns ``None`` if
    :func:`_effect_perms` does.
    """
    perms = _effect_perms(system)
    if perms is None:
        return None
    orders = np.array(perms, dtype=np.intp)
    if len(orders) == 1:
        return orders

    units = tuple(system.unit_indices)
    # The states of each unit, and whether it is in the mechanism and in the purview.
    columns = [
        system.proper_state,
        *(state for state in state_pair if state is not None),
    ]
    columns += [
        [u in members for u in units]
        for members in (mechanism, purview)
        if members is not None
    ]
    if purview is not None and specified_state is not None:
        state = getattr(specified_state, "state", specified_state)
        by_unit = dict(zip(purview, state, strict=True))
        columns.append([by_unit.get(u, -1) for u in units])
    roles = list(zip(*columns, strict=True))
    distinct = sorted(set(roles))
    ranks = np.array([distinct.index(role) for role in roles], dtype=np.uint8)
    # These are quick to compare, and often leave one order.
    orders = _first(orders, _rows(ranks[orders]))
    cause = system.proper_cause_marginal
    # All these orders give the same effect TPM.
    if len(orders) > 1 and cause != system.proper_effect_marginal:
        factors = _essential_factors(cause, config.numerics.precision)
        keys = [_factored_essential_key(*factors, order) for order in orders.tolist()]
        orders = _first(orders, keys)
    return _first(orders, _rows(system.proper_cm.ravel()[_flat_positions(orders)]))


def _flat_positions(orders: NDArray[np.intp]) -> NDArray[np.intp]:
    """Return which entries of a flattened matrix each order of the units takes."""
    n = orders.shape[1]
    return (orders[:, :, None] * n + orders[:, None, :]).reshape(len(orders), n * n)


def _rows(values: NDArray[Any]) -> list[bytes]:
    """Return the rows of a matrix in a form that is quick to compare."""
    return [row.tobytes() for row in values]


def _first(orders: NDArray[np.intp], keys: Sequence[Any]) -> NDArray[np.intp]:
    """Return the orders whose key is the smallest."""
    least = min(keys)
    return orders[[key == least for key in keys]]


class CanonicalPartitionKey:
    """A sort key for partitions that does not depend on how the units are numbered.

    A partition is compared by the connections it cuts, after the units are put in the
    canonical order of the system. If a symmetry of the system turns one partition into
    another, the two are equivalent, and the numbering of the units decides between
    them.

    The canonical order is found when the key is first used. Most searches never use it,
    because no partitions tie.
    """

    def __init__(
        self,
        units: tuple[int, ...],
        find_perms: Callable[[], NDArray[np.intp] | None],
    ) -> None:
        self._units = units
        self._find_perms = find_perms

    @cached_property
    def _flat_idx(self) -> NDArray[np.intp] | None:
        """For each canonical order, where the connections are in a flattened matrix."""
        orders = self._find_perms()
        return None if orders is None else _flat_positions(orders)

    def __getstate__(self) -> dict[str, Any]:
        # A worker process gets the orders and not the system.
        return {"_units": self._units, "_flat_idx": self._flat_idx}

    def __call__(self, partition: Any) -> Any:
        raw = partition.lex_key()
        if self._flat_idx is None:
            return raw
        if partition.is_null or not self._units:
            return (b"", raw)
        cut_mat = getattr(partition, "_cut_matrix", None)
        if (
            cut_mat is not None
            and getattr(partition, "unit_indices", None) == self._units
        ):
            flat = np.asarray(cut_mat, dtype=np.uint8).ravel()
        else:
            n = len(self._units)
            mat = np.zeros((n, n), dtype=np.uint8)
            pos = {u: i for i, u in enumerate(self._units)}
            for src, dst in partition.removed_edges():
                si = pos.get(src)
                di = pos.get(dst)
                if si is not None and di is not None:
                    mat[si, di] = 1
            flat = mat.ravel()
        return (min(_rows(flat[self._flat_idx])), raw)


def canonical_partition_key_fn(
    system: System,
    *,
    state_pair: _StatePair = (None, None),
    mechanism: tuple[int, ...] | None = None,
    purview: tuple[int, ...] | None = None,
    specified_state: Any = None,
) -> CanonicalPartitionKey:
    """Return the key that ``"PARTITION_LEX"`` uses to order the partitions of a system.

    Parameters
    ----------
    system : System
        The system.
    state_pair : tuple, optional
        The cause and effect states that the system specifies, if the partitions are
        partitions of the system.
    mechanism, purview : tuple[int, ...], optional
        The mechanism and purview, if the partitions are partitions of these.
    specified_state : StateSpecification or tuple[int, ...], optional
        The state that the mechanism specifies, as the state of each unit in
        ``purview``.

    Returns
    -------
    CanonicalPartitionKey
        A function of a partition.
    """
    find_perms = partial(
        _canonical_frame_perms,
        system,
        state_pair=state_pair,
        mechanism=mechanism,
        purview=purview,
        specified_state=specified_state,
    )
    return CanonicalPartitionKey(tuple(system.unit_indices), find_perms)


type _UnitStates = tuple[tuple[int, Any], ...]


def _unit_states(units, state) -> _UnitStates:
    """Return each unit with its state, which is None if ``state`` is."""
    return tuple(zip(units, state or (None,) * len(units), strict=True))


def _describe(
    mice: MaximallyIrreducibleCauseOrEffect,
) -> tuple[Direction, float, _UnitStates, _UnitStates]:
    """Return the direction and φ of a cause or effect, its mechanism and its purview."""
    specified = mice.specified_state
    state = None if specified is None else specified.state
    mechanism = _unit_states(mice.mechanism, mice.mechanism_state)
    return mice.direction, float(mice.phi), mechanism, _unit_states(mice.purview, state)


def _multiset(items: Iterable[Any]) -> frozenset[Any]:
    """Return the items with their numbers of occurrences, in a form that has a hash."""
    return frozenset(Counter(items).items())


class _StructureForm:
    """The causes and effects of a structure, apart from the names of units and states.

    Two are equal if renaming the units, and the states of each unit, turns one into the
    other. A unit keeps one name for each of its states in its current state, in
    mechanisms, in causes and in effects. The φ values have to be equal to within
    ``config.numerics.precision``.

    Parameters
    ----------
    causes_and_effects : Iterable[MaximallyIrreducibleCauseOrEffect]
        The causes and effects, such as ``ces.distinctions.flat``. A mechanism can have
        several of each.
    units, current_state : tuple[int, ...], optional
        The units of the system and their current states.

    Notes
    -----
    To compare two, the units of the first are matched with units of the second one at a
    time, together with their states. After each, both are compared on the units matched
    so far. A wrong match usually shows at once, so few of the possible orders of the
    units are tried.
    """

    def __init__(
        self,
        causes_and_effects: Iterable[MaximallyIrreducibleCauseOrEffect],
        units: tuple[int, ...] = (),
        current_state: tuple[int, ...] = (),
    ) -> None:
        parts = [
            (None, 0.0, _unit_states(units, current_state), ()),
            *map(_describe, causes_and_effects),
        ]
        # Values that are equal at the precision get the same number.
        number: dict[float, int] = {}
        self._phis: list[float] = []
        previous = None
        # numerics: exact — the order only brings equal values together.
        for phi in sorted({phi for _, phi, _, _ in parts}):
            if previous is None or not numerics.eq(previous, phi):
                self._phis.append(phi)
            number[phi] = len(self._phis)
            previous = phi
        self._parts = [
            ((direction, number[phi], len(mechanism), len(purview)), mechanism, purview)
            for direction, phi, mechanism, purview in parts
        ]
        # What each unit takes part in, for each of its states.
        places: dict[int, dict[Any, list]] = {}
        for kind, mechanism, purview in self._parts:
            for own in {*mechanism, *purview}:
                unit, state = own
                place = (kind, own in mechanism, own in purview)
                places.setdefault(unit, {}).setdefault(state, []).append(place)
        self._roles = {
            unit: {state: _multiset(roles) for state, roles in states.items()}
            for unit, states in places.items()
        }
        self._summary = _multiset(
            _multiset(roles.values()) for roles in self._roles.values()
        )

    def _view(self, names: dict[tuple[int, Any], int]) -> frozenset[Any]:
        """Describe the parts by the unit states with a name, which is a power of two."""
        return _multiset(
            (
                kind,
                sum(names.get(unit, 0) for unit in mechanism),
                sum(names.get(unit, 0) for unit in purview),
            )
            for kind, mechanism, purview in self._parts
        )

    def __hash__(self) -> int:
        return hash(self._summary)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StructureForm):
            return NotImplemented
        if self._summary != other._summary or not _all_close(self._phis, other._phis):
            return False
        width = max(map(len, self._roles.values()), default=0)

        def name(position, unit, states):
            """Name the states of a unit by its position in the order of matching."""
            return {
                (unit, state): 1 << (position * width + i)
                for i, state in enumerate(states)
            }

        names: dict[tuple[int, Any], int] = {}
        steps = []
        for position, (unit, roles) in enumerate(self._roles.items()):
            names |= name(position, unit, roles)
            steps.append(([*roles.values()], self._view(names)))

        def can_match(position, names, unmatched) -> bool:
            if not unmatched:
                return True
            roles, view = steps[position]
            return any(
                other._view(extended) == view
                and can_match(position + 1, extended, unmatched - {unit})
                for unit in unmatched
                for states in permutations(other._roles[unit])
                if [other._roles[unit][state] for state in states] == roles
                for extended in [names | name(position, unit, states)]
            )

        return can_match(0, {}, other._roles.keys())


class StructureSignature:
    """The contents of a cause-effect structure, for comparing it with another.

    :func:`structure_signature` returns one. Two are equal when they have the same
    distinctions and relations, with φ values that are equal to within
    ``config.numerics.precision``.

    Attributes
    ----------
    records : tuple
        The direction of each cause and effect, and the units in its mechanism and in
        its purview with their states. Then the number of relations.
    phis : tuple of float
        The φ of each cause and effect, in the same order. Then Σφ_r.

    Notes
    -----
    The φ values are compared directly rather than after rounding, because two values
    that differ only by floating-point error can round to different numbers. Equality
    within a tolerance is not transitive, so neither is equality of signatures. The
    hash depends only on ``records``, so equal signatures have equal hashes.
    """

    __slots__ = ("phis", "records")

    def __init__(self, records: tuple, phis: tuple[float, ...]) -> None:
        self.records = records
        self.phis = phis

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StructureSignature):
            return NotImplemented
        return (
            self.records == other.records
            and len(self.phis) == len(other.phis)
            and _all_close(self.phis, other.phis)
        )

    def __hash__(self) -> int:
        return hash(self.records)

    def __repr__(self) -> str:
        return f"StructureSignature(records={self.records!r}, phis={self.phis!r})"


def _all_close(values1, values2) -> bool:
    """Return whether two sequences of equal length are equal to within the precision."""
    return all(numerics.eq(a, b) for a, b in zip(values1, values2, strict=True))


def structure_signature(ces) -> StructureSignature:
    """Return the contents of a cause-effect structure in a form that can be compared.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.

    Returns
    -------
    StructureSignature
        The structure's distinctions with their φ values, and the number of relations
        and Σφ_r. Repertoires and partitions are not included.

    Notes
    -----
    The relations are not listed, because the distinctions determine them.
    """
    parts = [_describe(mice) for mice in ces.distinctions.flat]
    records = [(direction, *units) for direction, _, *units in parts]
    phis = [phi for _, phi, _, _ in parts]
    relations = ces.relations
    return StructureSignature(
        (*records, relations.num_relations()), (*phis, float(relations.sum_phi()))
    )


def _form(ces) -> _StructureForm:
    """Return the form of a structure."""
    sia = ces.sia
    return _StructureForm(ces.distinctions.flat, sia.unit_indices, sia.current_state)


def are_structures_isomorphic(ces1, ces2) -> bool:
    """Return whether two cause-effect structures have the same form.

    They do if they differ only in how the units and the states of each unit are named.

    Parameters
    ----------
    ces1, ces2 : CauseEffectStructure
        The structures to compare.

    Returns
    -------
    bool
        True if some renumbering of the units of ``ces1``, together with some renaming
        of each unit's states, gives the same distinctions as ``ces2``, and both have as
        many relations and the same Σφ_r. The φ values have to be equal to within
        ``config.numerics.precision``.

    Notes
    -----
    The states of a unit are renamed in the same way in its current state, in the
    states of mechanisms and in the specified cause and effect states.

    The relations are not compared one by one, because the distinctions determine them.
    """
    relations1, relations2 = ces1.relations, ces2.relations
    return (
        relations1.num_relations() == relations2.num_relations()
        and numerics.eq(relations1.sum_phi(), relations2.sum_phi())
        and _form(ces1) == _form(ces2)
    )
