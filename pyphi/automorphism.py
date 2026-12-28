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

import hashlib
import math
import warnings
from collections import Counter
from collections.abc import Sequence
from functools import cache
from functools import lru_cache
from itertools import permutations
from itertools import product
from operator import itemgetter
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.conf import config
from pyphi.warnings import StateTieFallbackWarning

if TYPE_CHECKING:
    from pyphi.substrate import Substrate
    from pyphi.system import System

# Small substrates use the exact lexicographically smallest joint relabeling
# so canonical coordinates and IIT 4.0 (2026) state tie-breakers remain
# invariant across small networks. Larger substrates switch (by isomorphism-
# invariant size/state-count bounds) to 1-WL color-ordered, shell-maximal,
# essential-factor canonicalization, avoiding factorial search and 2**n dense
# joint materialization.
_EXACT_LEX_MAX_NODES = 6
_EXACT_LEX_MAX_STATES = 4096

# The most tied relabelings compared when choosing among tied states: every
# order of seven interchangeable units.
_MAX_TIE_RELABELINGS = 5040

# A candidate (cause state, effect state) pair. ``None`` marks a direction
# that was not evaluated.
type _StatePair = tuple[tuple[int, ...] | None, tuple[int, ...] | None]


class _TooManyRelabelingsError(Exception):
    """More orders of the units are equivalent than the caller allows."""


def _relabel_joint(arr: np.ndarray, perm: tuple[int, ...]) -> np.ndarray:
    """Return a joint TPM array with its units in a new order.

    ``arr`` has shape ``(*alphabet_sizes, n_units, max(alphabet_sizes))``. Its first
    ``n_units`` axes and the entries of its second-to-last axis are reordered. Unit
    ``i`` of the result is unit ``perm[i]`` of ``arr``.
    """
    n = len(perm)
    return arr.transpose((*perm, n, n + 1))[..., list(perm), :]


def _distinct_probabilities(ftpm: Any, precision: int) -> np.ndarray:
    """Return the distinct transition probabilities in a TPM, in ascending order.

    Neighbors that differ by at most ``10**-precision`` count as one, of which the
    smallest is returned. Rounding would not do, because two probabilities that differ
    only by floating-point error can round to different decimals.
    """
    values = np.unique(
        np.concatenate([np.ravel(ftpm.compact_factor(u)) for u in range(ftpm.n_units)])
    )
    return values[np.diff(values, prepend=-np.inf) > numerics._epsilon(precision)]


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


def _unit_behavior_signature(reduced_table: np.ndarray, alphabet_size: int) -> bytes:
    """Return a hash of a unit's transition probabilities that ignores input order.

    It depends on each distinct row of the table and the fraction of rows equal to it.
    """
    rows = reduced_table.reshape(-1, alphabet_size)
    total = int(rows.shape[0])
    counts = Counter(row.tobytes() for row in rows)
    digest = hashlib.blake2b(digest_size=16)
    for row_bytes in sorted(counts):
        c = counts[row_bytes]
        g = math.gcd(c, total)
        digest.update(row_bytes)
        digest.update((c // g).to_bytes(8, "little"))
        digest.update((total // g).to_bytes(8, "little"))
    return digest.digest()


def _refine_colors(
    cm: np.ndarray,
    initial_keys: list[tuple[Any, ...]],
) -> tuple[list[int], list[tuple[Any, ...]]]:
    """Divide units into classes by the classes of the units they connect to.

    This is one-dimensional Weisfeiler-Leman color refinement for a directed graph,
    starting from ``initial_keys``.

    Returns
    -------
    colors : list of int
        The class of each unit. Classes are numbered in the order of their keys, so
        corresponding units of isomorphic substrates have the same number.
    class_keys : list of tuple
        The key of each class.
    """
    n = len(initial_keys)
    in_nbrs = [tuple(int(i) for i in np.flatnonzero(cm[:, u])) for u in range(n)]
    out_nbrs = [tuple(int(j) for j in np.flatnonzero(cm[u, :])) for u in range(n)]

    unique_init = sorted(set(initial_keys))
    rank_init = {k: idx for idx, k in enumerate(unique_init)}
    colors = [rank_init[k] for k in initial_keys]
    class_keys: list[tuple[Any, ...]] = list(unique_init)

    if len(unique_init) == n:
        return colors, class_keys

    for _ in range(n):
        sigs = [
            (
                colors[u],
                tuple(sorted(colors[v] for v in in_nbrs[u])),
                tuple(sorted(colors[v] for v in out_nbrs[u])),
            )
            for u in range(n)
        ]
        unique_sigs = sorted(set(sigs))
        if len(unique_sigs) == len(class_keys):
            break
        rank = {s: idx for idx, s in enumerate(unique_sigs)}
        colors = [rank[s] for s in sigs]
        class_keys = list(unique_sigs)
        if len(unique_sigs) == n:
            break
    return colors, class_keys


def _structural_colors(cm: np.ndarray, alphabet: tuple[int, ...]) -> list[int]:
    """Return classes of units with the same state counts and matching connections."""
    n = len(alphabet)
    in_deg = cm.sum(axis=0)
    out_deg = cm.sum(axis=1)
    init = [
        (int(alphabet[u]), int(in_deg[u]), int(out_deg[u]), int(cm[u, u]))
        for u in range(n)
    ]
    colors, _ = _refine_colors(cm, init)
    return colors


def _behavior_colors(
    cm: np.ndarray,
    alphabet: tuple[int, ...],
    ess_parents: tuple[tuple[int, ...], ...],
    reduced_tables: tuple[np.ndarray, ...],
) -> tuple[list[int], list[tuple[Any, ...]]]:
    """Return classes of units with matching connections and transition probabilities.

    The arguments ``ess_parents`` and ``reduced_tables`` come from
    :func:`_essential_factors`. See :func:`_refine_colors` for the return value.
    """
    n = len(alphabet)
    in_deg = cm.sum(axis=0)
    out_deg = cm.sum(axis=1)
    init = [
        (
            int(alphabet[u]),
            int(in_deg[u]),
            int(out_deg[u]),
            int(cm[u, u]),
            len(ess_parents[u]),
            int(u in ess_parents[u]),
            _unit_behavior_signature(reduced_tables[u], int(alphabet[u])),
        )
        for u in range(n)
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


def _candidate_perms(substrate: Substrate) -> tuple[tuple[int, ...], ...]:
    """Return every order of the units that preserves connections and state counts.

    These include every automorphism of the substrate.
    """
    cm = np.asarray(substrate.cm, dtype=int)
    alphabet = tuple(int(k) for k in substrate.tpm.alphabet_sizes)
    colors = _structural_colors(cm, alphabet)
    return _backtrack_cm_automorphisms(cm, colors)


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
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    ess_parents, reduced_tables = _essential_factors(ftpm, precision)
    colors, _ = _behavior_colors(cm, alphabet, ess_parents, reduced_tables)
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


def _serialization(substrate: Substrate, perm: tuple[int, ...], precision: int) -> tuple:
    """Return a key for a substrate with its units in the order ``perm``.

    Two substrates with equal keys have the same numbers of states and connectivity, and
    transition probabilities with the same ranks (see :func:`_essential_factors`).
    """
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    ess_parents, reduced_tables = _essential_factors(ftpm, precision)
    n = len(perm)
    alpha_p = tuple(alphabet[perm[i]] for i in range(n))
    cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)]).tobytes()
    tpm_p = _factored_essential_key(ess_parents, reduced_tables, perm)
    return (alpha_p, cm_p, tpm_p)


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


def _serialization_from_joint(
    cm: np.ndarray,
    alphabet: tuple[int, ...],
    joint_ranks: np.ndarray,
    perm: tuple[int, ...],
) -> tuple[tuple[int, ...], bytes, bytes]:
    """Return a key for a substrate in the order ``perm``, from the ranks of the
    probabilities in its joint TPM.
    """
    n = len(perm)
    arr_p = np.ascontiguousarray(_relabel_joint(joint_ranks, perm), dtype="<i8")
    cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)])
    alpha_p = tuple(alphabet[perm[i]] for i in range(n))
    return (alpha_p, cm_p.tobytes(), arr_p.tobytes())


def _exact_lex_joint_canonical(
    substrate: Substrate,
    cm: np.ndarray,
    alphabet: tuple[int, ...],
    precision: int,
) -> tuple[tuple[Any, ...], tuple[tuple[int, ...], ...]]:
    """Return the smallest key of a small substrate over every order of its units.

    Also returns every order that attains it. This is used for at most
    ``_EXACT_LEX_MAX_NODES`` units.
    """
    n = len(alphabet)
    sorted_alpha = tuple(sorted(alphabet))
    cm_rows = [[int(cm[i, j]) for j in range(n)] for i in range(n)]
    least_cm: tuple[int, ...] | None = None
    candidates: list[tuple[int, ...]] = []
    for perm in permutations(range(n)):
        if any(alphabet[src] != sorted_alpha[dst] for dst, src in enumerate(perm)):
            continue
        flat_cm = tuple(cm_rows[perm[i]][perm[j]] for i in range(n) for j in range(n))
        if least_cm is None or flat_cm < least_cm:
            least_cm = flat_cm
            candidates = [perm]
        elif flat_cm == least_cm:
            candidates.append(perm)

    joint_ranks = _ranks(
        substrate.tpm.to_joint(),
        _distinct_probabilities(substrate.factored_tpm, precision),
    )
    best_key: tuple[Any, ...] | None = None
    achievers: list[tuple[int, ...]] = []
    for perm in candidates:
        key = _serialization_from_joint(cm, alphabet, joint_ranks, perm)
        if best_key is None or key < best_key:
            best_key, achievers = key, [perm]
        elif key == best_key:
            achievers.append(perm)
    assert best_key is not None
    return best_key, tuple(achievers)


# Bounded: entries pin Substrates (and their TPM arrays) for the cache's
# lifetime, so an unbounded cache grows without limit across long sweeps.
# Keyed on ``precision`` too: the canonical form depends on it, so a value
# cached under one configured precision must not be served back after the
# precision changes.
@lru_cache(maxsize=64)
def _canonical(
    substrate: Substrate, precision: int, limit: int | None = None
) -> tuple[tuple, tuple[tuple[int, ...], ...]]:
    """Return a substrate's canonical key and every order of its units that attains it.

    The key holds the ranks of the transition probabilities and not their values, which
    can be compared only within a tolerance.

    For at most ``_EXACT_LEX_MAX_NODES`` units and ``_EXACT_LEX_MAX_STATES`` states, the
    key is the smallest over all orders. For larger substrates it is the smallest over
    the orders of :func:`_best_color_ordered_cm_perms`, which ``limit`` bounds.
    """
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    n = substrate.size
    if n <= _EXACT_LEX_MAX_NODES and math.prod(alphabet) <= _EXACT_LEX_MAX_STATES:
        return _exact_lex_joint_canonical(substrate, cm, alphabet, precision)

    ess_parents, reduced_tables = _essential_factors(ftpm, precision)
    colors, _ = _behavior_colors(cm, alphabet, ess_parents, reduced_tables)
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


_register_cache(_FunctoolsCacheAdapter("automorphism.canonical", _canonical))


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
        The reordered substrate. It has default unit labels, not the original ones.
    perm : tuple of int
        The order. Unit ``i`` of ``canonical`` is unit ``perm[i]`` of ``substrate``.
    """
    from pyphi.substrate import Substrate

    _, achievers = _canonical(substrate, config.numerics.precision)
    perm = min(achievers)
    n = len(perm)
    cm = np.asarray(substrate.cm, dtype=int)[np.ix_(perm, perm)]
    state_space = substrate.state_space
    permuted_state_space = tuple(state_space[perm[i]] for i in range(n))
    ftpm = substrate.factored_tpm
    inv_perm = [0] * n
    for dst, src in enumerate(perm):
        inv_perm[src] = dst
    tables: list[np.ndarray] = []
    parents_list: list[tuple[int, ...]] = []
    for dst in range(n):
        src = perm[dst]
        src_parents = ftpm.parents(src)
        factor = np.asarray(ftpm.compact_factor(src))
        mapped = [inv_perm[p] for p in src_parents]
        order = sorted(range(len(mapped)), key=mapped.__getitem__)
        new_parents = tuple(mapped[k] for k in order)
        if len(order) > 1 and order != list(range(len(order))):
            factor = np.ascontiguousarray(factor.transpose((*order, len(order))))
        tables.append(factor)
        parents_list.append(new_parents)
    canonical = Substrate.from_factors(
        tables,
        parents_list,
        cm=cm,
        state_space=permuted_state_space,
    )
    return canonical, perm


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
        _distinct_probabilities(s1.factored_tpm, precision),
        _distinct_probabilities(s2.factored_tpm, precision),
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


def _canonical_state_pair_choice(
    system: System, pairs: Sequence[_StatePair]
) -> tuple[_StatePair, bool]:
    """Return :func:`canonical_state_pair`, and whether input order decided it."""
    from pyphi.core.repertoire_algebra import _MAX_FORWARD_ARRAY_ENTRIES
    from pyphi.substrate import Substrate

    if not pairs:
        raise ValueError("at least one candidate state pair is required")
    if len(pairs) == 1:
        return pairs[0], False
    precision = config.numerics.precision
    current = system.proper_state
    tpm = system.proper_effect_marginal
    # A direction without a state gets the same one in every pair.
    filled = {tuple(s or current for s in pair): pair for pair in pairs}
    try:
        if math.prod(tpm.alphabet_sizes) > _MAX_FORWARD_ARRAY_ENTRIES:
            raise _TooManyRelabelingsError
        substrate = Substrate.from_factored(tpm, cm=tpm.infer_cm())
        _, perms = _canonical(substrate, precision, _MAX_TIE_RELABELINGS)
    except _TooManyRelabelingsError:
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

    factors = _essential_factors(system.proper_cause_marginal, precision)
    frames = [
        (
            image(current),
            _factored_essential_key(*factors, perm),
            system.proper_cm[np.ix_(perm, perm)].tobytes(),
        )
        for image, perm in zip(images, perms, strict=True)
    ]
    frame = min(frames)
    fixed = [image for image, f in zip(images, frames, strict=True) if f == frame]
    chosen = filled[min(tied, key=lambda pair: min(tuple(map(i, pair)) for i in fixed))]
    return chosen, False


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
    state_pair: _StatePair | None = None,
    mechanism: tuple[int, ...] | None = None,
    purview: tuple[int, ...] | None = None,
    specified_state: Any = None,
) -> tuple[tuple[int, ...], ...] | None:
    """Return the unit orders that bring a system to its canonical form.

    There are several if the system has symmetries. The specified states, mechanism,
    purview and state of a query narrow them down. Returns ``None`` if the system is
    too large to find them.
    """
    from pyphi.core.repertoire_algebra import _MAX_FORWARD_ARRAY_ENTRIES
    from pyphi.substrate import Substrate

    units = tuple(system.unit_indices)
    if not units:
        return None
    sizes = system.substrate.factored_tpm.alphabet_sizes
    if math.prod(int(sizes[u]) for u in units) > _MAX_FORWARD_ARRAY_ENTRIES:
        return None

    precision = config.numerics.precision
    current = system.proper_state
    tpm = system.proper_effect_marginal
    try:
        substrate = Substrate.from_factored(tpm, cm=tpm.infer_cm())
        _, perms = _canonical(substrate, precision, _MAX_TIE_RELABELINGS)
    except _TooManyRelabelingsError:
        return None

    if len(perms) == 1:
        return perms

    factors = _essential_factors(system.proper_cause_marginal, precision)
    eff_cm = np.asarray(system._effective_cm)[np.ix_(units, units)]

    cause_state = None if state_pair is None else state_pair[0]
    effect_state = None if state_pair is None else state_pair[1]
    mech_vec = (
        None if mechanism is None else tuple(1 if u in mechanism else 0 for u in units)
    )
    purv_vec = (
        None if purview is None else tuple(1 if u in purview else 0 for u in units)
    )
    spec_vec: tuple[int, ...] | None = None
    if specified_state is not None:
        spec_purview = getattr(specified_state, "purview", None)
        spec_state = getattr(specified_state, "state", None)
        if spec_purview is not None and spec_state is not None:
            by_unit = dict(zip(spec_purview, spec_state, strict=True))
            spec_vec = tuple(int(by_unit.get(u, -1)) for u in units)

    def _frame(perm: tuple[int, ...]) -> tuple[Any, ...]:
        parts: list[Any] = [
            tuple(current[p] for p in perm),
            _factored_essential_key(*factors, perm),
            np.ascontiguousarray(eff_cm[np.ix_(perm, perm)]).tobytes(),
        ]
        if cause_state is not None:
            parts.append(tuple(cause_state[p] for p in perm))
        if effect_state is not None:
            parts.append(tuple(effect_state[p] for p in perm))
        if mech_vec is not None:
            parts.append(tuple(mech_vec[p] for p in perm))
        if purv_vec is not None:
            parts.append(tuple(purv_vec[p] for p in perm))
        if spec_vec is not None:
            parts.append(tuple(spec_vec[p] for p in perm))
        return tuple(parts)

    frames = [_frame(perm) for perm in perms]
    least = min(frames)
    return tuple(perm for perm, f in zip(perms, frames, strict=True) if f == least)


class CanonicalPartitionKey:
    """A sort key for partitions that does not depend on how the units are numbered.

    A partition is compared by the connections it cuts, after the units are put in the
    canonical order of the system. If a symmetry of the system turns one partition into
    another, the two are equivalent, and the numbering of the units decides between
    them.
    """

    __slots__ = ("_flat_idx", "_n", "_perms", "_pos", "_units")

    def __init__(
        self,
        units: tuple[int, ...],
        perms: tuple[tuple[int, ...], ...] | None,
    ) -> None:
        self._units = units
        self._n = len(units)
        self._pos = {u: i for i, u in enumerate(units)}
        self._perms = perms
        if perms is not None:
            n = self._n
            self._flat_idx: tuple[np.ndarray, ...] | None = tuple(
                (
                    np.asarray(perm, dtype=np.intp)[:, None] * n
                    + np.asarray(perm, dtype=np.intp)[None, :]
                ).ravel()
                for perm in perms
            )
        else:
            self._flat_idx = None

    def __getstate__(self) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...] | None]:
        return (self._units, self._perms)

    def __setstate__(
        self, state: tuple[tuple[int, ...], tuple[tuple[int, ...], ...] | None]
    ) -> None:
        units, perms = state
        self.__init__(units, perms)

    def __call__(self, partition: Any) -> Any:
        raw = partition.lex_key()
        if self._flat_idx is None:
            return raw
        if partition.is_null or self._n == 0:
            return (b"", raw)
        cut_mat = getattr(partition, "_cut_matrix", None)
        if (
            cut_mat is not None
            and getattr(partition, "unit_indices", None) == self._units
        ):
            flat = np.asarray(cut_mat, dtype=np.uint8).ravel()
        else:
            n = self._n
            mat = np.zeros((n, n), dtype=np.uint8)
            pos = self._pos
            for src, dst in partition.removed_edges():
                si = pos.get(src)
                di = pos.get(dst)
                if si is not None and di is not None:
                    mat[si, di] = 1
            flat = mat.ravel()
        canon = (
            flat[self._flat_idx[0]].tobytes()
            if len(self._flat_idx) == 1
            else min(flat[idx].tobytes() for idx in self._flat_idx)
        )
        return (canon, raw)


def canonical_partition_key_fn(
    system: System,
    *,
    state_pair: _StatePair | None = None,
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
    specified_state : StateSpecification, optional
        The state that the mechanism specifies.

    Returns
    -------
    CanonicalPartitionKey
        A function of a partition.
    """
    perms = _canonical_frame_perms(
        system,
        state_pair=state_pair,
        mechanism=mechanism,
        purview=purview,
        specified_state=specified_state,
    )
    return CanonicalPartitionKey(tuple(system.unit_indices), perms)


def _map_aligned(indices, aligned, mapping, state_mapping=None):
    """Renumber and sort the units in ``indices``, reordering ``aligned`` with them.

    ``state_mapping`` optionally gives the new name of each state of each unit.
    """
    if aligned is None:
        return tuple(sorted(mapping[i] for i in indices)), None
    if state_mapping is None:
        pairs = sorted(zip((mapping[i] for i in indices), aligned, strict=True))
    else:
        pairs = sorted(
            (mapping[i], state_mapping[i][s])
            for i, s in zip(indices, aligned, strict=True)
        )
    return tuple(i for i, _ in pairs), tuple(s for _, s in pairs)


class StructureSignature:
    """The contents of a cause-effect structure, for comparing it with another.

    :func:`structure_signature` returns one. Two are equal when they have the same
    distinctions and relations, with φ values that are equal to within
    ``config.numerics.precision``.

    Attributes
    ----------
    records : tuple
        The mechanism of each distinction, its state, and its cause and effect
        purviews with their specified states. Then the mechanisms that each relation
        binds, or the number of relations if they cannot be listed.
    phis : tuple of float
        The φ values that belong to ``records``, in the same order.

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


def _distinction_record(distinction, mapping, state_mapping=None):
    """Return the contents of one distinction, with its units renumbered by ``mapping``.

    Returns its mechanism, state and purviews with their specified states, and
    separately its φ followed by the φ of its cause and its effect.
    """
    from pyphi.direction import Direction

    mechanism, mechanism_state = _map_aligned(
        distinction.mechanism, distinction.mechanism_state, mapping, state_mapping
    )
    record = [mechanism, mechanism_state]
    phis = [float(distinction.phi)]
    for direction in Direction.both():
        mice = distinction.mice(direction)
        spec = mice.specified_state
        if spec is None:
            record.append((tuple(sorted(mapping[i] for i in mice.purview)),))
        else:
            purview, state = _map_aligned(
                spec.purview, spec.state, mapping, state_mapping
            )
            record.append((purview, state))
            phis.append(float(mice.phi))
    return tuple(record), tuple(phis)


def _structure_unit_indices(ces):
    """Return the indices of the units of the system that specifies a structure."""
    from pyphi.condensation import _sia_unit_indices

    indices = _sia_unit_indices(ces.sia)
    if indices is None:
        raise ValueError("structure's SIA carries no node indices")
    return indices


def _structure_current_states(
    ces: Any, indices: tuple[int, ...]
) -> dict[int, Any] | None:
    """Return the current state of each unit, or ``None`` if it isn't recorded."""
    current = getattr(getattr(ces, "sia", None), "current_state", None)
    if current is None or len(current) != len(indices):
        return None
    return dict(zip(indices, current, strict=True))


def structure_signature(ces, mapping=None, *, state_mapping=None) -> StructureSignature:
    """Return the contents of a cause-effect structure in a form that can be compared.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.
    mapping : dict of int to int, optional
        The new index of each unit of the structure. ``None`` keeps the indices.
    state_mapping : dict of int to dict, optional
        For each unit, by its present index, the new name of each of its states.
        ``None`` keeps the names.

    Returns
    -------
    StructureSignature
        The structure's distinctions and relations, with their φ values.
        Repertoires and partitions are not included. For relations that are
        computed analytically and cannot be listed, only their number and Σφ_r are.
    """
    if mapping is None:
        mapping = {i: i for i in _structure_unit_indices(ces)}
    distinction_entries = sorted(
        _distinction_record(d, mapping, state_mapping) for d in ces.distinctions
    )
    try:
        # Canonicalizes relation records for the structure signature; φ only
        # orders relations with identical relata and is not selected on.
        # numerics: exact — canonical ordering, not a selection.
        relation_entries = sorted(
            (
                tuple(
                    sorted(
                        tuple(sorted(mapping[i] for i in mechanism))
                        for mechanism in relation.mechanisms
                    )
                ),
                (float(relation.phi),),
            )
            for relation in ces.relations
        )
    except TypeError:  # analytical relations are not enumerable
        relation_entries = [
            (
                ("analytical", ces.relations.num_relations()),
                (float(ces.relations.sum_phi()),),
            )
        ]
    records = (
        tuple(record for record, _ in distinction_entries),
        tuple(record for record, _ in relation_entries),
    )
    phis = tuple(
        phi
        for entries in (distinction_entries, relation_entries)
        for _, entry_phis in entries
        for phi in entry_phis
    )
    return StructureSignature(records, phis)


def _unit_structure_profiles(
    ces: Any, indices: tuple[int, ...]
) -> dict[int, tuple[Any, ...]]:
    """Return what each unit takes part in, in a structure, without any φ values.

    For each unit, this lists the sizes and states of the mechanisms and purviews that
    contain it. A renumbering that makes two structures equal can only map a unit to one
    with the same profile.
    """
    from pyphi.direction import Direction

    mech_events: dict[int, list[tuple[Any, ...]]] = {u: [] for u in indices}
    purv_events: dict[int, list[tuple[Any, ...]]] = {u: [] for u in indices}
    directions = Direction.both()
    for d in ces.distinctions:
        mech = d.mechanism
        m_state = d.mechanism_state
        m_len = len(mech)
        dir_lens = []
        for direction in directions:
            mice = d.mice(direction)
            spec = mice.specified_state
            purv = mice.purview if spec is None else spec.purview
            dir_lens.append(len(purv))
            p_state = None if spec is None else spec.state
            for pos, u in enumerate(purv):
                if u in purv_events:
                    purv_events[u].append(
                        (
                            direction.name,
                            m_len,
                            len(purv),
                            () if p_state is None else (p_state[pos],),
                        )
                    )
        dir_lens_t = tuple(dir_lens)
        for pos, u in enumerate(mech):
            if u in mech_events:
                mech_events[u].append(
                    (m_len, () if m_state is None else (m_state[pos],), dir_lens_t)
                )
    return {
        u: (tuple(sorted(mech_events[u])), tuple(sorted(purv_events[u])))
        for u in indices
    }


def _unit_state_roles(
    ces: Any,
    indices: tuple[int, ...],
    current_states: dict[int, Any] | None,
) -> tuple[dict[int, tuple[Any, ...]], dict[int, dict[Any, tuple[Any, ...]]]]:
    """Return what each unit, and each of its states, takes part in.

    For each state of a unit, its role is the list of mechanisms and purviews in which
    the unit is in that state, described by their sizes, and whether it is the unit's
    current state. Renaming the states of a unit keeps these lists, so one state can
    only take the place of another with the same role. The first result describes each
    unit without naming its states.
    """
    from pyphi.direction import Direction

    untagged: dict[int, list[tuple[Any, ...]]] = {u: [] for u in indices}
    by_state_lists: dict[int, dict[Any, list[tuple[Any, ...]]]] = {
        u: {} for u in indices
    }
    if current_states is not None:
        for u in indices:
            by_state_lists[u].setdefault(current_states[u], []).append(("C",))

    directions = Direction.both()
    for d in ces.distinctions:
        mech = d.mechanism
        m_state = d.mechanism_state
        m_len = len(mech)
        dir_lens = []
        for direction in directions:
            mice = d.mice(direction)
            spec = mice.specified_state
            purv = mice.purview if spec is None else spec.purview
            dir_lens.append(len(purv))
            p_state = None if spec is None else spec.state
            event = ("P", direction.name, m_len, len(purv))
            for pos, u in enumerate(purv):
                if u not in untagged:
                    continue
                if p_state is None:
                    untagged[u].append(event)
                else:
                    by_state_lists[u].setdefault(p_state[pos], []).append(event)
        dir_lens_t = tuple(dir_lens)
        m_event = ("M", m_len, dir_lens_t)
        for pos, u in enumerate(mech):
            if u not in untagged:
                continue
            if m_state is None:
                untagged[u].append(m_event)
            else:
                by_state_lists[u].setdefault(m_state[pos], []).append(m_event)

    profiles: dict[int, tuple[Any, ...]] = {}
    roles: dict[int, dict[Any, tuple[Any, ...]]] = {}
    for u in indices:
        unit_roles = {s: tuple(sorted(evs)) for s, evs in by_state_lists[u].items()}
        roles[u] = unit_roles
        profiles[u] = (tuple(sorted(untagged[u])), tuple(sorted(unit_roles.values())))
    return profiles, roles


def _per_unit_state_bijections(
    src_roles: dict[Any, tuple[Any, ...]],
    dst_roles: dict[Any, tuple[Any, ...]],
) -> list[dict[Any, Any]]:
    """Return the ways to rename one unit's states that keep the role of each."""
    if not src_roles:
        return [{}]
    src_buckets: dict[tuple[Any, ...], list[Any]] = {}
    dst_buckets: dict[tuple[Any, ...], list[Any]] = {}
    for state, role in src_roles.items():
        src_buckets.setdefault(role, []).append(state)
    for state, role in dst_roles.items():
        dst_buckets.setdefault(role, []).append(state)
    ordered_roles = sorted(src_buckets)
    src_groups = [src_buckets[r] for r in ordered_roles]
    dst_perms = [list(permutations(dst_buckets[r])) for r in ordered_roles]
    return [
        {
            s: t
            for srcs, dsts in zip(src_groups, combo, strict=True)
            for s, t in zip(srcs, dsts, strict=True)
        }
        for combo in product(*dst_perms)
    ]


def _matches_without_state_relabeling(
    ces1: Any,
    src_groups: list[list[int]],
    dst_perms: list[list[tuple[int, ...]]],
    target: StructureSignature,
) -> bool:
    for combo in product(*dst_perms):
        mapping = {
            s: d
            for srcs, dsts in zip(src_groups, combo, strict=True)
            for s, d in zip(srcs, dsts, strict=True)
        }
        if structure_signature(ces1, mapping) == target:
            return True
    return False


def _matches_with_state_relabeling(
    ces1: Any,
    indices1: tuple[int, ...],
    src_groups: list[list[int]],
    dst_perms: list[list[tuple[int, ...]]],
    roles1: dict[int, dict[Any, tuple[Any, ...]]],
    roles2: dict[int, dict[Any, tuple[Any, ...]]],
    target: StructureSignature,
) -> bool:
    pair_bijections: dict[tuple[int, int], list[dict[Any, Any]]] = {}
    for combo in product(*dst_perms):
        mapping = {
            s: d
            for srcs, dsts in zip(src_groups, combo, strict=True)
            for s, d in zip(srcs, dsts, strict=True)
        }
        per_unit = []
        for u in indices1:
            v = mapping[u]
            pair = (u, v)
            bijs = pair_bijections.get(pair)
            if bijs is None:
                bijs = _per_unit_state_bijections(roles1[u], roles2[v])
                pair_bijections[pair] = bijs
            per_unit.append(bijs)
        for state_combo in product(*per_unit):
            state_mapping = dict(zip(indices1, state_combo, strict=True))
            if structure_signature(ces1, mapping, state_mapping=state_mapping) == target:
                return True
    return False


def are_structures_isomorphic(ces1, ces2, *, state_relabeling: bool = True) -> bool:
    """Return whether two cause-effect structures have the same form.

    They do if they differ only in how the units and the states of each unit are named.

    Parameters
    ----------
    ces1, ces2 : CauseEffectStructure
        The structures to compare.
    state_relabeling : bool, optional
        Whether the states of a unit may also be named differently. If False, only the
        units may. Default True.

    Returns
    -------
    bool
        True if some renumbering of the units of ``ces1``, together with some renaming
        of each unit's states, gives the same distinctions and relations as ``ces2``,
        with φ values equal to within ``config.numerics.precision``.

    Notes
    -----
    The states of a unit are renamed in the same way in its current state, in the
    states of mechanisms and in the specified cause and effect states.

    Units are matched only with units that take part in mechanisms and purviews of the
    same sizes and states. If many units are alike in this way, the number of
    renumberings to try can grow as the factorial of their number.
    """
    indices1 = tuple(_structure_unit_indices(ces1))
    indices2 = tuple(_structure_unit_indices(ces2))
    if len(indices1) != len(indices2) or len(ces1.distinctions) != len(
        ces2.distinctions
    ):
        return False
    # The two sorted multisets of distinction φ are compared for equality up
    # to tolerance, not used to select a winner.
    # numerics: exact — canonical ordering, not a selection.
    phis1 = sorted(float(d.phi) for d in ces1.distinctions)
    # numerics: exact — canonical ordering, not a selection.
    phis2 = sorted(float(d.phi) for d in ces2.distinctions)
    if not _all_close(phis1, phis2):
        return False

    if state_relabeling:
        current1 = _structure_current_states(ces1, indices1)
        current2 = _structure_current_states(ces2, indices2)
        if current1 is None or current2 is None:
            current1 = current2 = None
        prof1, roles1 = _unit_state_roles(ces1, indices1, current1)
        prof2, roles2 = _unit_state_roles(ces2, indices2, current2)
    else:
        prof1 = _unit_structure_profiles(ces1, indices1)
        prof2 = _unit_structure_profiles(ces2, indices2)
        roles1 = roles2 = None

    buckets1: dict[tuple[Any, ...], list[int]] = {}
    buckets2: dict[tuple[Any, ...], list[int]] = {}
    for u in indices1:
        buckets1.setdefault(prof1[u], []).append(u)
    for v in indices2:
        buckets2.setdefault(prof2[v], []).append(v)
    if buckets1.keys() != buckets2.keys() or any(
        len(buckets1[k]) != len(buckets2[k]) for k in buckets1
    ):
        return False

    ordered_keys = sorted(buckets1, key=lambda k: len(buckets1[k]))
    src_groups = [buckets1[k] for k in ordered_keys]
    dst_perms = [list(permutations(buckets2[k])) for k in ordered_keys]

    target = structure_signature(ces2)
    if not state_relabeling:
        return _matches_without_state_relabeling(ces1, src_groups, dst_perms, target)
    assert roles1 is not None and roles2 is not None
    return _matches_with_state_relabeling(
        ces1, indices1, src_groups, dst_perms, roles1, roles2, target
    )
