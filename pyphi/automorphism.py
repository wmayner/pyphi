"""Behavior-aware substrate canonicalization.

A substrate's identity is its connectivity, its per-node TPM, and its
per-node alphabet sizes. A node permutation is a substrate **automorphism**
only when it preserves all three -- so a node implementing one mechanism is
never identified with a node implementing a different one, even when their
wiring is identical.

Canonicalization is exact: directed 1-WL color refinement partitions nodes
by exact permutation-invariant connectivity and local-mechanism signatures,
and exact backtracking with prefix pruning finds the canonical form and full
automorphism group.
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

from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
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
    """More relabelings tie than the caller allows."""


def _round_digits() -> int:
    """Decimal places used when byte-keying TPM arrays for cross-substrate
    comparison, to make canonical-form equality robust to float round-off.

    Tracks :data:`pyphi.conf.numerics.NumericsConfig.precision` rather than a
    fixed constant, so canonicalization is exact at whatever resolution the
    rest of the numerical stack is configured for.
    """
    from pyphi.conf import config

    return config.numerics.precision


def _relabel_joint(arr: np.ndarray, perm: tuple[int, ...]) -> np.ndarray:
    """Relabel a joint TPM array under ``perm`` (destination ``i`` <- source
    ``perm[i]``).

    ``arr`` has shape ``(*alphabet_sizes, n_units, max_alphabet)``: the first
    ``n`` axes are input-state axes, axis ``-2`` is the output-node axis, and
    axis ``-1`` is the per-node next-state distribution (which travels with its
    node). Permuting the input axes and reindexing the node axis relabels the
    nodes.
    """
    n = len(perm)
    return arr.transpose((*perm, n, n + 1))[..., list(perm), :]


def _rounded_essential_factors(
    ftpm: Any, precision: int
) -> tuple[tuple[tuple[int, ...], ...], tuple[np.ndarray, ...]]:
    """Round each unit's compact factor and drop axes constant after rounding.

    Two TPMs agree at ``precision`` decimal places on every state iff they
    have the same alphabet sizes, identical rounded essential parents, and
    identical reduced tables — independent of whether the substrate was built
    from a dense joint array or sparse per-unit factors.
    """
    ess_parents: list[tuple[int, ...]] = []
    reduced: list[np.ndarray] = []
    for u in range(ftpm.n_units):
        table = np.round(ftpm.compact_factor(u), precision) + 0.0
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
        reduced.append(np.ascontiguousarray(sub, dtype="<f8"))
    return tuple(ess_parents), tuple(reduced)


def _unit_behavior_signature(reduced_table: np.ndarray, alphabet_size: int) -> bytes:
    """Representation-independent multiset signature of a reduced unit table."""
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
    """Directed 1-WL color refinement over ``cm`` starting from ``initial_keys``.

    Returns ``(colors, class_keys)`` where ``colors[u]`` is a canonical integer
    in ``0..len(class_keys)-1`` ordered lexicographically by stable signature
    (identical across isomorphic substrates).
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
    """1-WL color partition using only alphabet sizes and connectivity."""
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
    """1-WL color partition incorporating alphabet, connectivity, and local TPMs."""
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
    """Exact backtracking search for all permutations preserving ``cm`` and ``colors``.

    Orders search positions by smallest color bucket and maximum adjacency to
    already-placed positions so sparse symmetric graphs (such as rings or
    grids, even with scrambled indices) prune immediately.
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
    """Node permutations preserving connectivity and alphabet sizes.

    Every automorphism preserves these positions. A relabeling to another
    substrate can move them, so canonicalization uses the least prefix
    of the serialization over color-ordered relabelings.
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
    """Representation-independent TPM key under relabeling ``perm``."""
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
    """All node permutations preserving connectivity, TPM, and alphabet sizes.

    Always contains the identity permutation. TPM entries are compared at
    ``config.numerics.precision`` decimal places, consistent with
    :func:`are_substrates_isomorphic` and :func:`substrate_canonical_form`.
    """
    precision = _round_digits()
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    ess_parents, reduced_tables = _rounded_essential_factors(ftpm, precision)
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
    """A relabeling-applied, byte-comparable key for ``substrate`` under
    ``perm``.

    Rounding to ``precision`` decimal places makes cross-substrate equality
    robust to float round-off; the ``+ 0.0`` normalizes ``-0.0`` to ``0.0``
    so equal values compare equal byte-for-byte.
    """
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    ess_parents, reduced_tables = _rounded_essential_factors(ftpm, precision)
    n = len(perm)
    alpha_p = tuple(alphabet[perm[i]] for i in range(n))
    cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)]).tobytes()
    tpm_p = _factored_essential_key(ess_parents, reduced_tables, perm)
    return (alpha_p, cm_p, tpm_p)


def _best_color_ordered_cm_perms(
    cm: np.ndarray, colors: list[int], limit: int | None = None
) -> list[tuple[int, ...]]:
    """All color-ordered permutations attaining the lexicographically largest
    shell-ordered connectivity matrix.

    Maximizing the shell (connected-first, ``1 > 0``) traces edges greedily
    instead of enumerating maximum independent sets, collapsing sparse
    symmetric graphs (e.g. a 20-unit ring) from ``O((n/2)!)`` to ``O(n)``
    leaves while remaining strictly isomorphism-invariant. Raises
    :class:`_TooManyRelabelingsError` if more than ``limit`` permutations tie.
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
    rounded_joint: np.ndarray,
    perm: tuple[int, ...],
) -> tuple[tuple[int, ...], bytes, bytes]:
    """Relabeling-applied byte-comparable key from a pre-rounded joint array."""
    n = len(perm)
    arr_p = np.ascontiguousarray(_relabel_joint(rounded_joint, perm), dtype="<f8")
    cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)])
    alpha_p = tuple(alphabet[perm[i]] for i in range(n))
    return (alpha_p, cm_p.tobytes(), arr_p.tobytes())


def _exact_lex_joint_canonical(
    substrate: Substrate,
    cm: np.ndarray,
    alphabet: tuple[int, ...],
    precision: int,
) -> tuple[tuple[Any, ...], tuple[tuple[int, ...], ...]]:
    """Exact lexicographically smallest ``(alpha_p, cm_p, joint_p)`` key for
    small substrates (``n <= _EXACT_LEX_MAX_NODES``)."""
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

    rounded_joint = np.ascontiguousarray(
        np.round(substrate.tpm.to_joint(), precision) + 0.0
    )
    best_key: tuple[Any, ...] | None = None
    achievers: list[tuple[int, ...]] = []
    for perm in candidates:
        key = _serialization_from_joint(cm, alphabet, rounded_joint, perm)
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
    """Return ``(canonical_key, achievers)``.

    For small substrates (at most ``_EXACT_LEX_MAX_NODES`` units and
    ``_EXACT_LEX_MAX_STATES`` joint states), ``canonical_key`` is the
    lexicographically smallest joint serialization; for larger substrates, it
    is the lexicographically smallest essential-factor serialization over
    color-ordered, shell-maximal-CM permutations. ``achievers`` is every
    permutation attaining ``canonical_key``. ``limit`` bounds the search over
    larger substrates.
    """
    cm = np.asarray(substrate.cm, dtype=int)
    ftpm = substrate.factored_tpm
    alphabet = tuple(int(k) for k in ftpm.alphabet_sizes)
    n = substrate.size
    if n <= _EXACT_LEX_MAX_NODES and math.prod(alphabet) <= _EXACT_LEX_MAX_STATES:
        return _exact_lex_joint_canonical(substrate, cm, alphabet, precision)

    ess_parents, reduced_tables = _rounded_essential_factors(ftpm, precision)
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
    """Return ``(canonical_substrate, canonical_permutation)``.

    ``canonical_substrate`` is the canonical relabeling of ``substrate``;
    ``canonical_permutation`` is the smallest permutation attaining it
    (unique by construction).
    """
    from pyphi.substrate import Substrate

    _, achievers = _canonical(substrate, _round_digits())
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
    """Whether some node permutation maps ``s1``'s connectivity, TPM, and
    alphabet sizes onto ``s2``'s."""
    if sorted(s1.tpm.alphabet_sizes) != sorted(s2.tpm.alphabet_sizes):
        return False
    precision = _round_digits()
    return _canonical(s1, precision)[0] == _canonical(s2, precision)[0]


def canonical_state(substrate: Substrate, state: tuple[int, ...]) -> tuple[int, ...]:
    """Map ``state`` into canonical coordinates, reduced over the automorphism
    orbit.

    For substrates related by a node permutation, corresponding states'
    canonical-coordinate images agree only up to an automorphism, so the
    permutation-invariant identity of ``state`` is the lexicographically
    smallest image over every permutation that carries ``substrate`` to its
    canonical form.
    """
    _, achievers = _canonical(substrate, _round_digits())
    return min(tuple(state[perm[i]] for i in range(len(perm))) for perm in achievers)


def _sorted_state_pair_key(
    current: tuple[int, ...], pair: tuple[tuple[int, ...], ...]
) -> list[tuple[int, ...]]:
    """Fallback comparison key: sorted per-unit (current, cause, effect) states."""
    return sorted(zip(current, *pair, strict=True))


def _fallback_state_pair(
    filled: dict[tuple[tuple[int, ...], ...], _StatePair],
    current: tuple[int, ...],
) -> tuple[_StatePair, bool]:
    """Choose among ``filled`` by sorted per-unit states, then input order.

    Returns ``(pair, unresolved)``. ``unresolved`` is true when more than one
    remaining candidate shares the least fallback key, so the choice is the
    first of those pairs in input order.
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
    """Return ``(pair, unresolved)`` for :func:`canonical_state_pair`."""
    from pyphi.core.repertoire_algebra import _MAX_FORWARD_ARRAY_ENTRIES
    from pyphi.substrate import Substrate

    if not pairs:
        raise ValueError("at least one candidate state pair is required")
    if len(pairs) == 1:
        return pairs[0], False
    precision = _round_digits()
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

    factors = _rounded_essential_factors(system.proper_cause_marginal, precision)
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
    """Whether the 5,040-relabeling fallback cannot distinguish ``pairs``.

    True only when the automorphism search hits the relabeling cap (or the
    dense repertoire limit) and more than one candidate shares the least
    sorted per-unit (current, cause, effect) key. In that case
    :func:`canonical_state_pair` falls back to input order, which can change
    Φ. The search itself, and a fallback that uniquely ranks the candidates,
    return False.
    """
    _, unresolved = _canonical_state_pair_choice(system, pairs)
    return unresolved


def canonical_state_pair(system: System, pairs: Sequence[_StatePair]) -> _StatePair:
    """Choose one (cause, effect) state pair independently of unit order.

    Parameters
    ----------
    system : System
        The system that specifies the states.
    pairs : sequence of tuple
        The candidate (cause state, effect state) pairs over the system's
        units. ``None`` marks a direction that was not evaluated.

    Returns
    -------
    tuple
        The pair with the least :func:`canonical_state` of the cause, then of
        the effect, over the connections the effect TPM uses.

    Notes
    -----
    Remaining ties go to the least joint image under the relabelings that also
    minimize the current state, cause TPM and declared connectivity. Pairs
    that still tie are related by an automorphism of the whole system, so they
    support isomorphic structures.

    Exact invariance under unit order holds while at most 5,040 relabelings
    tie, and when more relabelings tie but the fallback invariants still
    distinguish the remaining candidates. With more than 5,040 tied
    relabelings, or beyond the dense repertoire limit, the pairs are compared
    by their sorted per-unit (current, cause, effect) states. If that
    comparison still leaves a tie, the first remaining pair in input order is
    returned, :func:`canonical_state_pair_unresolved` is true, and a
    :class:`~pyphi.warnings.StateTieFallbackWarning` is emitted. That
    index-order choice can still change Φ.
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
    """Return permutations carrying ``system`` (and optional query context) to
    its canonical frame, or ``None`` when above the exact canonicalization cap."""
    from pyphi.core.repertoire_algebra import _MAX_FORWARD_ARRAY_ENTRIES
    from pyphi.substrate import Substrate

    units = tuple(system.unit_indices)
    if not units:
        return None
    sizes = system.substrate.factored_tpm.alphabet_sizes
    if math.prod(int(sizes[u]) for u in units) > _MAX_FORWARD_ARRAY_ENTRIES:
        return None

    precision = _round_digits()
    current = system.proper_state
    tpm = system.proper_effect_marginal
    try:
        substrate = Substrate.from_factored(tpm, cm=tpm.infer_cm())
        _, perms = _canonical(substrate, precision, _MAX_TIE_RELABELINGS)
    except _TooManyRelabelingsError:
        return None

    if len(perms) == 1:
        return perms

    factors = _rounded_essential_factors(system.proper_cause_marginal, precision)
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
    """Picklable unit-order-invariant sort key for partitions of a system.

    Maps each partition's induced cut matrix into the system's canonical frame
    and minimizes across any remaining frame automorphisms. Non-automorphic
    tied cuts therefore resolve identically under every unit numbering; cuts
    related by an exact automorphism of the system and query tie on the
    canonical bytes and break deterministically by raw :meth:`lex_key`.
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
    """Return a unit-order-invariant ``PARTITION_LEX`` key for ``system``."""
    perms = _canonical_frame_perms(
        system,
        state_pair=state_pair,
        mechanism=mechanism,
        purview=purview,
        specified_state=specified_state,
    )
    return CanonicalPartitionKey(tuple(system.unit_indices), perms)


def _map_aligned(indices, aligned, mapping, state_mapping=None):
    """Map an index tuple through ``mapping`` and re-sort it ascending,
    reordering the position-aligned tuple ``aligned`` identically and applying
    optional per-source-unit state bijections ``state_mapping``."""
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
    """The value of a cause-effect structure under a node-index mapping.

    Two signatures are equal when their discrete records are identical and
    their φ values, listed in the order the records fix, are pairwise equal
    up to ``config.numerics.precision`` (:func:`pyphi.numerics.eq`).

    Parameters
    ----------
    records : tuple
        The discrete content of the structure in canonical order: each
        distinction's mechanism, mechanism state, and cause and effect
        purviews with their specified states, then each relation's relata
        mechanisms (or, for relations that cannot be enumerated, their
        number).
    phis : tuple[float, ...]
        The φ values that belong to ``records``, in the same order.

    Notes
    -----
    φ values are compared with a tolerance, not rounded to a grid. Rounding
    to ``precision`` decimal places separates two values that straddle a
    rounding boundary however close they are (0.12345678901235 − 3e-16 and
    0.12345678901235 + 3e-16 round to different 13-digit values), so two
    structures that differ only by floating-point error could compare
    unequal. Comparing each pair of corresponding values directly has no
    such boundary.

    The hash covers ``records`` only, so signatures that compare equal hash
    equal. Tolerance equality is not transitive, so equality of signatures
    is not either.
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
    """Whether two equally long sequences are pairwise equal up to
    ``config.numerics.precision``."""
    from pyphi import numerics

    return all(numerics.eq(a, b) for a, b in zip(values1, values2, strict=True))


def _distinction_record(distinction, mapping, state_mapping=None):
    """Return ``(record, phis)`` for one distinction under ``mapping`` and
    optional per-unit ``state_mapping``.

    ``record`` is the discrete content (mapped mechanism, mechanism state,
    and each direction's purview with its specified state); ``phis`` is the
    distinction's φ followed by the φ of each direction that has a
    specified state.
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
    from pyphi.condensation import _sia_unit_indices

    indices = _sia_unit_indices(ces.sia)
    if indices is None:
        raise ValueError("structure's SIA carries no node indices")
    return indices


def _structure_current_states(
    ces: Any, indices: tuple[int, ...]
) -> dict[int, Any] | None:
    """Per-unit current state recorded on ``ces.sia``, when available."""
    current = getattr(getattr(ces, "sia", None), "current_state", None)
    if current is None or len(current) != len(indices):
        return None
    return dict(zip(indices, current, strict=True))


def structure_signature(ces, mapping=None, *, state_mapping=None) -> StructureSignature:
    """Return the order-independent value of a cause-effect structure under
    a node-index mapping and optional per-unit state relabelings.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.
    mapping : dict[int, int], optional
        Maps each node index of the structure to the index it is compared
        under. Defaults to the identity.
    state_mapping : dict[int, dict[Any, Any]], optional
        Optional per-source-unit state bijection applied consistently across
        each unit's mechanism state and specified cause/effect states.

    Returns
    -------
    StructureSignature
        Each distinction's mechanism, mechanism state, cause and effect
        purviews with their specified states, and φ values, plus each
        relation's relata mechanisms and φ. Repertoires and partitions are
        not included. When the relations cannot be enumerated (analytical
        relations), their number and Σφ_r stand in for the per-relation
        records.

    Notes
    -----
    The order of the records is fixed by their discrete content alone:
    distinctions by mapped mechanism, relations by their mapped relata.
    φ breaks the order only between records with identical discrete
    content, so corresponding φ values of two structures that are equal up
    to floating-point error occupy the same positions.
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
    """Exact discrete per-node invariant profile for structure isomorphism.

    Depends only on discrete membership, order, and discrete states (no φ
    values), so any bijection preserving :func:`structure_signature` must map
    each node to one with the identical profile.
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
    """Per-unit discrete state-relabeling-invariant profiles and state roles.

    Events on unit ``u`` are grouped by the concrete state ``u`` takes at
    each occurrence (current state, mechanism state, specified cause state,
    specified effect state). Any bijection of ``u``'s state alphabet preserves
    the multiset of per-state event tuples and can only map states with
    identical roles onto one another.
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
    """All bijections between one unit's observed states preserving event roles."""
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
    """Whether two cause-effect structures are equal up to a bijection of
    their node indices and (by default) consistent per-unit state relabelings.

    Parameters
    ----------
    ces1, ces2 : CauseEffectStructure
        The structures to compare.
    state_relabeling : bool, default True
        When ``True``, allow a per-unit bijection of each unit's state labels
        applied consistently across its current state (when recorded on both
        SIAs), mechanism states, and specified cause and effect states. When
        ``False``, only node-index permutations are permitted.

    Returns
    -------
    bool
        Whether some node-index bijection (and, when ``state_relabeling`` is
        true, consistent per-unit state bijections) makes the
        :func:`structure_signature` of ``ces1`` equal to that of ``ces2``:
        identical discrete content, and φ values equal up to
        ``config.numerics.precision``.

    Notes
    -----
    Exact search over index bijections constrained by exact per-node discrete
    invariant buckets, after inexpensive necessary conditions: equal numbers
    of units and of distinctions, matching discrete node-profile multisets,
    and sorted distinction φ values agreeing within tolerance. Because each
    unit's state bijection is shared across current, cause, and effect states,
    temporal state equality (such as whether a unit's specified cause state
    equals its current or effect state) and all relation overlaps are strictly
    preserved.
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
