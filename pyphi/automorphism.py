"""Behavior-aware substrate canonicalization.

A substrate's identity is its connectivity, its per-node TPM, and its
per-node alphabet sizes. A node permutation is a substrate **automorphism**
only when it preserves all three -- so a node implementing one mechanism is
never identified with a node implementing a different one, even when their
wiring is identical.

Canonicalization is exact: the automorphism group and canonical form are
found by enumerating node permutations, which is factorial in the number of
nodes.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pyphi.substrate import Substrate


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

    ``arr`` has shape ``(*alphabet_sizes, n_nodes, max_alphabet)``: the first
    ``n`` axes are input-state axes, axis ``-2`` is the output-node axis, and
    axis ``-1`` is the per-node next-state distribution (which travels with its
    node). Permuting the input axes and reindexing the node axis relabels the
    nodes.
    """
    n = len(perm)
    return arr.transpose((*perm, n, n + 1))[..., list(perm), :]


def _candidate_perms(substrate: Substrate) -> tuple[tuple[int, ...], ...]:
    """Node permutations preserving connectivity and alphabet sizes.

    Every automorphism preserves these positions. A relabeling to another
    substrate can move them, so canonicalization uses the least prefix
    of the serialization over all relabelings.
    """
    cm = np.asarray(substrate.cm)
    alphabet = substrate.tpm.alphabet_sizes
    n = len(alphabet)
    out = []
    for perm in permutations(range(n)):
        if any(alphabet[perm[i]] != alphabet[i] for i in range(n)):
            continue
        if not np.array_equal(cm[np.ix_(perm, perm)], cm):
            continue
        out.append(perm)
    return tuple(out)


def substrate_automorphisms(
    substrate: Substrate,
) -> tuple[tuple[int, ...], ...]:
    """All node permutations preserving connectivity, TPM, and alphabet sizes.

    Always contains the identity permutation.
    """
    arr = substrate.tpm.to_joint()
    return tuple(
        perm
        for perm in _candidate_perms(substrate)
        if np.array_equal(_relabel_joint(arr, perm), arr)
    )


def _serialization(substrate: Substrate, perm: tuple[int, ...], precision: int) -> tuple:
    """A relabeling-applied, byte-comparable key for ``substrate`` under
    ``perm``.

    Rounding to ``precision`` decimal places makes cross-substrate equality
    robust to float round-off; the ``+ 0.0`` normalizes ``-0.0`` to ``0.0``
    so equal values compare equal byte-for-byte.
    """
    cm = np.asarray(substrate.cm)
    alphabet = substrate.tpm.alphabet_sizes
    n = len(alphabet)
    arr = _relabel_joint(substrate.tpm.to_joint(), perm)
    cm_p = np.ascontiguousarray(cm[np.ix_(perm, perm)])
    arr_p = np.ascontiguousarray(np.round(arr, precision)) + 0.0
    alpha_p = tuple(alphabet[perm[i]] for i in range(n))
    return (alpha_p, cm_p.tobytes(), arr_p.tobytes())


# Bounded: entries pin Substrates (and their TPM arrays) for the cache's
# lifetime, so an unbounded cache grows without limit across long sweeps.
# Keyed on ``precision`` too: the canonical form depends on it, so a value
# cached under one configured precision must not be served back after the
# precision changes.
@lru_cache(maxsize=64)
def _canonical(
    substrate: Substrate, precision: int
) -> tuple[tuple, tuple[tuple[int, ...], ...]]:
    """Return ``(canonical_key, achievers)``.

    ``canonical_key`` is the lexicographically smallest serialization (at
    the given rounding ``precision``) over candidate permutations;
    ``achievers`` is every permutation attaining it (the set mapping
    ``substrate`` to its canonical form).
    """
    best_key = None
    achievers: list[tuple[int, ...]] = []
    cm = np.asarray(substrate.cm)
    sizes = substrate.tpm.alphabet_sizes
    alphabet = tuple(sorted(sizes))
    # Minimize alphabet and connectivity first. A bijection between two
    # substrates need not preserve the original positions of either.
    least = None
    candidates = []
    for perm in permutations(range(len(sizes))):
        if any(sizes[src] != alphabet[dst] for dst, src in enumerate(perm)):
            continue
        prefix = cm[np.ix_(perm, perm)].tobytes()
        if least is None or prefix < least:
            least = prefix
            candidates = [perm]
        elif prefix == least:
            candidates.append(perm)
    for perm in candidates:
        key = _serialization(substrate, perm, precision)
        if best_key is None or key < best_key:
            best_key, achievers = key, [perm]
        elif key == best_key:
            achievers.append(perm)
    # At least one permutation attains the least prefix.
    assert best_key is not None
    return best_key, tuple(achievers)


def substrate_canonical_form(
    substrate: Substrate,
) -> tuple[Substrate, tuple[int, ...]]:
    """Return ``(canonical_substrate, canonical_permutation)``.

    ``canonical_substrate`` is the lexicographically smallest relabeling of
    ``substrate``; ``canonical_permutation`` is the smallest permutation
    attaining it (unique by construction).
    """
    from pyphi.substrate import Substrate

    _, achievers = _canonical(substrate, _round_digits())
    perm = min(achievers)
    arr = _relabel_joint(substrate.tpm.to_joint(), perm)
    cm = np.asarray(substrate.cm)[np.ix_(perm, perm)]
    state_space = substrate.state_space
    permuted_state_space = tuple(state_space[perm[i]] for i in range(len(perm)))
    canonical = Substrate(tpm=arr, cm=cm, state_space=permuted_state_space)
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


def _map_aligned(indices, aligned, mapping):
    """Map an index tuple through ``mapping`` and re-sort it ascending,
    reordering the position-aligned tuple ``aligned`` identically."""
    if aligned is None:
        return tuple(sorted(mapping[i] for i in indices)), None
    pairs = sorted(zip((mapping[i] for i in indices), aligned, strict=True))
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


def _distinction_record(distinction, mapping):
    """Return ``(record, phis)`` for one distinction under ``mapping``.

    ``record`` is the discrete content (mapped mechanism, mechanism state,
    and each direction's purview with its specified state); ``phis`` is the
    distinction's φ followed by the φ of each direction that has a
    specified state.
    """
    from pyphi.direction import Direction

    mechanism, mechanism_state = _map_aligned(
        distinction.mechanism, distinction.mechanism_state, mapping
    )
    record = [mechanism, mechanism_state]
    phis = [float(distinction.phi)]
    for direction in Direction.both():
        mice = distinction.mice(direction)
        spec = mice.specified_state
        if spec is None:
            record.append((tuple(sorted(mapping[i] for i in mice.purview)),))
        else:
            purview, state = _map_aligned(spec.purview, spec.state, mapping)
            record.append((purview, state))
            phis.append(float(mice.phi))
    return tuple(record), tuple(phis)


def _structure_node_indices(ces):
    from pyphi.condensation import _sia_node_indices

    indices = _sia_node_indices(ces.sia)
    if indices is None:
        raise ValueError("structure's SIA carries no node indices")
    return indices


def structure_signature(ces, mapping=None) -> StructureSignature:
    """Return the order-independent value of a cause-effect structure under
    a node-index mapping.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.
    mapping : dict[int, int], optional
        Maps each node index of the structure to the index it is compared
        under. Defaults to the identity.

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
        mapping = {i: i for i in _structure_node_indices(ces)}
    distinction_entries = sorted(
        _distinction_record(d, mapping) for d in ces.distinctions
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


def are_structures_isomorphic(ces1, ces2) -> bool:
    """Whether two cause-effect structures are equal up to a bijection of
    their node indices.

    Parameters
    ----------
    ces1, ces2 : CauseEffectStructure
        The structures to compare.

    Returns
    -------
    bool
        Whether some bijection of node indices makes the
        :func:`structure_signature` of ``ces1`` equal to that of ``ces2``:
        identical discrete content, and φ values equal up to
        ``config.numerics.precision``.

    Notes
    -----
    Exact search over index bijections, factorial in the number of units,
    after two inexpensive necessary conditions: equal numbers of units and
    of distinctions, and distinction φ values that agree when both lists
    are sorted. Two lists of numbers can be matched one-to-one within a
    tolerance exactly when their sorted orders match within it, so the
    sorted comparison rejects no isomorphic pair.
    """
    indices1 = _structure_node_indices(ces1)
    indices2 = _structure_node_indices(ces2)
    if len(indices1) != len(indices2):
        return False
    if len(ces1.distinctions) != len(ces2.distinctions):
        return False
    # The two sorted multisets of distinction φ are compared for equality up
    # to tolerance, not used to select a winner.
    # numerics: exact — canonical ordering, not a selection.
    phis1 = sorted(float(d.phi) for d in ces1.distinctions)
    # numerics: exact — canonical ordering, not a selection.
    phis2 = sorted(float(d.phi) for d in ces2.distinctions)
    if not _all_close(phis1, phis2):
        return False
    target = structure_signature(ces2)
    for permuted in permutations(indices2):
        mapping = dict(zip(indices1, permuted, strict=True))
        if structure_signature(ces1, mapping) == target:
            return True
    return False
