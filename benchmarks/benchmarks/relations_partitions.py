"""Benchmarks for combinatorics, partitions, relations, and tie resolution."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from pyphi import combinatorics
from pyphi import partition
from pyphi import relations
from pyphi import resolve_ties
from pyphi._selection import AlphaTies
from pyphi.models.distinctions import ResolvedDistinctions


class _StubMICE:
    def __init__(self, parent: _StubDistinction, units: set[int]) -> None:
        self.parent = parent
        self.purview_units = frozenset(units)
        self.purview = tuple(sorted(units))


class _StubDistinction:
    def __init__(
        self,
        mechanism: tuple[int, ...],
        phi: float,
        c_units: set[int],
        e_units: set[int],
    ) -> None:
        self.mechanism = mechanism
        self.phi = phi
        self.cause = _StubMICE(self, c_units)
        self.effect = _StubMICE(self, e_units)
        self.purview_union = frozenset(c_units | e_units)
        self.purview_intersection = frozenset(c_units & e_units)


@dataclass(frozen=True)
class _Candidate:
    phi: float
    normalized_phi: float
    purview: tuple[int, ...]
    alpha: float


class Combinatorics:
    """Bitmask overlap enumeration, closure/Möbius inversion, and subset-min sums."""

    def setup(self) -> None:
        rng = random.Random(42)
        self.sets18 = [
            frozenset(i for i in range(10) if rng.random() < 0.45) for _ in range(18)
        ]
        self.masks_sweep = [[rng.getrandbits(12) for _ in range(3)] for _ in range(20)]
        self.values200 = [rng.uniform(0.01, 2.0) for _ in range(200)]

    def time_combinations_with_nonempty_intersection_18(self) -> None:
        sum(
            1 for _ in combinatorics.combinations_with_nonempty_intersection(self.sets18)
        )

    def time_exact_intersection_counts_18(self) -> None:
        combinatorics.exact_intersection_counts(self.sets18)

    def time_bitmask_closure_mobius_sweep(self) -> None:
        closure: set[int] = set()
        counts: Counter[int] = Counter()
        for batch in self.masks_sweep:
            for mask in batch:
                if mask:
                    counts[mask] += 1
            combinatorics._update_bitmask_closure(closure, batch)
            combinatorics._bitmask_mobius_counts(closure, counts)

    def time_sum_of_minimum_among_subsets_200(self) -> None:
        combinatorics.sum_of_minimum_among_subsets(self.values200)


class Partitions:
    """Mechanism and system partition enumeration benchmarks."""

    def setup(self) -> None:
        self.m4 = (0, 1, 2, 3)
        self.p4 = (0, 1, 2, 3)
        self.nodes4 = (0, 1, 2, 3)

    def time_wedge_tripartitions_4x4(self) -> None:
        sum(1 for _ in partition.wedge_tripartitions(self.m4, self.p4))

    def time_all_joint_partitions_3x3(self) -> None:
        sum(1 for _ in partition.all_joint_partitions((0, 1, 2), (0, 1, 2)))

    def time_directed_set_partitions_5u(self) -> None:
        sum(1 for _ in partition.directed_set_partitions((0, 1, 2, 3, 4)))

    def time_all_edge_cuts_4u(self) -> None:
        sum(1 for _ in partition._cut_matrices(4))


class AnalyticalRelationsQueries:
    """Closed-form analytical relation and Φ-fold query benchmarks (40 distinctions)."""

    def setup(self) -> None:
        rng = random.Random(2026)
        ds = []
        for i in range(40):
            c = {a for a in range(12) if rng.random() < 0.30} or {i % 12}
            e = {a for a in range(12) if rng.random() < 0.30} or {(i + 1) % 12}
            phi = round(rng.uniform(0.05, 1.0), 3)
            ds.append(_StubDistinction((i,), phi, c, e))
        rd = ResolvedDistinctions(ds)
        self.ar = relations.AnalyticalRelations(rd)
        weak = [min(ds, key=lambda d: d.phi / len(d.purview_union))]
        self.fold = relations.AnalyticalFoldRelations(rd, weak)
        # Warm atom_index and pandas import outside timed methods.
        _ = self.ar._atom_index
        _ = self.ar.binding_matrix()

    def time_max_phi(self) -> None:
        self.ar.max_phi()

    def time_strongest_50(self) -> None:
        list(self.ar.strongest(k=50))

    def time_binding_matrix(self) -> None:
        self.ar.binding_matrix()

    def time_sum_phi_moment_2(self) -> None:
        self.ar.sum_phi_moment(2)

    def time_sum_phi_moment_3(self) -> None:
        self.ar.sum_phi_moment(3)

    def time_phi_histogram(self) -> None:
        self.ar.phi_histogram()

    def time_fold_strongest_20(self) -> None:
        list(self.fold.strongest(k=20))

    def time_fold_materialize_deg3(self) -> None:
        self.fold.materialize(max_degree=3)


class TieResolution:
    """Cascade and φ-object tie resolution throughput."""

    def setup(self) -> None:
        rng = random.Random(99)
        self.candidates = [
            _Candidate(
                phi=round(rng.uniform(0.0, 1.0), 2),
                normalized_phi=round(rng.uniform(0.0, 0.5), 2),
                purview=tuple(range(rng.randint(1, 4))),
                alpha=round(rng.uniform(-1.0, 2.0), 3),
            )
            for _ in range(500)
        ]
        self.ctx = resolve_ties.ResolutionContext("Composition")
        self.levels = [
            resolve_ties.CascadeLevel("Integration", "argmax", lambda c: c.phi),
            resolve_ties.CascadeLevel("Exclusion", "argmax", lambda c: -len(c.purview)),
        ]

    def time_cascade_500(self) -> None:
        resolve_ties.cascade(self.candidates, self.levels, context=self.ctx)

    def time_resolve_multi_strategy_500(self) -> None:
        list(
            resolve_ties.resolve(
                self.candidates,
                ["NORMALIZED_PHI", "NEGATIVE_PHI", "NEGATIVE_PURVIEW_SIZE"],
                operation=min,
            )
        )

    def time_ac_alpha_ties_500(self) -> None:
        AlphaTies(maximize=True)(self.candidates)
