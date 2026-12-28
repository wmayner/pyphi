"""Benchmarks for condensation, partition models, domain models, and display."""

from __future__ import annotations

import numpy as np

import pyphi
from pyphi import examples
from pyphi.condensation import Candidate
from pyphi.condensation import _excluded_by
from pyphi.condensation import _overlapping_groups
from pyphi.condensation import exclusion_cascade
from pyphi.direction import Direction
from pyphi.display.numbers import format_column
from pyphi.models import cmp
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import JointBipartition
from pyphi.models.partitions import Part
from pyphi.models.state_specification import StateSpecification


class Condensation:
    """Finding overlapping candidates, the complexes, and what they exclude."""

    def setup(self) -> None:
        self.cands200 = [
            Candidate(
                frozenset({i % 25, (i + 1) % 25, (i + 7) % 25}),
                0.5 + (i % 5) * 0.1,
                lambda: None,
                lambda: None,
                compute_big_phi=lambda _sys, score=float(i % 7): score,
            )
            for i in range(200)
        ]
        self.acc10 = [
            Candidate(
                frozenset({i * 3, i * 3 + 1, i * 3 + 2}),
                1.0,
                lambda: None,
                lambda: None,
            )
            for i in range(10)
        ]
        self.pool300 = [
            Candidate(
                frozenset({i % 30, (i + 2) % 30}),
                0.3,
                lambda: None,
                lambda: None,
            )
            for i in range(300)
        ]

    def time_overlapping_groups_200(self) -> None:
        _overlapping_groups(self.cands200)

    def time_exclusion_cascade_200(self) -> None:
        exclusion_cascade(self.cands200)

    def time_excluded_by_10x300(self) -> None:
        for accepted in self.acc10:
            _excluded_by(accepted, self.pool300)


class Partitions:
    """Partition/cut edge counting, hashing, lex keys, and connection queries."""

    def setup(self) -> None:
        rng = np.random.default_rng(0)
        cm8 = (rng.random((8, 8)) > 0.5).astype(int)
        self.ec8 = EdgeCut(tuple(range(8)), cm8)
        hash(self.ec8)  # warm cached hash
        self.db = DirectedBipartition(Direction.EFFECT, (0, 1, 2, 3), (4, 5, 6, 7))
        self.jb = JointBipartition(Part((0, 1, 2), (0, 1)), Part((3, 4), (2, 3, 4)))

    def time_edge_cut_num_connections_8u(self) -> None:
        self.ec8.num_connections_cut()

    def time_edge_cut_hash_8u(self) -> None:
        hash(self.ec8)

    def time_edge_cut_lex_key_8u(self) -> None:
        self.ec8.lex_key()

    def time_edge_cut_cuts_connections_8u(self) -> None:
        self.ec8.cuts_connections((0, 1, 2), (3, 4))

    def time_directed_bipartition_num_connections(self) -> None:
        self.db.num_connections_cut()

    def time_joint_bipartition_num_connections(self) -> None:
        self.jb.num_connections_cut()


class DomainModelsAndCmp:
    """State congruence, tolerant structural equality, and MICE cut queries."""

    def setup(self) -> None:
        rep = np.full((2, 2, 2, 2), 1 / 16)
        self.sp1 = StateSpecification(
            Direction.CAUSE, (0, 1, 2, 3), (0, 1, 0, 1), 0.5, rep, rep
        )
        self.sp2 = StateSpecification(
            Direction.CAUSE, (1, 2, 3, 4), (1, 0, 1, 0), 0.4, rep, rep
        )
        self.sp3 = StateSpecification(
            Direction.EFFECT, (1, 2, 3, 4), (1, 0, 1, 0), 0.4, rep, rep
        )
        self.d1 = {f"k{i}": float(i) for i in range(20)}
        self.d2 = {f"k{i}": float(i) for i in range(20)}

        sub5 = examples.rule154_substrate()
        sys5 = pyphi.System(sub5, (0,) * sub5.size)
        with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
            self.mice5 = sys5.find_mice(Direction.CAUSE, (0, 1))
        cm5 = np.zeros((5, 5), dtype=int)
        cm5[0, 3] = 1
        self.cut_sys5 = pyphi.System(
            sub5, (0,) * sub5.size, partition=EdgeCut(tuple(range(5)), cm5)
        )

    def time_state_spec_congruent_same_dir(self) -> None:
        self.sp1.is_congruent(self.sp2)

    def time_state_spec_congruent_diff_dir(self) -> None:
        self.sp1.is_congruent(self.sp3)

    def time_numpy_aware_eq_dict_20(self) -> None:
        cmp.numpy_aware_eq(self.d1, self.d2)

    def time_mice_damaged_by_cut_5u(self) -> None:
        self.mice5.damaged_by_cut(self.cut_sys5)


class DisplayRendering:
    """ASCII/HTML card rendering and column numeric formatting."""

    def setup(self) -> None:
        sub = examples.grid3_substrate()
        sys = pyphi.System(sub, (0, 1, 0))
        with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
            self.ces = sys.ces()
        self.col100 = [i * 0.123456 for i in range(100)]

    def time_ces_ascii_repr(self) -> None:
        repr(self.ces)

    def time_ces_html_repr(self) -> None:
        self.ces._repr_html_()

    def time_format_column_100(self) -> None:
        format_column(self.col100)
