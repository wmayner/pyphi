"""Substrate modeling, automorphism, topology, timescale, and examples benchmarks."""

from __future__ import annotations

from functools import partial

import numpy as np

from pyphi import Direction
from pyphi import automorphism
from pyphi import config
from pyphi import connectivity
from pyphi import examples
from pyphi import graph
from pyphi import substrate_generator as sg
from pyphi import timescale
from pyphi.substrate_generator import ising
from pyphi.substrate_generator import weights as sg_weights


def _ring_weights(n: int) -> np.ndarray:
    """Undirected nearest-neighbor ring weight matrix of size ``n``."""
    return np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1)


class SubstrateGeneration:
    """Sparse and vectorized substrate construction benchmarks."""

    def setup(self) -> None:
        self.w14 = _ring_weights(14)
        self.partial_ising_14 = [partial(ising.probability, temperature=1.0)] * 14
        self.ring20_cm = (_ring_weights(20) != 0).astype(int)
        rng = np.random.default_rng(7)
        self.w64 = rng.uniform(0.0, 1.0, size=(64, 64))
        self.ind64 = np.arange(64) % 2

    def time_build_ising_ring_14u(self) -> None:
        sg.build_substrate("ising", self.w14, temperature=1.0)

    def time_build_partial_ising_ring_14u(self) -> None:
        sg.build_substrate(self.partial_ising_14, self.w14)

    def time_random_substrate_sparse_20u(self) -> None:
        sg.random_substrate(20, seed=0, cm=self.ring20_cm)

    def time_weights_potentiate_laterals_64u(self) -> None:
        sg_weights.potentiate_laterals(self.w64, self.ind64, amount=0.25)


class Automorphism:
    """Exact substrate automorphism, canonicalization, and structure isomorphism."""

    def setup(self) -> None:
        w9 = _ring_weights(9)
        w9[0, 1] = 2.0
        self.sub9_asym = sg.build_substrate("ising", w9, temperature=1.0)
        self.sub12_ring = sg.build_substrate("ising", _ring_weights(12), temperature=1.0)
        self.sub20_ring = sg.build_substrate("ising", _ring_weights(20), temperature=1.0)
        with config.override(progress_bars=False):
            sys3 = examples.grid3_system()
            self.ces_grid3 = sys3.ces()
            perm = (2, 0, 1)
            cm_p = np.asarray(sys3.substrate.cm, dtype=int)[np.ix_(perm, perm)]
            tpm_p = automorphism._relabel_joint(sys3.substrate.tpm.to_joint(), perm)
            from pyphi.substrate import Substrate
            from pyphi.system import System

            sub_p = Substrate(tpm_p, cm=cm_p)
            state_p = tuple(sys3.state[i] for i in perm)
            self.ces_grid3_permuted = System(sub_p, state_p).ces()

    def time_automorphisms_9u_asym(self) -> None:
        automorphism.substrate_automorphisms(self.sub9_asym)

    def time_canonical_form_9u_asym(self) -> None:
        automorphism._canonical.cache_clear()
        automorphism.substrate_canonical_form(self.sub9_asym)

    def time_automorphisms_12u_ring(self) -> None:
        automorphism.substrate_automorphisms(self.sub12_ring)

    def time_automorphisms_20u_ring(self) -> None:
        automorphism.substrate_automorphisms(self.sub20_ring)

    def time_are_structures_isomorphic_grid3(self) -> None:
        automorphism.are_structures_isomorphic(self.ces_grid3, self.ces_grid3_permuted)


class TopologyAndTimescale:
    """Connectivity predicates, pure-Python graph topology, timescale, and examples."""

    def setup(self) -> None:
        self.ring50_cm = (_ring_weights(50) != 0).astype(int)
        block = np.ones((8, 8), dtype=int)
        self.block16_cm = np.block(
            [[block, np.zeros((8, 8), dtype=int)], [np.zeros((8, 8), dtype=int), block]]
        )
        self.sub20_ring = sg.build_substrate("ising", _ring_weights(20), temperature=1.0)
        self.grid3 = examples.grid3_substrate()
        # Independent 4-node Markov chain (remains CI across Markov powers).
        probs = np.array([0.7, 0.8, 0.65, 0.75])[:, None, None, None, None]
        states = np.indices((2,) * 4, dtype=np.float64)
        self.indep_4u_tpm = np.moveaxis(np.where(states == 1, probs, 1.0 - probs), 0, -1)

    def time_connectivity_is_strong_50u(self) -> None:
        connectivity.is_strong(self.ring50_cm)

    def time_connectivity_irreducibility_16u(self) -> None:
        units = tuple(range(16))
        test = connectivity.irreducibility_test(self.block16_cm, Direction.EFFECT, units)
        test(units)

    def time_graph_topology_pure_20u(self) -> None:
        graph.is_strongly_connected(self.sub20_ring)
        graph.strongly_connected_components(self.sub20_ring)
        graph.is_dag(self.sub20_ring)
        graph.in_degree(self.sub20_ring)
        graph.out_degree(self.sub20_ring)

    def time_graph_dbn_dict_grid3(self) -> None:
        graph.substrate_to_dbn_dict(self.grid3)

    def time_timescale_run_tpm_2step(self) -> None:
        timescale.run_tpm(self.indep_4u_tpm, 2)

    def time_election_example_construction(self) -> None:
        examples.ac_2019_three_candidate_election_substrate()
