"""Tests for IIT 4.0 heuristic certified upper-bound MIP search (``mip_search='UPPER_BOUND'``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyphi
from pyphi import config
from pyphi import examples
from pyphi.conf import ConfigurationError
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _upper_bound_mip
from pyphi.formalism.iit4 import evaluate_partition as evaluate_system_partition
from pyphi.formalism.queries import evaluate_partition as evaluate_mechanism_partition
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import TotalCut


def _majority_ring_substrate(n: int, beta: float = 4.0) -> pyphi.Substrate:
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    factors = []
    for ps in parents:
        k = len(ps)
        idx = np.arange(1 << k, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(float)
        spins = 2.0 * bits - 1.0
        p1 = 1.0 / (1.0 + np.exp(-beta * spins.sum(axis=1)))
        factors.append(np.stack([1.0 - p1, p1], axis=-1).reshape((2,) * k + (2,)))
    return pyphi.Substrate.from_factors(factors, parents=parents)


def _dense_ising(
    n: int, *, ferro: bool = True, beta: float = 1.8, seed: int = 42
) -> pyphi.Substrate:
    rng = np.random.default_rng(seed)
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float)
    spins = 2.0 * bits - 1.0
    if ferro:
        weights = (1.0 + 0.2 * rng.normal(size=(n, n))) / n
    else:
        weights = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, n))
        np.fill_diagonal(weights, 0.8)
    tpm = 1.0 / (1.0 + np.exp(-beta * (spins @ weights)))
    return pyphi.Substrate(tpm, cm=np.ones((n, n), dtype=int))


def _mixed_alphabet_substrate(sizes: tuple[int, ...], seed: int = 7) -> pyphi.Substrate:
    rng = np.random.default_rng(seed)
    n = len(sizes)
    parents = [tuple(range(n)) for _ in range(n)]
    factors = []
    for k in sizes:
        raw = rng.uniform(0.05, 1.0, size=(*sizes, k))
        raw /= raw.sum(axis=-1, keepdims=True)
        factors.append(raw)
    return pyphi.Substrate.from_factors(factors, parents=parents)


# ---------------------------------------------------------------------------
# Configuration, constraints, and presets
# ---------------------------------------------------------------------------


class TestMipSearchConfig:
    def test_default_is_exact(self):
        assert config.formalism.iit.mip_search == "EXACT"
        assert config.mip_search == "EXACT"

    def test_invalid_value_rejected(self):
        with (
            pytest.raises(ConfigurationError, match="mip_search"),
            config.override(mip_search="BOGUS"),
        ):
            pass
        with (
            pytest.raises(ConfigurationError, match="mip_search"),
            config.override(mip_search=123),  # type: ignore[arg-type]
        ):
            pass
        assert config.formalism.iit.mip_search == "EXACT"

    def test_rejected_under_iit3_and_restores_state(self):
        with (
            pytest.raises(ConfigurationError, match=r"IIT 4\.0 only"),
            config.override(**presets.iit3, mip_search="UPPER_BOUND"),
        ):
            pass
        assert config.formalism.iit.mip_search == "EXACT"

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_presets_reset_mip_search_to_exact(self, preset):
        with config.override(mip_search="UPPER_BOUND"):
            assert config.mip_search == "UPPER_BOUND"
            with config.override(**preset):
                assert config.mip_search == "EXACT"


# ---------------------------------------------------------------------------
# System SIA upper-bound soundness, display, and serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "formalism_preset",
    [presets.iit4_2023, presets.iit4_2026],
    ids=["iit4_2023", "iit4_2026"],
)
@pytest.mark.parametrize(
    ("sub_fn", "state"),
    [
        (examples.iit4_2023_fig1a_substrate, (0, 1, 1)),
        (examples.iit4_2023_fig7_substrate, (0, 0, 0, 0, 0)),
        (examples.iit4_2023_fig6a_substrate, (0, 0, 0, 0, 0, 0)),
        (examples.iit4_2023_fig6d_substrate, (0, 0, 0, 0, 0, 0)),
        (lambda: _majority_ring_substrate(6), (1,) * 6),
        (lambda: _dense_ising(6, ferro=True), (1,) * 6),
        (lambda: _dense_ising(6, ferro=False, beta=1.4), (1,) * 6),
    ],
)
def test_system_sia_upper_bound_soundness(formalism_preset, sub_fn, state):
    sub = sub_fn()
    with config.override(**formalism_preset, progress_bars=False):
        exact = pyphi.analyze(sub, state, compute="sia")
        with config.override(mip_search="UPPER_BOUND"):
            ub = pyphi.analyze(sub, state, compute="sia")
            ub2 = pyphi.analyze(sub, state, compute="sia")

        assert ub == ub2  # deterministic
        assert isinstance(ub.partition, (DirectedSetPartition, TotalCut))
        assert ub.partition_margin is None
        assert ub.config is not None
        assert ub.config.formalism.iit.mip_search == "UPPER_BOUND"
        assert "UPPER_BOUND" in str(ub)
        assert "UPPER_BOUND" in str(ub.explain())

        # Re-evaluating the returned partition directly matches its reported values.
        sys_obj = pyphi.System(sub, state)
        sys_measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
        re_eval = evaluate_system_partition(
            ub.partition,
            sys_obj,
            ub.system_state,
            system_measure=sys_measure,
        )
        # Under 2023, normalized_phi is directly the cut's normalized phi, so
        # the upper-bound guarantee holds directly against exact.normalized_phi.
        if formalism_preset is presets.iit4_2023:
            assert math.isclose(
                float(re_eval.normalized_phi),
                float(ub.normalized_phi),
                rel_tol=1e-11,
                abs_tol=1e-11,
            )
            assert float(ub.normalized_phi) >= float(exact.normalized_phi) - 1e-11
        else:
            # Under 2026, compare the underlying cut's normalized phi (before
            # the Eq. 23 ii(s) cap) against the exact MIP's cut normalized phi.
            ex_re_eval = evaluate_system_partition(
                exact.partition,
                sys_obj,
                exact.system_state,
                system_measure=sys_measure,
            )
            assert (
                float(re_eval.normalized_phi) >= float(ex_re_eval.normalized_phi) - 1e-11
            )


def test_system_sia_upper_bound_kary_and_include_total():
    sub = _mixed_alphabet_substrate((2, 3, 2, 2))
    state = (0, 1, 0, 1)
    with config.override(
        **presets.iit4_2023,
        system_partition_include_total=True,
        shortcircuit_sia=False,
        progress_bars=False,
    ):
        exact = pyphi.analyze(sub, state, compute="sia")
        with config.override(mip_search="UPPER_BOUND"):
            ub = pyphi.analyze(sub, state, compute="sia")
    assert ub.partition_margin is None
    assert float(ub.normalized_phi) >= float(exact.normalized_phi) - 1e-11


def test_system_sia_upper_bound_serialization_round_trip(tmp_path):
    sub = examples.iit4_2023_fig7_substrate()
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        ub = pyphi.analyze(sub, (0, 0, 0, 0, 0), compute="sia")
    for ext in (".json", ".msgpack"):
        path = tmp_path / f"sia_ub{ext}"
        pyphi.save(ub, path)
        loaded = pyphi.load(path)
        assert loaded == ub
        assert loaded.config.formalism.iit.mip_search == "UPPER_BOUND"


def test_system_mip_upper_bound_lifts_20_unit_cap_without_dense_repertoire():
    from pyphi.core import repertoire_algebra as ra
    from pyphi.formalism.iit4 import _kernels

    # Factored cause-selectivity parity on both binary and mixed-alphabet systems.
    for sub, state in [
        (examples.iit4_2023_fig7_substrate(), (0, 0, 0, 0, 0)),
        (_mixed_alphabet_substrate((2, 3, 2, 2)), (0, 1, 0, 1)),
    ]:
        sys_small = pyphi.System(sub, state)
        units = sys_small.node_indices
        tables = _kernels.factor_tables(sys_small)
        prob = float(
            ra.forward_probability(sys_small, Direction.CAUSE, units, units, state)
        )
        expected = float(
            ra.repertoire(sys_small, Direction.CAUSE, units, units).squeeze()[state]
        )
        got = _upper_bound_mip._cause_selectivity_factored(units, tables, prob)
        assert got is not None
        assert math.isclose(got, expected, rel_tol=1e-11, abs_tol=1e-12)

    # 26-unit sparse ring (> 2**24 states): both applicability and direct
    # find_system_mip succeed without allocating a 2**26 repertoire.
    sub26 = _majority_ring_substrate(26)
    state26 = (1,) * 26
    sys26 = pyphi.System(sub26, state26)
    sys_measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
    assert _upper_bound_mip.system_applicable(
        sys26, "DIRECTED_SET_PARTITION", sys_measure, Direction.both()
    )
    part = _upper_bound_mip.find_system_mip(
        sys26, {Direction.CAUSE: state26, Direction.EFFECT: state26}
    )
    assert isinstance(part, DirectedSetPartition)
    assert part.num_connections_cut() > 0


# ---------------------------------------------------------------------------
# Mechanism MIP & CES upper-bound soundness and >9-unit reach
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", [Direction.CAUSE, Direction.EFFECT])
def test_mechanism_mip_upper_bound_soundness_and_validity(direction):
    sub = examples.iit4_2023_fig6d_substrate()
    sys_obj = pyphi.System(sub, (0, 0, 0, 0, 0, 0))
    mech = (0, 1, 2, 3, 4)
    purv = (0, 1, 2, 3, 4)  # 48,001 joint partitions (> SEARCH_ABOVE_PARTITIONS)
    with config.override(**presets.iit4_2026, progress_bars=False):
        exact = sys_obj.find_mip(direction, mech, purv)
        with config.override(mip_search="UPPER_BOUND"):
            ub = sys_obj.find_mip(direction, mech, purv)

        assert isinstance(ub.partition, JointPartition)
        assert ub.partition_margin is None
        # Validate JointPartition structure: disjoint cover of mech & purv, >=2 parts,
        # at most 1 empty-purview mechanism part, mechanism split unless purview severed.
        m_seen = sorted(u for part in ub.partition for u in part.mechanism)
        z_seen = sorted(u for part in ub.partition for u in part.purview)
        assert m_seen == list(mech)
        assert z_seen == list(purv)
        assert len(ub.partition) >= 2
        empty_z_m_parts = [p for p in ub.partition if p.mechanism and not p.purview]
        assert len(empty_z_m_parts) <= 1
        assert not any(
            set(p.mechanism) == set(mech) and bool(p.purview) for p in ub.partition
        )
        # Rigorous upper bound on normalized phi, and exact value of returned partition.
        assert float(ub.normalized_phi) >= float(exact.normalized_phi) - 1e-11
        mech_measure = resolve_mechanism_measure(
            config.formalism.iit.mechanism_phi_measure
        )
        re_eval = evaluate_mechanism_partition(
            sys_obj,
            direction,
            mech,
            purv,
            ub.partition,
            state=ub.specified_state,
            mechanism_measure=mech_measure,
        )
        assert math.isclose(
            float(re_eval.phi), float(ub.phi), rel_tol=1e-11, abs_tol=1e-11
        )


def test_mechanism_mip_upper_bound_deterministic_zero_factors():
    """Zero-valued factors (e.g. deterministic gates where total cut gives +inf)
    must never produce NaN in Dinkelbach reduced-cost differences."""
    n = 5
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    # Deterministic majority gate on 3 inputs (0.0 and 1.0 probabilities)
    idx = np.arange(8, dtype=np.uint32)
    bits = (idx[:, None] >> np.arange(3, dtype=np.uint32)) & 1
    p1 = (bits.sum(axis=1) >= 2).astype(float)
    factor = np.stack([1.0 - p1, p1], axis=-1).reshape(2, 2, 2, 2)
    sub = pyphi.Substrate.from_factors([factor] * n, parents=parents)
    sys_obj = pyphi.System(sub, (1,) * n)
    mech = purv = tuple(range(n))
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        for direction in (Direction.CAUSE, Direction.EFFECT):
            ria = sys_obj.find_mip(direction, mech, purv)
            assert not math.isnan(float(ria.phi))
            assert not math.isnan(float(ria.normalized_phi))


def test_mechanism_mip_upper_bound_reaches_ten_units():
    """``mip_search='UPPER_BOUND'`` lifts the 9-unit separable-MIP pair limit."""
    sub = _majority_ring_substrate(10)
    sys_obj = pyphi.System(sub, (1,) * 10)
    units = tuple(range(10))
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        ria = sys_obj.find_mip(Direction.EFFECT, units, units)
    assert isinstance(ria.partition, JointPartition)
    assert ria.partition_margin is None
    assert math.isfinite(float(ria.phi)) and float(ria.phi) > 0.0


def test_ces_upper_bound_accuracy_and_parallel_parity():
    sub = examples.iit4_2023_fig7_substrate()
    state = (0, 0, 0, 0, 0)
    with config.override(**presets.iit4_2026, progress_bars=False):
        exact = pyphi.analyze(sub, state, compute="ces")
        with config.override(mip_search="UPPER_BOUND", parallel=False):
            ub_seq = pyphi.analyze(sub, state, compute="ces")
        with config.override(
            mip_search="UPPER_BOUND", parallel=True, parallel_workers=2
        ):
            ub_par = pyphi.analyze(sub, state, compute="ces")
    assert len(ub_seq.distinctions) == len(exact.distinctions)
    assert math.isclose(
        float(ub_seq.distinctions.sum_phi()),
        float(exact.distinctions.sum_phi()),
        rel_tol=1e-6,
    )
    assert len(ub_par.distinctions) == len(ub_seq.distinctions)
    assert math.isclose(
        float(ub_par.distinctions.sum_phi()),
        float(ub_seq.distinctions.sum_phi()),
        rel_tol=1e-11,
    )
    assert "UPPER_BOUND" in str(ub_seq.explain())
