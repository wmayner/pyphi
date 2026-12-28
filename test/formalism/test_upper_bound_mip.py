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
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import TotalCut
from test.conftest import IIT_4_CONFIG
from test.example_substrates import majority_ring_substrate as _majority_ring_substrate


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
            pytest.raises(ConfigurationError, match=r"accepts \['EXACT'\]"),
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


def test_two_ternary_units_find_the_exhaustive_cut_and_use_trits():
    # For two units the seeds include every directed split. The winner
    # severs one ternary source, whose capacity is log2(3) bits.
    sub = _mixed_alphabet_substrate((3, 3), seed=0)
    state = (0, 0)
    with config.override(
        **presets.iit4_2023,
        system_partition_include_total=True,
        shortcircuit_sia=False,
        progress_bars=False,
    ):
        exact = pyphi.analyze(sub, state, compute="sia")
        with config.override(mip_search="UPPER_BOUND"):
            measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
            result = _upper_bound_mip.factored_sia(
                pyphi.System(sub, state),
                system_measure=measure,
                specification_measure=measure.partition_measure or measure,
                directions=Direction.both(),
            )
    assert result is not None and result.phi > 0
    assert result.partition == exact.partition
    assert result.normalized_phi == pytest.approx(exact.normalized_phi, abs=1e-13)
    assert result.normalized_phi == pytest.approx(result.phi / math.log2(3), abs=1e-13)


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


def _rare_cycle(a: int, b: int, k: int) -> pyphi.System:
    """Unit i turns on with probability (a or b) * 2**-k given its predecessor."""
    p = np.array([a, b]) * 2.0**-k
    table = np.stack([1 - p, p], axis=1)
    sub = pyphi.Substrate.from_factors([table] * 3, parents=[(2,), (0,), (1,)])
    return pyphi.System(sub, (1, 1, 1))


@pytest.mark.parametrize("weight", [0, 2])
def test_sparse_cause_selectivity_preserves_positive_likelihoods(monkeypatch, weight):
    # Use the sparse evaluation on a three-unit cycle. The likelihood of
    # all ON is (weight * 2**-400)**3, but its posterior is order one
    # unless an ON input actually makes the transition impossible.
    from pyphi.core import repertoire_algebra as ra
    from pyphi.formalism.iit4 import _kernels

    monkeypatch.setattr(_upper_bound_mip, "_DENSE_CAUSE_CACHE_LIMIT", 0)
    with IIT_4_CONFIG:
        system = _rare_cycle(1, weight, 400)
        if weight == 0:
            # The intact cell proves impossibility even if the normalizer
            # would require a table beyond the elimination limit.
            def forbidden(*args, **kwargs):
                pytest.fail("an impossible history needs no posterior table")

            monkeypatch.setattr(ra, "contract_log_posteriors", forbidden)
            monkeypatch.setattr(ra, "repertoire", forbidden)
            assert (
                _upper_bound_mip._cause_selectivity_factored(
                    system.unit_indices, _kernels.factor_tables(system), (1, 1, 1)
                )
                == 0.0
            )
        ev = _upper_bound_mip._SparseSystemEvaluator(
            system, {Direction.CAUSE: (1, 1, 1)}
        )
        cut = [0b110, 0, 0]
        sel, _, _ = ev.eval_direction_cut(Direction.CAUSE, cut)
        _, phi = ev.eval_severed(cut)
    expected = (weight / (1 + weight)) ** 3
    assert sel == pytest.approx(expected, abs=1e-13, rel=0)
    assert phi == pytest.approx(expected * math.log2(4 / 3), abs=1e-13, rel=0)


@pytest.mark.parametrize(("a", "b", "k"), [(0, 1, 1074), (1, 2, 359), (1, 2, 1074)])
def test_factored_cause_score_keeps_subnormal_ratios(a, b, k):
    # In the first cycle each severed input gives a mean of 2**-1075.
    # In the second the intact and winning cut probabilities both round
    # to 2**-1074, although their ratio is 16/9. In the third, the mean
    # alone rounds to the same value as the intact factor.
    gid = generalized_intrinsic_difference
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND"):
        system = _rare_cycle(a, b, k)
        result = _upper_bound_mip.factored_sia(
            system,
            system_measure=gid,
            specification_measure=gid,
            directions=[Direction.CAUSE],
        )
    # The best directed cut severs two cycle edges among five links.
    expected = (b / (a + b)) ** 3 * math.log2(2 * b / (a + b))
    assert result is not None
    assert result.partition.num_connections_cut() == 5
    assert float(result.phi) == pytest.approx(2 * expected, abs=1e-14, rel=0)


@pytest.mark.parametrize("delta", [0.0, 2.0**-45, 2.0**-39, -(2.0**-39)])
def test_factored_cause_opposing_likelihoods(delta):
    """Two histories have likelihoods 2**-739 and (1 + delta) * 2**-739."""
    from pyphi.formalism import iit4
    from pyphi.formalism.iit4 import _kernels

    n = 25
    # The first three units read x. An AND and the remaining copy gates
    # pin every other input to 1. Every nonzero cell is normal.
    pins = np.zeros((2, 2, 2))
    pins[1, 1, 1] = 1.0
    p = [
        np.array([2.0**-23, 1.0]),
        np.array([2.0**-716, 1.0]),
        np.array([1.0, (1 + delta) * 2.0**-739]),
        pins,
    ]
    factors = [np.stack([1 - f, f], axis=-1) for f in p] + [np.eye(2)] * (n - 4)
    parents = [(0,)] * 3 + [(1, 2, 3)] + [(i,) for i in range(4, n)]
    substrate = pyphi.Substrate.from_factors(factors, parents=parents)
    state = (1,) * n
    with IIT_4_CONFIG, config.override(precision=13, mip_search="UPPER_BOUND"):
        pyphi.estimate_analysis(substrate, state, compute="sia")
        system = pyphi.System(substrate, state)
        units = system.unit_indices
        tables = _kernels.factor_tables(system)
        result = _upper_bound_mip._exact_cause_specification_factored(
            units, tables, system.unit_labels
        )
        assert result is not None
        spec, sel, _, _, certified = result
        p_on = (1 + delta) / (2 + delta)
        p_best = max(1 - p_on, p_on)
        assert sel == pytest.approx(p_best, rel=0, abs=1e-15)
        assert _upper_bound_mip._cause_selectivity_factored(
            units, tables, state
        ) == pytest.approx(p_on, rel=0, abs=1e-15)

        def public():
            return iit4.system_intrinsic_specification(
                system,
                directions=(Direction.CAUSE,),
                specification_measure=generalized_intrinsic_difference,
            ).cause

        if abs(delta) <= 2.0**-45:
            assert not certified
            if delta == 0:
                assert spec.intrinsic_specification == 12.0
                assert spec.runner_up_intrinsic_specification == 12.0
            # The exact public entry point requires the whole family.
            with pytest.raises(ValueError, match="infeasible"):
                public()
        else:
            assert certified
            cause = public()
            assert cause.state == (int(delta > 0), *state[1:])
            assert len(cause.ties) == 1 and cause.ties[0] is cause


@pytest.mark.parametrize("p", [1.0, math.nextafter(1.0, 0.0)])
def test_factored_cause_reports_the_intact_likelihood(p):
    # The all-ON cause has one likelihood p and 24 unit likelihoods.
    # Recovering their product from the normalized posterior and its
    # normalizer can overshoot 1. Clipping would lose the adjacent value.
    n = 25
    parents = [((i - 1) % n,) for i in range(n)]
    on = np.array([19 / 256, 1.0])
    table = np.stack([1 - on, on], axis=-1)
    first = table.copy()
    first[1] = [1 - p, p]
    sub = pyphi.Substrate.from_factors([first] + [table] * (n - 1), parents=parents)
    state = (1,) * n
    directions = (Direction.CAUSE,)
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND"):
        pyphi.estimate_analysis(sub, state, compute="sia")
        system = pyphi.System(sub, state)
        auto = system.sia(directions=directions)
        replay = system.sia(system_state=auto.system_state, directions=directions)
    assert auto.system_state.cause.state == state
    assert auto.system_state.cause.repertoire.item() == p
    assert auto.cause.repertoire == replay.cause.repertoire == p


def test_factored_cause_without_supported_histories_is_uncertified():
    from pyphi.formalism.iit4 import _kernels

    # Only this treatment of the background accepts a state without a predecessor.
    with (
        IIT_4_CONFIG,
        config.override(
            validate_system_states=False,
            background_conditioning="CONDITION_CURRENT_STATE",
        ),
    ):
        system = _rare_cycle(0, 0, 1)
        result = _upper_bound_mip._exact_cause_specification_factored(
            system.unit_indices, _kernels.factor_tables(system), system.unit_labels
        )
    assert result is not None
    spec, sel, log_p, _, certified = result
    assert not certified and not spec.ties
    assert sel == 0.0 and log_p == -math.inf


def test_system_mip_upper_bound_lifts_20_unit_cap_without_dense_repertoire():
    from pyphi.core import repertoire_algebra as ra
    from pyphi.formalism.iit4 import _kernels

    # Factored cause-selectivity parity on both binary and mixed-alphabet systems.
    for sub, state in [
        (examples.iit4_2023_fig7_substrate(), (0, 0, 0, 0, 0)),
        (_mixed_alphabet_substrate((2, 3, 2, 2)), (0, 1, 0, 1)),
    ]:
        sys_small = pyphi.System(sub, state)
        units = sys_small.unit_indices
        tables = _kernels.factor_tables(sys_small)
        expected = float(
            ra.repertoire(sys_small, Direction.CAUSE, units, units).squeeze()[state]
        )
        got = _upper_bound_mip._cause_selectivity_factored(units, tables, state)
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
# Mechanism MIP and CES upper bounds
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


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
@pytest.mark.parametrize("n", [5, 9])
def test_cause_upper_bound_splits_receivers_even_on_tied_blocks(preset, n):
    x = np.arange(1 << n)
    if n == 5:
        # All 30 legal mixtures of masks 2 and 4 tie. Keeping mask 2
        # everywhere would have the same score but an illegal partition.
        on = 0.5 + (x != 0) / 64 + ((x & 6) == 6) / 4
        mechanism = tuple(range(n))
        minimum = 0.0005154765883176474
    else:
        # Of 3**9 disjoint mask pairs, only (6, 8) and (8, 6) minimize.
        # The illegal pair (6, 6) understates the true minimum.
        both = ((x & 8) != 0) & np.isin(x & 6, [2, 4])
        on = np.select(
            [x == 0, x == 8, np.isin(x, [2, 4, 6]), both],
            [0.5, 0.5419744040113557, 0.5856670596355638, 0.5391635704451019],
            default=0.500010576474754,
        )
        mechanism = (0, 1)
        minimum = 5.297148207918032e-7

    sub = pyphi.Substrate(np.tile(on[:, None], (1, n)))
    purview = tuple(range(n))
    with config.override(**preset, parallel=False, precision=13):
        exact = pyphi.System(sub, (0,) * n).find_mip(Direction.CAUSE, mechanism, purview)
        with config.override(mip_search="UPPER_BOUND"):
            mip = pyphi.System(sub, (0,) * n).find_mip(
                Direction.CAUSE, mechanism, purview
            )

    assert all(p.mechanism != mechanism or not p.purview for p in mip.partition)
    assert mip.normalized_phi >= exact.normalized_phi
    assert mip.normalized_phi == pytest.approx(minimum, abs=1e-13)


@pytest.mark.parametrize(("receivers", "sources"), [(14, 1), (9, 2)])
def test_cause_upper_bound_can_keep_every_source_with_the_other_receivers(
    receivers, sources
):
    # Each receiver is likeliest at all ON. Only the last one depends
    # weakly on the sources. Removing all its inputs is cheaper per link
    # than removing even one source from the other receivers.
    mechanism = tuple(range(receivers))
    purview = tuple(range(sources))
    state = (1,) * receivers
    ratios = [0.25] * (receivers - 1) + [63 / 64]
    factors = []
    for ratio in ratios:
        on = np.full((2,) * sources, 0.75 * ratio)
        on[(1,) * sources] = 0.75
        factors.append(np.stack([1 - on, on], axis=-1))
    sub = pyphi.Substrate.from_factors(factors, parents=[purview] * receivers)
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND", precision=13):
        pyphi.estimate_analysis(sub, state, subset=purview, compute="sia")
        result = pyphi.System(sub, state).find_mip(Direction.CAUSE, mechanism, purview)

    other = 2**sources - 1
    posterior = 1 / (1 + other * math.prod(ratios))
    expected = posterior * math.log2((1 + other) / (1 + other * ratios[-1]))
    assert result.normalized_phi == pytest.approx(expected / sources, rel=0, abs=1e-13)
    assert any(
        part.mechanism == mechanism[:-1] and part.purview == purview
        for part in result.partition
    )


@pytest.mark.parametrize(
    ("weak", "bridge", "cut_weak"),
    [(31 / 32, 0.73373499531999, True), (63 / 64, 0.86317043984863, False)],
)
def test_cause_upper_bound_is_invariant_to_a_common_likelihood_scale(
    weak, bridge, cut_weak
):
    # Copies force posterior one. The split cuts nine links, isolating
    # the weak receiver cuts two. Their normalized losses differ by
    # 1.024 and 0.977 times the tolerance, respectively. Within tolerance
    # the split wins on raw loss. Scaling the bridge cancels in both.
    m = tuple(range(9))
    z = (0, 1)
    state = (1,) * len(m)
    parents = [(0,), z, *((i % 2,) for i in m[2:])]
    expected = -math.log2(weak if cut_weak else (1 + bridge) / 2)
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND", precision=13):
        for scale in (1.0, 2.0**-900):
            on = [
                np.array([2 * weak - 1, 1.0]) / 2,
                np.array([[0.25, 0.25], [bridge, 1.0]]) * (scale / 2),
                *(np.array([0.0, 0.5]) for _ in m[2:]),
            ]
            sub = pyphi.Substrate.from_factors(
                [np.stack([1 - p, p], axis=-1) for p in on], parents=parents
            )
            pyphi.estimate_analysis(sub, state, subset=z, compute="sia")
            result = pyphi.System(sub, state).find_mip(Direction.CAUSE, m, z)
            assert result.phi == pytest.approx(expected, rel=0, abs=1e-13)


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


def test_mechanism_upper_bound_beyond_exact_search_limit(monkeypatch):
    """Exercise the first size above the exact separable search limit."""
    from pyphi.formalism import queries
    from pyphi.formalism.iit4 import _separable_mip

    def no_scalar(*args, **kwargs):
        pytest.fail("The upper-bound search fell back to exhaustive enumeration.")

    monkeypatch.setattr(queries, "_find_mip_single_state", no_scalar)
    n = _separable_mip.MAX_SOURCES + 1
    sub = _majority_ring_substrate(n)
    sys_obj = pyphi.System(sub, (1,) * n)
    units = tuple(range(n))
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


# ---------------------------------------------------------------------------
# Factored system-state & SIA for large sparse systems (> 2**24 states)
# ---------------------------------------------------------------------------


def _noisy_copy_cycle_substrate(n: int, eps: float = 0.002) -> pyphi.Substrate:
    """Sparse 2-input cycle with strong unique cause & effect specified states."""
    parents = [tuple(sorted({(i - 1) % n, (i + 1) % n})) for i in range(n)]
    factors = []
    for i, ps in enumerate(parents):
        prev_pos = ps.index((i - 1) % n)
        tbl = np.zeros((2, 2, 2), dtype=float)
        for a in (0, 1):
            for b in (0, 1):
                vals = (a, b)
                p1 = (1.0 - eps) if vals[prev_pos] == 1 else eps
                if a == b:
                    p1 = min(
                        1.0 - eps / 5.0,
                        max(eps / 5.0, p1 + (0.005 if vals[prev_pos] == 1 else -0.005)),
                    )
                tbl[a, b] = [1.0 - p1, p1]
        factors.append(tbl)
    return pyphi.Substrate.from_factors(factors, parents=parents)


@pytest.mark.parametrize("n", [25, 66])
def test_replay_factored_system_state_without_dense_repertoires(monkeypatch, n):
    """Supplying s* skips state search and keeps the sparse cut value and cap."""
    from pyphi.core import repertoire_algebra as ra

    def forbidden(*args, **kwargs):
        pytest.fail("a supplied state requested a joint repertoire or a new state")

    sub = _noisy_copy_cycle_substrate(n)
    state = (1,) * n
    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND"):
        pyphi.estimate_analysis(sub, state, compute="sia")
        system = pyphi.System(sub, state)
        original = system.sia()
        monkeypatch.setattr(
            _upper_bound_mip, "_exact_cause_specification_factored", forbidden
        )
        monkeypatch.setattr(
            _upper_bound_mip, "_effect_specification_factored", forbidden
        )
        monkeypatch.setattr(ra, "forward_repertoire", forbidden)
        monkeypatch.setattr(ra, "repertoire", forbidden)
        monkeypatch.setattr(ra, "compact_repertoire", forbidden)
        monkeypatch.setattr(pyphi.System, "forward_repertoire", forbidden)
        replay = system.sia(system_state=original.system_state)

    assert original.specified_state_certified is True
    assert replay.specified_state_certified is None
    assert replay.system_state is original.system_state
    assert replay.partition == original.partition
    assert original.phi > 0.0
    assert replay.phi == pytest.approx(original.phi, abs=1e-13, rel=0)
    assert replay.normalized_phi == pytest.approx(
        original.normalized_phi, abs=1e-13, rel=0
    )
    assert replay.intrinsic_differentiation == pytest.approx(
        original.intrinsic_differentiation, abs=1e-13, rel=0
    )


def test_replay_factored_supplied_alternative(monkeypatch):
    """One prescribed cause differs from the maximizer, even at very low scale."""
    from dataclasses import replace

    with IIT_4_CONFIG, config.override(mip_search="UPPER_BOUND", shortcircuit_sia=False):
        system = _rare_cycle(1, 2, 400)
        directions = (Direction.CAUSE,)
        monkeypatch.setattr(_upper_bound_mip, "DENSE_STATE_LIMIT", 1)
        best = system.sia(directions=directions).system_state
        assert best.cause.state == (1, 1, 1)
        other = replace(best.cause, state=(0, 1, 1), _ties=())
        supplied = replace(best, cause=other)
        replay = system.sia(system_state=supplied, directions=iter(directions))

    assert replay.system_state.cause is other
    assert replay.specified_state_certified is None
    assert replay.cause.selectivity == pytest.approx(4 / 27, rel=0, abs=1e-13)
    assert replay.intrinsic_differentiation[Direction.CAUSE] == pytest.approx(
        -math.log2(4 / 27), rel=0, abs=1e-13
    )


def test_over_limit_posterior_does_not_retry_a_dense_repertoire(monkeypatch):
    from pyphi.core import repertoire_algebra as ra

    def forbidden(*args, **kwargs):
        pytest.fail("elimination limit led to an even larger dense array")

    monkeypatch.setattr(_upper_bound_mip, "_DENSE_CAUSE_CACHE_LIMIT", 0)
    monkeypatch.setattr(ra, "contract_log_posteriors", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ra, "repertoire", forbidden)
    with IIT_4_CONFIG, pytest.raises(ValueError, match="elimination"):
        _upper_bound_mip._SparseSystemEvaluator(
            _rare_cycle(1, 2, 400), {Direction.CAUSE: (1, 1, 1)}
        )


def test_iter_top_product_states_exact_descending_order_no_duplicates():
    rng = np.random.default_rng(7)
    qs = [
        rng.dirichlet([1.0, 2.0]),
        rng.dirichlet([3.0, 1.0, 0.5]),
        np.array([0.8, 0.2]),
        np.array([0.5, 0.3, 0.2, 0.0]),  # includes a 0-prob state
    ]
    with np.errstate(divide="ignore"):
        log_qs = [np.log(q) for q in qs]

    expected = []
    for s0 in range(2):
        for s1 in range(3):
            for s2 in range(2):
                for s3 in range(4):
                    lp = float(
                        log_qs[0][s0] + log_qs[1][s1] + log_qs[2][s2] + log_qs[3][s3]
                    )
                    if math.isfinite(lp):
                        expected.append((lp, (s0, s1, s2, s3)))
    expected.sort(key=lambda item: item[0], reverse=True)

    got = list(_upper_bound_mip._iter_top_product_states(log_qs, max_yield=100))
    assert len(got) == len(expected)
    assert len({st for _, st in got}) == len(expected)
    for (lp_g, _), (lp_e, _) in zip(got, expected, strict=True):
        assert math.isclose(lp_g, lp_e, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_factored_sia_matches_dense_upper_bound_sia(preset):
    """Factored SIA reproduces dense upper-bound SIA to machine epsilon on both
    binary and mixed-alphabet systems under 2023 and 2026 formalisms."""
    cases = [
        (examples.iit4_2023_fig7_substrate(), (0, 0, 0, 0, 0)),
        (_mixed_alphabet_substrate((2, 3, 2, 2)), (0, 1, 0, 1)),
    ]
    for sub, state in cases:
        with config.override(**preset, mip_search="UPPER_BOUND", progress_bars=False):
            dense_ub = pyphi.analyze(sub, state, compute="sia")
            sys_obj = pyphi.System(sub, state)
            sm = resolve_system_measure(config.formalism.iit.system_phi_measure)
            apply_cap = bool(
                getattr(sm, "applies_intrinsic_information_requirement", False)
            )
            fact = _upper_bound_mip.factored_sia(
                sys_obj,
                system_measure=sm,
                specification_measure=sm.partition_measure or sm,
                directions=Direction.both(),
            )
            if apply_cap and fact is not None:
                from pyphi.formalism import iit4

                fact = iit4._apply_ii_cap(
                    fact, iit4._alphabet_sizes_unless_binary(sys_obj)
                )
        assert fact is not None
        assert fact.specified_state_certified is True
        assert fact.partition_margin is None
        assert math.isclose(
            float(fact.phi), float(dense_ub.phi), rel_tol=1e-11, abs_tol=1e-11
        )
        assert math.isclose(
            float(fact.normalized_phi),
            float(dense_ub.normalized_phi),
            rel_tol=1e-11,
            abs_tol=1e-11,
        )
        assert "certified exact s*" in str(fact)
        assert "factored s* certified exact" in str(fact.explain())


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
@pytest.mark.parametrize("steps", [2, 3])
@pytest.mark.parametrize("stop", ["exhausted", "bound", "budget"])
def test_factored_effect_retains_a_close_competitor(preset, steps, stop):
    # In pop order, state 1 beats state 0 within tolerance. State 2
    # then replaces 0. Its closest competitor is still 1.
    from pyphi.formalism.iit4 import _kernels

    n = 24 if stop == "exhausted" else 3
    p = 1 / 4 if stop == "exhausted" else 5 / 16
    dx = (6 if n == 24 else 1) * 2**-20
    a = 3 / 16
    other = [a, a - dx, a - steps * dx, 1 - 3 * a + (steps + 1) * dx]
    factors = [
        np.array([[p, p, p, 1 - 3 * p], other]),
        np.eye(2)[[0, 1, 1, 1]],
        *(np.eye(2) for _ in range(n - 2)),
    ]
    parents = [((i - 1) % n,) for i in range(n)]
    sub = pyphi.Substrate.from_factors(factors, parents=parents)
    with config.override(
        **preset, mip_search="UPPER_BOUND", precision=6, parallel=False
    ):
        system = pyphi.System(sub, (0,) * n)
        if stop == "exhausted":
            sia = system.sia()
            effect = sia.system_state.effect
            certified = sia.specified_state_certified
        else:
            # The fourth state's upper bound is 1/4. Inspect it either
            # at the budget limit or during ordinary best-first search.
            result = _upper_bound_mip._effect_specification_factored(
                system.unit_indices,
                _kernels.factor_tables(system),
                system.unit_labels,
                max_pops=3 if stop == "budget" else 4,
            )
            assert result is not None
            effect, *_, certified = result

    # At (i, 0, ..., 0) the unconstrained mass is (p + other[i]) / 2**(n+1).
    scores = [p * (n + math.log2(2 * p / (p + x))) for x in other[:3]]
    assert math.isclose(scores[0], scores[1], rel_tol=1e-6, abs_tol=1e-6)
    assert not math.isclose(scores[0], scores[2], rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(scores[1], scores[2], rel_tol=1e-6, abs_tol=1e-6) == (steps == 2)
    assert effect.state == (2,) + (0,) * (n - 1)
    assert effect.intrinsic_specification == pytest.approx(scores[2], abs=1e-13)
    assert certified is (steps == 3)
    if steps == 2:
        assert effect.runner_up_state is None
        assert effect.state_margin is None
    else:
        assert effect.runner_up_state == (1,) + (0,) * (n - 1)
        assert effect.state_margin == pytest.approx(scores[2] - scores[1], abs=1e-13)


def test_factored_effect_uncertified_flag_when_budget_hit():
    """When A* hits its budget on a noisy system, certified is False and surfaced."""
    from pyphi.formalism.iit4 import _kernels

    sub = _majority_ring_substrate(8, beta=0.2)
    sys_obj = pyphi.System(sub, (1,) * 8)
    tables = _kernels.factor_tables(sys_obj)
    res = _upper_bound_mip._effect_specification_factored(
        sys_obj.unit_indices, tables, sys_obj.unit_labels, max_pops=1
    )
    assert res is not None
    _spec, _sel, _lp, _idiff, certified = res
    assert certified is False


def test_end_to_end_factored_upper_bound_sia_past_64_units(tmp_path):
    """End-to-end ``pyphi.analyze(..., compute='sia')`` reaches 70+ sparse units
    (past both the 2**24 dense repertoire limit and NumPy's 64-axis cap),
    with certified exact s*, compact display, pandas export, and save/load."""
    sub = _noisy_copy_cycle_substrate(70, eps=0.002)
    state = (1,) * 70
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        sia70 = pyphi.analyze(sub, state, compute="sia")

    assert isinstance(sia70.partition, DirectedSetPartition)
    assert sia70.specified_state_certified is True
    for spec in (sia70.system_state.cause, sia70.system_state.effect):
        assert len(spec.ties) == 1 and spec.ties[0] is spec
    assert sia70.partition_margin is None
    assert float(sia70.phi) > 0.0
    assert float(sia70.normalized_phi) > 0.0
    assert "certified exact s*" in str(sia70)
    assert len(str(sia70)) < 15_000
    assert "factored s* certified exact" in str(sia70.explain())
    # Pandas export and msgpack round-trip work cleanly on 0-D scalar repertoires
    _ = sia70.system_state.cause.to_pandas()
    path = tmp_path / "sia70.msgpack"
    pyphi.save(sia70, path)
    assert pyphi.load(path) == sia70


def test_large_noisy_system_with_a_very_small_phi():
    """Intrinsic information of 2e-15 is a cause and an effect, and φₛ is positive."""
    n, p = 60, 0.55
    copy = np.array([[p, 1 - p], [1 - p, p]])
    ring = pyphi.Substrate.from_factors(
        [copy] * n, parents=[((i - 1) % n,) for i in range(n)]
    )
    with config.override(
        **presets.iit4_2023, mip_search="UPPER_BOUND", progress_bars=False
    ):
        sia = pyphi.System(ring, (0,) * n).sia()
    assert not sia.reasons
    of_one_connection = p**n * math.log2(p / 0.5)
    assert float(sia.phi) >= of_one_connection * (1 - 1e-9)


def test_compact_factor_tables_respect_sparse_cm():
    """Compact-factor fast path drops non-``cm`` parent axes identically to Node."""
    from pyphi.formalism.iit4 import _kernels

    sub = examples.basic_substrate()
    sys_obj = pyphi.System(sub, (1, 0, 0))
    tables = _kernels.factor_tables(sys_obj)
    for u in sys_obj.unit_indices:
        node = sys_obj._index2unit[u]
        expected_inps = tuple(
            i for i in sys_obj.unit_indices if node.effect_marginal.shape[i] != 1
        )
        assert tables.effect_inputs[u] == expected_inps
        assert tables.cause_inputs[u] == expected_inps
        np.testing.assert_allclose(
            tables._effect[u],
            node.effect_marginal.reshape(tables._effect[u].shape),
            rtol=1e-13,
            atol=1e-13,
        )


@pytest.mark.parametrize("bg", ["CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"])
def test_factored_sia_matches_dense_on_proper_subsystems_with_background(bg):
    """Factored SIA matches dense UB SIA on contiguous and non-contiguous subsets."""
    from pyphi.formalism import iit4

    sub = examples.iit4_2023_fig7_substrate()
    state = (0, 0, 0, 0, 0)
    for subset in ((0, 1, 2, 3), (0, 2, 4)):
        with config.override(
            **presets.iit4_2026,
            background_conditioning=bg,
            mip_search="UPPER_BOUND",
            progress_bars=False,
        ):
            sys_sub = pyphi.System(sub, state, subset=subset)
            dense_ub = sys_sub.sia()
            sm = resolve_system_measure(config.formalism.iit.system_phi_measure)
            fact = _upper_bound_mip.factored_sia(
                sys_sub,
                system_measure=sm,
                specification_measure=sm.partition_measure or sm,
                directions=Direction.both(),
            )
            assert fact is not None
            fact = iit4._apply_ii_cap(fact, iit4._alphabet_sizes_unless_binary(sys_sub))
        assert fact.specified_state_certified is True
        assert math.isclose(
            float(fact.phi), float(dense_ub.phi), rel_tol=1e-11, abs_tol=1e-11
        )


def test_factored_sia_adversarial_random_soundness_and_certified_runner_up():
    """Stress-test factored SIA on 25 randomized systems (zeros, k-ary, noisy):
    certified ``s*`` and any reported runner-up must match exact values, and
    normalized φ must never violate the exact upper bound."""
    from pyphi.formalism import iit4

    rng = np.random.default_rng(2026)
    for trial in range(25):
        n = int(rng.integers(3, 6))
        sizes = (
            tuple(int(x) for x in rng.choice([2, 2, 3], size=n))
            if trial % 4 == 0
            else (2,) * n
        )
        parents = []
        factors = []
        for u in range(n):
            ps = tuple(sorted({(u - 1) % n, u, (u + 1) % n}))
            parents.append(ps)
            in_shape = tuple(sizes[p] for p in ps)
            alpha = 0.3 if trial % 5 == 0 else (5.0 if trial % 5 == 1 else 0.8)
            arr = rng.dirichlet(np.full(sizes[u], alpha), size=in_shape)
            if trial % 5 == 0:
                arr[arr < 0.08] = 0.0
                sums = arr.sum(axis=-1, keepdims=True)
                zero_rows = sums[..., 0] == 0
                if np.any(zero_rows):
                    arr[zero_rows, 0] = 1.0
                    sums = arr.sum(axis=-1, keepdims=True)
                arr /= sums
            factors.append(arr)
        sub = pyphi.Substrate.from_factors(factors, parents=parents)
        state = tuple(int(rng.integers(0, s)) for s in sizes)
        try:
            sys_obj = pyphi.System(sub, state)
        except Exception:
            continue
        with config.override(**presets.iit4_2023, progress_bars=False):
            exact = sys_obj.sia()
            with config.override(mip_search="UPPER_BOUND"):
                sm = resolve_system_measure(config.formalism.iit.system_phi_measure)
                fact = _upper_bound_mip.factored_sia(
                    sys_obj,
                    system_measure=sm,
                    specification_measure=sm.partition_measure or sm,
                    directions=Direction.both(),
                )
            assert fact is not None
            if fact.specified_state_certified:
                for d in Direction.both():
                    ex_s = exact.system_state[d]
                    fa_s = fact.system_state[d]
                    assert math.isclose(
                        float(ex_s.intrinsic_specification),
                        float(fa_s.intrinsic_specification),
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                    if (
                        fa_s.runner_up_intrinsic_specification is not None
                        and ex_s.runner_up_intrinsic_specification is not None
                    ):
                        assert math.isclose(
                            float(fa_s.runner_up_intrinsic_specification),
                            float(ex_s.runner_up_intrinsic_specification),
                            rel_tol=1e-9,
                            abs_tol=1e-9,
                        )
                assert float(fact.normalized_phi) >= float(exact.normalized_phi) - 1e-9
                if not isinstance(fact, iit4.NullSystemIrreducibilityAnalysis):
                    re_eval = evaluate_system_partition(
                        fact.partition, sys_obj, fact.system_state, system_measure=sm
                    )
                    assert math.isclose(
                        float(re_eval.phi), float(fact.phi), rel_tol=1e-9, abs_tol=1e-9
                    )


def test_incremental_delta_scoring_matches_full_eval_severed():
    """Incremental ``eval_delta`` + ``cap_from_moments`` must reproduce full
    ``eval_severed`` across direction flips, relocations, splits, and merges
    on both binary and mixed-alphabet systems with zero-probability factors."""
    for sub, state in [
        (examples.iit4_2023_fig7_substrate(), (0, 0, 0, 0, 0)),
        (_mixed_alphabet_substrate((2, 3, 2, 2)), (0, 1, 0, 1)),
    ]:
        sys_obj = pyphi.System(sub, state)
        spec_states = {Direction.CAUSE: state, Direction.EFFECT: state}
        ev = _upper_bound_mip._SparseSystemEvaluator(sys_obj, spec_states)
        n = ev.n
        tol = 1e-12
        starts = [
            ([1 << u for u in range(n)], [0 if u % 2 == 0 else 1 for u in range(n)]),
            ([0b0011, ((1 << n) - 1) ^ 0b0011], [2, 1]),
        ]
        for blocks, dirs in starts:
            st = _upper_bound_mip._PartitionEvalState(ev, list(blocks), list(dirs))
            cap_closed = ev.cap_from_moments(st.c_eff, st.e_weight, st.s_diag)
            cap_full = ev._capacity(_upper_bound_mip._blocks_to_severed(blocks, dirs, n))
            assert math.isclose(cap_closed, cap_full, rel_tol=1e-12, abs_tol=1e-12)
            # Every winning incremental move must match full eval_severed exactly
            worst_key = (math.inf, math.inf, math.inf)
            for fn in (
                _upper_bound_mip._best_flip_move,
                _upper_bound_mip._best_relocate_or_split_move,
                _upper_bound_mip._best_merge_move,
            ):
                mv = fn(ev, st, worst_key, tol)
                if mv is not None:
                    ck, nb, nd = mv
                    sn_ref, sp_ref = ev.eval_severed(
                        _upper_bound_mip._blocks_to_severed(nb, nd, n)
                    )
                    ck_ref = _upper_bound_mip._cut_key(sn_ref, sp_ref)
                    for a, b in zip(ck, ck_ref, strict=True):
                        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
@pytest.mark.parametrize(("beta", "expected"), [(0.2, True), (0.02, False)])
def test_factored_search_metadata_survives_save_load(beta, expected, fmt):
    from dataclasses import replace

    sub = _majority_ring_substrate(25, beta=beta)
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        sia = pyphi.analyze(sub, (1,) * 25, compute="sia")
    assert sia.specified_state_certified is expected
    loaded = pyphi.serialize.loads(pyphi.serialize.dumps(sia, format=fmt), format=fmt)
    assert loaded.specified_state_certified is expected
    assert replace(sia).specified_state_certified is expected
    assert loaded.partition_score == sia.partition_score
    assert str(loaded.explain()) == str(sia.explain())


def test_partition_score_precedes_the_requirement():
    sub = examples.iit4_2023_fig1a_substrate()
    with config.override(
        **presets.iit4_2026, mip_search="UPPER_BOUND", progress_bars=False
    ):
        result = pyphi.analyze(sub, (0, 1, 1), subset=(0, 1))
    sia = result.sia
    target = min(sia.cause.phi, sia.effect.phi) / sia.partition.max_possible_phi()
    assert sia.partition_score == pytest.approx(target)
    assert sia.partition_score > sia.normalized_phi
    assert "UPPER_BOUND" in str(result)
    assert "before the ii(s) requirement" in str(sia.explain())
