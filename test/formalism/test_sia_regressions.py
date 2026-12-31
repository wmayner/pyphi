"""Regression tests for IIT 4.0 SIA edge cases.

Covers single-unit systems under ``DIRECTED_BIPARTITION_CUT_ONE``, the
Eq. 14 disconnection filter for ``EDGE_CUT_BIDIRECTIONAL``, single-direction
analyses with tied specified states, the membership of ``sia.ties``, and the
determinism of the mechanism MIP under ``shortcircuit_partitions=False``.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import connectivity
from pyphi import examples
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _large_systems


@pytest.fixture(autouse=True)
def _quiet():
    with pyphi.config.override(progress_bars=False):
        yield


# ---- single-unit systems under DIRECTED_BIPARTITION_CUT_ONE ----


def test_monad_sia_under_cut_one_scheme_is_zero():
    """A single unit has no valid bipartition-of-one, so φ_s is 0 (as under
    every other scheme), not a ZeroDivisionError."""
    substrate = pyphi.Substrate(
        np.array([[0.0], [1.0]]), cm=np.array([[1]]), unit_labels=["A"]
    )
    with (
        pyphi.config.override(presets.iit4_2026),
        pyphi.config.override(system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"),
    ):
        sia = pyphi.System(substrate, (1,), subset=(0,)).sia()
    assert float(sia.phi) == 0.0


def test_single_unit_subset_sia_under_cut_one_scheme_is_zero():
    substrate = examples.basic_noisy_selfloop_substrate()
    with (
        pyphi.config.override(presets.iit4_2026),
        pyphi.config.override(system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"),
    ):
        result = pyphi.analyze(substrate, (1, 1, 0), subset=(0,), compute="sia")
    assert float(result.phi) == 0.0


# ---- Eq. 14 disconnection filter for edge-cut schemes ----


def test_edge_cut_bidirectional_mip_disconnects_the_system():
    """The MIP under EDGE_CUT_BIDIRECTIONAL must be a disconnecting cut
    (Eq. 14); grid3 is irreducible, so φ_s is positive."""
    with (
        pyphi.config.override(presets.iit4_2026),
        pyphi.config.override(system_partition_scheme="EDGE_CUT_BIDIRECTIONAL"),
    ):
        system = examples.grid3_system()
        sia = system.sia()
        assert not connectivity.is_strong(
            system.apply_partition(sia.partition).proper_cm
        )
    assert float(sia.phi) == pytest.approx(0.063699, abs=1e-5)


def test_edge_cut_all_filter_still_applies():
    with (
        pyphi.config.override(presets.iit4_2026),
        pyphi.config.override(system_partition_scheme="EDGE_CUT_ALL"),
    ):
        system = examples.grid3_system()
        sia = system.sia()
        assert not connectivity.is_strong(
            system.apply_partition(sia.partition).proper_cm
        )
    assert float(sia.phi) == pytest.approx(0.024666, abs=1e-5)


# ---- single-direction analysis with a tied specified state ----


@pytest.mark.parametrize(
    "preset_name,expected",
    [("iit4_2023", 1.5), ("iit4_2026", 1.0)],
)
def test_single_direction_sia_resolves_ties_within_that_direction(preset_name, expected):
    """xor at (0, 0, 0) has tied specified cause states; a CAUSE-only
    analysis must resolve the tie within the cause direction rather than
    raising on the empty effect-candidate set."""
    preset = getattr(presets, preset_name)
    with pyphi.config.override(preset):
        system = pyphi.System(examples.xor_substrate(), (0, 0, 0), subset=(0, 1, 2))
        sia = system.sia(directions=[Direction.CAUSE])
    assert float(sia.phi) == pytest.approx(expected)


@pytest.mark.parametrize("search", ["EXACT", "UPPER_BOUND"])
def test_sia_reuses_direction_iterators(search):
    from test.conftest import IIT_4_CONFIG

    with IIT_4_CONFIG, pyphi.config.override(mip_search=search):
        system = pyphi.System(examples.basic_substrate(), (1, 1, 0))
        expected = system.sia()
        assert system.sia(directions=iter(Direction.both())) == expected


def test_single_direction_sia_is_deterministic():
    with pyphi.config.override(presets.iit4_2026):
        system = pyphi.System(examples.xor_substrate(), (0, 0, 0), subset=(0, 1, 2))
        first = system.sia(directions=[Direction.CAUSE])
        system.clear_caches()
        second = system.sia(directions=[Direction.CAUSE])
    assert float(first.phi) == float(second.phi)
    assert first.system_state.cause.state == second.system_state.cause.state


# ---- sia.ties contains only genuinely tied readings ----


@pytest.fixture
def asymmetric_tied_state_substrate():
    """Substrate whose specified cause state ties at (1, 0, 1) but whose
    per-reading φ_s values differ, so the cascade resolves the tie at the
    Integration level."""
    tpm = np.array(
        [
            [0.9, 0.25, 0.9],
            [0.5, 0.5, 0.75],
            [0.75, 0.9, 0.9],
            [0.1, 0.5, 0.9],
            [0.25, 0.1, 0.5],
            [0.75, 0.75, 0.9],
            [0.75, 0.1, 0.9],
            [0.5, 0.9, 0.9],
        ]
    )
    return pyphi.Substrate(tpm, unit_labels=list("ABC"))


def test_sia_ties_exclude_readings_that_lost_the_cascade(
    asymmetric_tied_state_substrate,
):
    """Specified-state readings whose φ_s lost the cascade are not ties: every
    member of ``sia.ties`` must be φ-equal to the winner."""
    from pyphi import numerics

    with pyphi.config.override(presets.iit4_2026):
        sia = pyphi.System(asymmetric_tied_state_substrate, (1, 0, 1)).sia()
    assert len(sia.ties) == 1
    for tied in sia.ties:
        assert numerics.eq(float(tied.phi), float(sia.phi))
    # The tie metadata still surfaces the full tied specified-state set.
    assert len(sia.system_state.cause.ties) == 2


def test_given_states_that_tie_are_compared_without_repertoires(
    asymmetric_tied_state_substrate, monkeypatch
):
    with pyphi.config.override(presets.iit4_2026):
        system = pyphi.System(asymmetric_tied_state_substrate, (1, 0, 1))
        original = system.sia()
        monkeypatch.setattr(_large_systems, "MAX_COMPARED_STATES", 1)
        replay = system.sia(system_state=original.system_state)

    assert len(replay.system_state.cause.ties) == 2
    assert len(replay.ties) == 1
    assert replay.system_state.cause.state == original.system_state.cause.state
    assert replay.phi == pytest.approx(original.phi, abs=1e-13, rel=0)


def test_sia_ties_keep_genuinely_tied_readings():
    """xor at (0, 0, 0): both tied cause readings have equal φ_s and both
    remain in ``sia.ties``."""
    with pyphi.config.override(presets.iit4_2026):
        sia = pyphi.System(examples.xor_substrate(), (0, 0, 0)).sia()
    assert len(sia.ties) == 2
    phis = {round(float(t.phi), 12) for t in sia.ties}
    assert len(phis) == 1


def test_mechanism_mip_deterministic_without_shortcircuit():
    """With ``shortcircuit_partitions=False`` and parallel partition evaluation, the
    reported mechanism MIP must match the sequential result on every run."""
    from pyphi.partition import mechanism_partitions

    units = (0, 1, 2)
    with pyphi.config.override(presets.iit4_2026):
        system = examples.xor_system()

        def run_mip(**overrides):
            with pyphi.config.override(
                progress_bars=False, shortcircuit_partitions=False, **overrides
            ):
                # Partitions that are given are evaluated one by one.
                partitions = list(mechanism_partitions(units, units))
                return system.find_mip(
                    Direction.CAUSE, units, units, partitions=partitions
                )

        sequential = run_mip(parallel=False)
        forced = dict(pyphi.config.parallel_mechanism_partition_evaluation)
        forced.update(parallel=True, sequential_threshold=1, chunksize=1, progress=False)
        for _ in range(5):
            parallel_result = run_mip(
                parallel=True,
                parallel_backend="thread",
                parallel_mechanism_partition_evaluation=forced,
            )
            assert parallel_result.partition == sequential.partition
            assert float(parallel_result.phi) == pytest.approx(float(sequential.phi))


@pytest.mark.parametrize(
    "q, include_r, expected_phi_s, expected_distinctions, expected_big_phi",
    [
        (2, False, 2.0, 1, 4.0),
        (3, False, 3.0, 0, 0.0),
        (3, True, 4.0, 1, 1.0),
    ],
)
def test_iit4_2023_high_system_phi_with_zero_or_one_distinction(
    q, include_r, expected_phi_s, expected_distinctions, expected_big_phi
):
    """Under IIT 4.0 (2023), a system can have arbitrarily high φₛ yet specify
    zero or one congruent distinction because an incongruent mechanism effect
    must not be replaced by a weaker congruent purview.

    Background inverter B' = NOT B, hub H' = R OR ((B AND H) XOR OR_i Y_i),
    copies Y_i' = H (and optional R' = H), evaluated on S = U \\ {B} at state
    (B=1, others=0) with causal marginalization.
    """
    n = 2 + q + int(include_r)
    tpm = np.zeros((1 << n, n), dtype=float)
    for idx in range(1 << n):
        b_bit = idx & 1
        h_bit = (idx >> 1) & 1
        y_or = int(any((idx >> (2 + i)) & 1 for i in range(q)))
        r_bit = ((idx >> (2 + q)) & 1) if include_r else 0
        tpm[idx, 0] = 1 - b_bit
        tpm[idx, 1] = r_bit | ((b_bit & h_bit) ^ y_or)
        for i in range(q):
            tpm[idx, 2 + i] = h_bit
        if include_r:
            tpm[idx, 2 + q] = h_bit
    state = (1,) + (0,) * (n - 1)
    subset = tuple(range(1, n))
    with pyphi.config.override(presets.iit4_2023, parallel=False):
        system = pyphi.System(pyphi.Substrate(tpm), state, subset=subset)
        sia = system.sia()
        ces = system.ces(sia=sia)
    assert float(sia.phi) == pytest.approx(expected_phi_s, abs=1e-12)
    assert len(ces.distinctions) == expected_distinctions
    assert float(ces.big_phi) == pytest.approx(expected_big_phi, abs=1e-12)


@pytest.mark.parametrize(
    ("preset_name", "expected_phi", "expected_norm"),
    [
        ("iit4_2023", 1.489165921163, 0.744582960581),
        ("iit4_2026", 0.240588467435, 0.120294233718),
    ],
)
def test_exact_search_includes_bidirectional_cut_on_two_unit_swap(
    preset_name, expected_phi, expected_norm, monkeypatch
):
    """EXACT and UPPER_BOUND both find the bidirectional cut on this 2-unit swap."""
    from pyphi.formalism.iit4 import _upper_bound_mip
    from pyphi.partition import directed_set_partitions

    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
    eps = 0.08
    tpm = np.array(
        [
            [eps, eps],
            [eps, 1.0 - eps],
            [1.0 - eps, eps],
            [1.0 - eps, 1.0 - eps],
        ],
        dtype=float,
    )
    substrate = pyphi.Substrate(tpm)
    preset = getattr(presets, preset_name)
    with pyphi.config.override(preset, mip_search="EXACT"):
        exact = pyphi.System(substrate, (1, 0)).sia()
        enumerated = pyphi.System(substrate, (1, 0)).sia(
            partitions=list(directed_set_partitions((0, 1)))
        )
    with pyphi.config.override(preset, mip_search="UPPER_BOUND"):
        upper = pyphi.System(substrate, (1, 0)).sia()
    assert exact.mip_search == "EXACT"
    assert upper.mip_search == "UPPER_BOUND"
    assert exact.partition.removed_edges() == frozenset({(0, 1), (1, 0)})
    assert float(exact.phi) == pytest.approx(float(enumerated.phi), abs=1e-12)
    assert float(exact.phi) == pytest.approx(float(upper.phi), abs=1e-12)
    assert float(exact.normalized_phi) == pytest.approx(
        float(upper.normalized_phi), abs=1e-12
    )
    assert float(exact.phi) == pytest.approx(expected_phi, abs=1e-9)
    assert float(exact.normalized_phi) == pytest.approx(expected_norm, abs=1e-9)


def test_exact_search_includes_multipart_cut_on_five_unit_system(monkeypatch):
    """EXACT and UPPER_BOUND both find the 4-part cut on this 5-unit system."""
    from pyphi.formalism.iit4 import _upper_bound_mip
    from pyphi.partition import directed_set_partitions

    monkeypatch.setattr(_upper_bound_mip, "MAX_EXACT_UNITS", 1)
    eps = 0.08
    hi, lo = 1.0 - eps, eps
    tpm = np.zeros((32, 5), dtype=float)
    for s in range(32):
        p0, m0, m1, u0, u1 = [(s >> u) & 1 for u in range(5)]
        vals = [p0 ^ m0, p0 ^ m1 ^ u0, p0 ^ m0 ^ u1, m0 ^ u1, m1 ^ u0]
        tpm[s] = [hi if v else lo for v in vals]
    substrate = pyphi.Substrate(tpm)
    state = (0, 1, 0, 1, 0)
    with pyphi.config.override(presets.iit4_2026, mip_search="EXACT"):
        exact = pyphi.System(substrate, state).sia()
        enumerated = pyphi.System(substrate, state).sia(
            partitions=list(directed_set_partitions(tuple(range(5))))
        )
    with pyphi.config.override(presets.iit4_2026, mip_search="UPPER_BOUND"):
        upper = pyphi.System(substrate, state).sia()
    assert exact.mip_search == "EXACT"
    assert upper.mip_search == "UPPER_BOUND"
    assert len(exact.partition.parts) == 4
    assert exact.partition.num_connections_cut() == 12
    assert float(exact.phi) == pytest.approx(float(enumerated.phi), abs=1e-12)
    assert float(exact.phi) == pytest.approx(float(upper.phi), abs=1e-12)
    assert float(exact.normalized_phi) == pytest.approx(
        float(upper.normalized_phi), abs=1e-12
    )
    assert float(exact.phi) == pytest.approx(0.601471168589, abs=1e-9)
    assert float(exact.normalized_phi) == pytest.approx(0.050122597382, abs=1e-9)
