"""Full SIA references for IIT 3.0 and 4.0, including tied partitions.

The 2023 cases compare the entire result. The symmetric IIT 3.0 XOR and
Rule 152 examples allow any member of the stored set of co-optimal MIPs.
"""

from pathlib import Path

import numpy as np
import pytest

from pyphi import Direction
from pyphi import cache as pyphi_cache
from pyphi import config
from pyphi import examples
from pyphi import serialize
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.formalism import iit4
from pyphi.models.partitions import DirectedBipartition
from pyphi.substrate import Substrate
from pyphi.system import System
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend

DATA = Path(__file__).parents[1] / "data" / "sia"


def _expected(name):
    return serialize.load(DATA / f"{name}.json")


@pytest.fixture(autouse=True)
def _pin_iit4_2023():
    """Pin the 2023/GID formalism for this module, so φ assertions do not
    depend on the ambient default. Tests that need another formalism override
    it locally with a ``with`` block, which nests inside this pin."""
    with IIT_4_CONFIG:
        yield


@pytest.mark.parametrize(
    "preset", [presets.iit4_2023, presets.iit4_2026], ids=["2023", "2026"]
)
def test_clear_system_caches_after_computing_sia_config_option(s, preset):
    pyphi_cache.clear_all()
    with config.override(
        **preset,
        clear_system_caches_after_computing_sia=False,
        parallel=False,
        cache_repertoires=True,
    ):
        s.sia()
        assert pyphi_cache.info()["repertoires"].currsize > 0

    with config.override(
        **preset,
        clear_system_caches_after_computing_sia=True,
        parallel=False,
        cache_repertoires=True,
    ):
        s.sia()
        assert pyphi_cache.info()["repertoires"].currsize == 0


@skip_if_no_emd_backend
def test_conceptual_info(s):
    # IIT 3.0 conceptual information (Oizumi et al. 2014, Eq. 10) under the
    # complete IIT 3.0 preset.
    with IIT_3_CONFIG:
        assert iit3.conceptual_info(s) == pytest.approx(2.8125)


def test_sia_empty_system(s_empty):
    assert s_empty.sia() == iit4.NullSystemIrreducibilityAnalysis(
        unit_indices=s_empty.unit_indices,
        current_state=s_empty.proper_state,
    )


def test_sia_disconnected_substrate(reducible):
    assert reducible.sia() == iit4.NullSystemIrreducibilityAnalysis(
        unit_indices=reducible.unit_indices,
        current_state=reducible.proper_state,
    )


def test_sia_edge_cut_all_filters_non_disconnecting_partitions(s, monkeypatch):
    """EDGE_CUT_ALL enumerates every binary edge-cut matrix; sia() must
    evaluate only the cuts that disconnect the system.

    Eq. 14 of Albantakis et al. 2023 requires partitions to yield
    non-empty disjoint parts covering all units of the system; edge
    cuts that don't disconnect the system violate that.
    """
    from dataclasses import replace

    from pyphi import connectivity

    seen: list = []
    evaluate_partition = iit4.evaluate_partition

    def capture(partition, *args, **kwargs):
        seen.append(partition)
        return evaluate_partition(partition, *args, **kwargs)

    monkeypatch.setattr(iit4, "evaluate_partition", capture)

    with config.override(
        iit=replace(
            config.formalism.iit,
            system_partition_scheme="EDGE_CUT_ALL",
        ),
    ):
        s.sia()

    assert seen, "no partition was evaluated"
    for partition in seen:
        cut_system = s.apply_partition(partition)
        assert not connectivity.is_strong(cut_system.proper_cm) or len(s) == 1, (
            f"Non-disconnecting partition leaked into MIP search: {partition!r}"
        )


@pytest.mark.emd
@skip_if_no_emd_backend
@config.override(**presets.iit3, single_micro_units_with_selfloops_have_phi=True)
def test_sia_single_micro_node_selfloops_have_phi(noisy_selfloop_single):
    """Single micro-node with self-loop has nonzero phi under canonical IIT 3.0.

    The value 0.2736 is the EMD CES distance between the one-concept
    unpartitioned CES (lone concept on mechanism ``(1,)`` with
    ``small_phi=0.36``) and the empty partitioned CES, under the
    canonical IIT 3.0 preset.
    """
    assert noisy_selfloop_single.sia().phi == pytest.approx(0.2736, rel=1e-6)


@pytest.mark.parametrize(
    "preset",
    [presets.iit3, presets.iit4_2023, presets.iit4_2026],
    ids=["3.0", "2023", "2026"],
)
def test_sia_single_micro_node_selfloops_dont_have_phi(noisy_selfloop_single, preset):
    with config.override(**preset, single_micro_units_with_selfloops_have_phi=False):
        assert noisy_selfloop_single.sia().phi == 0.0


def test_sia_single_micro_nodes_without_selfloops_dont_have_phi(s_single):
    assert s_single.sia().phi == 0.0


@pytest.mark.parametrize(
    "fixture",
    [
        "s",
        "s_noised",
        "micro_s",
        "macro_s",
        "big_subsys_all_complete",
        "big_subsys_0_thru_3",
    ],
)
def test_iit4_sia_matches_golden(fixture, request):
    system = request.getfixturevalue(fixture)
    with config.override(parallel=False):
        assert system.sia() == _expected(fixture)


@pytest.mark.emd
@skip_if_no_emd_backend
def test_sia_basic_iit3_sequential(s):
    with IIT_3_CONFIG, config.override(parallel=False):
        assert s.sia() == _expected("basic_iit3_s")


def _matches_tied_fixture(live, name):
    expected = _expected(name)
    return live in (expected.ties or (expected,))


@pytest.mark.emd
@skip_if_no_emd_backend
def test_sia_xor_iit3_sequential(xor_iit3_s):
    with IIT_3_CONFIG, config.override(parallel=False):
        assert _matches_tied_fixture(xor_iit3_s.sia(), "xor_iit3_s")


@pytest.mark.emd
@pytest.mark.slow
@skip_if_no_emd_backend
def test_sia_rule152_s(rule152_s):
    """The IIT 3.0 winner must be one of the recorded co-optimal partitions."""
    with IIT_3_CONFIG, config.override(parallel=False):
        assert _matches_tied_fixture(rule152_s.sia(), "rule152_s")


@pytest.mark.emd
@skip_if_no_emd_backend
@pytest.mark.parametrize("fixture", ["micro_s", "macro_s"])
def test_iit3_parallel_distinctions_match_ces(fixture, request, forced_dispatch):
    system = request.getfixturevalue(fixture)
    with config.override(**presets.iit3, parallel=False):
        expected = system.ces().distinctions
    with (
        config.override(**presets.iit3),
        forced_dispatch("parallel_distinction_evaluation"),
    ):
        actual = system.distinctions()
    assert actual == expected


def test_runner_up_ranked_by_selection_quantity(s):
    """Under the default ``sia_tie_resolution`` (primary NORMALIZED_PHI) the
    runner-up is ranked by normalized φ, carries its normalized value, and
    the gap finding reports the same quantity — so the reported runner-up is
    the actual nearest competitor at MIP selection."""
    with IIT_4_CONFIG:
        sia = s.sia()
    assert sia.runner_up is not None
    assert sia.runner_up.normalized_phi is not None
    gap = next(f for f in sia._findings() if f.kind == "gap")
    assert gap.label == "normalized φ-gap to runner-up"
    assert float(gap.value) >= 0.0
    assert sia.explain().subject.startswith("φ_s =")
    assert sia.diff(sia).subject.startswith("Δφ_s =")


@skip_if_no_emd_backend
def test_iit3_partitioned_distinctions_are_in_order():
    with (
        IIT_3_CONFIG,
        config.override(
            assume_partitions_cannot_create_new_concepts=False,
            progress_bars=False,
        ),
    ):
        sub = examples.basic_substrate()
        sys = System(sub, (1, 1, 0))
        unpart = iit3._compute_distinctions(sys)
        part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
        res1 = iit3.evaluate_partition(part, sys, unpart)
        res2 = iit3.evaluate_partition(part, sys, unpart)
        assert tuple(res1.partitioned_distinctions.mechanisms) == tuple(
            res2.partitioned_distinctions.mechanisms
        )
        mechs = list(res1.partitioned_distinctions.mechanisms)
        assert mechs == sorted(mechs, key=lambda m: (len(m), m))


@pytest.mark.parametrize(("ignore_new", "phi"), [(False, 11 / 30), (True, 5 / 12)])
def test_iit3_phi_with_and_without_new_concepts(ignore_new, phi):
    """Some partitions of this system create a concept, which counts by default."""
    tpm = [
        [1, 0, 1],
        [0, 0, 0],
        [1, 0, 0],
        [1, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
    ]
    options = {
        "ces_measure": "SUM_SMALL_PHI",
        "assume_partitions_cannot_create_new_concepts": ignore_new,
    }
    with config.override({**presets.iit3, **options}):
        sia = System(Substrate(tpm), (0, 1, 0)).sia()
    assert float(sia.phi) == pytest.approx(phi, abs=1e-5)


@skip_if_no_emd_backend
@pytest.mark.parametrize(
    ("scheme", "phi"),
    [
        ("JOINT_BIPARTITION", 0.333806),
        ("WEDGE_TRIPARTITION", 0.830358),
        ("JOINT_PARTITION_ALL", 0.828052),
    ],
)
def test_iit3_phi_with_each_set_of_mechanism_partitions(scheme, phi):
    """PyPhi 1.2.0 gives these values with ``PARTITION_TYPE`` BI, TRI and ALL."""
    tpm = [
        [0.186, 0.180, 0.856],
        [0.239, 0.337, 0.325],
        [0.723, 0.259, 0.659],
        [0.510, 0.606, 0.612],
        [0.299, 0.872, 0.853],
        [0.296, 0.862, 0.785],
        [0.935, 0.123, 0.184],
        [0.785, 0.946, 0.435],
    ]
    with config.override({**presets.iit3, "iit.mechanism_partition_scheme": scheme}):
        sia = System(Substrate(tpm), (0, 1, 0)).sia()
    assert float(sia.phi) == pytest.approx(phi, abs=1e-5)


@skip_if_no_emd_backend
def test_iit3_unit_with_a_nonzero_index_and_a_selfloop():
    f0 = np.array([0.5, 0.5])
    f1 = np.array([[0.8, 0.2], [0.2, 0.8]])
    monad_sub = Substrate.from_factors([f0, f1], [(), (1,)])
    with (
        IIT_3_CONFIG,
        config.override(
            single_micro_units_with_selfloops_have_phi=False,
            progress_bars=False,
        ),
    ):
        sia_off = System(monad_sub, (0, 0), subset=(1,)).sia()
        assert sia_off.phi == 0
    with (
        IIT_3_CONFIG,
        config.override(
            single_micro_units_with_selfloops_have_phi=True,
            progress_bars=False,
        ),
    ):
        sia_on = System(monad_sub, (0, 0), subset=(1,)).sia()
        assert sia_on.phi > 0
