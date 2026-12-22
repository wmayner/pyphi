"""Full SIA references for IIT 3.0 and 4.0, including tied partitions.

The 2023 cases compare the entire result. The symmetric IIT 3.0 XOR and
Rule 152 examples allow any member of the stored set of co-optimal MIPs.
"""

from pathlib import Path

import pytest

from pyphi import cache as pyphi_cache
from pyphi import config
from pyphi import serialize
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.formalism import iit4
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
        assert any(stats["size"] > 0 for stats in s.cache_info().values())

    with config.override(
        **preset,
        clear_system_caches_after_computing_sia=True,
        parallel=False,
        cache_repertoires=True,
    ):
        s.sia()
        assert all(stats["size"] == 0 for stats in s.cache_info().values())


@skip_if_no_emd_backend
def test_conceptual_info(s):
    # IIT 3.0 conceptual information (Oizumi et al. 2014, Eq. 10) under the
    # complete IIT 3.0 preset.
    with IIT_3_CONFIG:
        assert iit3.conceptual_info(s) == pytest.approx(2.812499, abs=1e-6)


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
    filter the enumeration to disconnecting cuts only before MIP search.

    Eq. 14 of Albantakis et al. 2023 requires partitions to yield
    non-empty disjoint parts covering all units of the system; edge
    cuts that don't disconnect the system violate that. The filter is
    installed inside ``iit4.sia`` when the scheme is ``EDGE_CUT_ALL``.
    """
    from dataclasses import replace

    from pyphi import connectivity
    from pyphi.partition import system_partitions as real_system_partitions

    seen: list = []

    def capture(*args, **kwargs):
        partitions = list(real_system_partitions(*args, **kwargs))
        seen.extend(partitions)
        return iter(partitions)

    monkeypatch.setattr(iit4, "system_partitions", capture)

    with config.override(
        iit=replace(
            config.formalism.iit,
            system_partition_scheme="EDGE_CUT_ALL",
        ),
    ):
        s.sia()

    assert seen, "system_partitions was not invoked"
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
        "s_complete",
        "s_noised",
        "micro_s",
        "macro_s",
        "big_subsys_all_complete",
        "big_subsys_0_thru_3",
    ],
)
def test_iit4_sia_matches_golden(fixture, request):
    """The standard and fully connected versions share the same SIA."""
    system = request.getfixturevalue(fixture)
    with config.override(parallel=False):
        assert system.sia() == _expected("s" if fixture == "s_complete" else fixture)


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
@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_sia_rule152_s(rule152_s, parallel, forced_dispatch):
    """The IIT 3.0 winner must be one of the recorded co-optimal partitions."""
    mode = forced_dispatch() if parallel else config.override(parallel=False)
    with IIT_3_CONFIG, mode:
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
