"""The limit on the time of an analysis in the server."""

import re
import time

import numpy as np
import pytest

import pyphi

pytest.importorskip("mcp")

from pyphi import cost
from pyphi import relations
from pyphi.analysis import AnalysisRequest
from pyphi.conf import presets
from pyphi.core import _mean_product
from pyphi.exceptions import WorkLimitExceeded
from pyphi.formalism import _distinctions
from pyphi.mcp import _guard
from pyphi.mcp import server as srv
from pyphi.scope import CESScope
from pyphi.substrate_generator import build_substrate
from test.example_substrates import dense_substrate
from test.example_substrates import majority_ring_substrate
from test.formalism.test_state_tie_escalation import _noisy_xor_substrate

IIT_3_0 = {"formalism": "IIT_3_0"}
UPPER_BOUND = {"mip_search": "UPPER_BOUND"}


@pytest.fixture(autouse=True)
def formalism(fresh_server_state):
    with pyphi.config.override(presets.iit4_2026, parallel=False):
        yield


def analyze(substrate, **arguments):
    """Analyze a substrate with the server in the state in which all units are off."""
    handle = srv.substrates.add(substrate, "a test")
    return srv.analyze(handle, [0] * len(substrate.unit_labels), **arguments)


@pytest.mark.parametrize(
    "network, largest, arguments, settings",
    [
        (dense_substrate, 8, {}, {}),
        (dense_substrate, 8, {"compute": "all_distinctions"}, {}),
        (dense_substrate, 5, IIT_3_0, {}),
        # From nine units, the partitions are then evaluated one by one.
        (
            dense_substrate,
            8,
            {"compute": "sia"},
            {"system_partition_tie_resolution": "PHI"},
        ),
        (majority_ring_substrate, 20, {"compute": "sia"}, {}),
    ],
)
def test_the_largest_system_that_is_analyzed_without_a_confirmation(
    network, largest, arguments, settings
):
    with pyphi.config.override(**settings):
        small, large = (
            AnalysisRequest(network(n), **arguments).estimate(_guard.COUNTING_STEPS)
            for n in (largest, largest + 1)
        )
    _guard.refuse_if_long(small)
    with pytest.raises(ValueError, match="confirm_large=true"):
        _guard.refuse_if_long(large)


def test_a_large_system_with_few_connections_is_analyzed():
    """The number of units alone doesn't matter."""
    ring = majority_ring_substrate(70)
    small = AnalysisRequest(ring, scope=CESScope.up_to_order(2), **UPPER_BOUND)
    _guard.refuse_if_long(small.estimate(_guard.COUNTING_STEPS))
    exact = AnalysisRequest(ring, compute="sia").estimate(_guard.COUNTING_STEPS)
    with pytest.raises(ValueError, match=r"would take about .* years"):
        _guard.refuse_if_long(exact)
    unconnected = pyphi.Substrate(np.zeros((2**8, 8)), cm=np.zeros((8, 8)))
    assert analyze(unconnected)["summary"]["big_phi"] == 0


def fully_connected(n):
    """Sigmoid units with random weights, so that no two are alike."""
    weights = np.random.default_rng(0).random((n, n))
    return build_substrate("sigmoid", weights)


@pytest.mark.parametrize(
    "substrate, arguments, duration, shorter",
    [
        (fully_connected(9), {}, "16 minutes", ["compute='sia'"]),
        (
            majority_ring_substrate(21),
            {"compute": "sia"},
            "8.7e+08 years",
            ["mip_search='UPPER_BOUND'"],
        ),
        (dense_substrate(6), IIT_3_0, "58 minutes", ["compute='distinctions'"]),
    ],
)
def test_a_refusal_comes_at_once_and_lists_what_takes_less_time(
    substrate, arguments, duration, shorter
):
    start = time.perf_counter()
    with pytest.raises(ValueError) as refusal:
        analyze(substrate, **arguments)
    assert time.perf_counter() - start < 5
    message = str(refusal.value)
    assert f"about {duration} on one core, and the limit is 5 minutes" in message
    assert "confirm_large=true" in message
    assert "prepare_ces_campaign" in message
    assert re.findall(r"^- (\w+='\w+') .* takes", message, re.MULTILINE) == shorter
    assert "about 0 seconds" not in message


def test_a_confirmation_lifts_the_limit(monkeypatch):
    monkeypatch.setattr(_guard, "LIMIT_SECONDS", 0)
    substrate = pyphi.examples.basic_substrate()
    with pytest.raises(ValueError, match="confirm_large=true"):
        analyze(substrate)
    assert not srv.list_results()["results"]
    assert analyze(substrate, confirm_large=True)["summary"]["big_phi"] > 0


def test_a_system_is_refused_if_its_work_can_not_be_counted(monkeypatch):
    """The estimate is then too low."""
    monkeypatch.setattr(_guard, "COUNTING_STEPS", 10)
    with pytest.raises(ValueError, match="too much work to count in 10 steps"):
        analyze(majority_ring_substrate(5))


def test_the_average_over_all_states_stays_within_its_own_limit(monkeypatch):
    """Otherwise an analysis could be admitted and then fail partway through."""
    most = _mean_product.MAX_COST
    monkeypatch.setattr(cost, "multiplications", lambda *_: most)
    with pytest.raises(ValueError, match="confirm_large=true"):
        analyze(pyphi.examples.basic_substrate(), compute="sia")


@pytest.mark.parametrize(
    "arguments",
    [{"compute": "sia"}, {"scope": {"mechanisms": {"max_order": 1}}}],
)
def test_a_tie_is_not_resolved_by_a_structure_that_takes_too_long(
    monkeypatch, arguments
):
    """Only the Φ of the complete structure can decide between tied specified states."""
    odd = np.bitwise_count(np.arange(2**5)) % 2
    substrate = pyphi.Substrate(np.broadcast_to((0.1 + 0.8 * odd)[:, None], (32, 5)))
    monkeypatch.setattr(_guard, "LIMIT_SECONDS", 0.25)

    def no_distinctions(*args, **kwargs):
        pytest.fail("began with the structure before a confirmation")

    with monkeypatch.context() as check:
        check.setattr(_distinctions, "compute_distinctions", no_distinctions)
        with pytest.raises(ValueError, match="several states equally well"):
            analyze(substrate, **arguments)


def test_the_number_of_tied_states_is_limited(monkeypatch):
    """Each of them has its own search for the minimum partition."""
    substrate = _noisy_xor_substrate()
    seconds = pyphi.estimate_analysis(substrate, compute="sia").estimated_seconds
    monkeypatch.setattr(_guard, "LIMIT_SECONDS", seconds)
    with pytest.raises(WorkLimitExceeded, match="specified-state pairs") as failure:
        analyze(substrate, compute="sia")
    assert (failure.value.required, failure.value.limit) == (2, 1)
    assert not srv.list_results()["results"]


def test_the_number_of_listed_relations_is_limited(monkeypatch):
    def no_relations(*args, **kwargs):
        pytest.fail("listed too many relations")

    monkeypatch.setattr(_guard, "RELATION_LIMIT", 0)
    monkeypatch.setattr(relations.AnalyticalRelations, "materialize", no_relations)
    handle = srv.load_example("iit4_2023_fig1a")["handle"]
    with (
        pyphi.config.override(relation_computation="CONCRETE"),
        pytest.raises(WorkLimitExceeded, match="concrete relations"),
    ):
        srv.analyze(handle, [0, 1, 1])
