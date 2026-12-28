"""Small exact checks at model, composition and analysis boundaries."""

import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import pyphi
from pyphi import condensation
from pyphi import config
from pyphi import serialize
from pyphi.direction import Direction
from pyphi.exceptions import ConditionallyDependentError
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import micro_unit
from pyphi.matching.system import PerceptualSystem
from pyphi.matching.triggered_tpm import build_triggered_tpm
from pyphi.matching.triggering import triggering_coefficient
from pyphi.timescale import run_tpm
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


def factors(exponent):
    t = 2.0**-exponent
    return np.array([[3 * t, 1 - 3 * t], [t, 1 - t]]), np.array([[0.9, 0.1], [0.1, 0.9]])


@pytest.mark.parametrize("exponent", [22, 26, 45])
def test_joint_projection_cannot_create_an_impossible_state(exponent):
    q = 2.0**-exponent
    joint = np.array(
        [
            [1 - 2 * q, q, q, 0],
            [1 - 1.5 * q, q, q / 2, 0],
            [0.5, 0, 0.5, 0],
            [0.25, 0.75, 0, 0],
        ]
    )
    assert np.all(joint.sum(axis=1) == 1)
    with (
        config.override(validate_conditional_independence=True),
        pytest.raises(ConditionallyDependentError),
    ):
        pyphi.Substrate(joint)

    step = np.array([[2 * q, 0], [0, 2 * q], [0, 0], [0.5, 0]])
    kernel = pyphi.convert.state_by_unit2state_by_state(step)
    assert not (kernel @ kernel)[:, 3].any()
    with pytest.raises(ConditionallyDependentError):
        run_tpm(step, 2)


@pytest.mark.parametrize("exponent", [45, 54, 60, 900])
def test_square_and_explicit_tables_preserve_both_letters(exponent):
    a, _ = factors(exponent)
    if exponent >= 54:
        with pytest.raises(ValueError, match="OFF"):
            pyphi.convert.state_by_state2state_by_unit(a)
    for sub in (pyphi.Substrate(a), pyphi.Substrate(marginals=[a])):
        np.testing.assert_array_equal(sub.tpm.compact_factor(0), a)
        np.testing.assert_allclose(
            pyphi.System(sub, (0,)).cause_repertoire((0,), (0,)).ravel(), [0.75, 0.25]
        )
        if exponent >= 54:
            with pytest.raises(ValueError, match="OFF"):
                run_tpm(sub.tpm, 1)
            with pytest.raises(ValueError, match="OFF"):
                np.asarray(sub.tpm)
            np.testing.assert_array_equal(run_tpm(sub.tpm, 0), [[0], [1]])


def test_markov_product_reports_underflow():
    tiny = 2.0**-600
    with pytest.raises(FloatingPointError, match="positive"):
        pyphi.convert.state_by_unit2state_by_state(np.full((4, 2), tiny))
    with pytest.raises(FloatingPointError, match="positive"):
        run_tpm(np.full((4, 2), tiny), 2)
    with pytest.raises(FloatingPointError, match="positive"):
        run_tpm(np.array([[0.0], [tiny]]), 2)


@pytest.mark.parametrize("exponent", [45, 60])
def test_weak_absolute_edge_survives_all_representations(exponent):
    a, b = factors(exponent)
    sub = pyphi.Substrate.from_factors([a, b], [(1,), (0,)])
    cm = sub.tpm.infer_cm()
    assert cm[1, 0]
    cpd = sub.to_dbn_dict()["cpds"][sub.unit_labels[0]]
    assert cpd["parents"] == [sub.unit_labels[1]]
    np.testing.assert_array_equal(cpd["table"], a)
    with IIT_4_CONFIG, config.override(precision=13, parallel=False):
        systems = [
            pyphi.System(sub, (0, 0)),
            pyphi.System(pyphi.Substrate(sub.tpm, cm=cm), (0, 0)),
            MacroSystem.from_micro(sub, [micro_unit(0), micro_unit(1)], (0, 0)),
        ]
        for system in systems:
            np.testing.assert_allclose(
                system.cause_repertoire((0,), (1,)).ravel(), [0.75, 0.25]
            )
            assert system.find_mip(Direction.CAUSE, (0,), (1,)).phi == pytest.approx(
                0.75 * math.log2(1.5)
            )
            assert len(system.ces().distinctions) == 1
    extra = pyphi.Substrate.from_factors([a, b, b], [(1,), (0,), (2,)])
    with pytest.raises(ValueError, match="sensory interface"):
        PerceptualSystem(extra, system_indices=(0,), sensory_indices=(2,))


@pytest.mark.parametrize("exponent", [43, 45, 60, 900])
def test_matching_uses_likelihood_ratio_at_rare_probabilities(exponent):
    a, b = factors(exponent)
    sub = pyphi.Substrate.from_factors([a, b], [(1,), (0,)])
    ps = PerceptualSystem(sub, system_indices=(0,), sensory_indices=(1,))
    with config.override(precision=13):
        tpm = ps.triggered_tpm(tau=1, tau_clamp=1)
        coeff = triggering_coefficient(tpm, (0,), (0,), (0,))
        assert coeff.value == pytest.approx(math.log2(1.5) / (exponent - 1))
        free = ps.triggered_tpm(tau=1, tau_clamp=0)
        assert free.row((0,))[0] == 2.0 ** (1 - exponent)


@pytest.mark.parametrize("bad", [True, np.bool_(False), 0.9, -1, 2])
def test_invalid_position_is_not_an_index(bad):
    _, b = factors(45)
    with pytest.raises((ValueError, TypeError)):
        pyphi.Substrate.from_factors([b], [(bad,)])
    sub = pyphi.Substrate.from_factors([b, b], [(1,), (0,)])
    tpm = build_triggered_tpm(
        sub, system_indices=(0,), sensory_indices=(1,), tau=1, tau_clamp=1
    )
    if isinstance(bad, (bool, np.bool_)):
        # Boolean state letters have the same meaning as throughout PyPhi.
        np.testing.assert_array_equal(tpm.row((bad,)), tpm.row((int(bad),)))
        assert tpm.row((bad,)).shape == (2,)
        assert tpm.conditional_probability((0,), (bad,), (1,)) == b[1, int(bad)]
        return
    for stim in [(bad,), (), (0, 1)]:
        with pytest.raises((ValueError, TypeError)):
            tpm.row(stim)
        with pytest.raises((ValueError, TypeError)):
            tpm.argmax_states(stim)
    with pytest.raises((ValueError, TypeError)):
        tpm.conditional_probability((0,), (bad,), (1,))
    with pytest.raises((ValueError, TypeError)):
        build_triggered_tpm(
            sub, system_indices=(bad,), sensory_indices=(1,), tau=1, tau_clamp=1
        )


@pytest.mark.parametrize("preset", [IIT_3_CONFIG, IIT_4_CONFIG])
def test_reuse_checks_background_after_serialization(preset):
    with preset, config.override(parallel=False):

        def system(c):
            return pyphi.System(
                pyphi.examples.iit4_2023_fig1a_substrate(), (0, 1, c), subset=(0, 1)
            )

        source = system(1)
        for name, obj in (
            ("sia", source.sia()),
            ("distinctions", source.distinctions()),
        ):
            saved = serialize.loads(serialize.dumps(obj))
            assert system(1).ces(**{name: saved}) == source.ces()
            with pytest.raises(ValueError, match="background"):
                system(0).ces(**{name: saved})


def test_restricted_search_is_identified():
    with IIT_4_CONFIG:
        system = pyphi.System(
            pyphi.examples.iit4_2023_fig1a_substrate(), (0, 1, 1), subset=(0, 1)
        )
        cuts = pyphi.partition.directed_set_partitions(system.unit_indices)
        result = system.sia(partitions=iter([next(iter(cuts))]))
        assert result.search_domain == "custom_partitions"
        with pytest.raises(ValueError, match="search domain"):
            system.ces(sia=result)
        assert system.ces(sia=result, allow_unverified=True).sia is result


@pytest.mark.parametrize("preset", [IIT_3_CONFIG, IIT_4_CONFIG])
def test_every_tied_purview_has_a_margin_of_zero(preset):
    # The units have the same probabilities, so both purviews have the same φ.
    sub = pyphi.Substrate(np.array([[0.1, 0.1], [0.5, 0.5], [0.5, 0.5], [0.9, 0.9]]))
    with preset:
        system = pyphi.System(sub, (0, 0))
        for result in (
            system.mic((0,), purviews=[(0,), (1,)]),
            system.mie((0,), purviews=[(0,), (1,)]),
        ):
            assert [tie.purview for tie in result.purview_ties] == [(0,), (1,)]
            assert [tie.purview_margin for tie in result.purview_ties] == [0, 0]
            assert all(tie.effectively_tied for tie in result.purview_ties)


def test_resolution_keeps_the_margin_and_its_input():
    """The state chosen for the structure is not the one that the mechanism lists first."""
    sub = pyphi.Substrate(np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.1], [0.5, 0.9]]))
    with IIT_4_CONFIG:
        system = pyphi.System(sub, (0, 0))
        raw = system.distinctions()

        def ties():
            return [
                (tie.specified_state.state, tie.purview_margin)
                for tie in raw[(0,)].cause.state_ties
            ]

        before = ties()
        margin = raw[(0,)].cause.purview_margin
        assert margin > 0
        assert before == [((1, 0), margin), ((0, 1), margin)]
        for _ in range(2):
            cause = system.ces(distinctions=raw).distinctions[(0,)].cause
            assert (cause.specified_state.state, cause.purview_margin) == before[1]
            assert ties() == before


def test_mechanism_decisions_keep_precision():
    with IIT_4_CONFIG, config.override(precision=13):
        sub = pyphi.Substrate(np.array([[0.5 - 1e-7], [0.5 + 1e-7]]))
        result = pyphi.System(sub, (0,)).ces()
        assert result.distinctions[0]
        payload = serialize.dumps(result)
    with config.override(precision=6):
        for ces in [result, serialize.loads(payload)]:
            distinction = ces.distinctions[0]
            assert distinction and distinction.cause and distinction.cause.ria


def test_pickle_discards_process_hashes_and_preserves_read_only_cm():
    sub = pyphi.examples.iit4_2023_fig1a_substrate()
    system = pyphi.System(sub, (0, 1, 1))
    macro = MacroSystem.from_micro(sub, [micro_unit(i) for i in range(3)], (0, 1, 1))
    for obj in (macro, system, sub):
        expected = hash(obj)
        # Emulate a foreign process with a different hash seed.
        object.__setattr__(obj, "_hash", expected ^ 1)
        copy = pickle.loads(pickle.dumps(obj))
        assert hash(copy) == expected
        object.__setattr__(obj, "_hash", expected)
        assert obj in {copy: 1}
    assert not copy.cm.flags.writeable


def test_exclusion_compares_scaled_totals_before_conversion():
    def candidate(unit, exponent):
        ces = SimpleNamespace(
            big_phi=math.inf,
            sum_phi_distinctions=1.0,
            relations=SimpleNamespace(sum_phi_scaled=lambda: (0.5, exponent)),
        )
        system = SimpleNamespace(ces=lambda: ces)
        return condensation.Candidate(
            frozenset((0, unit)), 1.0, lambda: None, lambda: system
        )

    with IIT_4_CONFIG:
        small, large = candidate(1, 1027), candidate(2, 1028)
        accepted, failed = condensation._resolve_phi_tied_group([small, large])
        assert accepted == [large] and not failed
        with pytest.raises(ValueError, match="scaled"):
            condensation.composition_score(SimpleNamespace(big_phi=math.inf))


def test_state_escalation_shares_one_identical_unrestricted_sweep(monkeypatch):
    from pyphi.formalism import _distinctions

    bit = np.bitwise_count(np.arange(8)) % 2
    sub = pyphi.Substrate(np.broadcast_to((0.1 + 0.8 * bit)[:, None], (8, 3)))
    original = _distinctions.compute_distinctions
    calls = []

    def counted(system, **kwargs):
        calls.append(kwargs.get("scope"))
        return original(system, **kwargs)

    monkeypatch.setattr(_distinctions, "compute_distinctions", counted)
    with config.override(**pyphi.iit4_2026, parallel=False, disk_cache_results=False):
        system = pyphi.System(sub, (0, 0, 0))
        full = system.ces()
        assert calls == [None]
        calls.clear()
        scope = pyphi.CESScope.up_to_order(1)
        scoped = system.ces(scope=scope)
        assert calls == [None, scope]
        assert scoped.sia == full.sia


def test_row_propagation_matches_matrix_powers(monkeypatch):
    from pyphi.matching import triggered_tpm as module

    rng = np.random.default_rng(99)
    # 128 system states, two stimuli. Exercise full, partial and zero clamps.
    sub = pyphi.Substrate(rng.uniform(0.05, 0.95, size=(256, 8)))
    axes = {"system_indices": tuple(range(7)), "sensory_indices": (7,)}

    def unused(*args):
        pytest.fail("small-lag row propagation should not power complete matrices")

    monkeypatch.setattr(module, "_lagged", unused)
    grids = module._factor_distributions_grid(sub.factored_tpm, (7,), tuple(range(7)))
    free = module._joint_step_matrices([g.mean(axis=0) for g in grids])
    for c in (0, 3, 8):
        response = build_triggered_tpm(sub, tau=8, tau_clamp=c, **axes)
        for x in range(2):
            clamped = module._joint_step_matrices([g[x] for g in grids])
            expected = (
                np.linalg.matrix_power(clamped, c) @ np.linalg.matrix_power(free, 8 - c)
            ).mean(axis=0)
            np.testing.assert_allclose(
                response.row((x,)).ravel(order="F"), expected, rtol=1e-13, atol=0
            )
            assert response.argmax_state((x,)) == np.unravel_index(
                expected.argmax(), (2,) * 7, order="F"
            )


@pytest.mark.parametrize("states,lag,clamp", [(16, 4, 2), (128, 128, 64), (128, 8, 3)])
def test_triggered_response_dispatch_and_batching(monkeypatch, states, lag, clamp):
    from pyphi.matching import triggered_tpm as module

    rng = np.random.default_rng(561)
    grids = [
        rng.dirichlet([1, 1], size=(4, states)) for _ in range(states.bit_length() - 1)
    ]
    free = module._joint_step_matrices([grid.mean(axis=0) for grid in grids])
    transitions = module._joint_step_matrices(grids)
    expected = (
        np.linalg.matrix_power(transitions, clamp)
        @ np.linalg.matrix_power(free, lag - clamp)
    ).mean(axis=1)
    sizes = []
    power = module._lagged

    def record(array, t):
        sizes.append(array.shape)
        return power(array, t)

    monkeypatch.setattr(module, "_lagged", record)
    rows = module._response_rows(grids, free, lag, clamp)
    np.testing.assert_allclose(rows, expected, atol=0, rtol=1e-13)
    if states == 16:
        assert sizes == [(16, 16), (4, 16, 16)]
    elif lag == 128:
        assert sizes == [(128, 128), *[(1, 128, 128)] * 4]
    else:
        assert not sizes
