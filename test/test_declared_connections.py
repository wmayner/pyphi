"""No result depends on which connections are declared, as long as none is missing."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pyphi import AxisScope
from pyphi import CESScope
from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import actual
from pyphi import config
from pyphi import estimate_analysis
from pyphi.actual import Transition
from pyphi.conf import presets
from pyphi.models.explanation import NullResultReason

ON = [0.0, 1.0]
COPY = [[0.9, 0.1], [0.1, 0.9]]
AND = [[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]


def ring():
    """Three units, each of which copies the one before it, with some noise."""
    return Substrate.from_factors([COPY] * 3, parents=[(2,), (0,), (1,)])


def and_with_constants():
    """``B = A AND B``, where A and C are always ON."""
    return Substrate.from_factors([ON, AND, ON], parents=[(), (0, 1), ()])


def random_sparse(seed):
    """Three noisy units with one or two inputs each."""
    rng = np.random.default_rng(seed)
    parents = [
        tuple(sorted(rng.choice(3, size=size, replace=False).tolist()))
        for size in rng.integers(1, 3, size=3)
    ]
    on = [rng.random((2,) * len(p)) for p in parents]
    return Substrate.from_factors([np.stack([1 - p, p], -1) for p in on], parents)


def chain():
    """Three units in a row. A has no input, and nothing depends on C."""
    return Substrate.from_factors([[0.4, 0.6], COPY, COPY], parents=[(), (0,), (1,)])


def with_every_connection(substrate):
    return Substrate(np.asarray(substrate.joint_tpm()))


def test_declared_connections_do_not_change_the_estimate():
    """The estimate counts the purviews that an analysis considers."""
    for substrate in (ring(), random_sparse(0)):
        estimate = estimate_analysis(substrate)
        assert estimate_analysis(with_every_connection(substrate)) == estimate
        system = System(substrate, (0, 0, 0))
        assert estimate.purview_evaluations == sum(
            len(system.potential_purviews(direction, mechanism))
            for direction in Direction.both()
            for mechanism in subsets()
        )


def subsets(n=3):
    return [c for r in range(1, n + 1) for c in itertools.combinations(range(n), r)]


def structure(system):
    """φₛ, Φ, and the φ and margins of each cause and effect, by purview."""
    ces = system.ces()
    found = {"phi_s": ces.sia.phi, "big_phi": ces.big_phi}
    for distinction in ces.distinctions:
        for mice in (distinction.cause, distinction.effect):
            key = (mice.direction, mice.mechanism, mice.purview)
            found[key] = mice.phi
            found[*key, "margin"] = mice.purview_margin
    return found


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize(
    ("substrate", "state"),
    [
        (ring(), (1, 0, 0)),
        (and_with_constants(), (1, 1, 1)),
        *((random_sparse(seed), (0, 0, 0)) for seed in range(4)),
    ],
    ids=["ring", "constants", *(f"seed-{seed}" for seed in range(4))],
)
def test_declared_connections_do_not_change_the_structure(substrate, state, preset):
    with config.override(**getattr(presets, preset)):
        expected = structure(System(with_every_connection(substrate), state))
        assert structure(System(substrate, state)) == pytest.approx(expected)


@pytest.mark.parametrize("preset", ["iit3", "iit4_2023", "iit4_2026"])
def test_the_reason_for_a_system_with_no_phi_does_not_depend_on_the_declaration(preset):
    reasons = {
        (0, 1, 2): NullResultReason.NO_STRONG_CONNECTIVITY,
        (1,): NullResultReason.MONAD_WITH_NO_SELFLOOP,
    }
    with config.override(**getattr(presets, preset)):
        for substrate in (chain(), with_every_connection(chain())):
            for units, reason in reasons.items():
                sia = System(substrate, (0, 0, 0), subset=units).sia()
                assert sia.phi == 0
                assert sia.reasons == [reason]


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
@pytest.mark.parametrize("scheme", ["EDGE_CUT_ALL", "EDGE_CUT_BIDIRECTIONAL"])
def test_declared_connections_do_not_change_which_cuts_divide_a_system(scheme, preset):
    """These schemes cut single connections, so most of their cuts divide nothing."""
    with config.override(**getattr(presets, preset)):
        for seed in range(6):
            phis = [
                System(substrate, (0, 0, 0)).sia(partition_scheme=scheme).phi
                for substrate in (
                    random_sparse(seed),
                    with_every_connection(random_sparse(seed)),
                )
            ]
            assert phis[0] == pytest.approx(phis[1])


def test_declared_connections_do_not_change_the_candidate_systems():
    for substrate in (chain(), with_every_connection(chain())):
        assert substrate.causally_significant_units == (1,)
        with config.override(**presets.iit4_2023):
            assert [sia.unit_indices for sia in substrate.all_sias((0, 0, 0))] == [(1,)]


def test_declared_connections_do_not_change_the_analysis_of_a_transition():
    """B copies A, and nothing connects them with C."""
    substrate = Substrate.from_factors([[0.4, 0.6], COPY, COPY], [(), (0,), (2,)])
    states = (1, 1, 1), (1, 1, 1)
    with config.override(**presets.iit4_2023):
        for substrate_ in (substrate, with_every_connection(substrate)):
            transition = Transition(substrate_, *states, (0, 2), (1, 2))
            assert actual.sia(transition).reasons == [
                NullResultReason.NO_WEAK_CONNECTIVITY
            ]
            found = {
                (t.cause_indices, t.effect_indices)
                for t in actual.transitions(substrate_, *states)
            }
            assert found == set(
                itertools.product([(0,), (2,), (0, 2)], [(1,), (2,), (1, 2)])
            )


@pytest.mark.parametrize("direction", Direction.both())
@pytest.mark.parametrize(
    "options",
    [
        presets.iit4_2023,
        presets.iit4_2026,
        presets.iit3,
        {**presets.iit3, "iit.mechanism_partition_scheme": "WEDGE_TRIPARTITION"},
    ],
    ids=["2023", "2026", "iit3", "iit3-wedge"],
)
def test_a_given_purview_can_have_a_unit_without_a_connection(direction, options):
    with config.override(**options):
        system = System(random_sparse(0), (0, 0, 0))
        for mechanism, purview in itertools.product(subsets(), repeat=2):
            phi = system.find_mice(direction, mechanism, purviews=[purview]).phi
            expected = system.find_mip(direction, mechanism, purview).phi
            assert phi == pytest.approx(expected), (mechanism, purview)


def test_a_given_purview_of_a_transition_can_have_a_unit_without_a_connection():
    with config.override(**presets.iit4_2023):
        transition = Transition(ring(), (1, 0, 0), (0, 1, 0), (0, 1, 2), (0, 1, 2))
        for direction in Direction.both():
            for mechanism, purview in itertools.product(subsets(), repeat=2):
                link = transition.find_causal_link(
                    direction, mechanism, purviews=[purview]
                )
                expected = transition.find_mip(direction, mechanism, purview).alpha
                assert link.alpha == pytest.approx(expected), (mechanism, purview)


def test_a_scope_can_name_purviews_with_a_unit_without_a_connection():
    """In the ring, each unit has an effect on one other unit only."""
    named = (("u0", "u1"), ("u1", "u2"))
    scope = CESScope(effect_purviews=AxisScope(explicit=named))
    with config.override(**presets.iit4_2023):
        system = System(ring(), (1, 0, 0))
        effects = {d.mechanism: d.effect for d in system.ces(scope=scope).distinctions}
        assert {m: e.purview for m, e in effects.items()} == {
            (0,): (0, 1),
            (1,): (1, 2),
            (2,): (0, 1),
        }
        for mechanism, effect in effects.items():
            expected = system.find_mip(Direction.EFFECT, mechanism, effect.purview)
            assert effect.phi == pytest.approx(expected.phi)


@pytest.mark.parametrize(
    "limits",
    [
        {"min_order": 2},
        {"min_order": 3},
        {"min_order": 2, "max_order": 2, "containing": (0,)},
        {"containing": (1,)},
        {"containing": (1, 2)},
        {"max_order": 2},
        {"within": (0, 2)},
        {"min_order": 2, "within": (0, 2)},
        {"containing": (1,), "within": (0, 2)},
    ],
    ids=str,
)
def test_a_scope_gives_the_best_of_the_purviews_it_allows(limits):
    axis = AxisScope(**limits)
    allowed = AxisScope(explicit=tuple(filter(axis.admits, subsets())))
    with config.override(**presets.iit4_2023):
        for seed in range(3):
            system = System(random_sparse(seed), (0, 0, 0))
            found, expected = (
                {
                    d.mechanism: (d.phi, d.cause.purview, d.effect.purview)
                    for d in system.distinctions(
                        congruent=False,
                        scope=CESScope(
                            cause_purviews=purviews, effect_purviews=purviews
                        ),
                    )
                }
                for purviews in (axis, allowed)
            )
            assert found == expected


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_connections_can_be_declared_beyond_the_inputs_of_each_table(preset):
    substrate = random_sparse(1)
    tpm = substrate.factored_tpm
    extra = Substrate.from_factors(
        [tpm.compact_factor(i) for i in range(3)],
        [tpm.parents(i) for i in range(3)],
        cm=np.ones((3, 3)),
    )
    with config.override(**getattr(presets, preset)):
        expected = structure(System(substrate, (0, 0, 0)))
        assert structure(System(extra, (0, 0, 0))) == pytest.approx(expected)
