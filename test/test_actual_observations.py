"""Actual-causation query boundaries, account identity and observation support."""

from dataclasses import FrozenInstanceError
from itertools import groupby

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import actual
from pyphi import config
from pyphi import examples
from pyphi import exceptions
from pyphi import models
from pyphi import utils
from pyphi import validate
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.formalism.actual_causation import compute
from pyphi.formalism.actual_causation import formalism
from pyphi.models.partitions import concise_partition
from pyphi.protocols import RepertoireProvider
from pyphi.serialize import convert

from .conftest import IIT_4_CONFIG

UNITS = (0, 1)
X = (1, 0)
OFF = (0, 0)
ON = (1, 1)


@pytest.fixture(autouse=True)
def ac_settings():
    with (
        IIT_4_CONFIG,
        config.override(
            {
                "actual_causation.version": "AC_2019",
                "actual_causation.alpha_measure": "PMI",
                "actual_causation.mechanism_partition_scheme": "JOINT_PARTITION_ALL",
                "actual_causation.partitioned_repertoire_scheme": "PRODUCT",
                "precision": 13,
                "parallel": False,
            }
        ),
    ):
        yield


@pytest.fixture
def transition():
    return actual.Transition(examples.actual_causation_substrate(), X, X, UNITS, UNITS)


@pytest.mark.parametrize("direction", Direction.both())
def test_empty_purview_has_one_outcome(transition, direction):
    rep = transition.repertoire(direction, UNITS, ())
    assert transition.state_probability(direction, rep, ()) == 1
    assert transition.probability(direction, UNITS, ()) == 1


@pytest.mark.parametrize("direction", Direction.both())
def test_manual_partition_inputs_match_repertoire_queries(transition, direction):
    by_name = models.JointPartition(models.Part(("OR",), ("AND",)))
    by_index = models.JointPartition(models.Part((0,), (1,)))
    rep = transition.partitioned_repertoire(direction, by_name)
    expected = transition.state_probability(direction, rep, by_name.purview)
    assert transition.partitioned_probability(direction, by_name) == expected
    assert transition.partitioned_probability(direction, by_index) == expected
    for bad in (
        models.Part((-1,), (0,)),
        models.Part((1,), (-1,)),
        models.Part((2,), ()),
        models.Part((0, 0), (0,)),
        models.Part((1,), (0, 0)),
    ):
        with pytest.raises(ValueError):
            transition.partitioned_probability(direction, models.JointPartition(bad))
    with pytest.raises(ValueError, match="more than once"):
        transition.partitioned_probability(
            direction,
            models.JointPartition(models.Part((0,), (0,)), models.Part((1,), (0,))),
        )


def test_shared_transition_and_query_inputs(transition):
    units = iter(("AND", "OR"))
    t = actual.Transition(transition.substrate, X, X, units, units)
    assert t == transition
    assert isinstance(t.effect_system, RepertoireProvider)
    for query in (t.probability, t.find_mip, t.repertoire):
        units = iter(UNITS)
        result = query(Direction.CAUSE, units, units)
        expected = query(Direction.CAUSE, UNITS, UNITS)
        np.testing.assert_equal(result, expected)
    units = iter(UNITS)
    assert t.effect_ratio(units, units) == t.effect_ratio(UNITS, UNITS)


def test_event_filters_are_read_once(transition):
    def events(**kwargs):
        result = actual.events(transition.substrate, X, X, X, **kwargs)
        return [event.mechanism for event in result]

    expected = [(0,), (1,)]
    assert events() == expected
    assert events(subset=iter(UNITS)) == expected
    assert events(mechanisms=(iter(g) for g in expected)) == expected
    shared = iter(("OR", "AND"))
    assert events(subset=shared, mechanisms=shared) == expected
    assert events(subset=iter(())) == []
    assert events(mechanisms=iter(())) == []


def test_extrinsic_events_reuse_the_scope_without_materializing_it(
    transition, monkeypatch
):
    calls = []
    original = formalism._resolve_ac_measures

    def record(*args, **kwargs):
        calls.append(original(*args, **kwargs))
        return calls[-1]

    def inspect(_fn, groups, **kwargs):
        assert not isinstance(groups, (list, tuple))
        assert kwargs["total"] == 3
        assert tuple(groups) == ((0,), (1,), (0, 1))
        assert kwargs["map_kwargs"]["alpha_measure"] is calls[0]["alpha_measure"]
        return []

    monkeypatch.setattr(formalism, "_resolve_ac_measures", record)
    monkeypatch.setattr(compute, "map_reduce", inspect)
    actual.extrinsic_events(transition.substrate, X, X, X, subset=iter(UNITS))
    assert len(calls) == 1


def test_shared_filters_and_inner_iterators(transition):
    choices = [(0,), (1,)]
    expected = actual.account(transition, mechanisms=choices, purviews=choices)
    assert len(expected) == 4
    shared = (iter(g) for g in choices)
    assert actual.account(transition, mechanisms=shared, purviews=shared) == expected
    live_groups = (group for _, group in groupby(UNITS))
    assert (
        actual.account(transition, mechanisms=live_groups, purviews=live_groups)
        == expected
    )
    inner = iter(("OR",))
    assert (
        actual.account(transition, mechanisms=[inner, (1,)], purviews=[inner, (1,)])
        == expected
    )
    assert not actual.account(transition, mechanisms=iter(()))
    assert not actual.account(transition, purviews=iter(()))


def test_unrestricted_account_supplies_total_without_materializing(monkeypatch):
    n = 68
    substrate = Substrate(FactoredTPM.from_factors([np.eye(2)] * n, [(0,)] * n))
    state = (1,) * n
    t = actual.Transition(substrate, state, state, range(n), (0,))

    def inspect(_fn, groups, **kwargs):
        assert kwargs["total"] == 2**n - 1
        assert next(iter(groups)) == (0,)
        return []

    monkeypatch.setattr(compute, "map_reduce", inspect)
    actual.directed_account(t, Direction.EFFECT)


def test_single_link_and_account_accept_the_same_singleton_filters(transition):
    expected = transition.find_actual_effect((0,), purviews=[(0,)])
    assert expected
    for filters in (["OR"], [0], [("OR",)], [(0,)]):
        assert transition.find_actual_effect((0,), purviews=iter(filters)) == expected
        account = actual.directed_account(
            transition, Direction.EFFECT, mechanisms=["OR"], purviews=filters
        )
        assert account["OR"] == expected
    inner = iter(("OR",))
    assert transition.find_actual_effect(inner, purviews=[inner]) == expected


@pytest.mark.parametrize("invalid", [True, None, "cause", 3, []])
def test_invalid_directions_fail_at_the_public_boundary(transition, invalid):
    for query in (actual.account, actual.directed_account, actual.sia):
        with pytest.raises(ValueError, match="direction"):
            query(transition, invalid)
    for query in (actual.nexus, actual.causal_nexus):
        with pytest.raises(ValueError, match="direction"):
            query(transition.substrate, X, X, invalid)
    for query in (transition.find_causal_link, transition.potential_purviews):
        with pytest.raises(ValueError, match="direction"):
            query(invalid, (0,))
    for query in (transition.probability, transition.repertoire, transition.find_mip):
        with pytest.raises(ValueError, match="direction"):
            query(invalid, (0,), (0,))
        with pytest.raises(ValueError, match="direction"):
            query(Direction.BIDIRECTIONAL, (0,), (0,))


def test_duplicate_filters_are_removed_before_dispatch(transition, monkeypatch):
    single = actual.account(transition, mechanisms=[(0,)])
    visits = []
    original = compute._find_causal_link

    def record(t, direction, mechanism, **kwargs):
        visits.append((direction, mechanism))
        return original(t, direction, mechanism, **kwargs)

    monkeypatch.setattr(compute, "_find_causal_link", record)
    repeated = actual.account(transition, mechanisms=[(0,), ("OR",), 0])
    assert visits == [(Direction.CAUSE, (0,)), (Direction.EFFECT, (0,))]
    assert len(single) == len(repeated) == 2
    assert repeated == single
    assert hash(repeated) == hash(single)
    assert repeated.diff(single).changes == ()
    assert repeated.diff(single).delta_phi == 0
    assert compute.account_distance(single, repeated) == 0


def test_account_identity_on_construction_addition_and_decoding(transition):
    causes = actual.directed_account(transition, Direction.CAUSE, mechanisms=[0])
    effects = actual.directed_account(transition, Direction.EFFECT, mechanisms=[0])
    merged = causes + effects
    assert type(merged) is models.Account
    assert (effects + effects).get("OR") is effects[0]
    assert models.Account(iter((*merged, *merged))).causal_links == tuple(merged)
    assert (merged + merged)._sum_alpha == merged._sum_alpha
    assert merged[Direction.EFFECT, ("OR",)] is effects["OR"]
    with pytest.raises(FrozenInstanceError):
        merged.causal_links = ()
    with pytest.raises(ValueError, match="both directions"):
        models.DirectedAccount(merged)
    alternative = transition.find_actual_effect((0,), purviews=[1], allow_neg=True)
    assert alternative.purview != effects[0].purview
    with pytest.raises(ValueError, match="Conflicting"):
        models.Account((effects[0], alternative))
    with pytest.raises(ValueError, match="Conflicting"):
        _ = merged + models.DirectedAccount([alternative])
    wire = convert.to_schema(merged)
    duplicate = type(wire)(wire.causal_links * 2)
    assert tuple(convert.from_schema(duplicate)) == tuple(merged)
    conflict = type(wire)((*wire.causal_links, convert.to_schema(alternative)))
    with pytest.raises(ValueError, match="Conflicting"):
        convert.from_schema(conflict)


def test_query_resolves_algorithms_once_for_all_partitions_and_transitions(
    transition, monkeypatch
):
    calls = []
    original = formalism._resolve_ac_measures

    def resolve(*args, **kwargs):
        choices = original(*args, **kwargs)
        calls.append(choices)
        return choices

    monkeypatch.setattr(formalism, "_resolve_ac_measures", resolve)
    result = actual.causal_nexus(transition.substrate, X, X)
    assert result.alpha == pytest.approx(2)
    assert len(calls) == 1
    assert set(calls[0]) == {
        "alpha_measure",
        "partitioned_repertoire_scheme",
        "mechanism_partition_scheme",
    }
    assert all(callable(scheme) for scheme in calls[0].values())
    assert {(p.cause_indices, p.effect_indices) for p in result.nexus_ties} == {
        ((0,), (0,)),
        ((1,), (1,)),
    }


def test_support_is_local_to_the_observed_effects_and_background():
    # Both units copy unit 0. Observing only unit 1 leaves unit 0 unrestricted.
    substrate = Substrate(FactoredTPM.from_factors([np.eye(2)] * 2, [(0,), (0,)]))
    with pytest.raises(exceptions.TransitionUnreachableError):
        validate.transition_states(substrate, OFF, X)
    actual.Transition(substrate, OFF, X, (0,), (1,))
    with pytest.raises(exceptions.TransitionUnreachableError):
        actual.Transition(substrate, OFF, UNITS, (1,), (1,))
    noised = actual.Transition(substrate, OFF, UNITS, (1,), (1,), noise_background=True)
    assert noised.probability(Direction.EFFECT, (1,), (1,)) == 0.5


def test_noised_receivers_average_independently():
    # The two requested outcomes require different values of the noisy parent.
    tpm = FactoredTPM.from_factors([np.eye(3), np.eye(3), np.eye(3)], [(0,), (0,), (0,)])
    t = actual.Transition(
        Substrate(tpm), (0, 0, 0), (0, 1, 2), (1,), (1, 2), noise_background=True
    )
    assert t.probability(Direction.EFFECT, (1,), (1, 2)) == pytest.approx(1 / 9)


def test_transition_construction_never_builds_a_joint_repertoire(monkeypatch):
    n = 70
    substrate = Substrate(
        FactoredTPM.from_factors([np.eye(2)] * n, [((i - 1) % n,) for i in range(n)])
    )
    state = (1,) * n

    def forbidden(*args, **kwargs):
        pytest.fail("Support should not need a repertoire")

    monkeypatch.setattr(actual.Transition, "repertoire", forbidden)
    t = actual.Transition(substrate, state, state, range(n), range(n))
    assert t.probability(Direction.EFFECT, range(n), range(n)) == 1


@pytest.mark.parametrize("direction", Direction.both())
def test_enumeration_and_cache_are_scoped_before_building_the_powerset(
    monkeypatch, direction
):
    n = 10
    # Every unit is the OR of all units.
    tpm = np.ones((2**n, n))
    tpm[0] = 0
    substrate = Substrate(tpm)
    state = (1,) * n
    powerset = utils.powerset
    domains = []

    def counted(units, **kwargs):
        domains.append(tuple(units))
        return powerset(units, **kwargs)

    monkeypatch.setattr(utils, "powerset", counted)
    with config.override(cache_potential_purviews=True):
        live = []
        for unit in (1, 2, 1):
            cause, effect = direction.order(tuple(range(n)), (unit,))
            t = actual.Transition(substrate, state, state, cause, effect)
            live.append(t)
            expected = [(unit,)]
            assert t.potential_purviews(direction, (0,)) == expected
            assert t.potential_purviews(direction, (0,), [1, 2]) == expected
    assert domains == [(1,), (2,)]


@pytest.mark.parametrize("direction", list(Direction))
def test_distinct_cuts_match_dense_masks_in_first_seen_order(direction):
    n = 5
    substrate = Substrate(FactoredTPM.from_factors([np.eye(2)] * n, [(0,)] * n))
    state = (1,) * n
    t = actual.Transition(substrate, state, state, (0, 2, 4), (1, 4))
    expected = {}
    for d in Direction.both() if direction is Direction.BIDIRECTIONAL else (direction,):
        for inner in compute._ac_mechanism_partitions(
            t.mechanism_indices(d), t.purview_indices(d), t.unit_labels
        ):
            cut = models.DirectedJointPartition(d, inner, t.unit_labels)
            expected.setdefault(cut.cut_matrix(n).tobytes(), cut)
    assert list(compute._get_partitions(t, direction)) == list(expected.values())


@pytest.mark.parametrize("direction", Direction.both())
def test_directional_cuts_only_deduplicate_custom_schemes(
    transition, direction, monkeypatch
):
    def repeated(mechanism, purview, unit_labels):
        for inner in compute.all_joint_partitions(mechanism, purview, unit_labels):
            yield inner
            yield inner

    custom = list(compute._get_partitions(transition, direction, repeated))
    assert len(custom) == 9

    def forbidden(*args):
        pytest.fail("Joint partitions already have distinct cuts in one direction")

    monkeypatch.setattr(models.DirectedJointPartition, "removed_edges", forbidden)
    assert list(compute._get_partitions(transition, direction)) == custom


def test_null_label_consistency_and_directional_system_export(transition):
    pytest.importorskip("pandas")
    cause = transition.find_mip(Direction.CAUSE, UNITS, UNITS)
    effect = transition.find_mip(Direction.EFFECT, UNITS, UNITS)
    assert cause and not effect
    for analysis in (cause, effect, transition.find_actual_effect(UNITS, purviews=[])):
        assert analysis.to_pandas().iloc[0]["mechanism"] == ("OR", "AND")
    sia = actual.sia(transition)
    description = concise_partition(sia.partition)
    assert "OR→AND" in description and "AND→OR" in description
    partial = actual.sia(actual.Transition(transition.substrate, X, X, (0,), UNITS))
    row = partial.to_pandas().iloc[0]
    assert row["cause_indices"] == (0,)
    assert row["effect_indices"] == UNITS
