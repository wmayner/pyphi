"""Tests for relabeling cause-effect structures through index bijections."""

import dataclasses

import numpy as np
import pytest

import pyphi
from pyphi import AxisScope
from pyphi import CESScope
from pyphi import examples
from pyphi.automorphism import structure_signature
from pyphi.labels import UnitLabels
from pyphi.models import partitions as partition_classes
from pyphi.models.partitions import DirectedJointPartition
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import TotalCut
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.relabel import relabel_distinction
from pyphi.relabel import relabel_ria
from pyphi.relabel import relabel_sia
from pyphi.relabel import relabel_state_specification
from pyphi.relabel import relabel_system_state
from test import example_substrates as es
from test.conftest import IIT_4_CONFIG
from test.formalism.search_results import assert_same_mice
from test.formalism.search_results import assert_same_mip

PERM = (2, 0, 1)  # new index i holds old node PERM[i]


@pytest.fixture(scope="module")
def grid3_ces():
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        return examples.grid3_system().ces()


@pytest.fixture(scope="module")
def permuted_ces():
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        return es.permuted_system(examples.grid3_system(), PERM).ces()


@pytest.fixture(scope="module")
def relabeled(grid3_ces):
    mapping = {old: PERM.index(old) for old in range(3)}
    return grid3_ces.relabel(mapping)


def test_relabel_matches_recomputation(relabeled, permuted_ces):
    # relabeling the structure equals recomputing on the permuted system,
    # at signature resolution
    assert structure_signature(relabeled) == structure_signature(permuted_ces)


def test_renumbered_analysis_of_a_reducible_system_equals_a_new_one():
    """The search stops at the first partition that shows that φₛ is 0. Which one comes
    first depends on the order of the units, so it doesn't count."""
    tpm = [[0.1, 0.3], [0.7, 0.4], [0.4, 0.1], [0.6, 0.6]]
    exchanged = [[0.3, 0.1], [0.1, 0.4], [0.4, 0.7], [0.6, 0.6]]
    with IIT_4_CONFIG:
        renumbered = pyphi.Substrate(tpm).ces((0, 1)).relabel((1, 0))
        new = pyphi.Substrate(exchanged).ces((1, 0))
    assert new.sia.phi == 0
    assert renumbered.sia.partition != new.sia.partition
    assert renumbered.sia.signed_phi != pytest.approx(new.sia.signed_phi)
    assert renumbered.sia == new.sia
    assert hash(renumbered.sia) == hash(new.sia)
    assert renumbered == new
    assert renumbered.diff(new).changes == ()


def test_analyses_over_different_partitions_differ_if_the_system_is_irreducible():
    with IIT_4_CONFIG:
        system = examples.grid3_system()
        sia = system.sia()
        partitions = system_partitions(system.unit_indices)
        cut_most = max(partitions, key=lambda p: p.num_connections_cut())
        other = system.sia(partitions=[cut_most])
    assert 0 < sia.phi < other.phi
    for field in ("partition", "cause", "effect"):
        changed = dataclasses.replace(sia, **{field: getattr(other, field)})
        assert changed != sia
    assert dataclasses.replace(sia) == sia


def test_relabel_preserves_aggregates(grid3_ces, relabeled):
    assert relabeled.big_phi == pytest.approx(grid3_ces.big_phi)
    assert relabeled.sum_phi_distinctions == pytest.approx(
        grid3_ces.sum_phi_distinctions
    )
    assert relabeled.relations.num_relations() == grid3_ces.relations.num_relations()
    assert float(relabeled.sia.phi) == pytest.approx(float(grid3_ces.sia.phi))


def test_relabel_round_trip(grid3_ces, relabeled):
    mapping = {old: PERM.index(old) for old in range(3)}
    inverse = {new: old for old, new in mapping.items()}
    back = relabeled.relabel(inverse)
    assert structure_signature(back) == structure_signature(grid3_ces)


@pytest.mark.parametrize(
    ("make", "purviews", "states", "partitions"),
    [
        (examples.rule110_system, 3, 0, 1),
        (examples.xor_system, 0, 4, 9),
        (es.ring_with_ties, 15, 0, 17),
    ],
)
def test_ties_are_renumbered_and_listed_as_in_a_new_analysis(
    make, purviews, states, partitions
):
    """The numbers say how many of the causes and effects have ties of each kind."""
    system = make()
    order = (1, 0, *range(2, len(system)))
    mapping = {old: order.index(old) for old in order}
    with IIT_4_CONFIG:
        distinctions = system.all_distinctions()
        new = es.permuted_system(system, order).all_distinctions()
    counts = [0, 0, 0]
    for distinction in distinctions:
        moved = relabel_distinction(distinction, mapping)
        expected = new[moved.mechanism]
        for direction in pyphi.Direction.both():
            tied = moved[direction].purview_ties
            # An analysis chooses the first of those that tie.
            first = tied[0].state_ties[0].partition_ties[0]
            assert_same_mice(first, expected[direction])
            for one, other in zip(tied, expected[direction].purview_ties, strict=True):
                assert_same_mip(one.state_ties[0].partition_ties[0], other)
                counts[1] += len(one.state_ties) > 1
                counts[2] += sum(len(tie.partition_ties) > 1 for tie in one.state_ties)
            counts[0] += len(tied) > 1
    assert counts == [purviews, states, partitions]


def test_tied_states_of_a_system_are_renumbered_and_listed_as_in_a_new_analysis():
    system = pyphi.System(es.majority_ring_substrate(4, beta=0.7), (1, 0, 0, 0))
    order = (1, 0, 2, 3)

    def pairs(sia):
        states = [tie.system_state for tie in sia.ties]
        return tuple((state.cause.state, state.effect.state) for state in states)

    with IIT_4_CONFIG:
        original = system.sia()
        new = es.permuted_system(system, order).sia()
    renumbered = relabel_sia(original, order)
    exchanged = [
        tuple(tuple(state[i] for i in order) for state in pair)
        for pair in pairs(original)
    ]
    assert pairs(renumbered) == pairs(new) == tuple(sorted(exchanged, reverse=True))
    assert pairs(renumbered) != tuple(exchanged)
    assert renumbered.state_tie == new.state_tie
    for tie in renumbered.ties:
        assert tie.ties == renumbered.ties
        causes = tie.system_state.cause.ties
        assert [spec.state for spec in causes] == [cause for cause, _ in pairs(new)]


@pytest.mark.parametrize("direction", pyphi.Direction.both())
def test_a_renumbered_partition_gives_the_same_phi_in_the_renumbered_network(
    relabeled, direction
):
    system = es.permuted_system(examples.grid3_system(), PERM)
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        for distinction in relabeled.distinctions:
            found = distinction[direction]
            again = system.evaluate_partition(
                direction,
                found.mechanism,
                found.purview,
                found.partition,
                state=found.specified_state,
            )
            assert again.phi == pytest.approx(found.phi)


def test_the_parts_of_a_renumbered_partition_are_in_the_usual_order():
    """Among the partitions of the renumbered units, there is the same one."""
    mapping = {0: 2, 1: 0, 2: 1, 3: 3}
    expected = [tuple(p) for p in all_joint_partitions((0, 1, 2), (0, 2, 3))]
    partitions = all_joint_partitions((0, 1, 2), (0, 1, 3))
    found = [tuple(p.relabel(mapping)) for p in partitions]
    assert found != expected
    assert sorted(found, key=expected.index) == expected


def test_a_partition_of_every_class_can_be_renumbered():
    units = 0, 2, 7
    mapping = {0: 5, 2: 3, 7: 4}
    inverse = {new: old for old, new in mapping.items()}
    of_mechanisms = [
        partition
        for scheme in partition_types.values()
        for partition in scheme((0, 2), (2, 7))
    ]
    partitions = [
        NullCut(units),
        TotalCut(units),
        *of_mechanisms,
        *(
            DirectedJointPartition(direction, partition)
            for direction in pyphi.Direction.both()
            for partition in of_mechanisms
        ),
        *(p for scheme in system_partition_types.values() for p in scheme(units)),
    ]
    labels = UnitLabels("XYZ", (3, 4, 5))
    for partition in partitions:
        moved = partition.relabel(mapping, labels)
        assert type(moved) is type(partition)
        assert moved.indices == (3, 4, 5)
        assert moved.removed_edges() == {
            (mapping[a], mapping[b]) for a, b in partition.removed_edges()
        }
        assert moved.unit_labels is labels
        assert moved.relabel(inverse) == partition
    base = partition_classes._PartitionBase
    assert {type(partition) for partition in partitions} == {
        value
        for value in vars(partition_classes).values()
        if isinstance(value, type) and issubclass(value, base) and value is not base
    }


def test_identity_relabel_is_signature_noop(grid3_ces):
    identity = {i: i for i in range(3)}
    assert structure_signature(grid3_ces.relabel(identity)) == structure_signature(
        grid3_ces
    )


def test_relabel_repr_does_not_crash(relabeled):
    assert repr(relabeled)
    assert repr(relabeled.sia)
    assert repr(relabeled.distinctions[0])


def test_relabel_rejects_views(grid3_ces):
    view = grid3_ces.induce(list(grid3_ces.distinctions)[:2])
    with pytest.raises(ValueError, match="parent structure"):
        view.relabel({i: i for i in range(3)})


def test_relabel_rejects_non_bijection(grid3_ces):
    with pytest.raises(ValueError, match="injective"):
        grid3_ces.relabel({0: 0, 1: 0, 2: 2})


def test_relabel_rejects_partial_mapping(grid3_ces):
    with pytest.raises(ValueError, match="cover"):
        grid3_ces.relabel({0: 1, 1: 0})


def test_relabel_preserves_selection_margins(grid3_ces, relabeled):
    original = grid3_ces.sia
    assert (relabeled.sia.partition_margin is None) == (
        original.partition_margin is None
    )
    if original.partition_margin is not None:
        assert float(relabeled.sia.partition_margin) == pytest.approx(
            float(original.partition_margin)
        )
    for direction, margin in original.state_margins.items():
        relabeled_margin = relabeled.sia.state_margins[direction]
        if margin is None:
            assert relabeled_margin is None
        else:
            assert float(relabeled_margin) == pytest.approx(float(margin))


def test_relabel_reorders_runner_up_state():
    # The retained second-best state is position-aligned to the purview, so
    # relabeling must reorder it by the same bijection it applies to the
    # specified state. xor's effect runner-up state (1, 0, 0) is asymmetric
    # under this permutation, so a wrong-direction or dropped reorder is
    # detectable; grid3's uniform (1, 1, 1) runner-up state could not detect
    # one. The oracle is an independent hand-computed reorder, not the
    # permuted-system recomputation, which uses the inverse convention and so
    # matches only at the label-invariant signature level.
    from pyphi.direction import Direction

    mapping = {old: PERM.index(old) for old in range(3)}

    def reorder(state):
        out = [None] * len(state)
        for old, value in enumerate(state):
            out[mapping[old]] = value
        return tuple(out)

    saw_asymmetric = False
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        original = examples.xor_system().ces()
        relabeled = original.relabel(mapping)

        for direction in Direction.both():
            orig_spec = original.sia.system_state[direction]
            rel_spec = relabeled.sia.system_state[direction]
            if orig_spec.runner_up_state is None:
                assert rel_spec.runner_up_state is None
                continue
            assert rel_spec.runner_up_state == reorder(orig_spec.runner_up_state)
            # the runner-up state reorders exactly as the specified state does
            assert rel_spec.state == reorder(orig_spec.state)
            if len(set(orig_spec.runner_up_state)) > 1:
                saw_asymmetric = True
    assert saw_asymmetric, "test did not exercise an asymmetric runner-up state"


@pytest.mark.parametrize("perm", [(2, 0, 1), (1, 2, 0), (1, 0, 2)])
def test_relabel_rewrites_the_runner_up_partition(perm):
    # The runner-up partition is relabeled with the minimum partition: it
    # severs the image of the connections it severed before.
    system = examples.basic_system()
    with pyphi.config.override(
        **pyphi.iit4_2026, progress_bars=False, shortcircuit_sia=False
    ):
        ces = system.ces()
        permuted = es.permuted_system(system, perm).ces()
    assert ces.sia.runner_up is not None
    mapping = {old: perm.index(old) for old in range(3)}
    relabeled = ces.relabel(mapping, unit_labels=permuted.sia.unit_labels)
    original = ces.sia.runner_up
    runner_up = relabeled.sia.runner_up
    assert runner_up.partition.unit_indices == (0, 1, 2)
    assert runner_up.partition.removed_edges() == {
        (mapping[a], mapping[b]) for a, b in original.partition.removed_edges()
    }
    assert runner_up.phi == original.phi
    assert runner_up.normalized_phi == original.normalized_phi
    assert runner_up.gap == original.gap
    assert runner_up.partition.unit_labels is permuted.sia.unit_labels


def test_relabel_null_analysis(reducible):
    with IIT_4_CONFIG:
        original = reducible.ces()
        renamed = original.relabel({0: 1, 1: 0})
    assert type(renamed.sia) is type(original.sia)
    assert renamed.sia.reasons == original.sia.reasons
    assert renamed.sia.reasons
    assert renamed.sia.partition.indices == renamed.sia.unit_indices
    assert renamed.sia.config is original.sia.config
    assert renamed.sia.provenance is original.sia.provenance


@pytest.mark.parametrize("direction", pyphi.Direction.both())
def test_relabel_one_direction(direction):
    system = examples.basic_system()
    mapping = {old: PERM.index(old) for old in range(3)}
    with IIT_4_CONFIG:
        original = system.sia(directions=(direction,))
        renamed = relabel_sia(original, mapping)
    assert renamed.unit_labels is original.unit_labels
    assert renamed.system_state[direction].unit_labels is original.unit_labels
    assert renamed.system_state[direction.flip()] is None
    assert getattr(renamed, direction.flip().name.lower()) is None
    assert renamed.partition_score == original.partition_score
    assert renamed.system_state[direction].state == tuple(
        original.system_state[direction].state[i] for i in PERM
    )
    assert renamed.partition.removed_edges() == {
        (mapping[a], mapping[b]) for a, b in original.partition.removed_edges()
    }


@pytest.mark.parametrize("perm", [(1, 0, 2), (1, 2, 0)])
def test_relabel_subsystem_keeps_background_axes(perm):
    full = pyphi.System(examples.grid3_substrate(), (0, 1, 0))
    permuted = es.permuted_system(full, perm)
    mapping = {i: perm.index(i) for i in (0, 1)}
    labels = UnitLabels(("X", "Y", "Z"), range(3))
    with IIT_4_CONFIG:
        original = pyphi.System(full.substrate, full.state, subset=(0, 1)).ces()
        renamed = original.relabel(mapping, unit_labels=labels)
        direct = pyphi.System(
            permuted.substrate, permuted.state, subset=sorted(mapping.values())
        ).ces()
        restored = renamed.relabel(
            {new: old for old, new in mapping.items()}, full.substrate.unit_labels
        )
        assert structure_signature(renamed) == structure_signature(direct)
        assert structure_signature(restored) == structure_signature(original)
    assert renamed.sia.current_state == direct.sia.current_state
    units = direct.sia.unit_indices
    own_labels = UnitLabels(labels.coerce_to_labels(units), units)
    for direction in pyphi.Direction.both():
        actual = renamed.sia.system_state[direction]
        expected = direct.sia.system_state[direction]
        assert actual.unit_labels == own_labels
        for distinction in renamed.distinctions:
            assert distinction[direction].specified_state.unit_labels == own_labels
        np.testing.assert_allclose(actual.repertoire, expected.repertoire)
        np.testing.assert_allclose(
            actual.unconstrained_repertoire, expected.unconstrained_repertoire
        )


def test_relabel_sia_validates_mapping():
    system = examples.basic_system()
    with IIT_4_CONFIG:
        sia = system.sia()
    with pytest.raises(ValueError, match="cover"):
        relabel_sia(sia, {0: 1, 1: 0})
    with pytest.raises(ValueError, match="injective"):
        relabel_sia(sia, {0: 0, 1: 0, 2: 2})


def test_relabel_sia_accepts_superset_mapping_on_subsystem():
    full = pyphi.System(examples.grid3_substrate(), (0, 1, 0))
    with IIT_4_CONFIG:
        sub_sia = pyphi.System(full.substrate, full.state, subset=(0, 1)).sia()
    renamed = relabel_sia(sub_sia, {0: 1, 1: 0, 2: 2})
    assert renamed.unit_indices == (0, 1)
    assert float(renamed.phi) == pytest.approx(float(sub_sia.phi))


def _triad_analysis():
    tpm = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
        ],
        dtype=float,
    )
    tpm = 0.95 * tpm + 0.05 * (1.0 - tpm)
    sub = pyphi.Substrate(tpm, unit_labels=("A", "B", "M"))
    with IIT_4_CONFIG:
        return pyphi.analyze(sub, (1, 1, 1), compute="full", progress=False)


def _distinction_signature(distinctions):
    items = (
        distinctions.distinctions
        if hasattr(distinctions, "distinctions")
        else distinctions
    )
    return sorted(
        (
            tuple(d.mechanism),
            tuple(d.cause.purview),
            tuple(d.effect.purview),
            float(d.phi),
        )
        for d in items
    )


def test_relabel_accepts_tuple_permutation_for_sia_and_ces():
    from pyphi import relabel

    ps = _triad_analysis()
    perm = (2, 0, 1)
    mapping = {0: 2, 1: 0, 2: 1}
    assert relabel.relabel_sia(ps.sia, perm) == relabel.relabel_sia(ps.sia, mapping)
    by_tuple = relabel.relabel_ces(ps.ces, perm)
    by_dict = relabel.relabel_ces(ps.ces, mapping)
    assert _distinction_signature(by_tuple) == _distinction_signature(by_dict)
    assert float(by_tuple.big_phi) == float(by_dict.big_phi)
    assert relabel.relabel_ces(ps.ces, list(perm)).sia == by_dict.sia


def test_relabel_ces_accepts_resolved_distinctions():
    from pyphi import relabel
    from pyphi.models.distinctions import ResolvedDistinctions

    ps = _triad_analysis()
    distinctions = ps.distinctions
    assert isinstance(distinctions, ResolvedDistinctions)
    relabeled = relabel.relabel_ces(distinctions, (2, 0, 1))
    assert isinstance(relabeled, ResolvedDistinctions)
    expected = relabel.relabel_ces(ps.ces, {0: 2, 1: 0, 2: 1})
    assert _distinction_signature(relabeled) == _distinction_signature(expected)
    assert relabeled.resolution_method == distinctions.resolution_method


def test_relabel_distinctions_preserves_composition_evidence():
    from pyphi.relabel import relabel_ces

    off = np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
    with IIT_4_CONFIG:
        ces = pyphi.Substrate(1 - off).ces((0, 0))
    original = ces.distinctions
    assert original.composition.status == "indeterminate"
    same = relabel_ces(original, (0, 1))
    assert same.system_fingerprint == original.system_fingerprint is not None
    moved = relabel_ces(original, (1, 0))
    assert moved.system_fingerprint is None
    assert moved.composition == relabel_ces(ces, (1, 0)).distinctions.composition
    assert moved.composition.options[0].mechanism == (0,)
    assert relabel_ces(moved, (1, 0)).composition == original.composition


@pytest.mark.parametrize("field", ["mechanisms", "cause_purviews"])
@pytest.mark.parametrize(
    "limit",
    [{"within": (0, 1, 3)}, {"explicit": ((0,), (0, 1), (2, 3))}, {"containing": (3,)}],
)
def test_relabel_a_scope_that_names_a_unit_outside_the_system(field, limit):
    """Compare with an analysis of the renumbered network, in which unit 3 is
    outside the system too."""
    from test.golden.perf_fixtures import noisy_ring

    new_index = {0: 2, 1: 0, 2: 1, 3: 3}
    old_index = [1, 2, 0, 3]

    def renumber(units):
        if isinstance(units[0], tuple):
            return tuple(map(renumber, units))
        return tuple(sorted(new_index[u] for u in units))

    def analyze(substrate, state, limit):
        scope = CESScope(**{field: AxisScope(**limit)})
        return pyphi.analyze(substrate, state, subset=(0, 1, 2), scope=scope).ces

    ring = noisy_ring(4, seed=1)
    table = np.transpose(ring.tpm.to_joint(), (*old_index, 4, 5))[..., old_index, :]
    renumbered = pyphi.Substrate(table, cm=ring.cm[np.ix_(old_index, old_index)])
    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        ces = analyze(ring, (0, 1, 0, 0), limit)
        expected = analyze(
            renumbered, (1, 0, 0, 0), {k: renumber(v) for k, v in limit.items()}
        )
    assert ces.scope is not None
    complete = ces.relabel(new_index)
    assert structure_signature(complete) == structure_signature(expected)
    assert complete.scope == expected.scope

    # Unit 3 needs no new index, since no mechanism or purview contains it.
    system_only = ces.relabel({0: 2, 1: 0, 2: 1})
    assert structure_signature(system_only) == structure_signature(expected)
    axis = getattr(system_only.scope, field)
    allowed = getattr(expected.scope, field)
    for units in pyphi.utils.powerset(range(3), nonempty=True):
        assert axis.admits(units) == allowed.admits(units)


def test_relabel_requires_labels_for_the_new_indices(grid3_ces):
    with pytest.raises(ValueError, match=r"\[5, 6, 7\] have no label"):
        grid3_ces.relabel({0: 5, 1: 6, 2: 7})
    with pytest.raises(ValueError, match=r"\[5\] have no label"):
        relabel_sia(grid3_ces.sia, {0: 0, 1: 1, 2: 5})
    labels = UnitLabels("XYZ", (5, 6, 7))
    moved = grid3_ces.relabel({0: 5, 1: 6, 2: 7}, unit_labels=labels)
    assert "XYZ" in str(moved.sia)


def test_a_renumbered_part_has_the_labels_of_the_renumbered_structure(grid3_ces):
    mapping = {0: 2, 1: 0, 2: 1}
    structure = grid3_ces.relabel(mapping)
    labels = structure.unit_labels
    state = relabel_system_state(grid3_ces.sia.system_state, mapping)
    assert state.cause.unit_labels == state.effect.unit_labels == labels
    for distinction in grid3_ces.distinctions:
        moved = relabel_distinction(distinction, mapping)
        expected = structure.distinctions[moved.mechanism]
        assert moved == expected
        assert moved.unit_labels == labels
        assert moved.purview_union == expected.purview_union
        cause = relabel_ria(distinction.cause, mapping)
        assert cause.unit_labels == cause.partition.unit_labels == labels
        specified = relabel_state_specification(cause.specified_state, mapping)
        assert specified.unit_labels == labels
        assert distinction.cause.partition.relabel(mapping).unit_labels == labels


def test_a_renumbered_part_needs_labels_for_the_new_indices(grid3_ces):
    distinction = grid3_ces.distinctions[0]
    mapping = {0: 5, 1: 6, 2: 7}
    with pytest.raises(ValueError, match=r"\[5, 6, 7\] have no label"):
        relabel_distinction(distinction, mapping)
    labels = UnitLabels("XYZ", (5, 6, 7))
    assert relabel_distinction(distinction, mapping, labels).unit_labels == labels


def test_relabel_rejects_unresolved_distinctions():
    from pyphi.relabel import relabel_ces

    with IIT_4_CONFIG:
        distinctions = examples.grid3_system().all_distinctions()
    with pytest.raises(TypeError, match="UnresolvedDistinctions"):
        relabel_ces(distinctions, {0: 2, 1: 0, 2: 1})
