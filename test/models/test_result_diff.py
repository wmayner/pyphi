"""Tests for pyphi.models.diff (result.diff())."""

import dataclasses
import re

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import examples
from pyphi.conf import presets
from pyphi.models import Distinction
from pyphi.partition import mechanism_partitions
from pyphi.relations import AnalyticalRelations
from test.relations.oracle import enumerate_relations
from test.relations.oracle import make_distinctions


def test_resultdiff_describe_and_pandas():
    from pyphi.models.diff import Change
    from pyphi.models.diff import ResultDiff

    rd = ResultDiff(
        subject="ΔΦ_s = +0.10",
        level="system",
        delta_phi=0.1,
        mip_changed=True,
        binding_direction_changed=False,
        changes=(
            Change(kind="distinction_gained", key=(0,), a_value=None, b_value=0.25),
        ),
        config_diff={"numerics.precision": (13, 6)},
    )
    assert "ΔΦ_s = +0.10" in repr(rd)
    assert "distinction gained" in repr(rd)
    assert "<" in rd._repr_html_()  # HTML backend rendered markup

    df = rd.to_pandas()
    assert list(df.columns) == ["category", "key", "a", "b"]
    # one row per change + one per config-diff entry + scalar rows
    assert (df["category"] == "distinction_gained").any()
    assert (df["category"] == "config").any()


def test_mip_reshuffle_not_flagged_but_real_change_is(s):
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.models.diff import _diff_common

    a = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    # Same analysis recomputed: identical phi, MIP is a co-optimal member of a.ties.
    b = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    common = _diff_common(a, b)
    assert common["mip_changed"] is False  # identical / tie-equivalent MIP
    assert float(common["delta_phi"]) == 0.0
    assert common["config_diff"] == {}


def test_two_reducible_results_have_no_changed_mip():
    # The first unit copies itself and the second is noise, so only a partition
    # that cuts the first from itself makes a difference.
    tpm = [[0.25, 0.5], [0.75, 0.5], [0.25, 0.5], [0.75, 0.5]]
    pair = (Direction.EFFECT, (0, 1), (0, 1))
    with pyphi.config.override(**presets.iit4_2023):
        system = pyphi.System(pyphi.Substrate(tpm), (0, 0))
        results = [
            system.find_mip(*pair, partitions=[partition])
            for partition in mechanism_partitions(*pair[1:])
        ]
        a, b, *_ = [ria for ria in results if ria.phi == 0]
        c = next(ria for ria in results if ria.phi > 0)
        assert a.partition != b.partition
        assert not a.diff(b).mip_changed
        assert a.diff(c).mip_changed
        assert c.diff(a).mip_changed


def _changes(a, b):
    return {(c.kind, c.key, c.a_value, c.b_value) for c in a.diff(b).changes}


@pytest.mark.parametrize("preset", ["iit3", "iit4_2023", "iit4_2026"])
def test_opposite_specified_states_are_changes(preset):
    # Each unit copies the other, with noise. In states (0, 0) and (1, 1) every φ and
    # every purview is the same, but all that is specified is the other way around.
    tpm = [[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]]
    with pyphi.config.override(**getattr(presets, preset)):
        a, b = (
            pyphi.System(pyphi.Substrate(tpm), state).ces() for state in [(0, 0), (1, 1)]
        )
        one, other = a.distinctions[0], b.distinctions[0]
        phi = one.phi
        assert phi == pytest.approx(other.phi)
        assert (one.cause.purview, one.effect.purview) == ((1,), (1,))

        changed = {("distinction_changed", (unit,), phi, phi) for unit in (0, 1)}
        if preset == "iit3":
            kind, states, system = "repertoire_changed", (None, None), set()
        else:
            kind, states = "specified_state_changed", ((0,), (1,))
            system = {(kind, side, (0, 0), (1, 1)) for side in ("CAUSE", "EFFECT")}

        assert _changes(one.cause, other.cause) == {(kind, "CAUSE", *states)}
        assert _changes(one.effect, other.effect) == {(kind, "EFFECT", *states)}
        assert _changes(one, other) == {
            (kind, "CAUSE", *states),
            (kind, "EFFECT", *states),
        }
        assert _changes(a.sia, b.sia) == (changed if preset == "iit3" else system)
        assert _changes(a, b) == changed | system

        for result in (one.cause, one.effect, one, a.sia, a):
            assert result.diff(result).changes == ()


def test_distinction_diff_names_the_changed_purview():
    # Both units have the same probabilities, so φ is the same over either.
    tpm = [[0.1, 0.1], [0.5, 0.5], [0.5, 0.5], [0.9, 0.9]]
    with pyphi.config.override(**presets.iit4_2023):
        system = pyphi.System(pyphi.Substrate(tpm), (0, 0))
        a, b = (
            Distinction((0,), system.mic((0,)), system.mie((0,), purviews=[purview]))
            for purview in [(0,), (1,)]
        )
    assert a.phi == b.phi
    assert _changes(a, b) == {("purview_changed", "EFFECT", (0,), (1,))}


def test_config_diff_surfaces_precision_change(s):
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.models.diff import _diff_common

    a = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    with pyphi.config.override(precision=6):
        b = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    common = _diff_common(a, b)
    assert "numerics.precision" in common["config_diff"]


def test_iit4_sia_diff(s):
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.models.diff import ResultDiff

    a = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    b = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    rd = a.diff(b)
    assert isinstance(rd, ResultDiff)
    assert rd.level == "system"
    assert float(rd.delta_phi) == 0.0
    assert rd.mip_changed is False


def test_diff_type_mismatch_raises(s):
    from pyphi.formalism import FORMALISM_REGISTRY

    a = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)

    with pytest.raises(TypeError):
        a.diff("not a result")


def test_ces_diff_distinctions_and_relations(s):
    from pyphi.formalism import iit3
    from pyphi.models.diff import ResultDiff

    with pyphi.config.override(**presets.iit3):
        a = iit3.ces(s)
        b = iit3.ces(s)
    rd = a.diff(b)
    assert isinstance(rd, ResultDiff)
    assert rd.level == "system"
    # identical CESs: no element changes
    assert rd.changes == ()
    assert float(rd.delta_phi) == 0.0


def test_mechanism_diff(s):
    from pyphi.formalism import iit3
    from pyphi.models.diff import ResultDiff

    with pyphi.config.override(**presets.iit3):
        da = iit3.concept(s, (1,))
        db = iit3.concept(s, (1,))
    rd = da.diff(db)
    assert isinstance(rd, ResultDiff)
    assert rd.level == "mechanism"
    assert float(rd.delta_phi) == 0.0
    # MICE delegates
    assert isinstance(da.cause.diff(db.cause), ResultDiff)


def test_ac_diff():
    from pyphi import actual
    from pyphi import examples
    from pyphi.direction import Direction
    from pyphi.models.diff import ResultDiff

    t = examples.prevention_transition()
    a = actual.sia(t, Direction.BIDIRECTIONAL)
    b = actual.sia(t, Direction.BIDIRECTIONAL)
    rd = a.diff(b)
    assert isinstance(rd, ResultDiff)
    assert rd.level == "system"
    assert float(rd.delta_phi) == 0.0

    acc_a = actual.account(t, Direction.BIDIRECTIONAL)
    acc_b = actual.account(t, Direction.BIDIRECTIONAL)
    rd_acc = acc_a.diff(acc_b)
    assert isinstance(rd_acc, ResultDiff)
    assert rd_acc.changes == ()  # identical accounts


def test_diff_is_total(s):
    """Every top-level result type diffs against another of its kind into a
    valid, renderable, exportable ResultDiff."""
    from pyphi import actual
    from pyphi import examples
    from pyphi.direction import Direction
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.formalism import iit3
    from pyphi.models.diff import ResultDiff

    pairs = []
    pairs.append(
        (
            FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s),
            FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s),
        )
    )
    with pyphi.config.override(**presets.iit3):
        pairs.append((iit3.sia(s), iit3.sia(s)))
        pairs.append((iit3.ces(s), iit3.ces(s)))
        da, db = iit3.concept(s, (1,)), iit3.concept(s, (1,))
        ria = s.find_mip(Direction.CAUSE, (1,), (0,))
    pairs.append((da, db))  # Distinction
    pairs.append((da.cause, db.cause))  # MICE
    pairs.append((ria, ria))  # RIA
    t = examples.prevention_transition()
    pairs.append(
        (
            actual.sia(t, Direction.BIDIRECTIONAL),
            actual.sia(t, Direction.BIDIRECTIONAL),
        )
    )
    pairs.append(
        (
            actual.account(t, Direction.BIDIRECTIONAL),
            actual.account(t, Direction.BIDIRECTIONAL),
        )
    )

    for a, b in pairs:
        rd = a.diff(b)
        name = type(a).__name__
        assert isinstance(rd, ResultDiff), name
        assert rd.level in {"system", "mechanism"}, name
        assert repr(rd)
        rd.to_pandas()


def _copies(noise, labels=("Ret", "V1")):
    """Two units that copy each other, with errors."""
    tpm = [[a, b] for b in (noise, 1 - noise) for a in (noise, 1 - noise)]
    tpm = [[b, a] for a, b in tpm]
    return pyphi.Substrate(tpm, unit_labels=labels)


def _rows(card, first):
    """The rows of a card that start with ``first``, each as a list of its cells."""
    rows = (line.strip("│ ") for line in str(card).splitlines())
    return [re.split(r" {2,}", row) for row in rows if row.startswith(first)]


def test_the_card_names_what_changed_in_words_and_labels():
    with pyphi.config.override(**presets.iit4_2023, relation_computation="CONCRETE"):
        a = pyphi.analyze(_copies(0.1), (0, 0))
        b = pyphi.analyze(_copies(0.2), (1, 1))
        renamed = pyphi.analyze(_copies(0.2, ("Ret", "MT")), (1, 1))
    phi = [[f"{d.phi:.6g}" for d in x.distinctions] for x in (a, b)]
    card = a.diff(b)
    assert _rows(card, "distinction") == [
        ["distinction changed", "Ret", phi[0][0], phi[1][0]],
        ["distinction changed", "V1", phi[0][1], phi[1][1]],
    ]
    assert _rows(card, "specified") == [
        ["specified state changed", "cause", "(0, 0)", "(1, 1)"],
        ["specified state changed", "effect", "(0, 0)", "(1, 1)"],
    ]
    # Both structures have the same relations, with other values.
    assert [row[:2] for row in _rows(card, "relation ")] == [
        ["relation changed", "Ret"],
        ["relation changed", "V1"],
    ]
    # A unit with two names is shown by its index.
    assert [row[1] for row in _rows(a.diff(renamed), "distinction")] == ["0", "1"]


def test_values_that_are_equal_up_to_rounding_are_not_changes():
    with pyphi.config.override(**presets.iit4_2023):
        a = pyphi.analyze(_copies(0.1), (0, 0))
        b = pyphi.analyze(_copies(0.1 + 1e-15), (0, 0))
    assert a.phi != b.phi
    assert a.big_phi != b.big_phi
    diff = a.diff(b)
    assert (diff.delta_phi, diff.delta_big_phi, diff.changes) == (0, 0, ())


def test_an_account_diff_lists_the_links_in_their_order():
    from pyphi import actual

    substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    a, b = (
        actual.account(actual.Transition(substrate, *states, (0, 1, 2), (0, 1, 2)))
        for states in [((1, 0, 0), (0, 1, 1)), ((0, 1, 1), (1, 1, 1))]
    )
    mine, theirs = (
        [(str(link.direction), link.mechanism, link._purview_key) for link in account]
        for account in (a, b)
    )
    changes = a.diff(b).changes
    lost = [c.key for c in changes if c.kind == "link_lost"]
    gained = [c.key for c in changes if c.kind == "link_gained"]
    assert lost == [key for key in mine if key not in theirs]
    assert gained == [key for key in theirs if key not in mine]
    assert len(lost) > 3


def test_ces_diff_with_differing_relation_sets():
    """Relation gained/lost changes on CESs whose relation sets differ."""
    from pyphi import examples
    from pyphi.models.diff import ResultDiff

    substrate = examples.basic_substrate()
    state_a = examples.basic_state()
    state_b = tuple(1 - s if i == 0 else s for i, s in enumerate(state_a))
    # Per-relation gained/lost rows require enumerating the relation set.
    with pyphi.config.override(**presets.iit4_2023, relation_computation="CONCRETE"):
        a = substrate.ces(state_a)
        b = substrate.ces(state_b)
    n_a = a.relations.num_relations()
    n_b = b.relations.num_relations()
    assert n_a != n_b  # precondition: the relation sets genuinely differ

    rd = a.diff(b)
    assert isinstance(rd, ResultDiff)
    relation_changes = [
        c for c in rd.changes if c.kind in ("relation_gained", "relation_lost")
    ]
    assert len(relation_changes) >= abs(n_b - n_a)
    for change in relation_changes:
        # Keys are deterministic: mechanisms in sorted order.
        assert change.key == tuple(sorted(change.key))


def test_ces_diff_relation_statistic_deltas_on_analytical():
    """Analytical relations produce relation statistic deltas (Σφ_r, count,
    per-degree) even though they cannot be enumerated for gained/lost rows."""
    from pyphi import examples
    from pyphi.relations import AnalyticalRelations

    substrate = examples.basic_substrate()
    state_a = examples.basic_state()
    state_b = tuple(1 - v if i == 0 else v for i, v in enumerate(state_a))
    with pyphi.config.override(**presets.iit4_2023, relation_computation="ANALYTICAL"):
        a = substrate.ces(state_a)
        b = substrate.ces(state_b)
    assert isinstance(a.relations, AnalyticalRelations)  # precondition
    rd = a.diff(b)
    kinds = {c.kind for c in rd.changes}
    # All three statistics differ, and no single relation is listed.
    assert {"relation_sum_phi", "relation_count", "relation_degree"} <= kinds
    assert not (kinds & {"relation_gained", "relation_lost"})


@pytest.fixture(scope="module")
def structure_of():
    """Return a structure of the given distinctions, with its relations listed or not."""
    with pyphi.config.override(**presets.iit4_2023):
        analyzed = examples.basic_substrate().ces(examples.basic_state())

    def build(members, listed):
        distinctions = make_distinctions(members)
        relate = enumerate_relations if listed else AnalyticalRelations
        return dataclasses.replace(
            analyzed, distinctions=distinctions, relations=relate(distinctions)
        )

    return build


@pytest.mark.parametrize("listed", [True, False])
def test_changes_of_the_relations_of_each_degree(structure_of, listed):
    members = [((0,), 0.5, {0: 1}, {0: 1}), ((1,), 0.25, {0: 1}, {0: 1})]
    before = structure_of(members, listed)
    # The third distinction has no self-relation, because its purviews don't overlap.
    after = structure_of([*members, ((2,), 0.5, {0: 1}, {1: 1})], listed)
    changes = {
        (change.kind, change.key): (change.a_value, change.b_value)
        for change in before.diff(after).changes
        if change.kind in ("relation_count", "relation_sum_phi", "relation_degree")
    }
    assert changes == {
        ("relation_count", None): (3, 6),
        ("relation_sum_phi", None): (1.0, 1.75),
        ("relation_degree", 2): ((1, 0.25), (3, 0.75)),
        ("relation_degree", 3): (None, (1, 0.25)),
    }


def test_a_relation_over_another_purview_is_a_change(structure_of):
    """The relations of both structures are as many and as strong."""
    before, after = (
        structure_of([((i,), 0.5, {unit: 1}, {unit: 1}) for i in range(2)], listed=True)
        for unit in (0, 1)
    )
    changes = [
        (change.kind, change.key)
        for change in before.diff(after).changes
        if change.kind.startswith("relation")
    ]
    assert changes == [
        ("relation_changed", mechanisms)
        for mechanisms in (((0,),), ((1,),), ((0,), (1,)))
    ]


def test_mip_reshuffle_and_genuine_change_branches():
    """Exercise both _mip_changed branches with genuinely different partitions.

    A tie-reshuffle (b picks a co-optimal member of a's tie set) is not a
    change; a partition outside a's tie set is.
    """
    from types import SimpleNamespace

    from pyphi.direction import Direction
    from pyphi.models import DirectedBipartition
    from pyphi.models.diff import _mip_changed

    p1 = DirectedBipartition(Direction.EFFECT, (0, 1), (2,))
    p2 = DirectedBipartition(Direction.EFFECT, (0, 2), (1,))
    p3 = DirectedBipartition(Direction.CAUSE, (1, 2), (0,))
    assert len({p.lex_key() for p in (p1, p2, p3)}) == 3  # genuinely distinct

    def tie(part):
        return SimpleNamespace(partition=part)

    a = SimpleNamespace(partition=p1, ties=[tie(p1), tie(p2)], phi=1.0)
    # Reshuffle: b selected the co-optimal p2.
    assert (
        _mip_changed(a, SimpleNamespace(partition=p2, ties=[tie(p2)], phi=1.0)) is False
    )
    # Genuine change: p3 is outside a's tie set.
    assert (
        _mip_changed(a, SimpleNamespace(partition=p3, ties=[tie(p3)], phi=0.5)) is True
    )


def test_distinction_diff_detects_genuine_mip_change(s):
    from pyphi.formalism import iit3

    with pyphi.config.override(**presets.iit3):
        da = iit3.concept(s, (1,))
        db = iit3.concept(s, (0, 1))
    assert da.diff(db).mip_changed
    assert not da.diff(da).mip_changed


# The symbol on the Δ row names the quantity that was subtracted
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def _summary_row_labels(diff):
    """The first cell of each row of the diff's card."""
    return [
        line.strip("│ ").split()[0]
        for line in str(diff).splitlines()
        if line.startswith("│ ") and line.strip("│ ")
    ]


def test_delta_symbol_defaults_follow_the_level():
    from pyphi.models.diff import ResultDiff

    system = ResultDiff(subject="s", level="system", delta_phi=0.5, mip_changed=False)
    mechanism = ResultDiff(
        subject="m", level="mechanism", delta_phi=0.5, mip_changed=False
    )
    assert system.delta_phi_symbol == "Δφ_s"
    assert mechanism.delta_phi_symbol == "Δφ"
    labelled = ResultDiff(
        subject="a",
        level="system",
        delta_phi=0.5,
        mip_changed=False,
        delta_phi_label="Δα",
    )
    assert labelled.delta_phi_symbol == "Δα"
    assert "Δα" in _summary_row_labels(labelled)
    assert "Δφ_s" not in _summary_row_labels(labelled)


def test_delta_big_phi_row_appears_only_when_set():
    from pyphi.models.diff import ResultDiff

    without = ResultDiff(subject="s", level="system", delta_phi=0.5, mip_changed=False)
    assert without.delta_big_phi is None
    assert "ΔΦ" not in _summary_row_labels(without)
    assert "delta_big_phi" not in list(without.to_pandas()["category"])
    with_big_phi = ResultDiff(
        subject="s",
        level="system",
        delta_phi=0.5,
        mip_changed=False,
        delta_big_phi=2.0,
    )
    assert _summary_row_labels(with_big_phi)[:2] == ["ΔΦ", "Δφ_s"]
    assert list(with_big_phi.to_pandas()["category"])[:2] == [
        "delta_big_phi",
        "delta_phi",
    ]


def test_iit4_sia_diff_is_labelled_system_phi(s):
    from pyphi.formalism import FORMALISM_REGISTRY

    sia = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    diff = sia.diff(sia)
    assert diff.delta_phi_symbol == "Δφ_s"
    assert diff.delta_big_phi is None
    assert "Δφ_s" in _summary_row_labels(diff)


def test_iit3_sia_diff_is_labelled_big_phi():
    from test.conftest import IIT_3_CONFIG

    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        a = pyphi.analyze(pyphi.examples.basic_substrate(), (1, 0, 0)).sia
        b = pyphi.analyze(pyphi.examples.basic_substrate(), (0, 0, 0)).sia
    diff = a.diff(b)
    assert diff.delta_phi_symbol == "ΔΦ"
    assert diff.subject.startswith("ΔΦ = ")
    labels = _summary_row_labels(diff)
    assert "ΔΦ" in labels
    assert "Δφ_s" not in labels


def _effect_of_two_inputs(p_only_a, p_only_b):
    """The actual effect of A and B, both ON, on a unit C that turned ON.

    C turns ON for sure if both are ON, and with the given probabilities if only one is.
    """
    from pyphi import actual

    tpm = np.full((8, 3), 0.5)
    tpm[:, 2] = np.tile([0, p_only_a, p_only_b, 1], 2)
    substrate = pyphi.Substrate(tpm, unit_labels="ABC")
    transition = actual.Transition(substrate, (1, 1, 0), (0, 0, 1), (0, 1), (2,))
    return transition.find_actual_effect((0, 1))


def test_causal_link_diff_considers_tied_partitions():
    """The minimum partition cuts C from A or from B, whichever matters less."""
    both, only_a, only_b = (
        _effect_of_two_inputs(p, q) for p, q in ((0.5, 0.5), (0.4, 0.6), (0.6, 0.4))
    )
    assert len(both.ria.partition_ties) == 2
    assert not both.diff(only_a).mip_changed
    assert not both.diff(only_b).mip_changed
    # The two inputs change roles, so α is the same but the partition is not.
    assert only_a.alpha == pytest.approx(only_b.alpha)
    assert only_a.diff(only_b).mip_changed


def test_actual_causation_diffs_name_the_compared_quantity():
    from pyphi import actual

    substrate = pyphi.examples.basic_substrate()
    first = actual.Transition(substrate, (1, 0, 0), (0, 0, 1), (0, 1, 2), (0, 1, 2))
    second = actual.Transition(substrate, (0, 0, 0), (0, 0, 0), (0, 1, 2), (0, 1, 2))
    with pyphi.config.override(progress_bars=False):
        sia_diff = actual.sia(first).diff(actual.sia(second))
        account_diff = actual.account(first).diff(actual.account(second))
    assert sia_diff.delta_phi_symbol == "Δ𝒜"
    assert sia_diff.subject.startswith("Δ𝒜 = ")
    assert "Δ𝒜" in _summary_row_labels(sia_diff)
    assert account_diff.delta_phi_symbol == "ΔΣα"
    assert "ΔΣα" in _summary_row_labels(account_diff)
    for diff in (sia_diff, account_diff):
        assert "Δφ_s" not in _summary_row_labels(diff)
        assert "Δφ" not in _summary_row_labels(diff)


def test_a_different_subset_is_not_a_different_substrate():
    substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    with pyphi.config.override(**presets.iit4_2026):
        ab, bc = (
            pyphi.analyze(substrate, (0, 1, 1), subset=subset)
            for subset in (("A", "B"), ("B", "C"))
        )
    for delta in (ab.diff(bc), ab.sia.diff(bc.sia), ab.ces.diff(bc.ces)):
        assert delta.substrate_note == "Different units: AB and BC."
    assert ab.diff(ab).substrate_note is None
