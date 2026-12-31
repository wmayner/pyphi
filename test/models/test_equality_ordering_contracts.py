"""The equality, hashing and ordering policy of result objects.

The policy is stated in the :mod:`pyphi.models.cmp` module docstring. These
tests hold every result class to it:

- unit labels never affect equality or the hash;
- equal objects have equal hashes, including after a copy or a pickle;
- the form in which a structure's relations are stored is not part of its
  value;
- ``<``, ``<=``, ``>`` and ``>=`` are defined within one kind of result and
  raise ``TypeError`` between kinds.
"""

import copy
import dataclasses
import itertools
import pickle

import pytest

import pyphi
from pyphi import actual
from pyphi import examples
from pyphi.models import cmp
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.relations.oracle import make_distinctions

STATE = (1, 0, 0)
OTHER_STATE = (0, 0, 0)
# ``basic_substrate`` is deterministic: (1, 0, 0) is followed by (0, 0, 1).
NEXT_STATE = (0, 0, 1)


def _relabeled(substrate, labels):
    return pyphi.Substrate(substrate.tpm.to_joint(), cm=substrate.cm, unit_labels=labels)


def _results(substrate, state, *, with_actual_causation=True):
    """One instance of each kind of result, computed on ``substrate``."""
    out = {}
    with pyphi.config.override(progress_bars=False):
        with IIT_4_CONFIG, pyphi.config.override(relation_computation="CONCRETE"):
            analysis = pyphi.analyze(substrate, state)
            out["complex"] = substrate.maximal_complex(state)
        distinction = analysis.ces.distinctions[0]
        out["sia"] = analysis.sia
        out["ces"] = analysis.ces
        out["distinctions"] = analysis.ces.distinctions
        out["distinction"] = distinction
        out["mic"] = distinction.cause
        out["mie"] = distinction.effect
        out["ria"] = analysis.sia.cause
        out["partition"] = analysis.sia.partition
        out["specified_state"] = analysis.sia.system_state.cause
        out["system_state"] = analysis.sia.system_state
        out["relation"] = min(
            analysis.ces.relations,
            key=lambda r: (len(r), sorted(tuple(d.mechanism) for d in r)),
        )
        with IIT_3_CONFIG:
            iit3 = pyphi.analyze(substrate, state)
        out["iit3_sia"] = iit3.sia
        out["iit3_ces"] = iit3.ces
        out["iit3_distinction"] = iit3.ces.distinctions[0]
        out["iit3_mic"] = iit3.ces.distinctions[0].cause
        if with_actual_causation:
            transition = actual.Transition(
                substrate, state, NEXT_STATE, (0, 1, 2), (0, 1, 2)
            )
            account = actual.account(transition)
            out["account"] = account
            out["causal_link"] = account[0]
            out["ac_ria"] = account[0].ria
            out["ac_sia"] = actual.sia(transition)
    return out


@pytest.fixture(scope="module")
def abc():
    return _results(examples.basic_substrate(), STATE)


@pytest.fixture(scope="module")
def xyz():
    """The same substrate and state as ``abc`` with other unit labels."""
    return _results(_relabeled(examples.basic_substrate(), ("X", "Y", "Z")), STATE)


@pytest.fixture(scope="module")
def other():
    """The same substrate as ``abc`` in another state."""
    return _results(examples.basic_substrate(), OTHER_STATE, with_actual_causation=False)


KINDS = [
    "sia",
    "ces",
    "distinctions",
    "distinction",
    "mic",
    "mie",
    "ria",
    "partition",
    "specified_state",
    "system_state",
    "relation",
    "complex",
    "iit3_sia",
    "iit3_ces",
    "iit3_distinction",
    "iit3_mic",
    "account",
    "causal_link",
    "ac_ria",
    "ac_sia",
]

# The kinds that define ``<``, and the ordering family each belongs to.
ORDERABLE = [
    "sia",
    "ces",
    "distinctions",
    "distinction",
    "mic",
    "mie",
    "ria",
    "relation",
    "complex",
    "iit3_sia",
    "iit3_ces",
    "iit3_distinction",
    "iit3_mic",
    "causal_link",
    "ac_ria",
    "ac_sia",
]


def _family(obj):
    return type(obj)._ordering_family


# Equality and hashing
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_fixtures_carry_different_labels(abc, xyz):
    assert abc["sia"].unit_labels != xyz["sia"].unit_labels
    assert abc["iit3_sia"].unit_labels != xyz["iit3_sia"].unit_labels
    assert abc["ac_sia"].unit_labels != xyz["ac_sia"].unit_labels


@pytest.mark.parametrize("kind", KINDS)
def test_labels_do_not_affect_equality_or_hash(abc, xyz, kind):
    assert abc[kind] == xyz[kind]
    assert not (abc[kind] != xyz[kind])  # noqa: SIM202  # exercises __ne__
    assert hash(abc[kind]) == hash(xyz[kind])


@pytest.mark.parametrize("kind", KINDS)
def test_equal_after_copy_and_pickle(abc, kind):
    original = abc[kind]
    assert original == original  # noqa: PLR0124  # reflexivity
    for duplicate in (copy.deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert duplicate == original
        assert hash(duplicate) == hash(original)


@pytest.mark.parametrize(
    "kind",
    ["sia", "ces", "distinctions", "complex", "iit3_sia", "iit3_ces", "system_state"],
)
def test_results_for_different_states_are_unequal(abc, other, kind):
    assert abc[kind] != other[kind]
    assert not (abc[kind] == other[kind])  # noqa: SIM201  # exercises __eq__


@pytest.mark.parametrize("kind", KINDS)
def test_equality_with_an_unrelated_object_is_false(abc, kind):
    assert abc[kind] != 3
    assert abc[kind] != "sia"
    assert abc[kind] is not None
    assert not (abc[kind] == object())  # noqa: SIM201  # exercises __eq__


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("sia", "iit3_sia"),
        ("sia", "ces"),
        ("sia", "ac_sia"),
        ("distinction", "mic"),
        ("mic", "mie"),
        ("ria", "ac_ria"),
        ("ria", "mic"),
    ],
)
def test_different_kinds_are_unequal(abc, first, second):
    assert abc[first] != abc[second]
    assert abc[second] != abc[first]


def test_relation_representation_is_not_part_of_a_structure_s_value(abc, other):
    for results in (abc, other):
        concrete = results["ces"]
        assert isinstance(concrete.relations, ConcreteRelations)
        analytical = dataclasses.replace(
            concrete, relations=AnalyticalRelations(concrete.distinctions)
        )
        assert analytical == concrete
        assert concrete == analytical
        assert hash(analytical) == hash(concrete)
        # The structures agree on Φ, so this is the same structure twice.
        assert float(analytical.big_phi) == pytest.approx(float(concrete.big_phi))


def test_analytical_structure_equals_its_recomputation_with_concrete_relations():
    substrate = examples.basic_substrate()
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        analytical = pyphi.analyze(substrate, OTHER_STATE).ces
        with pyphi.config.override(relation_computation="CONCRETE"):
            concrete = pyphi.analyze(substrate, OTHER_STATE).ces
    assert isinstance(analytical.relations, AnalyticalRelations)
    assert isinstance(concrete.relations, ConcreteRelations)
    assert analytical == concrete
    assert hash(analytical) == hash(concrete)
    assert len({analytical, concrete}) == 1


def test_structure_missing_a_relation_is_unequal_to_the_analytical_one(other):
    concrete = other["ces"]
    relations = sorted(
        concrete.relations, key=lambda r: sorted(tuple(d.mechanism) for d in r)
    )
    assert len(relations) > 1
    analytical = dataclasses.replace(
        concrete, relations=AnalyticalRelations(concrete.distinctions)
    )
    fewer = dataclasses.replace(concrete, relations=ConcreteRelations(relations[1:]))
    assert fewer != analytical
    assert analytical != fewer
    assert fewer != concrete


def test_structure_with_foreign_relations_is_unequal(abc, other):
    # Same system analysis and distinctions as ``abc``, with the relations of
    # another structure: the counts may or may not agree, and either way the
    # relata are not this structure's distinctions.
    structure = abc["ces"]
    analytical = dataclasses.replace(
        structure, relations=AnalyticalRelations(structure.distinctions)
    )
    foreign = dataclasses.replace(structure, relations=other["ces"].relations)
    assert foreign != analytical
    assert analytical != foreign


def test_fold_and_induced_views_compare_across_relation_representations(other):
    concrete = other["ces"]
    analytical = dataclasses.replace(
        concrete, relations=AnalyticalRelations(concrete.distinctions)
    )
    seed = concrete.distinctions[0].mechanism
    another = concrete.distinctions[1].mechanism
    assert analytical.fold([seed]) == concrete.fold([seed])
    assert hash(analytical.fold([seed])) == hash(concrete.fold([seed]))
    assert analytical.fold([seed]) != concrete.fold([another])
    assert analytical.induce([seed, another]) == concrete.induce([seed, another])


def test_folds_with_relations_to_different_distinctions_are_unequal():
    """Their relations are as many and as strong, but bind different mechanisms."""
    a, b, c = (((unit,), 0.5, {0: 1}, {0: 1}) for unit in range(3))
    one, two = (
        CauseEffectStructure(None, members, AnalyticalRelations(members))
        for members in map(make_distinctions, ([a, b], [a, c]))
    )
    listed = dataclasses.replace(two, relations=two.relations.materialize())
    one, two, listed = (structure.fold([(0,)]) for structure in (one, two, listed))
    assert one.relations.sum_phi() == listed.relations.sum_phi()
    assert one.relations.num_relations() == listed.relations.num_relations() == 2
    assert one != listed
    assert listed != one
    assert two == listed


def test_a_view_is_never_equal_to_a_full_structure(other):
    structure = other["ces"]
    every = [d.mechanism for d in structure.distinctions]
    assert structure.induce(every) != structure
    assert structure != structure.induce(every)
    assert structure.fold(every) != structure
    assert structure.fold(every) != structure.induce(every)


def test_resolution_marker_is_not_part_of_a_distinction_collection_s_value(other):
    members = list(other["distinctions"])
    resolved = ResolvedDistinctions(members)
    unresolved = UnresolvedDistinctions(members)
    assert resolved == unresolved
    assert unresolved == resolved
    assert hash(resolved) == hash(unresolved)
    assert resolved != ResolvedDistinctions(members[1:])


def test_result_diff_is_hashable_and_immutable(abc, other):
    diff = abc["sia"].diff(abc["sia"])
    assert hash(diff) == hash(abc["sia"].diff(abc["sia"]))
    assert diff == abc["sia"].diff(abc["sia"])
    assert diff != abc["sia"].diff(other["sia"])
    assert {diff: 1}[diff] == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        diff.delta_phi = 1.0


def test_result_diff_config_diff_is_a_read_only_mapping():
    from pyphi.models.diff import ResultDiff

    diff = ResultDiff(
        subject="Δφ_s = 0",
        level="system",
        delta_phi=0.0,
        mip_changed=False,
        config_diff={"numerics.precision": (13, 6)},
    )
    assert diff.config_diff == {"numerics.precision": (13, 6)}
    assert dict(diff.config_diff) == {"numerics.precision": (13, 6)}
    with pytest.raises(TypeError):
        diff.config_diff["numerics.precision"] = (13, 7)
    hash(diff)


# Ordering
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_ordering_families(abc, other):
    from pyphi.models import NullSystemIrreducibilityAnalysis
    from pyphi.models import SystemIrreducibilityAnalysis
    from pyphi.models.ces import InducedSubstructure
    from pyphi.models.ces import PhiFold
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    # A cause is ordered against an effect and against the analysis of any
    # purview, a null analysis against an analysis, a view against a structure.
    assert _family(abc["mic"]) is _family(abc["mie"])
    assert _family(abc["mic"]) is RepertoireIrreducibilityAnalysis
    assert NullSystemIrreducibilityAnalysis._ordering_family is (
        SystemIrreducibilityAnalysis
    )
    assert PhiFold._ordering_family is CauseEffectStructure
    assert InducedSubstructure._ordering_family is CauseEffectStructure
    assert ResolvedDistinctions._ordering_family is Distinctions
    assert UnresolvedDistinctions._ordering_family is Distinctions
    # The mixins themselves belong to no family.
    assert cmp.Orderable._ordering_family is None
    assert cmp.OrderableByPhi._ordering_family is None
    # The IIT 4.0 and IIT 3.0 system analyses are different kinds.
    assert _family(abc["sia"]) is not _family(abc["iit3_sia"])
    # Every orderable kind in the fixtures has a family.
    assert all(_family(abc[kind]) is not None for kind in ORDERABLE)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pair
        for pair in itertools.permutations(ORDERABLE, 2)
        # Same-family pairs are compared in the tests below.
        if {pair[0], pair[1]}
        not in (
            {"mic", "mie"},
            {"mic", "iit3_mic"},
            {"mie", "iit3_mic"},
            {"mic", "ria"},
            {"mie", "ria"},
            {"iit3_mic", "ria"},
            {"ces", "iit3_ces"},
            {"distinction", "iit3_distinction"},
        )
    ],
)
def test_ordering_between_kinds_raises(abc, first, second):
    a, b = abc[first], abc[second]
    assert _family(a) is not _family(b)
    for compare in (
        lambda: a < b,
        lambda: a <= b,
        lambda: a > b,
        lambda: a >= b,
    ):
        with pytest.raises(TypeError, match="not supported between instances"):
            compare()


@pytest.mark.parametrize("kind", ORDERABLE)
def test_ordering_against_a_non_result_raises(abc, kind):
    with pytest.raises(TypeError, match="not supported between instances"):
        abc[kind] < 3  # noqa: B015
    with pytest.raises(TypeError, match="not supported between instances"):
        3 < abc[kind]  # noqa: B015, SIM300


@pytest.mark.parametrize(
    "kind",
    [
        "sia",
        "ces",
        "distinctions",
        "distinction",
        "mic",
        "mie",
        "ria",
        "relation",
        "complex",
        "iit3_sia",
        "iit3_ces",
        "iit3_distinction",
        "iit3_mic",
    ],
)
def test_ordering_within_a_kind_is_consistent(abc, other, kind):
    a, b = abc[kind], other[kind]
    assert a <= a  # noqa: PLR0124
    assert a >= a  # noqa: PLR0124
    assert not a < a  # noqa: PLR0124
    assert not a > a  # noqa: PLR0124
    assert (a < b) == (b > a)
    assert (a > b) == (b < a)
    assert (a <= b) == (b >= a)
    assert not (a < b and a > b)
    # ``max`` and ``sorted`` work within a kind.
    assert max([a, b]) in (a, b)
    assert len(sorted([a, b])) == 2


def test_cause_and_effect_are_ordered_against_each_other(abc):
    mic, mie = abc["mic"], abc["mie"]
    assert (mic < mie) == (mie > mic)
    assert (mic <= mie) or (mic > mie)


def test_views_are_ordered_against_structures(other):
    structure = other["ces"]
    fold = structure.fold([structure.distinctions[0].mechanism])
    induced = structure.induce([structure.distinctions[0].mechanism])
    # All three wrap the same system analysis, whose φₛ is the ordering key,
    # so none is below another, and no comparison raises.
    for a, b in itertools.permutations([structure, fold, induced], 2):
        assert not a < b
        assert not a > b
    # ``<=`` holds between results with equal keys only when they are equal,
    # and a view is never equal to the structure it views.
    assert not fold <= structure
    assert fold <= structure.fold([structure.distinctions[0].mechanism])


def test_structures_are_ordered_by_system_integrated_information(abc, other):
    low, high = sorted([abc["ces"], other["ces"]], key=lambda ces: float(ces.sia.phi))
    if float(low.sia.phi) < float(high.sia.phi):
        assert low < high
        assert max([low, high]) is high
    else:
        assert not low < high
