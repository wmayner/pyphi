"""Tests for predicate selection on distinction bags."""

import numpy as np
import pytest

from pyphi import examples
from pyphi.direction import Direction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.relations import relations
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG


@pytest.fixture(scope="module")
def xor_ces():
    return examples.xor_system().ces()


def test_filter_selects_by_predicate(xor_ces):
    result = xor_ces.distinctions.filter(lambda d: len(d.mechanism) == 2)
    assert all(len(d.mechanism) == 2 for d in result)
    assert len(result) == sum(1 for d in xor_ces.distinctions if len(d.mechanism) == 2)


def test_filter_preserves_subtype(xor_ces):
    assert isinstance(xor_ces.distinctions, ResolvedDistinctions)
    result = xor_ces.distinctions.filter(lambda _d: True)
    assert type(result) is type(xor_ces.distinctions)


def test_filter_on_unresolved_preserves_subtype(xor_ces):
    unresolved = UnresolvedDistinctions(xor_ces.distinctions)
    result = unresolved.filter(lambda _d: True)
    assert type(result) is UnresolvedDistinctions


def test_filter_empty_result(xor_ces):
    result = xor_ces.distinctions.filter(lambda _d: False)
    assert len(result) == 0
    assert type(result) is type(xor_ces.distinctions)


@pytest.mark.parametrize("cls", [UnresolvedDistinctions, ResolvedDistinctions])
def test_a_mechanism_has_at_most_one_distinction(xor_ces, cls):
    """Φ would count a distinction that is given twice, and its relations, twice."""
    first, *others = xor_ces.distinctions
    with pytest.raises(ValueError, match=r"got two for the units \(0, 1\)"):
        cls([first, *others, first])


def test_reducible_distinctions_are_not_part_of_a_structure():
    """φ_d > 0 is required of a distinction (Albantakis et al. 2023, Eq. 48)."""
    tpm = [[0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.5, 0.5]]
    with IIT_4_CONFIG:
        system = System(Substrate(tpm), (0, 0))
        everything = [system.distinction(m) for m in [(0,), (1,), (0, 1)]]
        # The pair has an irreducible cause, but its effect is reducible.
        pair = everything[-1]
        assert pair.cause.phi > 0
        assert pair.effect.phi == 0
        assert pair.effect_purview
        structure = system.ces(
            distinctions=UnresolvedDistinctions(everything), allow_unverified=True
        )
        assert structure.distinctions.mechanisms == ((0,), (1,))
        assert structure.relations.num_relations() == 3
        assert structure == system.ces()


def test_relations_need_distinctions_that_are_congruent_with_the_system():
    with IIT_4_CONFIG:
        system = examples.rule110_system()
        # Several states tie for the one that the system specifies, so its distinctions
        # are not compared with one of them.
        distinctions = system.distinctions()
        assert type(distinctions) is UnresolvedDistinctions
        with pytest.raises(TypeError, match="resolve_congruence"):
            relations(distinctions)
        resolved = distinctions.resolve_congruence(system.sia().system_state)
        number = relations(resolved).num_relations()
        assert number == system.ces().relations.num_relations() == 11


def test_a_mechanism_without_effect_can_be_given_with_the_others():
    with IIT_4_CONFIG:
        system = examples.basic_system()
        everything = [
            system.distinction(m) for m in powerset(system.unit_indices, nonempty=True)
        ]
        assert () in [d.effect_purview for d in everything]
        structure = system.ces(
            distinctions=UnresolvedDistinctions(everything), allow_unverified=True
        )
        assert structure == system.ces()


def test_mice_accepts_a_direction_as_an_integer(basic_analysis):
    """The method accepts the same directions as the methods of ``System``."""
    distinction = basic_analysis.distinctions[0]
    for cause, effect in (
        (Direction.CAUSE, Direction.EFFECT),
        (0, 1),
        (np.int64(0), np.int64(1)),
    ):
        assert distinction.mice(cause) is distinction.cause
        assert distinction.mice(effect) is distinction.effect
    for invalid in (Direction.BIDIRECTIONAL, "CAUSE", None, True):
        with pytest.raises(ValueError, match=r"Direction\.CAUSE or"):
            distinction.mice(invalid)


def test_the_specified_states_of_a_system_are_not_iterable(basic_analysis):
    """Otherwise a loop would use integers as directions and fail after two."""
    with pytest.raises(TypeError, match="not iterable"):
        iter(basic_analysis.sia.system_state)


def test_distinction_identity_includes_specified_states():
    """Two readings of the same purview specifying different states are
    different distinctions: they support different relations and different
    structure Phi, so equality and hash must separate them (matching the RIA
    layer, which compares and hashes its specified state).
    """
    import pyphi
    from pyphi.conf import config
    from pyphi.conf import presets
    from pyphi.models.distinction import Distinction

    with config.override(**presets.iit4_2023):
        result = pyphi.analyze(examples.basic_substrate(), (1, 0, 0))
        distinctions = list(result.ces.distinctions)
        target = next(d for d in distinctions if len(d.cause.state_ties) > 1)
        alt_cause = next(t for t in target.cause.state_ties if t != target.cause)
        alt = Distinction(target.mechanism, alt_cause, target.effect)
        # The alternative reading specifies a different cause state.
        assert tuple(target.cause.specified_state.state) != tuple(
            alt.cause.specified_state.state
        )
        assert target != alt
        assert hash(target) != hash(alt)
        assert len({target, alt}) == 2


def test_macro_system_never_equals_plain_system():
    """A MacroSystem and a plain System over its macro substrate are
    different analyses (the macro construction overrides the cause TPM), so
    they must not compare equal in either direction."""
    import numpy as np

    from pyphi.conf import config
    from pyphi.conf import presets
    from pyphi.macro.system import MacroSystem
    from pyphi.macro.units import MacroUnit
    from pyphi.substrate import Substrate
    from pyphi.system import System

    with config.override(**presets.iit4_2023):
        substrate = Substrate(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
        macro = MacroSystem.from_micro(
            substrate, (MacroUnit((0, 1), 1, (0, 0, 0, 1)),), ((0, 0),)
        )
        plain = System(
            macro.substrate,
            macro.state,
            subset=macro.unit_indices,
            external_indices=macro.external_indices,
        )
        assert macro != plain
        assert plain != macro
        assert len({macro, plain}) == 2
        assert plain not in [macro]


@pytest.fixture(scope="module")
def basic_analysis():
    import pyphi
    from test.conftest import IIT_4_CONFIG

    # Under IIT 4.0 (2023), basic_substrate in (0, 0, 0) specifies
    # B=(1,), C=(2,), AB=(0, 1), ABC=(0, 1, 2).
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        return pyphi.analyze(examples.basic_substrate(), (0, 0, 0))


@pytest.fixture(scope="module")
def basic_distinctions(basic_analysis):
    return basic_analysis.distinctions


class TestDistinctionsMechanismLookup:
    """Mechanism lookup, ``get``, and ``in`` on ``Distinctions`` match ``CES``."""

    @pytest.mark.parametrize(
        ("key", "mechanism"),
        [
            ("B", (1,)),
            (("B",), (1,)),
            ((1,), (1,)),
            (("A", "B"), (0, 1)),
            ((0, 1), (0, 1)),
            ([0, 1], (0, 1)),
            (("A", 1), (0, 1)),
            (("B", "A"), (0, 1)),
            ((1, 0), (0, 1)),
            (("C", "A", "B"), (0, 1, 2)),
        ],
    )
    def test_lookup_by_mechanism_matches_ces(
        self, basic_analysis, basic_distinctions, key, mechanism
    ):
        d = basic_distinctions[key]
        assert d.mechanism == mechanism
        assert d is basic_analysis.ces[key]

    def test_lookup_multi_label_and_numpy_indices(
        self, basic_analysis, basic_distinctions
    ):
        import numpy as np

        assert basic_distinctions["A", "B"] is basic_analysis.ces["A", "B"]
        assert basic_distinctions["A", "B", "C"] is basic_analysis.ces["A", "B", "C"]
        assert basic_distinctions[(np.int64(0), np.int64(1))] is basic_analysis.ces[0, 1]
        assert basic_distinctions[np.int64(1)] is basic_distinctions[1]

    def test_positional_and_slice_preserved(self, basic_distinctions):
        assert basic_distinctions[0].mechanism == (1,)
        assert basic_distinctions[-1].mechanism == (0, 1, 2)
        with pytest.raises(IndexError):
            basic_distinctions[len(basic_distinctions)]
        head = basic_distinctions[:2]
        assert isinstance(head, ResolvedDistinctions)
        assert [d.mechanism for d in head] == [(1,), (2,)]

    def test_lookup_on_unresolved_distinctions(self, basic_distinctions):
        unresolved = UnresolvedDistinctions(basic_distinctions)
        assert unresolved["A", "B"] is basic_distinctions["A", "B"]
        assert isinstance(unresolved[:2], UnresolvedDistinctions)
        assert ("A", "B") in unresolved
        assert unresolved.get("B") is basic_distinctions["B"]

    @pytest.mark.parametrize(
        ("key", "message"),
        [
            ("A", "specifies no distinction"),
            ((0,), "specifies no distinction"),
            (("B", "C"), "specifies no distinction"),
            ("Z", "unknown unit labels"),
            (("A", "Z"), "unknown unit labels"),
            ((9,), "out of range"),
            (("A", "A"), "more than once"),
        ],
    )
    def test_absent_or_unknown_mechanism_raises_key_error(
        self, basic_distinctions, key, message
    ):
        with pytest.raises(KeyError, match="collection of distinctions") as info:
            basic_distinctions[key]
        assert message in str(info.value)

    @pytest.mark.parametrize("key", [1.5, True, None, object()])
    def test_non_mechanism_key_raises_type_error(self, basic_distinctions, key):
        with pytest.raises(TypeError, match="a mechanism is a unit label or a sequence"):
            basic_distinctions[key]

    def test_get(self, basic_distinctions):
        assert basic_distinctions.get("B") is basic_distinctions["B"]
        assert basic_distinctions.get(("A", "B")) is basic_distinctions["A", "B"]
        assert basic_distinctions.get((0, 1, 2)) is basic_distinctions[0, 1, 2]
        assert basic_distinctions.get("A") is None
        assert basic_distinctions.get(("B", "C"), "missing") == "missing"
        assert basic_distinctions.get("Z") is None
        assert basic_distinctions.get((9,), 0) == 0
        with pytest.raises(TypeError):
            basic_distinctions.get(1)

    def test_contains(self, basic_distinctions):
        assert "B" in basic_distinctions
        assert ("A", "B") in basic_distinctions
        assert (0, 1) in basic_distinctions
        assert ["A", "B", "C"] in basic_distinctions
        assert "A" not in basic_distinctions
        assert ("B", "C") not in basic_distinctions
        assert "Z" not in basic_distinctions
        assert (9,) not in basic_distinctions
        assert 3 not in basic_distinctions
        assert None not in basic_distinctions
        assert basic_distinctions[0] in basic_distinctions
        assert basic_distinctions["A", "B"] in basic_distinctions

    def test_empty_distinctions_lookup(self):
        empty = ResolvedDistinctions(())
        with pytest.raises(IndexError):
            empty[0]
        with pytest.raises(TypeError):
            empty[1.5]
        with pytest.raises(TypeError):
            empty[True]
        with pytest.raises(KeyError, match="no distinctions"):
            empty["A"]
        with pytest.raises(KeyError, match="specifies no distinction"):
            empty[(0,)]
        assert empty.get("A") is None
        assert empty.get((0,), "missing") == "missing"
        assert "A" not in empty
        assert (0,) not in empty

    def test_unlabeled_distinctions_takes_indices_only(
        self, basic_distinctions, monkeypatch
    ):
        from pyphi.models.distinctions import Distinctions

        monkeypatch.setattr(Distinctions, "unit_labels", None)
        assert basic_distinctions[(0, 1)].mechanism == (0, 1)
        assert basic_distinctions[(1, 0)].mechanism == (0, 1)
        assert (0, 1) in basic_distinctions
        assert "B" not in basic_distinctions
        assert basic_distinctions.get("B") is None
        with pytest.raises(KeyError, match="no unit labels"):
            basic_distinctions["B"]
        with pytest.raises(KeyError, match=r"\(1, 2\) not in this collection"):
            basic_distinctions[(1, 2)]
