"""Complexes and the candidates that they exclude, as objects."""

import pandas as pd
import pytest

import pyphi
from pyphi import validate
from pyphi.direction import Direction
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.models import DirectedBipartition
from pyphi.models import IIT3SystemIrreducibilityAnalysis
from pyphi.models import NullCut
from pyphi.models.complex import Complex
from pyphi.models.complex import ExcludedCandidate
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_iit4_2023():
    with IIT_4_CONFIG:
        yield


def complex_(phi=1.0, **fields):
    sia = SystemIrreducibilityAnalysis(
        phi=phi, partition=NullCut((0, 1)), unit_indices=(0, 1)
    )
    fields = {"sia": sia, "substrate": None, "unit_indices": (0, 1), **fields}
    return Complex(**fields)


def macro_units(mapping):
    return (MacroUnit((0, 1), update_grain=1, mapping=coarse_grain(2, mapping)),)


def assert_only_first_is_equal(a, equal, others):
    assert a == equal
    assert hash(a) == hash(equal)
    for other in others:
        assert a != other
        assert other != a


def test_candidates_are_equal_if_their_content_is():
    assert_only_first_is_equal(
        ExcludedCandidate((0, 1), 0.5, macro_units=macro_units({2})),
        ExcludedCandidate((0, 1), 0.5 + 1e-15, macro_units=macro_units({2})),
        [
            ExcludedCandidate((0, 2), 0.5, macro_units=macro_units({2})),
            ExcludedCandidate((0, 1), 0.9, macro_units=macro_units({2})),
            ExcludedCandidate(
                (0, 1), None, macro_units=macro_units({2}), ii_ceiling=0.5
            ),
            ExcludedCandidate((0, 1), 0.5, macro_units=macro_units({1, 2})),
            ExcludedCandidate((0, 1), 0.5),
        ],
    )


def test_complexes_are_equal_if_their_content_is():
    excluded = (ExcludedCandidate((1, 2), 0.5),)
    assert_only_first_is_equal(
        complex_(excluded=excluded),
        complex_(phi=1.0 + 1e-15, excluded=excluded),
        [
            complex_(),
            complex_(phi=0.9, excluded=excluded),
            complex_(is_maximal=True, excluded=excluded),
            complex_(macro_units=macro_units({2}), excluded=excluded),
            # The analysis of a macro system counts its macro units, not their
            # constituents, so it can be the same for different micro units.
            complex_(unit_indices=(2, 3), excluded=excluded),
        ],
    )


def test_a_complex_is_true_if_its_phi_is_positive_and_is_ordered_by_it():
    none = Complex(NullSystemIrreducibilityAnalysis(), None, unit_indices=())
    weak, strong = complex_(phi=0.5), complex_(phi=1.0)
    assert not none
    assert weak
    assert none < weak < strong
    assert max([weak, strong, none]) is strong


def test_a_complex_with_a_negative_phi_of_iit3_is_false():
    with IIT_3_CONFIG:
        sia = IIT3SystemIrreducibilityAnalysis(
            phi=-0.25,
            partition=DirectedBipartition(Direction.CAUSE, (0,), (1,)),
            unit_indices=(0, 1),
            current_state=(1, 0),
        )
        assert not Complex(sia, None, unit_indices=(0, 1))


@pytest.mark.parametrize(
    ("rivals", "margin"),
    [
        ([], None),
        ([0.25, 0.75], 0.25),
        # Φ, or a third system, decided between systems with the same φₛ.
        ([1.0 + 1e-15, 0.4], 0),
        # A third system ruled out a candidate with a higher φₛ.
        ([2.0], None),
        ([2.0, 0.4], 0.6),
        # The φₛ of a candidate is not always computed.
        ([None, 0.4], 0.6),
    ],
)
def test_exclusion_margin_is_the_distance_to_the_nearest_rival(rivals, margin):
    found = complex_(excluded=tuple(ExcludedCandidate((0,), phi) for phi in rivals))
    assert found.exclusion_margin == (None if margin is None else pytest.approx(margin))
    assert found.effectively_tied is (margin == 0)
    assert ("Selection margin" in str(found)) is (margin is not None)
    assert found.to_pandas()["effectively_tied"].tolist() == [margin == 0]


def test_only_complexes_without_common_units_pass_the_check():
    assert validate.non_overlapping([complex_(), complex_(unit_indices=(2,))])
    with pytest.raises(ValueError, match="Exclusion violated"):
        validate.non_overlapping([complex_(), complex_(unit_indices=(1, 2))])


def test_grain_search_complex_frames_name_their_micro_units():
    with pyphi.config.override(**pyphi.iit4_2026):
        system = pyphi.examples.iit4_2023_fig1a_system()
        result = pyphi.analyze(system.substrate, system.state, grains=True)
        frame = pd.concat([c.to_pandas() for c in result.complexes])
        whole = result.to_pandas()
    assert sorted(frame["unit_indices"]) == [(0, 1), (2,)]
    assert whole.columns.is_unique
    assert list(whole["unit_indices"]) == list(frame["unit_indices"])
