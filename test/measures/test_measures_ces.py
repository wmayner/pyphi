from unittest.mock import patch

import numpy as np
import pytest

from pyphi import config
from pyphi import models
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.measures.ces import ces_distance
from pyphi.measures.ces import emd_ground_distance
from test.conftest import skip_if_no_emd_backend


@pytest.mark.emd
@skip_if_no_emd_backend
def test_emd_ground_distance_must_be_symmetric():
    a = np.ones((2, 2, 2)) / 8
    b = np.ones((2, 2, 2)) / 8
    with (
        config.override(mechanism_phi_measure="KLD", validate_config=False),
        pytest.raises(ValueError),
    ):
        emd_ground_distance(a, b)


@pytest.mark.emd
@skip_if_no_emd_backend
def test_ces_distances(s):
    """Canonical IIT 3.0 CES distance for the basic substrate (1,0,0)."""
    with config.override(**presets.iit3):
        ces = iit3.ces(s)

    with config.override(**presets.iit3, ces_measure="EMD"):
        assert ces_distance(
            ces.distinctions, ces.sia.partitioned_distinctions, system=s
        ) == pytest.approx(2.3125, rel=1e-6)

    with config.override(**presets.iit3, ces_measure="SUM_SMALL_PHI"):
        assert ces_distance(
            ces.distinctions, ces.sia.partitioned_distinctions
        ) == pytest.approx(1.083333, rel=1e-6)


@pytest.mark.emd
@skip_if_no_emd_backend
def test_sia_uses_ces_distances(s):
    """Canonical sia.phi under the IIT 3.0 preset (EMD / EMD)."""
    with config.override(**presets.iit3):
        sia = iit3.sia(s)
        assert sia.phi == pytest.approx(2.3125, rel=1e-6)

    with config.override(**presets.iit3, ces_measure="SUM_SMALL_PHI"):
        sia = iit3.sia(s)
        assert sia.phi == pytest.approx(1.083333, rel=1e-6)


@pytest.mark.emd
@skip_if_no_emd_backend
@patch("pyphi.measures.ces._emd_simple")
@patch("pyphi.measures.ces._emd")
def test_ces_distance_uses_simple_vs_emd(mock_emd_distance, mock_simple_distance, s):
    """Quick check that we use the correct EMD distance function for CESs.

    If the two CESs differ only in that some concepts have
    moved to the null concept and all other concepts are the same then
    we use the simple CES distance. Otherwise, use the EMD.
    """
    mock_emd_distance.return_value = 0.0
    mock_simple_distance.return_value = 0.0

    def make_mice():
        return models.MaximallyIrreducibleCauseOrEffect(
            models.RepertoireIrreducibilityAnalysis(
                phi=0,
                direction=None,
                mechanism=None,
                purview=None,
                partition=None,
                repertoire=None,
                partitioned_repertoire=None,
            )
        )

    lone_concept = models.Distinction(
        cause=make_mice(),
        effect=make_mice(),
        mechanism=(0, 1),
    )
    with config.override(**presets.iit3):  # EMD ces_measure; valid only under IIT 3.0
        # lone concept -> null concept
        ces_distance((lone_concept,), (), system=s)
        assert mock_emd_distance.called is False
        assert mock_simple_distance.called is True
        mock_simple_distance.reset_mock()

        other_concept = models.Distinction(
            cause=make_mice(),
            effect=make_mice(),
            mechanism=(0, 1, 2),
        )
        # different concepts in CES
        ces_distance((lone_concept,), (other_concept,), system=s)
        assert mock_emd_distance.called is True
        assert mock_simple_distance.called is False


# ``ces_distance`` argument types and the sign of ``SUM_SMALL_PHI``
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.fixture(scope="module")
def iit4_structures():
    """Two IIT 4.0 cause-effect structures with different summed φ."""
    from pyphi import analyze
    from pyphi import examples
    from test.conftest import IIT_4_CONFIG

    substrate = examples.basic_substrate()
    with IIT_4_CONFIG:
        a = analyze(substrate, (1, 0, 0), compute="ces")
        b = analyze(substrate, (0, 0, 0), compute="ces")
    return a, b


def test_sum_small_phi_is_registered_as_asymmetric():
    from pyphi.measures.ces import measures

    assert measures.asymmetric() == ["SUM_SMALL_PHI"]


def test_ces_distance_accepts_cause_effect_structures(iit4_structures):
    a, b = iit4_structures
    assert isinstance(a, models.CauseEffectStructure)
    from_structures = ces_distance(a, b, measure="SUM_SMALL_PHI")
    from_distinctions = ces_distance(
        a.distinctions, b.distinctions, measure="SUM_SMALL_PHI"
    )
    from_sequences = ces_distance(
        tuple(a.distinctions), list(b.distinctions), measure="SUM_SMALL_PHI"
    )
    mixed = ces_distance(a, b.distinctions, measure="SUM_SMALL_PHI")
    assert from_structures == from_distinctions == from_sequences == mixed


def test_ces_distance_accepts_structure_views(iit4_structures):
    a, b = iit4_structures
    fold = a.fold([a.distinctions[0]])
    assert ces_distance(fold, b, measure="SUM_SMALL_PHI") == ces_distance(
        fold.distinctions, b.distinctions, measure="SUM_SMALL_PHI"
    )


def test_sum_small_phi_is_the_signed_difference_in_summed_phi(iit4_structures):
    a, b = iit4_structures
    sum_a, sum_b = sum(a.distinctions.phis), sum(b.distinctions.phis)
    # The two structures must differ in summed φ for the sign to be tested.
    assert sum_b > sum_a > 0
    forward = ces_distance(a, b, measure="SUM_SMALL_PHI")
    backward = ces_distance(b, a, measure="SUM_SMALL_PHI")
    # First argument minus second: negative when the second has more.
    assert forward == pytest.approx(sum_a - sum_b, abs=1e-12)
    assert forward < 0 < backward
    # Antisymmetric, and zero between a structure and itself.
    assert backward == pytest.approx(-forward, abs=1e-12)
    assert ces_distance(a, a, measure="SUM_SMALL_PHI") == 0


def test_sum_small_phi_against_the_empty_structure_is_the_summed_phi(
    iit4_structures,
):
    a, _ = iit4_structures
    total = sum(a.distinctions.phis)
    assert ces_distance(a, (), measure="SUM_SMALL_PHI") == pytest.approx(total)
    assert ces_distance((), a, measure="SUM_SMALL_PHI") == pytest.approx(-total)


def test_ces_distance_default_measure_under_iit4_accepts_structures(
    iit4_structures,
):
    from test.conftest import IIT_4_CONFIG

    a, b = iit4_structures
    with IIT_4_CONFIG:
        assert config.formalism.iit.ces_measure == "SUM_SMALL_PHI"
        assert ces_distance(a, b) == ces_distance(a, b, measure="SUM_SMALL_PHI")


@pytest.mark.emd
@skip_if_no_emd_backend
def test_emd_is_symmetric_and_accepts_structures(s):
    """Under IIT 3.0 the EMD between a structure and its partitioned
    distinctions is a distance: the same in both orders, and non-negative."""
    with config.override(**presets.iit3):
        ces = iit3.ces(s)
        partitioned = ces.sia.partitioned_distinctions
        forward = ces_distance(ces, partitioned, system=s)
        backward = ces_distance(partitioned, ces, system=s)
        assert forward == ces_distance(ces.distinctions, partitioned, system=s)
        assert forward == pytest.approx(2.3125, rel=1e-6)
        assert backward == pytest.approx(forward, rel=1e-9)
        assert ces_distance(ces, ces, system=s) == 0


def test_ces_registry_asymmetric_copy_and_dedupe():
    from pyphi.measures.ces import CESMeasureRegistry

    reg = CESMeasureRegistry()

    @reg.register("CUSTOM", asymmetric=True)
    def f1(a, b, system=None):
        return 0.0

    @reg.register("CUSTOM", asymmetric=True)
    def f2(a, b, system=None):
        return 0.0

    asym = reg.asymmetric()
    assert asym == ["CUSTOM"]
    asym.append("MUTATED")
    assert reg.asymmetric() == ["CUSTOM"]

    @reg.register("CUSTOM", asymmetric=False)
    def f3(a, b, system=None):
        return 0.0

    assert reg.asymmetric() == []


@pytest.mark.parametrize(
    "measure_name",
    ["KLD", "IIT_4.0_SMALL_PHI", "GENERALIZED_INTRINSIC_DIFFERENCE", "NONEXISTENT"],
)
def test_emd_ground_distance_rejects_asymmetric_and_unknown(measure_name):
    a = np.ones((2, 2)) / 4
    b = np.ones((2, 2)) / 4
    with (
        config.override(mechanism_phi_measure=measure_name, validate_config=False),
        pytest.raises(ValueError),
    ):
        emd_ground_distance(a, b)


def test_sum_small_phi_uses_compensated_summation():
    from types import SimpleNamespace

    from pyphi.measures.ces import sum_small_phi

    c1 = [
        SimpleNamespace(phi=1e16),
        SimpleNamespace(phi=1.0),
        SimpleNamespace(phi=-1e16),
    ]
    assert sum_small_phi(c1, []) == 1.0
