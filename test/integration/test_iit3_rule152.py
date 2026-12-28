"""Compare IIT 3.0 with the Matlab program that came before PyPhi.

``test/data/iit3-canonical/rule152_matlab.json`` has its results for five units in a ring that
follow rule 152, in five states. The distances that it computed between distributions have
errors of about 1e-6, and so φ and Φ differ by a few millionths from those of PyPhi.
"""

import json
from pathlib import Path

import pytest

import pyphi
from test import example_substrates
from test.conftest import IIT_3_CONFIG
from test.conftest import skip_if_no_emd_backend

pytestmark = [pytest.mark.emd, skip_if_no_emd_backend]

DATA = Path(__file__).parents[1] / "data" / "iit3-canonical" / "rule152_matlab.json"
RESULTS = {
    "".join(map(str, result["state"])): result
    for result in json.loads(DATA.read_text())["states"]
}


@pytest.fixture(autouse=True)
def _iit3():
    with IIT_3_CONFIG:
        yield


def slow(value):
    return pytest.param(value, marks=pytest.mark.slow)


def system(state, units=None):
    current = RESULTS[state]["state"]
    return pyphi.System(example_substrates.rule152(), current, subset=units)


@pytest.mark.parametrize(
    "state", [slow(x) if x != "11010" else x for x in RESULTS], ids=list(RESULTS)
)
def test_mechanisms(state):
    found = system(state)
    for mechanism, phi, cause, effect in RESULTS[state]["mechanisms"]:
        distinction = found.distinction(tuple(mechanism))
        assert distinction.phi == pytest.approx(phi, abs=3e-6), mechanism
        if phi:
            for mice, purview in (
                (distinction.cause, cause),
                (distinction.effect, effect),
            ):
                ties = {tie.purview for tie in mice.purview_ties}
                assert tuple(purview) in ties, mechanism


@pytest.mark.parametrize("size", [1, 2, 3, slow(4)])
@pytest.mark.parametrize("state", ["00000", "11111"])
def test_systems(state, size):
    """These two states follow themselves.

    In the others, the program held the units outside a system in their previous state, and
    PyPhi holds them in the current one.
    """
    with pyphi.config.override(single_micro_units_with_selfloops_have_phi=True):
        for units, phi in RESULTS[state]["systems"]:
            if len(units) == size:
                found = system(state, tuple(units)).sia().phi
                assert found == pytest.approx(phi, abs=3e-6), units


def phi_of_five_units(state):
    ((_, phi),) = (x for x in RESULTS[state]["systems"] if len(x[0]) == 5)
    return phi


@pytest.mark.slow
@pytest.mark.parametrize("state", RESULTS)
def test_whole_system(state):
    """In two states the program gives another Φ, and PyPhi 1.2.0 has the values below.

    In state 00000, up to eight purviews of a mechanism have the same φ after the cut, and Φ
    depends on which of them is chosen. The errors of the program probably decide that. For
    state 01000, see the next test.
    """
    phi = {"00000": 6.933066, "01000": 3.355427}.get(state, phi_of_five_units(state))
    assert system(state).sia().phi == pytest.approx(phi, abs=1e-4)


@pytest.mark.slow
def test_whole_system_without_new_concepts():
    """The program did not look for concepts that only a cut creates."""
    with pyphi.config.override(assume_partitions_cannot_create_new_concepts=True):
        found = system("01000").sia().phi
    assert found == pytest.approx(phi_of_five_units("01000"), abs=1e-4)
