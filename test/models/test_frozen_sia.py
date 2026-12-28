"""System irreducibility analyses are immutable.

Assigning to or deleting an attribute raises
``dataclasses.FrozenInstanceError``; copies, pickles and
``dataclasses.replace`` keep working, and so do the tie family and the
serializer, which finish an analysis through its own methods.
"""

import copy
import dataclasses
import pickle

import pytest

import pyphi
from pyphi import examples
from pyphi import serialize
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
from pyphi.models import NullCut
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


@pytest.fixture(scope="module", params=[IIT_3_CONFIG, IIT_4_CONFIG], ids=["3.0", "4.0"])
def sia(request):
    with request.param, pyphi.config.override(progress_bars=False):
        return examples.basic_system().sia()


def test_fields_cannot_be_assigned_or_deleted(sia):
    before = hash(sia)
    for field in dataclasses.fields(sia):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(sia, field.name, getattr(sia, field.name))
        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(sia, field.name)
    assert hash(sia) == before


def test_new_attributes_cannot_be_added(sia):
    with pytest.raises(dataclasses.FrozenInstanceError):
        sia.not_a_field = 1
    with pytest.raises(AttributeError):
        sia._ties = []


def test_null_analysis_is_frozen():
    null = NullSystemIrreducibilityAnalysis(unit_indices=(0, 1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        null.phi = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        del null.partition


def test_construction_still_clamps_and_keeps_the_signed_values():
    sia = SystemIrreducibilityAnalysis(phi=-0.5, partition=NullCut((0, 1)))
    assert sia.phi == 0.0
    assert sia.signed_phi == -0.5
    assert sia.normalized_phi == 0.0
    assert isinstance(sia.phi, float)
    assert sia.config is not None
    assert sia.provenance is not None


def test_copy_pickle_and_replace(sia):
    for duplicate in (
        copy.copy(sia),
        copy.deepcopy(sia),
        pickle.loads(pickle.dumps(sia)),
    ):
        assert duplicate == sia
        assert hash(duplicate) == hash(sia)
        with pytest.raises(dataclasses.FrozenInstanceError):
            duplicate.phi = 0.0
    changed = dataclasses.replace(sia, reasons=["a reason"])
    assert changed.reasons == ["a reason"]
    assert sia.reasons != ["a reason"]
    assert changed.phi == sia.phi


def test_tie_family_is_reachable_and_settable_through_its_methods(sia):
    assert sia in sia.ties
    other = dataclasses.replace(sia)
    assert list(other.ties) == [other]
    other.set_ties([other, sia])
    assert list(other.ties) == [other, sia]


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_loaded_analysis_is_equal_and_frozen(sia, fmt):
    loaded = serialize.loads(serialize.dumps(sia, format=fmt), format=fmt)
    assert loaded == sia
    assert len(loaded.ties) == len(sia.ties)
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.phi = 0.0


def test_analysis_inside_a_structure_is_frozen():
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        analysis = pyphi.analyze(examples.basic_substrate(), (0, 0, 0))
    for sia in (analysis.sia, analysis.ces.sia):
        with pytest.raises(dataclasses.FrozenInstanceError):
            sia.phi = 0.0
        with pytest.raises(dataclasses.FrozenInstanceError):
            sia.partition = None
