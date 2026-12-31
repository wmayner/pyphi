"""The settings of each version of IIT."""

import copy
import pickle
from pathlib import Path

import pytest

import pyphi
from pyphi.analysis import AnalysisRequest
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import RESULT_OPTIONS
from pyphi.relations import ConcreteRelations

GID = "GENERALIZED_INTRINSIC_DIFFERENCE"
# Where each preset differs from the defaults.
DIFFERENCES = {
    "iit3": {
        "iit_version": "IIT_3_0",
        "mechanism_phi_measure": "EMD",
        "system_phi_measure": GID,
        "ces_measure": "EMD",
        "mechanism_partition_scheme": "JOINT_BIPARTITION",
        "system_partition_scheme": "DIRECTED_BIPARTITION",
        "distinction_phi_normalization": "NONE",
        "background_conditioning": "CONDITION_CURRENT_STATE",
        "single_micro_units_with_selfloops_have_phi": False,
        "mechanism_partition_tie_resolution": ("PHI", "PARTITION_LEX"),
        "purview_tie_resolution": ("PHI", "PURVIEW_SIZE"),
        "system_partition_tie_resolution": ("PHI", "PARTITION_LEX"),
        "precision": 6,
    },
    "iit4_2023": {"iit_version": "IIT_4_0_2023", "system_phi_measure": GID},
    "iit4_2026": {},
}
PRESETS = pytest.mark.parametrize("name", DIFFERENCES)
COPIES = pytest.mark.parametrize(
    "duplicate",
    [lambda p: pickle.loads(pickle.dumps(p)), copy.deepcopy, copy.copy],
    ids=["pickle", "deepcopy", "copy"],
)


@PRESETS
def test_what_a_preset_sets(name):
    """Every option that affects results, except how relations are computed."""
    preset = getattr(presets, name)
    assert getattr(pyphi, name) is preset is presets.by_name[presets.canonical(name)]
    assert set(preset) == set(RESULT_OPTIONS) - {"relation_computation"}
    differences = {k: v for k, v in preset.items() if v != OPTIONS[k].default}
    assert differences == DIFFERENCES[name]


@PRESETS
def test_a_preset_replaces_what_was_set_before(name):
    preset = getattr(presets, name)
    before = config.snapshot()
    with config.override(
        precision=3,
        actual_causation_partition_scheme="JOINT_BIPARTITION",
        mechanism_phi_measure="L1",
        relation_computation="CONCRETE",
        validate_config=False,
    ):
        for given in (preset, dict(preset)):
            with config.override(given):
                assert config.snapshot().as_dict().items() >= preset.items()
                assert config.relation_computation == "CONCRETE"
            with config.override(given, precision=9):
                assert (
                    config.snapshot().as_dict().items()
                    >= {
                        **preset,
                        "precision": 9,
                    }.items()
                )
        config.update(preset)
        assert config.snapshot().as_dict().items() >= preset.items()
    with presets.use(name):
        assert config.snapshot().as_dict().items() >= preset.items()
    assert config.snapshot() == before


def test_the_file_for_iit_3_has_the_settings_of_the_preset():
    path = Path(__file__).parents[2] / "pyphi_config_3.0.yml"
    with config.override(pyphi.iit3):
        expected = config.snapshot()
    with config.override():
        config.load_yaml(path)
        assert config.snapshot() == expected


@PRESETS
@COPIES
def test_a_preset_and_its_copies_cannot_be_changed(name, duplicate):
    preset = getattr(presets, name)
    copied = duplicate(preset)
    assert copied == preset
    assert presets.canonical(copied) == presets.canonical(name)
    for each in (preset, copied):
        with pytest.raises(TypeError):
            each["precision"] = 2


def test_a_changed_preset_is_not_a_version():
    assert presets.canonical(dict(pyphi.iit3)) == "IIT_3_0"
    changed = {**pyphi.iit4_2023, "precision": 3}
    with pytest.raises(ValueError, match="differs from the IIT_4_0_2023 preset"):
        pyphi.analyze(pyphi.examples.basic_substrate(), (1, 0, 0), formalism=changed)


def test_a_version_given_to_a_call_keeps_how_relations_are_computed():
    with config.override(relation_computation="CONCRETE"):
        analysis = pyphi.analyze(
            pyphi.examples.basic_substrate(), (0, 0, 0), formalism="IIT_4_0_2026"
        )
    assert isinstance(analysis.ces.relations, ConcreteRelations)


@pytest.mark.parametrize("version", ["IIT_4_0_2023", "IIT_4_0_2026"])
def test_formalism_warns_when_resetting_mip_search_override(version):
    substrate = pyphi.examples.basic_substrate()
    with (
        config.override(mip_search="UPPER_BOUND"),
        pytest.warns(pyphi.warnings.PyPhiWarning, match="resets mip_search"),
    ):
        sia = pyphi.System(substrate, (0, 0, 0)).sia(formalism=version)
    assert sia.mip_search == "EXACT"


def test_preset_with_mip_search_override_does_not_warn(recwarn):
    substrate = pyphi.examples.basic_substrate()
    with config.override(pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        pyphi.System(substrate, (0, 0, 0)).sia()
    assert not [w for w in recwarn if "mip_search" in str(w.message)]


def test_analysis_request_explicit_mip_search_with_formalism_does_not_warn(recwarn):
    substrate = pyphi.examples.basic_substrate()
    req = AnalysisRequest(
        substrate,
        state=(0, 0, 0),
        formalism="IIT_4_0_2026",
        compute="sia",
        mip_search="UPPER_BOUND",
    )
    with config.override(mip_search="UPPER_BOUND"):
        req.run()
    assert not [w for w in recwarn if "mip_search" in str(w.message)]
