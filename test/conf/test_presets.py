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


@pytest.mark.parametrize("version", ["IIT_4_0_2023", "IIT_4_0_2026", pyphi.iit4_2023])
def test_formalism_warns_when_resetting_mip_search_override(version):
    substrate = pyphi.examples.basic_substrate()
    with (
        config.override(mip_search="UPPER_BOUND"),
        pytest.warns(pyphi.warnings.PyPhiWarning, match="resets mip_search") as record,
    ):
        sia = pyphi.System(substrate, (0, 0, 0)).sia(formalism=version)
    assert sia.mip_search == "EXACT"
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "\n" not in str(record[0].message)


def test_formalism_warns_across_analyze_substrate_and_batch():
    from pyphi._workflow import run_batch

    substrate = pyphi.examples.basic_substrate()
    state = (0, 0, 0)
    with config.override(mip_search="UPPER_BOUND", parallel=False, progress_bars=False):
        with pytest.warns(
            pyphi.warnings.PyPhiWarning, match="resets mip_search"
        ) as rec_analyze:
            pyphi.analyze(substrate, state, formalism="IIT_4_0_2023", compute="sia")
        assert rec_analyze[0].filename == __file__

        with pytest.warns(
            pyphi.warnings.PyPhiWarning, match="resets mip_search"
        ) as rec_sub_sia:
            substrate.sia(state, formalism="IIT_4_0_2023")
        assert rec_sub_sia[0].filename == __file__

        with pytest.warns(
            pyphi.warnings.PyPhiWarning, match="resets mip_search"
        ) as rec_all_sias:
            substrate.all_sias(state, candidates=[(0, 1)], formalism="IIT_4_0_2023")
        assert rec_all_sias[0].filename == __file__

        with pytest.warns(
            pyphi.warnings.PyPhiWarning, match="resets mip_search"
        ) as rec_batch:
            run_batch(lambda x: x, [1], formalism="IIT_4_0_2023", parallel=False)
        assert rec_batch[0].filename == __file__


def test_preset_with_mip_search_override_does_not_warn(recwarn):
    substrate = pyphi.examples.basic_substrate()
    with config.override(pyphi.iit4_2026, mip_search="UPPER_BOUND"):
        pyphi.System(substrate, (0, 0, 0)).sia()
    assert not [w for w in recwarn if "mip_search" in str(w.message)]


def test_analyze_and_estimate_accept_mip_search_with_formalism(recwarn):
    from test.example_substrates import noisy_copy_ring

    substrate, state = noisy_copy_ring(13)
    with config.override(mip_search="UPPER_BOUND", progress_bars=False):
        estimate = pyphi.estimate_analysis(
            substrate,
            state,
            formalism="IIT_4_0_2023",
            compute="sia",
            mip_search="UPPER_BOUND",
        )
        sia = pyphi.analyze(
            substrate,
            state,
            formalism="IIT_4_0_2023",
            compute="sia",
            mip_search="UPPER_BOUND",
        )
    assert estimate.system_solver == "upper_bound"
    assert sia.config.iit_version == "IIT_4_0_2023"
    assert sia.mip_search == "UPPER_BOUND"
    assert not [w for w in recwarn if "mip_search" in str(w.message)]


def test_analysis_request_and_batch_explicit_mip_search_do_not_warn(recwarn):
    from pyphi._workflow import run_batch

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
        run_batch(
            lambda x: x,
            [1],
            formalism="IIT_4_0_2026",
            extra_overrides={"mip_search": "UPPER_BOUND"},
            parallel=False,
        )
    assert not [w for w in recwarn if "mip_search" in str(w.message)]


def test_iit3_formalism_does_not_warn_about_mip_search(recwarn):
    substrate = pyphi.examples.basic_substrate()
    with config.override(mip_search="UPPER_BOUND"):
        pyphi.estimate_analysis(substrate, (0, 0, 0), formalism="IIT_3_0")
        with presets.use("IIT_3_0"):
            assert config.mip_search == "EXACT"
    assert not [w for w in recwarn if "mip_search" in str(w.message)]
