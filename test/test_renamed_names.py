"""Names removed in 2.0 raise errors that give their replacement, and the
arguments renamed for one vocabulary keep their meaning."""

import pkgutil
import re

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import models
from pyphi import substrate as substrate_module
from pyphi import system as system_module


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("SystemIrreducibilityAnalysis", "pyphi.formalism.iit4"),
        ("Bipartition", "JointBipartition"),
        ("Tripartition", "JointTripartition"),
        ("KPartition", "JointPartition"),
        ("KCut", "DirectedJointPartition"),
        ("ActualCut", "DirectedBipartition"),
        ("PhiStructure", "CauseEffectStructure"),
    ],
)
def test_removed_model_names_give_their_replacement(name, replacement):
    with pytest.raises(AttributeError, match=replacement):
        getattr(models, name)


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("cause_tpm", "cause_marginal"),
        ("effect_tpm", "effect_marginal"),
        ("proper_cause_tpm", "proper_cause_marginal"),
        ("proper_effect_tpm", "proper_effect_marginal"),
        ("cut", "partition"),
        ("apply_cut", "apply_partition"),
        ("is_cut", "is_partitioned"),
        ("network", "substrate"),
        ("phi", "sia().phi"),
        ("big_phi", "ces().big_phi"),
        ("phi_max", "distinction(...).phi"),
        ("cause_mip", "find_mip(Direction.CAUSE, ...)"),
        ("tpm_size", "substrate.size"),
    ],
)
def test_removed_system_attributes_give_their_replacement(name, replacement):
    with pytest.raises(AttributeError, match=re.escape(f"`{replacement}`")):
        getattr(examples.basic_system(), name)


@pytest.mark.parametrize(
    ("make", "replacements"),
    [
        (examples.basic_system, system_module._REPLACEMENTS),
        (examples.basic_substrate, substrate_module._REPLACEMENTS),
    ],
)
def test_every_replacement_of_an_attribute_exists(make, replacements):
    obj = make()
    for name, replacement in replacements.items():
        assert not hasattr(obj, name)
        assert hasattr(obj, re.match(r"\w+", replacement)[0])
        with pytest.raises(AttributeError, match=re.escape(f"`{replacement}`")):
            getattr(obj, name)


@pytest.mark.parametrize(
    ("name", "replacement"), [("subsystem", "unit_indices"), ("cut", "sia.partition")]
)
def test_the_attributes_of_a_1x_complex_give_their_replacement(name, replacement):
    with pyphi.config.override(**pyphi.iit3):
        found = examples.basic_substrate().maximal_complex((1, 0, 0))
    with pytest.raises(AttributeError, match=re.escape(f"`{replacement}`")):
        getattr(found, name)


def test_every_old_name_of_the_package_gives_a_replacement_that_exists():
    for name, replacement in pyphi._RENAMED.items():
        assert not hasattr(pyphi, name)
        with pytest.raises(AttributeError, match=re.escape(replacement)):
            getattr(pyphi, name)
        for path in re.findall(r"`(pyphi[.\w]+)", replacement):
            assert pkgutil.resolve_name(path) is not None


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("Network", "pyphi.Substrate"),
        ("compute", "substrate.complexes(state)"),
        ("subsystem", "pyphi.system"),
        ("network_generator", "pyphi.substrate_generator"),
        ("new_big_phi", "pyphi.formalism.iit4"),
    ],
)
def test_importing_an_old_name_gives_its_replacement(name, replacement):
    with pytest.raises(ImportError, match=re.escape(f"`{replacement}`")):
        exec(f"from pyphi import {name}")


@pytest.mark.parametrize(
    ("module", "name", "replacement"),
    [
        (pyphi.utils, "eq", "pyphi.numerics.eq"),
        (pyphi.utils, "is_positive", "pyphi.numerics.is_positive"),
        (pyphi.utils, "is_nonpositive", "pyphi.numerics.is_nonpositive"),
    ],
)
def test_removed_1x_helpers_give_their_replacement(module, name, replacement):
    with pytest.raises(AttributeError, match=replacement):
        getattr(module, name)


def test_an_unknown_utils_name_gets_the_ordinary_error():
    with pytest.raises(AttributeError) as raised:
        pyphi.utils.no_such_name  # noqa: B018
    assert str(raised.value) == "module 'pyphi.utils' has no attribute 'no_such_name'"


def test_iit4_sia_cut_gives_partition():
    with pyphi.config.override(**pyphi.iit4_2026):
        sia = pyphi.analyze(
            examples.iit4_2023_fig1a_substrate(), (1, 0, 0), compute="sia"
        )
    with pytest.raises(AttributeError, match="partition"):
        _ = sia.cut


def test_distinctions_hold_no_concepts_attribute():
    with pyphi.config.override(**pyphi.iit4_2026):
        distinctions = pyphi.System(
            examples.iit4_2023_fig1a_substrate(), (1, 0, 0)
        ).distinctions()
    rebuilt = type(distinctions)(distinctions=tuple(distinctions))
    assert rebuilt == distinctions
    with pytest.raises(AttributeError, match="sequence of distinctions"):
        _ = distinctions.concepts
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(distinctions))
    assert restored == distinctions


@pytest.mark.parametrize(
    "cls",
    [
        pyphi.System,
        pyphi.Substrate,
        pyphi.actual.Transition,
        models.Complex,
        pyphi.formalism.iit4.SystemIrreducibilityAnalysis,
        models.IIT3SystemIrreducibilityAnalysis,
        models.AcSystemIrreducibilityAnalysis,
        models.Distinctions,
    ],
)
def test_an_error_inside_a_property_keeps_its_own_message(cls, monkeypatch):
    """Python calls ``__getattr__`` also when a property raises AttributeError.

    The message must then name what the property lacked, not the property.
    """
    monkeypatch.setattr(cls, "broken", property(lambda _: ().shape), raising=False)
    with pytest.raises(AttributeError, match="'tuple' object has no attribute 'shape'"):
        _ = cls.__new__(cls).broken


def test_reachable_systems_takes_state_then_subset():
    from pyphi.substrate import reachable_systems

    substrate = examples.basic_substrate()
    systems = list(reachable_systems(substrate, (1, 0, 0), subset=(0, 1)))
    assert {s.unit_indices for s in systems} <= {(0, 1), (0,), (1,)}
    assert all(s.state == (1, 0, 0) for s in systems)
    with pytest.raises(TypeError):
        list(reachable_systems(substrate, (0, 1), (1, 0, 0)))


def test_matching_index_arguments_are_keyword_only():
    from pyphi.matching import PerceptualSystem
    from pyphi.matching import TriggeredTPM
    from pyphi.matching import build_triggered_tpm

    substrate = examples.basic_substrate()
    with pytest.raises(TypeError):
        PerceptualSystem(substrate, (1,), (0,))
    with pytest.raises(TypeError):
        build_triggered_tpm(substrate, (0,), (1,), tau=1, tau_clamp=1)
    with pytest.raises(TypeError):
        TriggeredTPM(np.ones((2, 2)), (0,), (1,), substrate.unit_labels)


def test_full_analysis_estimate_reports_none_like_its_argument():
    substrate = examples.basic_substrate()
    estimate = pyphi.estimate_analysis(substrate, (1, 0, 0))
    assert estimate.compute is None
    again = pyphi.estimate_analysis(substrate, (1, 0, 0), compute=estimate.compute)
    assert again == estimate
    assert pyphi.estimate_analysis(substrate, compute="sia").compute == "sia"


def test_dynamics_seed_and_rng_are_keyword_only_and_exclusive():
    from pyphi import dynamics

    tpm = np.array([[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]])
    with pytest.raises(TypeError):
        dynamics.simulate(tpm, (0, 0), 3, None, None, 0)  # type: ignore[misc]
    with pytest.raises(TypeError, match="at most one"):
        dynamics.simulate(tpm, timesteps=3, seed=0, rng=np.random.default_rng(0))
    with pytest.raises(TypeError, match="at most one"):
        dynamics.mean_dynamics(
            tpm, repetitions=1, timesteps=3, seed=0, rng=np.random.default_rng(0)
        )
    with pytest.raises(TypeError):
        dynamics.mean_dynamics(tpm, 1, 0)  # type: ignore[misc]
    first = dynamics.mean_dynamics(tpm, repetitions=2, timesteps=3, seed=1)
    second = dynamics.mean_dynamics(tpm, repetitions=2, timesteps=3, seed=1)
    assert np.array_equal(first, second)
