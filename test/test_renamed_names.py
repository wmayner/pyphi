"""Names removed in 2.0 raise errors that give their replacement."""

import pkgutil
import re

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


@pytest.mark.parametrize("name", ["MacroSubsystem", "CoarseGrain", "emergence"])
def test_macro_names_of_1x_give_replacements_that_exist(name):
    with pytest.raises(AttributeError, match="replaced it with") as raised:
        getattr(pyphi.macro, name)
    for path in re.findall(r"`(\w[.\w]*)", str(raised.value)):
        full = path if path.startswith("pyphi.") else f"pyphi.macro.{path}"
        assert pkgutil.resolve_name(full) is not None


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
