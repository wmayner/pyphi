"""Tests for the protocol that a formalism follows, and for its registry.

Concrete formalism behavior is tested in the IIT 3.0 / IIT 4.0 specific
suites; this module verifies only the scaffolding: that the registry
accepts conforming objects, rejects non-conforming ones, and survives
``runtime_checkable`` dispatch.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.formalism import FORMALISM_REGISTRY
from pyphi.formalism import FormalismRegistry
from pyphi.formalism import IIT4_2023Formalism
from pyphi.formalism import IIT4_2026Formalism
from pyphi.formalism import PhiFormalism
from pyphi.measures.distribution import composite_measures
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure


class _DummyFormalism:
    """Minimal class satisfying the PhiFormalism Protocol structurally.

    Method bodies return None; they exist only to provide the methods the
    Protocol's ``isinstance`` check looks for.
    """

    name = "DUMMY"
    compatible_measures = frozenset({"EMD"})
    uses_system_phi_measure = False
    partition_scheme = "JOINT_BIPARTITION"
    compatible_system_partition_schemes = None
    compatible_mechanism_partition_schemes = None

    def evaluate_mechanism_partition(self, *args, **kwargs):  # noqa: ARG002
        return None

    def evaluate_system(self, system, **kwargs):  # noqa: ARG002
        return None

    def build_ces(self, system, **kwargs):  # noqa: ARG002
        return None


class _NotCallableEnough:
    """Missing ``evaluate_system``; should not satisfy the Protocol."""

    name = "BROKEN"
    compatible_measures = frozenset({"EMD"})
    partition_scheme = "JOINT_BIPARTITION"

    def evaluate_mechanism_partition(self, *args, **kwargs):  # noqa: ARG002
        return None


def test_dummy_satisfies_phi_formalism_protocol():
    """A class with the right shape passes ``isinstance`` against the Protocol."""
    assert isinstance(_DummyFormalism(), PhiFormalism)


def test_missing_method_fails_phi_formalism_protocol():
    """A class missing ``evaluate_system`` / ``build_phi_structure`` fails."""
    assert not isinstance(_NotCallableEnough(), PhiFormalism)


def test_registry_register_accepts_conforming_formalism():
    """A conforming formalism registers and is retrievable by name."""
    registry = FormalismRegistry()
    formalism = _DummyFormalism()
    registry.register("DUMMY", formalism)
    assert registry["DUMMY"] is formalism
    assert "DUMMY" in registry.all()


def test_registry_register_rejects_nonconforming_formalism():
    """Non-conforming objects raise TypeError at registration time."""
    registry = FormalismRegistry()
    with pytest.raises(TypeError, match="PhiFormalism Protocol"):
        registry.register("BAD", _NotCallableEnough())  # type: ignore[arg-type]


def test_registry_lookup_unknown_raises_keyerror():
    """Looking up an unregistered name raises KeyError with a helpful message."""
    registry = FormalismRegistry()
    with pytest.raises(KeyError, match="phi formalisms"):
        _ = registry["UNREGISTERED"]


def test_global_registry_is_a_formalism_registry():
    """The global ``FORMALISM_REGISTRY`` is a ``FormalismRegistry`` instance
    and has the three concrete IIT formalisms registered."""
    assert isinstance(FORMALISM_REGISTRY, FormalismRegistry)
    assert "IIT_3_0" in FORMALISM_REGISTRY.all()
    assert "IIT_4_0_2023" in FORMALISM_REGISTRY.all()
    assert "IIT_4_0_2026" in FORMALISM_REGISTRY.all()


def test_concrete_formalisms_satisfy_protocol():
    """Each registered formalism satisfies the PhiFormalism Protocol."""
    for name in ("IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026"):
        formalism = FORMALISM_REGISTRY[name]
        assert isinstance(formalism, PhiFormalism), (
            f"{name} does not satisfy PhiFormalism"
        )
        assert formalism.name == name
        # Structural sanity: every formalism declares at least one
        # compatible measure (otherwise it could never compute anything).
        assert isinstance(formalism.compatible_measures, frozenset)
        assert formalism.compatible_measures, (
            f"{name} declares an empty compatible_measures set"
        )
        assert all(isinstance(m, str) for m in formalism.compatible_measures)


def test_registered_version_gives_the_analysis_of_its_module():
    """The registered object calls ``iit4.sia`` with the configured measures."""
    from pyphi.formalism import iit4

    s = examples.basic_system()
    direct = iit4.sia(
        s,
        system_measure=resolve_system_measure(config.formalism.iit.system_phi_measure),
        specification_measure=resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        ),
    )
    via_formalism = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    assert direct == via_formalism


@pytest.fixture
def bipartitions_only():
    """A version of IIT that evaluates only bipartitions of the system."""

    class BipartitionFormalism(IIT4_2023Formalism):
        name = "BIPARTITIONS"

        def evaluate_system(self, system, **kwargs):
            kwargs["partition_scheme"] = "DIRECTED_BIPARTITION"
            return super().evaluate_system(system, **kwargs)

    FORMALISM_REGISTRY.register("BIPARTITIONS", BipartitionFormalism())
    with config.override(**presets.iit4_2023):
        with config.override({"iit.version": "BIPARTITIONS"}):
            yield
        del FORMALISM_REGISTRY.store["BIPARTITIONS"]


def test_a_structure_has_the_analysis_of_a_registered_version(bipartitions_only):
    """φₛ of three XOR gates is 0.5 over bipartitions and 1.5 over all partitions."""
    system = examples.xor_system()
    sia = system.sia()
    assert sia.phi == 0.5
    assert system.ces().sia == sia
    assert pyphi.analyze(system.substrate, system.state).phi == 0.5


@pytest.mark.parametrize(
    ("version", "has_requirement"),
    [(IIT4_2023Formalism, False), (IIT4_2026Formalism, True)],
)
def test_own_measure_for_mechanisms_and_systems(version, has_requirement):
    """φ is then the value of that measure, and ii(s) still limits φₛ if it should."""

    class OwnMeasure(version):
        name = "OWN_MEASURE"
        compatible_measures = version.compatible_measures | {"LOG_RATIO"}
        compatible_mechanism_measures = frozenset({"LOG_RATIO"})
        compatible_system_measures = frozenset({"LOG_RATIO"})

    @composite_measures.register(
        "LOG_RATIO", applies_intrinsic_information_requirement=has_requirement
    )
    def log_ratio(
        forward_repertoire,
        partitioned_forward_repertoire,
        selectivity_repertoire,
        state=None,
    ):
        return np.log2(forward_repertoire / partitioned_forward_repertoire)

    FORMALISM_REGISTRY.register("OWN_MEASURE", OwnMeasure())
    preset = presets.iit4_2026 if has_requirement else presets.iit4_2023
    selected = {
        **preset,
        "iit.version": "OWN_MEASURE",
        "iit.mechanism_phi_measure": "LOG_RATIO",
        "iit.system_phi_measure": "LOG_RATIO",
    }
    try:
        with config.override(selected):
            system = pyphi.System(
                examples.iit4_2023_fig1a_substrate(), (0, 1, 1), subset=("A", "B")
            )
            sia = system.sia()
            distinctions = system.distinctions()
    finally:
        del FORMALISM_REGISTRY.store["OWN_MEASURE"]
        del composite_measures.store["LOG_RATIO"]
    for part in (sia.cause, sia.effect, *(d.effect for d in distinctions)):
        ratio = part.repertoire / part.partitioned_repertoire
        assert part.phi == pytest.approx(float(np.log2(ratio).squeeze()))
    expected = min(sia.cause.phi, sia.effect.phi)
    assert sia.intrinsic_information < expected
    assert sia.phi == (sia.intrinsic_information if has_requirement else expected)
