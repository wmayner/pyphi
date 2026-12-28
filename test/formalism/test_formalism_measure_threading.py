"""Verify explicit metric kwargs override formalism defaults.

Pin the architectural invariant: passing an explicit metric to a
formalism method actually uses that metric, with no implicit override
from ``default_*_metric`` ClassVars. This is the structural guarantee
that makes the cap-regression class of bug impossible by construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import ConfigurationError
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.formalism.iit4.formalism import IIT4_2023Formalism
from pyphi.formalism.iit4.formalism import IIT4_2026Formalism
from pyphi.measures.distribution import composite_measures
from pyphi.models import DirectedBipartition


@pytest.fixture
def noisy_copy_system():
    """2-node noisy COPY system, state (1, 1).

    Same fixture as ``TestEq23IntrinsicInformationCap``. At p=0.8:
    GID(MIP) ~ 0.868, i_diff ~ 0.644, cap (if applied) ~ 0.644.
    """
    p = 0.8
    tpm = np.array(
        [
            [1 - p, 1 - p],  # (0, 0)
            [1 - p, p],  # (1, 0)
            [p, 1 - p],  # (0, 1)
            [p, p],  # (1, 1)
        ]
    )
    cm = np.array([[0, 1], [1, 0]])
    substrate = Substrate(tpm, cm=cm, unit_labels=["A", "B"])
    return System(substrate, (1, 1))


def test_2026_explicit_gid_skips_cap(noisy_copy_system):
    """Passing GID explicitly to 2026 ``evaluate_system`` -> no cap applied.

    The 2026 formalism's ``ii(s)`` cap (Eq. 23) is keyed off the resolved
    ``system_measure.name``. When the caller passes
    ``GENERALIZED_INTRINSIC_DIFFERENCE`` explicitly, the cap branch
    doesn't fire, so ``phi = GID(MIP) ~ 0.868``.
    """
    formalism = IIT4_2026Formalism()
    gid_metric = composite_measures["GENERALIZED_INTRINSIC_DIFFERENCE"]
    spec_metric = composite_measures["INTRINSIC_SPECIFICATION"]

    result = formalism.evaluate_system(
        noisy_copy_system,
        system_measure=gid_metric,
        specification_measure=spec_metric,
    )

    # Without cap: phi = GID(MIP) ~ 0.868
    assert float(result.phi) == pytest.approx(0.868, abs=0.001)


@pytest.mark.parametrize("formalism", [IIT4_2023Formalism, IIT4_2026Formalism])
@pytest.mark.parametrize(
    "preset,expected",
    [("iit4_2023", 0.868), ("iit4_2026", 0.644)],
)
def test_omitted_system_measure_uses_config(
    noisy_copy_system, formalism, preset, expected
):
    """Both evaluators read the active measure. The 2026 preset caps GID at ii."""
    with config.override(**getattr(presets, preset)):
        result = formalism().evaluate_system(
            noisy_copy_system,
            specification_measure=composite_measures["INTRINSIC_SPECIFICATION"],
        )
    assert float(result.phi) == pytest.approx(expected, abs=0.001)


def test_2026_explicit_system_measure_immune_to_config_mechanism_measure(
    noisy_copy_system,
):
    """An explicit ``system_measure`` fully determines partition scoring.

    ``config.formalism.iit.mechanism_phi_measure`` must not leak into the
    system-level partition evaluation when the caller passed the measure
    explicitly: per-partition ii capping shifts the MIP, which the Eq. 23
    design forbids. ``INTRINSIC_INFORMATION`` is not a mechanism measure
    under IIT 4.0, so the configuration is installed with validation off,
    the opt-out for studying an unsupported combination.
    """

    formalism = IIT4_2026Formalism()
    gid = composite_measures["GENERALIZED_INTRINSIC_DIFFERENCE"]
    spec = composite_measures["INTRINSIC_SPECIFICATION"]

    baseline = formalism.evaluate_system(
        noisy_copy_system, system_measure=gid, specification_measure=spec
    )
    fresh = System(noisy_copy_system.substrate, (1, 1))
    with config.override(
        validate_config=False, mechanism_phi_measure="INTRINSIC_INFORMATION"
    ):
        overridden = formalism.evaluate_system(
            fresh, system_measure=gid, specification_measure=spec
        )
    assert float(overridden.phi) == pytest.approx(float(baseline.phi))


@pytest.mark.parametrize("formalism_class", [IIT4_2023Formalism, IIT4_2026Formalism])
def test_intrinsic_information_rejected_as_mechanism_measure_at_dispatch(
    noisy_copy_system, formalism_class
):
    """A mechanism MIP search refuses ``INTRINSIC_INFORMATION``.

    The minimum with the intrinsic differentiation that the measure takes is
    the requirement on φₛ (Mayner et al. 2026, Eq. 23); it is not defined for
    a mechanism over a purview. The eager configuration check rejects the
    name when it is set; this is the check at the point of use, for a caller
    that passes the measure object directly.
    """
    from pyphi.direction import Direction

    formalism = formalism_class()
    ii = composite_measures["INTRINSIC_INFORMATION"]
    with pytest.raises(ConfigurationError, match="not a mechanism measure"):
        formalism._find_mechanism_mip(
            noisy_copy_system,
            Direction.EFFECT,
            (0,),
            (1,),
            mechanism_measure=ii,
        )


@pytest.mark.parametrize("formalism_class", [IIT4_2023Formalism, IIT4_2026Formalism])
def test_configured_intrinsic_information_mechanism_measure_rejected_at_dispatch(
    noisy_copy_system, formalism_class
):
    """A configuration that skipped the eager check (an installed snapshot,
    which is not checked again) still fails where the mechanism measure is
    resolved."""
    from dataclasses import replace

    from pyphi.formalism.iit4.formalism import _resolve_mechanism_measure

    formalism = formalism_class()
    before = config.snapshot()
    unchecked = replace(
        before,
        formalism=replace(
            before.formalism,
            iit=replace(
                before.formalism.iit, mechanism_phi_measure="INTRINSIC_INFORMATION"
            ),
        ),
    )
    try:
        config.install_snapshot(unchecked)
        assert config.formalism.iit.mechanism_phi_measure == "INTRINSIC_INFORMATION"
        assert config.infrastructure.validate_config
        with pytest.raises(ConfigurationError, match="not a mechanism measure"):
            _resolve_mechanism_measure(formalism, None)
    finally:
        config.install_snapshot(before)


def test_gid_mechanism_measure_still_resolves():
    from pyphi.formalism.iit4.formalism import _resolve_mechanism_measure

    for formalism in (IIT4_2023Formalism(), IIT4_2026Formalism()):
        measure = _resolve_mechanism_measure(formalism, None)
        assert measure.name == "GENERALIZED_INTRINSIC_DIFFERENCE"


@pytest.mark.parametrize("name", ["sia", "phi", "ces", "conceptual_info", "concept"])
def test_iit3_functions_require_iit3(name):
    """Another selected version would compute the mechanisms by its own rules."""
    system = examples.basic_system()
    mechanism = [(1,)] if name == "concept" else []
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(ConfigurationError, match="IIT_4_0_2026"),
    ):
        getattr(iit3, name)(system, *mechanism)


def test_iit3_evaluate_partition_requires_iit3():
    system = examples.basic_system()
    partition = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    with config.override(**presets.iit3):
        concepts = system.distinctions()
        assert iit3.evaluate_partition(partition, system, concepts).phi > 0
    with (
        config.override(**presets.iit4_2026),
        pytest.raises(ConfigurationError, match="IIT_4_0_2026"),
    ):
        iit3.evaluate_partition(partition, system, concepts)
