"""Verify explicit metric kwargs override formalism defaults.

Pin the architectural invariant: passing an explicit metric to a
formalism method actually uses that metric, with no implicit override
from ``default_*_metric`` ClassVars. This is the structural guarantee
that makes the cap-regression class of bug impossible by construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi.conf import presets
from pyphi.formalism.iit4.formalism import IIT4_2023Formalism
from pyphi.formalism.iit4.formalism import IIT4_2026Formalism
from pyphi.measures.distribution import composite_measures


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
    substrate = Substrate(tpm, cm=cm, node_labels=["A", "B"])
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


def test_2026_omitted_metric_uses_config(noisy_copy_system):
    """Omitting ``system_measure`` -> falls back to config -> cap fires.

    With ``config.formalism.iit.system_phi_measure="INTRINSIC_INFORMATION"``
    the cap binds: phi = min(GID(MIP), ii_s) = ii_s ~ 0.644.
    """
    from pyphi import config

    formalism = IIT4_2026Formalism()
    spec_metric = composite_measures["INTRINSIC_SPECIFICATION"]

    with config.override(
        **presets.iit4_2026,
        specification_measure="INTRINSIC_SPECIFICATION",
    ):
        result = formalism.evaluate_system(
            noisy_copy_system,
            specification_measure=spec_metric,
        )

    # With cap: phi = min(GID(MIP), ii_s) = ii_s ~ 0.644
    assert float(result.phi) == pytest.approx(0.644, abs=0.001)


def test_2023_omitted_metric_uses_default(noisy_copy_system):
    """IIT 4.0 (2023) formalism inherits the config default system measure.

    The library default ``system_phi_measure`` is ``INTRINSIC_INFORMATION``
    (the 2026 cap). With the metric omitted, the 2023 formalism reads that
    default and applies the ii(s) cap — ``IIT_4_0_2023`` paired with
    ``INTRINSIC_INFORMATION`` is a valid, cap-applying combination (the cap is
    keyed on the measure, not the version): phi = min(GID(MIP), ii) ~ 0.644.
    """
    formalism = IIT4_2023Formalism()
    spec_metric = composite_measures["INTRINSIC_SPECIFICATION"]

    result = formalism.evaluate_system(
        noisy_copy_system,
        specification_measure=spec_metric,
    )

    assert float(result.phi) == pytest.approx(0.644, abs=0.001)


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
    from pyphi import System
    from pyphi.conf import config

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
    from pyphi.conf import ConfigurationError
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

    from pyphi.conf import ConfigurationError
    from pyphi.conf import config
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


def test_iit3_module_functions_require_iit3_pin():
    import pytest

    import pyphi
    from pyphi import examples
    from pyphi.conf import presets
    from pyphi.conf._field_routing import ConfigurationError
    from pyphi.formalism import iit3

    with pyphi.config.override(**presets.iit4_2026):
        with pytest.raises(ConfigurationError, match="active formalism"):
            iit3.sia(examples.basic_system())
        with pytest.raises(ConfigurationError, match="active formalism"):
            iit3.conceptual_info(examples.basic_system())
        with pytest.raises(ConfigurationError, match="active formalism"):
            iit3.ces(examples.basic_system())
