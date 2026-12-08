"""B13 — eager config-combination validation.

Cross-field config constraints (``pyphi/conf/constraints.py``) reject
silently-wrong combinations of individually-valid options at configuration
time, rather than at compute time or not at all. These tests pin:

  - every shipped preset passes (the validator must never reject a canonical
    config);
  - known-wrong measure/version combinations raise ``ConfigurationError`` with
    a message naming both conflicting fields and a fix;
  - the system measure applies the intrinsic-information requirement exactly
    when the version is defined by it, so setting the version alone is
    rejected;
  - ``validate_config=False`` opts out;
  - a rejected override/load does not corrupt global config state;
  - an enumeration over each version's ``compatible_measures`` is classified
    consistently with the reactive ``check_measure_compatible`` boundary.
"""

from __future__ import annotations

import textwrap

import pytest

from pyphi.conf import ConfigurationError
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.formalism.base import FORMALISM_REGISTRY
from pyphi.partition import system_partition_types

# Versions whose formalism consults system_phi_measure (the 4.0 family).
_FOUR_OH = ["IIT_4_0_2023", "IIT_4_0_2026"]

# Each IIT version's canonical preset (sets a system_partition_scheme the
# formalism accepts).
_VERSION_PRESETS = {
    "IIT_3_0": "iit3",
    "IIT_4_0_2023": "iit4_2023",
    "IIT_4_0_2026": "iit4_2026",
}


def _install_unchecked(**iit_fields: object) -> None:
    """Install the live config with ``iit_fields`` changed, skipping the
    cross-field checks, as a worker installs a snapshot. Every other write
    is checked, so this is how a mixed config reaches the dispatch checks."""
    import dataclasses

    snap = config.snapshot()
    iit = dataclasses.replace(snap.formalism.iit, **iit_fields)
    formalism = dataclasses.replace(snap.formalism, iit=iit)
    config.install_snapshot(dataclasses.replace(snap, formalism=formalism))


class TestPresetsPass:
    @pytest.mark.parametrize("preset_name", ["iit3", "iit4_2023", "iit4_2026"])
    def test_canonical_preset_validates(self, preset_name: str) -> None:
        preset = getattr(presets, preset_name)
        with config.override(**preset):
            pass  # no ConfigurationError


class TestIncompatibleCombosRejected:
    def test_iit3_with_intrinsic_information_mechanism(self) -> None:
        """The roadmap's headline example: IIT 3.0 + an IIT-4.0-only measure."""
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit3,
                **{"iit.mechanism_phi_measure": "INTRINSIC_INFORMATION"},
            ),
        ):
            pass
        message = str(exc.value)
        # Names both conflicting fields and offers a fix.
        assert "mechanism_phi_measure" in message
        assert "version" in message
        assert "INTRINSIC_INFORMATION" in message
        assert "Fix" in message

    def test_iit4_with_emd_mechanism(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="mechanism_phi_measure"),
            config.override(**{"iit.mechanism_phi_measure": "EMD"}),
        ):
            pass

    def test_iit4_with_emd_system_measure(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="system_phi_measure"),
            config.override(**{"iit.system_phi_measure": "EMD"}),
        ):
            pass

    def test_unregistered_version(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="not a registered"),
            config.override(**{"iit.version": "IIT_9_9_BOGUS"}),
        ):
            pass


class TestIntrinsicInformationRequirement:
    """The system measure must apply the intrinsic-information requirement
    exactly when the version is defined by it, in both directions."""

    def test_version_2023_alone_is_rejected(self) -> None:
        """Setting only the version leaves the requirement-applying default
        measure in place, which would label the current quantity as 2023."""
        with (
            pytest.raises(ConfigurationError, match="IIT_4_0_2023"),
            config.override(**presets.iit4_2026, **{"iit.version": "IIT_4_0_2023"}),
        ):
            pass

    def test_version_2026_with_gid_system_measure_is_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="IIT_4_0_2026"),
            config.override(**presets.iit4_2023, **{"iit.version": "IIT_4_0_2026"}),
        ):
            pass

    @pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
    def test_presets_are_allowed(self, preset: str) -> None:
        with config.override(**getattr(presets, preset)):
            pass


class TestConfirmedValidCombos:
    def test_iit3_system_measure_left_at_default_is_allowed(self) -> None:
        """IIT 3.0 never consults system_phi_measure, so its (4.0-default) value
        is not flagged."""
        with config.override(**presets.iit3):
            assert (
                config.formalism.iit.system_phi_measure
                == "GENERALIZED_INTRINSIC_DIFFERENCE"
            )


class TestOptOut:
    def test_validate_config_false_bypasses(self) -> None:
        with config.override(
            validate_config=False, **{"iit.mechanism_phi_measure": "EMD"}
        ):
            assert config.formalism.iit.mechanism_phi_measure == "EMD"

    def test_validate_config_default_true(self) -> None:
        assert config.infrastructure.validate_config is True


class TestNoStateCorruption:
    def test_rejected_override_restores_state(self) -> None:
        before = config.formalism.iit.mechanism_phi_measure
        with (
            pytest.raises(ConfigurationError),
            config.override(**{"iit.mechanism_phi_measure": "EMD"}),
        ):
            pass
        assert config.formalism.iit.mechanism_phi_measure == before

    def test_rejected_yaml_load_restores_state(self, tmp_path) -> None:
        before = config.snapshot()
        path = tmp_path / "bad.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            formalism:
              iit:
                mechanism_phi_measure: EMD
            """)
        )
        try:
            with pytest.raises(ConfigurationError):
                config.load_yaml(str(path))
            assert (
                config.formalism.iit.mechanism_phi_measure
                == before.formalism.iit.mechanism_phi_measure
            )
        finally:
            config.install_snapshot(before)


def _mechanism_measures(version: str) -> frozenset[str]:
    """The measures a version accepts for mechanisms: its declared mechanism
    set, or every measure it defines when it declares none."""
    formalism = FORMALISM_REGISTRY[version]
    declared = getattr(formalism, "compatible_mechanism_measures", None)
    return frozenset(formalism.compatible_measures if declared is None else declared)


class TestEnumerationConsistency:
    """Every (version, mechanism measure) pair is classified consistently with
    the version's set of mechanism measures."""

    @pytest.mark.parametrize("version", ["IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026"])
    def test_every_compatible_mechanism_measure_passes(self, version: str) -> None:
        # Base off the version's preset so the system_partition_scheme is one the
        # formalism accepts (otherwise IIT 3.0 + the default 4.0 scheme is itself a
        # rejected combination, unrelated to the measure under test).
        preset = getattr(presets, _VERSION_PRESETS[version])
        compatible = _mechanism_measures(version)
        assert compatible
        for measure in compatible:
            with config.override(**preset, **{"iit.mechanism_phi_measure": measure}):
                assert config.formalism.iit.mechanism_phi_measure == measure

    @pytest.mark.parametrize(
        ("version", "incompatible"),
        [
            ("IIT_3_0", "GENERALIZED_INTRINSIC_DIFFERENCE"),
            ("IIT_3_0", "INTRINSIC_INFORMATION"),
            ("IIT_4_0_2023", "EMD"),
            ("IIT_4_0_2023", "L1"),
            ("IIT_4_0_2026", "EMD"),
        ],
    )
    def test_incompatible_mechanism_measure_rejected(
        self, version: str, incompatible: str
    ) -> None:
        compatible = FORMALISM_REGISTRY[version].compatible_measures
        assert incompatible not in compatible  # sanity: truly incompatible
        with (
            pytest.raises(ConfigurationError),
            config.override(
                **{"iit.version": version, "iit.mechanism_phi_measure": incompatible}
            ),
        ):
            pass


class TestIntrinsicInformationIsNotAMechanismMeasure:
    """``INTRINSIC_INFORMATION`` takes the minimum of the difference a
    partition makes and the intrinsic differentiation. That minimum is the
    requirement on φₛ (Mayner et al. 2026, Eq. 23) and is not defined for a
    mechanism over a purview, so IIT 4.0 accepts the name as a system measure
    and a specification measure but not as a mechanism measure."""

    @pytest.mark.parametrize("version", _FOUR_OH)
    def test_formalism_declares_separate_measure_sets(self, version: str) -> None:
        formalism = FORMALISM_REGISTRY[version]
        assert formalism.compatible_mechanism_measures == frozenset(
            {"GENERALIZED_INTRINSIC_DIFFERENCE"}
        )
        assert formalism.compatible_system_measures == frozenset(
            {"GENERALIZED_INTRINSIC_DIFFERENCE", "INTRINSIC_INFORMATION"}
        )
        assert formalism.compatible_measures == (
            formalism.compatible_mechanism_measures
            | formalism.compatible_system_measures
        )
        assert "INTRINSIC_INFORMATION" in formalism.compatible_specification_measures

    @pytest.mark.parametrize("version", _FOUR_OH)
    def test_rejected_as_mechanism_measure(self, version: str) -> None:
        preset = getattr(presets, _VERSION_PRESETS[version])
        with (
            pytest.raises(ConfigurationError) as excinfo,
            config.override(
                **preset, **{"iit.mechanism_phi_measure": "INTRINSIC_INFORMATION"}
            ),
        ):
            pass
        message = str(excinfo.value)
        assert "mechanism_phi_measure='INTRINSIC_INFORMATION'" in message
        assert "not a mechanism measure" in message
        assert "GENERALIZED_INTRINSIC_DIFFERENCE" in message
        # The message says where the name is still valid.
        assert "system_phi_measure" in message
        assert "specification_measure" in message

    def test_rejected_on_plain_assignment(self) -> None:
        before = config.formalism.iit.mechanism_phi_measure
        with pytest.raises(ConfigurationError, match="not a mechanism measure"):
            config.mechanism_phi_measure = "INTRINSIC_INFORMATION"
        # A rejected write leaves the configuration unchanged.
        assert config.formalism.iit.mechanism_phi_measure == before

    def test_still_valid_as_system_measure(self) -> None:
        with config.override(**presets.iit4_2026):
            assert config.formalism.iit.system_phi_measure == "INTRINSIC_INFORMATION"

    @pytest.mark.parametrize("version", _FOUR_OH)
    def test_still_valid_as_specification_measure(self, version: str) -> None:
        preset = getattr(presets, _VERSION_PRESETS[version])
        with config.override(
            **preset, **{"iit.specification_measure": "INTRINSIC_INFORMATION"}
        ):
            assert config.formalism.iit.specification_measure == "INTRINSIC_INFORMATION"

    def test_iit3_message_is_the_version_message(self) -> None:
        # IIT 3.0 does not define the measure at all, which is a different
        # error from a measure defined for the other role.
        with (
            pytest.raises(ConfigurationError) as excinfo,
            config.override(
                **presets.iit3, **{"iit.mechanism_phi_measure": "INTRINSIC_INFORMATION"}
            ),
        ):
            pass
        assert "is not compatible with formalism.iit.version='IIT_3_0'" in str(
            excinfo.value
        )


class TestSystemSchemeSingleSourceOfTruth:
    def test_iit3_formalism_declares_restricted_scheme_set(self) -> None:
        formalism = FORMALISM_REGISTRY["IIT_3_0"]
        assert formalism.compatible_system_partition_schemes == frozenset(
            {"DIRECTED_BIPARTITION", "DIRECTED_BIPARTITION_CUT_ONE"}
        )

    @pytest.mark.parametrize("version", _FOUR_OH)
    def test_iit4_formalism_leaves_scheme_open(self, version: str) -> None:
        assert FORMALISM_REGISTRY[version].compatible_system_partition_schemes is None

    def test_reactive_raise_reads_the_attribute(self) -> None:
        """sia_partitions() rejects an out-of-set scheme under IIT 3.0, using the
        same set the formalism declares (validation off, so the eager constraint
        is not what fires)."""
        from pyphi import examples

        out_of_set = "DIRECTED_SET_PARTITION"
        compatible = FORMALISM_REGISTRY["IIT_3_0"].compatible_system_partition_schemes
        assert compatible is not None and out_of_set not in compatible
        with (
            config.override(
                **presets.iit3,
                validate_config=False,
                **{"iit.system_partition_scheme": out_of_set},
            ),
            pytest.raises(ValueError, match="system partition scheme"),
        ):
            examples.basic_system().sia()


class TestSystemSchemeConstraint:
    def test_iit3_with_set_partition_scheme_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit3,
                **{"iit.system_partition_scheme": "DIRECTED_SET_PARTITION"},
            ),
        ):
            pass
        message = str(exc.value)
        assert "system_partition_scheme" in message
        assert "version" in message
        assert "DIRECTED_SET_PARTITION" in message
        assert "Fix" in message

    @pytest.mark.parametrize(
        "scheme", ["DIRECTED_BIPARTITION", "DIRECTED_BIPARTITION_CUT_ONE"]
    )
    def test_iit3_with_valid_scheme_passes(self, scheme: str) -> None:
        with config.override(**presets.iit3, **{"iit.system_partition_scheme": scheme}):
            assert config.formalism.iit.system_partition_scheme == scheme

    @pytest.mark.parametrize("version", _FOUR_OH)
    def test_iit4_accepts_every_registered_scheme(self, version: str) -> None:
        for scheme in system_partition_types.store:
            with config.override(
                **getattr(presets, _VERSION_PRESETS[version]),
                **{"iit.system_partition_scheme": scheme},
            ):
                assert config.formalism.iit.system_partition_scheme == scheme

    def test_validate_config_false_bypasses_scheme_constraint(self) -> None:
        with config.override(
            **presets.iit3,
            validate_config=False,
            **{"iit.system_partition_scheme": "DIRECTED_SET_PARTITION"},
        ):
            assert (
                config.formalism.iit.system_partition_scheme == "DIRECTED_SET_PARTITION"
            )

    def test_rejected_scheme_override_restores_state(self) -> None:
        with config.override(**presets.iit3):
            before = config.formalism.iit.system_partition_scheme
            with (
                pytest.raises(ConfigurationError),
                config.override(
                    **{"iit.system_partition_scheme": "DIRECTED_SET_PARTITION"}
                ),
            ):
                pass
            assert config.formalism.iit.system_partition_scheme == before


class TestSystemSchemeEnumerationConsistency:
    """The eager constraint's accept/reject for IIT 3.0 matches whether a real
    SIA computes vs raises, for every registered system scheme."""

    def test_iit3_classification_matches_sia_behavior(self) -> None:
        from pyphi import examples

        for scheme in sorted(system_partition_types.store):
            eager_rejected = False
            try:
                with config.override(
                    **presets.iit3, **{"iit.system_partition_scheme": scheme}
                ):
                    pass
            except ConfigurationError:
                eager_rejected = True

            sia_raised = False
            try:
                with config.override(
                    **presets.iit3,
                    validate_config=False,
                    **{"iit.system_partition_scheme": scheme},
                ):
                    examples.basic_system().sia()
            except ValueError:
                sia_raised = True

            assert eager_rejected == sia_raised, scheme


class TestSpecificationMeasureCompatibility:
    """specification_measure drives the specified-state search under IIT 4.0;
    an unsupported value (e.g. EMD) silently changes Φ and φ_s."""

    def test_iit4_2026_with_emd_specification_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(**presets.iit4_2026, **{"iit.specification_measure": "EMD"}),
        ):
            pass
        message = str(exc.value)
        assert "specification_measure" in message
        assert "version" in message
        assert "EMD" in message
        assert "Fix" in message

    def test_iit4_2023_with_kld_specification_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="specification_measure"),
            config.override(**presets.iit4_2023, **{"iit.specification_measure": "KLD"}),
        ):
            pass

    @pytest.mark.parametrize("version", _FOUR_OH)
    @pytest.mark.parametrize(
        "measure",
        [
            "GENERALIZED_INTRINSIC_DIFFERENCE",
            "INTRINSIC_SPECIFICATION",
            # The composite INTRINSIC_INFORMATION is a valid specification
            # measure — it must NOT be rejected.
            "INTRINSIC_INFORMATION",
        ],
    )
    def test_compatible_specification_measures_allowed(
        self, version: str, measure: str
    ) -> None:
        preset = getattr(presets, _VERSION_PRESETS[version])
        with config.override(**preset, **{"iit.specification_measure": measure}):
            assert config.formalism.iit.specification_measure == measure

    def test_iit3_never_consults_specification_measure(self) -> None:
        """IIT 3.0 has no specified-state phase, so any value passes."""
        with config.override(**presets.iit3, **{"iit.specification_measure": "EMD"}):
            assert config.formalism.iit.specification_measure == "EMD"

    def test_assignment_is_checked(self) -> None:
        with (
            config.override(**presets.iit4_2026),
            pytest.raises(ConfigurationError, match="specification_measure"),
        ):
            config["iit.specification_measure"] = "EMD"

    def test_unchecked_config_fails_at_dispatch(self) -> None:
        """A mixed config that skipped the eager check must fail at the IIT
        4.0 dispatch boundary, not silently compute a different Φ (1.125 ->
        1.75 on basic)."""
        from pyphi import examples
        from pyphi.formalism.base import MeasureNotCompatibleError

        with config.override(**presets.iit4_2026):
            _install_unchecked(specification_measure="EMD")
            with pytest.raises(MeasureNotCompatibleError, match="specification measure"):
                examples.basic_system().sia()

    def test_validate_config_false_bypasses_dispatch_check(self) -> None:
        """The reactive check shares the eager opt-out: with validation off,
        the deliberately unsupported combination computes."""
        import dataclasses

        from pyphi import examples

        overrides = dict(presets.iit4_2026)
        overrides["iit"] = dataclasses.replace(
            overrides["iit"], specification_measure="EMD"
        )
        with (
            config.override(validate_config=False),
            config.override(**overrides),
        ):
            examples.basic_system().sia()  # no raise


class TestBackgroundConditioningConstraint:
    """IIT 3.0 is pinned to the observed-current-state background convention;
    IIT 4.0's causal marginalization silently halves phi on proper-subset
    systems (e.g. 1.0 -> 0.5 on basic (0, 2))."""

    def test_iit3_with_causal_marginalization_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit3,
                **{"iit.background_conditioning": "CAUSAL_MARGINALIZATION"},
            ),
        ):
            pass
        message = str(exc.value)
        assert "background_conditioning" in message
        assert "version" in message
        assert "Fix" in message

    def test_iit3_preset_convention_allowed(self) -> None:
        with config.override(**presets.iit3):
            assert (
                config.formalism.iit.background_conditioning == "CONDITION_CURRENT_STATE"
            )

    @pytest.mark.parametrize("version", _FOUR_OH)
    @pytest.mark.parametrize(
        "convention", ["CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"]
    )
    def test_iit4_unconstrained(self, version: str, convention: str) -> None:
        preset = getattr(presets, _VERSION_PRESETS[version])
        with config.override(**preset, **{"iit.background_conditioning": convention}):
            assert config.formalism.iit.background_conditioning == convention

    def test_unchecked_config_fails_at_dispatch(self) -> None:
        from pyphi import examples

        with config.override(**presets.iit3):
            _install_unchecked(background_conditioning="CAUSAL_MARGINALIZATION")
            with pytest.raises(ConfigurationError, match="background_conditioning"):
                examples.basic_system().sia()

    def test_system_pin_takes_precedence_at_dispatch(self) -> None:
        """A System pinned to the IIT 3.0 convention computes even when the
        ambient config field carries the 4.0 default: the dispatch check reads
        the convention in effect for the system."""
        from pyphi import System
        from pyphi import examples

        with config.override(**presets.iit3):
            _install_unchecked(background_conditioning="CAUSAL_MARGINALIZATION")
            system = System(
                examples.basic_substrate(),
                (1, 0, 0),
                background_conditioning="CONDITION_CURRENT_STATE",
            )
            assert float(system.sia().phi) == pytest.approx(2.3125, abs=1e-4)

    def test_validate_config_false_bypasses_dispatch_check(self) -> None:
        """The reactive check shares the eager opt-out, so the deliberately
        marginalized IIT 3.0 variant (pinned by the golden zoo) computes."""
        import dataclasses

        from pyphi import examples

        overrides = dict(presets.iit3)
        overrides["iit"] = dataclasses.replace(
            overrides["iit"], background_conditioning="CAUSAL_MARGINALIZATION"
        )
        with (
            config.override(validate_config=False),
            config.override(**overrides),
        ):
            examples.basic_system().sia()  # no raise


class TestVersionRequiresIiCap:
    """IIT_4_0_2026 is defined by the intrinsic-information requirement
    (Eq. 23); pairing it with a system measure that lacks the requirement
    silently computes the 2023 quantity while reporting version 2026."""

    def test_2026_with_gid_system_measure_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit4_2026,
                **{"iit.system_phi_measure": "GENERALIZED_INTRINSIC_DIFFERENCE"},
            ),
        ):
            pass
        message = str(exc.value)
        assert "system_phi_measure" in message
        assert "version" in message
        assert "Fix" in message

    def test_2026_preset_allowed(self) -> None:
        with config.override(**presets.iit4_2026):
            assert config.formalism.iit.system_phi_measure == "INTRINSIC_INFORMATION"

    def test_2023_with_gid_allowed(self) -> None:
        with config.override(**presets.iit4_2023):
            assert (
                config.formalism.iit.system_phi_measure
                == "GENERALIZED_INTRINSIC_DIFFERENCE"
            )


class TestMechanismPartitionSchemeConstraint:
    def test_iit3_rejects_joint_partition_all(self):
        overrides = {
            "iit.version": "IIT_3_0",
            "iit.mechanism_phi_measure": "EMD",
            "iit.system_phi_measure": "EMD",
            "iit.specification_measure": "EMD",
            "iit.system_partition_scheme": "DIRECTED_BIPARTITION",
            "iit.mechanism_partition_scheme": "JOINT_PARTITION_ALL",
        }
        with (
            pytest.raises(ConfigurationError, match="mechanism_partition_scheme"),
            config.override(**overrides),
        ):
            pass

    def test_iit4_unconstrained(self):
        with config.override(**{"iit.mechanism_partition_scheme": "JOINT_BIPARTITION"}):
            assert config.formalism.iit.mechanism_partition_scheme == "JOINT_BIPARTITION"

    def test_unchecked_config_sia_fails_at_dispatch(self) -> None:
        """An IIT 3.0 config that skipped the eager check and carries the IIT
        4.0 mechanism partition family must fail at the dispatch boundary,
        not silently compute a different phi (2.3125 -> 2.5208 on basic)."""
        from pyphi import examples

        with config.override(**presets.iit3):
            _install_unchecked(mechanism_partition_scheme="JOINT_PARTITION_ALL")
            with pytest.raises(ConfigurationError, match="mechanism_partition_scheme"):
                examples.basic_system().sia()

    def test_unchecked_config_ces_fails_at_mechanism_dispatch(self) -> None:
        """The CES path reaches mechanisms without evaluate_system, so the
        mechanism-MIP funnel must carry its own check."""
        from pyphi import examples
        from pyphi.formalism import iit3 as iit3_module

        with config.override(**presets.iit3):
            _install_unchecked(mechanism_partition_scheme="JOINT_PARTITION_ALL")
            with pytest.raises(ConfigurationError, match="mechanism_partition_scheme"):
                iit3_module.ces(examples.basic_system())


class TestCesMeasureCompatibility:
    """ces_measure defines Φ for CES-derived formalisms and must be validated."""

    def test_iit3_with_kld_ces_measure_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(**presets.iit3, **{"iit.ces_measure": "KLD"}),
        ):
            pass
        message = str(exc.value)
        assert "ces_measure" in message
        assert "KLD" in message
        assert "not a registered measure" in message

    def test_iit4_with_emd_ces_measure_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError, match="ces_measure"),
            config.override(**{"iit.ces_measure": "EMD"}),
        ):
            pass

    def test_iit3_with_sum_small_phi_allowed(self) -> None:
        """The Gómez et al. (2020) multi-valued configuration must validate."""
        with config.override(**presets.iit3, **{"iit.ces_measure": "SUM_SMALL_PHI"}):
            pass

    def test_iit3_with_emd_allowed(self) -> None:
        with config.override(**presets.iit3):
            pass


class TestSiaTieStrategyCompatibility:
    """SIA tie strategies must be ones the formalism's SIA type supports.

    IIT 3.0 SIA results have no ``normalized_phi``, so the IIT 4.0 default
    ``sia_tie_resolution`` crashes deep inside tie resolution unless caught.
    """

    def test_iit3_with_normalized_phi_rejected_eagerly(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit3, **{"iit.sia_tie_resolution": ["NORMALIZED_PHI"]}
            ),
        ):
            pass
        message = str(exc.value)
        assert "sia_tie_resolution" in message
        assert "NORMALIZED_PHI" in message
        assert "Fix" in message

    def test_iit3_preset_strategies_allowed(self) -> None:
        with config.override(**presets.iit3):
            pass

    def test_iit4_unconstrained(self) -> None:
        with config.override(**{"iit.sia_tie_resolution": ["NORMALIZED_PHI"]}):
            pass

    def test_unchecked_config_fails_at_dispatch_not_inside_tie_resolution(
        self,
    ) -> None:
        """An IIT 3.0 config that skipped the eager check and keeps the IIT
        4.0 ``sia_tie_resolution``: ``sia()`` must fail at the dispatch
        boundary with a ``ConfigurationError`` naming the field, not with an
        ``AttributeError`` from inside tie resolution."""
        import dataclasses

        from pyphi import examples

        overrides = dict(presets.iit3)
        overrides["iit"] = dataclasses.replace(
            overrides["iit"], sia_tie_resolution=("NORMALIZED_PHI", "PARTITION_LEX")
        )
        with (
            config.override(validate_config=False),
            config.override(**overrides),
            pytest.raises(ConfigurationError, match="sia_tie_resolution"),
        ):
            examples.basic_system().sia()


class TestTieStrategyNamesValidatedEagerly:
    """A typo'd tie-resolution strategy name must fail at configuration time,
    not in the middle of a computation."""

    def test_sia_tie_resolution_typo_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit4_2023,
                **{"iit.sia_tie_resolution": ["NORMALISED_PHI"]},
            ),
        ):
            pass
        message = str(exc.value)
        assert "sia_tie_resolution" in message
        assert "NORMALISED_PHI" in message
        assert "NORMALIZED_PHI" in message  # the registered names are listed

    def test_purview_tie_resolution_typo_rejected(self) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(
                **presets.iit4_2023,
                **{"iit.purview_tie_resolution": "PHII"},
            ),
        ):
            pass
        assert "purview_tie_resolution" in str(exc.value)

    def test_registered_names_accepted(self) -> None:
        with config.override(
            **presets.iit4_2023,
            **{"iit.sia_tie_resolution": ["PHI", "PARTITION_LEX"]},
        ):
            pass  # no ConfigurationError


class TestPartitionSchemeNamesValidatedEagerly:
    """A partition scheme name that is not registered fails at configuration
    time, under every version, not when a partition is first enumerated."""

    @pytest.mark.parametrize(
        "path",
        [
            "iit.mechanism_partition_scheme",
            "iit.system_partition_scheme",
            "actual_causation.mechanism_partition_scheme",
        ],
    )
    def test_unregistered_name_rejected(self, path: str) -> None:
        with (
            pytest.raises(ConfigurationError) as exc,
            config.override(**{path: "TRI"}),
        ):
            pass
        message = str(exc.value)
        assert path.split(".")[-1] in message
        assert "'TRI'" in message

    def test_mechanism_message_lists_the_registered_schemes(self) -> None:
        with pytest.raises(ConfigurationError, match="WEDGE_TRIPARTITION"):
            config["iit.mechanism_partition_scheme"] = "TRI"

    def test_system_message_lists_the_registered_schemes(self) -> None:
        with pytest.raises(ConfigurationError, match="DIRECTED_SET_PARTITION"):
            config["iit.system_partition_scheme"] = "TRI"

    def test_ac_registered_names_accepted(self) -> None:
        with config.override(
            **{"actual_causation.mechanism_partition_scheme": "JOINT_BIPARTITION"}
        ):
            pass  # no ConfigurationError
