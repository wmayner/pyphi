"""Tests for the layered config dataclasses."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from dataclasses import fields
from dataclasses import replace

import pytest

from pyphi.conf import config
from pyphi.conf._field_routing import FIELD_TO_LAYER
from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import colliding_formalism_fields
from pyphi.conf._global import _GlobalConfig
from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.conf.snapshot import ConfigSnapshot


class TestNumericsConfig:
    def test_default_precision_is_13(self):
        cfg = NumericsConfig()
        assert cfg.precision == 13

    def test_explicit_precision(self):
        cfg = NumericsConfig(precision=6)
        assert cfg.precision == 6

    def test_is_frozen(self):
        cfg = NumericsConfig()
        with pytest.raises(ConfigurationError, match="read-only"):
            cfg.precision = 6  # type: ignore[misc]

    def test_equality_by_value(self):
        assert NumericsConfig(precision=13) == NumericsConfig(precision=13)
        assert NumericsConfig(precision=13) != NumericsConfig(precision=6)

    def test_hashable(self):
        assert hash(NumericsConfig(precision=13)) == hash(NumericsConfig(precision=13))


class TestIITConfig:
    def test_defaults(self):
        cfg = IITConfig()
        assert cfg.version == "IIT_4_0_2026"
        assert cfg.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
        assert cfg.system_phi_measure == "INTRINSIC_INFORMATION"
        assert cfg.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        assert cfg.system_partition_scheme == "DIRECTED_SET_PARTITION"
        assert cfg.shortcircuit_sia is True

    def test_is_frozen(self):
        cfg = IITConfig()
        with pytest.raises(ConfigurationError, match="read-only"):
            cfg.version = "IIT_3_0"  # type: ignore[misc]

    def test_replace_returns_new_instance(self):
        a = IITConfig()
        b = replace(a, mechanism_phi_measure="EMD")
        assert a.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
        assert b.mechanism_phi_measure == "EMD"

    def test_mip_tie_resolution_default_is_immutable_tuple(self):
        cfg = IITConfig()
        assert cfg.mip_tie_resolution == ("NORMALIZED_PHI", "NEGATIVE_PHI")
        assert isinstance(cfg.mip_tie_resolution, tuple)

    @pytest.mark.parametrize("option", ["state", "mip", "purview", "sia"])
    def test_a_list_is_copied(self, option):
        option = f"{option}_tie_resolution"
        names = ["PHI", "PARTITION_LEX"]
        cfg = IITConfig(**{option: names})
        names.append("PURVIEW_SIZE")
        assert getattr(cfg, option) == ("PHI", "PARTITION_LEX")
        hash(cfg)


class TestActualCausationConfig:
    def test_defaults_match_paper(self):
        cfg = ActualCausationConfig()
        assert cfg.alpha_measure == "PMI"
        assert cfg.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        assert cfg.partitioned_repertoire_scheme == "PRODUCT"

    def test_fields_are_the_choices_that_reach_the_computation(self):
        """The options are the ones actual causation reads. ``background_scheme``
        and ``alpha_aggregation`` each had one value and no effect."""
        from dataclasses import fields

        assert [f.name for f in fields(ActualCausationConfig)] == [
            "version",
            "alpha_measure",
            "mechanism_partition_scheme",
            "partitioned_repertoire_scheme",
        ]

    def test_is_frozen(self):
        cfg = ActualCausationConfig()
        with pytest.raises(ConfigurationError, match="read-only"):
            cfg.alpha_measure = "KLD"  # type: ignore[misc]

    def test_invalid_partitioned_repertoire_scheme_raises(self):
        import pyphi

        with (
            pytest.raises(
                ConfigurationError,
                match=r"formalism\.actual_causation\.partitioned_repertoire_scheme"
                r"='BOGUS' is not a registered",
            ),
            pyphi.config.override(
                {"actual_causation.partitioned_repertoire_scheme": "BOGUS"}
            ),
        ):
            pass

    @pytest.mark.parametrize("name", ["background_scheme", "alpha_aggregation"])
    def test_removed_option_is_not_accepted_in_code(self, name):
        """Outside a saved file, a removed option is an error that says it is
        gone; it does not suggest a different option with a similar name."""
        import pyphi

        with pytest.raises(TypeError, match=name):
            ActualCausationConfig(**{name: "X"})
        with (
            pytest.raises(ConfigurationError, match="removed it") as error,
            pyphi.config.override(**{name: "X"}),
        ):
            pass
        assert "Did you mean" not in str(error.value)
        with (
            pytest.raises(ConfigurationError, match="removed it"),
            pyphi.config.override({f"actual_causation.{name}": "X"}),
        ):
            pass
        with pytest.raises(ConfigurationError, match="removed it"):
            setattr(pyphi.config.formalism.actual_causation, name, "X")
        with pytest.raises(AttributeError, match="removed it"):
            getattr(pyphi.config, name)


class TestFormalismConfig:
    def test_holds_two_subnamespaces(self):
        cfg = FormalismConfig()
        assert isinstance(cfg.iit, IITConfig)
        assert isinstance(cfg.actual_causation, ActualCausationConfig)

    def test_iit_defaults_visible_through_formalism(self):
        cfg = FormalismConfig()
        assert cfg.iit.version == "IIT_4_0_2026"
        assert cfg.iit.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"

    def test_ac_defaults_visible_through_formalism(self):
        cfg = FormalismConfig()
        assert cfg.actual_causation.alpha_measure == "PMI"

    def test_is_frozen(self):
        cfg = FormalismConfig()
        with pytest.raises(ConfigurationError, match="read-only"):
            cfg.iit = IITConfig()  # type: ignore[misc]

    def test_replace_swaps_iit(self):
        a = FormalismConfig()
        new_iit = replace(a.iit, mechanism_phi_measure="EMD")
        b = replace(a, iit=new_iit)
        assert a.iit.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
        assert b.iit.mechanism_phi_measure == "EMD"

    def test_has_no_as_kwargs(self):
        assert not hasattr(FormalismConfig, "as_kwargs")


class TestInfrastructureConfig:
    def test_defaults_match_legacy(self):
        cfg = InfrastructureConfig()
        assert cfg.parallel is False
        assert cfg.parallel_workers == -1
        assert cfg.parallel_backend == "local"
        assert cfg.cache_repertoires is True
        assert cfg.cache_potential_purviews is True
        assert cfg.clear_system_caches_after_computing_sia is False
        assert cfg.memory_ceiling_percentage == 50
        assert cfg.progress_bars is True
        assert cfg.repr_verbosity == 2
        assert cfg.print_fractions is True
        assert cfg.label_separator is None
        assert cfg.welcome_off is False
        assert cfg.validate_system_states is True
        assert cfg.validate_conditional_independence is True

    def test_parallel_evaluation_dict_has_expected_keys(self):
        cfg = InfrastructureConfig()
        assert set(cfg.parallel_complex_evaluation.keys()) == {
            "parallel",
            "sequential_threshold",
            "chunksize",
            "progress",
        }
        # Recommended levels default to parallel=True (gated by master switch);
        # fine-grained levels remain False by default.
        for name in (
            "parallel_complex_evaluation",
            "parallel_partition_evaluation",
            "parallel_distinction_evaluation",
            "parallel_purview_evaluation",
            "parallel_macro_system_evaluation",
        ):
            assert getattr(cfg, name)["parallel"] is True, name
        assert cfg.parallel_mechanism_partition_evaluation["parallel"] is False
        assert cfg.parallel_relation_evaluation["parallel"] is False

    def test_partial_parallel_dict_merges_over_defaults(self):
        """A partial per-level dict must keep the tuned defaults for the keys
        it omits, not collapse them to the call-site fallbacks (e.g. the
        relation level's sequential_threshold of 8192 vs map_reduce's 1)."""
        cfg = InfrastructureConfig(parallel_relation_evaluation={"parallel": True})
        assert dict(cfg.parallel_relation_evaluation) == {
            "parallel": True,
            "sequential_threshold": 8192,
            "chunksize": 4096,
            "progress": True,
        }

    def test_partial_parallel_dict_merges_via_override(self):
        with config.override(parallel_relation_evaluation={"parallel": True}):
            stored = config.infrastructure.parallel_relation_evaluation
            assert stored["parallel"] is True
            assert stored["sequential_threshold"] == 8192
            assert stored["chunksize"] == 4096

    def test_unknown_parallel_dict_key_rejected(self):
        with pytest.raises(ConfigurationError) as exc:
            InfrastructureConfig(
                parallel_relation_evaluation={
                    "parallel": True,
                    "sequential_thresold": 8192,  # typo'd on purpose
                }
            )
        message = str(exc.value)
        assert "sequential_thresold" in message
        assert "sequential_threshold" in message  # names the valid keys
        assert "parallel_relation_evaluation" in message

    def test_full_parallel_dict_passes_unchanged(self):
        full = {
            "parallel": True,
            "sequential_threshold": 1,
            "chunksize": 2,
            "progress": False,
        }
        cfg = InfrastructureConfig(parallel_mechanism_partition_evaluation=full)
        assert dict(cfg.parallel_mechanism_partition_evaluation) == full

    def test_is_frozen(self):
        cfg = InfrastructureConfig()
        with pytest.raises(ConfigurationError, match="read-only"):
            cfg.parallel = True  # type: ignore[misc]


class TestConfigSnapshot:
    def test_construction(self):
        snap = ConfigSnapshot(
            formalism=FormalismConfig(),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(),
        )
        assert snap.numerics.precision == 13
        assert snap.formalism.iit.version == "IIT_4_0_2026"

    def test_is_frozen(self):
        snap = ConfigSnapshot(
            formalism=FormalismConfig(),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(),
        )
        with pytest.raises(FrozenInstanceError):
            snap.numerics = NumericsConfig(precision=6)  # type: ignore[misc]

    def test_diff_finds_differences(self):
        a = ConfigSnapshot(
            formalism=FormalismConfig(),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(precision=13),
        )
        b = ConfigSnapshot(
            formalism=FormalismConfig(iit=IITConfig(mechanism_phi_measure="EMD")),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(precision=6),
        )
        diff = a.diff(b)
        assert diff == {
            "formalism.iit.mechanism_phi_measure": (
                "GENERALIZED_INTRINSIC_DIFFERENCE",
                "EMD",
            ),
            "numerics.precision": (13, 6),
        }

    def test_diff_empty_when_equal(self):
        a = ConfigSnapshot(
            formalism=FormalismConfig(),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(),
        )
        b = ConfigSnapshot(
            formalism=FormalismConfig(),
            infrastructure=InfrastructureConfig(),
            numerics=NumericsConfig(),
        )
        assert a.diff(b) == {}

    def test_as_overrides_and_override_snapshot_reproduce_all_fields(self):
        assert not hasattr(ConfigSnapshot, "as_kwargs")
        snap = ConfigSnapshot(
            formalism=FormalismConfig(
                iit=IITConfig(version="IIT_3_0", mechanism_phi_measure="EMD")
            ),
            infrastructure=InfrastructureConfig(parallel=True),
            numerics=NumericsConfig(precision=6),
        )
        overrides = snap.as_overrides()
        assert overrides["iit.version"] == "IIT_3_0"
        assert overrides["iit.mechanism_phi_measure"] == "EMD"
        assert overrides["parallel"] is True
        assert overrides["precision"] == 6
        for collider in colliding_formalism_fields():
            assert f"iit.{collider}" in overrides
            assert f"actual_causation.{collider}" in overrides


class TestFieldRouting:
    def test_unique_iit_fields_route_to_iit_subnamespace(self):
        # Pick a non-colliding IIT-only field and verify the routing target.
        assert FIELD_TO_LAYER["mechanism_phi_measure"] == ("formalism", "iit")

    def test_unique_ac_fields_route_to_actual_causation_subnamespace(self):
        # ``measure`` is unique to AC.
        assert FIELD_TO_LAYER["alpha_measure"] == ("formalism", "actual_causation")

    def test_colliding_fields_excluded_from_routing(self):
        # ``mechanism_partition_scheme`` exists in both IIT and AC.
        for name in colliding_formalism_fields():
            assert name not in FIELD_TO_LAYER

    def test_collisions_set_matches_intersection(self):
        iit_names = {f.name for f in fields(IITConfig)}
        ac_names = {f.name for f in fields(ActualCausationConfig)}
        assert colliding_formalism_fields() == iit_names & ac_names

    def test_non_formalism_layer_fields_route_with_none_subnamespace(self):
        for f in fields(NumericsConfig):
            assert FIELD_TO_LAYER[f.name] == ("numerics", None)
        for f in fields(InfrastructureConfig):
            assert FIELD_TO_LAYER[f.name] == ("infrastructure", None)


# Several of these tests exercise the uppercase 1.x spelling on purpose.
@pytest.mark.filterwarnings("ignore::FutureWarning")
class TestGlobalConfigFacade:
    def test_layered_reads_work(self):
        assert config.numerics.precision == 13
        assert config.formalism.iit.version == "IIT_4_0_2026"
        assert config.formalism.actual_causation.alpha_measure == "PMI"
        assert config.infrastructure.parallel is False

    def test_legacy_uppercase_read_still_works(self):
        # Uppercase legacy access is preserved for non-colliding leaves.
        assert config.PRECISION == 13
        assert config.PARALLEL is False
        assert config.CES_MEASURE == "SUM_SMALL_PHI"
        assert config.MECHANISM_PHI_MEASURE == "GENERALIZED_INTRINSIC_DIFFERENCE"

    def test_legacy_uppercase_write_propagates_to_layered_view(self):
        original = config.PRECISION
        config.PRECISION = 7
        try:
            assert config.numerics.precision == 7
        finally:
            config.PRECISION = original

    def test_lowercase_layered_write_propagates_to_uppercase_view(self):
        original = config.PRECISION
        config.precision = 9
        try:
            assert config.PRECISION == 9
            assert config.numerics.precision == 9
        finally:
            config.PRECISION = original

    def test_unknown_lowercase_field_raises(self):
        with pytest.raises(ConfigurationError, match="Unknown config option"):
            config.nonexistent_field = 0

    def test_replacing_layer_attribute_works(self):
        original = config.numerics
        try:
            config.numerics = NumericsConfig(precision=6)
            assert config.numerics.precision == 6
            assert config.PRECISION == 6
        finally:
            config.numerics = original

    def test_replacing_layer_with_wrong_type_raises(self):
        with pytest.raises(ConfigurationError, match="Cannot replace layer"):
            config.numerics = "not a NumericsConfig"  # type: ignore[assignment]

    def test_replacing_iit_subnamespace_works(self):
        original = config.formalism.iit
        try:
            config.iit = IITConfig(specification_measure="INTRINSIC_INFORMATION")
            assert config.formalism.iit.specification_measure == "INTRINSIC_INFORMATION"
            assert config.formalism.actual_causation.alpha_measure == "PMI"
        finally:
            config.iit = original

    def test_replacing_actual_causation_subnamespace_works(self):
        original = config.formalism.actual_causation
        try:
            config.actual_causation = ActualCausationConfig(alpha_measure="WPMI")
            assert config.formalism.actual_causation.alpha_measure == "WPMI"
        finally:
            config.actual_causation = original

    def test_flat_write_to_unique_iit_field_routes_to_iit(self):
        original = config.formalism.iit.specification_measure
        try:
            config.specification_measure = "INTRINSIC_INFORMATION"
            assert config.formalism.iit.specification_measure == "INTRINSIC_INFORMATION"
        finally:
            config.specification_measure = original

    def test_flat_write_to_colliding_field_raises(self):
        with pytest.raises(ConfigurationError, match="ambiguous"):
            config.mechanism_partition_scheme = "JOINT_BIPARTITION"

    def test_flat_read_of_colliding_field_raises(self):
        with pytest.raises(AttributeError, match="ambiguous"):
            _ = config.mechanism_partition_scheme

    def test_snapshot_returns_config_snapshot(self):
        snap = config.snapshot()
        assert isinstance(snap, ConfigSnapshot)
        assert snap.numerics.precision == config.numerics.precision

    def test_global_config_is_global_config_instance(self):
        assert isinstance(config, _GlobalConfig)


class TestDottedPathAccessor:
    def test_read_top_level_layer_field(self):
        assert config["numerics.precision"] == config.numerics.precision

    def test_read_nested_formalism_field(self):
        assert (
            config["formalism.iit.mechanism_phi_measure"]
            == config.formalism.iit.mechanism_phi_measure
        )

    def test_read_actual_causation_field(self):
        assert (
            config["formalism.actual_causation.alpha_measure"]
            == config.formalism.actual_causation.alpha_measure
        )

    def test_read_infrastructure_field(self):
        assert config["infrastructure.parallel"] == config.infrastructure.parallel

    def test_write_top_level_layer_field(self):
        original = config.numerics.precision
        try:
            config["numerics.precision"] = 7
            assert config.numerics.precision == 7
            assert config["numerics.precision"] == 7
        finally:
            config["numerics.precision"] = original

    def test_write_nested_formalism_field(self):
        original = config.formalism.iit.specification_measure
        try:
            config["formalism.iit.specification_measure"] = "INTRINSIC_INFORMATION"
            assert config.formalism.iit.specification_measure == "INTRINSIC_INFORMATION"
        finally:
            config["formalism.iit.specification_measure"] = original

    def test_write_actual_causation_field(self):
        original = config.formalism.actual_causation.alpha_measure
        try:
            config["formalism.actual_causation.alpha_measure"] = "WPMI"
            assert config.formalism.actual_causation.alpha_measure == "WPMI"
        finally:
            config["formalism.actual_causation.alpha_measure"] = original

    def test_read_unknown_path_raises_keyerror(self):
        with pytest.raises(KeyError, match="Unknown config path"):
            _ = config["formalism.iit.nonexistent_field"]

    def test_read_empty_path_raises_keyerror(self):
        with pytest.raises(KeyError, match="Invalid config path"):
            _ = config[""]

    def test_write_empty_path_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Path must address a leaf"):
            config[""] = 1

    def test_write_single_part_path_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Path must address a leaf"):
            config["precision"] = 1

    def test_write_unknown_layer_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Unknown top-level layer"):
            config["bogus.precision"] = 1

    def test_write_unknown_field_within_known_layer_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Unknown config path"):
            config["numerics.nonexistent_field"] = 1


# ---------------------------------------------------------------------------
# Mapping protocol surface
# ---------------------------------------------------------------------------


class TestConfigMappingProtocol:
    """Pin the Mapping protocol behavior on the global config facade."""

    def test_iter_yields_all_leaves(self):
        """iter(config) yields every leaf as a dotted path in declaration order."""
        keys = list(config)
        assert "numerics.precision" in keys
        assert "formalism.iit.version" in keys
        assert "formalism.iit.mechanism_phi_measure" in keys
        assert "formalism.actual_causation.alpha_measure" in keys
        assert "infrastructure.parallel" in keys
        assert "numerics" not in keys
        assert "formalism" not in keys
        assert "formalism.iit" not in keys

    def test_len_matches_iter(self):
        """len(config) equals the number of paths yielded by iteration."""
        assert len(config) == len(list(iter(config)))
        assert len(config) > 0

    def test_contains_dotted_path(self):
        """'numerics.precision' in config is True."""
        assert "numerics.precision" in config
        assert "formalism.iit.mechanism_phi_measure" in config
        assert "infrastructure.parallel" in config

    def test_contains_bare_leaf(self):
        """A bare leaf name resolves via FIELD_TO_LAYER routing."""
        assert "precision" in config
        assert "mechanism_phi_measure" in config

    def test_contains_invalid_path(self):
        """An unknown path is not contained."""
        assert "foo.bar" not in config
        assert "numerics.nonexistent" not in config
        assert "nonexistent" not in config

    def test_contains_non_string(self):
        """Non-string keys are not contained (and do not raise)."""
        assert 42 not in config
        assert None not in config
        assert ("numerics", "precision") not in config

    def test_get_existing_dotted_path(self):
        """config.get('numerics.precision') matches attribute access."""
        assert config.get("numerics.precision") == config.numerics.precision

    def test_get_existing_bare_leaf(self):
        """config.get('precision') routes via FIELD_TO_LAYER."""
        assert config.get("precision") == config.numerics.precision

    def test_get_missing_returns_default(self):
        """config.get on a missing path returns the default."""
        assert config.get("nonexistent", 42) == 42
        assert config.get("foo.bar.baz") is None

    def test_keys_values_items_consistent(self):
        """keys, values, and items agree on order and content."""
        keys = config.keys()
        values = config.values()
        items = config.items()
        assert len(keys) == len(values) == len(items)
        for i, key in enumerate(keys):
            assert items[i] == (key, values[i])
            assert config[key] == values[i]

    def test_items_round_trip(self):
        """Capturing items, mutating, and restoring via __setitem__ recovers state."""
        original_precision = config.numerics.precision
        try:
            config["numerics.precision"] = 99
            assert config["numerics.precision"] == 99
            config["numerics.precision"] = original_precision
            assert config.numerics.precision == original_precision
        finally:
            config["numerics.precision"] = original_precision

    def test_getitem_bare_leaf(self):
        """config['precision'] returns config.numerics.precision."""
        assert config["precision"] == config.numerics.precision
        assert (
            config["mechanism_phi_measure"] == config.formalism.iit.mechanism_phi_measure
        )

    def test_getitem_unknown_bare_leaf(self):
        """An unknown bare leaf key raises KeyError."""
        with pytest.raises(KeyError, match="Unknown config path"):
            config["nonexistent"]


def test_dotted_subscript_subnamespace_shorthand_read():
    assert config["iit.version"] == config["formalism.iit.version"]
    assert (
        config["actual_causation.alpha_measure"]
        == config["formalism.actual_causation.alpha_measure"]
    )


def test_dotted_subscript_subnamespace_shorthand_write():
    original = config["formalism.iit.specification_measure"]
    try:
        config["iit.specification_measure"] = "INTRINSIC_INFORMATION"
        assert config["formalism.iit.specification_measure"] == "INTRINSIC_INFORMATION"
    finally:
        config["formalism.iit.specification_measure"] = original


# These exercise dotted-path routing only, switching ``iit.version`` to
# IIT_3_0 without the matching IIT 3.0 measures, so they disable the cross-field
# config-combination validator (which would otherwise flag IIT_3_0 paired with
# the default 4.0 mechanism measure).
def test_override_dotted_positional_dict():
    before = config["formalism.iit.version"]
    with config.override({"iit.version": "IIT_3_0"}, validate_config=False):
        assert config["formalism.iit.version"] == "IIT_3_0"
    assert config["formalism.iit.version"] == before


def test_override_dotted_via_kwargs():
    before = config["formalism.iit.version"]
    with config.override(validate_config=False, **{"iit.version": "IIT_3_0"}):
        assert config["formalism.iit.version"] == "IIT_3_0"
    assert config["formalism.iit.version"] == before


def test_override_mixed_dotted_and_flat():
    before_v = config["formalism.iit.version"]
    before_p = config["numerics.precision"]
    with config.override({"iit.version": "IIT_3_0"}, precision=6, validate_config=False):
        assert config["formalism.iit.version"] == "IIT_3_0"
        assert config["numerics.precision"] == 6
    assert config["formalism.iit.version"] == before_v
    assert config["numerics.precision"] == before_p


def test_colliding_setattr_error_mentions_dotted_form():
    with pytest.raises(ConfigurationError) as exc:
        config.mechanism_partition_scheme = "JOINT_BIPARTITION"
    msg = str(exc.value)
    assert "override(" in msg
    assert "iit.mechanism_partition_scheme" in msg


def test_colliding_getattr_error_mentions_dotted_form():
    with pytest.raises(AttributeError) as exc:
        _ = config.mechanism_partition_scheme
    assert 'config["iit.mechanism_partition_scheme"]' in str(exc.value)


def test_changing_distinction_phi_normalization_leaves_no_stale_results():
    """A System computed before the option changes gives the same results
    afterwards as a newly built one, on entering an override and on leaving
    it, so nothing needs clearing and nothing warns."""
    import warnings

    import pyphi
    from pyphi import examples

    def summary(system):
        ces = system.ces()
        return (
            round(float(ces.sia.phi), 10),
            tuple(round(float(d.phi), 10) for d in ces.distinctions),
            round(float(ces.big_phi), 8),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
            reused = examples.xor_system()
            before = summary(reused)
            with pyphi.config.override(**{"iit.distinction_phi_normalization": "NONE"}):
                inside = summary(examples.xor_system())
                assert summary(reused) == inside
                made_inside = examples.xor_system()
                summary(made_inside)
            assert summary(made_inside) == before
    # The comparison only means something if the option changes the values.
    assert inside != before


def test_default_formalism_is_iit4_2026():
    """The library default formalism. This is the single canonical assertion
    of the shipping default; flipping the default is a deliberate edit here
    (plus the two default-dependent facade tests ``test_layered_reads_work``
    and ``test_2023_omitted_metric_uses_default``). Do NOT pin a formalism in
    this test — it must observe the real default."""
    from pyphi.conf import config

    iit = config.formalism.iit
    assert iit.version == "IIT_4_0_2026"
    assert iit.system_phi_measure == "INTRINSIC_INFORMATION"
    assert iit.mechanism_phi_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"
    assert iit.specification_measure == "GENERALIZED_INTRINSIC_DIFFERENCE"


def test_default_relation_computation_is_analytical():
    """The library default relation backend. As with the formalism default
    above, do NOT pin a config here — this must observe the real default."""
    from pyphi.conf import config

    assert config.formalism.iit.relation_computation == "ANALYTICAL"


class TestOverrideReentrancy:
    def test_decorated_recursive_function_restores_config(self):
        initial = config.numerics.precision

        @config.override(precision=6)
        def f(n: int) -> int:
            assert config.numerics.precision == 6
            if n:
                return f(n - 1)
            return config.numerics.precision

        assert f(2) == 6
        assert config.numerics.precision == initial

    def test_reused_context_object_restores_config(self):
        initial = config.numerics.precision
        ctx = config.override(precision=7)
        with ctx, ctx:
            assert config.numerics.precision == 7
        assert config.numerics.precision == initial


class TestConfigImmutability:
    def test_preset_tie_resolution_cannot_be_corrupted(self):
        from pyphi.conf import presets

        preset_value = presets.iit4_2026["iit"].sia_tie_resolution
        with config.override(iit=presets.iit4_2026["iit"]):
            live = config.formalism.iit.sia_tie_resolution
            with pytest.raises((TypeError, AttributeError)):
                live.append("CORRUPTED")  # type: ignore[union-attr]
        assert tuple(preset_value) == (
            "NORMALIZED_PHI",
            "SIGNED_NORMALIZED_PHI",
            "NEGATIVE_PHI",
            "PARTITION_LEX",
        )

    def test_iit_config_is_hashable(self):
        assert hash(IITConfig()) is not None

    def test_snapshot_does_not_alias_live_mappings(self):
        snap = config.snapshot()
        live = config.infrastructure.parallel_partition_evaluation
        snap_map = snap.infrastructure.parallel_partition_evaluation
        with pytest.raises(TypeError):
            live["parallel"] = "corrupted"  # type: ignore[index]
        assert dict(snap_map) == dict(live)


class TestSnapshotOverrides:
    def test_replay_restores_layers_and_scopes_explicit_edits(self):
        from pyphi.conf import presets

        with config.override(**presets.iit3, relation_computation="CONCRETE"):
            saved = config.snapshot()
        with config.override(**presets.iit4_2026, relation_computation="ANALYTICAL"):
            before = config.snapshot()
            replay = config.override(saved)
            with replay:
                assert config.snapshot() == saved
                assert config.formalism is saved.formalism
                with config.override(saved, precision=11, parallel=False):
                    assert config.numerics.precision == 11
                    assert not config.infrastructure.parallel
                    assert config.formalism == saved.formalism
                assert config.snapshot() == saved
            assert config.snapshot() == before

    def test_replay_checks_the_final_combination_and_restores_on_failure(self):
        from pyphi.conf import presets

        with config.override(**presets.iit4_2026):
            before = config.snapshot()
            saved = replace(
                before,
                formalism=replace(
                    before.formalism,
                    iit=replace(
                        before.formalism.iit,
                        system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
                    ),
                ),
            )
            with (
                pytest.raises(ConfigurationError, match="system_phi_measure"),
                config.override(saved),
            ):
                pass
            assert config.snapshot() == before
            with config.override(saved, **{"iit.version": "IIT_4_0_2023"}):
                assert config.formalism.iit.version == "IIT_4_0_2023"
            assert config.snapshot() == before

    def test_as_overrides_round_trips_colliding_fields(self):
        from pyphi.conf import presets

        with config.override(**presets.iit3):
            snap = config.snapshot()
        assert config.formalism.iit.version != "IIT_3_0"
        with config.override(**snap.as_overrides()):
            assert config.formalism.iit.version == "IIT_3_0"
            assert (
                config.formalism.iit.mechanism_partition_scheme
                == snap.formalism.iit.mechanism_partition_scheme
            )
        assert config.formalism.iit.version != "IIT_3_0"


class TestPresetCompleteness:
    def test_iit4_presets_reset_actual_causation(self):
        from pyphi.conf import presets

        with (
            config.override(
                **{"actual_causation.mechanism_partition_scheme": "JOINT_BIPARTITION"}
            ),
            config.override(**presets.iit4_2026),
        ):
            assert config.formalism.actual_causation == ActualCausationConfig()
