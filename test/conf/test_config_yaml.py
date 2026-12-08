"""Tests for the layered (2.0) YAML loader and writer."""

from __future__ import annotations

import textwrap

import pytest

from pyphi.conf import config
from pyphi.conf._field_routing import ConfigurationError


class TestNestedYAMLLoader:
    def test_load_nested_overrides(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            formalism:
              iit:
                mechanism_phi_measure: EMD
            numerics:
              precision: 7
            infrastructure:
              validate_config: false
            """)
        )
        original_measure = config.formalism.iit.mechanism_phi_measure
        original_precision = config.numerics.precision
        try:
            config.load_yaml(str(path))
            assert config.formalism.iit.mechanism_phi_measure == "EMD"
            assert config.numerics.precision == 7
        finally:
            config.mechanism_phi_measure = original_measure
            config.precision = original_precision

    def test_load_actual_causation_subnamespace(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            formalism:
              actual_causation:
                alpha_measure: WPMI
            """)
        )
        original = config.formalism.actual_causation.alpha_measure
        try:
            config.load_yaml(str(path))
            assert config.formalism.actual_causation.alpha_measure == "WPMI"
        finally:
            config.alpha_measure = original

    def test_load_colliding_subnamespace_fields_route_by_nesting(self, tmp_path):
        # ``version`` and ``mechanism_partition_scheme`` exist in both the
        # iit and actual_causation sub-namespaces. A nested YAML must route
        # each to the sub-namespace it is nested under, not raise on the
        # ambiguous bare name.
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            formalism:
              iit:
                version: IIT_3_0
                mechanism_partition_scheme: JOINT_BIPARTITION
            infrastructure:
              validate_config: false
            """)
        )
        original = config.snapshot()
        try:
            config.load_yaml(str(path))
            assert config.formalism.iit.version == "IIT_3_0"
            assert config.formalism.iit.mechanism_partition_scheme == "JOINT_BIPARTITION"
            # The AC sub-namespace keeps its default version.
            assert config.formalism.actual_causation.version == "AC_2019"
        finally:
            config.install_snapshot(original)

    def test_old_flat_format_raises_with_rename_map(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            PRECISION: 13
            PARALLEL: false
            """)
        )
        with pytest.raises(ConfigurationError, match="rename map"):
            config.load_yaml(str(path))

    def test_a_version_only_file_says_how_to_select_a_version(self, tmp_path):
        path = tmp_path / "version_only.yml"
        path.write_text("formalism:\n  iit:\n    version: IIT_3_0\n")
        before = config.snapshot()
        with pytest.raises(ConfigurationError, match=r"pyphi_config_3\.0\.yml"):
            config.load_yaml(str(path))
        assert config.snapshot() == before

    def test_renamed_field_error_names_its_replacement(self, tmp_path):
        """A config written against an earlier name says what to change."""
        from pyphi.conf._field_routing import RENAMED_FIELDS

        for old, new in RENAMED_FIELDS.items():
            path = tmp_path / f"config_{old}.yml"
            path.write_text(f"infrastructure:\n  {old}: 1\n")
            with pytest.raises(ConfigurationError, match=f"It is now '{new[0]}'"):
                config.load_yaml(str(path))

    def test_every_renamed_field_points_at_a_real_one(self):
        """The rename map cannot outlive the fields it points to."""
        from pyphi.conf._field_routing import FIELD_TO_LAYER
        from pyphi.conf._field_routing import RENAMED_FIELDS

        for old, paths in RENAMED_FIELDS.items():
            for new in paths:
                assert new in config, f"{old!r} points at unknown option {new!r}"
            assert old not in FIELD_TO_LAYER, f"{old!r} is still a live field"

    def test_every_1x_option_in_the_migration_table_is_known(self):
        """Each 1.x option in the migration guide's table is a live option
        (spelled in uppercase), renamed, or removed, so its error names it."""
        from pyphi.conf._field_routing import former_option_location

        table = [
            "IIT_VERSION",
            "MEASURE",
            "REPERTOIRE_DISTANCE",
            "REPERTOIRE_DISTANCE_SPECIFICATION",
            "REPERTOIRE_DISTANCE_DIFFERENTIATION",
            "CES_DISTANCE",
            "ACTUAL_CAUSATION_MEASURE",
            "PARTITION_TYPE",
            "SYSTEM_PARTITION_TYPE",
            "SYSTEM_PARTITION_INCLUDE_COMPLETE",
            "SYSTEM_CUTS",
            "DISTINCTION_PHI_NORMALIZATION",
            "RELATION_COMPUTATION",
            "STATE_TIE_RESOLUTION",
            "MIP_TIE_RESOLUTION",
            "PURVIEW_TIE_RESOLUTION",
            "PICK_SMALLEST_PURVIEW",
            "ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS",
            "SHORTCIRCUIT_SIA",
            "SINGLE_MICRO_NODES_WITH_SELFLOOPS_HAVE_PHI",
            "PRECISION",
            "PARALLEL",
            "PARALLEL_WORKERS",
            "PARALLEL_BACKEND",
            "PARALLEL_COMPLEX_EVALUATION",
            "PARALLEL_PURVIEW_EVALUATION",
            "PARALLEL_MECHANISM_PARTITION_EVALUATION",
            "PARALLEL_RELATION_EVALUATION",
            "PARALLEL_CUT_EVALUATION",
            "PARALLEL_CONCEPT_EVALUATION",
            "MAXIMUM_CACHE_MEMORY_PERCENTAGE",
            "CACHE_REPERTOIRES",
            "CACHE_POTENTIAL_PURVIEWS",
            "CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA",
            "REDIS_CACHE",
            "REDIS_CONFIG",
            "RAY_CONFIG",
            "LOG_FILE",
            "LOG_FILE_LEVEL",
            "LOG_STDOUT_LEVEL",
            "PROGRESS_BARS",
            "WELCOME_OFF",
            "REPR_VERBOSITY",
            "PRINT_FRACTIONS",
            "LABEL_SEPARATOR",
            "VALIDATE_SUBSYSTEM_STATES",
            "VALIDATE_CONDITIONAL_INDEPENDENCE",
            "VALIDATE_JSON_VERSION",
        ]
        unknown = [name for name in table if former_option_location(name) is None]
        assert unknown == []

    def test_unknown_top_level_key_raises(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("nonexistent: 1\n")
        with pytest.raises(ConfigurationError, match="Unknown top-level YAML key"):
            config.load_yaml(str(path))


class TestNestedYAMLWriter:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "config.yml"
        config.to_yaml(str(path))
        # Read back and verify the structure has the three layer keys.
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)
        assert set(data) == {"formalism", "infrastructure", "numerics"}
        assert data["numerics"]["precision"] == config.numerics.precision
        assert (
            data["formalism"]["iit"]["mechanism_phi_measure"]
            == config.formalism.iit.mechanism_phi_measure
        )
        assert (
            data["formalism"]["actual_causation"]["alpha_measure"]
            == config.formalism.actual_causation.alpha_measure
        )


class TestImportTimeValidation:
    """The auto-loaded ``pyphi_config.yml`` gets the same eager constraint
    check as ``override``/``load_yaml`` (subprocess: import-time behavior)."""

    def _import_pyphi(self, cwd):
        import subprocess
        import sys

        return subprocess.run(
            [sys.executable, "-c", "import pyphi"],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=120,
            check=False,  # tests assert on returncode explicitly
        )

    def test_invalid_yaml_combo_fails_at_import(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(
            textwrap.dedent("""\
            ---
            formalism:
              iit:
                version: IIT_4_0_2023
                mechanism_phi_measure: EMD
            infrastructure:
              welcome_off: true
            """)
        )
        result = self._import_pyphi(tmp_path)
        assert result.returncode != 0
        assert "ConfigurationError" in result.stderr

    def test_a_version_alone_names_the_file_and_the_preset(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(
            "formalism:\n  iit:\n    version: IIT_3_0\n"
        )
        result = self._import_pyphi(tmp_path)
        assert result.returncode != 0
        assert str(tmp_path / "pyphi_config.yml") in result.stderr
        assert "pyphi_config_3.0.yml" in result.stderr

    def test_an_unknown_option_names_the_file(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(
            "formalism:\n  iit:\n    mechanism_phi_measur: EMD\n"
        )
        result = self._import_pyphi(tmp_path)
        assert result.returncode != 0
        assert str(tmp_path / "pyphi_config.yml") in result.stderr
        assert "Did you mean 'mechanism_phi_measure'?" in result.stderr

    def test_valid_yaml_imports_cleanly(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(
            textwrap.dedent("""\
            ---
            numerics:
              precision: 10
            infrastructure:
              welcome_off: true
            """)
        )
        result = self._import_pyphi(tmp_path)
        assert result.returncode == 0, result.stderr

    def test_validate_config_opt_out_respected(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(
            textwrap.dedent("""\
            ---
            formalism:
              iit:
                version: IIT_4_0_2023
                mechanism_phi_measure: EMD
            infrastructure:
              validate_config: false
              welcome_off: true
            """)
        )
        result = self._import_pyphi(tmp_path)
        assert result.returncode == 0, result.stderr


class TestSectionRouting:
    def test_misfiled_field_rejected(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            numerics:
              parallel: true
            """)
        )
        before = config.infrastructure.parallel
        with pytest.raises(ConfigurationError, match="belongs to"):
            config.load_yaml(str(path))
        assert config.infrastructure.parallel == before

    @pytest.mark.parametrize(
        "text",
        ["formalism:\n  iit: 5\n", "numerics: 3\n", "formalism: [1]\n"],
    )
    def test_a_section_that_is_not_a_mapping_is_rejected(self, tmp_path, text):
        path = tmp_path / "config.yml"
        path.write_text(text)
        with pytest.raises(ConfigurationError, match="must map option names"):
            config.load_yaml(str(path))

    def test_a_misspelt_nested_option_suggests_the_name(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("formalism:\n  iit:\n    mechanism_phi_measur: EMD\n")
        with pytest.raises(ConfigurationError, match="mechanism_phi_measure"):
            config.load_yaml(str(path))

    def test_stray_formalism_key_rejected(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(
            textwrap.dedent("""\
            ---
            formalism:
              parallel: true
            """)
        )
        with pytest.raises(ConfigurationError, match="unrecognized keys"):
            config.load_yaml(str(path))


class TestShippedConfigFiles:
    def test_iit3_reference_yaml_reproduces_preset(self):
        """The shipped ``pyphi_config_3.0.yml`` loads and mirrors the
        ``IIT_3_0`` preset exactly."""
        from pathlib import Path

        from pyphi.conf import presets

        path = Path(__file__).parents[2] / "pyphi_config_3.0.yml"
        before = config.snapshot()
        try:
            config.load_yaml(str(path))
            for key, want in presets.by_name["IIT_3_0"].items():
                assert getattr(config, key) == want, key
        finally:
            config.install_snapshot(before)


class TestEmptyLayerSections:
    def test_empty_layer_section_loads(self, tmp_path):
        """A layer key with nothing under it (YAML None) is an empty dict,
        not an AttributeError."""
        path = tmp_path / "config.yml"
        path.write_text("---\nnumerics:\nformalism:\n  iit:\ninfrastructure:\n")
        before = config.snapshot()
        try:
            config.load_yaml(str(path))  # must not raise
        finally:
            config.install_snapshot(before)

    def test_unknown_option_error_names_migration_guide(self):
        with pytest.raises(ConfigurationError, match="migration"):
            config.not_a_real_option = 1


class TestRenamedFieldHint:
    def test_unknown_field_matching_a_renamed_field_names_its_replacement(self):
        """The error for a renamed option names the replacement, consulting
        RENAMED_FIELDS rather than only pointing at the migration guide."""
        with pytest.raises(ConfigurationError, match="memory_ceiling_bytes"):
            config.maximum_cache_memory_bytes = 0


def _import_pyphi_in(directory):
    """Run ``import pyphi`` in a fresh interpreter whose working directory is
    ``directory``, with the welcome message and the agent note switched off."""
    import os
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "-c", "import pyphi"],
        capture_output=True,
        text=True,
        cwd=directory,
        env={**os.environ, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"},
        timeout=120,
        check=False,  # the tests assert on the return code
    )


NOTHING_TO_SET = [
    pytest.param("", id="empty"),
    pytest.param("\n   \n\n", id="whitespace"),
    pytest.param("# precision: 6\n", id="comment"),
    pytest.param("---\n", id="document-start"),
    pytest.param("---\n# nothing here\n...\n", id="empty-document"),
]


class TestAFileThatSetsNothing:
    """A config file with no content means that no option is overridden."""

    @pytest.mark.parametrize("text", NOTHING_TO_SET)
    def test_it_loads_and_changes_nothing(self, tmp_path, text):
        from pyphi.conf._io import load_yaml

        path = tmp_path / "config.yml"
        path.write_text(text)
        before = config.snapshot()
        config.load_yaml(path)
        assert config.snapshot() == before
        assert load_yaml(path) == {}

    @pytest.mark.parametrize("text", ["", "# precision: 6\n"], ids=["empty", "comment"])
    def test_pyphi_imports_with_it_in_the_working_directory(self, tmp_path, text):
        (tmp_path / "pyphi_config.yml").write_text(text)
        result = _import_pyphi_in(tmp_path)
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param(
                "formalism:\n  iit: {}\n  actual_causation: {}\n"
                "infrastructure: {}\nnumerics: {}\n",
                id="empty-sections",
            ),
            pytest.param("numerics:\n  precision: 13\n", id="default-value"),
        ],
    )
    def test_a_file_that_changes_no_option_is_not_checked(
        self, tmp_path, text, monkeypatch
    ):
        # Checking a configuration imports every module that holds a registry
        # of option values, so it is skipped when the file changed nothing.
        from pyphi.conf import constraints

        def fail(_config):
            raise AssertionError("the constraints were checked")

        path = tmp_path / "config.yml"
        path.write_text(text)
        before = config.snapshot()
        assert before.numerics.precision == 13
        monkeypatch.setattr(constraints, "check_config_constraints", fail)
        config.load_yaml(path)
        assert config.snapshot() == before

    def test_a_file_that_changes_an_option_is_checked(self, tmp_path, monkeypatch):
        from pyphi.conf import constraints

        calls = []
        check = constraints.check_config_constraints

        def record(checked):
            calls.append(checked)
            return check(checked)

        path = tmp_path / "config.yml"
        path.write_text("numerics:\n  precision: 6\n")
        monkeypatch.setattr(constraints, "check_config_constraints", record)
        with config.override():
            config.load_yaml(path)
            assert config.numerics.precision == 6
        assert len(calls) >= 1

    def test_a_file_that_sets_an_unregistered_name_is_rejected(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("formalism:\n  iit:\n    system_phi_measure: NOT_A_MEASURE\n")
        before = config.snapshot()
        with pytest.raises(ConfigurationError, match="NOT_A_MEASURE"):
            config.load_yaml(path)
        assert config.snapshot() == before


def _assert_load_fails(path, *fragments) -> str:
    """Assert that loading ``path`` raises a ``ConfigurationError`` whose
    message names the file and contains each of ``fragments``, and that the
    configuration is as it was. Returns the message."""
    before = config.snapshot()
    with pytest.raises(ConfigurationError) as raised:
        config.load_yaml(path)
    message = str(raised.value)
    assert str(path) in message
    assert "PosixPath" not in message
    for fragment in fragments:
        assert fragment in message
    assert config.snapshot() == before
    return message


class TestAFileThatCannotBeApplied:
    """Every way a config file can be wrong raises ``ConfigurationError``
    naming the file, and leaves the configuration unchanged."""

    @pytest.mark.parametrize(
        ("text", "position", "problem"),
        [
            ("formalism: [unclosed\n", "(line 2, column 1)", "flow sequence"),
            ("numerics:\n\tprecision: 6\n", "(line 2, column 1)", "'\\t'"),
            ("numerics:\n  precision: *missing\n", "(line 2, column 14)", "alias"),
            ("numerics:\n  precision: 6\n infrastructure:\n", "(line 3, column 2)", ""),
        ],
        ids=["unclosed-bracket", "tab-indent", "undefined-alias", "bad-indent"],
    )
    def test_a_yaml_syntax_error_names_the_line_and_column(
        self, tmp_path, text, position, problem
    ):
        path = tmp_path / "config.yml"
        path.write_text(text)
        _assert_load_fails(path, "is not valid YAML", position, problem)

    def test_a_character_yaml_forbids_is_a_syntax_error(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("numerics:\n  precision: \x01\n")
        message = _assert_load_fails(path, "is not valid YAML", "#x0001")
        assert "\n" not in message

    def test_a_file_that_is_not_text(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_bytes(b"\xff\xfe\x00n")
        _assert_load_fails(path, "is not UTF-8 text")

    @pytest.mark.parametrize(
        ("text", "option", "reason"),
        [
            ('numerics:\n  precision: "six"\n', "numerics.precision", "must be int"),
            (
                "infrastructure:\n  parallel_workers: many\n",
                "infrastructure.parallel_workers",
                "must be int",
            ),
            (
                "formalism:\n  iit:\n    shortcircuit_sia: maybe\n",
                "formalism.iit.shortcircuit_sia",
                "must be bool",
            ),
        ],
        ids=["precision", "parallel_workers", "shortcircuit_sia"],
    )
    def test_a_value_of_the_wrong_type_names_the_option(
        self, tmp_path, text, option, reason
    ):
        path = tmp_path / "config.yml"
        path.write_text(text)
        _assert_load_fails(path, f"sets {option} to an invalid value", reason)

    def test_a_valid_option_before_the_bad_one_is_not_applied(self, tmp_path):
        path = tmp_path / "config.yml"
        progress_bars = config.infrastructure.progress_bars
        path.write_text(
            f"infrastructure:\n  progress_bars: {str(not progress_bars).lower()}\n"
            'numerics:\n  precision: "six"\n'
        )
        _assert_load_fails(path, "numerics.precision")
        assert config.infrastructure.progress_bars is progress_bars

    @pytest.mark.parametrize(
        ("text", "parsed_type"),
        [
            ("- formalism\n- numerics\n", "list"),
            ("precision 6\n", "str"),
            ("6\n", "int"),
        ],
    )
    def test_a_file_that_is_not_a_mapping(self, tmp_path, text, parsed_type):
        path = tmp_path / "config.yml"
        path.write_text(text)
        _assert_load_fails(path, f"it parses to {parsed_type}")

    @pytest.mark.parametrize(
        ("text", "section"),
        [
            ("numerics:\n  1: 2\n", "'numerics'"),
            ("formalism:\n  iit:\n    null: 2\n", "'formalism.iit'"),
            ("formalism:\n  3: {}\n", "'formalism'"),
        ],
    )
    def test_an_option_name_that_is_not_a_string(self, tmp_path, text, section):
        path = tmp_path / "config.yml"
        path.write_text(text)
        _assert_load_fails(path, f"under {section}", "other than a string")

    def test_a_layer_name_that_is_not_a_string(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("1: 2\ntrue: 3\n")
        _assert_load_fails(path, "Unknown top-level YAML key(s)")

    def test_a_path_object_and_a_string_path_give_the_same_message(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text("formalism: [unclosed\n")
        assert _assert_load_fails(path) == _assert_load_fails(str(path))

    def test_a_missing_file_is_still_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            config.load_yaml(tmp_path / "absent.yml")

    @pytest.mark.parametrize(
        ("text", "fragments"),
        [
            ("formalism: [unclosed\n", ["is not valid YAML", "(line 2, column 1)"]),
            ('numerics:\n  precision: "six"\n', ["numerics.precision", "must be int"]),
            ("- formalism\n", ["it parses to list"]),
        ],
        ids=["syntax-error", "wrong-type", "not-a-mapping"],
    )
    def test_importing_pyphi_reports_it_as_a_configuration_error(
        self, tmp_path, text, fragments
    ):
        (tmp_path / "pyphi_config.yml").write_text(text)
        result = _import_pyphi_in(tmp_path)
        assert result.returncode != 0
        last_line = result.stderr.strip().splitlines()[-1]
        assert "ConfigurationError" in result.stderr
        assert str((tmp_path / "pyphi_config.yml").resolve()) in result.stderr
        for fragment in fragments:
            assert fragment in result.stderr
        # The error is the configuration error alone, not a chain that ends
        # in the parser's or the dataclass's own exception.
        assert "During handling of the above exception" not in result.stderr
        assert "yaml." not in last_line


class TestRemovedActualCausationOptions:
    """``background_scheme`` and ``alpha_aggregation`` are not options, and a
    file that still sets them under ``formalism.actual_causation`` loads."""

    LEGACY = textwrap.dedent("""\
        formalism:
          actual_causation:
            background_scheme: UNIFORM
            alpha_aggregation: SUBTRACTIVE
            alpha_measure: WPMI
        """)

    def test_a_file_that_sets_them_loads_and_applies_the_rest(self, tmp_path):
        path = tmp_path / "config.yml"
        path.write_text(self.LEGACY)
        before = config.snapshot()
        try:
            config.load_yaml(path)
            assert config.formalism.actual_causation.alpha_measure == "WPMI"
            assert config.snapshot() == before.__class__(
                formalism=before.formalism.__class__(
                    iit=before.formalism.iit,
                    actual_causation=before.formalism.actual_causation.__class__(
                        alpha_measure="WPMI"
                    ),
                ),
                infrastructure=before.infrastructure,
                numerics=before.numerics,
            )
        finally:
            config.install_snapshot(before)

    @pytest.mark.parametrize("value", ["UNIFORM", "ANYTHING", 3, [1, 2], None])
    def test_the_value_is_not_inspected(self, tmp_path, value):
        import yaml

        path = tmp_path / "config.yml"
        path.write_text(
            yaml.safe_dump(
                {
                    "formalism": {
                        "actual_causation": {
                            "background_scheme": value,
                            "alpha_aggregation": value,
                        }
                    }
                }
            )
        )
        before = config.snapshot()
        config.load_yaml(path)
        assert config.snapshot() == before

    def test_pyphi_imports_with_such_a_file_in_the_working_directory(self, tmp_path):
        (tmp_path / "pyphi_config.yml").write_text(self.LEGACY)
        result = _import_pyphi_in(tmp_path)
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "text",
        [
            "formalism:\n  iit:\n    background_scheme: UNIFORM\n",
            "infrastructure:\n  alpha_aggregation: SUBTRACTIVE\n",
        ],
    )
    def test_they_are_dropped_only_where_they_used_to_be(self, tmp_path, text):
        path = tmp_path / "config.yml"
        path.write_text(text)
        before = config.snapshot()
        with pytest.raises(ConfigurationError, match="removed it"):
            config.load_yaml(path)
        assert config.snapshot() == before

    def test_the_removed_names_are_registered_as_removed_and_are_not_fields(self):
        from dataclasses import fields

        from pyphi.conf import ActualCausationConfig
        from pyphi.conf._field_routing import FIELD_TO_LAYER
        from pyphi.conf._field_routing import REMOVED_FIELDS
        from pyphi.conf.formalism import REMOVED_ACTUAL_CAUSATION_FIELDS

        removed = set(REMOVED_ACTUAL_CAUSATION_FIELDS)
        assert removed == {"background_scheme", "alpha_aggregation"}
        assert removed <= set(REMOVED_FIELDS)
        assert not removed & {field.name for field in fields(ActualCausationConfig)}
        assert not removed & set(FIELD_TO_LAYER)

    def test_a_written_file_does_not_contain_them(self, tmp_path):
        import yaml

        path = tmp_path / "config.yml"
        config.to_yaml(path)
        written = yaml.safe_load(path.read_text())
        assert set(written["formalism"]["actual_causation"]) == {
            "version",
            "alpha_measure",
            "mechanism_partition_scheme",
            "partitioned_repertoire_scheme",
        }
        assert not [path for path in config if "background_scheme" in path]
        assert not [path for path in config if "alpha_aggregation" in path]
        before = config.snapshot()
        config.load_yaml(path)
        assert config.snapshot() == before

    def test_a_saved_configuration_that_names_them_is_rebuilt(self):
        from dataclasses import asdict

        from pyphi.conf import ConfigSnapshot

        snapshot = config.snapshot()
        data = asdict(snapshot)
        data["formalism"]["actual_causation"]["background_scheme"] = "UNIFORM"
        data["formalism"]["actual_causation"]["alpha_aggregation"] = "SUBTRACTIVE"
        assert ConfigSnapshot.from_builtins(data) == snapshot
