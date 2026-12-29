"""Configuration files in YAML."""

import os
import subprocess
import sys

import pytest

import pyphi
from pyphi.conf import _config
from pyphi.conf import config
from pyphi.exceptions import ConfigurationError


@pytest.fixture
def path(tmp_path):
    return tmp_path / "pyphi_config.yml"


def import_pyphi(folder):
    """Import PyPhi in a new process in a folder, and return what it printed."""
    return subprocess.run(
        [sys.executable, "-c", "import pyphi; print(pyphi.config)"],
        capture_output=True,
        text=True,
        cwd=folder,
        env={**os.environ, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"},
        timeout=120,
        check=False,
    )


def assert_refused(path, *fragments):
    before = config.snapshot()
    with pytest.raises(ConfigurationError) as raised:
        config.load_yaml(path)
    message = str(raised.value)
    assert message.startswith(f"Config file '{path}': ")
    for fragment in fragments:
        assert fragment in message
    assert config.snapshot() == before
    return message


def test_a_file_sets_the_options_that_it_has(path):
    path.write_text(
        "precision: 7\npurview_tie_resolution: [PHI, PURVIEW_SIZE]\n"
        "parallel_purview_evaluation:\n  chunksize: 3\n"
    )
    with config.override(repr_verbosity=0):
        config.load_yaml(path)
        assert config.precision == 7
        assert config.purview_tie_resolution == ("PHI", "PURVIEW_SIZE")
        assert config.parallel_purview_evaluation["chunksize"] == 3
        assert config.repr_verbosity == 0


def test_settings_print_as_the_file_that_sets_them(path):
    with config.override(pyphi.iit3, repr_verbosity=1):
        settings = config.snapshot()
        config.to_yaml(path)
        assert path.read_text() == f"{config!r}\n" == f"{settings!r}\n"
    with config.override():
        assert config.snapshot() != settings
        config.load_yaml(str(path))
        assert config.snapshot() == settings


def test_a_file_with_settings_is_replaced_in_one_step(path):
    """Another process that reads it at the same time never finds a part of it."""
    config.to_yaml(path)
    before = path.stat().st_ino
    config.to_yaml(path)
    assert path.stat().st_ino != before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize(
    "text", ["", "\n   \n\n", "# precision: 6\n", "---\n", "---\n# nothing\n...\n"]
)
def test_a_file_can_be_empty(path, text):
    path.write_text(text)
    before = config.snapshot()
    config.load_yaml(path)
    assert config.snapshot() == before


@pytest.mark.parametrize("text", ["", "precision: 6\n", "mip_search: EXACT\n"])
def test_a_file_that_changes_nothing_to_check_is_not_checked(path, text, monkeypatch):
    """The check would import much of PyPhi."""

    def fail(_):
        raise AssertionError("the settings were checked")

    path.write_text(text)
    monkeypatch.setattr(_config, "check_settings", fail)
    with config.override():
        config.load_yaml(path)


# ---- Files that are refused


@pytest.mark.parametrize(
    ("text", "position", "problem"),
    [
        ("precision: [unclosed\n", "(line 2, column 1)", "flow sequence"),
        (
            "parallel_purview_evaluation:\n\tchunksize: 6\n",
            "(line 2, column 1)",
            "'\\t'",
        ),
        ("precision: *missing\n", "(line 1, column 12)", "alias"),
        ("precision: 6\n parallel: true\n", "(line 2, column 10)", ""),
        ("precision: \x01\n", "", "#x0001"),
    ],
)
def test_a_syntax_error_has_its_position(path, text, position, problem):
    path.write_text(text)
    assert "\n" not in assert_refused(path, "it is not valid YAML", position, problem)


def test_a_file_that_is_not_text(path):
    path.write_bytes(b"\xff\xfe\x00n")
    assert_refused(path, "it is not UTF-8 text")


@pytest.mark.parametrize(
    ("text", "kind"),
    [("- precision\n", "list"), ("precision 6\n", "str"), ("6\n", "int")],
)
def test_a_file_that_does_not_map_options_to_values(path, text, kind):
    path.write_text(text)
    assert_refused(path, f"it parses to {kind}")


def test_a_file_that_is_missing(path):
    with pytest.raises(FileNotFoundError):
        config.load_yaml(path)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('precision: "six"', "precision must be int; got str"),
        ("parallel_workers: many", "parallel_workers must be int; got str"),
        ("system_phi_measure: NOTHING", "system_phi_measure='NOTHING' is not a regis"),
        ("mechanism_phi_measure: EMD", "is not compatible with iit_version"),
        ("iit_version: IIT_3_0", "For IIT_3_0, these lines are missing:"),
        ("iit_version: IIT_4_0", "For IIT_4_0_2023, these lines are missing:"),
        ("precison: 6", "Unknown option 'precison'. Did you mean precision?"),
        ("1: 2", "Unknown option 1."),
        ("cache_repertoires: true", "PyPhi 2.0 removed it: to keep no repertoires"),
    ],
)
def test_one_bad_line_makes_the_whole_file_fail(path, line, message):
    path.write_text(f"repr_verbosity: 0\n{line}\n")
    assert_refused(path, message)


@pytest.mark.parametrize("name", ["iit3", "iit4_2023"])
def test_the_message_lists_the_lines_that_a_version_needs(path, name):
    preset = getattr(pyphi, name)
    lines = f"iit_version: {preset['iit_version']}\nprecision: {preset['precision']}\n"
    path.write_text(lines)
    missing = assert_refused(path).partition(" are missing:\n")[2]
    assert "precision" not in missing
    path.write_text(f"{lines}{missing}\n")
    config.load_yaml(path)
    assert config.snapshot().as_dict().items() >= dict(preset).items()


def test_each_option_of_a_file_for_pyphi_1_gets_its_new_name(path):
    path.write_text(
        "PRECISION: 6\nPARALLEL_CUT_EVALUATION: false\nSYSTEM_CUTS: 3.0_STYLE\n"
    )
    assert_refused(
        path,
        "'PRECISION'. It is now precision.",
        "'PARALLEL_CUT_EVALUATION'. It is now parallel_system_partition_evaluation.",
        "'SYSTEM_CUTS'. PyPhi 2.0 removed it: the iit3 preset sets",
    )


def test_each_option_of_a_file_with_groups_gets_its_new_name(path):
    path.write_text("""\
formalism:
  iit:
    version: IIT_4_0_2023
    mechanism_partition_scheme: JOINT_PARTITION_ALL
  actual_causation:
    mechanism_partition_scheme: JOINT_BIPARTITION
infrastructure:
  parallel_purview_evaluation:
    chunksize: 3
numerics:
  precision: 6
""")
    message = assert_refused(path)
    assert message.partition(": ")[2].splitlines() == [
        "Unknown option 'formalism.iit.version'. It is now iit_version.",
        "Unknown option 'formalism.iit.mechanism_partition_scheme'. It is now "
        "mechanism_partition_scheme.",
        "Unknown option 'formalism.actual_causation.mechanism_partition_scheme'. It is "
        "now actual_causation_partition_scheme.",
        "Unknown option 'infrastructure.parallel_purview_evaluation'. It is now "
        "parallel_purview_evaluation.",
        "Unknown option 'numerics.precision'. It is now precision.",
    ]


@pytest.mark.parametrize("text", ["numerics:\n", "formalism:\n  iit: {}\n", "iit: 5\n"])
def test_a_group_without_options_is_refused_too(path, text):
    path.write_text(text)
    with pytest.raises(ConfigurationError, match="Options are no longer in groups"):
        config.load_yaml(path)


# ---- The file in the working directory


@pytest.mark.parametrize(
    "text",
    [
        "",
        "precision: 10\n",
        "validate_config: false\niit_version: IIT_4_0_2023\nces_measure: EMD\n",
    ],
)
def test_the_file_in_the_working_directory_is_applied_at_import(path, text):
    path.write_text(text)
    result = import_pyphi(path.parent)
    assert result.returncode == 0, result.stderr
    assert set(text.splitlines()) <= set(result.stdout.splitlines())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("precision: [unclosed\n", "it is not valid YAML (line 2, column 1)"),
        ('precision: "six"\n', "precision must be int"),
        ("iit_version: IIT_3_0\n", "mechanism_phi_measure: EMD"),
        ("numerics:\n  precision: 6\n", "'numerics.precision'. It is now precision."),
    ],
)
def test_a_file_that_is_refused_at_import(path, text, message):
    path.write_text(text)
    result = import_pyphi(path.parent)
    assert result.returncode != 0
    assert f"ConfigurationError: Config file '{path.resolve()}': " in result.stderr
    assert message in result.stderr
    # The error stands alone, without the one of the parser that it comes from.
    assert "During handling of the above exception" not in result.stderr
