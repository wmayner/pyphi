"""Agent detection and skill delivery for ``pyphi-mcp install``.

These exercise :mod:`pyphi.mcp.agents`, which does not import the optional
``mcp`` dependency, so they run on a base install.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pyphi.mcp import agents as mod
from pyphi.mcp.agents import execute as real_execute

# The fixtures protect the settings of the person who runs the tests. pytest can lose those
# of a ``conftest.py`` if it is given files of several folders in turn. If they are named
# here, the tests fail then.
pytestmark = pytest.mark.usefixtures("isolated_home", "no_agent_commands")


def error_of(step, **options):
    """Return the lines of the error that a step of the installation raises."""
    with pytest.raises(RuntimeError) as error:
        step(**options)
    return str(error.value).splitlines()


class TestResolve:
    def test_nobody_is_found_in_an_empty_home(self):
        assert mod.resolve([], []) == []

    def test_only_agents_with_a_directory_are_found(self, isolated_home):
        for probe in (".cursor", ".codex"):
            (isolated_home / probe).mkdir()
        (isolated_home / ".claude").write_text("not a directory")
        codex, cursor = mod.resolve([], [])
        assert (codex.name, codex.display) == ("codex", "Codex")
        assert codex.path == isolated_home / ".codex" / "skills"
        assert cursor.name == "cursor"

    def test_a_directory_moved_by_the_user_is_used(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
        (tmp_path / "codex").mkdir()
        assert [target.path for target in mod.resolve([], [])] == [
            tmp_path / "codex" / "skills"
        ]
        (claude,) = mod.resolve(["claude-code"], [])
        assert claude.path == tmp_path / "claude" / "skills"

    def test_only_what_the_user_named_is_used(self, isolated_home, tmp_path):
        (isolated_home / ".claude").mkdir()
        elsewhere = tmp_path / "somewhere" / "skills"
        codex, other = mod.resolve(["codex"], [elsewhere])
        assert codex.path == isolated_home / ".codex" / "skills"
        assert (other.name, other.path) == (str(elsewhere), elsewhere)


class TestDelivery:
    def test_writes_the_skill(self, tmp_path):
        mod.deliver(mod.Target("x", "X", tmp_path))
        assert (tmp_path / "pyphi" / "SKILL.md").is_file()

    def test_stamps_a_sentinel_holding_the_version(self, tmp_path):
        mod.deliver(mod.Target("x", "X", tmp_path))
        stamp = (tmp_path / "pyphi" / mod.SENTINEL).read_text().strip()
        assert stamp

    def test_fills_references_from_the_content_topics(self, tmp_path):
        from pyphi.mcp import content

        mod.deliver(mod.Target("x", "X", tmp_path))
        references = tmp_path / "pyphi" / "references"
        written = {
            path.stem: path.read_text(encoding="utf-8")
            for path in references.glob("*.md")
        }
        assert written == {topic: content.load(topic) for topic in content.topics()}

    def test_a_dropped_reference_does_not_survive_a_reinstall(self, tmp_path):
        target = mod.Target("x", "X", tmp_path)
        mod.deliver(target)
        stale = tmp_path / "pyphi" / "references" / "renamed-away.md"
        stale.write_text("from an older PyPhi")
        mod.deliver(target)
        assert not stale.exists()

    def test_delivering_twice_refreshes_rather_than_failing(self, tmp_path):
        target = mod.Target("x", "X", tmp_path)
        mod.deliver(target)
        (tmp_path / "pyphi" / "SKILL.md").write_text("stale")
        mod.deliver(target)
        assert (tmp_path / "pyphi" / "SKILL.md").read_text() != "stale"


class TestSkillsOfTheUser:
    """PyPhi changes and deletes only the skills that it wrote."""

    def _mine(self, tmp_path):
        mine = tmp_path / "mine"
        (mine / "references").mkdir(parents=True)
        (mine / "SKILL.md").write_text("mine", encoding="utf-8")
        (mine / "references" / "notes.md").write_text("notes", encoding="utf-8")
        return mine

    @pytest.mark.parametrize(
        ("linked", "marked"),
        [(False, False), (True, False), (True, True)],
        ids=["folder", "link", "link-to-a-marked-folder"],
    )
    def test_a_skill_that_pyphi_did_not_write_is_kept(
        self, isolated_home, linked, marked
    ):
        (isolated_home / ".claude" / "skills").mkdir(parents=True)
        destination = isolated_home / ".claude" / "skills" / "pyphi"
        mine = self._mine(isolated_home)
        if marked:
            # An earlier version of PyPhi wrote its files through the link.
            (mine / mod.SENTINEL).write_text("2.0.0rc4\n", encoding="utf-8")
        if linked:
            destination.symlink_to(mine, target_is_directory=True)
        else:
            mine.rename(destination)
        (isolated_home / ".codex").mkdir()

        lines = error_of(mod.install_step, skills=True, names=[], paths=[])

        assert any(str(destination) in line and "rename" in line for line in lines)
        assert (isolated_home / ".codex" / "skills" / "pyphi" / "SKILL.md").is_file()
        mod.remove_step(names=[], paths=[])
        assert destination.is_symlink() == linked
        assert (destination / "SKILL.md").read_text(encoding="utf-8") == "mine"
        assert (destination / "references" / "notes.md").is_file()


class TestRemoval:
    def test_removes_what_deliver_wrote(self, tmp_path):
        target = mod.Target("x", "X", tmp_path)
        mod.deliver(target)
        assert mod.remove(target) is True
        assert not (tmp_path / "pyphi").exists()

    def test_leaves_a_hand_written_skill_of_the_same_name(self, tmp_path):
        mine = tmp_path / "pyphi"
        mine.mkdir(parents=True)
        (mine / "SKILL.md").write_text("mine")
        assert mod.remove(mod.Target("x", "X", tmp_path)) is False
        assert (mine / "SKILL.md").read_text() == "mine"

    def test_is_safe_where_nothing_was_installed(self, tmp_path):
        assert mod.remove(mod.Target("x", "X", tmp_path / "absent")) is False

    def test_leaves_unrelated_skills_alone(self, tmp_path):
        other = tmp_path / "other"
        other.mkdir(parents=True)
        (other / "SKILL.md").write_text("other")
        mod.deliver(mod.Target("x", "X", tmp_path))
        mod.remove(mod.Target("x", "X", tmp_path))
        assert (other / "SKILL.md").read_text() == "other"


class TestFlow:
    def _home(self, isolated_home):
        (isolated_home / ".claude").mkdir()
        return isolated_home

    def test_no_agents_means_no_question_and_no_writes(self, isolated_home):
        assert mod.install_step(skills=None, names=[], paths=[]) == []
        (line,) = error_of(mod.install_step, skills=True, names=[], paths=[])
        assert "did not install the pyphi skill" in line
        assert list(isolated_home.iterdir()) == []

    def test_declining_writes_nothing(self, isolated_home):
        home = self._home(isolated_home)
        assert mod.install_step(skills=False, names=[], paths=[]) == []
        assert not (home / ".claude" / "skills").exists()

    def test_accepting_writes_without_prompting(self, isolated_home, monkeypatch):
        home = self._home(isolated_home)
        monkeypatch.setattr(mod, "confirm", lambda _question: pytest.fail("prompted"))
        actions = mod.install_step(skills=True, names=[], paths=[])
        assert (home / ".claude" / "skills" / "pyphi" / "SKILL.md").is_file()
        assert any("Claude Code" in line or "skills" in line for line in actions)

    def test_non_interactive_skips_and_says_how_to_do_it_later(
        self, isolated_home, monkeypatch
    ):
        home = self._home(isolated_home)
        monkeypatch.setattr(mod, "interactive", lambda: False)
        (action,) = mod.install_step(skills=None, names=[], paths=[])
        assert "--skills" in action
        assert not (home / ".claude" / "skills").exists()

    def test_interactive_yes_installs(self, isolated_home, monkeypatch):
        home = self._home(isolated_home)
        monkeypatch.setattr(mod, "interactive", lambda: True)
        monkeypatch.setattr(mod, "confirm", lambda _question: True)
        mod.install_step(skills=None, names=[], paths=[])
        assert (home / ".claude" / "skills" / "pyphi" / "SKILL.md").is_file()

    def test_interactive_no_writes_nothing(self, isolated_home, monkeypatch):
        self._home(isolated_home)
        monkeypatch.setattr(mod, "interactive", lambda: True)
        monkeypatch.setattr(mod, "confirm", lambda _question: False)
        assert mod.install_step(skills=None, names=[], paths=[]) == []

    def test_the_prompt_names_every_detected_agent(self, isolated_home, monkeypatch):
        home = isolated_home
        (home / ".claude").mkdir()
        (home / ".codex").mkdir()
        monkeypatch.setattr(mod, "interactive", lambda: True)
        asked = []
        monkeypatch.setattr(mod, "confirm", asked.append)
        mod.install_step(skills=None, names=[], paths=[])
        assert "Claude Code, Codex" in asked[0]

    def test_one_failing_agent_does_not_stop_the_others(
        self, isolated_home, monkeypatch
    ):
        home = isolated_home
        (home / ".claude").mkdir()
        (home / ".codex").mkdir()
        real = mod.deliver

        def failing(target):
            if target.name == "claude-code":
                raise OSError("permission denied")
            real(target)

        monkeypatch.setattr(mod, "deliver", failing)
        lines = error_of(mod.install_step, skills=True, names=[], paths=[])
        assert (home / ".codex" / "skills" / "pyphi").is_dir()
        assert ["could not" in line for line in lines] == [True, False]

    def test_the_report_gives_full_paths(self, isolated_home):
        home = self._home(isolated_home)
        actions = mod.install_step(skills=True, names=[], paths=[])
        assert str(home / ".claude" / "skills") in "\n".join(actions)

    def test_removal_reports_what_it_removed(self, isolated_home):
        self._home(isolated_home)
        mod.install_step(skills=True, names=[], paths=[])
        actions = mod.remove_step(names=[], paths=[])
        assert any("pyphi" in line for line in actions)

    def test_describe_writes_nothing(self, isolated_home):
        home = self._home(isolated_home)
        lines = mod.describe(names=[], paths=[])
        assert not (home / ".claude" / "skills").exists()
        assert any("pyphi" in line for line in lines)


class TestCursorDeduplication:
    def test_cursor_is_skipped_when_it_already_reads_another_target(self, isolated_home):
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        actions = mod.install_step(skills=True, names=[], paths=[])
        assert (isolated_home / ".claude" / "skills" / "pyphi" / "SKILL.md").is_file()
        assert not (isolated_home / ".cursor" / "skills" / "pyphi").exists()
        assert any("Cursor" in line for line in actions)

    def test_an_old_cursor_copy_is_removed(self, isolated_home):
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        mod.deliver(mod.Target("cursor", "Cursor", isolated_home / ".cursor" / "skills"))
        mod.install_step(skills=True, names=[], paths=[])
        assert not (isolated_home / ".cursor" / "skills" / "pyphi").exists()

    def test_cursor_alone_gets_the_skill(self, isolated_home):
        (isolated_home / ".cursor").mkdir()
        mod.install_step(skills=True, names=[], paths=[])
        assert (isolated_home / ".cursor" / "skills" / "pyphi" / "SKILL.md").is_file()

    def test_naming_cursor_explicitly_writes_there(self, isolated_home):
        (isolated_home / ".claude").mkdir()
        mod.install_step(skills=True, names=["claude-code", "cursor"], paths=[])
        assert (isolated_home / ".cursor" / "skills" / "pyphi" / "SKILL.md").is_file()

    def test_an_old_cursor_copy_survives_when_no_other_write_succeeded(
        self, isolated_home, monkeypatch
    ):
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        cursor = isolated_home / ".cursor" / "skills"
        mod.deliver(mod.Target("cursor", "Cursor", cursor))

        def failing(target):
            raise OSError("read-only")

        monkeypatch.setattr(mod, "deliver", failing)
        error_of(mod.install_step, skills=True, names=[], paths=[])
        assert (cursor / "pyphi" / "SKILL.md").is_file()

    def test_an_old_cursor_copy_survives_a_write_cursor_cannot_read(
        self, isolated_home, monkeypatch
    ):
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        cursor = isolated_home / ".cursor" / "skills"
        mod.deliver(mod.Target("cursor", "Cursor", cursor))
        deliver = mod.deliver

        def failing_for_claude(target):
            if target.name == "claude-code":
                raise OSError("read-only")
            deliver(target)

        monkeypatch.setattr(mod, "deliver", failing_for_claude)
        error_of(
            mod.install_step,
            skills=True,
            names=["claude-code"],
            paths=[isolated_home / "elsewhere"],
        )
        assert (isolated_home / "elsewhere" / "pyphi" / "SKILL.md").is_file()
        assert (cursor / "pyphi" / "SKILL.md").is_file()

    def test_naming_only_claude_code_removes_an_old_cursor_copy(self, isolated_home):
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        cursor = isolated_home / ".cursor" / "skills"
        mod.deliver(mod.Target("cursor", "Cursor", cursor))
        mod.install_step(skills=True, names=["claude-code"], paths=[])
        assert not (cursor / "pyphi").exists()

    def test_describe_matches_what_install_writes(self, isolated_home):
        for probe in (".codex", ".cursor"):
            (isolated_home / probe).mkdir()
        lines = mod.describe(names=[], paths=[])
        cursor = str(isolated_home / ".cursor" / "skills") + ":"
        assert not any(line.startswith(cursor) for line in lines)


class TestExecute:
    def test_a_missing_program_is_named(self, monkeypatch):
        monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
        with pytest.raises(FileNotFoundError, match="`claude` is not on PATH"):
            real_execute(("claude", "plugin", "list"))

    def test_a_failing_command_is_reported_with_its_status(self):
        script = "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)"
        with pytest.raises(RuntimeError, match=r"status 3: boom$"):
            real_execute((sys.executable, "-I", "-c", script))

    def test_a_command_runs_in_the_directory_and_returns_its_output(self, tmp_path):
        script = "import os\nprint(os.getcwd())"
        shown = real_execute((sys.executable, "-I", "-c", script), tmp_path)
        assert Path(shown.strip()).samefile(tmp_path)

    def test_a_command_cannot_wait_on_hidden_input(self):
        script = "import sys\nprint(repr(sys.stdin.read()))"
        assert real_execute((sys.executable, "-I", "-c", script)).strip() == "''"

    def test_a_hung_command_times_out(self, monkeypatch):
        monkeypatch.setattr(mod, "COMMAND_TIMEOUT", 0.1)
        script = "import time\ntime.sleep(60)"
        with pytest.raises(RuntimeError, match=r"timed out after 0\.1 s"):
            real_execute((sys.executable, "-I", "-c", script))


class TestPluginStep:
    def _home(self, isolated_home, *probes):
        for probe in probes:
            (isolated_home / probe).mkdir()
        return isolated_home

    def _record(self, monkeypatch, fail_on=None, error=RuntimeError):
        ran = []

        def execute(command):
            ran.append(command)
            if command == fail_on:
                raise error("exited with status 1")

        monkeypatch.setattr(mod, "execute", execute)
        return ran

    def test_the_guard_refuses_real_commands(self):
        with pytest.raises(pytest.fail.Exception):
            mod.execute(("claude", "plugin", "list"))

    def test_no_agents_means_nothing(self, monkeypatch):
        ran = self._record(monkeypatch)
        assert mod.plugin_step(plugin=None, names=[], paths=[]) == []
        (line,) = error_of(mod.plugin_step, plugin=True, names=[], paths=[])
        assert "did not install the IIT Expert plugin" in line
        assert ran == []

    def test_declining_runs_nothing(self, isolated_home, monkeypatch):
        ran = self._record(monkeypatch)
        self._home(isolated_home, ".claude")
        assert mod.plugin_step(plugin=False, names=[], paths=[]) == []
        assert ran == []

    def test_non_interactive_prints_how_instead_of_running(
        self, isolated_home, monkeypatch
    ):
        ran = self._record(monkeypatch)
        monkeypatch.setattr(mod, "interactive", lambda: False)
        self._home(isolated_home, ".claude")
        (line,) = mod.plugin_step(plugin=None, names=[], paths=[])
        assert "--iit-expert" in line
        assert mod.INSTALL_PAGE in line
        assert ran == []

    def test_the_prompt_names_every_detected_agent(self, isolated_home, monkeypatch):
        self._record(monkeypatch)
        monkeypatch.setattr(mod, "interactive", lambda: True)
        asked = []
        monkeypatch.setattr(
            mod, "confirm", lambda question: asked.append(question) or False
        )
        self._home(isolated_home, ".claude", ".codex")
        mod.plugin_step(plugin=None, names=[], paths=[])
        assert "IIT Expert" in asked[0]
        assert "Claude Code, Codex" in asked[0]

    def test_accepting_runs_each_agents_commands_in_order(
        self, isolated_home, monkeypatch
    ):
        ran = self._record(monkeypatch)
        self._home(isolated_home, ".claude", ".codex")
        actions = mod.plugin_step(plugin=True, names=[], paths=[])
        assert ran == [
            *mod.PLUGIN_COMMANDS["claude-code"],
            *mod.PLUGIN_COMMANDS["codex"],
        ]
        assert ran[0] == (
            "claude",
            "plugin",
            "marketplace",
            "add",
            mod.PLUGIN_REPOSITORY,
        )
        assert sum("installed the IIT Expert plugin" in line for line in actions) == 2

    @pytest.mark.parametrize("error", [RuntimeError, FileNotFoundError])
    def test_a_failure_stops_that_agent_and_prints_its_commands(
        self, isolated_home, monkeypatch, error
    ):
        first = mod.PLUGIN_COMMANDS["claude-code"][0]
        ran = self._record(monkeypatch, fail_on=first, error=error)
        self._home(isolated_home, ".claude", ".codex")
        lines = error_of(mod.plugin_step, plugin=True, names=[], paths=[])
        assert mod.PLUGIN_COMMANDS["claude-code"][1] not in ran
        assert mod.PLUGIN_COMMANDS["codex"][1] in ran
        failure = next(line for line in lines if "could not" in line)
        assert "claude plugin install iit-expert@iit-expert" in failure

    def test_cursor_gets_instructions_not_commands(self, isolated_home, monkeypatch):
        ran = self._record(monkeypatch)
        self._home(isolated_home, ".cursor")
        (line,) = mod.plugin_step(plugin=True, names=[], paths=[])
        assert "From GitHub Repository" in line
        assert mod.PLUGIN_REPOSITORY in line
        assert ran == []

    def test_an_explicit_skills_directory_is_not_an_agent(
        self, isolated_home, monkeypatch
    ):
        ran = self._record(monkeypatch)
        result = mod.plugin_step(plugin=None, names=[], paths=[isolated_home])
        assert result == []
        assert ran == []

    def test_a_progress_line_is_printed_before_the_commands_run(
        self, isolated_home, monkeypatch, capsys
    ):
        seen = []

        def execute(command):
            seen.append(capsys.readouterr().out)

        monkeypatch.setattr(mod, "execute", execute)
        self._home(isolated_home, ".claude")
        mod.plugin_step(plugin=True, names=[], paths=[])
        assert "installing the IIT Expert plugin in Claude Code" in seen[0]

    def test_reported_lines_print_under_any_console_encoding(
        self, isolated_home, monkeypatch, capsys
    ):
        # A redirected stdout on Windows uses the locale code page, which
        # cannot encode an arrow or an ellipsis character.
        for probe in (".claude", ".cursor"):
            (isolated_home / probe).mkdir()
        monkeypatch.setattr(mod, "execute", lambda _command: None)
        lines = mod.plugin_step(plugin=True, names=[], paths=[])
        assert (capsys.readouterr().out + "".join(lines)).isascii()

    def test_cursor_alone_is_not_asked_about(self, isolated_home, monkeypatch):
        ran = self._record(monkeypatch)
        monkeypatch.setattr(mod, "interactive", lambda: True)
        monkeypatch.setattr(mod, "confirm", lambda _q: pytest.fail("prompted"))
        self._home(isolated_home, ".cursor")
        (line,) = mod.plugin_step(plugin=None, names=[], paths=[])
        assert "From GitHub Repository" in line
        assert ran == []

    def test_cursor_alone_gets_its_steps_without_a_terminal(
        self, isolated_home, monkeypatch
    ):
        self._record(monkeypatch)
        monkeypatch.setattr(mod, "interactive", lambda: False)
        self._home(isolated_home, ".cursor")
        (line,) = mod.plugin_step(plugin=None, names=[], paths=[])
        assert "From GitHub Repository" in line

    def test_the_prompt_names_only_agents_it_can_install_into(
        self, isolated_home, monkeypatch
    ):
        self._record(monkeypatch)
        monkeypatch.setattr(mod, "interactive", lambda: True)
        asked = []
        monkeypatch.setattr(
            mod, "confirm", lambda question: asked.append(question) or True
        )
        self._home(isolated_home, ".claude", ".cursor")
        actions = mod.plugin_step(plugin=None, names=[], paths=[])
        assert "Claude Code" in asked[0]
        assert "Cursor" not in asked[0]
        assert any("From GitHub Repository" in line for line in actions)

    def test_describe_lists_the_commands_and_runs_nothing(
        self, isolated_home, monkeypatch
    ):
        ran = self._record(monkeypatch)
        self._home(isolated_home, ".codex")
        text = "\n".join(mod.describe_plugin(names=[], paths=[]))
        assert "codex plugin add iit-expert@iit-expert" in text
        assert ran == []

    def test_uninstall_says_how_to_remove_an_installed_plugin(self, isolated_home):
        home = self._home(isolated_home, ".claude", ".codex")
        registry = home / ".claude" / "plugins" / "installed_plugins.json"
        registry.parent.mkdir()
        registry.write_text(
            json.dumps({"version": 2, "plugins": {mod.PLUGIN: []}}), encoding="utf-8"
        )
        (home / ".codex" / "config.toml").write_text(
            f'[plugins."{mod.PLUGIN}"]\nenabled = true\n', encoding="utf-8"
        )
        lines = mod.plugin_removal_hint(names=[], paths=[])
        assert any("claude plugin uninstall iit-expert@iit-expert" in x for x in lines)
        assert any("codex plugin remove iit-expert@iit-expert" in x for x in lines)

    def test_uninstall_is_silent_about_a_plugin_that_is_not_installed(
        self, isolated_home
    ):
        self._home(isolated_home, ".claude", ".codex")
        assert mod.plugin_removal_hint(names=[], paths=[]) == []


class TestConfirm:
    @pytest.mark.parametrize("answer", ["", "y", "Y", "yes", " YES "])
    def test_accepting_answers(self, answer, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _prompt: answer)
        assert mod.confirm("Install?")

    @pytest.mark.parametrize("answer", ["n", "no", "nope"])
    def test_declining_answers(self, answer, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _prompt: answer)
        assert not mod.confirm("Install?")

    def test_end_of_input_declines(self, monkeypatch):
        def raise_eof(_prompt):
            raise EOFError

        monkeypatch.setattr("builtins.input", raise_eof)
        assert not mod.confirm("Install?")


class TestInteractive:
    def test_ci_disables_interaction_even_on_a_terminal(self, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        monkeypatch.delenv("CI", raising=False)
        assert mod.interactive()
        monkeypatch.setenv("CI", "true")
        assert not mod.interactive()


class TestShippedSkills:
    def _front_matter(self, name):
        from importlib import resources

        text = (resources.files("pyphi.mcp") / "skills" / name / "SKILL.md").read_text(
            encoding="utf-8"
        )
        assert text.startswith("---\n")
        return text.split("---\n", 2)[1], text

    def test_the_skill_has_its_name_and_a_description(self):
        front, _ = self._front_matter(mod.SKILL)
        assert "name: pyphi\n" in front
        assert "description:" in front

    def test_the_library_skill_warns_about_the_swapped_names(self):
        _, text = self._front_matter("pyphi")
        assert "CauseEffectStructure" in text
        assert "Distinctions" in text

    def test_the_library_skill_points_to_iit_expert_for_the_theory(self):
        _, text = self._front_matter("pyphi")
        assert "`iit-expert`" in text
        assert "`iit` skill" not in text

    def test_the_primer_names_the_iit_expert_connector(self):
        from pyphi.mcp import content

        assert "`mcp.learniit.org`" in content.load("primer")

    def test_referenced_topics_named_in_the_body_exist(self):
        from pyphi.mcp import content

        _, text = self._front_matter("pyphi")
        for topic in ("migration", "building-systems", "reproducible-work"):
            assert f"references/{topic}.md" in text
            assert topic in content.topics()


@pytest.mark.slow
def test_the_skills_reach_a_built_wheel(tmp_path):
    """A wheel built from this tree carries the skill files.

    Guards the Hatchling configuration: ``pyphi/mcp/skills/**`` ships only
    because non-Python files under a packaged directory are included by
    default, which a future build change could silently undo.
    """
    import zipfile

    result = subprocess.run(
        ["uv", "build", "--wheel", "-o", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (wheel,) = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        shipped = archive.namelist()
    assert "pyphi/mcp/skills/pyphi/SKILL.md" in shipped
