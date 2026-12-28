"""``pyphi-mcp install`` and ``uninstall``.

These exercise :mod:`pyphi.mcp.install`, which does not import the optional
``mcp`` dependency, so they run on a base install.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from pyphi.mcp import install as mod


def _install(tmp_path, **kwargs):
    return mod.install(tmp_path, **kwargs)


class TestRegistration:
    def test_default_launches_the_environment_that_installed_it(self):
        assert mod.registration() == {
            "command": sys.executable,
            "args": ["-m", "pyphi.mcp"],
        }

    def test_a_temporary_environment_is_refused(self, monkeypatch, tmp_path):
        # The name uv gives an environment built for one `uv run --with` or
        # `uvx` invocation, which it later discards.
        monkeypatch.setattr(sys, "prefix", str(tmp_path / ".tmpAbC123"))
        with pytest.raises(RuntimeError, match="temporary environment"):
            mod.registration()

    def test_a_temporary_environment_still_allows_a_specification(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(sys, "prefix", str(tmp_path / ".tmpAbC123"))
        assert mod.registration("pyphi[mcp]")["command"] == "uvx"

    def test_a_specification_launches_through_uvx(self):
        assert mod.registration("pyphi[mcp]") == {
            "command": "uvx",
            "args": ["--from", "pyphi[mcp]", "pyphi-mcp"],
        }

    def test_written_into_an_empty_directory(self, tmp_path):
        _install(tmp_path)
        config = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
        assert config["mcpServers"]["pyphi"] == mod.registration()

    def test_merged_without_disturbing_other_servers(self, tmp_path):
        path = tmp_path / ".mcp.json"
        path.write_text(
            json.dumps({"mcpServers": {"other": {"command": "foo"}}, "keep": 1}),
            encoding="utf-8",
        )
        _install(tmp_path)
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config["mcpServers"]["other"] == {"command": "foo"}
        assert config["keep"] == 1
        assert "pyphi" in config["mcpServers"]

    def test_identical_entry_is_not_rewritten(self, tmp_path):
        _install(tmp_path)
        assert not mod.write_registration(tmp_path / ".mcp.json", mod.registration())

    def test_conflicting_entry_is_refused_without_force(self, tmp_path):
        _install(tmp_path)
        with pytest.raises(FileExistsError, match="--force"):
            _install(tmp_path, spec="something-else")

    def test_force_replaces_a_conflicting_entry(self, tmp_path):
        _install(tmp_path)
        _install(tmp_path, spec="something-else", force=True)
        config = json.loads((tmp_path / ".mcp.json").read_text(encoding="utf-8"))
        assert config["mcpServers"]["pyphi"]["args"][1] == "something-else"

    def test_user_scope_and_desktop_resolve_outside_the_project(self, tmp_path):
        project = mod.config_path(tmp_path, "project", "claude-code")
        user = mod.config_path(tmp_path, "user", "claude-code")
        desktop = mod.config_path(tmp_path, "project", "claude-desktop")
        assert project == tmp_path / ".mcp.json"
        assert user.name == ".claude.json" and tmp_path not in user.parents
        assert desktop.name == "claude_desktop_config.json"

    def test_user_scope_follows_a_moved_directory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "moved"))
        path = mod.config_path(tmp_path, "user", "claude-code")
        assert path == tmp_path / "moved" / ".claude.json"

    def test_unknown_scope_or_client_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="scope"):
            mod.config_path(tmp_path, "global", "claude-code")
        with pytest.raises(ValueError, match="client"):
            mod.config_path(tmp_path, "project", "emacs")


class TestInstructionBlock:
    def test_written_where_the_file_is_absent(self, tmp_path):
        _install(tmp_path)
        text = (tmp_path / mod.INSTRUCTIONS_FILE).read_text(encoding="utf-8")
        assert mod.BLOCK_BEGIN in text and mod.BLOCK_END in text
        assert "φₛ and Φ are different quantities" in text

    @pytest.mark.parametrize("existing", ["", "\n\n", "# Mine\n\nBuild with make.\n"])
    def test_appended_without_losing_what_was_there(self, tmp_path, existing):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        path.write_text(existing, encoding="utf-8")
        _install(tmp_path)
        text = path.read_text(encoding="utf-8")
        assert mod.BLOCK_BEGIN in text
        if existing.strip():
            assert "Build with make." in text

    def test_reinstalling_replaces_the_block_and_preserves_the_rest(self, tmp_path):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        _install(tmp_path)
        original = path.read_text(encoding="utf-8")
        path.write_text(f"before\n\n{original}\nafter\n", encoding="utf-8")
        _install(tmp_path)
        text = path.read_text(encoding="utf-8")
        assert text.count(mod.BLOCK_BEGIN) == 1
        assert text.startswith("before")
        assert text.rstrip().endswith("after")


class TestClaudeImport:
    """Claude Code reads CLAUDE.md and not AGENTS.md, so the block is bridged.

    See https://code.claude.com/docs/en/memory.
    """

    def test_import_written_where_claude_md_is_absent(self, tmp_path):
        _install(tmp_path)
        # The import, and under it the marker that says the installer wrote it.
        assert (tmp_path / mod.CLAUDE_FILE).read_text(encoding="utf-8") == (
            f"{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n"
        )

    def test_import_prepended_to_an_existing_file(self, tmp_path):
        path = tmp_path / mod.CLAUDE_FILE
        path.write_text("## Mine\n\nUse plan mode.\n", encoding="utf-8")
        _install(tmp_path)
        text = path.read_text(encoding="utf-8")
        assert text.startswith(mod.CLAUDE_IMPORT)
        assert "Use plan mode." in text

    def test_import_not_duplicated(self, tmp_path):
        _install(tmp_path)
        _install(tmp_path)
        text = (tmp_path / mod.CLAUDE_FILE).read_text(encoding="utf-8")
        assert text.count(mod.CLAUDE_IMPORT) == 1

    def test_a_symlink_is_left_alone(self, tmp_path):
        (tmp_path / mod.INSTRUCTIONS_FILE).write_text("# Mine\n", encoding="utf-8")
        (tmp_path / mod.CLAUDE_FILE).symlink_to(mod.INSTRUCTIONS_FILE)
        _install(tmp_path)
        claude = tmp_path / mod.CLAUDE_FILE
        assert claude.is_symlink()
        # The block reaches Claude Code through the link, so no import is added.
        assert mod.CLAUDE_IMPORT not in claude.read_text(encoding="utf-8")


class TestUninstall:
    def test_removes_everything_install_created(self, tmp_path):
        _install(tmp_path)
        mod.uninstall(tmp_path)
        assert not (tmp_path / ".mcp.json").exists()
        assert not (tmp_path / mod.INSTRUCTIONS_FILE).exists()
        assert not (tmp_path / mod.CLAUDE_FILE).exists()

    @pytest.mark.parametrize(
        "mine",
        [
            b"# Mine\n\nBuild with make.\n",
            b"# Mine\r\n\r\nBuild with make.\r\n",
            b"\n    An indented first line.\n\n\n",
        ],
        ids=["plain", "windows-line-endings", "blank-lines"],
    )
    def test_leaves_surrounding_content_byte_identical(self, tmp_path, mine):
        files = [tmp_path / mod.INSTRUCTIONS_FILE, tmp_path / mod.CLAUDE_FILE]
        for path in files:
            path.write_bytes(mine)
        _install(tmp_path)
        for path in files:
            assert mine in path.read_bytes() != mine
        mod.uninstall(tmp_path)
        assert [path.read_bytes() for path in files] == [mine, mine]

    def test_leaves_other_servers_registered(self, tmp_path):
        path = tmp_path / ".mcp.json"
        path.write_text(
            json.dumps({"mcpServers": {"other": {"command": "foo"}}}), encoding="utf-8"
        )
        _install(tmp_path)
        mod.uninstall(tmp_path)
        assert json.loads(path.read_text(encoding="utf-8"))["mcpServers"] == {
            "other": {"command": "foo"}
        }

    def test_is_safe_to_run_when_nothing_is_installed(self, tmp_path, capsys):
        assert mod.uninstall(tmp_path) == []
        args = mod.build_parser().parse_args(["uninstall", "--directory", str(tmp_path)])
        assert mod.run(args) == 0
        assert "nothing to remove" in capsys.readouterr().out


class TestCommandLine:
    def test_print_writes_nothing(self, tmp_path, capsys):
        args = mod.build_parser().parse_args(
            ["install", "--print", "--directory", str(tmp_path)]
        )
        assert mod.run(args) == 0
        assert list(tmp_path.iterdir()) == []
        assert mod.BLOCK_BEGIN in capsys.readouterr().out

    def test_conflict_exits_nonzero(self, tmp_path, capsys):
        parser = mod.build_parser()
        mod.run(parser.parse_args(["install", "--directory", str(tmp_path)]))
        conflicting = parser.parse_args(
            ["install", "--directory", str(tmp_path), "--from", "other"]
        )
        assert mod.run(conflicting) == 1
        assert "--force" in capsys.readouterr().out

    def test_no_subcommand_means_run_the_server(self):
        assert mod.build_parser().parse_args([]).command is None

    def test_scope_defaults_to_project(self):
        args = mod.build_parser().parse_args(["install"])
        assert args.scope == "project"

    def test_skills_defaults_to_asking(self):
        assert mod.build_parser().parse_args(["install"]).skills is None

    def test_no_skills_is_false(self):
        assert mod.build_parser().parse_args(["install", "--no-skills"]).skills is False

    def test_skills_is_true(self):
        assert mod.build_parser().parse_args(["install", "--skills"]).skills is True

    def test_iit_expert_defaults_to_asking(self):
        assert mod.build_parser().parse_args(["install"]).iit_expert is None

    def test_no_iit_expert_is_false(self):
        args = mod.build_parser().parse_args(["install", "--no-iit-expert"])
        assert args.iit_expert is False

    def test_iit_expert_is_true(self):
        args = mod.build_parser().parse_args(["install", "--iit-expert"])
        assert args.iit_expert is True

    def test_print_shows_the_plugin_commands(self, tmp_path, capsys, isolated_home):
        (isolated_home / ".codex").mkdir()
        args = mod.build_parser().parse_args(
            ["install", "--print", "--directory", str(tmp_path)]
        )
        assert mod.run(args) == 0
        assert "codex plugin add iit-expert@iit-expert" in capsys.readouterr().out

    def test_agents_are_repeatable(self):
        args = mod.build_parser().parse_args(
            ["install", "--agent", "codex", "--agent", "cursor"]
        )
        assert args.agent == ["codex", "cursor"]

    def test_uninstall_takes_agent_flags(self):
        args = mod.build_parser().parse_args(["uninstall", "--agent", "codex"])
        assert args.agent == ["codex"]

    def test_install_does_not_write_skills_without_agents(self, tmp_path):
        args = mod.build_parser().parse_args(
            ["install", "--skills", "--directory", str(tmp_path)]
        )
        assert mod.run(args) == 0

    @pytest.mark.parametrize("command", ["install", "uninstall"])
    def test_an_unknown_agent_changes_nothing(self, command, tmp_path, capsys):
        with pytest.raises(SystemExit) as exit_info:
            _run(command, "--agent", "nope", "--directory", str(tmp_path))
        assert exit_info.value.code != 0
        assert "'nope'" in capsys.readouterr().err
        assert list(tmp_path.iterdir()) == []


class TestReporting:
    def test_print_respects_no_iit_expert_and_lists_the_claude_import(
        self, tmp_path, capsys, isolated_home
    ):
        (isolated_home / ".claude").mkdir()
        args = mod.build_parser().parse_args(
            ["install", "--print", "--no-iit-expert", "--directory", str(tmp_path)]
        )
        assert mod.run(args) == 0
        out = capsys.readouterr().out
        assert "IIT Expert" not in out
        assert f"{tmp_path / mod.CLAUDE_FILE}" in out
        assert mod.CLAUDE_IMPORT in out
        assert list(tmp_path.iterdir()) == []

    def test_print_omits_an_import_that_is_already_there(self, tmp_path, capsys):
        (tmp_path / mod.CLAUDE_FILE).write_text(
            f"{mod.CLAUDE_IMPORT}\n", encoding="utf-8"
        )
        args = mod.build_parser().parse_args(
            ["install", "--print", "--no-iit-expert", "--directory", str(tmp_path)]
        )
        assert mod.run(args) == 0
        assert f"{tmp_path / mod.CLAUDE_FILE}" not in capsys.readouterr().out

    def test_uninstall_after_no_iit_expert_gives_no_plugin_hint(
        self, tmp_path, capsys, isolated_home
    ):
        (isolated_home / ".claude").mkdir()
        parser = mod.build_parser()
        install = ["install", "--no-iit-expert", "--skills"]
        assert mod.run(parser.parse_args([*install, "--directory", str(tmp_path)])) == 0
        assert "the pyphi skill in" in capsys.readouterr().out
        assert (
            mod.run(parser.parse_args(["uninstall", "--directory", str(tmp_path)])) == 0
        )
        out = capsys.readouterr().out
        assert "IIT Expert" not in out
        assert "the pyphi skill from" in out


USER_AGENTS = "# Mine\n\nBuild with make.\n"


def _snapshot(directory):
    """Every file under ``directory`` with its bytes."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _run(*argv):
    return mod.run(mod.build_parser().parse_args(list(argv)))


class TestOnlyWhatWasAddedIsRemoved:
    """``uninstall`` removes the import the installer wrote and no other."""

    def test_an_import_the_user_wrote_survives_the_round_trip(self, tmp_path):
        claude = tmp_path / mod.CLAUDE_FILE
        agents = tmp_path / mod.INSTRUCTIONS_FILE
        mine = f"# My project\n\n{mod.CLAUDE_IMPORT}\n\nUse plan mode.\n"
        claude.write_text(mine, encoding="utf-8")
        agents.write_text(USER_AGENTS, encoding="utf-8")
        installed = _install(tmp_path)
        assert not any(mod.CLAUDE_IMPORT in line for line in installed)
        assert claude.read_text(encoding="utf-8") == mine
        removed = mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == mine
        assert agents.read_text(encoding="utf-8") == USER_AGENTS
        assert not any(line.startswith("removed `@AGENTS.md`") for line in removed)
        assert removed[-1] == (
            f"left `@AGENTS.md` in {claude}: the line carries no PyPhi marker, "
            "so it may be yours. Delete it by hand if it is not."
        )

    @pytest.mark.parametrize(
        "mine",
        [
            "## Mine\n\nUse plan mode.\n",
            "\n\n## Mine, after blank lines\n",
            "no newline at the end",
            "   \n",
            "",
        ],
    )
    def test_a_file_that_was_there_comes_back_byte_identical(self, tmp_path, mine):
        claude = tmp_path / mod.CLAUDE_FILE
        claude.write_text(mine, encoding="utf-8")
        _install(tmp_path)
        text = claude.read_text(encoding="utf-8")
        assert text == f"{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n\n{mine}"
        mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == mine

    def test_a_file_the_installer_created_is_deleted(self, tmp_path):
        _install(tmp_path)
        assert mod.uninstall(tmp_path)[-1] == (
            f"removed `@AGENTS.md` from {tmp_path / mod.CLAUDE_FILE}"
        )
        assert not (tmp_path / mod.CLAUDE_FILE).exists()

    def test_the_marked_import_is_found_after_the_user_moves_it(self, tmp_path):
        claude = tmp_path / mod.CLAUDE_FILE
        _install(tmp_path)
        claude.write_text(
            f"# Mine\n\n{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n\nUse plan mode.\n",
            encoding="utf-8",
        )
        mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == "# Mine\n\n\nUse plan mode.\n"

    def test_a_marker_without_its_import_removes_the_marker_alone(self, tmp_path):
        claude = tmp_path / mod.CLAUDE_FILE
        _install(tmp_path)
        claude.write_text(
            f"# Mine\n{mod.CLAUDE_IMPORT_MARKER}\nUse plan mode.\n", encoding="utf-8"
        )
        mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == "# Mine\nUse plan mode.\n"

    def test_the_users_second_import_is_kept(self, tmp_path):
        """Two import lines, one marked: only the marked one goes."""
        claude = tmp_path / mod.CLAUDE_FILE
        _install(tmp_path)
        text = claude.read_text(encoding="utf-8")
        claude.write_text(f"{text}\n# Mine\n{mod.CLAUDE_IMPORT}\n", encoding="utf-8")
        assert not mod.has_unmarked_import(tmp_path / "absent.md")
        assert mod.has_unmarked_import(claude)
        mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == f"# Mine\n{mod.CLAUDE_IMPORT}\n"

    def test_an_unmarked_import_from_an_earlier_pyphi_is_left_and_reported(
        self, tmp_path
    ):
        """An earlier PyPhi wrote the import with no marker. Whether a bare
        import is that or the user's own cannot be told, so it stays."""
        _install(tmp_path)
        claude = tmp_path / mod.CLAUDE_FILE
        claude.write_text(f"{mod.CLAUDE_IMPORT}\n", encoding="utf-8")
        removed = mod.uninstall(tmp_path)
        assert claude.read_text(encoding="utf-8") == f"{mod.CLAUDE_IMPORT}\n"
        assert removed[-1].startswith(f"left `@AGENTS.md` in {claude}")

    def test_nothing_is_said_about_an_import_where_nothing_was_installed(self, tmp_path):
        (tmp_path / mod.CLAUDE_FILE).write_text(
            f"{mod.CLAUDE_IMPORT}\n", encoding="utf-8"
        )
        assert mod.uninstall(tmp_path) == []


class TestDamagedBlock:
    """A block with a lost delimiter is not guessed at."""

    def _damaged(self, tmp_path):
        """An installed block whose end marker was deleted, followed by a
        section the user wrote."""
        path = tmp_path / mod.INSTRUCTIONS_FILE
        path.write_text(USER_AGENTS, encoding="utf-8")
        _install(tmp_path)
        text = path.read_text(encoding="utf-8").replace(mod.BLOCK_END, "")
        text += "\n## My section\n\nWritten after the block.\n"
        path.write_text(text, encoding="utf-8")
        return path

    def test_install_refuses_and_changes_nothing(self, tmp_path):
        path = self._damaged(tmp_path)
        (tmp_path / ".mcp.json").unlink()
        before = _snapshot(tmp_path)
        for _ in range(3):
            with pytest.raises(ValueError) as excinfo:
                _install(tmp_path)
        assert _snapshot(tmp_path) == before
        assert not (tmp_path / ".mcp.json").exists()
        message = str(excinfo.value)
        assert message.startswith(f"{path} holds a damaged PyPhi block: 1 begin marker")
        assert "0 end markers" in message
        assert "Nothing was changed" in message
        assert "## My section" in path.read_text(encoding="utf-8")

    def test_uninstall_refuses_and_changes_nothing(self, tmp_path):
        path = self._damaged(tmp_path)
        before = _snapshot(tmp_path)
        with pytest.raises(ValueError, match="damaged PyPhi block"):
            mod.uninstall(tmp_path)
        assert _snapshot(tmp_path) == before
        assert (tmp_path / ".mcp.json").exists()
        assert "Written after the block." in path.read_text(encoding="utf-8")

    def test_the_command_line_reports_it_and_exits_nonzero(self, tmp_path, capsys):
        path = self._damaged(tmp_path)
        for command in ("install", "uninstall"):
            assert _run(command, "--directory", str(tmp_path)) == 1
            assert f"{path} holds a damaged PyPhi block" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "text",
        [
            f"{mod.BLOCK_BEGIN}\nbody\n",
            f"body\n{mod.BLOCK_END}\n",
            f"{mod.BLOCK_END}\nbody\n{mod.BLOCK_BEGIN}\n",
            f"{mod.BLOCK_BEGIN}\na\n{mod.BLOCK_BEGIN}\nb\n{mod.BLOCK_END}\n",
            f"{mod.BLOCK_BEGIN}\na\n{mod.BLOCK_END}\nmine\n{mod.BLOCK_END}\n",
            "<!-- pyphi:begin — managed\nbody\n<!-- pyphi:end -->\n",
        ],
    )
    def test_every_unbalanced_arrangement_is_refused(self, tmp_path, text):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="damaged PyPhi block"):
            mod.write_block(path)
        with pytest.raises(ValueError, match="damaged PyPhi block"):
            mod.remove_block(path)
        assert path.read_text(encoding="utf-8") == text

    def test_a_text_about_the_markers_is_not_a_block(self, tmp_path):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        mine = "Don't edit the text between `pyphi:begin` and `pyphi:end`.\n"
        path.write_text(mine, encoding="utf-8")
        assert mod.write_block(path) is True
        assert mod.write_block(path) is False
        assert mod.remove_block(path) is True
        assert path.read_text(encoding="utf-8") == mine

    def test_a_reworded_marker_still_delimits_the_block(self, tmp_path):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        path.write_text(
            "before\n<!--pyphi:begin (do not edit)-->\nold body\n"
            "<!--   pyphi:end   -->\nafter\n",
            encoding="utf-8",
        )
        assert mod.write_block(path) is True
        text = path.read_text(encoding="utf-8")
        assert text == f"before\n{mod.block()}\nafter\n"
        assert mod.remove_block(path) is True
        assert path.read_text(encoding="utf-8") == "before\n\nafter\n"


class TestConfigurationFiles:
    def test_a_failed_write_leaves_the_file_whole(self, tmp_path, monkeypatch):
        """The text goes to a temporary file that then replaces the original,
        so a write that fails partway cannot truncate the configuration."""
        path = tmp_path / ".mcp.json"
        original = json.dumps({"mcpServers": {"other": {"command": "foo"}}})
        path.write_text(original, encoding="utf-8")
        replaced = []

        def fail(self, target):
            replaced.append((self, Path(target)))
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            mod.write_registration(path, mod.registration())
        assert path.read_text(encoding="utf-8") == original
        assert [p.name for p in tmp_path.iterdir()] == [".mcp.json"]
        # The replacement came from a temporary file in the same directory.
        ((temporary, target),) = replaced
        assert target == path
        assert temporary.parent == tmp_path
        assert temporary.name.startswith("..mcp.json.")

    def test_no_temporary_file_is_left_behind(self, tmp_path):
        _install(tmp_path)
        mod.uninstall(tmp_path)
        _install(tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            ".mcp.json",
            mod.INSTRUCTIONS_FILE,
            mod.CLAUDE_FILE,
        ]

    def test_non_ascii_text_and_indentation_are_kept(self, tmp_path):
        path = tmp_path / ".mcp.json"
        path.write_text(
            '{\n    "mcpServers": {\n        "café": {"command": "é"}\n    }\n}\n',
            encoding="utf-8",
        )
        _install(tmp_path)
        text = path.read_text(encoding="utf-8")
        assert '"café"' in text and "\\u00e9" not in text
        assert '\n    "mcpServers": {\n        "café": {' in text
        mod.uninstall(tmp_path)
        text = path.read_text(encoding="utf-8")
        assert json.loads(text) == {"mcpServers": {"café": {"command": "é"}}}
        assert "\\u00e9" not in text
        assert text.startswith('{\n    "mcpServers"')

    def test_tab_indentation_is_kept(self, tmp_path):
        path = tmp_path / ".mcp.json"
        path.write_text('{\n\t"keep": 1\n}\n', encoding="utf-8")
        _install(tmp_path)
        assert path.read_text(encoding="utf-8").startswith('{\n\t"keep": 1,\n\t"mcp')

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and links")
    def test_permissions_and_a_symbolic_link_are_kept(self, tmp_path):
        real = tmp_path / "dotfiles" / "mcp.json"
        real.parent.mkdir()
        real.write_text("{}", encoding="utf-8")
        real.chmod(0o600)
        link = tmp_path / ".mcp.json"
        link.symlink_to(real)
        _install(tmp_path)
        assert link.is_symlink()
        assert "pyphi" in json.loads(real.read_text(encoding="utf-8"))["mcpServers"]
        assert real.stat().st_mode & 0o777 == 0o600
        assert [p.name for p in real.parent.iterdir()] == ["mcp.json"]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ('{"mcpServers": {', "is not valid JSON (Expecting"),
            ("[1, 2]", "holds a JSON array where the client's configuration"),
            ('"text"', "holds a JSON string where"),
            (
                '{"mcpServers": ["a"]}',
                "the `mcpServers` entry of {path} is a JSON array where an object",
            ),
        ],
    )
    def test_an_unreadable_configuration_is_named_and_nothing_is_written(
        self, tmp_path, capsys, text, message
    ):
        path = tmp_path / ".mcp.json"
        path.write_text(text, encoding="utf-8")
        for command in (["install", "--no-skills"], ["uninstall"]):
            assert _run(*command, "--directory", str(tmp_path)) == 1
            out = capsys.readouterr().out
            assert str(path) in out
            assert message.format(path=path) in out
            assert "Nothing was changed" in out
            assert "Traceback" not in out
        assert path.read_text(encoding="utf-8") == text
        assert [p.name for p in tmp_path.iterdir()] == [".mcp.json"]


class TestWhereThingsAreWritten:
    def test_a_directory_that_does_not_exist_is_not_created(self, tmp_path, capsys):
        missing = tmp_path / "projcet" / "nested"
        with pytest.raises(ValueError, match="is not an existing directory"):
            _install(missing)
        for command in (["install", "--no-skills"], ["uninstall"]):
            assert _run(*command, "--directory", str(missing)) == 1
            assert f"{missing} is not an existing directory" in capsys.readouterr().out
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "options",
        [{"scope": "user"}, {"client": "claude-desktop"}],
        ids=["user-scope", "claude-desktop"],
    )
    def test_a_registration_for_every_session_writes_no_project_files(
        self, tmp_path, isolated_home, options
    ):
        project = tmp_path / "project"
        project.mkdir()
        actions = _install(project, **options)
        assert list(project.iterdir()) == []
        config = (
            mod.config_path(project, **{"scope": "project", **options})
            if ("client" in options)
            else mod.config_path(project, "user", "claude-code")
        )
        assert isolated_home in config.parents
        assert "pyphi" in json.loads(config.read_text(encoding="utf-8"))["mcpServers"]
        assert actions[0] == f"registered the pyphi server in {config}"
        assert actions[1].startswith("wrote no instruction block")
        assert not any("so Claude Code reads it" in line for line in actions)
        assert _install(project, **options) == [
            f"already up to date: {config} registers this server"
        ]
        assert mod.uninstall(project, **options) == [
            f"removed the pyphi server from {config}"
        ]
        assert list(project.iterdir()) == []

    def test_a_user_scoped_uninstall_leaves_a_projects_block(self, tmp_path):
        _install(tmp_path)
        before = _snapshot(tmp_path)
        actions = mod.uninstall(tmp_path, scope="user")
        assert _snapshot(tmp_path) == before
        assert len(actions) == 1
        assert actions[0].startswith(
            f"left the PyPhi block in {tmp_path / mod.INSTRUCTIONS_FILE}"
        )

    def test_print_shows_no_block_for_a_user_scoped_registration(self, tmp_path, capsys):
        assert (
            _run(
                "install",
                "--print",
                "--scope",
                "user",
                "--no-skills",
                "--no-iit-expert",
                "--directory",
                str(tmp_path),
            )
            == 0
        )
        out = capsys.readouterr().out
        assert '"pyphi"' in out
        assert mod.BLOCK_BEGIN not in out
        assert mod.CLAUDE_FILE not in out


class TestReportingWhatChanged:
    def test_a_second_install_says_it_changed_nothing(self, tmp_path, capsys):
        first = _install(tmp_path)
        assert len(first) == 3
        before = _snapshot(tmp_path)
        assert _install(tmp_path) == [
            f"already up to date: {tmp_path / '.mcp.json'} registers this server "
            f"and {tmp_path / mod.INSTRUCTIONS_FILE} holds the current PyPhi block"
        ]
        assert _snapshot(tmp_path) == before
        assert _run("install", "--directory", str(tmp_path), "--no-skills") == 0
        out = capsys.readouterr().out
        assert out.startswith("already up to date: ")
        assert "wrote the PyPhi block" not in out

    def test_a_partial_change_names_what_changed_and_what_did_not(self, tmp_path):
        _install(tmp_path)
        (tmp_path / ".mcp.json").unlink()
        assert _install(tmp_path) == [
            f"registered the pyphi server in {tmp_path / '.mcp.json'}",
            f"{tmp_path / mod.INSTRUCTIONS_FILE} already holds the current PyPhi block",
        ]

    def test_write_block_reports_whether_it_wrote(self, tmp_path):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        assert mod.write_block(path) is True
        assert mod.write_block(path) is False

    def test_the_block_says_what_the_estimate_costs(self):
        assert "takes a few seconds to count the work" in mod.BLOCK_BODY
        assert "counts the work in seconds" not in mod.BLOCK_BODY


class TestAgentsWithoutTheServer:
    """The installer registers the server with Claude Code or Claude Desktop.
    Another agent given the skill is told so, with the command to register."""

    def test_codex_and_cursor_are_named(self, tmp_path, capsys, isolated_home):
        assert (
            _run(
                "install",
                "--agent",
                "codex",
                "--agent",
                "cursor",
                "--skills",
                "--no-iit-expert",
                "--directory",
                str(tmp_path),
            )
            == 0
        )
        out = capsys.readouterr().out
        assert (isolated_home / ".codex" / "skills" / "pyphi").is_dir()
        note = next(line for line in out.splitlines() if line.startswith("note: "))
        assert note.startswith(
            "note: Codex and Cursor got the PyPhi skill but no server registration"
        )
        import shlex

        assert note.endswith(f"{shlex.quote(sys.executable)} -m pyphi.mcp")

    def test_claude_code_alone_needs_no_note(self, tmp_path, capsys):
        assert (
            _run(
                "install",
                "--agent",
                "claude-code",
                "--skills",
                "--no-iit-expert",
                "--directory",
                str(tmp_path),
            )
            == 0
        )
        assert "note: " not in capsys.readouterr().out

    def test_no_note_where_no_skill_was_written(self, tmp_path, capsys):
        assert (
            _run(
                "install",
                "--agent",
                "codex",
                "--no-skills",
                "--no-iit-expert",
                "--directory",
                str(tmp_path),
            )
            == 0
        )
        assert "note: " not in capsys.readouterr().out
        assert mod.unregistered_agents(["codex"], [], "claude-code") == []

    def test_claude_desktop_does_not_cover_claude_code(self):
        """A Claude Desktop registration leaves Claude Code without the server."""
        from pyphi.mcp import agents

        target = agents.chosen(["claude-code"], [])[0]
        agents.deliver(target)
        (note,) = mod.unregistered_agents(["claude-code"], [], "claude-desktop")
        assert note.startswith("note: Claude Code got the PyPhi skill")
        assert mod.unregistered_agents(["claude-code"], [], "claude-code") == []
