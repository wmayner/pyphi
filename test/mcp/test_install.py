"""``pyphi-mcp install`` and ``uninstall``.

These exercise :mod:`pyphi.mcp.install`, which does not import the optional
``mcp`` dependency, so they run on a base install.
"""

import json
import os
import shlex
import sys
from pathlib import Path

import pytest

from pyphi.mcp import agents
from pyphi.mcp import install as mod

# The fixtures protect the settings of the person who runs the tests. pytest can lose those
# of a ``conftest.py`` if it is given files of several folders in turn. If they are named
# here, the tests fail then.
pytestmark = pytest.mark.usefixtures("isolated_home", "no_agent_commands")

SERVER = [sys.executable, "-m", "pyphi.mcp"]
OTHER = ["/moved/python", "-m", "pyphi.mcp"]
USER_AGENTS = "# Mine\n\nBuild with make.\n"


#: How ``claude mcp get`` names the scopes. If several have the server, it shows the first.
SCOPES = {
    "local": "Local config (private to you in this project)",
    "project": "Project config (shared via .mcp.json)",
    "user": "User config (available in all your projects)",
}


class Clients:
    """The commands ``claude mcp`` and ``codex mcp``, with their servers in memory."""

    def __init__(self):
        self.servers = {}

    def __call__(self, command, directory=None):
        program, _, action, *rest = command
        scope = None
        if rest[0] == "--scope":
            _, scope, *rest = rest
        assert rest.pop(0) == "pyphi"
        if action == "get":
            if (
                server := self.servers.get(("codex", None))
                if program == "codex"
                else None
            ):
                return (
                    "pyphi\n  enabled: true\n  transport: stdio\n"
                    f"  command: {server[0]}\n  args: {' '.join(server[1:])}\n  cwd: -\n"
                )
            for where, description in SCOPES.items():
                if server := self.servers.get((program, where)):
                    return (
                        f"pyphi:\n  Scope: {description}\n  Type: stdio\n"
                        f"  Command: {server[0]}\n  Args: {' '.join(server[1:])}\n"
                    )
            raise RuntimeError("there is none")
        if action == "remove":
            if self.servers.pop((program, scope), None) is None:
                raise RuntimeError(f"there is none in {scope} scope")
        elif (program, scope) in self.servers:
            raise RuntimeError(f"MCP server pyphi already exists in {scope} config")
        else:
            assert action == "add"
            assert rest.pop(0) == "--"
            assert Path(directory).is_dir()
            self.servers[program, scope] = rest
        return ""


@pytest.fixture
def clients(monkeypatch):
    commands = Clients()
    monkeypatch.setattr(agents, "execute", commands)
    return commands


@pytest.fixture
def pyphi_mcp(tmp_path, capsys, clients):
    """Return a function that runs the command for a project and returns its output."""
    project = tmp_path / "project"
    project.mkdir()

    def run(command, *options, status=0):
        if command == "install":
            options = ("--no-skills", "--no-iit-expert", *options)
        arguments = [command, "--directory", str(project), *options]
        assert mod.run(mod.build_parser().parse_args(arguments)) == status
        return capsys.readouterr().out

    run.project = project
    return run


def _snapshot(directory):
    """Return the contents of every file under a directory."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


class TestLaunchCommand:
    def test_the_environment_that_ran_the_command_is_the_default(self):
        assert mod.launch_command() == SERVER

    def test_a_specification_launches_through_uvx(self):
        assert mod.launch_command("pyphi[mcp]") == [
            "uvx",
            "--from",
            "pyphi[mcp]",
            "pyphi-mcp",
        ]

    def test_a_temporary_environment_is_refused(self, monkeypatch, tmp_path):
        # The name uv gives an environment built for one `uv run --with` or
        # `uvx` invocation, which it later discards.
        monkeypatch.setattr(sys, "prefix", str(tmp_path / ".tmpAbC123"))
        with pytest.raises(RuntimeError, match="temporary environment"):
            mod.launch_command()
        assert mod.launch_command("pyphi[mcp]")[0] == "uvx"


@pytest.mark.parametrize(
    ("client", "program", "scope"),
    [("claude-code", "claude", "local"), ("codex", "codex", None)],
)
class TestRegistrationByCommand:
    def test_the_server_is_registered_once_and_removed(
        self, pyphi_mcp, clients, client, program, scope
    ):
        name = agents.AGENTS[client][1]
        out = pyphi_mcp("install", "--client", client)
        assert out.startswith(f"registered the server with {name}\n")
        assert clients.servers == {(program, scope): SERVER}
        out = pyphi_mcp("install", "--client", client)
        assert out.startswith(f"{name} already has this server\n")
        out = pyphi_mcp("uninstall", "--client", client)
        assert out.startswith(f"removed the server from {name}\n")
        assert clients.servers == {}
        assert _snapshot(pyphi_mcp.project) == {}

    def test_a_different_server_is_only_replaced_by_force(
        self, pyphi_mcp, clients, client, program, scope
    ):
        clients.servers[program, scope] = OTHER
        out = pyphi_mcp("install", "--client", client, status=1)
        assert f"ommand: {OTHER[0]}\n" in out
        assert "--force" in out
        assert clients.servers == {(program, scope): OTHER}
        pyphi_mcp("install", "--client", client, "--force")
        assert clients.servers == {(program, scope): SERVER}

    def test_without_the_program_the_rest_is_still_done(
        self, pyphi_mcp, monkeypatch, client, program, scope
    ):
        def execute(command, _directory=None):
            raise FileNotFoundError(f"`{command[0]}` is not on PATH")

        monkeypatch.setattr(agents, "execute", execute)
        out = pyphi_mcp("install", "--client", client, status=1)
        assert f"`{program}` is not on PATH" in out
        option = [] if scope is None else ["--scope", scope]
        add = shlex.join([program, "mcp", "add", *option, "pyphi", "--", *SERVER])
        assert f"Run this in {pyphi_mcp.project}:\n{add}\n" in out
        assert "wrote the PyPhi block" in out
        out = pyphi_mcp("uninstall", "--client", client, status=1)
        assert f"for the server (`{program}` is not on PATH)" in out
        assert "removed the PyPhi block" in out


def test_claude_code_registers_in_the_given_scope(pyphi_mcp, clients):
    for scope in ("project", "user"):
        pyphi_mcp("install", "--scope", scope)
        assert clients.servers == {("claude", scope): SERVER}
        pyphi_mcp("uninstall", "--scope", scope)
        assert clients.servers == {}


@pytest.mark.parametrize("scope", ["project", "user"])
def test_a_server_is_added_in_another_scope_if_it_is_asked_for(
    pyphi_mcp, clients, scope
):
    pyphi_mcp("install")
    out = pyphi_mcp("install", "--scope", scope)
    assert out.startswith("registered the server with Claude Code\n")
    assert clients.servers == {("claude", "local"): SERVER, ("claude", scope): SERVER}
    # Claude Code says that this scope has a server, but shows only the local one.
    out = pyphi_mcp("install", "--scope", scope, status=1)
    assert f"already exists in {scope} config" in out
    assert "--force" in out
    pyphi_mcp("install", "--scope", scope, "--force")
    assert clients.servers == {("claude", "local"): SERVER, ("claude", scope): SERVER}


@pytest.mark.parametrize("client", ["claude", "codex"])
@pytest.mark.parametrize(
    "server", [[f"{sys.executable}2", *SERVER[1:]], [*SERVER[:-1], "pyphi.mcp.old"]]
)
def test_a_command_that_contains_the_new_one_is_a_different_server(
    pyphi_mcp, clients, client, server
):
    scope = "local" if client == "claude" else None
    clients.servers[client, scope] = server
    name = {"claude": "claude-code", "codex": "codex"}[client]
    assert "--force" in pyphi_mcp("install", "--client", name, status=1)
    assert clients.servers == {(client, scope): server}


def test_a_server_in_another_scope_is_found(pyphi_mcp, clients):
    clients.servers["claude", "project"] = SERVER
    assert "already has this server" in pyphi_mcp("install")
    out = pyphi_mcp("uninstall", status=1)
    assert "there is none in local scope" in out
    assert "Scope: Project config" in out
    clients.servers["claude", "project"] = OTHER
    pyphi_mcp("install", "--force")
    assert clients.servers == {
        ("claude", "project"): OTHER,
        ("claude", "local"): SERVER,
    }


class TestClaudeDesktop:
    @pytest.fixture
    def config(self, isolated_home):
        path = mod.desktop_config()
        assert isolated_home in path.parents
        path.parent.mkdir(parents=True)
        return path

    def test_the_file_is_created_and_deleted(self, pyphi_mcp, config):
        client = ("--client", "claude-desktop")
        assert pyphi_mcp("install", *client) == f"registered the server in {config}\n"
        assert json.loads(config.read_text(encoding="utf-8")) == {
            "mcpServers": {"pyphi": {"command": SERVER[0], "args": SERVER[1:]}}
        }
        assert pyphi_mcp("install", *client) == f"{config} already has this server\n"
        assert pyphi_mcp("uninstall", *client) == f"removed the server from {config}\n"
        assert list(config.parent.iterdir()) == []
        assert list(pyphi_mcp.project.iterdir()) == []

    def test_a_different_server_is_only_replaced_by_force(self, config):
        mod.register_in_desktop(OTHER)
        with pytest.raises(FileExistsError, match="--force"):
            mod.register_in_desktop(SERVER)
        assert OTHER[0] in config.read_text(encoding="utf-8")
        mod.register_in_desktop(SERVER, force=True)
        assert OTHER[0] not in config.read_text(encoding="utf-8")

    @pytest.mark.parametrize("indent", [2, 4, "\t"])
    def test_everything_else_in_the_file_is_kept(self, config, indent):
        others = {"mcpServers": {"café": {"command": "é"}}, "keep": {"a": [1, 2]}}
        text = json.dumps(others, indent=indent, ensure_ascii=False) + "\n"
        config.write_text(text, encoding="utf-8")
        mod.register_in_desktop(SERVER)
        changed = json.loads(config.read_text(encoding="utf-8"))
        assert changed["mcpServers"].pop("pyphi")
        assert changed == others
        mod.unregister_in_desktop()
        assert config.read_text(encoding="utf-8") == text

    @pytest.mark.parametrize(
        "text", ['{"mcpServers": {', "[1, 2]", '"text"', '{"mcpServers": ["a"]}']
    )
    def test_an_invalid_file_is_named_and_not_changed(self, pyphi_mcp, config, text):
        config.write_text(text, encoding="utf-8")
        for command in ("install", "uninstall"):
            out = pyphi_mcp(command, "--client", "claude-desktop", status=1)
            assert out.startswith(f"{config} is not a valid configuration")
        assert config.read_text(encoding="utf-8") == text

    def test_a_failed_write_leaves_the_file_whole(self, config, monkeypatch):
        """The text goes to a temporary file that then replaces the original,
        so a write that fails partway cannot truncate the configuration."""
        original = '{"keep": 1}'
        config.write_text(original, encoding="utf-8")

        def fail(self, target):
            assert self.parent == config.parent
            assert Path(target) == config
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            mod.register_in_desktop(SERVER)
        assert _snapshot(config.parent) == {config.name: original.encode()}

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and links")
    def test_permissions_and_a_symbolic_link_are_kept(self, tmp_path, config):
        real = tmp_path / "dotfiles" / "claude.json"
        real.parent.mkdir()
        real.write_text("{}", encoding="utf-8")
        real.chmod(0o600)
        config.symlink_to(real)
        mod.register_in_desktop(SERVER)
        assert config.is_symlink()
        assert "pyphi" in json.loads(real.read_text(encoding="utf-8"))["mcpServers"]
        assert real.stat().st_mode & 0o777 == 0o600
        assert [path.name for path in real.parent.iterdir()] == [real.name]


class TestInstructionBlock:
    @pytest.mark.parametrize("existing", ["", "\n\n", USER_AGENTS])
    def test_appended_without_losing_what_was_there(self, tmp_path, existing):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        path.write_text(existing, encoding="utf-8")
        assert mod.write_block(path) is True
        text = path.read_text(encoding="utf-8")
        assert text.startswith(existing)
        assert text.endswith(f"{mod.block()}\n")
        assert mod.write_block(path) is False
        assert path.read_text(encoding="utf-8") == text

    def test_an_old_block_is_replaced_and_the_rest_is_kept(self, tmp_path):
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
    def test_a_block_whose_end_is_unknown_is_not_changed(self, pyphi_mcp, text):
        path = pyphi_mcp.project / mod.INSTRUCTIONS_FILE
        path.write_text(text, encoding="utf-8")
        for command in ("install", "uninstall"):
            out = pyphi_mcp(command, status=1)
            assert f"{path} holds a damaged PyPhi block" in out
        assert path.read_text(encoding="utf-8") == text

    def test_a_file_in_another_encoding_is_named_and_not_changed(self, pyphi_mcp):
        path = pyphi_mcp.project / mod.INSTRUCTIONS_FILE
        path.write_bytes("# Für mich\n".encode("latin-1"))
        for command in ("install", "uninstall"):
            assert f"{path} is not UTF-8" in pyphi_mcp(command, status=1)
        assert path.read_bytes() == "# Für mich\n".encode("latin-1")

    def test_a_text_about_the_markers_is_not_a_block(self, tmp_path):
        path = tmp_path / mod.INSTRUCTIONS_FILE
        mine = "Don't edit the text between `pyphi:begin` and `pyphi:end`.\n"
        path.write_text(mine, encoding="utf-8")
        assert mod.write_block(path) is True
        assert mod.write_block(path) is False
        assert mod.remove_block(path) is True
        assert path.read_text(encoding="utf-8") == mine

    def test_the_block_says_what_the_estimate_costs(self):
        assert "takes a few seconds to count the work" in mod.BLOCK_BODY
        assert "counts the work in seconds" not in mod.BLOCK_BODY


class TestClaudeImport:
    """Claude Code reads CLAUDE.md and not AGENTS.md, so the block is bridged.

    See https://code.claude.com/docs/en/memory.
    """

    def test_only_claude_code_needs_the_import(self, pyphi_mcp):
        claude = pyphi_mcp.project / mod.CLAUDE_FILE
        pyphi_mcp("install", "--client", "codex")
        assert not claude.exists()
        assert f"added `@AGENTS.md` to {claude}" in pyphi_mcp("install")
        text = f"{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n"
        assert claude.read_text(encoding="utf-8") == text
        pyphi_mcp("install")
        assert claude.read_text(encoding="utf-8") == text
        assert f"removed `@AGENTS.md` from {claude}" in pyphi_mcp("uninstall")
        assert not claude.exists()

    def test_a_symlink_is_left_alone(self, pyphi_mcp):
        claude = pyphi_mcp.project / mod.CLAUDE_FILE
        (pyphi_mcp.project / mod.INSTRUCTIONS_FILE).write_text(USER_AGENTS)
        claude.symlink_to(mod.INSTRUCTIONS_FILE)
        pyphi_mcp("install")
        assert claude.is_symlink()
        # The block reaches Claude Code through the link, so no import is added.
        assert mod.CLAUDE_IMPORT not in claude.read_text(encoding="utf-8")

    def test_an_import_the_user_wrote_is_kept(self, pyphi_mcp):
        claude = pyphi_mcp.project / mod.CLAUDE_FILE
        mine = f"# My project\n\n{mod.CLAUDE_IMPORT}\n\nUse plan mode.\n"
        claude.write_text(mine, encoding="utf-8")
        for command in ("install", "uninstall"):
            assert "`@AGENTS.md`" not in pyphi_mcp(command)
            assert claude.read_text(encoding="utf-8") == mine

    @pytest.mark.parametrize(
        ("changed", "left"),
        [
            (
                f"# Mine\n\n{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n\nMore.\n",
                "# Mine\n\n\nMore.\n",
            ),
            (f"# Mine\n{mod.CLAUDE_IMPORT_MARKER}\nMore.\n", "# Mine\nMore.\n"),
            (
                f"{mod.CLAUDE_IMPORT}\n{mod.CLAUDE_IMPORT_MARKER}\n\n"
                f"# Mine\n{mod.CLAUDE_IMPORT}\n",
                f"# Mine\n{mod.CLAUDE_IMPORT}\n",
            ),
        ],
        ids=["moved", "without-the-import", "with-a-second-import"],
    )
    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    def test_only_the_marked_import_is_removed(self, tmp_path, changed, left, newline):
        claude = tmp_path / mod.CLAUDE_FILE
        claude.write_text(changed, encoding="utf-8", newline=newline)
        assert mod.remove_claude_import(claude) is True
        assert claude.read_bytes() == left.replace("\n", newline).encode()


@pytest.mark.parametrize(
    "mine",
    [
        b"# Mine\n\nBuild with make.\n",
        b"# Mine\r\n\r\nBuild with make.\r\n",
        b"\n    An indented first line.\n\n\n",
        b"# Mine\n\nThe last line doesn't end.",
        b"   \n",
        b"",
    ],
    ids=["plain", "windows-line-endings", "blank-lines", "open-end", "spaces", "empty"],
)
def test_uninstall_gives_back_the_users_files(pyphi_mcp, mine):
    claude = pyphi_mcp.project / mod.CLAUDE_FILE
    instructions = pyphi_mcp.project / mod.INSTRUCTIONS_FILE
    files = [claude, instructions] if mine.strip() else [claude]
    for path in files:
        path.write_bytes(mine)
    before = _snapshot(pyphi_mcp.project)
    pyphi_mcp("install")
    for path in files:
        assert mine in path.read_bytes() != mine
    pyphi_mcp("uninstall")
    assert _snapshot(pyphi_mcp.project) == before


class TestCommandLine:
    def test_a_registration_for_all_projects_changes_no_file_of_one(self, pyphi_mcp):
        out = pyphi_mcp("install", "--scope", "user")
        assert out == "registered the server with Claude Code\n"
        assert list(pyphi_mcp.project.iterdir()) == []
        pyphi_mcp("install", "--scope", "user", "--client", "codex", "--force")
        assert list(pyphi_mcp.project.iterdir()) == []

    def test_uninstall_without_an_installation(self, pyphi_mcp):
        assert pyphi_mcp("uninstall") == "nothing to remove\n"

    def test_no_subcommand_means_run_the_server(self):
        assert mod.build_parser().parse_args([]).command is None

    @pytest.mark.parametrize("option", ["skills", "iit-expert"])
    def test_the_questions_are_asked_unless_they_are_answered(self, option):
        parse = mod.build_parser().parse_args
        name = option.replace("-", "_")
        assert getattr(parse(["install"]), name) is None
        assert getattr(parse(["install", f"--{option}"]), name) is True
        assert getattr(parse(["install", f"--no-{option}"]), name) is False

    @pytest.mark.parametrize("option", ["--skills", "--iit-expert"])
    def test_what_was_asked_for_and_not_installed_is_an_error(
        self, pyphi_mcp, isolated_home, monkeypatch, option
    ):
        assert "Claude Code, Codex" in pyphi_mcp("install", option, status=1)
        # The command, and the folder that the user made, are in the way.
        (isolated_home / ".claude" / "skills" / "pyphi").mkdir(parents=True)
        commands = Clients()

        def execute(command, directory=None):
            if command[1] == "plugin":
                raise RuntimeError("no network")
            return commands(command, directory)

        monkeypatch.setattr(agents, "execute", execute)
        assert "could not" in pyphi_mcp("install", option, status=1)

    def test_ctrl_c_at_a_question_stops_without_a_traceback(
        self, pyphi_mcp, isolated_home, monkeypatch, capsys
    ):
        (isolated_home / ".claude").mkdir()

        def ctrl_c(_question):
            raise KeyboardInterrupt

        monkeypatch.setattr(agents, "interactive", lambda: True)
        monkeypatch.setattr("builtins.input", ctrl_c)
        args = ["install", "--directory", str(pyphi_mcp.project)]
        assert mod.run(mod.build_parser().parse_args(args)) == 130
        assert capsys.readouterr().out.endswith("\nstopped\n")

    @pytest.mark.parametrize("command", ["install", "uninstall"])
    @pytest.mark.parametrize("wrong", [("--agent", "nope"), ("--directory", "nope")])
    def test_a_wrong_agent_or_directory_changes_nothing(
        self, pyphi_mcp, clients, capsys, command, wrong
    ):
        with pytest.raises(SystemExit) as exit_info:
            pyphi_mcp(command, *wrong)
        assert exit_info.value.code != 0
        assert "nope" in capsys.readouterr().err
        assert list(pyphi_mcp.project.iterdir()) == []
        assert clients.servers == {}

    def test_print_shows_everything_and_changes_nothing(
        self, pyphi_mcp, clients, isolated_home, capsys
    ):
        for probe in (".claude", ".codex"):
            (isolated_home / probe).mkdir()
        project = pyphi_mcp.project
        args = ["install", "--print", "--directory", str(project)]
        assert mod.run(mod.build_parser().parse_args(args)) == 0
        out = capsys.readouterr().out
        add = shlex.join(
            [*["claude", "mcp", "add", "--scope", "local", "pyphi", "--"], *SERVER]
        )
        assert out.startswith(f"In {project}:\n{add}\n")
        assert json.dumps(SERVER[0]) in out
        assert mod.block() in out
        assert f"{project / mod.CLAUDE_FILE}: the line `@AGENTS.md`" in out
        assert str(isolated_home / ".claude" / "skills") in out
        assert "codex plugin add iit-expert@iit-expert" in out
        assert clients.servers == {}
        assert list(project.iterdir()) == []
        assert _snapshot(isolated_home) == {}

    def test_print_leaves_out_what_would_not_be_done(self, pyphi_mcp):
        (pyphi_mcp.project / mod.CLAUDE_FILE).write_text(f"{mod.CLAUDE_IMPORT}\n")
        out = pyphi_mcp("install", "--print")
        assert mod.block() in out
        assert mod.CLAUDE_FILE not in out
        assert "IIT Expert" not in out
        assert mod.block() not in pyphi_mcp("install", "--print", "--scope", "user")
        out = pyphi_mcp("install", "--print", "--client", "claude-desktop")
        assert out.startswith(f"{mod.desktop_config()}:\n{{")
        assert mod.block() not in out
