# pyright: strict
"""Registration of the PyPhi MCP server with a client, and of the PyPhi facts
an assistant needs before it acts.

``pyphi-mcp install`` writes two things: the server's entry in the client's
Model Context Protocol configuration, and a short block of PyPhi facts in the
project's agent instruction file. A client may or may not show a server's
``instructions`` to the assistant, and an assistant driving PyPhi from a shell
never reads them, while a project's instruction file is in context before the
first tool call.

Nothing here imports the optional ``mcp`` dependency.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any
from typing import cast

from pyphi.mcp import agents

#: The instruction file the block is written to. Codex, Cursor and others read
#: this name; Claude Code reads ``CLAUDE.md`` and is bridged by an import.
INSTRUCTIONS_FILE = "AGENTS.md"

#: The file Claude Code reads, and the line that points it at the block.
CLAUDE_FILE = "CLAUDE.md"
CLAUDE_IMPORT = f"@{INSTRUCTIONS_FILE}"

#: Written under the import line the installer adds. ``uninstall`` removes an
#: import only where this marker says the installer wrote it, so an import the
#: user wrote themselves is never taken away.
CLAUDE_IMPORT_MARKER = (
    "<!-- pyphi:import — the line above was added by `pyphi-mcp install`; "
    "`pyphi-mcp uninstall` removes both -->"
)

BLOCK_BEGIN = (
    "<!-- pyphi:begin — managed by `pyphi-mcp install`; edits inside are overwritten -->"
)
BLOCK_END = "<!-- pyphi:end -->"

#: The facts that go wrong unaided, and a pointer to the rest of the reference.
#: Deliberately short: a long block gets skimmed, and restating the reference
#: here would leave two copies to keep correct.
BLOCK_BODY = """\
## PyPhi

φₛ and Φ are different quantities under IIT 4.0. `analyze(...).phi` is φₛ,
system integrated information — whether the system exists as one whole.
`.big_phi` is Φ, structure integrated information — the sum of φ over the
Φ-structure's distinctions and relations.

States are little-endian: the first unit is the least-significant bit.

Analyses are superexponential in substrate size. `pyphi.estimate_analysis`
takes a few seconds to count the work, without computing any φ; call it before
any run over more than a handful of units.

These three are the ones that go wrong unaided; the rest of the reference is
`get_iit_reference("theory")` and `("equations")` where the MCP server is
connected, or
`python -c "from pyphi.mcp import content; print(content.load('gotchas'))"`
otherwise.

Where the server is connected, use its tools for exploration and for
interpreting results: they refuse runs too large to finish and keep φₛ and Φ
distinct. The server holds results only in memory, so anything that has to be
reproducible belongs in a script — where these same facts still apply."""


def block() -> str:
    """The instruction block, delimiters included."""
    return f"{BLOCK_BEGIN}\n{BLOCK_BODY}\n{BLOCK_END}"


def registration(spec: str | None = None) -> dict[str, Any]:
    """The client configuration entry that launches the server.

    Parameters
    ----------
    spec : str, optional
        A package specification for ``uvx`` to resolve at each launch, such as
        ``"pyphi[mcp] @ git+https://github.com/wmayner/pyphi.git@main"``. If
        None, the entry runs this interpreter, whose environment already
        provides the server.

    Raises
    ------
    RuntimeError
        If ``spec`` is None and this interpreter belongs to a temporary
        environment, which a client would not find again.

    Notes
    -----
    Resolving a specification names a version rather than an environment, so
    the server a client starts need not be the one that wrote the entry. The
    interpreter form has no such gap, and starts without a network.
    """
    if spec is not None:
        return {"command": "uvx", "args": ["--from", spec, "pyphi-mcp"]}
    # uv gives the environment it builds for a single `uv run --with` or `uvx`
    # invocation a name beginning with `.tmp`, and discards it with the rest of
    # its cache. Registering that interpreter writes an entry that works until
    # it does not.
    if Path(sys.prefix).name.startswith(".tmp"):
        raise RuntimeError(
            f"this interpreter is a temporary environment ({sys.prefix}), which "
            "a client would not find again.\n"
            "Install PyPhi into an environment that persists and run `install` "
            "from there, or pass --from <specification> to register a `uvx` "
            "launch command instead."
        )
    return {"command": sys.executable, "args": ["-m", "pyphi.mcp"]}


def config_path(directory: Path, scope: str, client: str) -> Path:
    """Where ``client`` keeps its Model Context Protocol server configuration.

    Parameters
    ----------
    directory : Path
        The project directory, used by the project-scoped Claude Code case.
    scope : {"project", "user"}
        Whether the registration applies to this directory or to every session.
    client : {"claude-code", "claude-desktop"}
        Claude Desktop is a single user-level application and ignores ``scope``.

    Raises
    ------
    ValueError
        If ``scope`` or ``client`` is not one of the values above.
    """
    if scope not in ("project", "user"):
        raise ValueError(f"scope must be 'project' or 'user', not {scope!r}")
    if client == "claude-code":
        return (
            directory / ".mcp.json"
            if scope == "project"
            else Path.home() / ".claude.json"
        )
    if client == "claude-desktop":
        system = platform.system()
        if system == "Darwin":
            base = Path.home() / "Library" / "Application Support" / "Claude"
        elif system == "Windows":
            base = Path.home() / "AppData" / "Roaming" / "Claude"
        else:
            base = Path.home() / ".config" / "Claude"
        return base / "claude_desktop_config.json"
    raise ValueError(f"client must be 'claude-code' or 'claude-desktop', not {client!r}")


def _write_text(path: Path, text: str) -> None:
    """Replace the contents of ``path`` with ``text`` in one step.

    The text goes to a temporary file beside ``path``, which then takes its
    place, so an interrupted run leaves the earlier contents whole and never
    a truncated file. A symbolic link is followed, so the file it points to is
    the one replaced, and an existing file keeps its permissions.
    """
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        if target.exists():
            temporary.chmod(target.stat().st_mode & 0o7777)
        else:
            mask = os.umask(0)
            os.umask(mask)
            temporary.chmod(0o666 & ~mask)
        # Path.replace is os.replace: atomic where both are on one file system.
        temporary.replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def _read_config(path: Path) -> tuple[dict[str, Any], str]:
    """Read a client's JSON configuration.

    Returns
    -------
    tuple
        The configuration, and the text it was read from. A missing or empty
        file is an empty configuration.

    Raises
    ------
    ValueError
        If the file is not valid JSON, or holds something other than an
        object. The message names the file.
    """
    if not path.exists():
        return {}, ""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}, text
    try:
        config = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{path} is not valid JSON ({error.msg}, line {error.lineno} "
            f"column {error.colno}). Nothing was changed; repair the file and "
            "run the command again."
        ) from None
    if not isinstance(config, dict):
        raise ValueError(
            f"{path} holds a JSON {_json_kind(config)} where the client's "
            "configuration is an object. Nothing was changed."
        )
    return cast(dict[str, Any], config), text


def _json_kind(value: Any) -> str:
    """What JSON calls the type of ``value``."""
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    return "number"


def _servers(config: dict[str, Any], path: Path) -> dict[str, Any]:
    """The ``mcpServers`` object of a configuration, empty if it has none.

    Raises
    ------
    ValueError
        If ``mcpServers`` is present and not an object.
    """
    servers = config.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError(
            f"the `mcpServers` entry of {path} is a JSON {_json_kind(servers)} "
            "where an object mapping server names to launch commands is "
            "expected. Nothing was changed."
        )
    return cast(dict[str, Any], servers)


def _dump(config: dict[str, Any], original: str) -> str:
    """Serialize a configuration in the indentation of the text it came from.

    Non-ASCII characters are written as themselves.
    """
    indent: int | str = 2
    for line in original.splitlines():
        body = line.lstrip(" \t")
        if body and len(body) < len(line):
            lead = line[: len(line) - len(body)]
            indent = lead if "\t" in lead else len(lead)
            break
    return json.dumps(config, indent=indent, ensure_ascii=False) + "\n"


def write_registration(path: Path, entry: dict[str, Any], force: bool = False) -> bool:
    """Add the ``pyphi`` server to the config at ``path``, keeping any others.

    Returns
    -------
    bool
        Whether the file was written. ``False`` means the entry was already
        present and identical.

    Raises
    ------
    FileExistsError
        If a different ``pyphi`` entry exists and ``force`` is not set.
    ValueError
        If the file cannot be read as a client configuration.
    """
    config, text = _read_config(path)
    servers = _servers(config, path)
    existing = servers.get("pyphi")
    if existing == entry:
        return False
    if existing is not None and not force:
        raise FileExistsError(
            f"{path} already registers a different pyphi server:\n"
            f"  existing: {json.dumps(existing)}\n"
            f"  new:      {json.dumps(entry)}\n"
            "Pass --force to replace it."
        )
    servers["pyphi"] = entry
    config["mcpServers"] = servers
    _write_text(path, _dump(config, text))
    return True


def remove_registration(path: Path) -> bool:
    """Drop the ``pyphi`` server from the config at ``path``.

    Other servers, and every other key, are left as they were. Returns whether
    anything was removed.

    Raises
    ------
    ValueError
        If the file cannot be read as a client configuration.
    """
    if not path.exists():
        return False
    config, text = _read_config(path)
    servers = _servers(config, path)
    if "pyphi" not in servers:
        return False
    del servers["pyphi"]
    if not servers:
        del config["mcpServers"]
    if not config:
        path.unlink()
    else:
        _write_text(path, _dump(config, text))
    return True


#: The two delimiters of the managed block, however their wording was edited.
_BEGIN_MARKER = re.compile(r"<!--\s*pyphi:begin\b.*?-->")
_END_MARKER = re.compile(r"<!--\s*pyphi:end\b.*?-->")
_IMPORT_MARKER = re.compile(r"<!--\s*pyphi:import\b.*?-->")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _locate_block(text: str, path: Path) -> tuple[int, int] | None:
    """Find the managed block in the text of ``path``.

    Returns
    -------
    tuple of int or None
        The offsets at which the block starts and ends, delimiters included,
        or None if the text holds no block.

    Raises
    ------
    ValueError
        If the text holds the remains of a block: a delimiter without its
        partner, more than one of either, or the two in the wrong order.
        Where a block ends cannot then be known, and replacing or removing
        the text between two guessed delimiters could delete text the user
        wrote.
    """
    begins, ends = text.count("pyphi:begin"), text.count("pyphi:end")
    if begins == 0 and ends == 0:
        return None
    begin = _BEGIN_MARKER.search(text)
    end = _END_MARKER.search(text, begin.end()) if begin is not None else None
    if begins != 1 or ends != 1 or begin is None or end is None:
        raise ValueError(
            f"{path} holds a damaged PyPhi block: {begins} begin marker"
            f"{'' if begins == 1 else 's'} (`<!-- pyphi:begin … -->`) and "
            f"{ends} end marker{'' if ends == 1 else 's'} (`{BLOCK_END}`), "
            "where an intact block has one of each, the begin marker first. "
            "Nothing was changed, because the end of the block is unknown "
            "and replacing or removing it could delete text of yours. "
            "Restore the missing marker, or delete what is left of the block "
            "by hand, and run the command again."
        )
    return begin.start(), end.end()


def write_block(path: Path) -> bool:
    """Write the instruction block to ``path``, replacing an earlier one.

    Content outside the delimiters is preserved exactly, so a later install
    refreshes the block without touching anything the user wrote around it.

    Returns
    -------
    bool
        Whether the file was written. ``False`` means it already held the
        current block.

    Raises
    ------
    ValueError
        If the file holds a damaged block (see :func:`_locate_block`).
    """
    text = _read(path)
    span = _locate_block(text, path)
    if span is None:
        body = f"{text.rstrip()}\n\n{block()}\n" if text.strip() else f"{block()}\n"
    else:
        body = f"{text[: span[0]]}{block()}{text[span[1] :]}"
    if body == text:
        return False
    _write_text(path, body)
    return True


def remove_block(path: Path) -> bool:
    """Remove the instruction block from ``path``.

    Deletes the file if nothing but the block was in it. Returns whether
    anything was removed.

    Raises
    ------
    ValueError
        If the file holds a damaged block (see :func:`_locate_block`).
    """
    if not path.exists():
        return False
    text = _read(path)
    span = _locate_block(text, path)
    if span is None:
        return False
    remainder = f"{text[: span[0]]}{text[span[1] :]}"
    if remainder.strip():
        _write_text(path, remainder.strip() + "\n")
    else:
        path.unlink()
    return True


def needs_claude_import(path: Path) -> bool:
    """Whether :func:`ensure_claude_import` would write to ``path``."""
    if path.is_symlink():
        # Already bridged, by the other documented mechanism.
        return False
    return not any(line.strip() == CLAUDE_IMPORT for line in _read(path).splitlines())


#: What the installer puts at the top of ``CLAUDE.md``.
_ADDED_IMPORT = f"{CLAUDE_IMPORT}\n{CLAUDE_IMPORT_MARKER}\n"


def ensure_claude_import(path: Path) -> bool:
    """Make sure Claude Code loads the instruction file.

    Claude Code reads ``CLAUDE.md`` and not ``AGENTS.md``, so the block is
    reached through the ``@AGENTS.md`` import. A symlink also works but needs
    Administrator privileges or Developer Mode on Windows. Returns whether the
    file was written.

    Notes
    -----
    A file that already imports ``AGENTS.md`` is left as it is. Where the
    import is added, :data:`CLAUDE_IMPORT_MARKER` goes on the line under it,
    which is how :func:`remove_claude_import` knows the line is not the
    user's own.

    References
    ----------
    https://code.claude.com/docs/en/memory
    """
    if not needs_claude_import(path):
        return False
    body = f"{_ADDED_IMPORT}\n{_read(path)}" if path.exists() else _ADDED_IMPORT
    _write_text(path, body)
    return True


def remove_claude_import(path: Path) -> bool:
    """Drop the ``@AGENTS.md`` import that :func:`ensure_claude_import` added.

    Only an import that carries :data:`CLAUDE_IMPORT_MARKER` is removed, with
    the marker. An import without one was written by the user, or by a PyPhi
    that did not mark its own, and is left in place. The file is deleted if
    the installer created it and nothing else has been added since.

    Returns
    -------
    bool
        Whether anything was removed.
    """
    if not path.exists() or path.is_symlink():
        return False
    text = _read(path)
    if text == _ADDED_IMPORT:
        path.unlink()
        return True
    if text.startswith(f"{_ADDED_IMPORT}\n"):
        # As written in front of a file that was already there: what follows
        # the separating blank line is that file, unchanged.
        _write_text(path, text[len(_ADDED_IMPORT) + 1 :])
        return True
    # The lines were moved or reworded. Remove the marker line, and the import
    # if it is still directly above it.
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if _IMPORT_MARKER.fullmatch(line.strip()):
            above = index > 0 and lines[index - 1].strip() == CLAUDE_IMPORT
            kept = lines[: index - 1 if above else index] + lines[index + 1 :]
            if "".join(kept).strip():
                _write_text(path, "".join(kept))
            else:
                path.unlink()
            return True
    return False


def has_unmarked_import(path: Path) -> bool:
    """Whether ``path`` imports ``AGENTS.md`` on a line the installer does not
    claim, which ``uninstall`` therefore leaves in place."""
    if not path.exists() or path.is_symlink():
        return False
    lines = _read(path).splitlines()
    return any(
        line.strip() == CLAUDE_IMPORT
        and not (
            index + 1 < len(lines) and _IMPORT_MARKER.fullmatch(lines[index + 1].strip())
        )
        for index, line in enumerate(lines)
    )


def writes_project_files(scope: str, client: str) -> bool:
    """Whether a registration comes with files in the project directory.

    Only a project-scoped Claude Code registration does. A user-scoped one,
    and Claude Desktop's, apply to every session and belong to no project, so
    they write no instruction block.
    """
    return scope == "project" and client == "claude-code"


def _require_directory(directory: Path) -> None:
    if not directory.is_dir():
        raise ValueError(
            f"{directory} is not an existing directory. Nothing was changed; "
            "create it first, or check --directory for a typing error."
        )


def install(
    directory: Path,
    *,
    scope: str = "project",
    client: str = "claude-code",
    spec: str | None = None,
    force: bool = False,
) -> list[str]:
    """Register the server and write the instruction block.

    Returns
    -------
    list of str
        One line per action taken, for reporting. A single line beginning
        ``already up to date`` when nothing needed to change.

    Raises
    ------
    FileExistsError
        If the client already registers a different ``pyphi`` server and
        ``force`` is not set.
    ValueError
        If ``directory`` does not exist, the client's configuration cannot
        be read, or the instruction file holds a damaged block.

    Notes
    -----
    Everything that can be refused is checked before anything is written, so
    a refusal leaves every file as it was. The instruction block and the
    Claude Code import are written only for a project-scoped Claude Code
    registration (see :func:`writes_project_files`).
    """
    directory = Path(directory)
    project = writes_project_files(scope, client)
    path = config_path(directory, scope, client)
    entry = registration(spec)
    instructions = directory / INSTRUCTIONS_FILE
    claude = directory / CLAUDE_FILE
    if project:
        _require_directory(directory)
        _locate_block(_read(instructions), instructions)
    _servers(_read_config(path)[0], path)

    actions: list[str] = []
    changed = write_registration(path, entry, force=force)
    if changed:
        actions.append(f"registered the pyphi server in {path}")
    else:
        actions.append(f"{path} already registers this server")
    if not project:
        if not changed:
            return [f"already up to date: {path} registers this server"]
        actions.append(
            "wrote no instruction block: this registration applies to every "
            "session, not to one project. Run `pyphi-mcp install` inside a "
            "project to write the PyPhi block to its "
            f"{INSTRUCTIONS_FILE}."
        )
        return actions

    if write_block(instructions):
        changed = True
        actions.append(f"wrote the PyPhi block to {instructions}")
    else:
        actions.append(f"{instructions} already holds the current PyPhi block")
    if ensure_claude_import(claude):
        changed = True
        actions.append(f"added `{CLAUDE_IMPORT}` to {claude} so Claude Code reads it")
    if not changed:
        return [
            f"already up to date: {path} registers this server and "
            f"{instructions} holds the current PyPhi block"
        ]
    return actions


def uninstall(
    directory: Path, *, scope: str = "project", client: str = "claude-code"
) -> list[str]:
    """Undo :func:`install`, leaving everything it did not write untouched.

    Returns
    -------
    list of str
        One line per action taken, empty when there was nothing to remove.

    Raises
    ------
    ValueError
        If ``directory`` does not exist, the client's configuration cannot
        be read, or the instruction file holds a damaged block. Nothing is
        changed in any of these cases.
    """
    directory = Path(directory)
    project = writes_project_files(scope, client)
    path = config_path(directory, scope, client)
    instructions = directory / INSTRUCTIONS_FILE
    claude = directory / CLAUDE_FILE
    if project:
        _require_directory(directory)
        _locate_block(_read(instructions), instructions)
    _servers(_read_config(path)[0], path)

    actions: list[str] = []
    if remove_registration(path):
        actions.append(f"removed the pyphi server from {path}")
    if not project:
        if "pyphi:begin" in _read(instructions):
            actions.append(
                f"left the PyPhi block in {instructions}: it belongs to a "
                "project-scoped install. Run `pyphi-mcp uninstall` there "
                "without --scope or --client to remove it."
            )
        return actions
    if remove_block(instructions):
        actions.append(f"removed the PyPhi block from {instructions}")
    if remove_claude_import(claude):
        actions.append(f"removed `{CLAUDE_IMPORT}` from {claude}")
    elif actions and has_unmarked_import(claude):
        actions.append(
            f"left `{CLAUDE_IMPORT}` in {claude}: the line carries no PyPhi "
            "marker, so it may be yours. Delete it by hand if it is not."
        )
    return actions


def unregistered_agents(
    names: list[str], paths: list[Path], client: str, spec: str | None = None
) -> list[str]:
    """Say which agents hold the PyPhi skill without the server it drives.

    The installer registers the server with Claude Code or Claude Desktop
    only. Another agent that was given the skill is told to use tools its
    client has not been told how to start.

    Returns
    -------
    list of str
        One note naming those agents and the launch command to register
        with them, or nothing where there is no such agent.
    """
    registered = "claude-code" if client == "claude-code" else None
    holding = [
        target.display
        for target in agents.resolve(names, paths)
        if target.name in agents.AGENTS
        and target.name != registered
        and any(
            (target.path / skill / agents.SENTINEL).is_file()
            for skill in agents.skill_names()
        )
    ]
    if not holding:
        return []
    entry = registration(spec)
    command = shlex.join([entry["command"], *entry["args"]])
    return [
        f"note: {' and '.join(holding)} got the PyPhi skill but no server "
        "registration; this command registers the server with Claude Code "
        "and Claude Desktop only. Until the server is added to that agent's "
        "own MCP configuration, the tools the skill describes are not "
        f"available there. The launch command to register is: {command}"
    ]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        choices=("project", "user"),
        default="project",
        help="project (default) writes to this directory; user, to every session",
    )
    parser.add_argument(
        "--client",
        choices=("claude-code", "claude-desktop"),
        default="claude-code",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path.cwd(),
        help=(
            "the project directory, which must exist (default: the working "
            "directory); unused with --scope user and --client claude-desktop"
        ),
    )
    parser.add_argument(
        "--agent",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "install skills for this agent whether or not it was detected "
            f"({', '.join(agents.AGENTS)}); repeatable"
        ),
    )
    parser.add_argument(
        "--agent-path",
        action="append",
        default=[],
        type=Path,
        metavar="DIR",
        help="a skills directory to write to; repeatable",
    )


def build_parser() -> argparse.ArgumentParser:
    """The ``pyphi-mcp`` command line. With no subcommand, the server runs."""
    parser = argparse.ArgumentParser(
        prog="pyphi-mcp",
        description=(
            "Run the PyPhi Model Context Protocol server, or set it up in a "
            "project. With no subcommand, the server runs over stdio."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    install_parser = sub.add_parser(
        "install", help="register the server and write the PyPhi instruction block"
    )
    _add_common(install_parser)
    install_parser.add_argument(
        "--from",
        dest="spec",
        default=None,
        help=(
            "launch through `uvx` with this package specification, instead of "
            "through the interpreter running this command"
        ),
    )
    install_parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="write nothing; print the registration and the block instead",
    )
    install_parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing, different pyphi registration",
    )
    skills = install_parser.add_mutually_exclusive_group()
    skills.add_argument(
        "--skills",
        dest="skills",
        action="store_true",
        default=None,
        help="install the agent skills without asking",
    )
    skills.add_argument(
        "--no-skills",
        dest="skills",
        action="store_false",
        help="do not install the agent skills",
    )
    iit_expert = install_parser.add_mutually_exclusive_group()
    iit_expert.add_argument(
        "--iit-expert",
        dest="iit_expert",
        action="store_true",
        default=None,
        help="install the IIT Expert plugin (skill + connector) without asking",
    )
    iit_expert.add_argument(
        "--no-iit-expert",
        dest="iit_expert",
        action="store_false",
        help="do not install the IIT Expert plugin",
    )

    uninstall_parser = sub.add_parser(
        "uninstall", help="remove what install wrote, leaving the rest alone"
    )
    _add_common(uninstall_parser)
    return parser


def run(args: argparse.Namespace) -> int:
    """Carry out an ``install`` or ``uninstall`` and report what happened."""
    try:
        if args.command == "install":
            if args.print_only:
                config = {"mcpServers": {"pyphi": registration(args.spec)}}
                print(f"{config_path(args.directory, args.scope, args.client)}:")
                print(json.dumps(config, indent=2, ensure_ascii=False))
                if writes_project_files(args.scope, args.client):
                    print(f"\n{args.directory / INSTRUCTIONS_FILE}:")
                    print(block())
                    claude = args.directory / CLAUDE_FILE
                    if needs_claude_import(claude):
                        print(f"\n{claude}: the line `{CLAUDE_IMPORT}`, for Claude Code")
                lines: list[str] = []
                if args.skills is not False:
                    lines += agents.describe(names=args.agent, paths=args.agent_path)
                if args.iit_expert is not False:
                    lines += agents.describe_plugin(
                        names=args.agent, paths=args.agent_path
                    )
                for line in lines:
                    print(f"\n{line}")
                return 0
            actions = install(
                args.directory,
                scope=args.scope,
                client=args.client,
                spec=args.spec,
                force=args.force,
            )
            actions += agents.install_step(
                skills=args.skills, names=args.agent, paths=args.agent_path
            )
            actions += agents.plugin_step(
                plugin=args.iit_expert, names=args.agent, paths=args.agent_path
            )
            actions += unregistered_agents(
                args.agent, args.agent_path, args.client, args.spec
            )
        else:
            actions = uninstall(args.directory, scope=args.scope, client=args.client)
            actions += agents.remove_step(names=args.agent, paths=args.agent_path)
            actions = actions or ["nothing to remove"]
            actions += agents.plugin_removal_hint(
                names=args.agent, paths=args.agent_path
            )
    except (FileExistsError, RuntimeError, ValueError) as error:
        print(error)
        return 1
    for action in actions:
        print(action)
    return 0
