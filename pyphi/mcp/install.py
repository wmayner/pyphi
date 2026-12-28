# pyright: strict
"""Setting up the PyPhi server in a project, for the ``pyphi-mcp install`` command.

The command registers the server with a client, which is the application that the
assistant runs in, such as Claude Code. In a project, it also adds a block of text to
``AGENTS.md``, the file with instructions for assistants. The block has the facts about
PyPhi that an assistant most often gets wrong. The server sends these facts too, but some
clients do not show them to the assistant, and an assistant that uses PyPhi in a shell
never receives them. ``pyphi-mcp uninstall`` reverses these changes.

Claude Code and Codex have commands for registering a server, which are run here. Claude
Desktop has none, so the server is added to its configuration file.

This module does not need the ``mcp`` extra.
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyphi.mcp import agents

#: The clients that have commands for registering a server, and the name of the program.
PROGRAMS = {"claude-code": "claude", "codex": "codex"}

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
    """Return the block of text about PyPhi, with the markers around it."""
    return f"{BLOCK_BEGIN}\n{BLOCK_BODY}\n{BLOCK_END}"


def launch_command(spec: str | None = None) -> list[str]:
    """Return the command with which a client starts the server.

    Parameters
    ----------
    spec : str, optional
        A package specification, such as
        ``"pyphi[mcp] @ git+https://github.com/wmayner/pyphi.git@main"``. The client then
        starts the server with ``uvx``, which installs that package. By default, it
        starts the server with the Python interpreter that is running now.

    Raises
    ------
    RuntimeError
        If ``spec`` is not given and the interpreter belongs to a temporary environment,
        as created by ``uvx`` or ``uv run --with``. The client would not find it later.

    Notes
    -----
    With ``spec``, the client can start a different version of PyPhi than the one that is
    installed here, and may need a network connection to do so.
    """
    if spec is not None:
        return ["uvx", "--from", spec, "pyphi-mcp"]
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
    return [sys.executable, "-m", "pyphi.mcp"]


def json_entry(command: list[str]) -> dict[str, Any]:
    """Return a command in the form that clients have in their JSON files."""
    return {"command": command[0], "args": command[1:]}


def _command(client: str, action: str, scope: str, *rest: str) -> list[str]:
    """Return the client's command that adds or removes the server."""
    option = ["--scope", scope] if client == "claude-code" else []
    return [PROGRAMS[client], "mcp", action, *option, "pyphi", *rest]


def _registered(client: str, directory: Path) -> str | None:
    """Return what a client says about its server named ``pyphi``, if it has one."""
    try:
        return agents.execute([PROGRAMS[client], "mcp", "get", "pyphi"], directory)
    except RuntimeError:
        return None


def _scope_and_command(entry: str) -> tuple[str, str]:
    """Return the scope and the command in what :func:`_registered` returns.

    Both clients write one property on each line, such as ``Args: -m pyphi.mcp``. For
    Codex, which has no scopes, the scope is empty.
    """
    lines = (line.partition(":") for line in entry.splitlines())
    found = {name.strip().lower(): value.strip() for name, _, value in lines}
    scope = found.get("scope", "").partition(" ")[0].lower()
    return scope, f"{found.get('command')} {found.get('args')}"


def _other_server(where: str, entry: str) -> FileExistsError:
    return FileExistsError(
        f"{where} already has a different server named pyphi:\n{entry.strip()}\n"
        "Pass --force to replace it."
    )


def register(
    client: str,
    scope: str | None,
    directory: Path,
    command: list[str],
    force: bool = False,
) -> str:
    """Register the server with Claude Code or Codex, with the client's own command.

    Parameters
    ----------
    client : {"claude-code", "codex"}
        The application.
    scope : {"local", "project", "user"} or None
        For Claude Code, whether the server is for the user in this project, for everyone
        who uses the project, or for the user in all projects. ``None`` means the first,
        unless this server is already there in another scope. Codex has one list of
        servers, for all projects.
    directory : Path
        The project.
    command : list of str
        How to start the server, from :func:`launch_command`.
    force : bool, optional
        Whether to replace a different server of the same name. Default False.

    Returns
    -------
    str
        What was done.

    Raises
    ------
    FileExistsError
        If there is a different server of the same name and ``force`` is False.
    RuntimeError
        If the client's program is missing or its command fails. The message has the
        command, for the user to run.
    """
    name = agents.AGENTS[client][1]
    target = scope or "local"
    add = _command(client, "add", target, "--", *command)
    try:
        present = _registered(client, directory)
        if present is not None:
            where, launched = _scope_and_command(present)
            same = launched == " ".join(command)
            if same and (not where or scope in (None, where)):
                return f"{name} already has this server"
            if not same and not force:
                raise _other_server(name, present)
            if force:
                # This fails if the other server has another scope, where it stays.
                with contextlib.suppress(RuntimeError):
                    agents.execute(_command(client, "remove", target), directory)
        agents.execute(add, directory)
    except (FileNotFoundError, RuntimeError) as error:
        if "already exists" in str(error):
            # In this scope, while the entry that the client showed has another one.
            raise FileExistsError(f"{error}. Pass --force to replace it.") from None
        raise RuntimeError(
            f"could not register the server with {name} ({error}). "
            f"Run this in {directory}:\n{shlex.join(add)}"
        ) from None
    return f"registered the server with {name}"


def unregister(client: str, scope: str, directory: Path) -> list[str]:
    """Remove the server from Claude Code or Codex, with the client's own command.

    The parameters are those of :func:`register`.

    Returns
    -------
    list of str
        What was done. Empty if there was no server named ``pyphi``.

    Raises
    ------
    RuntimeError
        If the client's program is missing, so that it is unknown whether there is a
        server, or if its command fails, for example because the server has another
        ``scope``.
    """
    name = agents.AGENTS[client][1]
    try:
        present = _registered(client, directory)
    except FileNotFoundError as error:
        raise RuntimeError(f"could not ask {name} for the server ({error})") from None
    if present is None:
        return []
    try:
        agents.execute(_command(client, "remove", scope), directory)
    except RuntimeError as error:
        raise RuntimeError(
            f"could not remove the server from {name} ({error}). It has:\n"
            f"{present.strip()}"
        ) from None
    return [f"removed the server from {name}"]


def _write_text(path: Path, text: str) -> None:
    """Replace the contents of a file in one step.

    If the process is interrupted, the file still has its earlier contents. If ``path``
    is a symbolic link, the file that it points to is replaced. The permissions of an
    existing file are kept.
    """
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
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


def desktop_config() -> Path:
    """Return the file in which Claude Desktop has its list of servers."""
    system = platform.system()
    if system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    elif system == "Windows":
        base = Path.home() / "AppData" / "Roaming"
    else:
        base = Path.home() / ".config"
    return base / "Claude" / "claude_desktop_config.json"


def _read_desktop(path: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Return the configuration of Claude Desktop, its servers, and the file's text.

    Raises
    ------
    ValueError
        If the file is not a valid configuration.
    """
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        config: dict[str, Any] = json.loads(text) if text.strip() else {}
        servers: dict[str, Any] = config.setdefault("mcpServers", {})
        servers.get("pyphi")
    except (AttributeError, ValueError) as error:
        raise ValueError(
            f"{path} is not a valid configuration of Claude Desktop ({error}). It was "
            "not changed; repair it and run the command again."
        ) from None
    return config, servers, text


def _write_desktop(path: Path, config: dict[str, Any], original: str) -> None:
    """Write the configuration of Claude Desktop, indented like the original text."""
    indent = re.search(r"^[ \t]+(?=\S)", original, re.MULTILINE)
    text = json.dumps(config, indent=indent.group() if indent else 2, ensure_ascii=False)
    _write_text(path, text + "\n")


def register_in_desktop(command: list[str], force: bool = False) -> str:
    """Add the server to the configuration of Claude Desktop, and keep all other entries.

    Parameters
    ----------
    command : list of str
        How to start the server, from :func:`launch_command`.
    force : bool, optional
        Whether to replace a different server of the same name. Default False.

    Returns
    -------
    str
        What was done.

    Raises
    ------
    FileExistsError
        If there is a different server of the same name and ``force`` is False.
    ValueError
        If the file is not a valid configuration.
    """
    path = desktop_config()
    config, servers, text = _read_desktop(path)
    present, entry = servers.get("pyphi"), json_entry(command)
    if present == entry:
        return f"{path} already has this server"
    if present is not None and not force:
        raise _other_server(str(path), json.dumps(present, ensure_ascii=False))
    servers["pyphi"] = entry
    _write_desktop(path, config, text)
    return f"registered the server in {path}"


def unregister_in_desktop() -> list[str]:
    """Remove the server from the configuration of Claude Desktop.

    Everything else in the file is kept. If there is nothing else, the file is deleted.

    Returns
    -------
    list of str
        What was done. Empty if there was no server named ``pyphi``.

    Raises
    ------
    ValueError
        If the file is not a valid configuration.
    """
    path = desktop_config()
    config, servers, text = _read_desktop(path)
    if servers.pop("pyphi", None) is None:
        return []
    if not servers:
        del config["mcpServers"]
    if config:
        _write_desktop(path, config, text)
    else:
        path.unlink()
    return [f"removed the server from {path}"]


#: The two delimiters of the managed block, however their wording was edited.
_BEGIN_MARKER = re.compile(r"<!--\s*pyphi:begin\b.*?-->")
_END_MARKER = re.compile(r"<!--\s*pyphi:end\b.*?-->")
_IMPORT_MARKER = re.compile(r"<!--\s*pyphi:import\b.*?-->")


def _read(path: Path) -> str:
    """Return the text of a file with its line endings unchanged."""
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", newline="")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not UTF-8, and was not changed ({error})") from None


def _newline(text: str) -> str:
    """Return the line ending that a text uses."""
    return "\r\n" if "\r\n" in text else "\n"


def _locate_block(text: str, path: Path) -> tuple[int, int] | None:
    """Find the block of text about PyPhi in the text of a file.

    Returns
    -------
    tuple of int or None
        Where the block starts and ends, including its markers, or ``None`` if there is
        no block.

    Raises
    ------
    ValueError
        If a marker is missing or repeated, or if they are in the wrong order. It is then
        unknown where the block ends, and replacing it could delete text of the user's.
    """
    # A marker that lost its end still counts, but not a sentence about the markers.
    begins, ends = (
        len(re.findall(rf"<!--\s*pyphi:{name}\b", text)) for name in ("begin", "end")
    )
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
            "The file was not changed, because the end of the block is unknown "
            "and replacing or removing it could delete text of yours. "
            "Restore the missing marker, or delete what is left of the block "
            "by hand, and run the command again."
        )
    return begin.start(), end.end()


def write_block(path: Path) -> bool:
    """Add the block of text about PyPhi to a file, or update it.

    The text outside the markers of the block stays exactly as it is.

    Parameters
    ----------
    path : Path
        The file, usually ``AGENTS.md``. It is created if it does not exist.

    Returns
    -------
    bool
        Whether the file was changed. It is not if it already has the current block.

    Raises
    ------
    ValueError
        If a marker of the block is missing or repeated, so that it is unknown where the
        block ends.
    """
    text = _read(path)
    newline = _newline(text)
    written = block().replace("\n", newline)
    span = _locate_block(text, path)
    if span is None:
        body = f"{text}{newline if text else ''}{written}{newline}"
    else:
        body = f"{text[: span[0]]}{written}{text[span[1] :]}"
    if body == text:
        return False
    _write_text(path, body)
    return True


def remove_block(path: Path) -> bool:
    """Remove the block of text about PyPhi from a file.

    The rest of the text stays exactly as it is. If there is none, the file is deleted.

    Parameters
    ----------
    path : Path
        The file, usually ``AGENTS.md``.

    Returns
    -------
    bool
        Whether there was a block to remove.

    Raises
    ------
    ValueError
        If a marker of the block is missing or repeated, so that it is unknown where the
        block ends.
    """
    if not path.exists():
        return False
    text = _read(path)
    span = _locate_block(text, path)
    if span is None:
        return False
    before, after = text[: span[0]], text[span[1] :]
    newline = _newline(text)
    if not before or before.endswith(newline * 2) or after == newline:
        # A line ending above the block and one below it were added with the block.
        before, after = before.removesuffix(newline), after.removeprefix(newline)
    remainder = before + after
    if remainder.strip():
        _write_text(path, remainder)
    else:
        path.unlink()
    return True


def needs_claude_import(path: Path) -> bool:
    """Return whether :func:`ensure_claude_import` would change a file.

    Parameters
    ----------
    path : Path
        The ``CLAUDE.md`` of the project.

    Returns
    -------
    bool
        False if the file already imports ``AGENTS.md``, or if it is a symbolic link,
        which is another way to share the instructions.
    """
    if path.is_symlink():
        # Already bridged, by the other documented mechanism.
        return False
    return not any(line.strip() == CLAUDE_IMPORT for line in _read(path).splitlines())


#: What the installer puts at the top of ``CLAUDE.md``.
_ADDED_IMPORT = f"{CLAUDE_IMPORT}\n{CLAUDE_IMPORT_MARKER}\n"


def ensure_claude_import(path: Path) -> bool:
    """Make ``CLAUDE.md`` import ``AGENTS.md``, unless it already does.

    Claude Code reads ``CLAUDE.md`` and not ``AGENTS.md``, so it needs the line
    ``@AGENTS.md`` to see the block about PyPhi. A comment below the line records that
    PyPhi added it.

    Parameters
    ----------
    path : Path
        The ``CLAUDE.md`` of the project. It is created if it does not exist.

    Returns
    -------
    bool
        Whether the file was changed.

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
    """Remove the import of ``AGENTS.md`` that :func:`ensure_claude_import` added.

    An import without PyPhi's comment below it is not removed, because the user may have
    written it. If there is nothing else in the file, it is deleted.

    Parameters
    ----------
    path : Path
        The ``CLAUDE.md`` of the project.

    Returns
    -------
    bool
        Whether there was an import to remove.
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


def add_instructions(directory: Path, client: str) -> list[str]:
    """Add the block about PyPhi to ``AGENTS.md``, and make Claude Code read this file.

    Parameters
    ----------
    directory : Path
        The project.
    client : str
        The application. ``CLAUDE.md`` is changed only for ``"claude-code"``.

    Returns
    -------
    list of str
        What was done.

    Raises
    ------
    ValueError
        If ``AGENTS.md`` has a damaged block.
    """
    instructions, claude = directory / INSTRUCTIONS_FILE, directory / CLAUDE_FILE
    actions = [
        f"wrote the PyPhi block to {instructions}"
        if write_block(instructions)
        else f"{instructions} already has the current PyPhi block"
    ]
    if client == "claude-code" and ensure_claude_import(claude):
        actions.append(f"added `{CLAUDE_IMPORT}` to {claude} so Claude Code reads it")
    return actions


def remove_instructions(directory: Path) -> list[str]:
    """Remove what :func:`add_instructions` added, and nothing else.

    Parameters
    ----------
    directory : Path
        The project.

    Returns
    -------
    list of str
        What was done. Empty if there was nothing to remove.

    Raises
    ------
    ValueError
        If ``AGENTS.md`` has a damaged block.
    """
    instructions, claude = directory / INSTRUCTIONS_FILE, directory / CLAUDE_FILE
    actions: list[str] = []
    if remove_block(instructions):
        actions.append(f"removed the PyPhi block from {instructions}")
    if remove_claude_import(claude):
        actions.append(f"removed `{CLAUDE_IMPORT}` from {claude}")
    return actions


def _directory(text: str) -> Path:
    path = Path(text)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{path} is not an existing directory")
    return path


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--client",
        choices=(*PROGRAMS, "claude-desktop"),
        default="claude-code",
        help="the application to register with (default: claude-code)",
    )
    parser.add_argument(
        "--scope",
        choices=("local", "project", "user"),
        help=(
            "for Claude Code: local (default), for you in this project; project, for "
            "everyone who uses it, in the file .mcp.json; or user, for you in all "
            "projects. With user, no file of the project is changed"
        ),
    )
    parser.add_argument(
        "--directory",
        type=_directory,
        default=Path.cwd(),
        help="the project (default: the working directory)",
    )
    parser.add_argument(
        "--agent",
        action="append",
        default=[],
        choices=tuple(agents.AGENTS),
        help="install skills for this agent whether or not it was detected; repeatable",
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
    """Return the parser for the arguments of the ``pyphi-mcp`` command."""
    parser = argparse.ArgumentParser(
        prog="pyphi-mcp",
        description=(
            "Run the PyPhi Model Context Protocol server, or set it up in a "
            "project. With no subcommand, the server runs over stdio."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    install = sub.add_parser(
        "install", help="register the server and write the PyPhi instruction block"
    )
    _add_common(install)
    install.add_argument(
        "--from",
        dest="spec",
        help=(
            "launch through `uvx` with this package specification, instead of "
            "through the interpreter running this command"
        ),
    )
    install.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="write nothing; print the registration and the block instead",
    )
    install.add_argument(
        "--force",
        action="store_true",
        help="replace a different server named pyphi",
    )
    install.add_argument(
        "--skills",
        action=argparse.BooleanOptionalAction,
        help="install the agent skills, or not, without asking",
    )
    install.add_argument(
        "--iit-expert",
        action=argparse.BooleanOptionalAction,
        help="install the IIT Expert plugin (skill + connector), or not, without asking",
    )

    uninstall = sub.add_parser(
        "uninstall", help="remove what install wrote, leaving the rest alone"
    )
    _add_common(uninstall)
    return parser


def _changes_project(args: argparse.Namespace) -> bool:
    """Return whether ``AGENTS.md`` and ``CLAUDE.md`` belong to what is set up."""
    return args.client != "claude-desktop" and args.scope != "user"


def _plan(args: argparse.Namespace) -> list[str]:
    """Return what ``pyphi-mcp install`` would do."""
    command = launch_command(args.spec)
    entry = {"mcpServers": {"pyphi": json_entry(command)}}
    entry = json.dumps(entry, indent=2, ensure_ascii=False)
    if args.client in PROGRAMS:
        add = _command(args.client, "add", args.scope or "local", "--", *command)
        lines = [
            f"In {args.directory}:\n{shlex.join(add)}",
            f"The same for other applications:\n{entry}",
        ]
    else:
        lines = [f"{desktop_config()}:\n{entry}"]
    if _changes_project(args):
        lines.append(f"{args.directory / INSTRUCTIONS_FILE}:\n{block()}")
        claude = args.directory / CLAUDE_FILE
        if args.client == "claude-code" and needs_claude_import(claude):
            lines.append(f"{claude}: the line `{CLAUDE_IMPORT}`, for Claude Code")
    if args.skills is not False:
        lines += agents.describe(names=args.agent, paths=args.agent_path)
    if args.iit_expert is not False:
        lines += agents.describe_plugin(names=args.agent, paths=args.agent_path)
    return lines


def _install_steps(args: argparse.Namespace) -> list[Callable[[], list[str]]]:
    def server() -> list[str]:
        command = launch_command(args.spec)
        if args.client in PROGRAMS:
            return [
                register(args.client, args.scope, args.directory, command, args.force)
            ]
        return [register_in_desktop(command, args.force)]

    def instructions() -> list[str]:
        if not _changes_project(args):
            return []
        return add_instructions(args.directory, args.client)

    return [
        server,
        instructions,
        lambda: agents.install_step(
            skills=args.skills, names=args.agent, paths=args.agent_path
        ),
        lambda: agents.plugin_step(
            plugin=args.iit_expert, names=args.agent, paths=args.agent_path
        ),
    ]


def _uninstall_steps(args: argparse.Namespace) -> list[Callable[[], list[str]]]:
    def server() -> list[str]:
        if args.client in PROGRAMS:
            return unregister(args.client, args.scope or "local", args.directory)
        return unregister_in_desktop()

    def instructions() -> list[str]:
        return remove_instructions(args.directory) if _changes_project(args) else []

    return [
        server,
        instructions,
        lambda: agents.remove_step(names=args.agent, paths=args.agent_path),
        lambda: agents.plugin_removal_hint(names=args.agent, paths=args.agent_path),
    ]


def run(args: argparse.Namespace) -> int:
    """Carry out ``pyphi-mcp install`` or ``uninstall``, and print what was done.

    If one step fails, the others are still carried out.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments, from :func:`build_parser`.

    Returns
    -------
    int
        The exit status: 0 for success, or 1 if a step failed. Its message is printed.
        If the user interrupts a step with Ctrl-C, the others are left out, and the
        status is 130.
    """
    if args.command == "install" and args.print_only:
        steps = [lambda: ["\n\n".join(_plan(args))]]
    elif args.command == "install":
        steps = _install_steps(args)
    else:
        steps = _uninstall_steps(args)
    status, printed = 0, False
    for step in steps:
        try:
            lines = step()
        except KeyboardInterrupt:
            print("\nstopped")
            return 130
        except (OSError, RuntimeError, ValueError) as error:
            lines, status = [str(error)], 1
        for line in lines:
            print(line, flush=True)
            printed = True
    if not printed:
        print("nothing to remove")
    return status
