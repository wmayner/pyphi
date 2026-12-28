# pyright: strict
"""Setting up the PyPhi server in a project, for the ``pyphi-mcp install`` command.

The command registers the server with a client, which is the application that the
assistant runs in, such as Claude Code. In a project, it also adds a block of text to
``AGENTS.md``, the file with instructions for assistants. The block has the facts about
PyPhi that an assistant most often gets wrong. The server sends these facts too, but some
clients do not show them to the assistant, and an assistant that uses PyPhi in a shell
never receives them. ``pyphi-mcp uninstall`` reverses these changes.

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
    """Return the block of text about PyPhi, with the markers around it."""
    return f"{BLOCK_BEGIN}\n{BLOCK_BODY}\n{BLOCK_END}"


def registration(spec: str | None = None) -> dict[str, Any]:
    """Return the entry that tells a client how to start the server.

    Parameters
    ----------
    spec : str, optional
        A package specification, such as
        ``"pyphi[mcp] @ git+https://github.com/wmayner/pyphi.git@main"``. The client then
        starts the server with ``uvx``, which installs that package. By default, it
        starts the server with the Python interpreter that is running now.

    Returns
    -------
    dict
        The command and its arguments, as ``"command"`` and ``"args"``.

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
    """Return the path of the file in which a client keeps its list of servers.

    Parameters
    ----------
    directory : Path
        The project. It is only used for Claude Code with ``scope="project"``.
    scope : {"project", "user"}
        Whether the server is for this project or for all projects of the user.
    client : {"claude-code", "claude-desktop"}
        The application. Claude Desktop has one file per user, whatever the ``scope``.

    Returns
    -------
    Path
        The file. It may not exist yet.

    Raises
    ------
    ValueError
        If ``scope`` or ``client`` is not one of these values.
    """
    if scope not in ("project", "user"):
        raise ValueError(f"scope must be 'project' or 'user', not {scope!r}")
    if client == "claude-code":
        return (
            directory / ".mcp.json"
            if scope == "project"
            else Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home())
            / ".claude.json"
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


def _read_config(path: Path) -> tuple[dict[str, Any], str]:
    """Read the JSON configuration of a client.

    Returns
    -------
    tuple
        The configuration and the text of the file. A missing or empty file gives an
        empty configuration.

    Raises
    ------
    ValueError
        If the file is not valid JSON or does not contain an object.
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
    """Return the name that JSON has for the type of a value."""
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
    """Return the ``mcpServers`` object of a configuration, or an empty one.

    Raises
    ------
    ValueError
        If ``mcpServers`` is not an object.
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
    """Return a configuration as JSON text, indented like the original text."""
    indent: int | str = 2
    for line in original.splitlines():
        body = line.lstrip(" \t")
        if body and len(body) < len(line):
            lead = line[: len(line) - len(body)]
            indent = lead if "\t" in lead else len(lead)
            break
    return json.dumps(config, indent=indent, ensure_ascii=False) + "\n"


def write_registration(path: Path, entry: dict[str, Any], force: bool = False) -> bool:
    """Add the PyPhi server to a client's configuration file, and keep all other entries.

    Parameters
    ----------
    path : Path
        The configuration file. It is created if it does not exist.
    entry : dict
        The entry for the server, from :func:`registration`.
    force : bool, optional
        Whether to replace an existing entry for PyPhi that is different. Default False.

    Returns
    -------
    bool
        Whether the file was changed. It is not if it already has the same entry.

    Raises
    ------
    FileExistsError
        If the file has a different entry for PyPhi and ``force`` is False.
    ValueError
        If the file is not a valid configuration.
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
    """Remove the PyPhi server from a client's configuration file.

    Everything else in the file is kept. If there is nothing else, the file is deleted.

    Parameters
    ----------
    path : Path
        The configuration file.

    Returns
    -------
    bool
        Whether there was an entry to remove.

    Raises
    ------
    ValueError
        If the file is not a valid configuration.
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
    """Return the text of a file with its line endings unchanged."""
    return path.read_text(encoding="utf-8", newline="") if path.exists() else ""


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
            "Nothing was changed, because the end of the block is unknown "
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
        gap = newline * (0 if not text else 1 if text.endswith("\n") else 2)
        body = f"{text}{gap}{written}{newline}"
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
    if not before or before.endswith(newline * 2):
        # The blank line above the block and the line ending below it were added
        # with the block.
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


def has_unmarked_import(path: Path) -> bool:
    """Return whether ``CLAUDE.md`` imports ``AGENTS.md`` without PyPhi's comment.

    ``pyphi-mcp uninstall`` leaves such an import in place.

    Parameters
    ----------
    path : Path
        The ``CLAUDE.md`` of the project.
    """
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
    """Return whether :func:`install` changes ``AGENTS.md`` and ``CLAUDE.md``.

    It does so only for Claude Code with ``scope="project"``. Other registrations are for
    all projects of the user.

    Parameters
    ----------
    scope : {"project", "user"}
        As for :func:`config_path`.
    client : {"claude-code", "claude-desktop"}
        As for :func:`config_path`.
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
    """Register the server with a client, and add the block about PyPhi to a project.

    ``AGENTS.md`` and ``CLAUDE.md`` are changed only for Claude Code with
    ``scope="project"``. The skills and the plugin that ``pyphi-mcp install`` offers are
    installed by :mod:`pyphi.mcp.agents`.

    Parameters
    ----------
    directory : Path
        The project.
    scope : {"project", "user"}, optional
        Whether the server is for this project (the default) or for all projects of the
        user.
    client : {"claude-code", "claude-desktop"}, optional
        The application to register with. The default is ``"claude-code"``.
    spec : str, optional
        A package specification for starting the server with ``uvx``, as for
        :func:`registration`. By default, the current Python interpreter is used.
    force : bool, optional
        Whether to replace an existing entry for PyPhi that is different. Default False.

    Returns
    -------
    list of str
        What was done, one line for each step. If nothing had to be changed, a single
        line that says so.

    Raises
    ------
    FileExistsError
        If the client has a different entry for PyPhi and ``force`` is False.
    RuntimeError
        If ``spec`` is not given and the current environment is a temporary one.
    ValueError
        If the project does not exist, the client's configuration is not valid, or a
        marker of an existing block is missing or repeated.

    Notes
    -----
    All of these errors are raised before any file is changed.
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
    """Remove what :func:`install` added, and nothing else.

    Parameters
    ----------
    directory : Path
        The project.
    scope : {"project", "user"}, optional
        The ``scope`` that was given to :func:`install`. Default ``"project"``.
    client : {"claude-code", "claude-desktop"}, optional
        The ``client`` that was given to :func:`install`. Default ``"claude-code"``.

    Returns
    -------
    list of str
        What was done, one line for each step. Empty if there was nothing to remove.

    Raises
    ------
    ValueError
        If the project does not exist, the client's configuration is not valid, or a
        marker of the block is missing or repeated. No file is changed then.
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
        if _BEGIN_MARKER.search(_read(instructions)):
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
    """Return a note about agents that have the PyPhi skill but not the server.

    :func:`install` registers the server only with Claude Code or Claude Desktop. The
    skill of another agent then describes tools that it does not have, until the user
    adds the server to that agent.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`pyphi.mcp.agents.resolve`.
    client : {"claude-code", "claude-desktop"}
        The application with which the server is registered.
    spec : str, optional
        As for :func:`registration`.

    Returns
    -------
    list of str
        One line that names the agents and gives the command to register with them. Empty
        if there are no such agents.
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
    """Carry out ``pyphi-mcp install`` or ``uninstall``, and print what was done.

    Parameters
    ----------
    args : argparse.Namespace
        The arguments, from :func:`build_parser`.

    Returns
    -------
    int
        The exit status: 0 for success, or 1 for an error, whose message is printed.
    """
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
