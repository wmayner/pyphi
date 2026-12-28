# pyright: strict
"""Installing the PyPhi skill and the IIT Expert plugin for coding agents.

A skill is a set of instructions that a coding agent reads when a task calls for them.
The functions here copy PyPhi's skill to the skills directory of each agent: Claude Code,
Codex or Cursor. They also install the IIT Expert plugin, which is about the theory, by
running each agent's own commands for that. ``pyphi-mcp install`` calls them after it has
registered the server (see :mod:`pyphi.mcp.install`).

This module does not need the ``mcp`` extra.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from importlib import resources
from pathlib import Path

from pyphi.mcp import content

#: Agent name mapped to the directory probed under the home directory and the
#: name shown to the user. An agent keeps its skills in ``<probe>/skills``.
AGENTS: dict[str, tuple[str, str]] = {
    "claude-code": (".claude", "Claude Code"),
    "codex": (".codex", "Codex"),
    "cursor": (".cursor", "Cursor"),
}

#: Environment variables that move an agent's directory out of the home directory.
MOVED_BY: dict[str, str] = {"claude-code": "CLAUDE_CONFIG_DIR", "codex": "CODEX_HOME"}

#: The name of PyPhi's skill, and of the directory that it gets.
SKILL = "pyphi"

#: Written inside the installed skill, holding the PyPhi version that wrote it. Removal
#: touches only a directory with this file, so a skill of the same name that the user
#: wrote is left alone.
SENTINEL = ".pyphi-skill"

#: Agents whose skills directory Cursor also reads, so writing to Cursor's own
#: directory as well would load every skill twice there.
CURSOR_READS: frozenset[str] = frozenset({"claude-code", "codex"})

#: The IIT Expert plugin: the ``iit-expert`` skill and the connector to the
#: IIT literature at ``mcp.learniit.org``, published for Claude Code, Codex and
#: Cursor from one repository.
PLUGIN = "iit-expert@iit-expert"
PLUGIN_REPOSITORY = "wmayner/iit-expert-plugin"
INSTALL_PAGE = "https://learniit.org/install"

#: Seconds that a command of an agent may take; adding a marketplace clones it.
COMMAND_TIMEOUT = 120

#: Agent name mapped to the commands that install the plugin, run in order.
#: Both agents treat a repeat as success, so running ``install`` again is safe.
PLUGIN_COMMANDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "claude-code": (
        ("claude", "plugin", "marketplace", "add", PLUGIN_REPOSITORY),
        ("claude", "plugin", "install", PLUGIN),
    ),
    "codex": (
        ("codex", "plugin", "marketplace", "add", PLUGIN_REPOSITORY),
        ("codex", "plugin", "add", PLUGIN),
    ),
}

#: Agent name mapped to the command that removes the plugin.
PLUGIN_REMOVAL: dict[str, tuple[str, ...]] = {
    "claude-code": ("claude", "plugin", "uninstall", PLUGIN),
    "codex": ("codex", "plugin", "remove", PLUGIN),
}

#: Agent name mapped to the file, under its probe directory, in which the agent
#: records the plugins it has installed.
PLUGIN_REGISTRY: dict[str, str] = {
    "claude-code": "plugins/installed_plugins.json",
    "codex": "config.toml",
}

#: Why nothing was installed, although the user asked for it.
_NOBODY = (
    "found no folder of Claude Code, Codex or Cursor. Name the one to install for with "
    "`--agent`"
)

#: Cursor installs plugins from its settings rather than a command line.
CURSOR_STEPS = (
    f"in Cursor, open Customize > From GitHub Repository and enter {PLUGIN_REPOSITORY}"
)


@dataclass(frozen=True)
class Target:
    """A coding agent and the directory in which it looks for skills.

    Attributes
    ----------
    name : str
        The name of the agent, which is a key of :data:`AGENTS`. For a directory that the
        user gave, its path.
    display : str
        The name to show to the user.
    path : Path
        The directory for the skills.
    """

    name: str
    display: str
    path: Path


def _directory(name: str) -> Path:
    """Return the directory in which an agent keeps its settings and skills."""
    moved = os.environ.get(MOVED_BY.get(name, ""))
    return Path(moved) if moved else Path.home() / AGENTS[name][0]


def resolve(names: list[str], paths: list[Path]) -> list[Target]:
    """Return the agents that the user named, or all installed ones if none were named.

    An agent counts as installed if its directory exists, such as ``~/.claude``.

    Parameters
    ----------
    names : list of str
        Agents that the user named, as keys of :data:`AGENTS`. They do not have to be
        installed.
    paths : list of Path
        Skills directories of other agents that the user named.

    Returns
    -------
    list of Target
        The agents, followed by one for each directory.
    """
    if not names and not paths:
        names = [name for name in AGENTS if _directory(name).is_dir()]
    return [
        *(Target(name, AGENTS[name][1], _directory(name) / "skills") for name in names),
        *(Target(str(path), str(path), path) for path in paths),
    ]


def _split_cursor(
    targets: list[Target], explicit: bool
) -> tuple[list[Target], Target | None]:
    """Leave out Cursor if it finds the skill in another agent's directory.

    Cursor also reads the skills of Claude Code and Codex, and would otherwise have the
    skill twice. If the user named Cursor (``explicit``), it is not left out.

    Returns
    -------
    tuple of list and (Target or None)
        The agents to write to, and Cursor if it is installed and reads the skill of
        another one. An earlier copy in its own directory should then be removed.
    """
    if not {target.name for target in targets} & CURSOR_READS:
        return targets, None
    if not explicit:
        targets = [target for target in targets if target.name != "cursor"]
    (cursor,) = resolve(["cursor"], [])
    left_out = cursor not in targets and cursor.path.parent.is_dir()
    return targets, cursor if left_out else None


def _written_by_pyphi(skill: Path) -> bool:
    """Return whether PyPhi created this skill. It never creates a link."""
    return (skill / SENTINEL).is_file() and not skill.is_symlink()


def deliver(target: Target) -> None:
    """Copy PyPhi's skill to the skills directory of an agent.

    An earlier copy is replaced. A skill of the same name that PyPhi did not write is
    kept, and so is a link of that name, wherever it leads.

    The skill comes with the reference documents of :mod:`pyphi.mcp.content`. A file
    named ``.pyphi-skill`` in the copy marks it as written by PyPhi, so that
    :func:`remove` can recognize it.

    Parameters
    ----------
    target : Target
        The agent.

    Raises
    ------
    FileExistsError
        If the directory has a skill of the same name that PyPhi did not write.
    OSError
        If the directory cannot be written.
    """
    destination = target.path / SKILL
    if os.path.lexists(destination) and not _written_by_pyphi(destination):
        raise FileExistsError(
            f"{destination} is not from PyPhi and was left as it is; rename it "
            "and run the command again"
        )
    # A document that was renamed or dropped does not stay behind.
    remove(target)
    with resources.as_file(resources.files(__package__) / "skills" / SKILL) as source:
        shutil.copytree(source, destination)
    version = metadata.version("pyphi")
    (destination / SENTINEL).write_text(f"{version}\n", encoding="utf-8")
    references = destination / "references"
    references.mkdir()
    for topic in content.topics():
        (references / f"{topic}.md").write_text(content.load(topic), encoding="utf-8")


def remove(target: Target) -> bool:
    """Delete PyPhi's skill from the skills directory of an agent.

    A skill of the same name that PyPhi did not write is kept.

    Parameters
    ----------
    target : Target
        The agent.

    Returns
    -------
    bool
        Whether there was a skill to delete.
    """
    skill = target.path / SKILL
    if not _written_by_pyphi(skill):
        return False
    shutil.rmtree(skill)
    return True


def interactive() -> bool:
    """Return whether there is a person who can answer a question.

    There is not if the input or the output is not a terminal, or if the environment
    variable ``CI`` is set, as it is in continuous integration.
    """
    return sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get("CI")


def confirm(question: str) -> bool:
    """Ask a yes-or-no question in the terminal, and return whether the answer is yes.

    An empty answer means yes. If the input has ended, the answer is no.

    Parameters
    ----------
    question : str
        The question, without the ``[Y/n]`` that is added to it.
    """
    try:
        answer = input(f"{question} [Y/n] ").strip().lower()
    except EOFError:
        return False
    return answer in ("", "y", "yes")


def _shown(commands: tuple[tuple[str, ...], ...]) -> str:
    return "; ".join(" ".join(command) for command in commands)


def execute(command: Sequence[str], directory: Path | None = None) -> str:
    """Run a command of an application.

    Parameters
    ----------
    command : sequence of str
        The name of the program and its arguments.
    directory : Path, optional
        Where to run it. By default, in the working directory.

    Returns
    -------
    str
        What it printed.

    Raises
    ------
    FileNotFoundError
        If the program is missing.
    RuntimeError
        If the command fails or does not end. The message gives the reason.
    """
    shown = " ".join(command)
    executable = shutil.which(command[0])
    if executable is None:
        raise FileNotFoundError(f"`{command[0]}` is not on PATH")
    try:
        result = subprocess.run(
            [executable, *command[1:]],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"`{shown}` timed out after {COMMAND_TIMEOUT} s") from None
    except OSError as error:
        raise RuntimeError(f"`{shown}` could not start: {error}") from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        last = f": {detail[-1]}" if detail else ""
        raise RuntimeError(f"`{shown}` exited with status {result.returncode}{last}")
    return result.stdout


def install_step(
    *, skills: bool | None, names: list[str], paths: list[Path]
) -> list[str]:
    """Offer PyPhi's skill to the user, and install it if the answer is yes.

    If Claude Code or Codex gets the skill, Cursor does not, because it reads those of
    the other two.

    Parameters
    ----------
    skills : bool or None
        True installs the skill without asking, and False does not install it. ``None``
        asks, and does not install it if there is nobody to ask.
    names, paths : list
        The agents, as for :func:`resolve`.

    Returns
    -------
    list of str
        What was done, one line for each step.

    Raises
    ------
    RuntimeError
        If the skill could not be written everywhere, or if there is nobody to install
        it for although ``skills`` is True. The message also has what was done.
    """
    targets, cursor = _split_cursor(resolve(names, paths), bool(names or paths))
    if skills and not targets:
        raise RuntimeError(f"did not install the {SKILL} skill: {_NOBODY}")
    if not targets or skills is False:
        return []
    if skills is None:
        if not interactive():
            return ["skipped the skill; run `pyphi-mcp install --skills` to add it"]
        displayed = ", ".join(target.display for target in targets)
        if not confirm(f"Install the {SKILL} skill for {displayed}?"):
            return []
    actions: list[str] = []
    delivered = failed = False
    for target in targets:
        try:
            deliver(target)
        except OSError as error:
            failed = True
            actions.append(f"could not write the skill to {target.path}: {error}")
        else:
            delivered = delivered or target.name in CURSOR_READS
            actions.append(f"installed the {SKILL} skill in {target.path}")
    # Cursor's own copy goes only once Cursor can read one elsewhere.
    if cursor is not None and delivered:
        remove(cursor)
        actions.append("left Cursor out: it reads the skill of the other agents")
    if failed:
        raise RuntimeError("\n".join(actions))
    return actions


def remove_step(*, names: list[str], paths: list[Path]) -> list[str]:
    """Delete PyPhi's skill from the skills directory of each agent.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.

    Returns
    -------
    list of str
        What was deleted, one line for each agent.
    """
    return [
        f"removed the {SKILL} skill from {target.path}"
        for target in resolve(names, paths)
        if remove(target)
    ]


def describe(*, names: list[str], paths: list[Path]) -> list[str]:
    """Return what :func:`install_step` would install, without installing it.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.

    Returns
    -------
    list of str
        One line for each skills directory.
    """
    targets, _ = _split_cursor(resolve(names, paths), bool(names or paths))
    return [f"{target.path}: the {SKILL} skill" for target in targets]


def _agents(names: list[str], paths: list[Path]) -> list[Target]:
    """Return the agents of :func:`resolve` without the directories in ``paths``."""
    return [target for target in resolve(names, paths) if target.name in AGENTS]


def plugin_step(
    *, plugin: bool | None, names: list[str], paths: list[Path]
) -> list[str]:
    """Offer the IIT Expert plugin to the user, and install it if the answer is yes.

    For Claude Code and Codex, this runs the agent's own commands. Cursor has none, so
    the returned text says how to add the plugin in its settings.

    Parameters
    ----------
    plugin : bool or None
        True installs the plugin without asking, and False does not install it. ``None``
        asks, and does not install it if there is nobody to ask.
    names : list of str
        Agents that the user named, as for :func:`resolve`.
    paths : list of Path
        Skills directories that the user named. They are ignored, because the commands of
        their agents are not known.

    Returns
    -------
    list of str
        One line for each agent.

    Raises
    ------
    RuntimeError
        If the program of an agent is missing or fails, or if there is no agent although
        ``plugin`` is True. The message has the commands for the user to run, and what
        was done for the other agents.
    """
    targets = _agents(names, paths)
    if plugin and not targets:
        raise RuntimeError(
            f"did not install the IIT Expert plugin: {_NOBODY}, or see {INSTALL_PAGE}"
        )
    if not targets or plugin is False:
        return []
    # An agent without a plugin command line gets steps to follow, which
    # need no consent, so only the agents PyPhi runs commands for are asked
    # about.
    runnable = [target for target in targets if target.name in PLUGIN_COMMANDS]
    manual = (
        [f"to add IIT Expert: {CURSOR_STEPS}"] if len(runnable) < len(targets) else []
    )
    if plugin is None and runnable:
        if not interactive():
            return [
                "skipped the IIT Expert plugin; run `pyphi-mcp install "
                f"--iit-expert` to add it, or see {INSTALL_PAGE}",
                *manual,
            ]
        displayed = ", ".join(target.display for target in runnable)
        if not confirm(
            f"Install the IIT Expert plugin (skill + connector) for {displayed}?"
        ):
            return manual
    actions: list[str] = []
    failed = False
    for target in runnable:
        commands = PLUGIN_COMMANDS[target.name]
        print(f"installing the IIT Expert plugin in {target.display}...", flush=True)
        try:
            for command in commands:
                execute(command)
        except (FileNotFoundError, RuntimeError) as error:
            failed = True
            actions.append(
                f"could not install the IIT Expert plugin in "
                f"{target.display} ({error}); run: {_shown(commands)}"
            )
        else:
            actions.append(f"installed the IIT Expert plugin in {target.display}")
    if failed:
        raise RuntimeError("\n".join(actions + manual))
    return actions + manual


def describe_plugin(*, names: list[str], paths: list[Path]) -> list[str]:
    """Return the commands that :func:`plugin_step` would run, without running them.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.

    Returns
    -------
    list of str
        One line for each agent. For Cursor, it says how to add the plugin in its
        settings.
    """
    lines: list[str] = []
    for target in _agents(names, paths):
        commands = PLUGIN_COMMANDS.get(target.name)
        how = _shown(commands) if commands is not None else CURSOR_STEPS
        lines.append(f"IIT Expert plugin for {target.display}: {how}")
    return lines


def _has_plugin(target: Target) -> bool:
    """Return whether an agent's list of plugins has the IIT Expert plugin."""
    # Each supported registry stores the literal plugin name.
    registry = target.path.parent / PLUGIN_REGISTRY[target.name]
    try:
        return PLUGIN in registry.read_text(encoding="utf-8")
    except OSError:
        return False


def plugin_removal_hint(*, names: list[str], paths: list[Path]) -> list[str]:
    """Return how to remove the IIT Expert plugin from the agents that have it.

    ``pyphi-mcp uninstall`` does not remove the plugin.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.

    Returns
    -------
    list of str
        One line with a command for each agent that has the plugin. This cannot tell for
        Cursor, which is left out.
    """
    return [
        f"the IIT Expert plugin stays installed in {target.display}; "
        f"remove it with: {' '.join(PLUGIN_REMOVAL[target.name])}"
        for target in _agents(names, paths)
        if target.name in PLUGIN_REMOVAL and _has_plugin(target)
    ]
