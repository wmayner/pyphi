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
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from importlib import resources
from importlib.resources.abc import Traversable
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

#: Written inside every installed skill directory, holding the PyPhi version
#: that wrote it. Removal touches only directories containing this file, so a
#: hand-written skill that shares a name is left alone.
SENTINEL = ".pyphi-skill"

#: Skills whose ``references/`` is filled from the reference topics at install
#: time.
REFERENCED: frozenset[str] = frozenset({"pyphi"})

#: Skills earlier versions of PyPhi installed and this one no longer ships.
#: Installing and uninstalling both delete a copy PyPhi wrote.
RETIRED: frozenset[str] = frozenset({"iit"})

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


def _directory(name: str, home: Path | None) -> Path:
    """Return the directory in which an agent keeps its settings and skills."""
    if home is None and (moved := os.environ.get(MOVED_BY.get(name, ""))):
        return Path(moved)
    return (home or Path.home()) / AGENTS[name][0]


def detect(home: Path | None = None) -> list[Target]:
    """Return the coding agents that are installed on this computer.

    An agent counts as installed if its directory exists, such as ``~/.claude``.

    Parameters
    ----------
    home : Path, optional
        Where to look for these directories. By default, in the user's home directory, or
        where the variables in :data:`MOVED_BY` say.

    Returns
    -------
    list of Target
        The agents, in the order of :data:`AGENTS`.
    """
    return [
        Target(name, display, directory / "skills")
        for name, (_, display) in AGENTS.items()
        if (directory := _directory(name, home)).is_dir()
    ]


def chosen(
    names: list[str], paths: list[Path], home: Path | None = None
) -> list[Target]:
    """Return the agents with the given names, and the given skills directories.

    Parameters
    ----------
    names : list of str
        Agents, as keys of :data:`AGENTS`. They do not have to be installed.
    paths : list of Path
        Skills directories of other agents.
    home : Path, optional
        The directory that contains the directories of the named agents. By default, the
        user's home directory.

    Returns
    -------
    list of Target
        The named agents, followed by the directories.
    """
    return [
        *(
            Target(name, AGENTS[name][1], _directory(name, home) / "skills")
            for name in names
        ),
        *(Target(str(path), str(path), Path(path)) for path in paths),
    ]


def resolve(
    names: list[str], paths: list[Path], home: Path | None = None
) -> list[Target]:
    """Return the agents that the user named, or all installed ones if none were named.

    Parameters
    ----------
    names : list of str
        Agents that the user named, as keys of :data:`AGENTS`.
    paths : list of Path
        Skills directories that the user named.
    home : Path, optional
        The directory that contains the agents' directories. By default, the user's home
        directory.

    Returns
    -------
    list of Target
        From :func:`chosen` if there is any name or path, and otherwise from
        :func:`detect`.
    """
    if names or paths:
        return chosen(names, paths, home=home)
    return detect(home=home)


def _split_cursor(
    targets: list[Target], explicit: bool, home: Path | None = None
) -> tuple[list[Target], Target | None]:
    """Leave out Cursor if it finds the skills in another agent's directory.

    Cursor also reads the skills of Claude Code and Codex, and would otherwise have each
    skill twice. If the user named Cursor (``explicit``), it is not left out.

    Returns
    -------
    tuple of list and (Target or None)
        The agents to write to, and Cursor if an earlier copy in its own directory should
        be removed. That is also the case if Cursor is installed and the user named only
        the other agents.
    """
    names = {target.name for target in targets}
    if not names & CURSOR_READS:
        return targets, None
    if not explicit and "cursor" in names:
        cursor = next(target for target in targets if target.name == "cursor")
        return [target for target in targets if target is not cursor], cursor
    if explicit and "cursor" not in names:
        (cursor,) = chosen(["cursor"], [], home=home)
        if cursor.path.parent.is_dir():
            return targets, cursor
    return targets, None


def _source() -> Traversable:
    return resources.files(__package__) / "skills"


def skill_names() -> list[str]:
    """Return the names of the skills that come with PyPhi."""
    return sorted(entry.name for entry in _source().iterdir() if entry.is_dir())


def _skills(names: list[str]) -> str:
    """Return ``"the pyphi skill"``, or ``"the a, b skills"`` for several names."""
    return f"the {', '.join(names)} skill{'s' if len(names) > 1 else ''}"


def _version() -> str:
    try:
        return metadata.version("pyphi")
    except metadata.PackageNotFoundError:
        return "unknown"


def _written_by_pyphi(skill: Path) -> bool:
    """Return whether PyPhi created this skill. It never creates a link."""
    return (skill / SENTINEL).is_file() and not skill.is_symlink()


def _remove_marked(path: Path, names: Iterable[str]) -> list[str]:
    """Delete the named skills if PyPhi wrote them, and return the names of those."""
    removed: list[str] = []
    for name in names:
        destination = path / name
        if _written_by_pyphi(destination):
            shutil.rmtree(destination)
            removed.append(name)
    return removed


def deliver(target: Target) -> None:
    """Copy PyPhi's skills to the skills directory of an agent.

    An earlier copy is replaced. A skill of the same name that PyPhi did not write is
    kept, and so is a link of that name, wherever it leads.

    The ``pyphi`` skill comes with the reference documents of :mod:`pyphi.mcp.content`. A
    file named ``.pyphi-skill`` in each copy marks it as written by PyPhi, so that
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
    _remove_marked(target.path, sorted(RETIRED))
    for name in skill_names():
        destination = target.path / name
        if os.path.lexists(destination) and not _written_by_pyphi(destination):
            raise FileExistsError(
                f"{destination} is not from PyPhi and was left as it is; rename it "
                "and run the command again"
            )
        with resources.as_file(_source() / name) as source:
            shutil.copytree(source, destination, dirs_exist_ok=True)
        (destination / SENTINEL).write_text(_version() + "\n", encoding="utf-8")
        if name in REFERENCED:
            references = destination / "references"
            # Rebuilt rather than merged, so a topic that was renamed or
            # dropped does not leave its old document behind on re-install.
            shutil.rmtree(references, ignore_errors=True)
            references.mkdir()
            for topic in content.topics():
                (references / f"{topic}.md").write_text(
                    content.load(topic), encoding="utf-8"
                )


def remove(target: Target) -> list[str]:
    """Delete PyPhi's skills from the skills directory of an agent.

    This includes skills that only earlier versions of PyPhi installed. A skill of the
    same name that PyPhi did not write is kept.

    Parameters
    ----------
    target : Target
        The agent.

    Returns
    -------
    list of str
        The names of the skills that were deleted.
    """
    if not target.path.is_dir():
        return []
    return _remove_marked(target.path, [*skill_names(), *sorted(RETIRED)])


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
    *,
    skills: bool | None,
    names: list[str],
    paths: list[Path],
    home: Path | None = None,
) -> list[str]:
    """Offer PyPhi's skills to the user, and install them if the answer is yes.

    If Claude Code or Codex gets the skills, Cursor does not, because it reads those of
    the other two. This also deletes skills that only earlier versions of PyPhi
    installed, whatever the answer.

    Parameters
    ----------
    skills : bool or None
        True installs the skills without asking, and False does not install them.
        ``None`` asks, and does not install them if there is nobody to ask.
    names : list of str
        Agents that the user named, as for :func:`resolve`.
    paths : list of Path
        Skills directories that the user named.
    home : Path, optional
        The directory that contains the agents' directories. By default, the user's home
        directory.

    Returns
    -------
    list of str
        What was done, one line for each step.

    Raises
    ------
    RuntimeError
        If the skills could not be written everywhere, or if there is nobody to install
        them for although ``skills`` is True. The message also has what was done.
    """
    resolved = resolve(names, paths, home=home)
    # A retired skill goes whether or not new skills are accepted, so an
    # upgrade never leaves it beside the skill that replaced it.
    retired = [
        f"removed the retired {', '.join(removed)} skill from {target.path}"
        for target in resolved
        if (removed := _remove_marked(target.path, sorted(RETIRED)))
    ]
    targets, covered = _split_cursor(resolved, explicit=bool(names or paths), home=home)
    if skills and not targets:
        raise RuntimeError(f"did not install {_skills(skill_names())}: {_NOBODY}")
    if not targets or skills is False:
        return retired
    if skills is None:
        if not interactive():
            return [
                *retired,
                "skipped the skills; run `pyphi-mcp install --skills` to add them",
            ]
        displayed = ", ".join(target.display for target in targets)
        if not confirm(f"Install {_skills(skill_names())} for {displayed}?"):
            return retired
    installed = _skills(skill_names())
    actions = retired
    delivered = failed = False
    for target in targets:
        try:
            deliver(target)
        except OSError as error:
            failed = True
            actions.append(f"could not write skills to {target.path}: {error}")
        else:
            delivered = delivered or target.name in CURSOR_READS
            actions.append(f"installed {installed} in {target.path}")
    # Cursor's own copy goes only once Cursor can read one elsewhere.
    if covered is not None and delivered and (remove(covered) or covered in resolved):
        actions.append(
            f"left {covered.display} out: it reads the skills written for "
            "the other agents"
        )
    if failed:
        raise RuntimeError("\n".join(actions))
    return actions


def remove_step(
    *, names: list[str], paths: list[Path], home: Path | None = None
) -> list[str]:
    """Delete PyPhi's skills from the skills directory of each agent.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.
    home : Path, optional
        As for :func:`resolve`.

    Returns
    -------
    list of str
        What was deleted, one line for each agent.
    """
    actions: list[str] = []
    for target in resolve(names, paths, home=home):
        removed = remove(target)
        if removed:
            actions.append(f"removed {_skills(removed)} from {target.path}")
    return actions


def describe(
    *, names: list[str], paths: list[Path], home: Path | None = None
) -> list[str]:
    """Return what :func:`install_step` would install, without installing it.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.
    home : Path, optional
        As for :func:`resolve`.

    Returns
    -------
    list of str
        One line for each skills directory.
    """
    installed = _skills(skill_names())
    return [
        f"{target.path}: {installed}"
        for target in _split_cursor(
            resolve(names, paths, home=home), explicit=bool(names or paths), home=home
        )[0]
    ]


def _agents(names: list[str], paths: list[Path], home: Path | None) -> list[Target]:
    """Return the agents of :func:`resolve` without the directories in ``paths``."""
    return [
        target for target in resolve(names, paths, home=home) if target.name in AGENTS
    ]


def plugin_step(
    *,
    plugin: bool | None,
    names: list[str],
    paths: list[Path],
    home: Path | None = None,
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
    home : Path, optional
        The directory that contains the agents' directories. By default, the user's home
        directory.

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
    targets = _agents(names, paths, home)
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


def describe_plugin(
    *, names: list[str], paths: list[Path], home: Path | None = None
) -> list[str]:
    """Return the commands that :func:`plugin_step` would run, without running them.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.
    home : Path, optional
        As for :func:`resolve`.

    Returns
    -------
    list of str
        One line for each agent. For Cursor, it says how to add the plugin in its
        settings.
    """
    lines: list[str] = []
    for target in _agents(names, paths, home):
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


def plugin_removal_hint(
    *, names: list[str], paths: list[Path], home: Path | None = None
) -> list[str]:
    """Return how to remove the IIT Expert plugin from the agents that have it.

    ``pyphi-mcp uninstall`` does not remove the plugin.

    Parameters
    ----------
    names, paths : list
        The agents, as for :func:`resolve`.
    home : Path, optional
        As for :func:`resolve`.

    Returns
    -------
    list of str
        One line with a command for each agent that has the plugin. This cannot tell for
        Cursor, which is left out.
    """
    return [
        f"the IIT Expert plugin stays installed in {target.display}; "
        f"remove it with: {' '.join(PLUGIN_REMOVAL[target.name])}"
        for target in _agents(names, paths, home)
        if target.name in PLUGIN_REMOVAL and _has_plugin(target)
    ]
