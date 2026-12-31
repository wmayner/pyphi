"""Shared fixtures for the MCP tests."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Point ``Path.home()`` at an empty directory for every test here.

    ``pyphi-mcp install`` writes agent skills under the home directory, and
    resolves it through ``Path.home()`` whenever the caller does not name one.
    A test that drives the command line would otherwise install into whichever
    agents the developer running the suite happens to have. The variables that move
    the directory of an agent elsewhere are removed for the same reason.
    """
    from pyphi.mcp import agents

    for variable in agents.MOVED_BY.values():
        monkeypatch.delenv(variable, raising=False)
    directory = tmp_path_factory.mktemp("home")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: directory))
    return directory


@pytest.fixture(autouse=True)
def no_agent_commands(monkeypatch):
    """Keep ``pyphi-mcp`` from running a real ``claude`` or ``codex``.

    It runs each agent's own commands to register the server and to install the plugin,
    which would change the configuration of whichever agents the developer has installed.
    """
    from pyphi.mcp import agents

    def refuse(command, _directory=None):
        pytest.fail(f"a test ran a real agent command: {' '.join(command)}")

    monkeypatch.setattr(agents, "execute", refuse)


@pytest.fixture
def fresh_server_state(tmp_path_factory, monkeypatch):
    """Give each server test empty registries, a plot folder and the IIT 4.0 preset.

    The server holds substrates, results and its plot folder in module
    state. Left alone, a test would see the handles of the tests before it,
    and the plots of a test run would land in the real temporary directory.
    """
    import tempfile

    pytest.importorskip("mcp")
    from pyphi import config
    from pyphi.mcp import _plot
    from pyphi.mcp import server
    from test.conftest import IIT_4_CONFIG

    server.substrates.reset()
    server.results.reset()
    monkeypatch.setattr(_plot, "_folder", None)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("plots")))
    with IIT_4_CONFIG, config.override(progress_bars=False):
        yield server


@pytest.fixture
def basic_handle(fresh_server_state):
    return fresh_server_state.load_example("basic")["handle"]
