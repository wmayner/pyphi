"""The server computes in processes of its own, so that it can answer and stop them."""

import json
import subprocess
import sys
import time
from queue import LifoQueue
from threading import Event
from threading import Semaphore

import psutil
import pytest

pytest.importorskip("mcp")

import anyio
from mcp import McpError
from mcp import types
from mcp.shared.memory import create_connected_server_and_client_session

import pyphi
from pyphi import visualize
from pyphi.mcp import _worker

#: An analysis that takes minutes, for five units with all connections.
SLOW = {
    "state": [1, 0, 0, 0, 0],
    "formalism": "IIT_3_0",
    "compute": "sia",
    "confirm_large": True,
}
WEIGHTS = [[0.0 if i == j else 0.3 + 0.05 * i for j in range(5)] for i in range(5)]


def worker_processes(process):
    """Return the processes that ``process`` started to compute something."""
    found = set()
    for child in process.children(recursive=True):
        try:
            if "popen_loky" in " ".join(child.cmdline()):
                found.add(child)
        except psutil.NoSuchProcess:
            pass
    return found


def content(answer):
    """Return what an assistant can read in the answer of a tool."""
    return json.loads(answer.content[0].text)


def wait_until(condition, seconds=30):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.05)


@pytest.fixture
def workers(monkeypatch):
    """Return a function that gives the processes of the server in this test."""
    idle = LifoQueue()
    for _ in range(_worker.MAX_PROCESSES):
        idle.put(None)
    monkeypatch.setattr(_worker, "_idle", idle)
    others = worker_processes(psutil.Process())
    yield lambda: worker_processes(psutil.Process()) - others
    for _ in range(_worker.MAX_PROCESSES):
        if pool := idle.get(timeout=30):
            pool.shutdown(kill_workers=True)


@pytest.fixture
def in_session(fresh_server_state, workers):
    """Return a function that runs a coroutine function with a client of the server."""

    def run(steps):
        async def main():
            with anyio.fail_after(120):
                async with create_connected_server_and_client_session(
                    fresh_server_state.mcp
                ) as client:
                    await steps(client)

        anyio.run(main)

    return run


def test_an_analysis_does_not_block_the_server_and_ends_when_it_is_cancelled(
    in_session, workers
):
    async def steps(client):
        made = await client.call_tool(
            "generate_substrate", {"unit_functions": "sigmoid", "weights": WEIGHTS}
        )
        handle = content(made)["handle"]
        errors = []

        async def analyze():
            try:
                await client.call_tool("analyze", {"handle": handle, **SLOW})
            except McpError as error:
                errors.append(error)

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(analyze)
            await anyio.to_thread.run_sync(wait_until, workers)
            request = client._request_id - 1
            held = await client.call_tool("list_results", {})
            assert content(held)["results"] == []
            assert not errors
            await client.send_notification(
                types.ClientNotification(
                    types.CancelledNotification(
                        method="notifications/cancelled",
                        params=types.CancelledNotificationParams(requestId=request),
                    )
                )
            )
        assert "cancelled" in str(errors[0])
        await anyio.to_thread.run_sync(wait_until, lambda: not workers())

    in_session(steps)


def test_plots_are_drawn_one_at_a_time_while_the_server_answers(in_session, monkeypatch):
    drawing, answered = Semaphore(), Event()
    plot_tpm = visualize.plot_tpm

    def slow_plot(substrate):
        # Matplotlib can't draw in several threads at a time.
        assert drawing.acquire(blocking=False)
        assert answered.wait(30)
        figure = plot_tpm(substrate)
        drawing.release()
        return figure

    monkeypatch.setattr(visualize, "plot_tpm", slow_plot)

    async def steps(client):
        await client.call_tool("load_example", {"name": "basic"})
        answers = []

        async def plot():
            arguments = {"target": "sub1", "kind": "tpm"}
            answers.append(await client.call_tool("plot", arguments))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(plot)
            tasks.start_soon(plot)
            held = await client.call_tool("list_results", {})
            assert content(held)["results"] == []
            assert not answers
            answered.set()
        for answer in answers:
            assert [part.type for part in answer.content] == ["text", "image"]

    in_session(steps)


def test_the_server_reports_the_version_of_pyphi(in_session):
    async def steps(client):
        reply = await client.initialize()
        assert (reply.serverInfo.name, reply.serverInfo.version) == (
            "pyphi",
            pyphi.__version__,
        )

    in_session(steps)


def test_the_settings_of_a_call_and_its_errors_pass_between_the_processes(
    in_session, workers
):
    async def steps(client):
        await client.call_tool("load_example", {"name": "basic"})
        arguments = {"handle": "sub1", "compute": "sia"}
        answer = await client.call_tool(
            "analyze", {**arguments, "state": [1, 0, 0], "formalism": "IIT_3_0"}
        )
        assert content(answer)["summary"]["system_phi"] == 2.3125
        assert workers()
        answer = await client.call_tool("analyze", {**arguments, "state": [0, 1, 1]})
        assert answer.isError
        assert "cannot be reached from any previous state" in answer.content[0].text

    in_session(steps)


def test_a_process_that_is_killed_is_reported_and_replaced(in_session, workers):
    async def steps(client):
        await client.call_tool("load_example", {"name": "basic"})
        await client.call_tool(
            "generate_substrate", {"unit_functions": "sigmoid", "weights": WEIGHTS}
        )
        answers = []

        async def analyze():
            answers.append(await client.call_tool("analyze", {"handle": "sub2", **SLOW}))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(analyze)
            await anyio.to_thread.run_sync(wait_until, workers)
            workers().pop().kill()
        assert answers[0].isError
        assert "unexpectedly terminated" in answers[0].content[0].text
        answer = await client.call_tool(
            "analyze", {"handle": "sub1", "state": [1, 0, 0]}
        )
        assert not answer.isError

    in_session(steps)


def test_no_process_outlives_the_server(tmp_path):
    server = subprocess.Popen(
        [sys.executable, "-m", "pyphi.mcp"],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )

    def send(**message):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()

    def call(number, name, arguments):
        parameters = {"name": name, "arguments": arguments}
        send(id=number, method="tools/call", params=parameters)

    try:
        client = {"name": "test", "version": "0"}
        version = {"protocolVersion": "2025-06-18", "capabilities": {}}
        send(id=1, method="initialize", params={**version, "clientInfo": client})
        server.stdout.readline()
        send(method="notifications/initialized")
        call(2, "generate_substrate", {"unit_functions": "sigmoid", "weights": WEIGHTS})
        server.stdout.readline()
        call(3, "analyze", {"handle": "sub1", **SLOW})
        wait_until(lambda: worker_processes(psutil.Process(server.pid)))
        running = worker_processes(psutil.Process(server.pid))
    finally:
        server.kill()
        server.communicate()
    psutil.wait_procs(running, timeout=30)
    assert not any(process.is_running() for process in running)
