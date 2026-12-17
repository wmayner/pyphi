import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import CellOutput
from pyphi.campaign import collect
from pyphi.campaign import collect_one
from pyphi.campaign import prepare
from pyphi.campaign import prepare_ces
from pyphi.campaign import status
from pyphi.campaign import sync
from pyphi.campaign.runner import _shard_config
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import write_output
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.cost import shard_cache_budget_bytes
from pyphi.system import System
from pyphi.warnings import PyPhiWarning

STATE = (1, 0, 0)


def _run(directory, task_id):
    path = directory / "tasks" / f"task-{task_id:04d}.json.gz"
    return run_task(path, directory / "substrates", directory / "outputs")


def _sweep(directory, states=(STATE,)):
    return prepare(
        examples.basic_substrate(),
        states=list(states),
        formalisms="IIT_4_0_2023",
        compute="sia",
        directory=directory,
        jobs=len(states),
    )


@pytest.mark.parametrize("field", ["task_id", "task_digest", "config_digests"])
def test_collection_rejects_wrong_execution(tmp_path, field):
    directory = tmp_path / "camp"
    _sweep(directory, states=(STATE, (0, 0, 0)))
    assert _run(directory, 0) == _run(directory, 1) == 0
    source = serialize.load(directory / "outputs" / "task-0000.json.gz")
    path = directory / "outputs" / "task-0001.json.gz"
    expected = serialize.load(path)
    if field == "task_id":
        damaged = source
        message = "task ID mismatch"
    elif field == "task_digest":
        damaged = replace(source, task_id=1)
        message = "shard identity digest mismatch"
    else:
        damaged = replace(
            expected, metrics={**expected.metrics, field: {"ambient": "bad"}}
        )
        message = "config digest mismatch"
    serialize.save(damaged, path)
    with pytest.raises(RuntimeError, match=message):
        collect(directory, partial=True)


def test_manifest_config_and_ambient_ces_are_reproducible(tmp_path):
    directory = tmp_path / "camp"
    substrate = examples.basic_substrate()
    with config.override(
        **presets.by_name["IIT_4_0_2023"],
        precision=6,
        parallel=False,
        progress_bars=False,
        shortcircuit_sia=False,
    ):
        camp = prepare_ces(
            substrate,
            states=STATE,
            formalisms=None,
            directory=directory,
            units_per_job=5.0,
        )
        direct = System(substrate, STATE).ces()
    with config.override(**presets.by_name["IIT_4_0_2026"], precision=11):
        for task_id in range(camp.n_tasks):
            assert _run(directory, task_id) == 0
        result = collect_one(directory)
    assert result.config.numerics.precision == result.sia.config.numerics.precision == 6
    assert float(result.sia.phi) == float(direct.sia.phi)
    assert result.sia.partition_margin == direct.sia.partition_margin
    assert result.sia.runner_up == direct.sia.runner_up
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config_digests"]["ambient"] = "bad"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="config digest mismatch"):
        collect(directory)


def test_status_is_readonly_and_sync_preserves_edited_remaining_request(tmp_path):
    directory = tmp_path / "camp"
    _sweep(directory, states=(STATE, (0, 0, 0)))
    assert _run(directory, 0) == 0
    remaining = directory / "remaining.txt"
    edited = (
        "0, 3GB, tasks/task-0000.json.gz, substrates/substrate-0.msgpack.gz\n"
        "1, 16384MB, tasks/task-0001.json.gz, substrates/substrate-0.msgpack.gz\n"
    )
    remaining.write_text(edited)

    # status() is strictly read-only: it never rewrites remaining.txt.
    st_ro = status(directory)
    assert st_ro.pending == (1,)
    assert remaining.read_text() == edited

    # sync() refreshes remaining.txt atomically while preserving the edited memory.
    st_sync = sync(directory)
    assert st_sync.pending == (1,)
    expected_remaining = (
        "1, 16384MB, tasks/task-0001.json.gz, substrates/substrate-0.msgpack.gz\n"
    )
    assert remaining.read_text() == expected_remaining

    with pytest.warns(PyPhiWarning, match="incomplete"):
        collect(directory, partial=True)
    assert remaining.read_text() == expected_remaining


def test_shard_uses_tighter_memory_limit(monkeypatch):
    from pyphi.cache import cache_utils

    task = SimpleNamespace(
        config_overrides={}, formalism=None, spec=SimpleNamespace(memory_bytes=2 << 30)
    )
    monkeypatch.setenv("PYPHI_SHARD_MEMORY", "4GB")
    for cgroup in (64 << 30, 3 << 30):
        monkeypatch.setattr(
            cache_utils, "_cgroup_memory_limit", lambda limit=cgroup: limit
        )
        assert _shard_config(task)["memory_ceiling_bytes"] == shard_cache_budget_bytes(
            min(4 << 30, cgroup)
        )


def test_system_construction_errors_record_each_shard_failure(tmp_path, monkeypatch):
    from pyphi.exceptions import StateUnreachableError

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=STATE,
        directory=directory,
        formalisms="IIT_4_0_2023",
        units_per_job=5.0,
    )
    manifest = json.loads((directory / "manifest.json").read_text())

    def unreachable(*args, **kwargs):
        raise StateUnreachableError(STATE)

    monkeypatch.setattr(System, "__init__", unreachable)
    ids = [
        next(row["task_id"] for row in manifest["tasks"] if row["kind"] == kind)
        for kind in ("ces_shard", "sia_shard")
    ]
    for task_id in ids:
        assert _run(directory, task_id) == 1
        output = serialize.load(directory / "outputs" / f"task-{task_id:04d}.json.gz")
        assert output.entries[0].status == "error"
        assert "StateUnreachableError" in output.entries[0].traceback
    assert status(directory).failed == tuple(sorted(ids))


def test_failed_retry_and_partial_transfer_keep_completed_output(tmp_path, monkeypatch):
    directory = tmp_path / "camp"
    _sweep(directory)
    assert _run(directory, 0) == 0
    outputs = directory / "outputs"
    final = outputs / "task-0000.json.gz"
    original = final.read_bytes()
    success = serialize.load(final)

    def disk_full(output, path):
        path.write_bytes(b"partially written")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(serialize, "save", disk_full)
        with pytest.raises(OSError, match="disk full"):
            write_output(success, outputs)
    assert final.read_bytes() == original
    assert not list(outputs.glob(".write-*"))
    assert not list(outputs.glob("*.attempt-*"))
    assert not list(outputs.glob("*.lock"))  # locks live under outputs/.locks/

    incoming = outputs / "incoming" / "task-0000.123.0.json.gz"
    incoming.write_bytes(b"partial transfer")
    # Read-only status reports incoming without mutating it.
    st_ro = status(directory)
    assert st_ro.done == (0,)
    assert st_ro.incoming == (0,)
    assert incoming.exists()
    # sync() leaves unloadable partial transfer in place.
    assert sync(directory).done == (0,)
    assert incoming.exists()

    failed = replace(success, entries=(CellOutput("error", None, "failure"),))
    serialize.save(failed, incoming)
    # Read-only status still does not promote incoming.
    assert status(directory).incoming == (0,)
    assert incoming.exists()
    # sync() promotes the failed retry into attempt-1 without overwriting success.
    st_after = sync(directory)
    assert st_after.done == (0,)
    assert st_after.incoming == ()
    assert final.read_bytes() == original
    assert not incoming.exists()
    assert (
        serialize.load(outputs / "task-0000.attempt-1.json.gz").entries == failed.entries
    )


def test_concurrent_retries_keep_canonical_success_and_every_attempt(tmp_path):
    directory = tmp_path / "camp"
    _sweep(directory)
    assert _run(directory, 0) == 0
    outputs = directory / "outputs"
    final = outputs / "task-0000.json.gz"
    success = serialize.load(final)
    failed = replace(success, entries=(CellOutput("error", None, "failure"),))
    with ThreadPoolExecutor(max_workers=4) as retries:
        list(
            retries.map(
                lambda output: write_output(output, outputs), [failed, success] * 3
            )
        )
    assert status(directory).done == (0,)
    history = sorted(outputs.glob("*.attempt-*.json.gz"))
    assert len(history) == 6
    assert (
        sum(serialize.load(path).entries[0].status == "error" for path in history) == 3
    )


def test_promote_output_falls_back_when_hard_link_unsupported(tmp_path, monkeypatch):
    import os

    directory = tmp_path / "camp"
    _sweep(directory)
    assert _run(directory, 0) == 0
    outputs = directory / "outputs"
    final = outputs / "task-0000.json.gz"
    success = serialize.load(final)

    def no_hardlink(src, dst):
        raise OSError("Operation not supported on FUSE")

    monkeypatch.setattr(os, "link", no_hardlink)
    write_output(success, outputs)
    assert (outputs / "task-0000.attempt-1.json.gz").exists()
    assert status(directory).done == (0,)
