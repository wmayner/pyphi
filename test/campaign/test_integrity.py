import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pyphi import examples
from pyphi import serialize
from pyphi.campaign import CellOutput
from pyphi.campaign import collect
from pyphi.campaign import prepare
from pyphi.campaign import prepare_ces
from pyphi.campaign import status
from pyphi.campaign.runner import _shard_config
from pyphi.campaign.runner import _write_output
from pyphi.campaign.runner import run_task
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
        st = prepare_ces(
            substrate,
            states=STATE,
            formalisms=None,
            directory=directory,
            units_per_job=5.0,
        )
        direct = System(substrate, STATE).ces()
    with config.override(**presets.by_name["IIT_4_0_2026"], precision=11):
        for task_id in range(st.n_tasks):
            assert _run(directory, task_id) == 0
        result = collect(directory)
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


def test_collect_preserves_edited_remaining_request(tmp_path):
    directory = tmp_path / "camp"
    _sweep(directory, states=(STATE, (0, 0, 0)))
    assert _run(directory, 0) == 0
    remaining = directory / "remaining.txt"
    remaining.write_text("0, 3GB\n1, 16384MB\n")
    assert status(directory).pending == (1,)
    assert remaining.read_text() == "1, 16384MB\n"
    with pytest.warns(PyPhiWarning, match="incomplete"):
        collect(directory, partial=True)
    assert remaining.read_text() == "1, 16384MB\n"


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
            _write_output(success, outputs)
    assert final.read_bytes() == original
    assert not list(outputs.glob(".write-*"))
    assert not list(outputs.glob("*.attempt-*"))

    incoming = outputs / "incoming" / "task-0000.123.0.json.gz"
    incoming.write_bytes(b"partial transfer")
    assert status(directory).done == (0,)
    assert incoming.exists()
    failed = replace(success, entries=(CellOutput("error", None, "failure"),))
    serialize.save(failed, incoming)
    assert status(directory).done == (0,)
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
                lambda output: _write_output(output, outputs), [failed, success] * 3
            )
        )
    assert status(directory).done == (0,)
    history = sorted(outputs.glob("*.attempt-*.json.gz"))
    assert len(history) == 6
    assert (
        sum(serialize.load(path).entries[0].status == "error" for path in history) == 3
    )
