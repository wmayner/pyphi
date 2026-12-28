"""Tests for CampaignPlan, Campaign handle, all 4 backends, CLI, and MCP tools."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import CampaignPlan
from pyphi.campaign import DaskBackend
from pyphi.campaign import HTCondorBackend
from pyphi.campaign import LocalBackend
from pyphi.campaign.__main__ import main as cli_main
from pyphi.campaign.store import substrate_filename
from pyphi.sweeps import SweepResult
from pyphi.sweeps import sweep
from pyphi.warnings import PyPhiWarning


def _score_item(item, *, multiplier=1):
    return item * multiplier


def _run_shell_script(script_path: Path, cwd: Path, env: dict[str, str], *args: str):
    return subprocess.run(
        ["bash", str(script_path), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_campaign_plan_dry_run_writes_nothing(tmp_path):
    plan = Campaign.sweep(
        {"basic": examples.basic_substrate(), "xor": examples.xor_substrate()},
        states="all",
        formalisms=["IIT_4_0_2026"],
        compute="sia",
        jobs=4,
    )
    assert isinstance(plan, CampaignPlan)
    assert plan.kind == "sweep"
    assert plan.n_tasks == 4
    assert plan.n_cells == 16
    assert plan.estimated_seconds > 0
    assert plan.memory_summary() == {"4096MB": 4}
    assert plan.task_kinds() == {"sweep_cells": 4}
    assert "CampaignPlan" in str(plan)
    assert plan.to_pandas()["n_tasks"].iloc[0] == 4
    # Nothing created until write() is called.
    assert list(tmp_path.iterdir()) == []

    camp = plan.write(tmp_path / "camp")
    assert isinstance(camp, Campaign)
    assert camp.kind == "sweep"
    assert camp.n_tasks == 4
    assert camp.n_cells == 16
    # Pure scheduler-agnostic directory: no pyphi.sub or pyphi.sbatch yet.
    assert not (camp.directory / "pyphi.sub").exists()
    assert not (camp.directory / "pyphi.sbatch").exists()
    assert "Campaign" in str(camp)


@pytest.mark.parametrize("mode", ["sequential", "thread", "process"])
def test_local_backend_modes_match_local_sweep(tmp_path, mode):
    substrates = {"basic": examples.basic_substrate(), "xor": examples.xor_substrate()}
    axes = {
        "states": [(0, 0, 0), (1, 1, 0)],
        "subsets": "full",
        "formalisms": ["IIT_4_0_2026"],
        "compute": "sia",
    }
    camp = Campaign.sweep(substrates, **axes, jobs=2).write(tmp_path / f"camp-{mode}")
    st = camp.run(LocalBackend(workers=2, mode=mode, progress=False))
    assert st.complete is True
    assert st.failed == ()
    assert st.pending == ()

    got = camp.collect()
    expected = sweep(substrates, **axes, parallel=False, progress=False)
    assert isinstance(got, SweepResult)
    pd.testing.assert_frame_equal(got.df, expected.df)
    assert got == expected


def test_local_backend_selective_task_ids_and_backend_guards(tmp_path):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0), (1, 1, 0), (0, 0, 0)],
        formalisms=["IIT_4_0_2026"],
        jobs=3,
    ).write(tmp_path / "camp")

    st = camp.run(task_ids=[1], mode="sequential", progress=False)
    assert st.done == (1,)
    assert st.pending == (0, 2)

    with pytest.raises(ValueError, match="out of range"):
        camp.run(task_ids=[99], mode="sequential", progress=False)

    with pytest.raises(TypeError, match="batch scheduler"):
        camp.run(HTCondorBackend())

    with pytest.raises(TypeError, match="executes directly"):
        camp.submit(LocalBackend())


def test_htcondor_backend_per_task_inputs_directives_and_code_files(tmp_path):
    # Create a custom helper module in an isolated temp folder and import it.
    mod_dir = tmp_path / "user_code"
    mod_dir.mkdir()
    mod_path = mod_dir / "custom_campaign_fn.py"
    mod_path.write_text("def triple(x):\n    return x * 3\n", encoding="utf-8")
    extra_data = tmp_path / "weights.txt"
    extra_data.write_text("1,2,3\n", encoding="utf-8")

    sys.path.insert(0, str(mod_dir))
    try:
        import custom_campaign_fn

        # Staging WITHOUT code_files must warn about unshipped local module.
        camp_warn = Campaign.map(custom_campaign_fn.triple, [1, 2, 3], jobs=2).write(
            tmp_path / "warn-camp"
        )
        with pytest.warns(PyPhiWarning, match="not in code_files"):
            camp_warn.stage(HTCondorBackend())

        # Staging WITH code_files emits no warning, copies into code/, sets PYTHONPATH.
        camp = Campaign.map(custom_campaign_fn.triple, [10, 20], jobs=2).write(
            tmp_path / "code-camp"
        )
        backend = HTCondorBackend(
            container_image="osdf:///ospool/pyphi.sif",
            request_disk="8GB",
            code_files=(mod_path,),
            extra_files=(extra_data,),
            auto_memory_retry=True,
            max_retries=2,
            batch_name="my-map",
            extra_submit={"+LongJob": "true"},
        )
        paths = camp.stage(backend)
        assert len(paths) == 3
        assert (camp.directory / "code" / "custom_campaign_fn.py").is_file()
        assert (camp.directory / "weights.txt").is_file()

        sub = (camp.directory / "pyphi.sub").read_text()
        assert "container_image     = osdf:///ospool/pyphi.sif" in sub
        assert "request_disk        = 8GB" in sub
        assert "retry_request_memory = 8192MB" in sub
        assert "max_retries         = 2" in sub
        assert "batch_name          = my-map" in sub
        assert "+LongJob = true" in sub
        assert "PYPHI_WELCOME_OFF=1" in sub
        assert "log                 = logs/campaign.log" in sub
        assert "logs/task-$INT(task_id,%04d).$(ClusterId).$(ProcId).out" in sub
        assert (
            "transfer_input_files = code/custom_campaign_fn.py, weights.txt, $(input_files)"
            in sub
        )

        run_sh = (camp.directory / "run_task.sh").read_text()
        assert run_sh.startswith("#!/bin/sh\n")
        assert 'PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"' in run_sh
    finally:
        sys.path.remove(str(mod_dir))
        sys.modules.pop("custom_campaign_fn", None)

    # Multi-substrate sweep transfers only the substrate each task actually uses.
    multi = Campaign.sweep(
        {"a": examples.basic_substrate(), "b": examples.xor_substrate()},
        states=(0, 0, 0),
        formalisms=["IIT_4_0_2026"],
    ).write(tmp_path / "multi-sub", backend="htcondor")
    rem_lines = (multi.directory / "remaining.txt").read_text().splitlines()
    assert len(rem_lines) == 2
    assert f"substrates/{substrate_filename('a')}" in rem_lines[0]
    assert f"substrates/{substrate_filename('b')}" not in rem_lines[0]
    assert f"substrates/{substrate_filename('b')}" in rem_lines[1]
    assert f"substrates/{substrate_filename('a')}" not in rem_lines[1]


def test_htcondor_submit_mocked_and_empty_shortcircuit(tmp_path, monkeypatch):
    import shutil

    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0)],
        formalisms=["IIT_4_0_2026"],
    ).write(tmp_path / "camp")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="condor_submit not found"):
        camp.submit(HTCondorBackend())

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs["cwd"]))
        return subprocess.CompletedProcess(
            cmd, 0, stdout="1 job(s) submitted.\n", stderr=""
        )

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/condor_submit")
    monkeypatch.setattr(subprocess, "run", fake_run)
    out = camp.submit(HTCondorBackend())
    assert "1 job(s) submitted" in out
    assert calls == [(["/usr/bin/condor_submit", "pyphi.sub"], camp.directory)]

    # Once complete, submit() skips condor_submit cleanly.
    camp.run(mode="sequential", progress=False)
    calls.clear()
    assert "No remaining tasks" in camp.submit(HTCondorBackend())
    assert calls == []


def test_dask_backend_executes_sweep_and_map_with_shared_payload(tmp_path, local_tcp):
    distributed = pytest.importorskip("distributed")

    with (
        distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            host="127.0.0.1",
            dashboard_address="127.0.0.1:0",
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        # 1. Sweep over multiple substrates.
        substrates = {
            "basic": examples.basic_substrate(),
            "xor": examples.xor_substrate(),
        }
        sweep_camp = Campaign.sweep(
            substrates,
            states=[(0, 0, 0), (1, 1, 0)],
            formalisms=["IIT_4_0_2026"],
            jobs=2,
        ).write(tmp_path / "dask-sweep")
        st = sweep_camp.run(DaskBackend(client=client, progress=False))
        assert st.complete is True
        got = sweep_camp.collect()
        ref = sweep(
            substrates,
            states=[(0, 0, 0), (1, 1, 0)],
            formalisms=["IIT_4_0_2026"],
            parallel=False,
            progress=False,
        )
        pd.testing.assert_frame_equal(got.df, ref.df)

        # 2. General Campaign.map with shared kwargs scattered once.
        map_camp = Campaign.map(
            _score_item,
            items=[1, 2, 3, 4, 5],
            shared={"multiplier": 10},
            jobs=2,
        ).write(tmp_path / "dask-map")
        st_map = map_camp.run(DaskBackend(client=client, progress=False))
        assert st_map.complete is True
        assert map_camp.collect() == [10, 20, 30, 40, 50]


def third_item_dies(item, *, record):
    with Path(record).open("a", encoding="utf-8") as stream:
        stream.write(str(item))
        position = stream.tell()
    if position == 3:
        time.sleep(1)
        os.kill(os.getpid(), signal.SIGKILL)
    return item


def test_dask_worker_that_dies_takes_only_its_own_task(tmp_path, local_tcp):
    distributed = pytest.importorskip("distributed")
    dask = pytest.importorskip("dask")

    record = tmp_path / "record.txt"
    camp = Campaign.map(third_item_dies, range(5), shared={"record": str(record)}).write(
        tmp_path / "camp"
    )
    with (
        # Send one task at a time to the worker, and give up on it at the first death.
        dask.config.set(
            {
                "distributed.scheduler.worker-saturation": 1.0,
                "distributed.scheduler.allowed-failures": 0,
            }
        ),
        distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            host="127.0.0.1",
            dashboard_address="127.0.0.1:0",
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        status = camp.run(DaskBackend(client, progress=False))
    assert (len(status.done), len(status.failed)) == (4, 1)
    # Nothing that was finished before is computed again.
    assert sorted(record.read_text(encoding="utf-8")) == list("01234")


def test_cli_full_lifecycle(tmp_path, capsys):
    camp = Campaign.sweep(
        examples.basic_substrate(),
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms=["IIT_4_0_2026"],
        jobs=2,
    ).write(tmp_path / "cli-camp")
    d = str(camp.directory)

    assert cli_main(["status", d, "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["n_tasks"] == 2
    assert st_json["pending"] == [0, 1]

    assert cli_main(["stage", d, "--backend", "slurm", "--partition", "gpu"]) == 0
    capsys.readouterr()
    assert (camp.directory / "pyphi.sbatch").is_file()

    assert cli_main(["stage", d, "--backend", "htcondor", "--auto-memory-retry"]) == 0
    capsys.readouterr()
    assert (camp.directory / "pyphi.sub").is_file()

    assert cli_main(["run-remaining", d, "--mode", "sequential", "--no-progress"]) == 0
    capsys.readouterr()

    assert cli_main(["sync", d, "--json"]) == 0
    synced = json.loads(capsys.readouterr().out)
    assert synced["done"] == [0, 1]
    assert synced["pending"] == []

    assert cli_main(["errors", d, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    assert cli_main(["metrics", d, "--csv"]) == 0
    csv_out = capsys.readouterr().out
    assert "task_id,kind,status" in csv_out

    assert cli_main(["calibrate", d, "--json"]) == 0
    cal_json = json.loads(capsys.readouterr().out)
    assert cal_json["n_tasks"] == 2
    assert cal_json["ratio"] >= 0

    out_file = tmp_path / "collected_sweep"
    assert cli_main(["collect", d, "--output", str(out_file)]) == 0
    capsys.readouterr()
    assert out_file.exists()


def test_cli_says_that_a_folder_has_no_campaign(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli_main(["status", str(tmp_path)])
    assert stopped.value.code == 2
    assert f"no campaign manifest found at {tmp_path}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["collect"], "1 of 1 tasks incomplete"),
        (["calibrate"], "no completed task has"),
        (
            ["stage", "--backend", "htcondor", "--memory", "64GB"],
            "--memory is not an option for htcondor",
        ),
        (
            ["stage", "--backend", "slurm", "--auto-memory-retry"],
            "--auto-memory-retry is not an option for slurm",
        ),
    ],
)
def test_cli_says_what_is_wrong(tmp_path, capsys, command, message):
    Campaign.map(abs, [-1]).write(tmp_path / "camp")
    with pytest.raises(SystemExit) as stopped:
        cli_main([command[0], str(tmp_path / "camp"), *command[1:]])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


def test_mcp_campaign_errors_metrics_and_multicell_scope_reports(tmp_path):
    pytest.importorskip("mcp")
    from pyphi.mcp import server as srv

    srv.substrates.reset()
    srv.results.reset()

    handle = srv.load_example("basic")["handle"]
    d = tmp_path / "mcp-camp"
    srv.prepare_campaign(
        handles=[handle],
        states=[[1, 0, 0], [1, 1, 0]],
        formalisms=["IIT_4_0_2026"],
        directory=str(d),
        jobs=2,
    )
    Campaign.open(d).run(mode="sequential", progress=False)

    st = srv.campaign_status(str(d), sync=True)
    assert st["status"]["done"] == (0, 1)
    errs = srv.campaign_errors(str(d))
    assert errs == {"n_errors": 0, "errors": []}
    mets = srv.campaign_metrics(str(d))
    assert mets["n_outputs"] == 2
    assert mets["calibration"]["by_kind"].keys() == {"sweep_cells"}

    # An unknown time is null, because JSON has no NaN.
    unknown = Campaign.map(_score_item, [4]).write(tmp_path / "map")
    unknown.run(mode="sequential", progress=False)
    mets = srv.campaign_metrics(str(unknown.directory))
    assert mets["tasks"][0]["estimated_s"] is None
    assert mets["calibration"] is None
    json.dumps(mets, allow_nan=False)

    # Multi-cell CES campaign reports scope_reports in collect_campaign.
    ces_dir = tmp_path / "mcp-ces-multi"
    camp_ces = Campaign.ces(
        examples.basic_substrate(),
        states=[(1, 0, 0), (1, 1, 0)],
        formalisms="IIT_4_0_2026",
        seconds_per_job=3600,
    ).write(ces_dir)
    camp_ces.run(mode="sequential", progress=False)
    col = srv.collect_campaign(str(ces_dir))
    assert col["rows"] == 2
    assert len(col["scope_reports"]) == 2
