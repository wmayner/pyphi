import os
import subprocess
import sys

import pandas as pd
import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import substrate_filename
from pyphi.sweeps import sweep
from pyphi.warnings import PyPhiWarning
from test.campaign.helpers import _run_all
from test.campaign.helpers import output_path

AXES = {
    "states": "all",
    "subsets": "full",
    "formalisms": ["IIT_4_0_2026"],
    "compute": "sia",
}


def _run_in_new_processes(directory):
    """Run each task as a cluster job does. Starting Python takes most of the time."""
    for task_file in sorted((directory / "tasks").glob("task-*.json.gz")):
        proc = subprocess.run(
            [sys.executable, "-m", "pyphi.campaign", "run", str(task_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


@pytest.fixture(scope="module")
def executed_campaign(tmp_path_factory):
    directory = tmp_path_factory.mktemp("campaign") / "camp"
    substrates = {"basic": examples.basic_substrate(), "xor": examples.xor_substrate()}
    # Both tasks have cells of both substrates, and not in the order of the sweep.
    Campaign.sweep(substrates, **AXES, jobs=2).write(directory, backend="htcondor")
    _run_in_new_processes(directory)
    return directory, substrates


def test_campaign_equals_local_sweep(executed_campaign):
    directory, substrates = executed_campaign
    local = sweep(substrates, **AXES, parallel=False, progress=False)
    result = Campaign.open(directory).collect()
    pd.testing.assert_frame_equal(result.df, local.df)
    assert [float(r.phi) for r in result.results] == [
        float(r.phi) for r in local.results
    ]
    assert result.skipped == local.skipped


def test_status_and_sync_after_execution(executed_campaign):
    directory, _ = executed_campaign
    st = Campaign.open(directory).sync()
    assert st.failed == ()
    assert st.pending == ()
    assert st.complete is True
    assert len(st.done) == st.n_tasks
    assert (directory / "remaining.txt").read_text() == ""


def test_missing_output_is_pending_and_resubmittable(tmp_path):
    directory = tmp_path / "camp"
    Campaign.sweep(examples.basic_substrate(), **AXES, jobs=2).write(
        directory, backend="htcondor"
    )
    _run_all(directory)
    output_path(directory, 1).unlink()
    st = Campaign.open(directory).sync()
    assert st.pending == (1,)
    assert (directory / "remaining.txt").read_text() == (
        f"1, 4096MB, tasks/task-0001.json.gz, substrates/{substrate_filename(0)}\n"
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        Campaign.open(directory).collect()
    with pytest.warns(PyPhiWarning):
        partial = Campaign.open(directory).collect(partial=True)
    assert len(partial.df) + len(partial.skipped) <= 8
    assert len(partial.df) >= 1


@pytest.mark.parametrize("kind", ["sweep", "ces"])
def test_a_campaign_can_be_collected_without_write_access(tmp_path, kind):
    camp = getattr(Campaign, kind)(
        examples.basic_substrate(), states=[(1, 0, 0)], formalisms=["IIT_4_0_2026"]
    ).write(tmp_path / "camp", backend="slurm")
    _run_all(camp.directory)
    expected = camp.collect()
    (camp.directory / "scope_report.json").unlink(missing_ok=True)
    camp.directory.chmod(0o555)
    try:
        if os.access(camp.directory, os.W_OK):
            pytest.skip("This user can write to every folder")
        if kind == "ces":
            with pytest.warns(PyPhiWarning, match="scope_report"):
                collected = camp.collect()
        else:
            collected = camp.collect()
    finally:
        camp.directory.chmod(0o755)
    pd.testing.assert_frame_equal(collected.df, expected.df)


def _exploding(system):
    raise RuntimeError("boom")


def test_failed_task_listed_for_resubmission(tmp_path):
    directory = tmp_path / "camp"
    with pytest.warns(PyPhiWarning, match="not in code_files"):
        Campaign.sweep(
            examples.basic_substrate(),
            states=[(1, 0, 0)],
            formalisms=["IIT_4_0_2026"],
            compute=_exploding,
        ).write(directory, backend="htcondor")
    assert run_task(directory / "tasks" / "task-0000.json.gz") == 1
    st = Campaign.open(directory).sync()
    assert st.failed == (0,)
    assert (directory / "remaining.txt").read_text() == (
        f"0, 4096MB, tasks/task-0000.json.gz, substrates/{substrate_filename(0)}\n"
    )
    assert Campaign.open(directory).status().failed == (0,)


def test_campaign_default_formalism_honors_ambient_customizations(tmp_path):
    """prepare(formalisms=None) must run cells under the preparing session's
    configuration (which travels in each task's config_overrides), not reset
    it with the version preset — mirroring sweep(formalisms=None).

    The fixture has power: under IIT_3_0 the customized ces_measure changes
    Phi from 2.3125 (preset) to 1.0833."""
    from dataclasses import replace

    from pyphi.conf import config
    from pyphi.conf import presets
    from pyphi.system import System

    directory = tmp_path / "camp"
    substrate = examples.basic_substrate()
    state = (1, 0, 0)
    preset = presets.by_name["IIT_3_0"]
    custom_iit = replace(preset["iit"], ces_measure="SUM_SMALL_PHI")
    with config.override(
        **{k: v for k, v in preset.items() if k != "iit"},
        iit=custom_iit,
        parallel=False,
        progress_bars=False,
    ):
        direct = float(System(substrate, state).sia().phi)
        with config.override(iit=preset["iit"]):
            preset_value = float(System(substrate, state).sia().phi)
        assert direct != preset_value  # the customization has an effect
        Campaign.sweep(
            substrate,
            states=[state],
            subsets="full",
            formalisms=None,
            compute="sia",
            seconds_per_job=0.0044,
        ).write(directory)
        _run_in_new_processes(directory)
        result = Campaign.open(directory).collect()
    assert float(result.df["phi"].iloc[0]) == direct
    # The table reports the version the campaign was prepared under.
    assert result.df["formalism"].iloc[0] == "IIT_3_0"
