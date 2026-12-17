import json
import os
import re

import pytest

from pyphi import examples
from pyphi.campaign import Campaign
from pyphi.campaign import collect_one
from pyphi.campaign import prepare_ces
from pyphi.campaign import sync
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.serialize import load

BASIC_STATE = (1, 0, 0)


def test_prepare_ces_writes_shard_campaign(tmp_path):
    directory = tmp_path / "camp"
    camp = prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
    )
    assert isinstance(camp, Campaign)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["kind"] == "ces"
    assert manifest["sia_mode"] == "shards"
    assert manifest["groups"][0]["formalism"] == "IIT_4_0_2026"
    assert (directory / "scope.json.gz").exists()
    assert camp.n_tasks == len(manifest["tasks"])
    kinds = {t["kind"] for t in manifest["tasks"]}
    assert kinds == {"ces_shard", "sia_shard"}
    task0 = load(directory / "tasks" / "task-0000.json.gz")
    assert task0.kind in ("ces_shard", "sia_shard")
    assert (directory / "pyphi.sub").exists()


def test_precomputed_sia_skips_sia_shards(tmp_path):
    import pyphi
    from pyphi.conf import presets

    substrate = examples.basic_substrate()
    with pyphi.config.override(
        **presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        sia = pyphi.System(substrate, BASIC_STATE).sia()
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
        sia=sia,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["sia_mode"] == "precomputed"
    assert {t["kind"] for t in manifest["tasks"]} == {"ces_shard"}
    assert (directory / "sia.json.gz").exists()


def test_scope_lands_in_manifest_and_tasks(tmp_path):
    directory = tmp_path / "camp"
    scope = CESScope(mechanisms=AxisScope(containing=(0,)))
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        scope=scope,
        directory=directory,
        units_per_job=1e9,
    )
    saved_scope = load(directory / "scope.json.gz")
    assert saved_scope.mechanisms.containing == (0,)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["groups"][0]["mechanisms_admitted"] == 4
    assert manifest["groups"][0]["mechanisms_connected"] == 4
    ces_tasks = [t for t in manifest["tasks"] if t["kind"] == "ces_shard"]
    mechs = [
        m
        for t in ces_tasks
        for m in load(
            directory / f"tasks/task-{t['task_id']:04d}.json.gz"
        ).spec.mechanisms
    ]
    assert all(0 in m for m in mechs)


def test_empty_scope_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="zero mechanisms"):
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            scope=CESScope(mechanisms=AxisScope(explicit=())),
            directory=tmp_path / "camp",
            units_per_job=1.0,
        )


def test_limit_threads_through_prepare_ces(tmp_path):
    with pytest.raises(ValueError, match="narrow the scope or raise the limit"):
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=50.0,
            limit=1,
        )
    # The failed call must not leave a campaign directory behind.
    assert not (tmp_path / "camp").exists()


def test_scaffold_requests_memory_and_inputs_per_task(tmp_path):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
    )
    sub = (directory / "pyphi.sub").read_text()
    assert "request_memory      = $(memory)" in sub
    assert "transfer_input_files = $(input_files)" in sub
    assert "queue task_id, memory, input_files from remaining.txt" in sub
    manifest = json.loads((directory / "manifest.json").read_text())
    lines = (directory / "remaining.txt").read_text().splitlines()
    assert len(lines) == len(manifest["tasks"])
    for line, row in zip(lines, manifest["tasks"], strict=True):
        task_id, memory, inputs = (part.strip() for part in line.split(",", 2))
        assert int(task_id) == row["task_id"]
        assert memory == f"{row['memory_bytes'] // 1024**2}MB"
        assert f"tasks/task-{row['task_id']:04d}.json.gz" in inputs
        assert "substrates/substrate-0.msgpack.gz" in inputs
    # default 4GB floor: no task requests less
    assert all(row["memory_bytes"] >= 4 * 1024**3 for row in manifest["tasks"])


def test_sync_rewrite_preserves_memory_column(tmp_path):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
    )
    before = (directory / "remaining.txt").read_text()
    (directory / "remaining.txt").write_text("")  # clobber
    sync(directory)  # all tasks pending: full rewrite
    assert (directory / "remaining.txt").read_text() == before


def test_multi_state_campaign_replicates_shards_per_state(tmp_path):
    directory = tmp_path / "camp"
    states = [(1, 0, 0), (1, 1, 0)]
    prepare_ces(
        examples.basic_substrate(),
        states=states,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert len(manifest["cells"]) == 2
    assert len(manifest["groups"]) == 1  # one (label, formalism, subset) group
    by_cell: dict[int, int] = {}
    for row in manifest["tasks"]:
        for cell_idx in row["cell_indices"]:
            by_cell[cell_idx] = by_cell.get(cell_idx, 0) + 1
    assert by_cell[0] == by_cell[1]
    task0 = load(directory / "tasks" / "task-0000.json.gz")
    assert tuple(task0.state) in {tuple(s) for s in states}


def test_multi_cell_rejects_precomputed_sia(tmp_path):
    import pyphi
    from pyphi.conf import presets as _presets

    substrate = examples.basic_substrate()
    with pyphi.config.override(
        **_presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        sia = pyphi.System(substrate, BASIC_STATE).sia()
    with pytest.raises(ValueError, match="single-cell"):
        prepare_ces(
            substrate,
            states=[(1, 0, 0), (1, 1, 0)],
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=1e9,
            sia=sia,
        )


def test_formalisms_accepts_bare_string(tmp_path):
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=tmp_path / "camp",
        units_per_job=1e9,
    )
    manifest = json.loads((tmp_path / "camp" / "manifest.json").read_text())
    assert manifest["cells"][0][1] == "IIT_4_0_2026"


def test_states_all_skips_unreachable_cells(tmp_path):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states="all",
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    # basic substrate: 2 of 8 states are dynamically unreachable
    assert len(manifest["cells"]) == 6
    assert len(manifest["skipped_cells"]) == 2


def test_explicit_unreachable_state_fails_loud(tmp_path):
    from pyphi.exceptions import StateUnreachableError

    with pytest.raises(StateUnreachableError):
        prepare_ces(
            examples.basic_substrate(),
            states=(0, 1, 0),
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=1e9,
        )
    assert not (tmp_path / "camp").exists()


def _resolution_state_for(substrate, state, formalism="IIT_4_0_2026"):
    import pyphi
    from pyphi.conf import presets as _presets
    from pyphi.formalism.iit4 import system_intrinsic_specification
    from pyphi.measures.distribution import resolve_mechanism_measure

    with pyphi.config.override(
        **_presets.by_name[formalism], parallel=False, progress_bars=False
    ):
        system = pyphi.System(substrate, state)
        return system_intrinsic_specification(
            system,
            specification_measure=resolve_mechanism_measure(
                pyphi.config.formalism.iit.specification_measure
            ),
        )


def test_multi_state_resolution_state_mapping_suppresses_sia_shards(tmp_path):
    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    resolution = {tuple(s): _resolution_state_for(substrate, s) for s in states}
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=states,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
        resolution_state=resolution,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["sia_mode"] == "none"
    assert {t["kind"] for t in manifest["tasks"]} == {"ces_shard"}
    assert (directory / "resolution_state-0000.json.gz").exists()
    assert (directory / "resolution_state-0001.json.gz").exists()


def test_resolution_state_callable_form(tmp_path):
    substrate = examples.basic_substrate()
    states = [(1, 0, 0), (1, 1, 0)]
    specs = {tuple(s): _resolution_state_for(substrate, s) for s in states}
    directory = tmp_path / "camp"
    prepare_ces(
        substrate,
        states=states,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
        resolution_state=lambda cell: specs[tuple(cell[3])],
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["sia_mode"] == "none"
    assert {t["kind"] for t in manifest["tasks"]} == {"ces_shard"}


def test_resolution_state_type_validated_at_prepare(tmp_path):
    with pytest.raises(TypeError, match="system_intrinsic_specification"):
        prepare_ces(
            examples.basic_substrate(),
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=50.0,
            resolution_state=BASIC_STATE,
        )


def test_resolution_state_missing_cell_raises(tmp_path):
    substrate = examples.basic_substrate()
    resolution = {(1, 0, 0): _resolution_state_for(substrate, (1, 0, 0))}
    with pytest.raises(ValueError, match="no entry"):
        prepare_ces(
            substrate,
            states=[(1, 0, 0), (1, 1, 0)],
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=50.0,
            resolution_state=resolution,
        )


def test_state_keyed_mapping_requires_singleton_axes(tmp_path):
    sub_a = examples.basic_substrate()
    resolution = {(1, 0, 0): _resolution_state_for(sub_a, (1, 0, 0))}
    with pytest.raises(ValueError, match="full cell"):
        prepare_ces(
            {"a": sub_a, "b": examples.basic_substrate()},
            states=(1, 0, 0),
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=50.0,
            resolution_state=resolution,
        )


def _expand_condor_macros(pattern: str, task_id: str, input_files: str = "") -> str:
    """Emulate HTCondor's expansion of submit macros for a 3-column queue row."""
    pattern = re.sub(
        r"\$INT\(task_id,\s*%0(\d+)d\)",
        lambda m: str(int(task_id)).zfill(int(m.group(1))),
        pattern,
    )
    return (
        pattern.replace("$(task_id)", task_id)
        .replace("$(input_files)", input_files)
        .replace("$(ClusterId)", "123")
        .replace("$(ProcId)", task_id)
    )


def test_submit_filenames_match_padded_task_files(tmp_path):
    """Every input file referenced for a task exists on disk with matching padding."""
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
    )
    submit = (directory / "pyphi.sub").read_text()
    entries = _parse_submit(submit)
    remap_lhs = entries["transfer_output_remaps"].strip('"').split("=", 1)[0].strip()
    rows = [
        line
        for line in (directory / "remaining.txt").read_text().splitlines()
        if line.strip()
    ]
    assert rows
    for line in rows:
        task_id, _memory, input_files = (part.strip() for part in line.split(",", 2))
        expanded_inputs = [
            item.strip()
            for item in _expand_condor_macros(
                entries["transfer_input_files"], task_id, input_files
            ).split(",")
        ]
        for rel in expanded_inputs:
            assert (directory / rel).exists(), f"missing transferred input {rel}"
        assert _expand_condor_macros(remap_lhs, task_id) == (
            f"task-{int(task_id):04d}.json.gz"
        )


def test_submit_preserves_relative_paths(tmp_path):
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=50.0,
    )
    assert "preserve_relative_paths = true" in (directory / "pyphi.sub").read_text()
    assert "tasks/task-" in (directory / "run_task.sh").read_text()


def _parse_submit(submit: str) -> dict:
    entries = {}
    for line in submit.splitlines():
        if "=" in line and not line.strip().startswith(("queue", "#")):
            key, _, value = line.partition("=")
            entries[key.strip()] = value.strip()
    return entries


def _emulate_condor_transfer(campaign_dir, scratch, inputs, preserve: bool):
    import shutil
    from pathlib import Path

    for item in inputs:
        contents_only = item.endswith("/")
        src = campaign_dir / item.rstrip("/")
        if src.is_dir():
            for f in (p for p in src.rglob("*") if p.is_file()):
                if preserve:
                    dest = scratch / f.relative_to(campaign_dir)
                elif contents_only:
                    dest = scratch / f.relative_to(src)
                else:
                    dest = scratch / Path(src.name) / f.relative_to(src)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
        else:
            dest = scratch / item if preserve else scratch / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


@pytest.mark.skipif(
    os.name != "posix", reason="run_task.sh needs a POSIX shell and HTCondor is Linux"
)
def test_condor_transfer_sandbox_end_to_end(tmp_path):
    """Emulate HTCondor per-task transfer rules, execute run_task.sh via /bin/sh,
    apply transfer_output_remaps, and verify collected result matches local."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import pyphi
    from pyphi import config
    from pyphi.conf import presets

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
    )
    submit = (directory / "pyphi.sub").read_text()
    entries = _parse_submit(submit)
    preserve = entries.get("preserve_relative_paths", "false").lower() == "true"
    remap = entries["transfer_output_remaps"].strip('"')

    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    for line in (directory / "remaining.txt").read_text().splitlines():
        task_id, _memory, input_files = (part.strip() for part in line.split(",", 2))
        scratch = tmp_path / f"scratch-{task_id}"
        scratch.mkdir()
        inputs = [
            item.strip()
            for item in _expand_condor_macros(
                entries["transfer_input_files"], task_id, input_files
            ).split(",")
        ]
        _emulate_condor_transfer(directory, scratch, inputs, preserve)
        shutil.copy2(directory / entries["executable"], scratch / entries["executable"])
        argument = _expand_condor_macros(entries["arguments"], task_id)
        proc = subprocess.run(
            ["sh", str(scratch / entries["executable"]), argument],
            cwd=scratch,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        lhs, _, rhs = _expand_condor_macros(remap, task_id).partition("=")
        produced = scratch / lhs.strip()
        assert produced.exists(), f"job wrote no {lhs.strip()}"
        dest = directory / rhs.strip()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(produced, dest)

    result = collect_one(directory)
    with config.override(
        **presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        reference = pyphi.System(examples.basic_substrate(), BASIC_STATE).ces()
    assert float(result.sia.phi) == float(reference.sia.phi)
    assert len(result.distinctions) == len(reference.distinctions)


def test_workloads_override_replaces_the_counting_walk(tmp_path):
    from pyphi.cost import MechanismWorkload

    override = {(0,): MechanismWorkload(units=7, max_repertoire_cells=2)}
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=1e9,
        workloads=override,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["groups"][0]["mechanisms_admitted"] == 1
    assert manifest["groups"][0]["mechanisms_connected"] == 1
    ces_tasks = [t for t in manifest["tasks"] if t["kind"] == "ces_shard"]
    assert [t["units"] for t in ces_tasks] == [7.0]
    spec = load(directory / f"tasks/task-{ces_tasks[0]['task_id']:04d}.json.gz").spec
    assert spec.payload_kind == "mechanisms"
    assert spec.mechanisms == ((0,),)


def test_workloads_override_splits_a_mechanism_the_model_would_not(tmp_path):
    """An inflated charge drives the ladder down to purview ranges."""
    from pyphi.cost import MechanismWorkload

    override = {(0, 1, 2): MechanismWorkload(units=10**6, max_repertoire_cells=8)}
    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=5_000.0,
        workloads=override,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    kinds = {
        load(directory / f"tasks/task-{t['task_id']:04d}.json.gz").spec.payload_kind
        for t in manifest["tasks"]
        if t["kind"] == "ces_shard"
    }
    assert kinds == {"purview_range"}


def test_workloads_override_rejects_multiple_planning_groups(tmp_path):
    from pyphi.cost import MechanismWorkload

    with pytest.raises(ValueError, match="single planning group"):
        prepare_ces(
            {"a": examples.basic_substrate(), "b": examples.basic_substrate()},
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=tmp_path / "camp",
            units_per_job=1e9,
            workloads={(0,): MechanismWorkload(units=7, max_repertoire_cells=2)},
        )


def test_formalisms_default_to_the_active_configuration(tmp_path):
    camp = prepare_ces(
        examples.basic_substrate(),
        states=BASIC_STATE,
        directory=tmp_path / "camp",
        units_per_job=1e6,
    )
    manifest = json.loads((tmp_path / "camp" / "manifest.json").read_text())
    assert camp.n_tasks == len(manifest["tasks"])
    assert manifest["groups"][0]["formalism"] is None


def test_iterator_states_survive_several_formalisms(tmp_path):
    camp = prepare_ces(
        examples.basic_substrate(),
        states=iter([BASIC_STATE]),
        formalisms=["IIT_4_0_2023", "IIT_4_0_2026"],
        directory=tmp_path / "camp",
        units_per_job=1e6,
    )
    assert camp.n_cells == 2


def test_precomputed_sia_of_another_state_is_rejected_before_writing(tmp_path):
    import pyphi
    from pyphi.conf import presets as _presets

    substrate = examples.basic_substrate()
    with pyphi.config.override(
        **_presets.by_name["IIT_4_0_2026"], parallel=False, progress_bars=False
    ):
        sia = pyphi.System(substrate, (1, 1, 0)).sia()
    directory = tmp_path / "camp"
    with pytest.raises(ValueError, match="state"):
        prepare_ces(
            substrate,
            states=BASIC_STATE,
            formalisms="IIT_4_0_2026",
            directory=directory,
            units_per_job=1e9,
            sia=sia,
        )
    assert not directory.exists()


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"units_per_job": 0}, "units_per_job must be a positive number"),
        ({"units_per_job": -5}, "units_per_job must be a positive number"),
        ({"units_per_job": 100.0, "ordering": "nope"}, "unknown ordering"),
    ],
)
def test_planning_options_are_checked(tmp_path, options, match):
    with pytest.raises(ValueError, match=match):
        prepare_ces(
            examples.basic_substrate(),
            states=(1, 0, 0),
            directory=tmp_path / "camp",
            **options,
        )
    assert not (tmp_path / "camp").exists()
