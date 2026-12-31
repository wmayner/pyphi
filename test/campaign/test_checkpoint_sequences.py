"""Compare sequences of attempts at a campaign's tasks to an in-memory model."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine
from hypothesis.stateful import invariant
from hypothesis.stateful import rule

from pyphi.campaign import CampaignManifest
from pyphi.campaign import TaskRecord
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import read_outputs
from test.hypothesis_utils import example_budget

PARTS = 3
MANIFEST = CampaignManifest(
    kind="map",
    pyphi_version="test",
    created="",
    active_version="",
    config_overrides={},
    config_digests={"ambient": "settings"},
    tasks=tuple(
        TaskRecord(
            task_id=task,
            kind="map_items",
            estimated_seconds=1.0,
            memory_bytes=0,
            digest="inputs",
            item_indices=tuple(range(PARTS)),
        )
        for task in range(2)
    ),
)
METRICS = {"task_digest": "inputs", "config_digests": {"ambient": "settings"}}
STATUSES = st.sampled_from(["ok", "skipped", "error"])


@settings(max_examples=example_budget(25), stateful_step_count=8, deadline=None)
class TaskAttempts(RuleBasedStateMachine):
    """No sequence of attempts may lose a result of an earlier one."""

    def __init__(self):
        super().__init__()
        self.temp = TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.outputs = self.directory / "outputs"
        self.attempts = {record.task_id: [] for record in MANIFEST.tasks}
        self.count = 0

    def write(self, task, entries):
        output = CampaignTaskOutput(task, entries, METRICS)
        before = set(self.outputs.glob("*"))
        succeeded = checkpoint_output(output, self.outputs)
        assert succeeded == all(entry.status != "error" for entry in entries)
        # Attempts can be closer together than the times of files can tell apart.
        self.count += 1
        (path,) = set(self.outputs.glob("*")) - before
        os.utime(path, (self.count, self.count))

    @rule(task=st.integers(0, 1), statuses=st.tuples(*[STATUSES] * PARTS))
    def attempt(self, task, statuses):
        entries = tuple(CellOutput(status, result=self.count) for status in statuses)
        self.write(task, entries)
        self.attempts[task].append(entries)

    @rule(task=st.integers(0, 1))
    def failure_of_the_whole_task(self, task):
        entry = CellOutput("error", traceback=str(self.count))
        self.write(task, (entry,))
        self.attempts[task].append((entry,) * PARTS)

    def expected(self, task):
        attempts = self.attempts[task][::-1]
        if not attempts:
            return None
        for entries in attempts:
            if all(entry.status != "error" for entry in entries):
                return entries
        by_part = [
            [entries[part] for entries in attempts if entries[part].status != "error"]
            or [attempts[0][part]]
            for part in range(PARTS)
        ]
        return tuple(newest for newest, *_ in by_part)

    @invariant()
    def outputs_have_the_newest_results(self):
        for record, output in read_outputs(self.directory, MANIFEST):
            expected = self.expected(record.task_id)
            if output is None or expected is None:
                assert output is expected
            elif len(output.entries) == 1:
                assert output.entries * PARTS == expected
            else:
                assert output.entries == expected

    def teardown(self):
        try:
            written = len(list(self.outputs.glob("task-*.json.gz")))
            assert written == sum(map(len, self.attempts.values()))
        finally:
            self.temp.cleanup()


TestTaskAttempts = TaskAttempts.TestCase
