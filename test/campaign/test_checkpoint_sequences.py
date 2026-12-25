"""Compare campaign checkpoint and retry sequences to an in-memory model."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine
from hypothesis.stateful import invariant
from hypothesis.stateful import rule

from pyphi import serialize
from pyphi.campaign import CampaignTaskOutput
from pyphi.campaign import CellOutput
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import task_filename
from test.hypothesis_utils import example_budget


@settings(max_examples=example_budget(15), stateful_step_count=8, deadline=None)
class TaskRetries(RuleBasedStateMachine):
    """A failed retry must never displace a success or lose an earlier attempt."""

    def __init__(self):
        super().__init__()
        self.temp = TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.current = {}
        self.attempts = []

    @rule(task=st.integers(0, 2), status=st.sampled_from(["ok", "skipped", "error"]))
    def report(self, task, status):
        attempt = CampaignTaskOutput(
            task_id=task,
            pyphi_version="test",
            entries=(CellOutput(status=status),),
            metrics={"sequence": len(self.attempts)},
        )
        self.attempts.append(attempt)
        assert checkpoint_output(attempt, self.directory) == (status != "error")
        if (
            task not in self.current
            or self.current[task].entries[0].status == "error"
            or status != "error"
        ):
            self.current[task] = attempt

    @invariant()
    def canonical_results(self):
        for task, expected in self.current.items():
            assert serialize.load(self.directory / task_filename(task)) == expected

    def teardown(self):
        try:
            outputs = [serialize.load(path) for path in self.directory.glob("*.json.gz")]
            assert (
                sorted(outputs, key=lambda item: item.metrics["sequence"])
                == self.attempts
            )
        finally:
            self.temp.cleanup()


TestTaskRetries = TaskRetries.TestCase
