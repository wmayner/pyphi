"""Exercise real repertoire caches across reversible configuration changes."""

from contextlib import ExitStack

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine
from hypothesis.stateful import initialize
from hypothesis.stateful import invariant
from hypothesis.stateful import precondition
from hypothesis.stateful import rule

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi import serialize
from pyphi.core import repertoire_algebra
from test.hypothesis_utils import POSITIVE_LEVELS
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget

CONVENTIONS = ("CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE")


@settings(max_examples=example_budget(16), stateful_step_count=12, deadline=None)
class RepertoireQueries(RuleBasedStateMachine):
    """Compare every query to an uncached calculation under the active convention."""

    def __init__(self):
        super().__init__()
        self.scopes = []

    @initialize(case=binary_transition(3, 3, levels=POSITIVE_LEVELS))
    def start(self, case):
        substrate, _, state = case
        self.system = System(substrate, state, subset=(0, 2))
        self.expected = {}
        for convention in CONVENTIONS:
            with config.override(
                background_conditioning=convention, cache_repertoires=False
            ):
                fresh = System(substrate, state, subset=(0, 2))
                for direction in (Direction.CAUSE, Direction.EFFECT):
                    self.expected[convention, direction] = fresh.repertoire(
                        direction, (0,), (0, 2)
                    ).copy()

    @rule(convention=st.sampled_from(CONVENTIONS), enabled=st.booleans())
    def enter(self, convention, enabled):
        previous = config.snapshot()
        scope = ExitStack()
        scope.enter_context(
            config.override(
                background_conditioning=convention, cache_repertoires=enabled
            )
        )
        self.scopes.append((scope, previous))
        assert config.infrastructure.cache_repertoires == enabled
        assert config.formalism.iit.background_conditioning == convention

    @precondition(lambda self: bool(self.scopes))
    @rule()
    def leave(self):
        scope, previous = self.scopes.pop()
        scope.close()
        assert config.snapshot() == previous

    @rule()
    def exceptional_exit(self):
        previous = config.snapshot()
        with (
            pytest.raises(RuntimeError, match="interrupted"),
            config.override(
                cache_repertoires=not config.infrastructure.cache_repertoires
            ),
        ):
            self.compare()
            raise RuntimeError("interrupted")
        assert config.snapshot() == previous

    @rule()
    def evict(self):
        repertoire_algebra.clear_caches(self.system)

    @rule(fmt=st.sampled_from(["json", "msgpack"]))
    def reload(self, fmt):
        restored = serialize.loads(serialize.dumps(self.system, format=fmt), format=fmt)
        assert restored == self.system
        assert restored.background_conditioning == self.system.background_conditioning
        self.system = restored

    @invariant()
    def compare(self):
        convention = config.formalism.iit.background_conditioning
        for direction in (Direction.CAUSE, Direction.EFFECT):
            actual = self.system.repertoire(direction, (0,), (0, 2))
            np.testing.assert_array_equal(actual, self.expected[convention, direction])

    def teardown(self):
        for scope, _ in reversed(self.scopes):
            scope.close()


TestRepertoireQueries = RepertoireQueries.TestCase
