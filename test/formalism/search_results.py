"""Comparable scientific outputs of independent search implementations."""

from pyphi import serialize
from pyphi.formalism._partition_ranges import combine_ranges
from pyphi.formalism._partition_ranges import evaluate_range

VALUES = (
    "phi",
    "normalized_phi",
    "signed_phi",
    "signed_normalized_phi",
    "partition_margin",
)


def _number(value):
    return None if value is None else float(value)


def sia_summary(sia):
    runner_up = getattr(sia, "runner_up", None)
    return {
        **{name: _number(getattr(sia, name, None)) for name in VALUES},
        "partition": sia.partition,
        "ties": tuple(tie.partition for tie in sia.ties),
        "runner_up": None
        if runner_up is None
        else (
            runner_up.partition,
            _number(runner_up.phi),
            _number(runner_up.normalized_phi),
            _number(runner_up.gap),
        ),
    }


def mip_summary(mip):
    state = mip.specified_state
    return {
        **{name: _number(getattr(mip, name, None)) for name in VALUES},
        "partition": mip.partition,
        "partition_ties": tuple(tie.partition for tie in mip.partition_ties),
        "state": None if state is None else tuple(state.state),
        "state_ties": tuple(
            (
                None
                if tie.specified_state is None
                else tuple(tie.specified_state.state),
                tie.partition,
            )
            for tie in mip.state_ties
        ),
    }


def divided(query, level, *starts):
    """Make a query as a campaign does if it divides the partitions among tasks.

    One range of partitions begins at each of ``starts`` and ends at the next one. What
    a range returns is saved and loaded before the results are combined.
    """
    outcomes = [
        evaluate_range(query, level, bounds)
        for bounds in zip(starts, (*starts[1:], None), strict=True)
    ]
    return combine_ranges(query, level, serialize.loads(serialize.dumps(outcomes)))
