"""Comparable scientific outputs of independent search implementations."""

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
