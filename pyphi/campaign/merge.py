"""Combine the outputs of tasks that each did part of a search.

The result is the same as that of a search that was not divided. Each task
returns a :class:`~pyphi.campaign.models.StrideSummary` with every partition
that could win or tie. The functions here put these back in their original
order, stop where the undivided search would have stopped, and resolve ties in
the same way.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pyphi import resolve_ties
from pyphi.campaign.models import StrideSummary
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism.iit4 import _partition_scores as scores
from pyphi.formalism.queries import _partition_replay
from pyphi.formalism.queries import finalize_mice
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.models.explanation import sia_runner_up_key

__all__ = [
    "build_distinction",
    "merge_purview_rias",
    "merge_sia_strides",
    "merge_stride_rias",
]


def _pin_key(ria: Any) -> str:
    spec = ria.specified_state
    return repr(spec.state) if spec is not None else "none"


def _global_sweep(
    entries: list[tuple[Any, StrideSummary]], tie_attr: str
) -> tuple[list[tuple[int, Any]], list[tuple[int, float]], bool, bool]:
    """Put the candidates of all the tasks in order, up to where the search stops.

    Raises RuntimeError unless every part ``0`` to ``k - 1`` is present once and
    evaluated all its partitions up to that point. Returns
    ``(indexed_candidates, all_min_scores, all_scores_present, complete)``.
    """
    if not entries:
        raise RuntimeError("cannot merge empty stride entries")
    ks = {summary.stride[1] for _, summary in entries}
    if len(ks) != 1:
        raise RuntimeError(f"inconsistent stride divisors in merge: {sorted(ks)}")
    k = ks.pop()
    seen_offsets: set[int] = set()
    candidates: dict[int, Any] = {}
    min_scores: list[tuple[int, float]] = []
    all_scores_present = True
    stops: list[int] = []
    total_count = 0

    for winner, summary in entries:
        offset, step = summary.stride
        if offset < 0 or offset >= step:
            raise RuntimeError(f"invalid stride {(offset, step)!r}")
        if offset in seen_offsets:
            raise RuntimeError(f"duplicate stride offset {offset} of {step}")
        seen_offsets.add(offset)
        total_count += summary.partition_count
        if not summary.all_scores_present:
            all_scores_present = False
        min_scores.extend(summary.min_scores)
        if summary.stop_index is not None:
            stops.append(summary.stop_index)

        if summary.partition_count == 0 and winner is None:
            continue
        ties = (
            winner,
            *(peer for peer in getattr(winner, tie_attr) if peer is not winner),
        )
        if summary.tie_indices:
            for index, tie in zip(summary.tie_indices, ties, strict=True):
                if index in candidates:
                    raise RuntimeError(f"duplicate partition index {index}")
                candidates[index] = tie
        for index, cand in summary.extra_candidates:
            if index in candidates:
                raise RuntimeError(f"duplicate partition index {index}")
            candidates[index] = cand

    if len(seen_offsets) != k:
        missing = sorted(set(range(k)) - seen_offsets)
        raise RuntimeError(f"missing stride offset(s) {missing} of {k}")

    if total_count == 0:
        return [], [], False, False

    stop = min(stops, default=total_count - 1)
    prefix_size = min(stop + 1, total_count)
    complete = prefix_size == total_count
    for _, summary in entries:
        offset, step = summary.stride
        expected_prefix = (
            (prefix_size - 1 - offset) // step + 1 if offset < prefix_size else 0
        )
        if summary.evaluated_count < expected_prefix:
            raise RuntimeError("incomplete partition indices in merged stride")
        if summary.evaluated_count < summary.partition_count:
            complete = False
        for idx, _ in summary.min_scores:
            if idx < 0 or idx >= total_count:
                raise RuntimeError("partition score index out of range")

    if any(idx < 0 or idx >= total_count for idx in candidates):
        raise RuntimeError("candidate indices do not match evaluated partitions")

    indexed = [
        (index, candidates[index]) for index in sorted(candidates) if index < prefix_size
    ]
    return indexed, min_scores, all_scores_present, complete


def _exact_margin(
    winner_index: int,
    winner_score: float | None,
    min_scores: list[tuple[int, float]],
    all_scores_present: bool,
) -> float | None:
    """Return the gap in normalized φ between the winner and the next partition."""
    if winner_score is None or not all_scores_present:
        return None
    rivals = [score for index, score in min_scores if index != winner_index]
    if not rivals:
        return None
    return max(0.0, min(rivals) - float(winner_score))


def _refined_margin(
    indexed: list[tuple[int, Any]],
    winner: Any,
    minima: list[tuple[int, float]],
    present: bool,
    replay: scores.Replay | None,
) -> float | None:
    """Return the margin, computed again if rounding could affect it."""
    index = next(i for i, c in indexed if c is winner)
    gap = _exact_margin(index, winner.normalized_phi, minima, present)
    if (
        replay
        and gap is not None
        # numerics: exact — a screen for replay of the original losses.
        and gap <= scores.GUARD * max(1, abs(winner.normalized_phi))
    ):
        peers = [c for _, c in indexed if c is not winner]
        if peers:
            return replay.margin(winner, peers)
    if (
        replay is None
        and gap is not None
        and config.formalism.iit.version != "IIT_3_0"
        and winner.normalized_phi is not None
    ):
        w = float(winner.normalized_phi)
        if scores.float_ties_minimum(w + gap, w):
            return 0.0
    return gap


def merge_stride_rias(
    entries: list[tuple[Any, StrideSummary]], *, system: Any = None
) -> Any:
    """Combine the parts of one search over a mechanism's partitions.

    The minimum over partitions is found for each specified state first. The
    state is then chosen among these, as in an undivided search.

    Parameters
    ----------
    entries : list of tuple
        The ``(analysis, summary)`` of each part and specified state.
    system : System, optional
        The system. If given, partitions whose φ differ by less than rounding
        error are compared again.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis of the mechanism over the purview.
    """
    per_pin: dict[str, list[tuple[Any, StrideSummary]]] = {}
    for pin, summary in entries:
        key = summary.pin_key if summary.pin_key is not None else _pin_key(pin)
        per_pin.setdefault(key, []).append((pin, summary))

    pin_winners = []
    for group in per_pin.values():
        indexed, min_scores, all_scores_present, complete = _global_sweep(
            group, "partition_ties"
        )
        candidates = [c for _, c in indexed]
        replay = _partition_replay(system, candidates) if system is not None else None
        lex_key = None
        if system is not None and candidates:
            from pyphi.automorphism import canonical_partition_key_fn

            sample = candidates[0]
            lex_key = canonical_partition_key_fn(
                system,
                mechanism=sample.mechanism,
                purview=sample.purview,
                specified_state=getattr(sample, "specified_state", None),
            )
        ties = (
            tuple(
                resolve_ties.partitions(
                    candidates, partition_replay=replay, lex_key=lex_key
                )
            )
            if indexed
            else (group[0][0],)
        )
        margin = None
        if indexed and complete:
            margin = _refined_margin(
                indexed, ties[0], min_scores, all_scores_present, replay
            )
        for tie in ties:
            tie.set_partition_ties(ties)
        ties[0].partition_margin = margin
        pin_winners.append(ties[0])

    state_ties = tuple(resolve_ties.states(pin_winners))
    for tie in state_ties:
        tie.set_state_ties(state_ties)
    return state_ties[0]


def merge_purview_rias(
    direction: Direction,
    rias: list[Any],
    canonical_purviews: list[tuple[int, ...]],
    *,
    system: Any = None,
    mechanism: tuple[int, ...] | None = None,
) -> Any:
    """Choose a mechanism's cause or effect from its analyses over the purviews.

    Parameters
    ----------
    direction : Direction
        Cause or effect.
    rias : list of RepertoireIrreducibilityAnalysis
        The analysis over each purview.
    canonical_purviews : list of tuple
        The purviews in the order of an undivided search.
    system : System, optional
        The system.
    mechanism : tuple of int, optional
        The unit indices of the mechanism.

    Returns
    -------
    MaximallyIrreducibleCause or MaximallyIrreducibleEffect
        The cause or effect with the highest φ, along with any ties.
    """
    return finalize_mice(
        direction,
        rias,
        canonical_purviews,
        system=system,
        mechanism=mechanism,
    )


def build_distinction(mechanism: Any, mic: Any, mie: Any) -> Any:
    """Return the distinction with the given mechanism, cause and effect."""
    from pyphi.models import Distinction

    return Distinction(mechanism=tuple(mechanism), cause=mic, effect=mie)


def _system_runner_up(
    winner: Any, entries: list[tuple[Any, StrideSummary]], replay: scores.Replay | None
) -> Any:
    """Find the runner-up of the whole system search."""
    key, normalized = sia_runner_up_key(config.formalism.iit.sia_tie_resolution)
    ranked = sorted(
        (rc for _, summary in entries for rc in summary.runner_candidates),
        key=lambda rc: rc.index,
    )
    if not ranked:
        return None
    rivals = [
        SimpleNamespace(
            phi=rc.phi,
            normalized_phi=rc.normalized_phi,
            partition=rc.partition,
        )
        for rc in ranked
    ]
    if replay:
        return scores.runner_up(
            winner, rivals, config.formalism.iit.sia_tie_resolution, replay
        )
    return runner_up_from_candidates(rivals, key(winner), key=key, normalized=normalized)


def _merge_sia_partition_candidates(
    entries: list[tuple[Any, StrideSummary]], system: Any
) -> Any:
    """Find the minimum over a system's partitions for one pair of specified states."""
    indexed, min_scores, all_scores_present, complete = _global_sweep(entries, "ties")
    candidates = [c for _, c in indexed]
    state = getattr(candidates[0], "system_state", None)
    replay = None
    if system is not None and state is not None:
        replay = scores.Replay(
            system,
            {d: tuple(state[d].state) for d in Direction.both() if state[d] is not None},
        )
    lex_key = None
    if system is not None:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(
            system,
            state_pair=(
                None
                if (state is None or state.cause is None)
                else tuple(state.cause.state),
                None
                if (state is None or state.effect is None)
                else tuple(state.effect.state),
            ),
        )
    ties = tuple(resolve_ties.sias(candidates, partition_replay=replay, lex_key=lex_key))
    winner = ties[0]
    object.__setattr__(
        winner,
        "partition_margin",
        _refined_margin(indexed, winner, min_scores, all_scores_present, replay)
        if complete
        else None,
    )
    object.__setattr__(
        winner,
        "runner_up",
        _system_runner_up(winner, entries, replay) if complete else None,
    )
    for tie in ties:
        tie.resolve_system_state()
        tie.set_ties(ties)
    return winner


def merge_sia_strides(
    entries: list[tuple[Any, StrideSummary]], system: Any = None
) -> Any:
    """Combine the parts of the search for a system's φₛ.

    Parameters
    ----------
    entries : list of tuple
        The ``(analysis, summary)`` of each part.
    system : System, optional
        The system. Required if there are several specified states.

    Returns
    -------
    SystemIrreducibilityAnalysis
        The analysis of the system.
    """
    from pyphi.formalism._reuse import record_search

    result = _merge_sia_strides(entries, system)
    if system is None or getattr(result, "system_fingerprint", None) is not None:
        return result
    return record_search(system, result)


def _merge_sia_strides(entries: list[tuple[Any, StrideSummary]], system: Any) -> Any:
    for sia, summary in entries:
        if summary.short_circuit:
            return sia
        if summary.whole_sia:
            if summary.winner_tie_index is not None and getattr(sia, "ties", None):
                peers = [tie for tie in sia.ties if tie is not sia]
                peers.insert(summary.winner_tie_index, sia)
                sia.set_ties(peers)
            return sia

    per_pair: dict[tuple[Any, Any], list[tuple[Any, StrideSummary]]] = {}
    unpaired: list[tuple[Any, StrideSummary]] = []
    # Filtering may remove every partition from a stride. Its offset is
    # still needed to prove coverage for every surviving state pair.
    empty: list[tuple[Any, StrideSummary]] = []
    for sia, summary in entries:
        if sia is None and summary.partition_count == 0:
            empty.append((sia, summary))
        elif summary.pair_key is not None:
            per_pair.setdefault(summary.pair_key, []).append((sia, summary))
        else:
            unpaired.append((sia, summary))

    if empty and len(empty) == len(entries):
        _global_sweep(empty, "ties")
        if system is None:
            raise ValueError("an empty SIA search requires the system")
        return system.sia()

    if not per_pair:
        if len(unpaired) == 1 and unpaired[0][1].stride == (0, 1):
            sia, summary = unpaired[0]
            if summary.winner_tie_index is not None and getattr(sia, "ties", None):
                peers = [tie for tie in sia.ties if tie is not sia]
                peers.insert(summary.winner_tie_index, sia)
                sia.set_ties(peers)
            return sia
        return _merge_sia_partition_candidates(unpaired + empty, system)

    if unpaired:
        raise ValueError(
            "cannot merge a mix of per-pair and single-sweep SIA stride entries"
        )
    if system is None:
        raise ValueError("merging per-pair SIA strides requires the system")
    from pyphi.formalism.iit4 import merge_pair_minima

    merged_pairs = {
        key: _merge_sia_partition_candidates(pair_entries + empty, system)
        for key, pair_entries in per_pair.items()
    }
    return merge_pair_minima(system, merged_pairs)
