"""Tie-preserving merges of shard outputs.

New stride payloads carry exact partition scores and every candidate
that can survive the first tie-resolution criterion. Restoring the
original search order lets the merge replay any early exit, run the
same tie cascade as the unsharded search, and measure the margin against
the nearest competitor in the full evaluated sweep.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from pyphi import resolve_ties
from pyphi import serialize
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.models.explanation import sia_runner_up_key
from pyphi.models.mice import MaximallyIrreducibleCause
from pyphi.models.mice import MaximallyIrreducibleEffect

__all__ = [
    "build_distinction",
    "merge_purview_rias",
    "merge_sia_strides",
    "merge_stride_rias",
]


def _pin_key(ria: Any) -> str:
    spec = ria.specified_state
    return repr(spec.state) if spec is not None else "none"


def _global_sweep(entries: list[tuple[Any, dict]], tie_attr: str) -> tuple:
    """Restore the unsharded partition prefix and its selectable candidates."""
    scored: dict[int, float | None] = {}
    candidates: dict[int, Any] = {}
    encoded: dict[int, Any] = {}
    stops = []
    count = 0
    for winner, aux in entries:
        ties = (
            winner,
            *(peer for peer in getattr(winner, tie_attr) if peer is not winner),
        )
        for index, score in aux["scores"]:
            if index in scored:
                raise RuntimeError(f"duplicate partition index {index}")
            scored[index] = score
        candidates.update(
            zip(aux["tie_indices"], ties if aux["tie_indices"] else (), strict=True)
        )
        encoded.update(aux["candidates"])
        count += aux["partition_count"]
        if "stop_index" in aux:
            stops.append(aux["stop_index"])

    stop = min(stops, default=count - 1)
    prefix_size = min(stop + 1, count)
    prefix_indices = {index for index in scored if index < prefix_size}
    if len(prefix_indices) != prefix_size or any(
        index < 0 or index >= count for index in scored
    ):
        raise RuntimeError("incomplete partition indices in merged stride")
    if not (candidates.keys() | encoded.keys()) <= scored.keys():
        raise RuntimeError("candidate indices do not match evaluated partitions")
    candidates.update(
        (index, serialize.loads(json.dumps(payload).encode()))
        for index, payload in encoded.items()
        if index < prefix_size
    )
    indexed = [
        (index, candidates[index]) for index in sorted(candidates) if index < prefix_size
    ]
    return indexed, scored, prefix_size == count


def _exact_margin(winner_index: int, scores: dict[int, float | None]) -> float | None:
    if len(scores) < 2 or any(score is None for score in scores.values()):
        return None
    normalized = {
        index: float(score) for index, score in scores.items() if score is not None
    }
    rival = min(value for index, value in normalized.items() if index != winner_index)
    return max(0.0, rival - normalized[winner_index])


def _ordered_candidates(entries: list[tuple[Any, dict]], tie_attr: str) -> list[Any]:
    """Expand shard-local peers in the original partition enumeration order."""
    indexed = []
    for winner, aux in entries:
        ties = (
            winner,
            *(peer for peer in getattr(winner, tie_attr) if peer is not winner),
        )
        indices = aux["tie_indices"]
        if not indices:
            continue
        if "partition_count" not in aux and tie_attr == "partition_ties":
            # Older mechanism records did not put the serialized winner first.
            indices = [
                aux["pin_winner_index"],
                *(i for i in indices if i != aux["pin_winner_index"]),
            ]
        indexed.extend(zip(indices, ties, strict=True))
    indexed.sort(key=lambda pair: pair[0])
    return [candidate for _, candidate in indexed]


def _complete_sweep(entries: list[tuple[Any, dict]]) -> bool:
    return all(
        shard.partition_margin is not None or aux.get("partition_count") == 1
        for shard, aux in entries
    )


def _merged_partition_margin(
    winner: Any, entries: list[tuple[Any, dict]]
) -> float | None:
    """Use each stride's best candidate and nearest other candidate."""
    if winner.normalized_phi is None or not _complete_sweep(entries):
        return None
    winning_value = float(winner.normalized_phi)
    rivals = []
    for shard, _ in entries:
        value = float(shard.normalized_phi)
        if shard is not winner:
            rivals.append(value)
        if shard.partition_margin is not None:
            rivals.append(value + float(shard.partition_margin))
    return max(0.0, min(rivals) - winning_value) if rivals else None


def merge_stride_rias(entries: list[tuple[Any, dict]]) -> Any:
    """Merge the strides of one (mechanism, direction, purview).

    Each entry pairs one stride's **per-pin local minimum** — one RIA per
    specified-state pin, minimized over the stride's own partition slice
    (one single entry per stride for pin-less formalisms) — with its aux
    record, which identifies the pin and gives the global indices of its
    tied partitions.

    φ per pin is a minimum over partitions and pin selection is a maximum
    over pins, so the merge takes the cross-stride minimum per pin first
    — every stride reports every pin, so this is the true global minimum
    — and only then runs the state cascade over the per-pin global
    winners, exactly as the unsharded search does. Per pin, candidates
    are restored to global enumeration order so ties resolve to the
    identical representative a full sweep selects.
    """
    per_pin: dict[str, list[tuple[Any, dict]]] = {}
    for pin, aux in entries:
        per_pin.setdefault(aux["pin_key"], []).append((pin, aux))
    pin_winners = []
    for group in per_pin.values():
        if all("scores" in aux for _, aux in group):
            indexed, scores, complete = _global_sweep(group, "partition_ties")
            ties = (
                tuple(resolve_ties.partitions(c for _, c in indexed))
                if indexed
                else (group[0][0],)
            )
            margin = None
            if indexed and complete:
                winner_index = next(i for i, c in indexed if c is ties[0])
                margin = _exact_margin(winner_index, scores)
        else:
            candidates = _ordered_candidates(group, "partition_ties")
            ties = (
                tuple(resolve_ties.partitions(candidates))
                if candidates
                else (group[0][0],)
            )
            margin = _merged_partition_margin(ties[0], group)
        for tie in ties:
            tie.set_partition_ties(ties)
        ties[0].partition_margin = margin
        pin_winners.append(ties[0])
    state_ties = tuple(resolve_ties.states(pin_winners))
    for tie in state_ties:
        tie.set_state_ties(state_ties)
    return state_ties[0]


def merge_purview_rias(
    direction: Direction, rias: list, canonical_purviews: list
) -> Any:
    """Merge per-purview RIAs into the MICE (mirrors ``find_mice``'s tail)."""
    mice_cls = (
        MaximallyIrreducibleCause
        if direction == Direction.CAUSE
        else MaximallyIrreducibleEffect
    )
    order = {tuple(p): i for i, p in enumerate(canonical_purviews)}
    rias = sorted(rias, key=lambda ria: order[tuple(ria.purview)])
    all_mice = [mice_cls(ria) for ria in rias]
    ties = tuple(resolve_ties.purviews(all_mice))
    for tie in ties:
        tie.set_purview_ties(ties)
    winner = ties[0]
    others = [m for m in all_mice if m is not winner]
    if others:
        # numerics: exact — reported margin, not a selection.
        best_rival = max(float(m.phi) for m in others)
        # numerics: exact — reported margin, not a selection.
        winner.purview_margin = max(0.0, float(winner.phi) - best_rival)
    return winner


def build_distinction(mechanism: Any, mic: Any, mie: Any) -> Any:
    """Assemble a distinction from a merged MIC and MIE."""
    from pyphi.models import Distinction

    return Distinction(mechanism=tuple(mechanism), cause=mic, effect=mie)


def _merge_sia_partition_candidates(entries: list[tuple[Any, dict]]) -> Any:
    """Cross-stride minimum over one partition sweep (one state pair)."""
    if all("scores" in aux for _, aux in entries):
        indexed, scores, complete = _global_sweep(entries, "ties")
        candidates = [c for _, c in indexed]
        ties = tuple(resolve_ties.sias(candidates))
        winner = ties[0]
        winner_index = next(i for i, c in indexed if c is winner)
        # A system analysis is immutable; the merge finishes the one it
        # selected, as the in-process search does.
        object.__setattr__(
            winner,
            "partition_margin",
            _exact_margin(winner_index, scores) if complete else None,
        )
        object.__setattr__(
            winner,
            "runner_up",
            (
                _system_runner_up(winner, entries, candidates, exact=True)
                if complete
                else None
            ),
        )
    else:
        candidates = _ordered_candidates(entries, "ties")
        ties = tuple(resolve_ties.sias(candidates))
        winner = ties[0]
        object.__setattr__(
            winner, "partition_margin", _merged_partition_margin(winner, entries)
        )
        object.__setattr__(
            winner,
            "runner_up",
            (
                _system_runner_up(winner, entries, candidates, exact=False)
                if _complete_sweep(entries)
                else None
            ),
        )
    for tie in ties:
        tie.resolve_system_state()
        tie.set_ties(ties)
    return winner


def _system_runner_up(winner: Any, entries: list, candidates: list, exact: bool) -> Any:
    key, normalized = sia_runner_up_key(config.formalism.iit.sia_tie_resolution)
    if exact:
        ranked = sorted(
            record for _, aux in entries for record in aux["runner_candidates"]
        )
        rivals = [
            SimpleNamespace(
                phi=phi,
                normalized_phi=nphi,
                partition=serialize.loads(json.dumps(partition).encode()),
            )
            for _, phi, nphi, partition in ranked
        ]
    else:
        rivals = [
            *candidates,
            *(shard.runner_up for shard, _ in entries if shard.runner_up is not None),
        ]
    return runner_up_from_candidates(rivals, key(winner), key=key, normalized=normalized)


def merge_sia_strides(entries: list[tuple[Any, dict]], system: Any = None) -> Any:
    """Merge SIA strides.

    A stride whose analysis short-circuited to a null result (e.g. the
    system lacks strong connectivity) never consulted its partition slice;
    every stride of the cell then carries the identical result, and any
    one of them is the merge.

    Entries carrying a ``pair_key`` aux field are per-(cause, effect)
    specified-state-pair local minima: φ_s per pair is a minimum over
    partitions and pair selection is a cascade over pairs, so the merge
    takes the cross-stride minimum per pair first — every stride reports
    every pair — and then runs the same pair-selection cascade the
    unsharded search runs (:func:`pyphi.formalism.iit4._resolve_pair_sias`,
    which needs ``system`` for Composition escalation and the canonical
    tie-break). Entries without ``pair_key`` are single-sweep results
    (pin-less formalisms, or a cell with an untied specified state) and
    merge as a plain cross-stride minimum with global order restored.
    """
    for sia, aux in entries:
        if aux.get("short_circuit"):
            return sia
    per_pair: dict[tuple, list[tuple[Any, dict]]] = {}
    unpaired: list[tuple[Any, dict]] = []
    for sia, aux in entries:
        if "pair_key" in aux:
            per_pair.setdefault(tuple(map(_as_key, aux["pair_key"])), []).append(
                (sia, aux)
            )
        else:
            unpaired.append((sia, aux))
    if not per_pair:
        if len(unpaired) == 1:
            # IIT 3.0 runs the whole sweep in its only stride, including
            # its pre-tiebreak peer set and the original runner-up.
            sia, aux = unpaired[0]
            if "winner_tie_index" in aux:
                # The serializer places the winner ahead of its peers.
                peers = [tie for tie in sia.ties if tie is not sia]
                peers.insert(aux["winner_tie_index"], sia)
                sia.set_ties(peers)
            return sia
        return _merge_sia_partition_candidates(unpaired)
    if unpaired:
        raise ValueError(
            "cannot merge a mix of per-pair and single-sweep SIA stride entries"
        )
    if system is None:
        raise ValueError("merging per-pair SIA strides requires the system")
    from pyphi.formalism.iit4 import merge_pair_minima

    merged_pairs = {
        key: _merge_sia_partition_candidates(pair_entries)
        for key, pair_entries in per_pair.items()
    }
    return merge_pair_minima(system, merged_pairs)


def _as_key(value: Any) -> Any:
    """Normalize a serialized pair-key component (lists round-trip as
    tuples; ``None`` stays ``None``)."""
    return tuple(value) if isinstance(value, list) else value
