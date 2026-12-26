"""Stable survey identities, sampling policy and comparison across complete runs."""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import NamedTuple

SCIENTIFIC = (
    "pyphi/core/",
    "pyphi/formalism/",
    "pyphi/measures/",
    "pyphi/models/_",
    "pyphi/convert.py",
    "pyphi/distribution.py",
    "pyphi/numerics.py",
    "pyphi/relations.py",
    "pyphi/resolve_ties.py",
)


class Edit(NamedTuple):
    mutation: object
    key: str
    operator: str
    function: str


def index_edits(module, candidates, source):
    """Identify an edit within its file before filtering on changed lines.

    Key by containing function, source and replacement, independent of line
    shifts and mutmut numbering. Include the column and occurrence to keep
    repeated expressions distinct.
    """
    lines = source.splitlines()
    occurrences = Counter()
    indexed = []
    for c in candidates:
        func = c.contained_by_top_level_function
        # mutmut can return a top-level statement for module constants.
        name = func.name.value if hasattr(func, "name") else "<module>"
        span = c.source_span
        original = lines[span.start_line - 1 : span.end_line]
        replacement = module.code_for_node(c.mutated_node)
        key = json.dumps(
            [name, original, span.start_column, span.end_column, replacement]
        )
        occurrences[key] += 1
        digest = hashlib.blake2b(key.encode(), digest_size=12).hexdigest()
        operator = type(c.original_node).__name__
        if hasattr(c.original_node, "operator"):
            operator = type(c.original_node.operator).__name__
        indexed.append(Edit(c, f"{digest}-{occurrences[key]}", operator, name))
    return indexed


def sample(candidates, path, size, batch):
    """Cycle through a fixed permutation, visiting each edit before repeating."""
    if not size or len(candidates) <= size:
        return candidates
    shuffled = list(candidates)
    random.Random(str(path)).shuffle(shuffled)
    start = batch * size % len(shuffled)
    return (shuffled + shuffled)[start : start + size]


def budget(path: Path, count: int) -> int:
    """Reserve a visit per file and spend twice as much per scientific edit."""
    stride = 256 if path.as_posix().startswith(SCIENTIFIC) else 512
    return min(count, 16, 1 + count // stride)


def choose(edits, path, size, batch, previous, productive):
    """Keep uniform rotation independent of the adaptive part of the sample."""
    if size is not None:
        return sample(edits, path, size, batch)
    limit = budget(path, len(edits))
    rotating = limit - limit // 3
    chosen = sample(edits, path, rotating, batch)
    if len(chosen) == len(edits):
        return chosen

    included = {e.key for e in chosen}
    remaining = [e for e in edits if e.key not in included]
    # Every fourth week, staggered across files, recheck one old outcome.
    # Alternate between previous gaps and other kills. A regression can
    # occur even if no production code has changed.
    offset = batch + sum(path.as_posix().encode())
    if previous and offset % 4 == 0:
        known = [e for e in remaining if e.key in previous]
        if known:

            def priority(edit):
                row = previous[edit.key]
                gap = row["status"] == "survived" or row["recovered"]
                return (gap != (offset % 8 == 0), row["last"], edit.key)

            replay = min(known, key=priority)
            chosen.append(replay)
            remaining.remove(replay)
    if limit > rotating:
        random.Random(f"{path}:{batch}").shuffle(remaining)
        remaining.sort(key=lambda e: (e.key in previous, -productive.get(e.operator, 0)))
        chosen.extend(remaining[: limit - rotating])
    return chosen


def seed():
    """The pilot edits all survived once. Only their replay is tabulated."""
    files = {}
    with Path("test/data/mutation-survey.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            entries = files.setdefault(row["file"], {})
            if row["status"] not in ("killed", "survived") or row["id"] in entries:
                raise ValueError(f"Invalid pilot outcome for {row['id']}")
            entries[row["id"]] = {
                "function": row["function"],
                "line": int(row["line"]),
                "operator": row["operator"],
                "last": 0,
                "status": row["status"],
                "recovered": row["status"] == "killed",
            }
    return {"version": 1, "runs": 0, "files": files}


def read(path):
    if not path.exists():
        return seed()
    history = json.loads(path.read_text(encoding="utf-8"))
    if history["version"] != 1:
        raise ValueError(f"Unsupported mutation history in {path}")
    return history


def productivity(history):
    """Count distinct edits that exposed a gap and were later killed."""
    return Counter(
        row["operator"]
        for entries in history["files"].values()
        for row in entries.values()
        if row["recovered"]
    )


def update(history, results, path):
    """Annotate transitions and atomically persist only completed surveys."""
    history["runs"] += 1
    for module in results:
        entries = history["files"].setdefault(module["file"], {})
        for row in module["results"]:
            key = row["id"]
            old = entries.get(key, {})
            before = old.get("status")
            after = row["status"]
            row["previous"] = before
            # An edit with no usable test outcome cannot demonstrate that
            # an assertion weakened or recovered. Keep the last verdict.
            if after not in ("killed", "survived"):
                continue
            entries[key] = {
                "function": row["function"],
                "line": row["line"],
                "operator": row["operator"],
                "last": history["runs"],
                "status": after,
                "recovered": old.get("recovered", False)
                or (before == "survived" and after == "killed"),
            }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
