"""Regenerate test/data/perf/call_counts.json (the perf-counter gate pins).

Run after a deliberate algorithm change that alters call structure:

    uv run python scripts/gen_perf_counts.py

Review the JSON diff exactly like a phi golden.
"""

from __future__ import annotations

import json
from pathlib import Path

from test.golden.perf import GATE_SUBSET
from test.golden.perf import pinned_counts

_OUT = (
    Path(__file__).resolve().parents[1] / "test" / "data" / "perf" / "call_counts.json"
)


def main() -> None:
    pins = {key: pinned_counts(key) for key in sorted(GATE_SUBSET)}
    for key, counts in pins.items():
        print(f"{key}: {counts}")
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    print(f"wrote {_OUT}")


if __name__ == "__main__":
    main()
