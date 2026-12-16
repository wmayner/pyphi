"""Bridge the shared perf harness into ASV benchmarks.

ASV installs a separate PyPhi wheel for each revision. Expose the
checkout only while locating its ``test`` package. Leaving it ahead of
site-packages would time the checkout on both sides of the comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import test  # noqa: F401  # Load the local package before the stdlib namesake.
finally:
    sys.path.pop(0)

from test.golden.perf import FIXTURES_BY_NAME
from test.golden.perf import FRAMES
from test.golden.perf import GRAINS
from test.golden.perf import applies
from test.golden.perf import build_system
from test.golden.perf import count_calls
from test.golden.perf import run_grain
from test.golden.scale import SCALE_CASES
from test.golden.scale import scale_case

__all__ = [
    "FIXTURES_BY_NAME",
    "FRAMES",
    "GRAINS",
    "SCALE_CASES",
    "applies",
    "build_system",
    "count_calls",
    "run_grain",
    "scale_case",
]
