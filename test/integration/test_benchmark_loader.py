"""Ensure the nightly benchmark uses the revision installed by ASV."""

import shutil
import subprocess
import sys
from pathlib import Path


def test_fixtures_do_not_shadow_benchmarked_revision(tmp_path):
    root = Path(__file__).resolve().parents[2]
    bridge = Path("benchmarks/benchmarks/_fixtures.py")
    # Simulate ASV's separate checkout with a competing PyPhi module.
    target = tmp_path / bridge
    target.parent.mkdir(parents=True)
    shutil.copyfile(root / bridge, target)
    (tmp_path / "pyphi.py").write_text("raise AssertionError('loaded checkout')")

    # A fresh interpreter keeps pytest's already-imported pyphi out of the way.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "runpy.run_path(sys.argv[2])",
            str(root),
            str(target),
        ],
        check=True,
    )
