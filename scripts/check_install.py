"""Exercise the published README and distribution contents with Python -I."""

import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import pyphi
from pyphi import numerics


def main():
    dist = distribution("pyphi")
    print("PyPhi", dist.version, platform.platform(), platform.machine(), sys.version)
    np.show_config()
    assert pyphi.__file__ and dist.version == pyphi.__version__
    if len(sys.argv) == 2:
        assert dist.version == sys.argv[1]
    assert (files("pyphi") / "py.typed").is_file()
    skills = files("pyphi.mcp") / "skills"
    assert (skills / "pyphi" / "SKILL.md").is_file()
    assert not (skills / "iit").is_dir()
    assert {
        entry.name for entry in dist.entry_points if entry.group == "console_scripts"
    } == {
        "pyphi-mcp",
        "pyphi-campaign",
    }
    for command in ("pyphi-mcp", "pyphi-campaign"):
        process = subprocess.run(
            [command, "--help"], capture_output=True, timeout=60, check=False
        )
        if command == "pyphi-mcp" and find_spec("mcp") is None:
            assert process.returncode == 1 and b"pyphi[mcp]" in process.stderr
        else:
            process.check_returncode()

    # Exercise the example shipped in the wheel, including its public names.
    code = dist.read_text("METADATA").split("## Example\n", 1)[1]
    example = re.search(r"```python\n(.*?)\n```", code, re.DOTALL)
    assert example
    namespace = {}
    exec(compile(example[1], "README.md", "exec"), namespace)
    result = namespace["analysis"]
    assert math.isclose(float(result.phi), 0.04049680811800557, abs_tol=1e-12)
    assert math.isclose(float(result.big_phi), 1.5626864699045708, abs_tol=1e-12)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "analysis.json"
        result.save(path)
        saved = pyphi.Analysis.load(path)
        assert (saved.phi, saved.big_phi) == (result.phi, result.big_phi)

    # Worker processes need more of the installed packages than the example does.
    with pyphi.config.override(parallel_workers=2, progress_bars=False):
        processes = pyphi.parallel.map_reduce(
            lambda _: os.getpid(), range(2), parallel=True, chunksize=1
        )
    assert os.getpid() not in processes

    assert pyphi.convert.state2le_index((0, 1, 1)) == 6
    mixed = pyphi.examples.gomez_p53_mdm2_substrate()
    assert tuple(map(len, mixed.state_space)) == (3, 2, 2)
    assert numerics.is_zero(1e-6, precision=6)
    assert not numerics.is_zero(math.nextafter(1e-6, math.inf), precision=6)


if __name__ == "__main__":
    main()
