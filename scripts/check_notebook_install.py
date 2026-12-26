"""Run the demo's installation cell outside the repository in an empty kernel."""

import contextlib
import json
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell

DEMO = Path(__file__).resolve().parents[1] / "docs/examples/IIT_4.0_demo.ipynb"


def main():
    cells = json.loads(DEMO.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(c["source"] for c in cells if c["cell_type"] == "code"))
    (install,) = (line.strip() for line in source.splitlines() if "%pip install" in line)
    if len(sys.argv) == 2:
        wheel = Path(sys.argv[1]).resolve(strict=True)
        source = source.replace(install, f'%pip install "{wheel}"')
    if find_spec("pyphi") is not None:
        raise SystemExit("Start without PyPhi installed")
    with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
        shell = InteractiveShell.instance()
        shell.run_cell(source).raise_error()
        if "pyphi" not in shell.user_ns:
            raise SystemExit("Installation cell did not import PyPhi")
        print("Imported", shell.user_ns["pyphi"].__file__)


if __name__ == "__main__":
    main()
