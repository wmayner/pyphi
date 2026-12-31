"""Execute a notebook in place and record a hash of its code cells.

The stored outputs are what the docs render; the hash lets a fast test detect
code edits made without re-executing. Cells tagged ``skip-execution`` are
left untouched.
"""

import asyncio
import hashlib
import sys
from pathlib import Path


def code_hash(nb) -> str:
    """SHA-256 over the sources of the notebook's code cells, in order.

    Accepts an nbformat notebook or the plain JSON dictionary of one.
    """
    h = hashlib.sha256()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"]
            if not isinstance(source, str):
                source = "".join(source)
            h.update(source.encode())
            h.update(b"\0")
    return h.hexdigest()


def execute(nb, path: Path) -> None:
    """Execute the notebook in its own directory and close the client loop."""
    from nbclient import NotebookClient

    client = NotebookClient(
        nb,
        timeout=1800,
        # Times would change in every cell each time the outputs are stored.
        record_timing=False,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    # ZeroMQ needs add_reader, which the default Windows event loop lacks.
    # Keep the selector local to this execution and close it after kernel cleanup.
    asyncio.run(client.async_execute(), loop_factory=asyncio.SelectorEventLoop)


def main(path: str) -> None:
    import nbformat

    file = Path(path)
    nb = nbformat.read(file, as_version=4)
    execute(nb, file)
    nb.metadata.setdefault("pyphi", {})["code_hash"] = code_hash(nb)
    nbformat.write(nb, file)
    n = sum(c.cell_type == "code" for c in nb.cells)
    print(f"executed {n} code cells; hash {nb.metadata['pyphi']['code_hash'][:12]}")


if __name__ == "__main__":
    main(sys.argv[1])
