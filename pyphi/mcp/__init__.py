# pyright: strict
"""A server through which AI assistants can use PyPhi.

It implements the Model Context Protocol (MCP). An assistant that is connected to it can
build substrates, analyze them, inspect and plot the results, and read a reference on the
theory. The server runs on your own computer and uses the PyPhi that is installed in its
environment. See :doc:`/howto/mcp-server` for how to set it up.

Install its dependency with ``pip install "pyphi[mcp]"``. The commands ``pyphi-mcp`` and
``python -m pyphi.mcp`` start the server, but usually the assistant's application does
this for you.

This package can be imported without the ``mcp`` extra. Only the server needs it.
"""

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the ``pyphi-mcp`` command, which starts the server or sets it up.

    If the ``mcp`` extra is missing, it prints how to install it.

    Parameters
    ----------
    argv : list of str, optional
        The command-line arguments. By default, those of the current process.

    Returns
    -------
    int
        The exit status: 0 for success and 1 for failure.
    """
    try:
        from .server import main as run
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] not in {"anyio", "mcp"}:
            raise
        sys.stderr.write(
            "pyphi-mcp needs the optional `mcp` dependency; install it with "
            '`pip install "pyphi[mcp]"`.\n'
        )
        return 1
    return run(argv)
