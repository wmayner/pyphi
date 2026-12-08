# pyright: strict
"""Run the PyPhi MCP server with ``python -m pyphi.mcp``."""

import sys

from pyphi.mcp import main

if __name__ == "__main__":
    sys.exit(main())
