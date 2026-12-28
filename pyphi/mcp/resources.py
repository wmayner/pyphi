# pyright: strict
"""The reference documents on IIT and PyPhi, as resources and as a tool.

The server offers each document of :mod:`pyphi.mcp.content` in two ways: as the resource
``pyphi://theory/<topic>``, and through the tool ``get_iit_reference``, for clients that
do not show resources to the assistant.
"""

from __future__ import annotations

from typing import Any

from . import content


def register(mcp: Any) -> None:
    """Add the reference documents and the ``get_iit_reference`` tool to a server.

    Parameters
    ----------
    mcp : FastMCP
        The server.
    """

    def _make_reader(topic: str) -> Any:
        def read() -> str:
            return content.load(topic)

        return read

    for topic in content.TOPICS:
        mcp.resource(
            f"pyphi://theory/{topic}",
            name=f"IIT reference: {topic}",
            description=content.TOPICS[topic][1],
            mime_type="text/markdown",
        )(_make_reader(topic))

    @mcp.tool()
    def get_iit_reference(topic: str = "") -> str:  # pyright: ignore[reportUnusedFunction]
        """Read the reference on IIT and PyPhi that comes with the server.

        Read the relevant topic before you build a substrate or interpret φₛ and Φ.

        Parameters
        ----------
        topic : str
            The topic, such as ``"theory"``. Leave it empty for a list of the topics.

        Returns
        -------
        str
            The document, in Markdown, or the topics with a description of each.
        """
        if not topic:
            lines = ["Available IIT reference topics:", ""]
            lines += [f"- {name}: {desc}" for name, desc in content.topics().items()]
            lines += ["", "Call get_iit_reference(topic) to read one."]
            return "\n".join(lines)
        return content.load(topic)
