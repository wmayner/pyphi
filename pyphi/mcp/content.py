# pyright: strict
"""The reference documents on IIT and PyPhi that the server gives to assistants.

They are the Markdown files in ``pyphi/mcp/content``. An assistant receives the topic
``"primer"`` when it connects, and can read every topic as a resource or with the
``get_iit_reference`` tool. The functions here read the documents without the server.
"""

from __future__ import annotations

from importlib import resources

from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.conf.snapshot import ConfigSnapshot

#: Reference topics mapped to their Markdown file and a one-line description.
TOPICS: dict[str, tuple[str, str]] = {
    "primer": (
        "primer.md",
        "The most common mistakes in one line each, and how to work with the server's "
        "tools.",
    ),
    "theory": (
        "theory.md",
        "What the quantities mean: the postulates, φₛ and Φ, distinctions and "
        "relations, and actual causation.",
    ),
    "equations": (
        "equations.md",
        "The equations of IIT, with the number of each in its paper.",
    ),
    "gotchas": (
        "gotchas.md",
        "Mistakes that lead to wrong results or wrong explanations: the order of "
        "states, φₛ and Φ, φₛ = 0, ties, and others.",
    ),
    "interpreting-results": (
        "interpreting-iit-results.md",
        "How to explain a result in plain language.",
    ),
    "building-systems": (
        "building-iit-systems.md",
        "How to turn a description of some units into a network for PyPhi.",
    ),
    "migration": (
        "migration.md",
        "How to change code for PyPhi 1.x so that it works with 2.0, which results "
        "change without an error, and where to find all new names.",
    ),
    "configuration": (
        "configuration.md",
        "How to change settings and how to use an earlier version of IIT, with a list "
        "of all settings.",
    ),
    "performance": (
        "performance.md",
        "Which sizes are practical, how to estimate the time, and what to do about "
        "analyses that take long.",
    ),
    "parallelization": (
        "parallelization.md",
        "How to use several cores, and which computations they make faster.",
    ),
    "campaigns": (
        "campaigns.md",
        "How to divide a long computation into jobs, for one computer or for a cluster.",
    ),
    "visualization": (
        "visualization.md",
        "How to plot results and save the figures.",
    ),
    "workflows": (
        "workflows.md",
        "Which function to use for the tasks that the tools don't cover, such as the "
        "search for complexes and grains, sweeps, actual causation, and estimation "
        "from data.",
    ),
    "reproducible-work": (
        "reproducible-work.md",
        "How to write a script whose results can be repeated and cited.",
    ),
    "documentation": (
        "documentation.md",
        "Where to find what in PyPhi's documentation, and how to read it with a "
        "program.",
    ),
}


def topics() -> dict[str, str]:
    """Return the topics of the reference documents, with a description of each.

    Returns
    -------
    dict[str, str]
        The description of each topic, by the name that :func:`load` takes.
    """
    return {name: description for name, (_, description) in TOPICS.items()}


def load(topic: str) -> str:
    """Return a reference document as Markdown text.

    Parameters
    ----------
    topic : str
        The name of a topic, from :func:`topics`.

    Returns
    -------
    str
        The document. ``"configuration"`` ends with the settings of the installed
        version of PyPhi and their defaults.

    Raises
    ------
    KeyError
        If there is no such topic.

    Examples
    --------
    >>> load("gotchas").splitlines()[0]
    '# IIT and PyPhi gotchas'
    """
    try:
        filename, _ = TOPICS[topic]
    except KeyError:
        available = ", ".join(sorted(TOPICS))
        raise KeyError(
            f"Unknown reference topic {topic!r}. Available topics: {available}."
        ) from None
    text = (resources.files(__package__) / "content" / filename).read_text(
        encoding="utf-8"
    )
    if topic == "configuration":
        defaults = ConfigSnapshot(
            FormalismConfig(), InfrastructureConfig(), NumericsConfig()
        )
        text += f"\n## All settings with their defaults\n\n```yaml\n{defaults}\n```\n"
    return text
