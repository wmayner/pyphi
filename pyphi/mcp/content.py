# pyright: strict
"""The reference documents on IIT and PyPhi that the server gives to assistants.

They are the Markdown files in ``pyphi/mcp/content``. An assistant receives the topics
``"primer"`` and ``"gotchas"`` when it connects, and can read every topic as a resource
or with the ``get_iit_reference`` tool. The functions here read the documents without the
server.
"""

from __future__ import annotations

import dataclasses
import inspect
from dataclasses import MISSING
from importlib import resources

#: Reference topics mapped to their Markdown file and a one-line description.
TOPICS: dict[str, tuple[str, str]] = {
    "primer": (
        "primer.md",
        "What IIT computes, what each of the server's tools does, and what they don't "
        "cover.",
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
        "How to change code for PyPhi 1.x, or for a release candidate of 2.0, so that "
        "it works with 2.0.",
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
        The document. ``"configuration"`` ends with a list of all options, from
        :func:`config_reference`.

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
        text += "\n" + config_reference()
    return text


def config_reference() -> str:
    """Return a list of all options of ``pyphi.config`` as Markdown text.

    The list is made from the options of the installed version of PyPhi.

    Returns
    -------
    str
        A section for each group of options (``numerics``, ``infrastructure``,
        ``formalism.iit`` and ``formalism.actual_causation``), with a description of the
        group and the name and default value of each option.
    """
    # Imported here to avoid a circular import at module load and to keep the
    # config the single source of truth for the option set.
    from pyphi.conf.formalism import ActualCausationConfig
    from pyphi.conf.formalism import IITConfig
    from pyphi.conf.infrastructure import InfrastructureConfig
    from pyphi.conf.numerics import NumericsConfig

    namespaces = [
        ("numerics", NumericsConfig),
        ("infrastructure", InfrastructureConfig),
        ("formalism.iit", IITConfig),
        ("formalism.actual_causation", ActualCausationConfig),
    ]
    lines = ["## Complete option reference", ""]
    for path, cls in namespaces:
        lines.append(f"### `pyphi.config.{path}`")
        lines.append("")
        doc = inspect.getdoc(cls)
        if doc:
            lines.append(doc)
            lines.append("")
        for field in dataclasses.fields(cls):
            if field.default is not MISSING:
                default = field.default
            elif field.default_factory is not MISSING:
                default = field.default_factory()
            else:
                default = None
            lines.append(f"- `{field.name}` (default `{default!r}`)")
        lines.append("")
    return "\n".join(lines)
