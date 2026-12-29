"""Reading and writing of YAML configuration files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from pyphi.exceptions import ConfigurationError


def as_yaml(options: Mapping[str, Any]) -> str:
    """Return options as YAML, in the form of a configuration file."""

    def plain(value: Any) -> Any:
        if isinstance(value, Mapping):
            return dict(value)
        return list(value) if isinstance(value, tuple) else value

    values = {name: plain(value) for name, value in options.items()}
    return yaml.safe_dump(values, sort_keys=False, default_flow_style=False).rstrip()


def _syntax_error(error: yaml.YAMLError) -> str:
    """Return a message for a YAML syntax error, with its line and column if known."""
    mark = getattr(error, "problem_mark", None)
    where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
    problem = getattr(error, "problem", None) or " ".join(str(error).split())
    context = getattr(error, "context", None)
    if context:
        problem = f"{context}, {problem}"
    return f"it is not valid YAML{where}: {problem.rstrip('.')}."


def read_options(path: str | Path) -> dict[Any, Any]:
    """Return the options in a YAML configuration file.

    ``pyphi.config.load_yaml`` reads a file and applies it.

    Parameters
    ----------
    path : str or Path
        The file.

    Returns
    -------
    dict
        The value of each option by its name. An empty file gives an empty dictionary.

    Raises
    ------
    ConfigurationError
        If the file is not valid YAML in UTF-8, or does not map names to values.
    FileNotFoundError
        If there is no such file.
    """
    try:
        with open(path, encoding="utf-8") as file:
            options = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ConfigurationError(_syntax_error(error)) from None
    except UnicodeDecodeError as error:
        raise ConfigurationError(f"it is not UTF-8 text: {error}.") from None
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ConfigurationError(
            "it must have a line 'option: value' for each option; it parses to "
            f"{type(options).__name__}."
        )
    return options
