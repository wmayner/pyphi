"""Reading of YAML configuration files.

A file has the groups ``formalism``, ``infrastructure`` and ``numerics`` at the
top level. A file in the format of PyPhi 1.x, with uppercase names at the top
level, raises an error that says where each of its options is.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import former_option_location
from pyphi.conf.formalism import REMOVED_ACTUAL_CAUSATION_FIELDS
from pyphi.constants import MIGRATION_GUIDE_URL

KNOWN_LAYERS = frozenset({"formalism", "infrastructure", "numerics"})


def _yaml_error_message(path: str | Path, error: yaml.YAMLError) -> str:
    """Return a message for a YAML syntax error, with its line and column if known."""
    mark = getattr(error, "problem_mark", None)
    where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
    problem = getattr(error, "problem", None) or " ".join(str(error).split())
    context = getattr(error, "context", None)
    if context:
        problem = f"{context}, {problem}"
    problem = problem.rstrip(".")
    return f"Config file '{path}' is not valid YAML{where}: {problem}."


def _require_option_names(path: str | Path, section: str, options: Any) -> None:
    """Raise ``ConfigurationError`` if an option name in a section is not a string.

    A section that is not a mapping is left for the caller to reject.
    """
    if not isinstance(options, Mapping):
        return
    bad = [key for key in options if not isinstance(key, str)]
    if bad:
        raise ConfigurationError(
            f"Config file '{path}' names an option under {section!r} with "
            f"something other than a string: {', '.join(map(repr, bad))}."
        )


def _drop_removed_options(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` without the options of actual causation that PyPhi no longer has.

    They are listed in ``REMOVED_ACTUAL_CAUSATION_FIELDS`` and did not affect
    results.
    """
    formalism = data.get("formalism")
    if not isinstance(formalism, Mapping):
        return data
    actual_causation = formalism.get("actual_causation")
    if not isinstance(actual_causation, Mapping):
        return data
    if not REMOVED_ACTUAL_CAUSATION_FIELDS.intersection(actual_causation):
        return data
    kept = {
        name: value
        for name, value in actual_causation.items()
        if name not in REMOVED_ACTUAL_CAUSATION_FIELDS
    }
    return {**data, "formalism": {**formalism, "actual_causation": kept}}


def load_yaml(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return the groups of options in a YAML configuration file.

    ``pyphi.config.load_yaml`` reads a file and applies it.

    Parameters
    ----------
    path : str or Path
        The file.

    Returns
    -------
    dict[str, dict]
        The contents of each group in the file. An empty file gives an empty
        dictionary.

    Raises
    ------
    ConfigurationError
        If the file is not valid YAML in UTF-8, has something other than the
        three groups at the top level, or has an option name that is not a
        string.
    FileNotFoundError
        If there is no such file.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as error:
        raise ConfigurationError(_yaml_error_message(path, error)) from None
    except UnicodeDecodeError as error:
        raise ConfigurationError(
            f"Config file '{path}' is not UTF-8 text: {error}."
        ) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Config file '{path}' must map the layer names "
            f"{sorted(KNOWN_LAYERS)} to their options; it parses to "
            f"{type(data).__name__}."
        )
    upper_keys = [k for k in data if isinstance(k, str) and k.isupper()]
    if upper_keys:
        lines = [
            f"  {key}: {former_option_location(key) or 'no 2.0 option'}"
            for key in upper_keys
        ]
        raise ConfigurationError(
            f"Config file '{path}' uses the PyPhi 1.x flat format. In 2.0, "
            "options are grouped by layer (formalism / infrastructure / "
            "numerics); its options are now:\n"
            + "\n".join(lines)
            + f"\nSee the 2.0 migration guide ({MIGRATION_GUIDE_URL}) for the "
            "rename map and the nested file format."
        )
    unknown = [key for key in data if key not in KNOWN_LAYERS]
    if unknown:
        raise ConfigurationError(
            f"Unknown top-level YAML key(s) in '{path}': "
            f"{sorted(unknown, key=repr)}. Expected one of: {sorted(KNOWN_LAYERS)}."
        )
    for section, options in data.items():
        _require_option_names(path, section, options)
        if section == "formalism" and isinstance(options, Mapping):
            for sub_section, sub_options in options.items():
                _require_option_names(path, f"formalism.{sub_section}", sub_options)
    return _drop_removed_options(data)
