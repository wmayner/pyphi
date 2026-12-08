"""YAML I/O for the layered config system.

The nested format groups options under three top-level keys
(``formalism``, ``infrastructure``, ``numerics``). A flat format with
uppercase top-level keys is detected and rejected with the 2.0 location of
each of its options.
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
    """Describe a YAML syntax error in the file at ``path``.

    Names the line and column (counted from 1) when the parser reports them.
    """
    mark = getattr(error, "problem_mark", None)
    where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
    problem = getattr(error, "problem", None) or " ".join(str(error).split())
    context = getattr(error, "context", None)
    if context:
        problem = f"{context}, {problem}"
    problem = problem.rstrip(".")
    return f"Config file {str(path)!r} is not valid YAML{where}: {problem}."


def _require_option_names(path: str | Path, section: str, options: Any) -> None:
    """Raise ``ConfigurationError`` if a key of the mapping ``options`` is not
    a string.

    ``options`` is the content of the section named ``section`` in the file at
    ``path``. A value that is not a mapping is left for the caller to reject.
    """
    if not isinstance(options, Mapping):
        return
    bad = [key for key in options if not isinstance(key, str)]
    if bad:
        raise ConfigurationError(
            f"Config file {str(path)!r} names an option under {section!r} with "
            f"something other than a string: {', '.join(map(repr, bad))}."
        )


def _drop_removed_options(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` without the removed actual-causation options.

    A file that sets an option in
    :data:`~pyphi.conf.formalism.REMOVED_ACTUAL_CAUSATION_FIELDS` under
    ``formalism.actual_causation`` loads as if it did not name the option.
    Neither option affects a result, so dropping the key changes nothing.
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
    """Load a nested-format YAML config file.

    An empty file, or one that holds only comments, sets no options and
    loads as an empty mapping. The options named in
    :data:`~pyphi.conf.formalism.REMOVED_ACTUAL_CAUSATION_FIELDS` are dropped
    from the ``formalism.actual_causation`` section.

    Returns
    -------
    dict[str, dict[str, Any]]
        The parsed top-level layer sections, keyed by layer name.

    Raises
    ------
    ConfigurationError
        If the file is not valid YAML or not text, does not parse to a
        mapping, uses the flat format with uppercase top-level keys,
        contains a top-level key outside ``formalism`` / ``infrastructure`` /
        ``numerics``, or names an option with something other than a string.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as error:
        raise ConfigurationError(_yaml_error_message(path, error)) from None
    except UnicodeDecodeError as error:
        raise ConfigurationError(
            f"Config file {str(path)!r} is not UTF-8 text: {error}."
        ) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Config file {str(path)!r} must map the layer names "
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
            f"Config file {str(path)!r} uses the PyPhi 1.x flat format. In 2.0, "
            "options are grouped by layer (formalism / infrastructure / "
            "numerics); its options are now:\n"
            + "\n".join(lines)
            + f"\nSee the 2.0 migration guide ({MIGRATION_GUIDE_URL}) for the "
            "rename map and the nested file format."
        )
    unknown = [key for key in data if key not in KNOWN_LAYERS]
    if unknown:
        raise ConfigurationError(
            f"Unknown top-level YAML key(s) in {str(path)!r}: "
            f"{sorted(unknown, key=repr)}. Expected one of: {sorted(KNOWN_LAYERS)}."
        )
    for section, options in data.items():
        _require_option_names(path, section, options)
        if section == "formalism" and isinstance(options, Mapping):
            for sub_section, sub_options in options.items():
                _require_option_names(path, f"formalism.{sub_section}", sub_options)
    return _drop_removed_options(data)
