# pyright: strict
"""Reading parts of stored results by their paths, for the tools of the server."""

from __future__ import annotations

import difflib
import re
import types
from typing import Any

from pyphi import serialize
from pyphi.models.distinctions import Distinctions

from ._state import results as _results
from ._summaries import result_summary

#: Paths ``inspect`` lists for a result, where the result has them.
INSPECT_PATHS = (
    "sia",
    "sia.cause",
    "sia.effect",
    "sia.partition",
    "ces",
    "ces.relations",
    "cause",
    "effect",
    "partition",
    "relations",
)

#: Sequences ``inspect`` lists with their lengths, to be indexed as ``path[i]``.
INSPECT_SEQUENCES = ("ces.distinctions", "distinctions", "results", "changes")

#: The ``repr`` and the serialization in an ``inspect`` reply are each held
#: to this many characters.
INSPECT_MAX_CHARS = 50_000

#: One dot-separated step of an ``inspect`` path: an attribute name, integer
#: indices in brackets, or both.
PATH_STEP = re.compile(r"(?P<name>[a-z][a-z0-9_]*)?(?P<indices>(?:\[-?[0-9]+\])*)")

PATH_GRAMMAR = (
    "A path is attribute names joined by dots, each optionally followed by "
    "integer indices in brackets, for example 'sia', 'ces.distinctions[0]' "
    "or 'ces.distinctions[0].cause'. A name starts with a lowercase letter "
    "and holds only lowercase letters, digits and underscores."
)


class PathError(ValueError):
    """Raised for a path that cannot be read or that leads to nothing."""


def parse_path(path: str) -> list[tuple[str | None, tuple[int, ...]]]:
    """Split a path into steps, each with a name and the indices that follow it.

    Only the first step can have indices without a name. They index the result itself.

    Raises
    ------
    PathError
        If the path does not have the right form. A name that begins with an underscore
        does not, so a path cannot lead to a private or special attribute.
    """
    steps: list[tuple[str | None, tuple[int, ...]]] = []
    for position, step in enumerate(path.split(".")):
        match = PATH_STEP.fullmatch(step)
        if not step or match is None or (match["name"] is None and position > 0):
            raise PathError(f"cannot read the path {path!r}. {PATH_GRAMMAR}")
        indices = tuple(int(i) for i in re.findall(r"-?[0-9]+", match["indices"]))
        steps.append((match["name"], indices))
    return steps


def resolve_path(obj: Any, path: str) -> Any:
    """Return the part of a result to which a path leads.

    Each step reads an attribute or takes an item by its position. Nothing is called.

    Raises
    ------
    PathError
        If the path does not have the right form, names an attribute that does not exist
        or that is a method, a class or a module, or has an index that is out of range or
        follows something that is not a sequence. Also if reading the part raises an
        error.
    """
    try:
        return _follow_path(obj, path)
    except PathError:
        raise
    except Exception as error:
        reason = str(error) or type(error).__name__
        raise PathError(f"cannot read {path!r}: {reason}") from None


def _follow_path(obj: Any, path: str) -> Any:
    where = ""
    for name, indices in parse_path(path):
        if name is not None:
            here = f"{where}.{name}" if where else name
            holder = f"{where!r} (a {type(obj).__name__})" if where else "the result"
            try:
                value = getattr(obj, name)
            except AttributeError as error:
                if hasattr(type(obj), name):
                    # The attribute exists and declined to give a value.
                    raise PathError(f"cannot read {here!r}: {error}") from None
                public = [n for n in dir(obj) if n[:1].islower()]
                close = difflib.get_close_matches(name, public, n=3)
                hint = f" Did you mean {' or '.join(map(repr, close))}?" if close else ""
                raise PathError(
                    f"{holder} has no attribute {name!r}.{hint} Call inspect "
                    "with an empty path to list what can be inspected."
                ) from None
            if callable(value) or isinstance(value, types.ModuleType):
                raise PathError(
                    f"{here!r} is a method or another callable, not data. "
                    "inspect reads attributes and indexes sequences; it does "
                    "not call anything."
                )
            obj, where = value, here
        for index in indices:
            shown = f"{where!r}" if where else "the result"
            try:
                value = obj[index]
            except IndexError:
                raise PathError(
                    f"index {index} is out of range; {shown} has {len(obj)} items"
                ) from None
            except (TypeError, KeyError):
                raise PathError(
                    f"{shown} is a {type(obj).__name__}, which cannot be "
                    "indexed by position"
                ) from None
            obj, where = value, f"{where}[{index}]"
    return obj


def inspectable(result: Any) -> tuple[list[str], dict[str, int]]:
    """Return the paths that ``inspect`` can read in a result, and its sequences.

    Returns
    -------
    tuple of list and dict
        The paths, and the length of each sequence by its path.
    """

    def resolves(path: str) -> bool:
        try:
            return resolve_path(result, path) is not None
        except PathError:
            return False

    paths = [path for path in INSPECT_PATHS if resolves(path)]
    indexed = {
        path: len(resolve_path(result, path))
        for path in INSPECT_SEQUENCES
        if resolves(path)
    }
    if isinstance(result, Distinctions):
        indexed[""] = len(result)
    return paths, indexed


def inspect_result(
    result_ref: str,
    path: str = "",
    *,
    max_chars: int = INSPECT_MAX_CHARS,
) -> dict[str, Any]:
    """Return the reply of the ``inspect`` tool for a stored result or a part of it."""
    entry = _results.entry(result_ref)
    result = entry.value
    obj = resolve_path(result, path) if path else result
    out: dict[str, Any] = {"path": path or "(root)", "type": type(obj).__name__}
    notes: list[str] = []
    compact = getattr(obj, "_compact_repr", None)
    text = str(compact()) if callable(compact) else repr(obj)
    if len(text) > max_chars:
        out["repr"] = text[:max_chars]
        out["repr_truncated"] = True
        notes.append(
            f"The repr is {len(text):,} characters; the first "
            f"{max_chars:,} are returned. Inspect a narrower path."
        )
    else:
        out["repr"] = text
    if not path:
        out["summary"] = entry.info.get("summary") or result_summary(result)
        out["paths"], out["indexed"] = inspectable(result)
        if notes:
            out["note"] = " ".join(notes)
        return out
    try:
        serialized = serialize.dumps(obj).decode("utf-8")
    except TypeError:
        out["serialized"] = None
        notes.append("This object has no full serialization; see 'repr'.")
    else:
        if len(serialized) > max_chars:
            out["serialized"] = None
            notes.append(
                f"The serialization is {len(serialized):,} characters, too "
                "large to return. Inspect a narrower path, or call analyze "
                "with detail='full' for the whole result."
            )
        else:
            out["serialized"] = serialized
    if notes:
        out["note"] = " ".join(notes)
    return out
