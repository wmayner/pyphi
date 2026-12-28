# pyright: strict
"""The tools of the server that read, explain and compare stored results."""

from __future__ import annotations

import difflib
import re
import types
from typing import Any

from pyphi import serialize
from pyphi.models.distinctions import Distinctions

from ._state import call_text
from ._state import get_result
from ._state import results
from ._summaries import diff_summary
from ._summaries import json_scalar
from ._summaries import json_value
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
    """Return the part of a result to which a path leads, or all of it if it is empty.

    Each step reads an attribute or takes an item by its position. Nothing is called.

    Raises
    ------
    PathError
        If the path does not have the right form, names an attribute that does not exist
        or that is a method, a class or a module, or has an index that is out of range or
        follows something that is not a sequence. Also if reading the part raises an
        error.
    """
    if not path:
        return obj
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
            holder = f"{where!r} ({type(obj).__name__})" if where else "the result"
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
                    f"{shown} ({type(obj).__name__}) cannot be indexed by position"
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


def inspect(result_ref: str, path: str = "") -> dict[str, Any]:
    """Read one part of a stored result, or list the parts that it has.

    Parameters
    ----------
    result_ref : str
        The handle of a result from ``analyze``, ``diff_results`` or
        ``collect_campaign``.
    path : str
        The part to read, as names of attributes joined by dots, with positions in
        brackets: ``"sia"``, ``"ces.relations"`` or ``"ces.distinctions[0].cause"``. It
        cannot name a method or a private attribute. Leave it empty to list the parts.

    Returns
    -------
    dict
        Without a path: ``summary``, as returned by ``analyze``; ``paths``, the parts
        that can be read; and ``indexed``, the length of each sequence by its path, which
        is empty if the result itself is a sequence. Read an item of a sequence as
        ``"<path>[i]"``.

        With a path: ``repr``, the part in a short form, and ``serialized``, the complete
        part as JSON, or null if that would be longer than 50,000 characters. ``repr`` is
        cut at that length.
    """
    entry = results.entry(result_ref)
    obj = resolve_path(entry.value, path)
    out: dict[str, Any] = {"path": path or "(root)", "type": type(obj).__name__}
    notes: list[str] = []
    compact = getattr(obj, "_compact_repr", None)
    text = str(compact()) if callable(compact) else repr(obj)
    if len(text) > INSPECT_MAX_CHARS:
        out["repr"] = text[:INSPECT_MAX_CHARS]
        out["repr_truncated"] = True
        notes.append(
            f"The repr is {len(text):,} characters; the first "
            f"{INSPECT_MAX_CHARS:,} are returned. Inspect a narrower path."
        )
    else:
        out["repr"] = text
    if not path:
        out["summary"] = entry.info.get("summary") or result_summary(obj)
        out["paths"], out["indexed"] = inspectable(obj)
        if notes:
            out["note"] = " ".join(notes)
        return out
    try:
        serialized = serialize.dumps(obj).decode("utf-8")
    except (TypeError, NotImplementedError):
        out["serialized"] = None
        notes.append("This object has no full serialization; see 'repr'.")
    else:
        if len(serialized) > INSPECT_MAX_CHARS:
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


def explain(result_ref: str, path: str = "") -> dict[str, Any]:
    """Explain what determined the φ of a result, or of one part of it.

    Parameters
    ----------
    result_ref : str
        The handle of a result from ``analyze`` or ``collect_campaign``.
    path : str
        The part to explain, written as for ``inspect``, such as ``"sia"``,
        ``"ces.distinctions[0]"`` or ``"ces.distinctions[0].cause"``. Leave it empty for
        the whole result. If that consists only of distinctions, name one of them, as in
        ``"[0]"``.

    Returns
    -------
    dict
        ``card``, the explanation as text, and ``findings``, the same as a list. The
        findings include the minimum partition, the next best partition and the
        difference between them, whether the cause side or the effect side has the
        smaller φ, whether intrinsic information limits φₛ, which choices are tied, and
        why φ is 0 if no search was needed.
    """
    obj = resolve_path(get_result(result_ref), path)
    explain_fn = getattr(obj, "explain", None)
    if not callable(explain_fn):
        where = repr(path) if path else "the result"
        raise ValueError(
            f"{where} ({type(obj).__name__}) does not support explain(); "
            "call explain on an Analysis, SystemIrreducibilityAnalysis, "
            "CauseEffectStructure, Distinction, or MICE."
        )
    explanation: Any = explain_fn()
    findings: list[dict[str, Any]] = []
    for finding in explanation.findings:
        item: dict[str, Any] = {
            "kind": str(finding.kind),
            "label": str(finding.label),
            "value": json_value(finding.value),
            "detail": {str(k): json_value(v) for k, v in finding.detail},
        }
        if finding.tone is not None:
            item["tone"] = str(finding.tone)
        findings.append(item)
    return {
        "path": path or "(root)",
        "type": type(obj).__name__,
        "subject": str(explanation.subject),
        "level": str(explanation.level),
        "findings": findings,
        "card": str(explanation),
    }


def diff_results(ref_a: str, ref_b: str, path: str = "") -> dict[str, Any]:
    """Compare two stored results and return what changes from the first to the second.

    Parameters
    ----------
    ref_a, ref_b : str
        The handles of two results of the same type. A difference is the value in
        ``ref_b`` minus the value in ``ref_a``.
    path : str
        The part of both results to compare, written as for ``inspect``, such as
        ``"sia"``. Leave it empty to compare the whole results.

    Returns
    -------
    dict
        ``delta_phi``, the difference in the φ that ``delta_phi_symbol`` names;
        ``delta_big_phi``, the difference in Φ; ``mip_changed``, which is false if the
        minimum partitions differ only because of a tie or if both results are
        reducible; ``changes``, the distinctions and relations that were gained, lost
        or changed, and the specified states and purviews that changed;
        ``config_diff``, the settings that differ; and ``card``, the comparison as
        text. ``result_ref`` is the handle of the comparison for ``inspect`` and for
        ``plot`` with ``kind="diff"``.
    """
    key = ("diff", ref_a, ref_b, path)
    ref = results.find(key)
    reused = ref is not None
    if ref is None:
        obj_a = resolve_path(get_result(ref_a), path)
        obj_b = resolve_path(get_result(ref_b), path)
        diff_fn = getattr(obj_a, "diff", None)
        if not callable(diff_fn):
            where = f"{path!r} of {ref_a}" if path else ref_a
            raise ValueError(
                f"{where} ({type(obj_a).__name__}) does not support diff(); "
                "compare Analysis, SystemIrreducibilityAnalysis, "
                "CauseEffectStructure, Distinction, or MICE results."
            )
        delta = diff_fn(obj_b)
        origin = call_text("diff_results", ref_a=ref_a, ref_b=ref_b, path=path or None)
        ref = results.add(delta, origin, key, summary=diff_summary(delta))
    delta: Any = get_result(ref)
    changes: list[dict[str, Any]] = []
    for change in delta.changes:
        item: dict[str, Any] = {
            "kind": str(change.kind),
            "key": json_value(change.key),
            "a_value": json_value(change.a_value),
            "b_value": json_value(change.b_value),
        }
        if change.tone is not None:
            item["tone"] = str(change.tone)
        changes.append(item)
    settings: dict[str, Any] = delta.config_diff or {}
    config_diff = {
        name: [json_value(a), json_value(b)] for name, (a, b) in settings.items()
    }
    return {
        "result_ref": ref,
        "reused": reused,
        "path": path or "(root)",
        "subject": str(delta.subject),
        "level": str(delta.level),
        "delta_phi": json_scalar(delta.delta_phi),
        "delta_phi_symbol": str(delta.delta_phi_symbol),
        "delta_big_phi": json_scalar(delta.delta_big_phi),
        "mip_changed": bool(delta.mip_changed),
        "binding_direction_changed": delta.binding_direction_changed,
        "substrate_note": delta.substrate_note,
        "changes": changes,
        "config_diff": config_diff,
        "card": str(delta),
    }
