# pyright: strict
"""Descriptions of substrates and results, and their conversion to JSON."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set
from dataclasses import fields
from dataclasses import is_dataclass
from enum import Enum
from typing import Any
from typing import cast

import numpy as np

import pyphi
from pyphi.display import Displayable
from pyphi.display.numbers import format_count
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import ResultDiff
from pyphi.models.distinctions import Distinctions
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.models.explanation import NullResultReason
from pyphi.models.partitions import concise_partition
from pyphi.models.quality import reading_quality
from pyphi.models.quality import structure_quality
from pyphi.models.quality import system_quality
from pyphi.relations import NullRelations

_LISTED_CONNECTIONS = 1000
"""The largest number of connections for which the inputs of each unit are listed."""

_LISTED_STATES = 64
"""The largest number of states for which the transition probabilities are listed."""

_EXACT_INTEGERS = 10**15
"""From this number on, integers are rounded. Many programs that read JSON store numbers
as 64-bit floats, which hold every integer up to about 9 × 10¹⁵.
"""


def json_value(value: Any) -> Any:
    """Return a value in a form that JSON has, converting everything that it contains.

    Infinities and NaN become text, and so do integers from 10¹⁵ on, such as
    ``"~1.07e+301"``. An object that has a card is described in one line. Another
    dataclass becomes an object with its fields, and a table one with its ``columns`` and
    ``data``. A column of a table becomes a list.
    """
    plain: Any
    if value is None or isinstance(value, (bool, str)):
        plain = value
    elif isinstance(value, NullResultReason):
        plain = value.description
    elif isinstance(value, Enum):
        plain = str(value)
    elif isinstance(value, np.bool_):
        plain = bool(cast(Any, value))
    elif isinstance(value, (int, np.integer)):
        number = int(cast(Any, value))
        plain = number if abs(number) < _EXACT_INTEGERS else format_count(number)
    elif isinstance(value, (float, np.floating)):
        number = float(cast(Any, value))
        plain = number if math.isfinite(number) else str(number)
    elif isinstance(value, np.ndarray):
        plain = json_value(value.tolist())
    elif isinstance(value, Displayable):
        plain = value._compact_repr()  # pyright: ignore[reportPrivateUsage]
    elif isinstance(value, Mapping):
        items = cast(Mapping[Any, Any], value).items()
        plain = {str(key): json_value(item) for key, item in items}
    elif isinstance(value, (Sequence, Set)):
        plain = [json_value(item) for item in cast(Iterable[Any], value)]
    elif is_dataclass(value):
        plain = {
            field.name: json_value(getattr(value, field.name)) for field in fields(value)
        }
    elif hasattr(value, "columns"):
        plain = json_value(value.to_dict(orient="split", index=False))
    elif hasattr(value, "tolist"):
        plain = json_value(value.tolist())
    else:
        plain = str(value)
    return plain


def substrate_summary(substrate: Any) -> dict[str, Any]:
    """Return the units of a substrate, their inputs and the transition probabilities.

    The inputs of a unit are those on which its probabilities depend. For each state,
    there is the probability of each unit to be ON next or, if a unit has more than two
    states, that of each of its next states. What would be long is not listed.
    """
    labels = [str(label) for label in substrate.unit_labels]
    alphabet = [int(size) for size in substrate.factored_tpm.alphabet_sizes]
    binary = set(alphabet) == {2}
    num_states = math.prod(alphabet)
    summary: dict[str, Any] = {
        "num_units": len(labels),
        "unit_labels": labels,
        "num_states": num_states,
    }
    if not binary:
        summary["alphabet"] = alphabet

    connected = np.asarray(substrate._effective_cm)
    connections = np.count_nonzero(connected)
    if connections <= _LISTED_CONNECTIONS:
        summary["inputs"] = {
            label: [labels[i] for i in np.flatnonzero(column)]
            for label, column in zip(labels, connected.T, strict=True)
        }
    else:
        summary["inputs"] = f"not listed: there are {connections:,} connections"

    if num_states <= _LISTED_STATES:
        table = np.round(np.asarray(substrate.joint_tpm()), 6)
        separator = "" if max(alphabet) <= 10 else ","
        summary["tpm"] = {
            separator.join(map(str, state)): (
                table[state][:, 1] if binary else table[state]
            ).tolist()
            for state in pyphi.utils.all_states(alphabet)
        }
    else:
        summary["tpm"] = (
            f"not listed: there are {format_count(num_states)} states. "
            "plot(kind='tpm') draws it if there are not too many."
        )
    return summary


def requirement_binding(sia: Any) -> tuple[float, dict[str, str] | None] | None:
    """Return ii(s) of a system analysis, and which term of it limits φₛ, if one does.

    ii(s) is the intrinsic information of the specified state. The second value is
    ``None`` if φₛ is not limited by it. Instead of the two values, ``None`` is returned
    if the version of IIT does not have this requirement (IIT 3.0, and IIT 4.0 as
    published in 2023), and for distinctions without a system analysis.
    """
    ii = getattr(sia, "intrinsic_information", None)
    applies_requirement = getattr(sia, "_applies_requirement", None)
    if ii is None or applies_requirement is None or not applies_requirement():
        return None
    finding = next(
        (f for f in sia.explain().findings if f.kind == "requirement_binding"),
        None,
    )
    if finding is None:
        return float(ii), None
    return float(ii), {
        "term": str(finding.value),
        "direction": str(dict(finding.detail)["direction"]),
    }


def distinctions_summary(
    distinctions: Any, formalism: str | None = None
) -> dict[str, Any]:
    """Return the number of distinctions and their Σφ, and whether they are congruent.

    If they have not been compared with the state that the system specifies, the number
    and the sum are only upper bounds, and a note says why.
    """
    count = len(distinctions)
    total = float(distinctions.sum_phi())
    if formalism == "IIT_3_0":
        return {"num_distinctions": count, "sum_phi_distinctions": total}
    if isinstance(distinctions, UnresolvedDistinctions):
        return {
            "congruence": "unresolved",
            "num_distinctions_upper_bound": count,
            "sum_phi_distinctions_upper_bound": total,
            "note": (
                "These distinctions have not been compared with the state that the "
                "system specifies, because all were requested or because several "
                "states tie for it and φₛ is needed to choose among them. Some or "
                "even all of them may not belong to the cause-effect structure, so "
                "their number and the sum of their φ are upper bounds. Use "
                "compute='ces' for those of the structure."
            ),
        }
    summary: dict[str, Any] = {
        "congruence": "resolved",
        "num_distinctions": count,
        "sum_phi_distinctions": total,
    }
    summary.update(
        {
            key: value
            for key, value in reading_quality(distinctions).items()
            if value is not None
        }
    )
    if distinctions.system_fingerprint is not None:
        summary["system_fingerprint"] = distinctions.system_fingerprint
    return summary


def diff_summary(delta: ResultDiff) -> dict[str, Any]:
    """Summarize the comparison of two results."""
    out: dict[str, Any] = {
        "type": "ResultDiff",
        "subject": delta.subject,
        "delta_phi": delta.delta_phi,
        "delta_phi_symbol": delta.delta_phi_symbol,
        "mip_changed": bool(delta.mip_changed),
        "num_changes": len(delta.changes),
    }
    if delta.delta_big_phi is not None:
        out["delta_big_phi"] = delta.delta_big_phi
    return out


def result_summary(result: Any, formalism: str | None = None) -> dict[str, Any]:
    """Return the main quantities of a result, by name."""
    if isinstance(result, ResultDiff):
        return diff_summary(result)

    summary: dict[str, Any] = {"type": type(result).__name__}

    if isinstance(result, Distinctions):
        if formalism is not None:
            summary["formalism"] = formalism
        summary.update(distinctions_summary(result, formalism))
        return summary

    def add_float(key: str, obj: Any, attr: str) -> None:
        value = getattr(obj, attr, None)
        if value is not None:
            summary[key] = float(value)

    sia = getattr(result, "sia", result)
    config = getattr(sia, "config", None)
    if config is not None:
        summary["formalism"] = config.formalism.iit.version
    summary.update(
        {key: value for key, value in system_quality(sia).items() if value is not None}
    )
    if summary.get("mip_search") == "UPPER_BOUND" and sia.partition_score is not None:
        summary["partition_score"] = float(sia.partition_score)
        summary["bound_target"] = (
            "smallest normalized φ of any partition for the reported specified "
            "state, before the ii(s) requirement"
        )
    add_float("system_phi", sia, "phi")
    add_float("cause_phi", getattr(sia, "cause", None), "phi")
    add_float("effect_phi", getattr(sia, "effect", None), "phi")
    if getattr(sia, "partition", None) is not None:
        summary["mip"] = concise_partition(sia.partition)
    reasons = getattr(sia, "reasons", None)
    if reasons:
        summary["null_reason"] = "; ".join(reason.description for reason in reasons)
    add_float("pre_specificity_phi", sia, "pre_specificity_phi")
    binding = requirement_binding(sia)
    if binding is not None:
        summary["intrinsic_information"], summary["requirement_binding"] = binding

    ces = getattr(result, "ces", None)
    if ces is None and isinstance(result, CauseEffectStructure):
        ces = result
    if ces is not None:
        add_float("sum_phi_distinctions", ces, "sum_phi_distinctions")
        summary["num_distinctions"] = len(ces.distinctions)
        summary.update(
            {
                key: value
                for key, value in structure_quality(ces).items()
                if value is not None
            }
        )
        if ces.scope is not None:
            summary["scope"] = ces.scope.summary()
            summary["certified_lower_bound"] = ces.big_phi_is_lower_bound
        if not isinstance(ces.relations, NullRelations):
            add_float("big_phi", ces, "big_phi")
            add_float("sum_phi_relations", ces, "sum_phi_relations")
            summary["num_relations"] = ces.relations.num_relations()
            if math.isinf(summary["sum_phi_relations"]):
                summary["log2_sum_phi_relations"] = float(ces.relations.log2_sum_phi())
    return summary


def one_line(summary: dict[str, Any] | None) -> str:
    """Return the summary of a stored result as one line, for ``list_results``."""
    known = summary or {}
    parts = [str(known[key]) for key in ("subject", "formalism") if known.get(key)]
    system_phi = known.get("system_phi_symbol", "φₛ")
    for key, symbol in (("system_phi", system_phi), ("big_phi", "Φ")):
        if known.get(key) is not None:
            parts.append(f"{symbol} = {known[key]:.6g}")
    for key, singular, plural in (
        ("num_distinctions", "distinction", "distinctions"),
        ("num_distinctions_upper_bound", "distinction at most", "distinctions at most"),
        ("num_relations", "relation", "relations"),
        ("num_changes", "change", "changes"),
    ):
        count = known.get(key)
        if count is not None:
            parts.append(f"{format_count(count)} {singular if count == 1 else plural}")
    return ", ".join(parts)
