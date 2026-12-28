# pyright: strict
"""Summaries of substrates and results, in a form that can be sent as JSON."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any
from typing import cast

import numpy as np

import pyphi
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import ResultDiff
from pyphi.models.distinctions import Distinctions
from pyphi.models.quality import reading_quality
from pyphi.models.quality import structure_quality
from pyphi.models.quality import system_quality
from pyphi.relations import NullRelations

#: Largest state count for which a substrate summary carries its TPM as text.
TPM_MAX_STATES = 256

#: Largest state count whose state-by-state TPM ``plot(kind="tpm")`` draws:
#: 4,096 states (12 binary units) is a 16.8-million-cell image. Equal to
#: ``pyphi.visualize.connectivity.MAX_TPM_STATES``, and held here as well so
#: that a substrate summary can name it without the ``visualize`` extra.
TPM_PLOT_MAX_STATES = 4096

#: The summary keys that Σφ_r enters, which leave float range when it does.
SATURATING_KEYS = ("sum_phi_relations", "big_phi")


def num_substrate_states(substrate: Any) -> int:
    """Return the exact number of states of a substrate, however large."""
    return math.prod(int(k) for k in substrate.factored_tpm.alphabet_sizes)


def tpm_rows(substrate: Any) -> dict[str, Any]:
    """Return the TPM of a substrate as a row for each current state.

    The rows are in little-endian order: the state of the first unit changes fastest. If
    all units are binary, a row has ``p_on``, the probability that each unit is ON at the
    next step. Otherwise it has ``p_next``, the probability of each state of each unit.
    If there are more than ``TPM_MAX_STATES`` states, there is a note instead of the
    rows.
    """
    factored = substrate.factored_tpm
    sizes = tuple(int(k) for k in factored.alphabet_sizes)
    num_states = math.prod(sizes)
    if num_states > TPM_MAX_STATES:
        if num_states <= TPM_PLOT_MAX_STATES:
            instead = (
                "plot(kind='tpm') draws the state-by-state matrix, and a "
                "script can read the substrate's TPM directly."
            )
        else:
            instead = (
                "that is also more than the "
                f"{TPM_PLOT_MAX_STATES:,} states plot(kind='tpm') draws, so "
                "read the connectivity matrix here and work with the TPM in "
                "a script."
            )
        return {
            "omitted": (
                f"{num_states:,} states exceeds the {TPM_MAX_STATES}-state "
                f"limit for listing the TPM as text; {instead}"
            )
        }
    binary = all(k == 2 for k in sizes)
    joint: Any = factored.to_joint()
    flat = cast(
        Any,
        np.round(joint.reshape((-1, len(sizes), joint.shape[-1]), order="F"), 6),
    )
    states = pyphi.utils.all_states(sizes)
    if binary:
        p_on_rows = cast(list[list[float]], flat[:, :, 1].tolist())
        rows: list[dict[str, Any]] = [
            {"state": list(state), "p_on": p_on}
            for state, p_on in zip(states, p_on_rows, strict=True)
        ]
    else:
        rows = [
            {
                "state": list(state),
                "p_next": [
                    cast(list[float], flat[r, i, :k].tolist())
                    for i, k in enumerate(sizes)
                ],
            }
            for r, state in enumerate(states)
        ]
    return {
        "form": "state-by-unit",
        "units": list(map(str, substrate.unit_labels)),
        "alphabet_sizes": list(sizes),
        "rows": rows,
        "note": (
            "Each row is a current state (little-endian: the first unit varies "
            "fastest) and, per unit, "
            + (
                "the probability that the unit is on at the next step."
                if binary
                else "the distribution over that unit's next state."
            )
        ),
    }


def substrate_summary(substrate: Any) -> dict[str, Any]:
    """Return the units, number of states, connectivity matrix and TPM of a substrate."""
    return {
        "num_units": substrate.size,
        "unit_labels": list(map(str, substrate.unit_labels)),
        "num_states": num_substrate_states(substrate),
        "connectivity_matrix": np.asarray(substrate.cm).astype(int).tolist(),
        "tpm": tpm_rows(substrate),
    }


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


def json_scalar(value: Any) -> float | int | str | None:
    """Return a number in a form that JSON has, with infinities and NaN as text."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(cast(Any, value))
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f):
        return "nan"
    return ("inf" if f > 0 else "-inf") if math.isinf(f) else f


def json_value(value: Any) -> Any:
    """Return a value in a form that JSON has, converting everything that it contains."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return json_scalar(value)
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): json_value(v) for k, v in mapping.items()}
    if isinstance(value, (list, tuple)):
        seq = cast(list[Any] | tuple[Any, ...], value)
        return [json_value(item) for item in seq]
    from pyphi.models.explanation import NullResultReason
    from pyphi.models.partitions import (
        _PartitionBase,  # pyright: ignore[reportPrivateUsage]
    )
    from pyphi.models.partitions import concise_partition

    if isinstance(value, NullResultReason):
        rendered: Any = value.description
    elif isinstance(value, _PartitionBase):
        rendered = concise_partition(value)
    else:
        rendered = str(value)
    return rendered


def report_saturation(summary: dict[str, Any], relations: Any) -> None:
    """Add the logarithm of Σφ_r to a summary if Σφ_r is too large for a float.

    Σφ_r grows doubly exponentially with the number of units. Beyond the largest 64-bit
    float, ``relations.sum_phi()`` returns infinity, and so does Φ. JSON has no infinity,
    and it would not say how large the sum is. The entry is therefore set to ``"inf"``,
    and ``log2_sum_phi_relations`` is added with log₂ Σφ_r, which is finite.
    """
    saturated = [
        key
        for key in SATURATING_KEYS
        if isinstance(summary.get(key), float) and math.isinf(summary[key])
    ]
    if not saturated:
        return
    for key in saturated:
        summary[key] = "inf"
    summary["log2_sum_phi_relations"] = float(relations.log2_sum_phi())
    summary["saturated"] = (
        "Σφ_r exceeds the largest 64-bit float (about 1.8e308), so "
        f"{' and '.join(saturated)} are reported as 'inf'. "
        "log2_sum_phi_relations is log₂ Σφ_r, from relations.log2_sum_phi(); "
        "relations.sum_phi_scaled() gives the sum itself as a mantissa and a "
        "base-2 exponent."
    )


def distinctions_summary(
    distinctions: Any,
    formalism: str | None = None,
    *,
    congruent: bool = True,
) -> dict[str, Any]:
    """Return the number of distinctions and their Σφ, and whether they are congruent.

    If they have not been compared with the state that the system specifies, the number
    and the sum are only upper bounds, and a note says why.
    """
    from pyphi.models.distinctions import UnresolvedDistinctions

    count = len(distinctions)
    total = float(distinctions.sum_phi())
    if formalism == "IIT_3_0":
        return {"num_distinctions": count, "sum_phi_distinctions": total}
    if isinstance(distinctions, UnresolvedDistinctions):
        note = (
            "Congruence filtering was skipped (congruent=False), so the "
            "system-level specified state was not computed. These "
            "distinctions have not been filtered for congruence, so the count "
            "and φ sum are upper bounds on the cause-effect structure's — "
            "filtering can remove any number of them, including all."
            if not congruent
            else (
                "The system's specified state is tied, and the tie is broken "
                "by the φₛ cascade over the tied cause/effect pairs, which "
                "needs the system-partition search. These distinctions have "
                "not been filtered for congruence, so the count and φ sum are "
                "upper bounds on the cause-effect structure's — filtering can "
                "remove any number of them, including all. Run "
                "compute='ces' for the congruent set."
            )
        )
        return {
            "congruence": "unresolved",
            "num_distinctions_upper_bound": count,
            "sum_phi_distinctions_upper_bound": total,
            "note": note,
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
        "delta_phi": json_scalar(delta.delta_phi),
        "delta_phi_symbol": delta.delta_phi_symbol,
        "mip_changed": bool(delta.mip_changed),
        "num_changes": len(delta.changes),
    }
    if delta.delta_big_phi is not None:
        out["delta_big_phi"] = json_scalar(delta.delta_big_phi)
    return out


def result_summary(
    result: Any,
    formalism: str | None = None,
    *,
    congruent: bool = True,
) -> dict[str, Any]:
    """Return the main quantities of a result, by name."""
    if isinstance(result, ResultDiff):
        return diff_summary(result)

    summary: dict[str, Any] = {"type": type(result).__name__}

    if isinstance(result, Distinctions):
        if formalism is not None:
            summary["formalism"] = formalism
        summary.update(distinctions_summary(result, formalism, congruent=congruent))
        return summary

    def add_float(key: str, obj: Any, attr: str) -> None:
        value = getattr(obj, attr, None)
        if value is not None:
            summary[key] = float(value)

    sia = getattr(result, "sia", result)
    version = getattr(
        getattr(getattr(sia, "config", None), "formalism", None), "iit", None
    )
    if version is not None:
        summary["formalism"] = version.version
        if version.mip_search == "UPPER_BOUND":
            summary["mip_search"] = version.mip_search
            summary["specified_state_certified"] = sia.specified_state_certified
            add_float("partition_score", sia, "partition_score")
            if sia.partition_score is not None:
                summary["bound_target"] = (
                    "smallest normalized φ of any partition for the reported s*, "
                    "before the ii(s) requirement"
                )
    summary.update(
        {key: value for key, value in system_quality(sia).items() if value is not None}
    )
    add_float("system_phi", sia, "phi")
    add_float("cause_phi", getattr(sia, "cause", None), "phi")
    add_float("effect_phi", getattr(sia, "effect", None), "phi")
    if getattr(sia, "partition", None) is not None:
        from pyphi.models.partitions import concise_partition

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
            report_saturation(summary, ces.relations)
    return summary


def explain_payload(obj: Any, path: str) -> dict[str, Any]:
    """Return the reply of the ``explain`` tool for a result or a part of it."""
    explain_fn = getattr(obj, "explain", None)
    if not callable(explain_fn):
        where = f"{path!r}" if path else "the result"
        raise ValueError(
            f"{where} (a {type(obj).__name__}) does not support explain(); "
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


def diff_payload(
    delta: ResultDiff,
    *,
    result_ref: str,
    reused: bool,
    path: str,
) -> dict[str, Any]:
    """Return the reply of the ``diff_results`` tool for a comparison."""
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
    config_diff = {
        str(k): [json_value(a), json_value(b)]
        for k, (a, b) in (delta.config_diff or {}).items()
    }
    return {
        "result_ref": result_ref,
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


def one_line(summary: dict[str, Any] | None) -> str:
    """Return the summary of a stored result as one line, for ``list_results``."""
    if not summary:
        return ""
    if summary.get("type") == "ResultDiff":
        parts = [str(summary.get("subject", "ResultDiff"))]
        if summary.get("delta_big_phi") is not None:
            val = summary["delta_big_phi"]
            formatted = f"{val:+.6g}" if isinstance(val, float) else str(val)
            parts.append(f"ΔΦ = {formatted}")
        count = summary.get("num_changes", 0)
        parts.append(f"{count} {'change' if count == 1 else 'changes'}")
        return ", ".join(parts)

    parts: list[str] = []
    if summary.get("formalism"):
        parts.append(str(summary["formalism"]))
    for key, symbol in (("system_phi", "φₛ"), ("big_phi", "Φ")):
        value = summary.get(key)
        if isinstance(value, float):
            parts.append(f"{symbol} = {value:.6g}")
        elif value is not None:
            parts.append(f"{symbol} = {value}")
    for key, singular, plural in (
        ("num_distinctions", "distinction", "distinctions"),
        ("num_distinctions_upper_bound", "distinction at most", "distinctions at most"),
        ("num_relations", "relation", "relations"),
    ):
        count = summary.get(key)
        if count is not None:
            parts.append(f"{count} {singular if count == 1 else plural}")
    return ", ".join(parts)
