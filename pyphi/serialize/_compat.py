"""Read files saved by earlier versions of PyPhi 2."""

import ast
import math
import warnings
from typing import Any

import msgspec

from . import schema


def sweep_scalars(results: list[Any], frame: Any, v2: tuple[Any, ...]) -> None:
    """Restore infinities and NaN that a sweep's JSON file stored as null.

    The values are taken from the table that comes with the results. This
    changes ``results``. If a value could be either None or NaN, it stays None,
    with a warning.
    """
    if not any(result is None for result in results):
        return
    # Only the later writer could emit these tags as direct sweep values.
    # In particular, the first writer flattened DistanceResult to float.
    tagged = (
        schema.CampaignScalarSchema,
        schema.CampaignSpecialFloatSchema,
        schema.CampaignBytesSchema,
        schema.CampaignArraySchema,
        schema.CampaignTupleSchema,
        schema.CampaignListSchema,
        schema.CampaignDictSchema,
        schema.DataFrameSchema,
        schema.DistanceResultSchema,
    )
    if v2 and ("value" not in frame or any(isinstance(x, tagged) for x in v2)):
        return
    # A Direction creates a numeric column in either writer. With no bare
    # float to identify the first writer, (Direction, NaN) and (Direction,
    # None) give identical JSON and Parquet data.
    ambiguous = any(isinstance(x, schema.DirectionSchema) for x in v2) and not any(
        isinstance(x, float) for x in v2
    )
    for i, result in enumerate(results):
        if result is not None:
            continue
        if "value" in frame and len(frame) == len(results):
            value = frame["value"].iloc[i]
            if isinstance(value, float) and not math.isfinite(value):
                if ambiguous and math.isnan(value):
                    warnings.warn(
                        f"Legacy sweep results[{i}] could be None or NaN. Keeping None.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                else:
                    results[i] = float(value)
                continue
        raise ValueError(f"cannot recover legacy nonfinite sweep results[{i}]")


def trajectory_scalars(results: dict, frame: Any) -> None:
    """Restore infinities and NaN that a trajectory's JSON file stored as null.

    The values are taken from the table that comes with the results. This
    changes ``results``. If a value could be either None or NaN, it stays None,
    with a warning.
    """
    if "value" not in frame or not any(x is None for x in results.values()):
        return
    for state, value in zip(frame["state"], frame["value"], strict=True):
        if state not in results or results[state] is not None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            # A missing key in a mixed table can also produce a NaN. With
            # one reachable state a missing result has no value column.
            if math.isinf(value) or len(results) == 1:
                results[state] = value
            else:
                warnings.warn(
                    "Legacy trajectory has a null result and a NaN table cell. "
                    "It could be None or NaN. Keeping None.",
                    RuntimeWarning,
                    stacklevel=3,
                )


def _same_value(a: Any, b: Any) -> bool:
    """Compare two stored values, counting NaN as equal to NaN."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, msgspec.Struct):
        return all(
            _same_value(getattr(a, key), getattr(b, key)) for key in a.__struct_fields__
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            _same_value(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def renamed(row: Any, current: str, former: str, *, default: Any = msgspec.UNSET) -> Any:
    """Read a field that had another name in 2.0.0rc1 to rc3."""
    value, previous = getattr(row, current), getattr(row, former)
    if previous is not msgspec.UNSET:
        if value is not msgspec.UNSET and not _same_value(value, previous):
            raise ValueError(f"conflicting values for {current} and {former}")
        return previous
    if value is not msgspec.UNSET:
        return value
    if default is msgspec.UNSET:
        raise ValueError(f"missing both {current} and {former}")
    return default


def shared_sia(outer: Any, embedded: Any) -> Any:
    """Combine the two copies of a system analysis that a file can hold.

    The settings and provenance may be missing from one of them. Any other
    difference raises ValueError.
    """
    if type(outer) is not type(embedded):
        raise ValueError("conflicting SIA types in analysis and structure")
    updates = {}
    for name in embedded.__struct_fields__:
        a, b = getattr(outer, name), getattr(embedded, name)
        if _same_value(a, b):
            continue
        if name in ("config", "provenance") and (a is None or b is None):
            if b is None:
                updates[name] = a
        else:
            raise ValueError(f"conflicting SIA {name} in analysis and structure")
    return msgspec.structs.replace(embedded, **updates) if updates else embedded


def analysis_ces(doc: schema.AnalysisSchema, version: int | None) -> schema.CESSchema:
    """Return the structure of a stored analysis, with its system analysis inside."""
    if doc.sia is msgspec.UNSET:
        if not isinstance(doc.ces, schema.CESSchema) or (
            version is not None and version < 3
        ):
            raise ValueError("missing system analysis in legacy Analysis")
        return doc.ces
    if isinstance(doc.ces, schema.CESSchema):
        return msgspec.structs.replace(doc.ces, sia=shared_sia(doc.sia, doc.ces.sia))

    # Early release candidates stored bare distinctions for IIT 3.0.
    if not isinstance(doc.sia, schema.IIT3SIASchema):
        raise ValueError("bare distinctions require an IIT 3.0 system analysis")
    bag = doc.ces
    if not isinstance(bag, schema.ResolvedDistinctionsSchema):
        bag = schema.ResolvedDistinctionsSchema(concepts=bag.concepts, scope=bag.scope)
    return schema.CESSchema(
        sia=doc.sia, distinctions=bag, relations=schema.NullRelationsRefSchema()
    )


def config_snapshot(data: Any) -> Any:
    """Convert a stored configuration to a ``ConfigSnapshot``.

    Options that no longer exist are left out, so that the result still loads.
    """
    if data is None:
        return None
    from pyphi.conf.formalism import REMOVED_ACTUAL_CAUSATION_FIELDS
    from pyphi.conf.snapshot import ConfigSnapshot

    formalism = data.get("formalism")
    iit = formalism.get("iit") if formalism else None
    if iit and "single_micro_nodes_with_selfloops_have_phi" in iit:
        old_val = iit["single_micro_nodes_with_selfloops_have_phi"]
        new_key = "single_micro_units_with_selfloops_have_phi"
        if new_key in iit and iit[new_key] != old_val:
            raise ValueError(
                f"conflicting values for {new_key} and "
                "single_micro_nodes_with_selfloops_have_phi"
            )
        iit = {
            (new_key if k == "single_micro_nodes_with_selfloops_have_phi" else k): v
            for k, v in iit.items()
        }
        formalism = {**formalism, "iit": iit}
        data = {**data, "formalism": formalism}
    actual_causation = formalism.get("actual_causation") if formalism else None
    if actual_causation and not REMOVED_ACTUAL_CAUSATION_FIELDS.isdisjoint(
        actual_causation
    ):
        data = {
            **data,
            "formalism": {
                **formalism,
                "actual_causation": {
                    name: value
                    for name, value in actual_causation.items()
                    if name not in REMOVED_ACTUAL_CAUSATION_FIELDS
                },
            },
        }
    # Payloads written by earlier 2.0 builds stored the FrozenMap
    # parallel-evaluation mappings as their repr strings; recover them.
    infra = data.get("infrastructure")
    if infra:
        infra = dict(infra)
        data = {**data, "infrastructure": infra}
        for key, value in infra.items():
            if (
                isinstance(value, str)
                and value.startswith("FrozenMap(")
                and value.endswith(")")
            ):
                infra[key] = ast.literal_eval(value[len("FrozenMap(") : -1])
    return ConfigSnapshot.from_builtins(data)
