"""Scientific identity, search coverage and certainty shared by result exports."""

from typing import Any
from typing import TypedDict


class SystemQuality(TypedDict):
    """Recorded context for interpreting one system search."""

    state_tie_status: str | None
    system_fingerprint: str | None
    search_domain: str | None
    precision: int | None
    mip_search: str | None
    system_phi_symbol: str
    specified_state_certified: bool | None
    null_reason: str | None


class ReadingQuality(TypedDict):
    """Coverage and resolution of a collection of distinctions."""

    scope: str | None
    reading_selection: str | None
    reading_status: str | None
    composition_certified: bool | None
    composition_search_nodes: int | None
    composition_search_work: int | None
    composition_gap_upper_bound: float | None


def system_quality(sia: Any) -> SystemQuality:
    """Return the generating settings, never inferring them from live config."""
    snapshot = getattr(sia, "config", None)
    return SystemQuality(
        state_tie_status=getattr(getattr(sia, "state_tie", None), "status", None),
        system_fingerprint=getattr(sia, "system_fingerprint", None),
        search_domain=getattr(sia, "search_domain", None),
        precision=snapshot.numerics.precision if snapshot is not None else None,
        mip_search=snapshot.formalism.iit.mip_search if snapshot is not None else None,
        system_phi_symbol="Φ"
        if getattr(sia, "_formalism_family", None) == "IIT_3_0"
        else "φₛ",
        specified_state_certified=getattr(sia, "specified_state_certified", None),
        null_reason=", ".join(
            reason.name for reason in (getattr(sia, "reasons", None) or ())
        )
        or None,
    )


def reading_quality(distinctions: Any) -> ReadingQuality:
    """Describe the Composition decision independently of the MIP search."""
    scope = getattr(distinctions, "scope", None)
    method = getattr(distinctions, "resolution_method", None)
    evidence = getattr(distinctions, "composition", None)
    if method == "greedy":
        status = "uncertified"
    elif evidence is not None:
        status = evidence.status
    elif method == "unique":
        status = "unique"
    else:
        status = None
    return ReadingQuality(
        scope=scope.summary() if scope is not None else None,
        reading_selection=method,
        reading_status=status,
        composition_certified=None if method is None else method != "greedy",
        composition_search_nodes=evidence.search_nodes if evidence else None,
        composition_search_work=evidence.search_work if evidence else None,
        composition_gap_upper_bound=evidence.gap_upper_bound if evidence else None,
    )


class StructureQuality(ReadingQuality):
    """Mechanism search and interpretation of the reported structure score."""

    mechanism_mip_search: str | None
    big_phi_is_lower_bound: bool | None


def structure_quality(ces: Any) -> StructureQuality:
    """Keep scoped bounds, conditional results and incomplete choices distinct."""
    from pyphi.relations import NullRelations

    quality = reading_quality(ces.distinctions)
    snapshot = getattr(ces.distinctions, "config", None)
    return {
        **quality,
        "scope": ces.scope.summary() if ces.scope is not None else quality["scope"],
        "mechanism_mip_search": None
        if snapshot is None
        else snapshot.formalism.iit.mip_search,
        "big_phi_is_lower_bound": None
        if isinstance(ces.relations, NullRelations)
        else ces.big_phi_is_lower_bound,
    }
