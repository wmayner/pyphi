"""Details of how a result was obtained, for tables of results.

The functions here collect the settings that were used, what was searched, and
how ties were resolved. ``to_pandas()`` gives them as columns next to φₛ and Φ
for a system analysis or a sweep.
"""

from typing import Any
from typing import TypedDict


class SystemQuality(TypedDict):
    """How a system irreducibility analysis was obtained.

    Attributes
    ----------
    state_tie_status : str or None
        What happened to specified states that tied in φₛ. ``"resolved"``: one of
        them gives the largest Φ. ``"extrinsic"``: several do, and their structures
        differ only in the names of the units and of their states.
        ``"nonunique"``: several do, and their structures differ in other ways, so
        φₛ is set to 0.
        ``"inapplicable"``: their Φ was not compared, for example because φₛ is 0.
        ``None``: there was no tie.
    system_fingerprint : str or None
        Identifies the system that was analyzed.
    search_domain : str or None
        ``"configured"`` if both directions and all partitions were searched, and
        otherwise what the search was restricted to.
    precision : int or None
        The number of decimal places to which values were compared.
    mip_search : str or None
        How the minimum partition was searched for; see
        ``config.formalism.iit.mip_search``.
    system_phi_symbol : str
        ``"φₛ"``, or ``"Φ"`` under IIT 3.0.
    specified_state_certified : bool or None
        Whether the specified state is proved to be the only one with the greatest
        intrinsic specification. Recorded only for a system with more than 2²⁴
        states that was analyzed with ``mip_search="UPPER_BOUND"``.
    null_reason : str or None
        Why φₛ is 0 without a full search: the names of one or more
        :class:`~pyphi.models.explanation.NullResultReason`, separated by commas.
    """

    state_tie_status: str | None
    system_fingerprint: str | None
    search_domain: str | None
    precision: int | None
    mip_search: str | None
    system_phi_symbol: str
    specified_state_certified: bool | None
    null_reason: str | None


class ReadingQuality(TypedDict):
    """How a collection of distinctions was obtained.

    If several causes or effects of a mechanism tie, one must be chosen for its
    distinction. Each possible choice is called a *reading* of the mechanism.

    Attributes
    ----------
    scope : str or None
        The mechanisms and purviews that were considered, or ``None`` for all.
    reading_selection : str or None
        How the choice was made; see
        :attr:`ResolvedDistinctions.resolution_method
        <pyphi.models.distinctions.ResolvedDistinctions.resolution_method>`.
    reading_status : str or None
        How certain the choice is; see :attr:`CauseEffectStructure.reading_status
        <pyphi.models.ces.CauseEffectStructure.reading_status>`.
    composition_certified : bool or None
        Whether the chosen combination is known to give the largest Φ.
    composition_search_nodes : int or None
        How many partial combinations the search for the largest Φ visited.
    composition_search_work : int or None
        How much of its budget of operations that search used.
    composition_gap_upper_bound : float or None
        The most by which another combination could increase Φ, if the search
        stopped before it was certain.
    """

    scope: str | None
    reading_selection: str | None
    reading_status: str | None
    composition_certified: bool | None
    composition_search_nodes: int | None
    composition_search_work: int | None
    composition_gap_upper_bound: float | None


def system_quality(sia: Any) -> SystemQuality:
    """Return the details of how a system irreducibility analysis was obtained.

    Parameters
    ----------
    sia : SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis
        The analysis. The settings are the ones recorded in it, not the current
        ones.

    Returns
    -------
    SystemQuality
        A dictionary of the details. A detail that was not recorded is ``None``.
    """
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
    """Return the details of how a collection of distinctions was obtained.

    Parameters
    ----------
    distinctions : Distinctions
        The distinctions.

    Returns
    -------
    ReadingQuality
        A dictionary of the details. A detail that was not recorded is ``None``.
    """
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
    """How a cause-effect structure was obtained.

    It has the entries of :class:`ReadingQuality` and two more.

    Attributes
    ----------
    mechanism_mip_search : str or None
        How the minimum partitions of mechanisms were searched for; see
        ``config.formalism.iit.mip_search``.
    big_phi_is_lower_bound : bool or None
        Whether Φ is a lower bound on the Φ of the full structure; see
        :attr:`CauseEffectStructure.big_phi_is_lower_bound
        <pyphi.models.ces.CauseEffectStructure.big_phi_is_lower_bound>`. ``None``
        under IIT 3.0, which has no relations.
    """

    mechanism_mip_search: str | None
    big_phi_is_lower_bound: bool | None


def structure_quality(ces: Any) -> StructureQuality:
    """Return the details of how a cause-effect structure was obtained.

    Parameters
    ----------
    ces : CauseEffectStructure
        The structure.

    Returns
    -------
    StructureQuality
        A dictionary of the details. A detail that was not recorded is ``None``.
    """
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
