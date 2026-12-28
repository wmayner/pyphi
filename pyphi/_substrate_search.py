# pyright: strict
"""Substrate-level candidate iteration, purview pruning, and complex search.

These functions are formalism-agnostic: they walk candidate subsets of a
:class:`~pyphi.substrate.Substrate`, evaluate each candidate under the active
IIT formalism, and condense irreducible candidates into complexes via the
recursive exclusion cascade. Re-exported from :mod:`pyphi.substrate`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from collections.abc import Iterator
from typing import TYPE_CHECKING
from typing import Any

from . import connectivity
from . import utils
from . import validate
from .condensation import Candidate
from .condensation import _config_iit_version  # pyright: ignore[reportPrivateUsage]
from .condensation import _sia_unit_indices  # pyright: ignore[reportPrivateUsage]
from .condensation import composition_score
from .condensation import exclusion_cascade
from .condensation import exclusion_records
from .condensation import iit3_exclusion_cascade
from .direction import Direction
from .labels import _is_sequence  # pyright: ignore[reportPrivateUsage]
from .types import ConnectivityMatrix
from .types import Mechanism
from .types import Purview
from .types import UnitIndices

if TYPE_CHECKING:
    from .substrate import Substrate
    from .system import System


def irreducible_purviews(
    cm: ConnectivityMatrix,
    direction: Direction,
    mechanism: Mechanism,
    purviews: Iterable[Purview],
) -> list[Purview]:
    """Return all purviews which are irreducible for the mechanism.

    Parameters
    ----------
    cm : numpy.ndarray
        An N × N connectivity matrix.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism in question.
    purviews : Iterable[tuple[int, ...]]
        The purviews to check.

    Returns
    -------
    list[tuple[int, ...]]
        All purviews in ``purviews`` which are not reducible over
        ``mechanism``.

    Raises
    ------
    ValueError
        If ``direction`` is invalid.
    """
    rows, bits = connectivity._cm_masks(cm)  # pyright: ignore[reportPrivateUsage]

    def reducible(purview: Purview) -> bool:
        """Return ``True`` if purview is trivially reducible."""
        _from, to = direction.order(mechanism, purview)
        return connectivity._block_reducible_masks(  # pyright: ignore[reportPrivateUsage]
            rows, bits, _from, to
        )

    return [purview for purview in purviews if not reducible(purview)]


def reachable_systems(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    subset: Iterable[int | str] | None = None,
    **system_options: Any,
) -> Iterator[System]:
    """Generate every system over a subset of units whose state is reachable.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    subset : optional
        The units whose nonempty subsets are generated, by index or label.
        ``None`` uses every unit.
    **system_options
        Keyword arguments of :class:`~pyphi.system.System`.

    Yields
    ------
    System
        One system per nonempty subset whose state is reachable, largest
        first.
    """
    from pyphi import exceptions
    from pyphi.substrate import (
        _coerce_state_to_indices,  # pyright: ignore[reportPrivateUsage]
    )
    from pyphi.system import System

    validate.is_substrate(substrate)
    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    # Return systems largest to smallest to optimize parallel resource usage.
    coerced = _coerce_state_to_indices(state, substrate.state_space)
    for units in utils.powerset(indices, nonempty=True, reverse=True):
        with contextlib.suppress(exceptions.StateUnreachableError):
            yield System(substrate, coerced, subset=units, **system_options)


def systems(
    substrate: Substrate, state: tuple[Any, ...], **kwargs: Any
) -> Iterator[System]:
    """Return a generator of all **possible** systems of a substrate.

    .. note::
        Does not return systems that are in an impossible state (after
        conditioning the system TPM on the state of the other units).
    """
    return reachable_systems(substrate, state, **kwargs)


def possible_complexes(
    substrate: Substrate, state: tuple[Any, ...], **kwargs: Any
) -> Iterator[System]:
    """Return a generator of systems of a substrate that could be a complex.

    The powerset of units that have at least one input and one output. Units
    with no inputs or no outputs cannot be part of a main complex because
    they have no causal link with the rest of the system.
    """
    return reachable_systems(
        substrate, state, subset=substrate.causally_significant_units, **kwargs
    )


def _resolved_sia() -> tuple[Any, dict[str, Any]]:
    """Select the registered evaluator once for all candidates.

    Workers receive the active configuration. The evaluator also checks
    the background convention pinned by each individual candidate.
    """
    from pyphi.conf import config
    from pyphi.formalism import FORMALISM_REGISTRY

    formalism: Any = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_system, {"progress": False}


def _candidate_systems(
    substrate: Substrate, state: tuple[Any, ...], candidates: Iterable[Any]
) -> dict[UnitIndices, System]:
    """The candidate systems ``candidates`` names, each a subset of units or a
    :class:`~pyphi.system.System` of ``substrate`` in ``state``.

    Candidates that name the same units, however they are spelled, are kept
    once, at their first occurrence: two copies of one system would tie with
    each other in the exclusion cascade and exclude each other. A flat
    sequence of indices or labels, such as ``(0, 1)`` or ``("A", "B")``, is
    one candidate, as in :func:`pyphi.sweep`.
    """
    from pyphi.substrate import (
        _coerce_state_to_indices,  # pyright: ignore[reportPrivateUsage]
    )
    from pyphi.system import System

    if isinstance(candidates, str):
        raise TypeError(
            "candidates is a collection of subsets, such as [(0, 1), ('A', 'C')]; "
            f"got the string {candidates!r}"
        )
    candidate_list: list[Any] = list(candidates)
    if candidate_list and not any(
        isinstance(c, System) or _is_sequence(c) for c in candidate_list
    ):
        candidate_list = [candidate_list]
    coerced = _coerce_state_to_indices(state, substrate.state_space)
    found: dict[UnitIndices, System] = {}
    for candidate in candidate_list:
        if isinstance(candidate, System):
            if candidate.state != coerced or (
                candidate.substrate is not substrate and candidate.substrate != substrate
            ):
                raise ValueError(
                    f"candidate system {candidate.unit_indices} in state "
                    f"{candidate.state} is not a system of this substrate in "
                    f"state {tuple(state)}; give candidates as subsets of units"
                )
            candidate._recheck_state()  # pyright: ignore[reportPrivateUsage]
            units = candidate.unit_indices
        else:
            units = substrate.unit_labels.coerce_to_indices(candidate)
        if units in found:
            continue
        found[units] = (
            candidate
            if isinstance(candidate, System)
            else System(substrate, coerced, subset=units)
        )
    return found


def all_sias(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> list[Any]:
    """Return SIAs for every candidate system of the substrate.

    Includes reducible (φₛ = 0) candidates. ``candidates`` gives the
    candidate systems, each as a subset of units (unit indices or labels)
    or as a :class:`~pyphi.system.System` of this substrate in ``state``;
    candidates that name the same units, such as ``(0, 1)``, ``(1, 0)`` and
    ``("A", "B")``, are evaluated once, at their first occurrence.
    A supplied system keeps its partition and background settings.
    The default is :func:`possible_complexes`, which skips subsets
    containing units that lack either inputs or outputs in the substrate —
    a mathematically safe optimization, since such candidates are not
    strongly connected and have φₛ = 0.

    ``formalism`` selects the version of IIT for this call only, as on
    :func:`pyphi.analyze`. ``parallel`` and ``progress`` govern the
    evaluation of the candidates; ``None`` defers to
    ``config.infrastructure.parallel_complex_evaluation``. Each candidate's
    own analysis runs without a progress bar.
    """
    from pyphi.conf import presets

    with presets.use(formalism):
        results, _ = _evaluate_candidates(
            substrate, state, candidates, parallel=parallel, progress=progress
        )
        return results


def _evaluate_candidates(
    substrate: Substrate,
    state: tuple[Any, ...],
    candidates: Iterable[Any] | None,
    *,
    parallel: bool | None,
    progress: bool | None,
    only_positive: bool = False,
) -> tuple[list[Any], dict[UnitIndices, System]]:
    """Return ordered SIAs and the explicit systems needed for tie-breaking.

    Rebuilding a supplied system from its indices loses its partition and
    pinned background. The default powerset stays lazy and needs no lookup.
    When ``only_positive`` is true, reducible (φₛ = 0) candidates are dropped
    during streaming (and inside parallel workers) rather than retained until
    the sweep completes.
    """
    from pyphi import conf
    from pyphi.conf import config
    from pyphi.parallel import FilterFold
    from pyphi.parallel import map_fold
    from pyphi.parallel import map_reduce

    explicit: dict[UnitIndices, System] = (
        {} if candidates is None else _candidate_systems(substrate, state, candidates)
    )
    if candidates is None:
        sig = substrate.causally_significant_units
        iterable: Iterable[System] = reachable_systems(substrate, state, subset=sig)
        total = 2 ** len(sig) - 1
    else:
        iterable = explicit.values()
        total = len(explicit)
    sia_fn, map_kwargs = _resolved_sia()
    overrides: dict[str, Any] = {
        name: value
        for name, value in (("parallel", parallel), ("progress", progress))
        if value is not None
    }
    pkwargs: dict[str, Any] = conf.parallel_kwargs(
        config.infrastructure.parallel_complex_evaluation, **overrides
    )
    # The exclusion cascade resolves tiers in input order.
    pkwargs["ordered"] = True
    if only_positive:
        result: Any = map_fold(
            sia_fn,
            iterable,
            folder=FilterFold(bool),
            total=total,
            map_kwargs=map_kwargs,
            desc="Evaluating complexes",
            **pkwargs,
        )
    else:
        result = map_reduce(
            sia_fn,
            iterable,
            total=total,
            map_kwargs=map_kwargs,
            desc="Evaluating complexes",
            **pkwargs,
        )
    assert result is not None
    return list(result), explicit


def irreducible_sias(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> list[Any]:
    """Return candidate SIAs with φₛ > 0.

    These are *not* complexes — overlapping candidates may both appear in
    the returned list. The complexes (a subset satisfying exclusion) are
    obtained from :func:`complexes`. The arguments are as in
    :func:`all_sias`.
    """
    from pyphi.conf import presets

    with presets.use(formalism):
        results, _ = _evaluate_candidates(
            substrate,
            state,
            candidates,
            parallel=parallel,
            progress=progress,
            only_positive=True,
        )
        return results


def complexes(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> Any:
    """Return the complexes of the substrate in its current state.

    Complexes are found by recursive exclusion: accept the candidate with the
    highest φₛ, exclude every candidate that overlaps it, and repeat on the
    candidates that remain. A candidate that an accepted complex has excluded
    takes no further part, so a complex can overlap a candidate with higher
    φₛ when another complex excluded that candidate. The returned
    :class:`~pyphi.models.complex.Complexes` is a tuple of non-overlapping
    :class:`~pyphi.models.complex.Complex` objects ordered by φₛ descending,
    carrying any dropped exclusion-failing tie cliques on ``.ties``. The
    arguments are as in :func:`all_sias`.

    The search walks SIAs in descending φₛ tiers and groups survivors into
    overlap cliques per tier. Each multi-candidate clique escalates to the
    Composition cascade (maximum Φ), and ties at Composition fail the
    exclusion postulate; those dropped cliques are recorded on ``.ties``
    even when no complexes remain. The Φ comparison reuses each candidate's
    SIA and any partition or background settings on the supplied system.

    Notes
    -----
    For results computed under an earlier version of IIT (see
    :doc:`/howto/earlier-versions`): IIT 3.0 provides no paper-canonical
    system-level tie-break, so under it multi-candidate cliques are skipped
    as indeterminate, recorded on ``.ties``, and the tier walk continues to
    the next group.
    """
    from pyphi.conf import presets
    from pyphi.models.complex import Complex
    from pyphi.models.complex import Complexes
    from pyphi.models.complex import ExcludedCandidate
    from pyphi.system import System

    with presets.use(formalism):
        analyses, explicit = _evaluate_candidates(
            substrate,
            state,
            candidates,
            parallel=parallel,
            progress=progress,
            only_positive=True,
        )

        def _as_candidate(sia: Any) -> Candidate:
            indices = tuple(_sia_unit_indices(sia) or ())
            supplied = explicit.get(indices)

            def system() -> System:
                if supplied is not None:
                    return supplied
                return System(substrate, state, subset=indices)

            return Candidate(
                footprint=frozenset(indices),
                phi=float(sia.phi),
                sia_provider=lambda: sia,
                system_provider=system,
                compute_big_phi=lambda candidate: composition_score(
                    candidate.ces(sia=sia)
                ),
            )

        cascade_candidates = [_as_candidate(sia) for sia in analyses if sia]
        # Release reducible systems and SIAs before building any structures.
        del analyses
        explicit.clear()
        if not cascade_candidates:
            return Complexes()
        cascade = (
            iit3_exclusion_cascade
            if _config_iit_version() == "IIT_3_0"
            else exclusion_cascade
        )
        outcome = cascade(cascade_candidates)
        ties = tuple(
            tuple(
                ExcludedCandidate(
                    unit_indices=tuple(sorted(cand.footprint)),
                    phi=cand.phi,
                )
                for cand in sorted(clique, key=lambda c: tuple(sorted(c.footprint)))
            )
            for clique in outcome.failed_cliques
        )
        if not outcome.accepted:
            return Complexes((), ties=ties)

        records = exclusion_records(outcome.accepted, cascade_candidates)
        result = Complexes(
            (
                Complex(
                    sia=cand.sia_provider(),
                    substrate=substrate,
                    is_maximal=(i == 0),
                    excluded=records[tuple(sorted(cand.footprint))],
                )
                for i, cand in enumerate(outcome.accepted)
            ),
            ties=ties,
        )
        validate.non_overlapping(result)
        return result


def maximal_complex(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> Any:
    """Return the complex with maximum φₛ over the substrate.

    Equivalent to the first element of :func:`complexes`; the arguments are
    as in :func:`all_sias`. Returns a
    null-object :class:`~pyphi.models.complex.Complex` (falsy, with empty
    units) when no irreducible candidate exists.
    """
    from pyphi.conf import presets
    from pyphi.models.complex import Complex
    from pyphi.system import System

    with presets.use(formalism):
        found = complexes(
            substrate,
            state,
            candidates=candidates,
            parallel=parallel,
            progress=progress,
        )
        if found:
            return found[0]
        # No irreducible candidate; return a null-object Complex over the empty
        # system (falsy, with empty units).
        from pyphi.conf import config as _config

        empty = System(substrate, state, subset=())
        if _config.formalism.iit.version == "IIT_3_0":
            from pyphi.models.sia import _null_sia  # pyright: ignore[reportPrivateUsage]

            null_sia: Any = _null_sia(empty)
        else:
            from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

            null_sia = NullSystemIrreducibilityAnalysis()
        return Complex(sia=null_sia, substrate=substrate, is_maximal=True, excluded=())
