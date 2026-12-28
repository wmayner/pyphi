# pyright: strict
"""The systems of a substrate, and which of them are complexes.

Use these functions from :mod:`pyphi.substrate`, or as methods of
:class:`~pyphi.substrate.Substrate`.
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
    """Return the purviews that the connections do not rule out.

    A purview is ruled out if its connections with the mechanism fall into separate
    groups. Then φ is zero, or a purview unit has no connection with the mechanism and φ
    is at least as large without it. The mechanism can still be reducible over a purview
    that is returned, because of the transition probabilities.

    Parameters
    ----------
    cm : numpy.ndarray
        The connectivity matrix of the substrate. Entry ``(i, j)`` is 1 if unit i
        is an input to unit j.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purviews : Iterable[tuple[int, ...]]
        The unit indices of each purview to check.

    Returns
    -------
    list[tuple[int, ...]]
        The purviews that remain.

    Raises
    ------
    ValueError
        If ``direction`` is neither cause nor effect.
    """
    rows, bits = connectivity._cm_masks(cm)  # pyright: ignore[reportPrivateUsage]

    def reducible(purview: Purview) -> bool:
        """Return whether the connections rule out ``purview`` for the mechanism."""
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
    """Yield every system of a substrate whose state is reachable.

    The state of a system is reachable if some previous state can lead to it, given
    the state of the units outside the system.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    subset : Iterable[int or str], optional
        The units to form systems from, as indices or labels. All of them by
        default.
    **system_options
        Further arguments of :class:`~pyphi.system.System`.

    Yields
    ------
    System
        A system. The largest come first.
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
    """Yield every system of a substrate whose state is reachable.

    This is the same as :func:`reachable_systems`.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    **kwargs
        Passed to :func:`reachable_systems`.
    """
    return reachable_systems(substrate, state, **kwargs)


def possible_complexes(
    substrate: Substrate, state: tuple[Any, ...], **kwargs: Any
) -> Iterator[System]:
    """Yield the systems of a substrate that could be complexes.

    These are the systems in which every unit has an input and an output in the
    substrate, and whose state is reachable. A system with any other unit is not
    strongly connected, so it has φₛ = 0.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    **kwargs
        Further arguments of :class:`~pyphi.system.System`.

    Yields
    ------
    System
        A system. The largest come first.
    """
    return reachable_systems(
        substrate, state, subset=substrate.causally_significant_units, **kwargs
    )


def _resolved_sia() -> tuple[Any, dict[str, Any]]:
    """Return the function that evaluates a candidate system, and its options.

    It is the ``evaluate_system`` method of the configured version of IIT, looked up
    once for all candidates.
    """
    from pyphi.conf import config
    from pyphi.formalism import FORMALISM_REGISTRY

    formalism: Any = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_system, {"progress": False}


def _candidate_systems(
    substrate: Substrate, state: tuple[Any, ...], candidates: Iterable[Any]
) -> dict[UnitIndices, System]:
    """Return the systems that ``candidates`` describes, by their unit indices.

    Each is given as a set of units or as a :class:`~pyphi.system.System` of
    ``substrate`` in ``state``. Candidates with the same units are kept once, at the
    first occurrence, because two copies would tie and exclude each other. A flat
    sequence of indices or labels, such as ``(0, 1)`` or ``("A", "B")``, is one
    candidate, as in :func:`pyphi.sweep`.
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
    """Return the irreducibility analysis of every candidate system of a substrate.

    This includes the candidates with φₛ = 0. A candidate with φₛ > 0 is not
    necessarily a complex; use :func:`complexes` for those.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    candidates : Iterable, optional
        The systems to evaluate. Each is a set of units, as indices or labels, or a
        :class:`~pyphi.system.System` of this substrate in this state, which keeps
        its partition and background conditioning. Candidates with the same units
        are evaluated once. Defaults to :func:`possible_complexes`, which leaves out
        only systems with φₛ = 0.
    formalism : str or Mapping, optional
        The version of IIT for this call, as in :func:`pyphi.analyze`. Defaults to
        the one in the configuration.
    parallel : bool, optional
        Whether to evaluate candidates in parallel. Defaults to
        ``config.infrastructure.parallel_complex_evaluation``.
    progress : bool, optional
        Whether to show a progress bar. Defaults to the configuration.

    Returns
    -------
    list[SystemIrreducibilityAnalysis]
        The analysis of each candidate.

    Notes
    -----
    There are up to 2ⁿ − 1 candidates for n units. Give ``candidates`` to evaluate
    fewer.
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
    """Return the analyses of the candidates, and the systems that the caller supplied.

    The supplied systems are needed again if ties have to be resolved, because their
    partition and background conditioning cannot be recovered from their indices. If
    ``only_positive`` is True, analyses with φₛ = 0 are discarded as soon as they are
    computed.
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
    """Return the irreducibility analysis of every candidate system with φₛ > 0.

    These systems can overlap, so they are not necessarily complexes; use
    :func:`complexes` for those.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    candidates, formalism, parallel, progress : optional
        As in :func:`all_sias`.

    Returns
    -------
    list[SystemIrreducibilityAnalysis]
        The analysis of each candidate with φₛ > 0.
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
    """Return the complexes of a substrate in a state.

    The candidate system with the highest φₛ is a complex. Every candidate that shares
    units with it is excluded, and the rule is repeated among the rest (Albantakis et
    al. 2023, Eq. 25). The complexes therefore do not overlap.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    candidates, formalism, parallel, progress : optional
        As in :func:`all_sias`.

    Returns
    -------
    tuple[Complex, ...]
        The complexes, from the highest φₛ to the lowest. It is empty if no
        candidate has φₛ > 0. The ``excluded`` attribute of each lists the
        candidates that overlap it.

    Examples
    --------
    >>> from pyphi import examples
    >>> system = examples.grid3_system()
    >>> for found in complexes(system.substrate, system.state):
    ...     print(found.unit_indices, round(found.phi, 3))
    (2,) 0.07
    (0,) 0.07
    (1,) 0.043

    Notes
    -----
    If candidates that share units tie for the highest φₛ, the one with the highest Φ
    is the complex, which requires computing their cause-effect structures. If Φ
    also ties, none of them is a complex. IIT 3.0 has no rule for ties, so there none
    of the tied candidates is a complex. In both cases the ``ties`` attribute of the
    result lists them, also if there are no complexes.

    There are up to 2ⁿ − 1 candidates for n units. Give ``candidates`` to consider
    fewer. The result then depends on which candidates you give.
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
    """Return the complex with the highest φₛ of a substrate in a state.

    This is the first of :func:`complexes`, which takes as long to compute.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    candidates, formalism, parallel, progress : optional
        As in :func:`all_sias`.

    Returns
    -------
    Complex
        The complex. If there is none, the object returned has no units and φₛ = 0,
        and is false in a condition such as ``if found:``.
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
