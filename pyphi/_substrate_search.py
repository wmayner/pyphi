# pyright: strict
"""The systems of a substrate, and which of them are complexes.

Use these functions from :mod:`pyphi.substrate`, or as methods of
:class:`~pyphi.substrate.Substrate`.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

from pyphi import _symmetry
from pyphi import conf
from pyphi import exceptions
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.models.complex import Complex
from pyphi.models.complex import Complexes
from pyphi.models.complex import ExcludedCandidate
from pyphi.models.sia import _null_sia  # pyright: ignore[reportPrivateUsage]
from pyphi.parallel import FilterFold
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce

from . import utils
from . import validate
from ._units import is_sequence
from .condensation import Candidate
from .condensation import composition_score
from .condensation import find_complexes
from .types import UnitIndices

if TYPE_CHECKING:
    from .substrate import Substrate
    from .system import System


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
    validate.is_substrate(substrate)
    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    return _reachable(
        substrate, _coerced(substrate, state), _subsets(indices), **system_options
    )


def _coerced(substrate: Substrate, state: tuple[Any, ...]) -> tuple[int, ...]:
    """Return a state of the substrate as the index of each unit's state."""
    return validate._coerce_state(  # pyright: ignore[reportPrivateUsage]
        state, substrate.state_space
    )


def _subsets(units: Iterable[int]) -> Iterator[UnitIndices]:
    """Yield the sets of units, the largest first, so that parallel workers finish at
    about the same time.
    """
    for subset in utils.powerset(units, nonempty=True, reverse=True):
        yield subset[::-1]


def _reachable(
    substrate: Substrate,
    state: tuple[int, ...],
    subsets: Iterable[UnitIndices],
    **system_options: Any,
) -> Iterator[System]:
    """Yield the system of each set of units, if its state is reachable."""
    from pyphi.system import System

    for units in subsets:
        with contextlib.suppress(exceptions.StateUnreachableError):
            yield System(substrate, state, subset=units, **system_options)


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
    from pyphi.formalism import FORMALISM_REGISTRY

    formalism: Any = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_system, {"progress": False}


def _listed(candidates: Iterable[Any]) -> list[Any]:
    """Return the candidates as a list of systems and of sets of units.

    A flat sequence of indices or labels, such as ``(0, 1)`` or ``("A", "B")``, is one
    candidate, as in :func:`pyphi.sweep`.
    """
    from pyphi.system import System

    if isinstance(candidates, str):
        raise TypeError(
            "candidates is a collection of subsets, such as [(0, 1), ('A', 'C')]; "
            f"got the string {candidates!r}"
        )
    listed = list(candidates)
    if listed and not any(isinstance(c, System) or is_sequence(c) for c in listed):
        return [listed]
    return listed


def _candidate_systems(
    substrate: Substrate, state: tuple[Any, ...], candidates: Iterable[Any]
) -> dict[UnitIndices, System]:
    """Return the systems that ``candidates`` describes, by their unit indices.

    Each is given as a set of units or as a :class:`~pyphi.system.System` of
    ``substrate`` in ``state``. Candidates with the same units are kept once, at the
    first occurrence, because two copies would tie and exclude each other.
    """
    from pyphi.system import System

    coerced = _coerced(substrate, state)
    found: dict[UnitIndices, System] = {}
    for candidate in _listed(candidates):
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
    """See :meth:`~pyphi.substrate.Substrate.all_sias`."""
    with presets.use(formalism):
        results, _ = _evaluate_candidates(
            substrate, state, candidates, parallel=parallel, progress=progress
        )
        return results


def _orbit(
    units: UnitIndices, symmetries: Sequence[_symmetry.Assignment]
) -> Iterable[UnitIndices]:
    """Return the sets of units that the automorphisms turn one into, itself included.

    Each system is analyzed by itself if the result can depend on how the units are
    numbered: under IIT 3.0, which uses the first of the purviews that tie, and with the
    heuristic search for the partition of a large system.
    """
    from pyphi.formalism.iit4 import _upper_bound_mip

    if config.formalism.iit.version == "IIT_3_0" or _upper_bound_mip.applies(len(units)):
        return (units,)
    return _symmetry.orbit(units, symmetries, _symmetry.assigned_units)


def _first_of_each_orbit(
    subsets: Iterable[UnitIndices], symmetries: Sequence[_symmetry.Assignment]
) -> Iterator[UnitIndices]:
    """Leave out the sets of units into which automorphisms turn an earlier one."""
    seen: set[UnitIndices] = set()
    for units in subsets:
        if units not in seen:
            seen.update(_orbit(units, symmetries))
            yield units


def _evaluate_candidates(
    substrate: Substrate,
    state: tuple[Any, ...],
    candidates: Iterable[Any] | None,
    *,
    parallel: bool | None,
    progress: bool | None,
    only_positive: bool = False,
    symmetries: Sequence[_symmetry.Assignment] = (),
) -> tuple[list[Any], dict[UnitIndices, System]]:
    """Return the analyses of the candidates, and the systems that the caller supplied.

    The supplied systems are needed again if ties have to be resolved, because their
    partition and background conditioning cannot be recovered from their indices. If
    ``only_positive`` is True, analyses with φₛ = 0 are discarded as soon as they are
    computed. Of the candidates that ``symmetries`` turn into each other, only the first
    is analyzed.
    """
    from pyphi.system import System

    explicit: dict[UnitIndices, System] = {}
    if candidates is None:
        # If nothing leads to the state, this raises an error. Without it, every
        # candidate would be skipped, as if none were irreducible.
        System(substrate, state)
        units = substrate.causally_significant_units
        subsets: Iterable[UnitIndices] = _subsets(units)
        total = 2 ** len(units) - 1
    else:
        explicit = _candidate_systems(substrate, state, candidates)
        subsets = explicit
        total = len(explicit)
    if symmetries:
        subsets = list(_first_of_each_orbit(subsets, symmetries))
        total = len(subsets)
    iterable: Iterable[System] = (
        _reachable(substrate, _coerced(substrate, state), subsets)
        if candidates is None
        else [explicit[units] for units in subsets]
    )
    sia_fn, map_kwargs = _resolved_sia()
    overrides: dict[str, Any] = {
        name: value
        for name, value in (("parallel", parallel), ("progress", progress))
        if value is not None
    }
    pkwargs: dict[str, Any] = conf.parallel_kwargs(
        config.infrastructure.parallel_complex_evaluation, **overrides
    )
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
    """See :meth:`~pyphi.substrate.Substrate.irreducible_sias`."""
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
) -> Complexes:
    """See :meth:`~pyphi.substrate.Substrate.complexes`."""
    from pyphi.system import System

    if candidates is not None:
        candidates = _listed(candidates)
    with presets.use(formalism):
        symmetries: tuple[_symmetry.Assignment, ...] = ()
        # A system that the caller supplies can have a partition of its own.
        if not any(isinstance(candidate, System) for candidate in candidates or ()):
            symmetries = _symmetry.of_substrate(substrate, _coerced(substrate, state))
        analyses, explicit = _evaluate_candidates(
            substrate,
            state,
            candidates,
            parallel=parallel,
            progress=progress,
            only_positive=True,
            symmetries=symmetries,
        )
        evaluate, options = _resolved_sia()

        def _as_candidate(units: UnitIndices, known: Any) -> Candidate:
            """Describe a candidate, given the analysis of the first in its orbit."""
            supplied = explicit.get(units)
            first = tuple(known.unit_indices or ())

            def system() -> System:
                if supplied is not None:
                    return supplied
                return System(substrate, state, subset=units)

            @functools.cache
            def analysis() -> Any:
                return known if units == first else evaluate(system(), **options)

            return Candidate(
                footprint=frozenset(units),
                phi=float(known.phi),
                sia_provider=analysis,
                system_provider=system,
                compute_big_phi=lambda candidate: composition_score(
                    candidate.ces(sia=analysis())
                ),
                orbit=first,
            )

        known_by_units = {
            units: sia
            for sia in analyses
            for units in _orbit(tuple(sia.unit_indices or ()), symmetries)
        }
        subsets = explicit or _subsets(substrate.causally_significant_units)
        irreducible = [
            _as_candidate(units, known_by_units[units])
            for units in subsets
            if units in known_by_units
        ]
        # Release reducible systems and SIAs before building any structures.
        del analyses, known_by_units
        explicit.clear()
        found, ties = find_complexes(substrate, irreducible)
        return Complexes(
            found,
            ties=(
                [ExcludedCandidate(tuple(sorted(c.footprint)), c.phi) for c in tied]
                for tied in ties
            ),
        )


def maximal_complex(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> Complex:
    """See :meth:`~pyphi.substrate.Substrate.maximal_complex`."""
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
        if config.formalism.iit.version == "IIT_3_0":
            null_sia: Any = _null_sia(System(substrate, state, subset=()))
        else:
            from pyphi.models.sia import NullSystemIrreducibilityAnalysis

            null_sia = NullSystemIrreducibilityAnalysis()
        return Complex(null_sia, substrate, unit_indices=(), is_maximal=True)
