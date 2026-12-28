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

from . import utils
from . import validate
from ._units import is_sequence
from .condensation import Candidate
from .condensation import _sia_unit_indices  # pyright: ignore[reportPrivateUsage]
from .condensation import composition_score
from .condensation import find_complexes
from .types import UnitIndices

if TYPE_CHECKING:
    from .models.complex import Complex
    from .models.complex import Complexes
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
    from pyphi import exceptions
    from pyphi.system import System

    validate.is_substrate(substrate)
    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    # Return systems largest to smallest to optimize parallel resource usage.
    coerced = validate._coerce_state(  # pyright: ignore[reportPrivateUsage]
        state, substrate.state_space
    )
    for units in utils.powerset(indices, nonempty=True, reverse=True):
        with contextlib.suppress(exceptions.StateUnreachableError):
            yield System(substrate, coerced, subset=units, **system_options)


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
    from pyphi.system import System

    if isinstance(candidates, str):
        raise TypeError(
            "candidates is a collection of subsets, such as [(0, 1), ('A', 'C')]; "
            f"got the string {candidates!r}"
        )
    candidate_list: list[Any] = list(candidates)
    if candidate_list and not any(
        isinstance(c, System) or is_sequence(c) for c in candidate_list
    ):
        candidate_list = [candidate_list]
    coerced = validate._coerce_state(  # pyright: ignore[reportPrivateUsage]
        state, substrate.state_space
    )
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
    """See :meth:`~pyphi.substrate.Substrate.all_sias`."""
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
    from pyphi.system import System

    explicit: dict[UnitIndices, System] = (
        {} if candidates is None else _candidate_systems(substrate, state, candidates)
    )
    if candidates is None:
        # If nothing leads to the state, this raises an error. Without it, every
        # candidate would be skipped, as if none were irreducible.
        System(substrate, state)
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
    """See :meth:`~pyphi.substrate.Substrate.irreducible_sias`."""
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
) -> Complexes:
    """See :meth:`~pyphi.substrate.Substrate.complexes`."""
    from pyphi.conf import presets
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

        irreducible = [_as_candidate(sia) for sia in analyses if sia]
        # Release reducible systems and SIAs before building any structures.
        del analyses
        explicit.clear()
        found, ties = find_complexes(substrate, irreducible)
        return Complexes(
            found,
            ties=(
                [ExcludedCandidate(sorted(c.footprint), c.phi) for c in tied]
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
