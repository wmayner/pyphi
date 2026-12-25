"""Shared mechanism and purview traversal under the active formalism."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from more_itertools import collapse

from pyphi import conf
from pyphi import utils
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.models import Distinction
from pyphi.models import UnresolvedDistinctions
from pyphi.parallel import FilterFold
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.types import Mechanism
from pyphi.types import Purview

if TYPE_CHECKING:
    from pyphi.system import System


def _mech_cost(mechanism: Mechanism) -> int:
    return 1 << len(mechanism)


def only_positive_distinctions(concepts: Iterable[Any]) -> list[Distinction]:
    return list(filter(None, cast(Iterable[Distinction | None], collapse(concepts))))


def _any_phi(concepts: Iterable[Any]) -> list[Distinction]:
    return list(cast(Iterable[Distinction], collapse(concepts)))


def compute_distinctions(
    system: System,
    mechanisms: Iterable[Mechanism] | None = None,
    purviews: Iterable[Purview] | None = None,
    cause_purviews: Iterable[Purview] | None = None,
    effect_purviews: Iterable[Purview] | None = None,
    directions: Iterable[Direction] | None = None,
    only_positive_phi: bool = True,
    scope: Any | None = None,
    **kwargs: Any,
) -> UnresolvedDistinctions:
    """Compute the bag of distinctions for a system, restricted by the
    given mechanism / purview / direction filters or a :class:`CESScope`.

    Distinctions are computed over the mechanisms via
    :func:`pyphi.parallel.map_reduce`, so the ``parallel`` keyword and the
    other keys of ``config.infrastructure.parallel_distinction_evaluation``
    govern the work.

    Parameters
    ----------
    system : System
        The system for which to determine the
        :class:`~pyphi.models.distinctions.Distinctions`.
    mechanisms : tuple[tuple[int]], optional
        Restrict possible mechanisms to those in this list. If ``None``, the
        non-empty powerset of system nodes is used.
    purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    cause_purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    effect_purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    directions : Iterable[Direction], optional
        Restrict possible directions to these.
    only_positive_phi : bool
        Whether to only return distinctions with positive φ (default
        ``True``).
    scope : CESScope, optional
        Declarative mechanism and purview scope. Cannot be combined with
        explicit ``mechanisms``, ``purviews``, ``cause_purviews``, or
        ``effect_purviews``.
    parallel : bool, optional
        Whether to compute distinctions in parallel. If given, overrides
        :data:`config.infrastructure.parallel_distinction_evaluation`.

    Returns
    -------
    Distinctions
        An :class:`~pyphi.models.UnresolvedDistinctions` over the surviving
        distinctions. It is unresolved because the active formalism's MICE search
        may return tied specified states; IIT 3.0 callers route through
        ``ces_distance``, which accepts the base distinctions unchanged.
    """
    # Reuse the same filters for mechanism enumeration and every worker.
    directions = Direction.both() if directions is None else tuple(directions)
    if kwargs:
        conf.reject_unknown_kwargs("distinctions", kwargs)
    purview_scope: Any = None
    total = None
    if scope is not None:
        from pyphi.scope import enumerate_scoped_mechanisms
        from pyphi.scope import resolve_scope

        scope = resolve_scope(scope, system.unit_labels)
        if any(
            arg is not None
            for arg in (mechanisms, purviews, cause_purviews, effect_purviews)
        ):
            raise ValueError(
                "scope cannot be combined with explicit mechanisms, purviews, "
                "cause_purviews, or effect_purviews"
            )
        mechanisms = enumerate_scoped_mechanisms(
            system,
            scope,
            directions=directions,
            only_positive_phi=only_positive_phi,
        )
        total = len(mechanisms)
        if not scope.purviews_unconstrained:
            purview_scope = scope
    elif mechanisms is None:
        mechanisms = list(utils.powerset(system.unit_indices, nonempty=True))
        total = len(mechanisms)
    else:
        with contextlib.suppress(TypeError):
            # ``mechanisms`` may be a generator; the TypeError is suppressed.
            total = len(mechanisms)  # pyright: ignore[reportArgumentType]

    if purviews is not None or cause_purviews is not None or effect_purviews is not None:
        from pyphi.formalism.queries import _directional_purviews

        cause_purviews, effect_purviews = _directional_purviews(
            system, purviews, cause_purviews, effect_purviews
        )

    from pyphi.formalism.queries import distinction

    def compute_concept(mechanism: Mechanism, **kw: Any) -> Any:
        p_scope = kw.pop("purview_scope", None)
        if p_scope is not None:
            for direction, key in (
                (Direction.CAUSE, "cause_purviews"),
                (Direction.EFFECT, "effect_purviews"),
            ):
                if direction not in directions:
                    continue
                axis = p_scope.purview_axis(direction, mechanism)
                if axis.unconstrained:
                    continue
                candidates = axis._potential_purviews(system, direction, mechanism)
                if only_positive_phi and not candidates:
                    return None
                kw[key] = candidates
        return distinction(system, mechanism, **kw, progress=False)

    parallel_kwargs: dict[str, Any] = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_distinction_evaluation), **kwargs
    )
    map_kwargs = {
        "cause_purviews": cause_purviews,
        "effect_purviews": effect_purviews,
        "purview_scope": purview_scope,
    }
    if only_positive_phi:
        concepts: Any = map_fold(
            compute_concept,
            mechanisms,
            folder=FilterFold(bool),
            map_kwargs=map_kwargs,
            desc="Computing distinctions",
            total=total,
            # Larger mechanisms span larger cause/effect repertoires; a cheap
            # directional proxy for per-mechanism cost.
            size_func=_mech_cost,
            **parallel_kwargs,
        )
    else:
        concepts = map_reduce(
            compute_concept,
            mechanisms,
            map_kwargs=map_kwargs,
            reduce_func=_any_phi,
            desc="Computing distinctions",
            total=total,
            # Larger mechanisms span larger cause/effect repertoires; a cheap
            # directional proxy for per-mechanism cost.
            size_func=_mech_cost,
            **parallel_kwargs,
        )
    # ``find_mice`` may return tied specified states under the active
    # formalism (IIT 4.0 in particular), so the conservative answer is
    # ``UnresolvedDistinctions``. Callers in IIT 4.0 phi_structure
    # immediately call ``resolve_congruence``; IIT 3.0 callers route
    # through ``ces_distance`` which accepts the base ``Distinctions``.
    return UnresolvedDistinctions(
        concepts,
        scope=scope,
        config=config.snapshot(),
        system_fingerprint=system.fingerprint,
    )
