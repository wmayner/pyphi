"""The computation of a system's distinctions, for every version of IIT."""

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
    """Return the distinctions with φ_d > 0, as a list.

    Parameters
    ----------
    concepts : Iterable
        Distinctions, or nested iterables of them. None is skipped.
    """
    return list(filter(None, cast(Iterable[Distinction | None], collapse(concepts))))


def _any_phi(concepts: Iterable[Any]) -> list[Distinction]:
    """Return all of the distinctions in nested iterables, as a list."""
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
    """Return the distinctions of a system, without resolving ties.

    ``system.distinctions()`` is the interface to this. The configuration selects the
    version of IIT.

    Parameters
    ----------
    system : System
        The system.
    mechanisms : Iterable[Iterable[int or str]], optional
        The mechanisms to consider, as unit indices or labels. By default, all
        nonempty sets of the system's units.
    purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for every cause and effect. By default, all those
        in the system.
    cause_purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for causes, in place of ``purviews``.
    effect_purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for effects, in place of ``purviews``.
    directions : Iterable[Direction], optional
        The directions in which ``scope`` applies. By default, both. Without
        ``scope``, this has no effect. Each distinction has a cause and an effect in
        any case.
    only_positive_phi : bool, optional
        Whether to leave out mechanisms with φ_d = 0, which do not specify a
        distinction. True by default.
    scope : CESScope, optional
        The mechanisms and purviews to consider, in place of the arguments above.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_distinction_evaluation`` override that
        option.

    Returns
    -------
    UnresolvedDistinctions
        The distinctions. Under IIT 4.0, a cause or effect can still be tied with
        others or be incongruent with the state that the system specifies.

    Raises
    ------
    ValueError
        If ``scope`` is combined with mechanisms or purviews.
    TypeError
        If a name in ``kwargs`` is not an option of parallel computation.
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
