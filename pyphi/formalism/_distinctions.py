"""The computation of a system's distinctions, for every version of IIT."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from pyphi import _symmetry
from pyphi import conf
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism._queries import distinction
from pyphi.models import Distinction
from pyphi.models import UnresolvedDistinctions
from pyphi.parallel import FilterFold
from pyphi.parallel import map_fold
from pyphi.relabel import relabel_distinction
from pyphi.scope import CESScope
from pyphi.scope import enumerate_scoped_mechanisms
from pyphi.scope import resolve_scope
from pyphi.types import Mechanism

if TYPE_CHECKING:
    from pyphi.system import System


def _mech_cost(mechanism: Mechanism) -> int:
    return 1 << len(mechanism)


def _find_distinction(
    mechanism: Mechanism, *, system: System, scope: CESScope
) -> Distinction | None:
    """Return the distinction of a mechanism, or None if no purview is in the scope."""
    purviews = {}
    for direction, name in (
        (Direction.CAUSE, "cause_purviews"),
        (Direction.EFFECT, "effect_purviews"),
    ):
        axis = scope.purview_axis(direction, mechanism)
        if axis.unconstrained:
            continue
        purviews[name] = axis.potential_purviews(system, direction, mechanism)
        if not purviews[name]:
            return None
    return distinction(system, mechanism, **purviews, progress=False)


def _assigned(
    found: Distinction, assignment: _symmetry.Assignment | None, labels: Any
) -> Distinction:
    """Return the distinction of the mechanism to which an automorphism assigns another.

    ``found`` is the distinction of the other one. If causes or effects tie, the result
    has the one that a search would choose, which is always the first.
    """
    if assignment is None:
        return found
    moved = relabel_distinction(found, assignment, labels)
    return Distinction(moved.mechanism, _first(moved.cause), _first(moved.effect))


def _first(mice: Any) -> Any:
    """Return the first of the causes or effects that tie with this one."""
    return mice.purview_ties[0].state_ties[0].partition_ties[0]


def compute_distinctions(
    system: System, *, scope: CESScope | None = None, **kwargs: Any
) -> UnresolvedDistinctions:
    """Return the distinctions of a system, without resolving ties.

    ``system.all_distinctions()`` is the interface to this. The configuration selects
    the version of IIT.

    Parameters
    ----------
    system : System
        The system.
    scope : CESScope, optional
        The mechanisms and purviews to consider. By default, all of them.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_distinction_evaluation`` override that
        option.

    Returns
    -------
    UnresolvedDistinctions
        The distinctions, which are the mechanisms with φ_d > 0. Under IIT 4.0, a cause
        or effect can still be tied with others or be incongruent with the state that
        the system specifies.

    Raises
    ------
    TypeError
        If a name in ``kwargs`` is not an option of parallel computation.
    """
    conf.reject_unknown_kwargs("distinctions", kwargs)
    if scope is not None:
        scope = resolve_scope(scope, system.substrate.unit_labels)
    searched = CESScope() if scope is None else scope
    mechanisms = enumerate_scoped_mechanisms(system, searched)
    # Of the mechanisms that automorphisms turn into each other, only one is searched.
    generators = ()
    if not (searched.cause_purviews.names_units or searched.effect_purviews.names_units):
        generators = _symmetry.of_system(system)
    orbits = _symmetry.orbits(mechanisms, generators, _symmetry.assigned_units)
    representatives = [m for m in mechanisms if orbits[m].representative == m]
    found: Any = map_fold(
        _find_distinction,
        representatives,
        folder=FilterFold(bool),
        map_kwargs={"system": system, "scope": searched},
        desc="Computing distinctions",
        total=len(representatives),
        # Larger mechanisms span larger cause/effect repertoires; a cheap
        # directional proxy for per-mechanism cost.
        size_func=_mech_cost,
        **conf.parallel_kwargs(
            config.infrastructure.parallel_distinction_evaluation, **kwargs
        ),
    )
    by_mechanism = {distinction.mechanism: distinction for distinction in found}
    concepts = [
        _assigned(
            by_mechanism[orbits[mechanism].representative],
            orbits[mechanism].assignment(mechanism),
            system.unit_labels,
        )
        for mechanism in mechanisms
        if orbits[mechanism].representative in by_mechanism
    ]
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
