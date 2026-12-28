"""Cause and effect repertoires, and quantities computed from them.

A *repertoire* is a probability distribution over the states of some units of a
system, the *purview*, given the current state of other units, the *mechanism*. A
cause repertoire is over the purview's previous states and an effect repertoire is
over its next states. φ values are computed by comparing repertoires.

The usual way to call these functions is through :class:`~pyphi.system.System`,
which has a method of the same name for each of the following:

- ``cause_repertoire``, ``effect_repertoire``: the probability of each previous or
  next state of the purview, given the mechanism's state.
- ``unconstrained_cause_repertoire``, ``unconstrained_effect_repertoire``: the same
  without a mechanism.
- ``partitioned_repertoire``: the same when a partition cuts the mechanism and
  purview into independent parts.
- ``expand_cause_repertoire``, ``expand_effect_repertoire``: a repertoire extended to
  more units.
- ``forward_cause_repertoire``: the probability of the mechanism's current state,
  given each previous state of the purview. Bayes' rule turns it into the cause
  repertoire. ``forward_effect_repertoire`` is the effect repertoire itself.
- ``unconstrained_forward_cause_repertoire``,
  ``unconstrained_forward_effect_repertoire``: averages of the forward probabilities
  over all states of the units that they are conditional on.
- ``forward_cause_probability``, ``forward_effect_probability``: single entries of the
  forward repertoires.
- ``intrinsic_specification``: the purview state that the mechanism specifies.
- ``potential_purviews``: the purviews that a mechanism could be irreducible over.
- ``cause_info``, ``effect_info``, ``cause_effect_info``: the information measures of
  IIT 3.0.

``repertoire``, ``unconstrained_repertoire`` and other functions without "cause" or
"effect" in their names take the :class:`~pyphi.direction.Direction` as an argument.

In these functions the system comes first, as ``cs``, and the mechanism and purview
are tuples of unit indices in ascending order. The methods of ``System`` also accept
unit labels, in any order.

Notes
-----
A repertoire is an array with one axis per unit of the *substrate*. The axis of a
purview unit has one entry for each of its states, and every other axis has size 1.
A NumPy array can have at most 64 axes. If the substrate has more than 63 units, the
functions of this module return arrays with axes for the purview's units only, or with
one axis of size 1 for an empty purview, and the methods of ``System`` raise an error.

Every repertoire is computed from tables of single units' transition probabilities, in
which the inputs that don't count have been averaged over
(:class:`~pyphi.core._unit_tables.UnitTables`).

Results are cached, and systems with equal contents share them. They are deleted when
the last such system is, or earlier if memory runs short. Cached arrays are read-only.
The option ``config.infrastructure.cache_repertoires`` turns caching off.

Examples
--------
Unit 0 of this system is an OR gate with units 1 and 2 as inputs. It is ON, so they
cannot both have been OFF:

>>> import pyphi
>>> system = pyphi.examples.basic_system()
>>> repertoire = system.cause_repertoire((0,), (1, 2))
>>> repertoire.shape
(1, 2, 2)
>>> repertoire.squeeze().round(3)
array([[0.   , 0.333],
       [0.333, 0.333]])
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextvars import ContextVar
from functools import wraps
from typing import Any
from typing import NamedTuple
from typing import Never
from typing import cast

import numpy as np
from numpy.typing import NDArray

from pyphi import connectivity as _connectivity
from pyphi import distribution as _dist
from pyphi import numerics
from pyphi import utils as _utils
from pyphi import validate as _validate
from pyphi.cache.content import ContentCache
from pyphi.conf import config
from pyphi.core import _elimination
from pyphi.core import _unit_factors
from pyphi.core._mean_product import mean_product
from pyphi.core._unit_tables import Scaled
from pyphi.direction import Direction
from pyphi.distribution import repertoire_shape
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import repertoire_distance as _repertoire_distance
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models import Distinction
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.models.state_specification import StateSpecification
from pyphi.numerics import SMALLEST_NORMAL as _SMALLEST_NORMAL
from pyphi.validate import state_index as _state_index

type _Probabilities = NDArray[np.float64]

# One ContentCache per memoized function name.
_kernel_caches: dict[str, ContentCache] = {}

_UNSET: Any = object()


def _background_conditioning(cs: Any) -> str:
    """Return how a system treats the previous states of its background units.

    This is the system's own setting or, if it has none, the configured one
    (``config.formalism.iit.background_conditioning``). It is part of every cache key.
    """
    pinned = getattr(cs, "background_conditioning", _UNSET)
    if pinned is _UNSET:
        return cs._resolved_background_conditioning()
    if pinned is not None:
        return pinned
    return config.formalism.iit.background_conditioning


_transient: ContextVar[bool] = ContextVar("pyphi_transient_repertoires", default=False)


@contextlib.contextmanager
def transient_repertoires() -> Iterator[None]:
    """Do not store the repertoires that are computed in a ``with`` block.

    Repertoires that were stored before are still used. This applies only to the current
    thread, or the current task under ``asyncio``.

    Notes
    -----
    Use this for a loop over every state of a mechanism or purview, in which each
    repertoire is needed only once. For ``n`` binary units, storing them all could take
    4ⁿ entries that would never be read again.
    """
    token = _transient.set(True)
    try:
        yield
    finally:
        _transient.reset(token)


def _freeze(result: Any) -> Any:
    """Make an array read-only. Any other value is returned as it is."""
    if isinstance(result, np.ndarray):
        return _utils.np_immutable(result)
    return result


def _memoize(fn: Callable, *, cache_name: str | None = None) -> Callable:
    """Cache a function of a system, sharing the results between equal systems.

    Systems are equal if they have the same content, whatever their unit labels. Their
    results are deleted when the last of them is, and the least recently used ones
    earlier if memory reaches the configured limit. Nothing is stored if
    ``config.infrastructure.cache_repertoires`` is false or within
    :func:`transient_repertoires`. Returned arrays are read-only.

    The way that background units are treated is part of the key, so results for one
    setting are never used for another.
    """
    name = cache_name or fn.__name__
    cache = ContentCache(f"kernel.{name}")
    _kernel_caches[name] = cache

    @wraps(fn)
    def wrapper(cs: Any, *args: Any) -> Any:
        if not config.infrastructure.cache_repertoires:
            return _freeze(fn(cs, *args))
        fp = cs._fingerprint
        cache.observe(cs, fp)
        key_args = (_background_conditioning(cs), *args)
        return cache.get_or_compute(
            fp,
            key_args,
            lambda: _freeze(fn(cs, *args)),
            store=not _transient.get(),
        )

    return wrapper


def cache_info() -> dict[str, dict[str, int]]:
    """Return the number of cached results of each function.

    Returns
    -------
    dict
        For each function's name, a dictionary with the number of results as
        ``"size"``.
    """
    return {name: {"size": c.size} for name, c in _kernel_caches.items()}


def clear_caches(cs: Any | None = None) -> None:
    """Delete cached results.

    Parameters
    ----------
    cs : System, optional
        Delete only the results of this system, which it shares with any equal
        ones. ``None`` deletes all results.
    """
    if cs is None:
        for c in _kernel_caches.values():
            c.clear()
        return
    fp = cs._fingerprint
    for c in _kernel_caches.values():
        c.evict(fp)
    for averages in cs._averages.values():
        averages.clear()


# ---- arrays ----


MAX_REPERTOIRE_SUBSTRATE_SIZE = 63
"""The largest substrate, in units, whose repertoires have one axis per unit.

NumPy arrays can have at most 64 axes.
"""

MAX_FORWARD_ARRAY_ENTRIES = 2**24
"""The largest number of entries in a repertoire.

At eight bytes per entry, this is 128 MiB. The probability of a single state does not
need such an array.
"""


def require_axes(cs: Any) -> None:
    """Raise an error if the substrate has too many units for one axis per unit.

    Parameters
    ----------
    cs : System
        The system.

    Raises
    ------
    ValueError
        If the substrate has more than :data:`MAX_REPERTOIRE_SUBSTRATE_SIZE` units.
    """
    n = len(cs.substrate.factored_tpm.alphabet_sizes)
    if n > MAX_REPERTOIRE_SUBSTRATE_SIZE:
        raise ValueError(
            f"repertoire computation requires at most "
            f"{MAX_REPERTOIRE_SUBSTRATE_SIZE} substrate units (got {n}), "
            "because repertoires have one NumPy axis per substrate unit "
            "(NumPy's limit is 64). "
            "To analyze a smaller subset, condition out fixed units with "
            "substrate.tpm.subtpm(fixed_units, fixed_state) and build a "
            "Substrate from the result; use FactoredTPM.row(...) or "
            "Substrate.simulate(...) to work with the full sparse substrate."
        )


def _validate_array_size(entries: int, what: str, over: tuple[int, ...]) -> None:
    """Raise an error if a calculation needs too large an array."""
    if entries > MAX_FORWARD_ARRAY_ENTRIES:
        raise ValueError(
            f"{what} over {over} is infeasible at this size: it needs an "
            f"array of {entries:,} entries (limit "
            f"{MAX_FORWARD_ARRAY_ENTRIES:,})"
        )


def _shape(cs: Any, purview: tuple[int, ...], what: str) -> list[int]:
    """Return the shape of a repertoire, or raise an error if it would be too large."""
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    _validate_array_size(math.prod(sizes[u] for u in purview), what, purview)
    if len(sizes) <= MAX_REPERTOIRE_SUBSTRATE_SIZE:
        return repertoire_shape(range(len(sizes)), purview, sizes)
    return [sizes[u] for u in purview] or [1]


def _state(
    cs: Any, mechanism: tuple[int, ...], mechanism_state: Any | None
) -> tuple[int, ...]:
    """Return the state of each mechanism unit, by default its current state."""
    if mechanism_state is None:
        return _utils.state_of(mechanism, cs.state)
    # Convert Boolean letters before caching. A Boolean mask and an integer
    # index have the same hash but select different entries in NumPy.
    state = tuple(map(_state_index, mechanism_state))
    if len(state) != len(mechanism):
        raise ValueError(
            f"mechanism_state has {len(state)} entries but the "
            f"mechanism has {len(mechanism)} units; provide one state entry "
            "per mechanism unit."
        )
    return state


# ---- probabilities too small for a float ----


def _scaled_product(shape: Sequence[int], factors: Iterable[Scaled]) -> Scaled:
    """Return a product of nonnegative arrays, as mantissas and binary exponents.

    The mantissas are multiplied and the exponents are added as integers, so the only
    rounding is that of the mantissas. Adding logarithms instead would lose more accuracy
    the smaller the product is.
    """
    mantissa = np.ones(shape)
    exponent = np.zeros(shape, dtype=np.int64)
    for factor_mantissa, factor_exponent in factors:
        mantissa, carry = np.frexp(mantissa * factor_mantissa)
        exponent = exponent + factor_exponent + carry
    return mantissa, exponent


def _rescale(product: Scaled, max_exponent: int = 0) -> tuple[_Probabilities, int]:
    """Return numbers as floats, divided by a power of two, and the exponent of that.

    The largest one gets the binary exponent ``max_exponent``. If all of them are 0, they
    stay 0.
    """
    mantissa, exponent = product
    positive = mantissa > 0
    if not positive.any():
        return np.zeros(mantissa.shape), 0
    shift = int(exponent[positive].max()) - max_exponent
    with np.errstate(under="ignore"):
        return np.ldexp(mantissa, np.where(positive, exponent - shift, 0)), shift


def _rescaled_product(
    shape: tuple[int, ...], factors: Sequence[_Probabilities], *, max_exponent: int = 0
) -> _Probabilities:
    """Return a product of nonnegative arrays, multiplied by a power of two.

    By default its largest entry is at least 0.5 and less than 1. The product can then be
    normalized even if all its entries would be too small for a float. A product that is
    0 everywhere stays 0.

    Parameters
    ----------
    shape : tuple of int
        The shape of the product.
    factors : sequence of numpy.ndarray
        The arrays, which can be broadcast to ``shape``.
    max_exponent : int, optional
        The binary exponent of the largest entry. A larger exponent keeps small entries
        from becoming 0 if they are to be added up first.

    Returns
    -------
    numpy.ndarray
        The product times ``2**(max_exponent - e)``, where ``e`` is the binary exponent
        of its largest entry.
    """
    product = _scaled_product(shape, map(np.frexp, factors))
    return _rescale(product, max_exponent)[0]


def _probability_product(probabilities: list[float]) -> float:
    """Return the product of some probabilities, which is 0 only if one of them is.

    Parameters
    ----------
    probabilities : list of float
        Probabilities between 0 and 1.

    Returns
    -------
    float
        Their product.

    Raises
    ------
    FloatingPointError
        If every probability is positive but the product is below the smallest
        normal float (about 2.2e-308), where it is 0 or has lost accuracy.

    Notes
    -----
    A product of positive probabilities is the probability of a possible event, however
    improbable. If it were returned as 0, it could not be told from the probability of
    an impossible event, and a measure based on the ratio of two probabilities would
    give 0 where the logarithm of the ratio is finite and can be large.
    """
    # Multiply Python floats in part order. A true zero may follow a tiny
    # partial product even when NumPy raises on underflow.
    product = math.prod(probabilities, start=1.0)
    if product >= _SMALLEST_NORMAL or any(p == 0.0 for p in probabilities):
        return product
    return _raise_forward_underflow(
        f"the product of the positive probabilities {[float(p) for p in probabilities]}"
    )


def _scaled_likelihood(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Scaled:
    """Return a multiple of the forward cause repertoire that no rounding turns into 0.

    The result has one axis per purview unit.
    """
    tables = cs._unit_tables(Direction.CAUSE)
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    return _scaled_product(
        [sizes[u] for u in purview],
        [tables.scaled_likelihood(u, cs.state[u], purview) for u in mechanism],
    )


def scaled_cause_probability(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...],
) -> tuple[float, int]:
    """Return one entry of the cause repertoire, as a mantissa and a binary exponent.

    It is accurate even when it is too small to be represented as a float.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The previous state of each purview unit.

    Returns
    -------
    tuple of float and int
        The probability is the first number times two to the power of the second.
    """
    mantissa, exponent = _scaled_likelihood(cs, mechanism, purview)
    if not mantissa[purview_state]:
        return 0.0, 0
    likelihood, shift = _rescale((mantissa, exponent))
    entry = float(mantissa[purview_state]) / float(likelihood.sum())
    return entry, int(exponent[purview_state]) - shift


# ---- repertoires ----


@_memoize
def _cause_repertoire(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> _Probabilities:
    """Return the cause repertoire of a mechanism and purview that are not empty.

    Notes
    -----
    The mechanism's state can be possible and yet so improbable, given every state of the
    purview, that its probability is too small for a float. The probabilities are then
    all multiplied by the same power of two before they are normalized, so that the
    repertoire is still correct.
    """
    shape = _shape(cs, purview, "cause repertoire")
    state = _utils.state_of(mechanism, cs.state)
    if cs._unit_tables(Direction.CAUSE).product_is_safe(mechanism, state):
        likelihood = _likelihood(cs, mechanism, state, purview)
    else:
        product = _scaled_likelihood(cs, mechanism, tuple(sorted(purview)))
        likelihood, _ = _rescale(product)
    total = likelihood.sum()
    return (likelihood / total if total else likelihood).reshape(shape)


def _likelihood(
    cs: Any,
    mechanism: tuple[int, ...],
    mechanism_state: tuple[int, ...],
    purview: tuple[int, ...],
) -> _Probabilities:
    """Return the forward cause repertoire, with one axis per purview unit."""
    tables = cs._unit_tables(Direction.CAUSE)
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    purview = tuple(sorted(purview))
    factors = [
        tables.likelihood(unit, state, purview)
        for unit, state in zip(mechanism, mechanism_state, strict=True)
    ]
    # The mechanism's units may not depend on every unit of the purview. The array of
    # ones repeats their probabilities for each state of the others.
    everywhere = np.ones([sizes[u] for u in purview])
    return everywhere * functools.reduce(np.multiply, factors) if factors else everywhere


@_memoize
def _effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    mechanism_state: tuple[int, ...],
    purview: tuple[int, ...],
    direction: Direction,
) -> _Probabilities:
    """Return the effect repertoire over a purview that is not empty."""
    shape = _shape(cs, purview, "effect repertoire")
    tables = cs._unit_tables(direction)
    given = dict(zip(mechanism, mechanism_state, strict=True))
    distributions = [tables.distribution(unit, given) for unit in sorted(purview)]
    return functools.reduce(np.multiply.outer, distributions).reshape(shape)


def cause_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Return the cause repertoire, the probability of each previous purview state.

    The cause repertoire π_c(z | m) is conditional on the mechanism's current state. It
    follows by Bayes' rule from the probability of that state given each purview state
    (:func:`forward_cause_repertoire`), with every purview state equally probable
    beforehand (Albantakis et al. 2023, Eq. 33).
    :meth:`System.cause_repertoire <pyphi.system.System.cause_repertoire>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system, whose current state gives the mechanism's state.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as described at the top of this module. It is uniform
        for an empty mechanism, and ``array([1.0])`` for an empty purview. It is all
        zeros if no purview state can lead to the mechanism's state.

    Raises
    ------
    ValueError
        If the repertoire has more than :data:`MAX_FORWARD_ARRAY_ENTRIES` entries.
    """
    if kwargs:
        raise TypeError(
            f"cause_repertoire got unexpected keyword arguments "
            f"{sorted(kwargs)}; it computes at the system's current state "
            f"and accepts no state overrides"
        )
    if not purview:
        return np.array([1.0])
    if not mechanism:
        shape = _shape(cs, purview, "cause repertoire")
        return _freeze(np.full(shape, 1.0 / math.prod(shape)))
    return _cause_repertoire(cs, mechanism, purview)


def effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    mechanism_state: Any | None = None,
    direction: Direction = Direction.EFFECT,
) -> Any:
    """Return the effect repertoire, the probability of each next purview state.

    The effect repertoire π_e(z | m) is conditional on the mechanism's current state.
    Purview units are independent given that state, so it is the product of one
    distribution per purview unit, with the unit's inputs outside the mechanism averaged
    out (Albantakis et al. 2023, Eq. 29).
    :meth:`System.effect_repertoire <pyphi.system.System.effect_repertoire>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.
    direction : Direction, optional
        Which transition probabilities to use. ``CAUSE`` uses those for causes, in
        which the background units are averaged over instead of held in their current
        states.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as described at the top of this module. It is
        ``array([1.0])`` for an empty purview.

    Raises
    ------
    ValueError
        If ``mechanism_state`` has the wrong length, or the repertoire has more than
        :data:`MAX_FORWARD_ARRAY_ENTRIES` entries.
    """
    if not purview:
        return np.array([1.0])
    state = _state(cs, mechanism, mechanism_state)
    return _effect_repertoire(cs, mechanism, state, purview, direction)


def repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Return the cause or effect repertoire of a mechanism over a purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`cause_repertoire` or ``EFFECT`` for
        :func:`effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.
    **kwargs
        Further arguments for :func:`effect_repertoire`.

    Returns
    -------
    numpy.ndarray
        The repertoire.
    """
    if direction == Direction.CAUSE:
        return cause_repertoire(cs, mechanism, purview, **kwargs)
    if direction == Direction.EFFECT:
        return effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def unconstrained_repertoire(
    cs: Any, direction: Direction, purview: tuple[int, ...]
) -> Any:
    """Return the cause or effect repertoire of an empty mechanism.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The repertoire. See :func:`unconstrained_cause_repertoire` and
        :func:`unconstrained_effect_repertoire`.
    """
    return repertoire(cs, direction, (), purview)


def unconstrained_cause_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    """Return the cause repertoire of an empty mechanism, a uniform distribution.

    Parameters
    ----------
    cs : System
        The system.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`cause_repertoire`.
    """
    return cause_repertoire(cs, (), purview)


def unconstrained_effect_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    """Return the effect repertoire of an empty mechanism.

    It is the product of the purview units' distributions, each averaged over all states
    of the unit's inputs. It is not uniform in general.

    Parameters
    ----------
    cs : System
        The system.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`effect_repertoire`.
    """
    return effect_repertoire(cs, (), purview)


def expand_repertoire(
    cs: Any,
    direction: Direction,
    repertoire_array: Any,
    *,
    new_purview: tuple[int, ...] | None = None,
) -> Any:
    """Return a repertoire extended to a larger purview.

    The repertoire is multiplied by the unconstrained repertoire of the added units, so
    these are independent of the original ones.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``, the kind of repertoire.
    repertoire_array : numpy.ndarray or None
        The repertoire. ``None`` gives ``None``.
    new_purview : tuple of int, optional
        The larger purview. ``None`` uses all units of the system.

    Returns
    -------
    numpy.ndarray or None
        The distribution over ``new_purview``.

    Raises
    ------
    ValueError
        If ``new_purview`` does not contain the original purview, or the substrate has
        more than 63 units.
    """
    if repertoire_array is None:
        return None
    require_axes(cs)
    purview = _dist.purview(repertoire_array)
    if purview is None:
        return None
    expanded_purview = cs.unit_indices if new_purview is None else new_purview
    if not set(purview).issubset(expanded_purview):
        raise ValueError("Expanded purview must contain original purview.")
    non_purview_indices = tuple(sorted(set(expanded_purview) - set(purview)))
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    entries = repertoire_array.size * math.prod(sizes[u] for u in non_purview_indices)
    _validate_array_size(entries, "expanded repertoire", expanded_purview)
    uc = unconstrained_repertoire(cs, direction, non_purview_indices)
    expanded = repertoire_array * uc
    return _dist.normalize(expanded)


def expand_cause_repertoire(
    cs: Any, repertoire_array: Any, *, new_purview: tuple[int, ...] | None = None
) -> Any:
    """Return a cause repertoire extended to a larger purview.

    See :func:`expand_repertoire`.
    """
    return expand_repertoire(
        cs, Direction.CAUSE, repertoire_array, new_purview=new_purview
    )


def expand_effect_repertoire(
    cs: Any, repertoire_array: Any, *, new_purview: tuple[int, ...] | None = None
) -> Any:
    """Return an effect repertoire extended to a larger purview.

    See :func:`expand_repertoire`.
    """
    return expand_repertoire(
        cs, Direction.EFFECT, repertoire_array, new_purview=new_purview
    )


def partitioned_repertoire(
    cs: Any,
    direction: Direction,
    partition: Any,
    *,
    mechanism_measure: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
    **kwargs: Any,
) -> Any:
    """Return the repertoire when a partition cuts the mechanism and purview into parts.

    The units in each part of the purview depend only on the mechanism units in the same
    part, so the result is the product of the parts' own repertoires.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    partition : iterable of Part
        The parts, each with a ``mechanism`` and a ``purview``.
    mechanism_measure : callable
        The measure that the result is for, which determines what is returned.
    **kwargs
        ``state``, the purview state, is required for composite measures.
        ``mechanism_state`` replaces the mechanism's current state.

    Returns
    -------
    float or numpy.ndarray
        For a composite measure, as in IIT 4.0, the product of the parts' forward
        probabilities for the purview state ``state``. For any other measure, the
        distribution over all purview states.

    Raises
    ------
    ValueError
        If a composite measure is given without a ``state``, or any other measure for a
        substrate of more than 63 units.
    FloatingPointError
        If the probability for a composite measure is positive but too small to be
        accurate as a float.
    """
    mechanism_state = kwargs.get("mechanism_state")
    if satisfies_composite_measure(mechanism_measure):
        if "state" not in kwargs:
            raise ValueError(
                f"must provide purview state for repertoire distance "
                f"{mechanism_measure.name}"
            )
        purview_state = kwargs.pop("state")
        prs: list[float] = []
        underflow = False
        for part in partition:
            state = _utils.substate(partition.purview, purview_state, part.purview)
            if mechanism_state is not None:
                kwargs["mechanism_state"] = _utils.substate(
                    partition.mechanism, mechanism_state, part.mechanism
                )
            probability = forward_probability(
                cs,
                direction,
                part.mechanism,
                part.purview,
                purview_state=state,
                **kwargs,
            )
            # A whole part may have underflowed before the product across
            # parts. A zero factor in *any* part still makes the result zero.
            if probability == 0.0:
                if not _forward_possible(
                    cs, direction, part.mechanism, part.purview, state, **kwargs
                ):
                    return 0.0
                underflow = True
            prs.append(probability)
        if underflow:
            _raise_forward_underflow()
        return _probability_product(prs)
    require_axes(cs)
    # An ordinary cause distribution rejects overrides in cause_repertoire.
    if direction != Direction.EFFECT:
        mechanism_state = None
    mechanism = partition.mechanism if mechanism_state is not None else ()
    # The joint can exceed the limit even when every part fits. Check
    # before computing the parts, only on substrates large enough to matter.
    if cs.substrate.num_states > MAX_FORWARD_ARRAY_ENTRIES:
        partition = tuple(partition)
        purview = tuple(sorted({u for part in partition for u in part.purview}))
        sizes = cs.substrate.factored_tpm.alphabet_sizes
        _validate_array_size(
            math.prod(sizes[u] for u in purview), "partitioned repertoire", purview
        )
    repertoires = []
    for part in partition:
        if mechanism_state is not None:
            kwargs["mechanism_state"] = _utils.substate(
                mechanism, mechanism_state, part.mechanism
            )
        repertoires.append(
            repertoire(cs, direction, part.mechanism, part.purview, **kwargs)
        )
    return functools.reduce(np.multiply, repertoires)


# ---- forward repertoires + probabilities ----


def forward_cause_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None = None,
    mechanism_state: tuple[int, ...] | None = None,
) -> Any:
    """Return the probability of a mechanism's state given each previous purview state.

    This is the forward cause repertoire p_c(m | z). It is the product of one probability
    per mechanism unit, with the unit's inputs outside the purview averaged out
    (Albantakis et al. 2023, Eq. 30). Normalized over the purview states, it is the cause
    repertoire.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int, optional
        A single purview state to evaluate. All other entries of the result are then
        ``NaN``.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.

    Returns
    -------
    numpy.ndarray
        The probabilities, laid out as described at the top of this module. In general
        they do not sum to 1. For an empty purview, this is the probability of the
        mechanism's state with all its inputs averaged out.

    Raises
    ------
    ValueError
        If ``mechanism_state`` has the wrong length, or the array would have more than
        :data:`MAX_FORWARD_ARRAY_ENTRIES` entries.
    """
    state = _state(cs, mechanism, mechanism_state)
    if purview_state is None:
        return _forward_cause_repertoire(cs, mechanism, state, purview)
    # NaN-fill so that the entries that were never computed are loud
    # NaNs rather than plausible numbers.
    result = np.full(
        _shape(cs, purview, "forward cause repertoire over purview"), np.nan
    )
    at = dict(zip(purview, map(_state_index, purview_state), strict=True))
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    entries = result.reshape([sizes[u] for u in sorted(at)])
    entries[tuple(at[u] for u in sorted(at))] = forward_cause_probability(
        cs, mechanism, purview, purview_state, state
    )
    return _freeze(result)


@_memoize
def _forward_cause_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    mechanism_state: tuple[int, ...],
    purview: tuple[int, ...],
) -> _Probabilities:
    """Return the forward cause repertoire for every state of the purview."""
    shape = _shape(cs, purview, "forward cause repertoire over purview")
    return _likelihood(cs, mechanism, mechanism_state, purview).reshape(shape)


def forward_effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Return the forward effect repertoire, which is the effect repertoire.

    See :func:`effect_repertoire`.
    """
    return effect_repertoire(cs, mechanism, purview, **kwargs)


def forward_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Any:
    """Return the forward cause or effect repertoire of a mechanism over a purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`forward_cause_repertoire` or ``EFFECT`` for
        :func:`forward_effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int, optional
        For ``CAUSE``, a single purview state to evaluate. It is ignored for
        ``EFFECT``.
    **kwargs
        Further arguments for the function of that direction.

    Returns
    -------
    numpy.ndarray
        The probabilities.
    """
    if direction == Direction.CAUSE:
        return forward_cause_repertoire(cs, mechanism, purview, purview_state, **kwargs)
    if direction == Direction.EFFECT:
        return forward_effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def unconstrained_forward_effect_repertoire(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Any:
    """Return the effect repertoire averaged over all states of the mechanism.

    Every state of the mechanism has equal weight (Albantakis et al. 2023, Eq. 31). It is
    the probability that intrinsic information compares the effect repertoire with. It
    differs from :func:`unconstrained_effect_repertoire` in general, because averaging
    over the mechanism's states together keeps the dependence between purview units that
    share an input.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`effect_repertoire`.

    Raises
    ------
    ValueError
        If the repertoire is too large, or if the purview units have so many inputs in
        common that the average would take too long.

    Notes
    -----
    Each purview unit depends only on its own inputs, so the average is over a product of
    small tables. An input of only one purview unit is averaged over in that unit's
    table. The others are averaged over as the tables are multiplied, one after the other
    (:func:`~pyphi.core._mean_product.mean_product`). There is never a list of all states
    of the mechanism.

    The result is not cached.
    """
    shape = _shape(cs, purview, "unconstrained forward effect repertoire over purview")
    if not purview:
        return _freeze(np.ones(shape))
    tables = cs._unit_tables(Direction.EFFECT).averages(sorted(purview), mechanism)
    return _freeze(mean_product(tables).reshape(shape))


def unconstrained_forward_cause_repertoire(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Any:
    """Return the forward cause probability averaged over all states of the purview.

    Every purview state has equal weight (Albantakis et al. 2023, Eq. 32). It is the
    probability that intrinsic information compares the forward cause repertoire with.
    The result is not cached.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        An array laid out as for :func:`forward_cause_repertoire`, with the same
        average as every entry.
    """
    forward = forward_cause_repertoire(cs, mechanism, purview)
    return _freeze(np.full(forward.shape, forward.mean()))


def unconstrained_forward_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> Any:
    """Return the unconstrained forward cause or effect repertoire.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`unconstrained_forward_cause_repertoire` or ``EFFECT``
        for :func:`unconstrained_forward_effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The probabilities.
    """
    if direction == Direction.CAUSE:
        return unconstrained_forward_cause_repertoire(cs, mechanism, purview)
    if direction == Direction.EFFECT:
        return unconstrained_forward_effect_repertoire(cs, mechanism, purview)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def forward_effect_probability(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    *,
    mechanism_state: Any | None = None,
    direction: Direction = Direction.EFFECT,
) -> float:
    """Return the probability of one next purview state given the mechanism's state.

    This is one entry of :func:`effect_repertoire`, computed without the rest.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The next state of each purview unit.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.
    direction : Direction, optional
        Which transition probabilities to use, as for :func:`effect_repertoire`.

    Returns
    -------
    float
        The probability, which is 1 for an empty purview.
    """
    state = _state(cs, mechanism, mechanism_state)
    given = dict(zip(mechanism, state, strict=True))
    tables = cs._unit_tables(direction)
    probability = 1.0
    for unit, value in zip(purview, purview_state, strict=True):
        probability *= tables.distribution(unit, given).item(_state_index(value))
    return probability


def forward_cause_probability(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    mechanism_state: Any | None = None,
) -> float:
    """Return the probability of the mechanism's state given one previous purview state.

    This is one entry of :func:`forward_cause_repertoire`, computed without the rest.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The previous state of each purview unit.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.

    Returns
    -------
    float
        The probability.
    """
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    return forward_effect_probability(
        cs,
        purview,
        mechanism,
        mechanism_state,
        mechanism_state=purview_state,
        direction=Direction.CAUSE,
    )


def forward_probability(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    **kwargs: Any,
) -> float:
    """Return the forward cause or effect probability for one state of the purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`forward_cause_probability` or ``EFFECT`` for
        :func:`forward_effect_probability`.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The state of each purview unit.
    **kwargs
        Further arguments for the function of that direction.

    Returns
    -------
    float
        The probability.
    """
    if direction == Direction.CAUSE:
        return forward_cause_probability(cs, mechanism, purview, purview_state, **kwargs)
    if direction == Direction.EFFECT:
        return forward_effect_probability(
            cs, mechanism, purview, purview_state, **kwargs
        )
    _validate.direction(direction)
    raise AssertionError("unreachable")


def _forward_possible(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    mechanism_state: Any | None = None,
) -> bool:
    """Return whether a forward probability is positive before any rounding."""
    state = _state(cs, mechanism, mechanism_state)
    given = dict(zip(mechanism, state, strict=True))
    targets = dict(zip(purview, map(_state_index, purview_state), strict=True))
    if direction == Direction.CAUSE:
        given, targets = targets, given
    tables = cs._unit_tables(direction)
    return all(tables.possible(unit, value, given) for unit, value in targets.items())


def _raise_forward_underflow(quantity: str = "the forward probability") -> Never:
    """Raise the error for a positive probability that is too small for a float."""
    raise FloatingPointError(
        f"{quantity} is below the smallest normal float ({_SMALLEST_NORMAL:.3g}). "
        "The true probability is not zero. Computing a likelihood ratio "
        "with this value can lose precision."
    )


def checked_forward_probability(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
) -> float:
    """Return a forward probability, or raise an error if it is too small for a float.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The state of each purview unit.

    Returns
    -------
    float
        The probability. It is 0 only if the state is impossible.

    Raises
    ------
    FloatingPointError
        If the probability is positive but below the smallest normal float.
    """
    probability = forward_probability(cs, direction, mechanism, purview, purview_state)
    if probability >= _SMALLEST_NORMAL:
        return probability
    if probability == 0.0 and not _forward_possible(
        cs, direction, mechanism, purview, purview_state
    ):
        return 0.0
    _raise_forward_underflow()


# ---- info / phi ----


def cause_info(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire_distance: Any,
    **kwargs: Any,
) -> float:
    """Return the cause information of a mechanism over a purview, in IIT 3.0.

    It is the difference between the cause repertoire and the unconstrained one (Oizumi
    et al. 2014, Eq. 1). :meth:`System.cause_info <pyphi.system.System.cause_info>` calls
    this function with the configured measure.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    repertoire_distance : callable
        The measure of the difference. See
        :func:`pyphi.measures.distribution.repertoire_distance`.
    **kwargs
        Further arguments for the measure, such as ``state``.

    Returns
    -------
    float
        The cause information.
    """
    return _repertoire_distance(
        cause_repertoire(cs, mechanism, purview),
        unconstrained_cause_repertoire(cs, purview),
        Direction.CAUSE,
        repertoire_distance,
        **kwargs,
    )


def effect_info(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire_distance: Any,
    **kwargs: Any,
) -> float:
    """Return the effect information of a mechanism over a purview, in IIT 3.0.

    It is the difference between the effect repertoire and the unconstrained one (Oizumi
    et al. 2014, Eq. 2). See :func:`cause_info` for the parameters.
    """
    return _repertoire_distance(
        effect_repertoire(cs, mechanism, purview),
        unconstrained_effect_repertoire(cs, purview),
        Direction.EFFECT,
        repertoire_distance,
        **kwargs,
    )


def cause_effect_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Return the lesser of the cause and effect information, in IIT 3.0.

    See Oizumi et al. (2014), Eq. 3, and :func:`cause_info` for the parameters.
    """
    return min(
        cause_info(cs, mechanism, purview, **kwargs),
        effect_info(cs, mechanism, purview, **kwargs),
    )


def _composite_specification_values(
    direction: Direction,
    selectivity: Any,
    forward: Any,
    unconstrained: Any,
    measure: CompositeMeasure,
) -> Any:
    """Return the value of a composite measure for every purview state.

    If the cause probabilities are too small for a float, their ratios are taken from the
    cause repertoire instead, which keeps them.
    """
    if (
        direction == Direction.CAUSE
        and measure is generalized_intrinsic_difference
        and unconstrained.item(0) < _SMALLEST_NORMAL
    ):
        # With a uniform prior, f(z) / mean(f) = |Ω| π_c(z | m).
        # The normalized cause repertoire retains this ratio even when
        # all the raw likelihoods underflow. Keep the raw arrays on the
        # StateSpecification and pass them unchanged to other measures.
        return measure(selectivity, 1.0 / selectivity.size, selectivity)
    return measure(forward, unconstrained, selectivity)


def intrinsic_specification_from_repertoires(
    direction: Direction,
    purview: tuple[int, ...],
    selectivity_repertoire: Any,
    forward_repertoire: Any,
    unconstrained_repertoire: Any,
    *,
    specification_measure: CompositeMeasure,
) -> Any:
    """Return the specified state of a purview, from repertoires that are already known.

    Parameters
    ----------
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    purview : tuple of int
        The indices of the units.
    selectivity_repertoire : numpy.ndarray
        The cause or effect repertoire.
    forward_repertoire : numpy.ndarray
        The forward repertoire of the same direction.
    unconstrained_repertoire : numpy.ndarray
        The unconstrained forward repertoire of the same direction.
    specification_measure : callable
        The composite measure to maximize.

    Returns
    -------
    StateSpecification
        The specified state, as for :func:`intrinsic_specification`.
    """
    dist = _composite_specification_values(
        direction,
        selectivity_repertoire,
        forward_repertoire,
        unconstrained_repertoire,
        specification_measure,
    )
    assert not isinstance(dist, (int, float)), (
        "Distance measures should return array when state is None"
    )
    return _specification_from_maxima(
        direction,
        purview,
        forward_repertoire,
        unconstrained_repertoire,
        _state_maxima(dist),
    )


class _StateMaxima(NamedTuple):
    """The states of a purview with the largest value, and the next largest value.

    Attributes
    ----------
    shape : tuple of int
        The number of states of each purview unit.
    indices : numpy.ndarray
        The numbers of the tied states, in little-endian order.
    scores : numpy.ndarray
        Their values.
    runner_index : int or None
        The number of the state with the largest value apart from the first tied state.
    runner_information : float or None
        Its value.
    """

    shape: tuple[int, ...]
    indices: np.ndarray
    scores: np.ndarray
    runner_index: int | None
    runner_information: float | None


def _state_maxima(dist: np.ndarray) -> _StateMaxima:
    """Find the states with the largest value, and the next largest value."""
    dist = np.asarray(dist, dtype=float).squeeze()
    flat = dist.ravel(order="F")
    tied_indices = np.flatnonzero(numerics.eq_mask(flat, float(flat.max())))
    winner_index = int(tied_indices[0])
    if flat.size > 1:
        # The highest raw value among non-winner states; ties go to the first
        # occurrence in enumeration order, matching a stable descending sort.
        if winner_index == 0:
            runner_index = 1 + int(flat[1:].argmax())
        elif winner_index == flat.size - 1:
            runner_index = int(flat[:-1].argmax())
        else:
            left_idx = int(flat[:winner_index].argmax())
            right_idx = winner_index + 1 + int(flat[winner_index + 1 :].argmax())
            runner_index = left_idx if flat[left_idx] >= flat[right_idx] else right_idx
        runner_information = float(flat[runner_index])
    else:
        runner_index = runner_information = None
    # Advanced indexing copies just the tied scores. A deferred family
    # must not pin the entire purview distribution or its GID batch.
    return _StateMaxima(
        dist.shape, tied_indices, flat[tied_indices], runner_index, runner_information
    )


def _specification_from_maxima(
    direction: Direction,
    purview: tuple[int, ...],
    forward_repertoire: Any,
    unconstrained_repertoire: Any,
    maxima: _StateMaxima,
) -> StateSpecification:
    """Return the specified state and its ties, from their numbers and values."""

    def flat_state(index: int) -> tuple[int, ...]:
        coords: list[int] = []
        for size in maxima.shape:
            index, coord = divmod(index, size)
            coords.append(coord)
        return tuple(coords)

    tied_states = [
        (flat_state(int(i)), float(value))
        for i, value in zip(maxima.indices, maxima.scores, strict=True)
    ]
    return _build_state_specification(
        direction,
        purview,
        tied_states,
        forward_repertoire,
        unconstrained_repertoire,
        None if maxima.runner_index is None else flat_state(maxima.runner_index),
        maxima.runner_information,
    )


def intrinsic_specification(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    *,
    specification_measure: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
    states: Any | None = None,
) -> Any:
    """Return the purview state that a mechanism specifies.

    This is the state for which the mechanism's state makes the most difference, as
    measured by ``specification_measure`` (Mayner et al. 2026, Eq. 12).
    :meth:`System.intrinsic_specification <pyphi.system.System.intrinsic_specification>`
    calls this function.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple of int
        The indices of the units.
    specification_measure : callable
        The measure to maximize. A composite measure, as in IIT 4.0, compares the
        forward repertoire with the unconstrained forward repertoire. Any other
        measure compares the repertoire with the unconstrained one.
    states : iterable of tuple of int, optional
        The purview states to consider. ``None`` considers all of them.

    Returns
    -------
    StateSpecification
        The specified state and its intrinsic specification. If several states have the
        largest value to within ``config.numerics.precision``, this is the first of them
        in little-endian order, and ``ties`` holds them all.
    """
    full_state_space = states is None

    if satisfies_composite_measure(specification_measure):
        composite = cast(CompositeMeasure, specification_measure)
        selectivity_repertoire = repertoire(cs, direction, mechanism, purview)
        rep = forward_repertoire(cs, direction, mechanism, purview)
        unconstrained_rep = unconstrained_forward_repertoire(
            cs, direction, mechanism, purview
        )
        if full_state_space:
            return intrinsic_specification_from_repertoires(
                direction,
                purview,
                selectivity_repertoire,
                rep,
                unconstrained_rep,
                specification_measure=composite,
            )
        dist = _composite_specification_values(
            direction, selectivity_repertoire, rep, unconstrained_rep, composite
        )
        assert not isinstance(dist, (int, float)), (
            "Distance measures should return array when state is None"
        )
        dist = dist.squeeze()

        def evaluate_state(state: Any) -> float:
            return float(dist[state])
    else:
        measure = cast(StatefulDistributionMeasure, specification_measure)
        rep = repertoire(cs, direction, mechanism, purview)
        unconstrained_rep = unconstrained_repertoire(cs, direction, purview)

        def evaluate_state(state: Any) -> float:
            return _repertoire_distance(
                rep, unconstrained_rep, direction, measure, state=state
            )

    if states is None:
        alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
        purview_k = tuple(alphabet_sizes[i] for i in purview)
        states = list(_utils.all_states(purview_k))
    else:
        # A state indexes one entry. Lists and Boolean letters would
        # otherwise select rows or masks and can also be unhashable.
        states = (tuple(map(_state_index, state)) for state in states)

    state_to_information = {state: evaluate_state(state) for state in states}
    # The raw maximum anchors the tie cluster; membership is tolerance-based,
    # so states whose values differ from the maximum only by float-path noise
    # still join the family. The winner is the first tied state in enumeration
    # order, which keeps the selection independent of that noise.
    max_information = max(state_to_information.values())
    tied_states = [
        (state, information)
        for state, information in state_to_information.items()
        if numerics.eq(information, max_information)
    ]
    winner_state = tied_states[0][0]
    ranked = sorted(state_to_information.items(), key=lambda kv: kv[1], reverse=True)
    runner_up = next(
        ((state, value) for state, value in ranked if state != winner_state),
        None,
    )
    if runner_up is not None:
        runner_up_state = runner_up[0]
        runner_up_information = float(runner_up[1])
    else:
        runner_up_state = runner_up_information = None
    return _build_state_specification(
        direction,
        purview,
        tied_states,
        rep,
        unconstrained_rep,
        runner_up_state,
        runner_up_information,
    )


def _build_state_specification(
    direction: Direction,
    purview: tuple[int, ...],
    tied_states: list[tuple[tuple[int, ...], float]],
    rep: Any,
    unconstrained_rep: Any,
    runner_up_state: tuple[int, ...] | None,
    runner_up_information: float | None,
) -> Any:
    """Return the specified state, linked to all states that are tied with it.

    The runner-up is given for the first tied state. If it is itself one of the tied
    states, the first one is its runner-up.
    """

    def runner_up(state: tuple[int, ...]) -> tuple[Any, float | None]:
        if state == runner_up_state:
            return tied_states[0]
        return runner_up_state, runner_up_information

    # set_ties freezes its input with tuple(). Share one immutable family
    # across all k members instead of copying k references for each member.
    ties = tuple(
        StateSpecification(
            direction=direction,
            purview=purview,
            state=state,
            intrinsic_specification=float(information),
            repertoire=rep,
            unconstrained_repertoire=unconstrained_rep,
            runner_up_state=second_state,
            runner_up_intrinsic_specification=second_information,
        )
        for state, information in tied_states
        for second_state, second_information in [runner_up(state)]
    )
    for tie in ties:
        tie.set_ties(ties)
    return ties[0]


# ---- purview enumeration (kernel) ----


_PURVIEW_CACHE = ContentCache("kernel.potential_purviews")
"""Potential purviews, cached for all systems with the same connectivity and units.

They do not depend on the system's state or transition probabilities.
"""


def potential_purviews(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Any | None = None,
    max_order: int | None = None,
    *,
    purview_indices: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return the candidates for the purview of a mechanism's cause or effect.

    A purview is left out if the connections make φ zero over it
    (:func:`pyphi.connectivity.irreducibility_test`). Without ``purviews``, one with a
    unit that has no connection with the mechanism is left out too. Only connections on
    which the transition probabilities depend count.

    :meth:`System.potential_purviews <pyphi.system.System.potential_purviews>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system. Connections cut by its partition do not count.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple of int
        The indices of the mechanism's units.
    purviews : iterable of tuple of int, optional
        Consider only these purviews. Those with units outside the system are left
        out.
    max_order : int, optional
        Consider only purviews of at most this many units.
    purview_indices : tuple of int, optional
        Consider only purviews of these units.

    Returns
    -------
    tuple of tuple of int
        The purviews, ordered by size and then by unit indices.

    Notes
    -----
    The order matters when several purviews are tied for the largest φ, because the first
    one is reported: the smallest and, among those of equal size, the first by unit
    indices.

    If the option ``config.infrastructure.cache_potential_purviews`` is set, the result
    is cached for all systems with the same connectivity and units, unless ``purviews``
    is given.
    """
    # Apart from an empty mechanism and an explicit list with no valid
    # purview, an empty result always comes from connectivity. The reason
    # attached to a null MICE (``pyphi.formalism._queries._candidate_purviews``)
    # depends on this. Purviews that the transition probabilities rule out
    # are left out later, by ``pyphi.formalism.iit4._dependence``.
    _validate.direction(direction)
    if not mechanism:
        return ()
    if purview_indices is None:
        within = tuple(cs.unit_indices)
    else:
        within = tuple(sorted(set(cs.unit_indices).intersection(purview_indices)))

    cm = cs._effective_cm
    irreducible = _connectivity.irreducibility_test(cm, direction, mechanism)
    if purviews is not None:
        candidates = _utils.explicit_subsets(within, purviews, max_size=max_order)
        return tuple(filter(irreducible, candidates))

    def compute() -> tuple[tuple[int, ...], ...]:
        units = _connectivity.reachable_units(cm, direction, mechanism, within)
        # If φ is zero over all the units, it is zero over every set of them.
        if not irreducible(units):
            return ()
        candidates = _utils.powerset(units, nonempty=True, max_size=max_order)
        return tuple(filter(irreducible, candidates))

    fingerprint = cs._purview_fingerprint
    _PURVIEW_CACHE.observe(cs, fingerprint)
    return _PURVIEW_CACHE.get_or_compute(
        fingerprint,
        (direction, mechanism, max_order, within),
        compute,
        store=config.infrastructure.cache_potential_purviews,
    )


def null_distinction(cs: Any) -> Any:
    """Return the distinction of an empty mechanism, with φ = 0.

    Its cause and effect have empty purviews. In IIT 3.0, it is the point in concept
    space for the unconstrained repertoires.
    :attr:`System.null_distinction <pyphi.system.System.null_distinction>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system.

    Returns
    -------
    Distinction
        The null distinction.
    """
    cause_rep = cause_repertoire(cs, (), ())
    effect_rep = effect_repertoire(cs, (), ())
    cause = MaximallyIrreducibleCause.from_analysis(
        _null_ria(Direction.CAUSE, (), (), cause_rep)
    )
    effect = MaximallyIrreducibleEffect.from_analysis(
        _null_ria(Direction.EFFECT, (), (), effect_rep)
    )
    return Distinction(mechanism=(), cause=cause, effect=effect)


def indices2units(cs: Any, indices: tuple[int, ...]) -> Any:
    """Return the units of a system that have the given indices.

    Parameters
    ----------
    cs : System
        The system.
    indices : tuple of int
        The indices of the units in the substrate.

    Returns
    -------
    tuple of UnitState
        The units with their states, in the same order.

    Raises
    ------
    ValueError
        If an index is not that of a unit of the system.
    """
    if set(indices) - set(cs.unit_indices):
        raise ValueError("`indices` must be a subset of the System's indices.")
    by_index = {unit.index: unit for unit in cs.units}
    return tuple(by_index[n] for n in indices)


# ---- what the searches of IIT 4.0 read ----


def compact_cause_repertoire_bundle(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> tuple[Any, Any, Any]:
    """Return the forward, the cause and the unconstrained forward cause repertoire."""
    return (
        forward_cause_repertoire(cs, mechanism, purview),
        cause_repertoire(cs, mechanism, purview),
        unconstrained_forward_cause_repertoire(cs, mechanism, purview),
    )


compact_repertoire = repertoire
compact_effect_repertoire = effect_repertoire
compact_unconstrained_forward_effect_repertoire = unconstrained_forward_effect_repertoire
_MAX_REPERTOIRE_SUBSTRATE_SIZE = MAX_REPERTOIRE_SUBSTRATE_SIZE
_MAX_FORWARD_ARRAY_ENTRIES = MAX_FORWARD_ARRAY_ENTRIES
_cause_tail = _unit_factors.cause_tail
compact_unit_factors = _unit_factors.compact_unit_factors
compact_directional_unit_factors = _unit_factors.compact_directional_unit_factors
elimination_work_entries = _elimination.elimination_work_entries
contract_log_posteriors = _elimination.contract_log_posteriors
contract_log_sum_exp = _elimination.contract_log_sum_exp
