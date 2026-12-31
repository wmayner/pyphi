# substrate_generator/mechanism_combinations.py
"""Composite units: units that combine several mechanisms.

Each mechanism of a composite unit gives a probability of being ON from the
current state, and a combination rule turns these probabilities into one. (When
given arrays of probabilities across multiple states, each rule returns an array.)
To define a composite unit in :func:`~pyphi.substrate_generator.create_substrate`,
list its mechanisms under ``"composite"`` and name the rule, a key of
:data:`MECHANISM_COMBINATIONS`, under ``"mechanism_combination"``. :func:`composite`
constructs the combined unit function directly.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from pyphi import numerics

from .mechanisms import MECHANISMS
from .mechanisms import look_up
from .utils import _adding_up_to_one
from .utils import _logistic
from .utils import _number_for_one_state
from .utils import _off_and_on


def _combines_probabilities_of_on(rule):
    """Wrap a rule over (OFF, ON) probabilities to accept and return ON probabilities.

    ``rule`` takes an array with two rows (the mechanisms' probabilities of OFF and
    ON) and returns the combined OFF and ON probabilities. The attached
    ``off_and_on`` attribute exposes that two-row interface.
    """
    off_and_on = _adding_up_to_one(rule)

    @_number_for_one_state
    @functools.wraps(rule)
    def combine(probs, **kwargs):
        on = np.asarray(probs, dtype=float)
        return off_and_on(np.stack((1 - on, on)), **kwargs)[1]

    combine.off_and_on = off_and_on  # pyright: ignore[reportAttributeAccessIssue]
    return combine


def _none_and_any(probs):
    """Return the probabilities that no mechanism is ON, and that at least one is."""
    none, any_on = 1.0, 0.0
    for off, on in np.swapaxes(probs, 0, 1):
        any_on = any_on + none * on
        none = none * off
    return none, any_on


@_combines_probabilities_of_on
def selective(probs, **kwargs):
    """Return the probability that is farthest from 0.5.

    When several are equally far, up to ``config.precision``, the first
    listed is returned. The order of the mechanisms therefore matters when two of
    them are equally decisive in opposite directions, such as 1 and 0.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    **kwargs : Any
        Ignored.

    Notes
    -----
    This is the rule for lattice units in Mayner, Juel & Tononi (2024), Eq. 26.
    """
    distances = np.abs(probs[1] - 0.5)
    farthest = distances.max(axis=0)
    first = np.argmax(farthest - distances <= numerics.tolerance(), axis=0)
    selected = np.take_along_axis(probs, np.expand_dims(first, (0, 1)), axis=1)[:, 0]
    return np.where(np.isnan(farthest), np.nan, selected)


@_combines_probabilities_of_on
def average(probs, **kwargs):
    """Return the mean of the mechanisms' probabilities.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    **kwargs : Any
        Ignored.
    """
    return np.mean(probs, axis=1)


@_combines_probabilities_of_on
def maximal(probs, **kwargs):
    """Return the largest of the mechanisms' probabilities.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    **kwargs : Any
        Ignored.
    """
    off, on = probs
    return off.min(axis=0), on.max(axis=0)


@_combines_probabilities_of_on
def first_necessary(probs, *, steepness=5.0, offset=0.5, **kwargs):
    """Return the first probability, raised by the others if it is above 0.5.

    Let ``p₀`` be the first probability and ``a = 1 − Πᵢ (1 − pᵢ)`` over the others,
    the probability that at least one of them is ON if they are independent. When
    ``p₀`` is above 0.5 the result is

    ``p₀ + (1 − p₀) · σ(steepness · (a − offset))``,

    where ``σ`` is the logistic function. Otherwise it is ``p₀``, so the function is
    discontinuous at 0.5.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    steepness : float, optional
        Slope of the logistic function. Default 5.
    offset : float, optional
        Value of ``a`` at which half of the possible increase, ``1 − p₀``, is
        added. Default 0.5.
    **kwargs : Any
        Ignored.
    """
    off, on = probs[:, 0]
    _, any_other = _none_and_any(probs[:, 1:])
    kept, moved = _logistic(steepness * (any_other - offset))
    return np.where(on > 0.5, (off * kept, on + off * moved), (off, on))


@_combines_probabilities_of_on
def integrator(probs, **kwargs):
    """Return the sum of the mechanisms' probabilities, capped at 1.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    **kwargs : Any
        Ignored.
    """
    # The unit is certainly ON if the probabilities add up to 1. If a rounding error
    # keeps them from doing so, a direct calculation would make OFF possible.
    on = np.clip(np.sum(probs[1], axis=0), 0.0, 1.0)
    return 1 - on, on


@_combines_probabilities_of_on
def serial(probs, **kwargs):
    """Return the probability that at least one mechanism is ON, ``1 − Πᵢ (1 − pᵢ)``.

    The mechanisms are treated as independent.

    Parameters
    ----------
    probs : Sequence[float]
        The mechanisms' probabilities of being ON, in the order in which they are
        listed.
    **kwargs : Any
        Ignored.

    Notes
    -----
    This is the rule for configuration detectors in Mayner, Juel & Tononi (2024),
    Eq. 29.
    """
    return _none_and_any(probs)


MECHANISM_COMBINATIONS = {
    "selective": selective,
    "average": average,
    "maximal": maximal,
    "first_necessary": first_necessary,
    "integrator": integrator,
    "serial": serial,
}
"""The combination rules by name."""


@dataclass(frozen=True)
class Composite:
    """The unit function of a unit that combines several mechanisms.

    Constructed by :func:`composite`.

    Attributes
    ----------
    mechanisms : tuple of Callable
        The function of each mechanism, with its inputs and parameters.
    combine : Callable
        The combination rule, with its parameters.
    """

    mechanisms: tuple[Callable[..., Any], ...]
    combine: Callable[..., Any]

    def __call__(self, element, weights, state, **_kwargs):
        """Return the combined probability of being ON (unit-function interface)."""
        return self.combine([f(element, weights, state) for f in self.mechanisms])

    def off_and_on(self, element, weights, state, **_kwargs):
        """Return the combined probabilities of being OFF and ON.

        Every constituent mechanism must be a built-in PyPhi mechanism.
        """
        probs = [_off_and_on(f, element, weights, state) for f in self.mechanisms]
        return _off_and_on(self.combine, np.stack(probs, axis=1))


def _for_each_state(combine):
    """Adapt a single-state combination rule to operate on arrays of probabilities."""

    @_combines_probabilities_of_on
    def combine_arrays(probs, **kwargs):
        on = np.apply_along_axis(
            lambda p: float(combine(p.tolist(), **kwargs)), 0, probs[1]
        )
        return 1 - on, on

    return combine_arrays


def composite(sub_specs, combination="selective", **combination_kwargs):
    """Return a unit function that combines several mechanisms.

    Use this to give a composite unit to
    :func:`~pyphi.substrate_generator.build_substrate`. In
    :func:`~pyphi.substrate_generator.create_substrate`, a ``"composite"``
    specification provides the same behavior.

    Parameters
    ----------
    sub_specs : Iterable[Mapping]
        The mechanisms, each a dict with the keys ``"mechanism"``, a name in
        :data:`~pyphi.substrate_generator.mechanisms.MECHANISMS` or a callable;
        ``"inputs"``, the indices of the units that it reads (optional; by default
        those with a nonzero weight to the unit); and ``"params"``, a dict with its
        parameters (optional).
    combination : str or Callable, optional
        How to combine the probabilities: a name in :data:`MECHANISM_COMBINATIONS`,
        or a callable that takes the list of probabilities and returns one. Default
        ``"selective"``.
    **combination_kwargs : Any
        Parameters of the combination rule, such as ``steepness`` for
        ``"first_necessary"``.

    Returns
    -------
    Composite
        A unit function ``f(element, weights, state, **kwargs)`` that returns the
        combined probability of being ON.

    Raises
    ------
    TypeError
        If a dict has an unknown key, if ``"inputs"`` or a parameter is an iterator, or
        if a parameter is not one that its mechanism or the combination rule takes. The
        names of the parameters of a callable that accepts any keyword are not checked.
    ValueError
        If there are no mechanisms, if the name of a mechanism or combination rule is
        unknown, or if ``input_weights`` does not have one weight for each input.
    """
    # Imported here: the package imports this module.
    from . import _check_spec
    from . import _named_options
    from . import _reject_iterators
    from . import _reject_unknown

    _reject_iterators(
        {"combination": combination, **combination_kwargs}, "the combination's options"
    )
    combine = look_up(combination, MECHANISM_COMBINATIONS, "combination rule")
    options = _named_options(combine, 1)
    if options is not None:
        _reject_unknown(combination_kwargs, options, "the combination's options")
    sub_specs = list(sub_specs)
    if not sub_specs:
        raise ValueError("a composite unit needs at least one mechanism")
    for k, spec in enumerate(sub_specs):
        _check_spec(spec, f"sub-spec {k}")

    if combine not in MECHANISM_COMBINATIONS.values():
        combine = _for_each_state(combine)
    mechanisms = tuple(
        partial(
            look_up(spec["mechanism"], MECHANISMS, "mechanism"),
            inputs=spec.get("inputs"),
            **spec.get("params", {}),
        )
        for spec in sub_specs
    )
    return Composite(mechanisms, partial(combine, **combination_kwargs))
