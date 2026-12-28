# pyright: strict
"""The kinds of measure that PyPhi's registries accept.

A measure is an ordinary function, and its parameters determine its kind:

- :class:`DistributionMeasure` takes ``(p, q)`` and compares two distributions.
- :class:`StateAwareMeasure` takes ``(p, state)`` and evaluates one distribution at
  one state.
- :class:`StatefulDistributionMeasure` takes ``(p, q, state)`` and compares two
  distributions at one state.
- :class:`CompositeMeasure` takes the forward, partitioned and selectivity
  repertoires, and optionally a state. IIT 4.0 defines φ and intrinsic information
  with these.

Each returns a ``float`` or a :class:`~pyphi.measures.distribution.DistanceResult`.

The ``satisfies_*`` functions tell which kind a function is from the names of its
parameters, and a :class:`MeasureRegistry` checks them when a function is registered.
``isinstance`` cannot tell the kinds apart, because it looks only for attributes such
as ``name`` and not at the parameters.
"""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import runtime_checkable

from numpy.typing import ArrayLike

from pyphi.cache import registry as _cache_registry
from pyphi.cache.policy import (
    _FunctoolsCacheAdapter,  # pyright: ignore[reportPrivateUsage]
)
from pyphi.registry import Registry

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from pyphi.measures.distribution import DistanceResult


@runtime_checkable
class DistributionMeasure(Protocol):
    """A measure of the difference between two distributions ``p`` and ``q``.

    Attributes
    ----------
    name : str
        The name it is registered under.
    asymmetric : bool
        Whether it depends on the order of the two distributions.
    """

    name: str
    asymmetric: bool

    def __call__(self, p: ArrayLike, q: ArrayLike) -> float | DistanceResult: ...


@runtime_checkable
class StateAwareMeasure(Protocol):
    """A measure of one distribution ``p`` at one of its states.

    Attributes
    ----------
    name : str
        The name it is registered under.
    """

    name: str

    def __call__(self, p: ArrayLike, state: object) -> float | DistanceResult: ...


@runtime_checkable
class CompositeMeasure(Protocol):
    """A measure that combines forward, partitioned and selectivity repertoires.

    PyPhi passes the repertoires as the keyword arguments ``forward_repertoire``,
    ``partitioned_forward_repertoire`` and ``selectivity_repertoire``.

    Attributes
    ----------
    name : str
        The name it is registered under.
    applies_intrinsic_information_requirement : bool
        Whether φₛ computed with this measure is limited by the intrinsic
        information of the system's specified state, φₛ = min(φ_c, φ_e, ii(s))
        (Mayner et al. 2026, Eq. 23). This is so for ``INTRINSIC_INFORMATION`` only.
    partition_measure : CompositeMeasure or None
        The measure that scores each partition when this one is selected for the
        system. ``None`` means this measure itself.
    """

    name: str
    applies_intrinsic_information_requirement: bool
    partition_measure: CompositeMeasure | None

    def __call__(
        self,
        forward_repertoire: ArrayLike,
        partitioned_forward_repertoire: ArrayLike,
        selectivity_repertoire: ArrayLike,
        state: Any = None,
    ) -> Any: ...


@runtime_checkable
class StatefulDistributionMeasure(Protocol):
    """A measure of the difference between two distributions at one of their states.

    Attributes
    ----------
    name : str
        The name it is registered under.
    """

    name: str

    def __call__(
        self,
        p: ArrayLike,
        q: ArrayLike,
        state: object,
    ) -> float | DistanceResult: ...


# ---------------------------------------------------------------------------
# Structural classification helpers
# ---------------------------------------------------------------------------


def _required_params(func: Callable[..., object]) -> list[str]:
    """Return the names of a function's parameters that have no default."""
    sig = inspect.signature(func)
    return [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


# The names of the parameters that PyPhi passes to a composite measure.
COMPOSITE_PARAMETERS = (
    "forward_repertoire",
    "partitioned_forward_repertoire",
    "selectivity_repertoire",
)


# These classifiers introspect ``func``'s signature, which is immutable, and
# are called per partition on the hot path with stable registered-measure
# singletons; memoizing by function identity collapses the repeated
# ``inspect.signature`` work to one call per measure.
@functools.cache
def satisfies_distribution_measure(func: Callable[..., object]) -> bool:
    """Return whether a function's only required parameters are ``p`` and ``q``."""
    return _required_params(func) == ["p", "q"]


@functools.cache
def satisfies_state_aware_measure(func: Callable[..., object]) -> bool:
    """Return whether a function's only required parameters are ``p`` and ``state``."""
    return _required_params(func) == ["p", "state"]


@functools.cache
def satisfies_composite_measure(func: Callable[..., object]) -> bool:
    """Return whether a function's required parameters are those of a composite measure.

    They are ``forward_repertoire``, ``partitioned_forward_repertoire`` and
    ``selectivity_repertoire``.
    """
    return _required_params(func) == list(COMPOSITE_PARAMETERS)


@functools.cache
def satisfies_stateful_distribution_measure(func: Callable[..., object]) -> bool:
    """Return whether a function's required parameters are ``p``, ``q`` and ``state``."""
    return _required_params(func) == ["p", "q", "state"]


for _cache_name, _cached_fn in (
    ("measures.satisfies_distribution_measure", satisfies_distribution_measure),
    ("measures.satisfies_state_aware_measure", satisfies_state_aware_measure),
    ("measures.satisfies_composite_measure", satisfies_composite_measure),
    (
        "measures.satisfies_stateful_distribution_measure",
        satisfies_stateful_distribution_measure,
    ),
):
    _cache_registry.register(_FunctoolsCacheAdapter(_cache_name, _cached_fn))


class MeasureRegistry(Registry[Any]):
    """A registry for measures of one kind.

    PyPhi's own are in :mod:`pyphi.measures.distribution` and
    :mod:`pyphi.measures.ces`.

    Parameters
    ----------
    desc : str
        What the measures are, for error messages.
    parameters : sequence of str, optional
        The names of the parameters that every measure of this kind requires. By
        default, functions are registered without a check.

    Examples
    --------
    >>> registry = MeasureRegistry("distances", ("p", "q"))
    >>> @registry.register("MAX_DIFFERENCE")
    ... def max_difference(p, q):
    ...     return max(abs(a - b) for a, b in zip(p, q))
    >>> registry["MAX_DIFFERENCE"]([0.75, 0.25], [0.5, 0.5])
    0.25
    """

    def __init__(self, desc: str, parameters: Sequence[str] | None = None) -> None:
        super().__init__()
        self.desc = desc
        self._parameters = None if parameters is None else list(parameters)

    def register(
        self,
        name: str,
        asymmetric: bool = False,
        applies_intrinsic_information_requirement: bool = False,
        partition_measure: Callable[..., Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register the decorated function as a measure.

        The arguments are stored as attributes of the function.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether the measure depends on the order of the two things it compares.
        applies_intrinsic_information_requirement : bool, optional
            For a composite measure, whether φₛ computed with it is limited by the
            intrinsic information of the system's specified state (Mayner et al.
            2026, Eq. 23).
        partition_measure : callable, optional
            The composite measure that scores each partition when this one is
            selected for the system. ``None`` uses this measure itself.

        Returns
        -------
        callable
            The decorator, which returns the function itself.

        Raises
        ------
        TypeError
            From the decorator, if the function's required parameters are not those
            of this kind of measure.
        """

        def register_func(func: Callable[..., Any]) -> Callable[..., Any]:
            required = _required_params(func)
            if self._parameters not in (None, required):
                raise TypeError(
                    f"Cannot register {func!r} as {name!r}: the required parameters "
                    f"of {self.desc} are {self._parameters}; got {required}."
                )
            measure: Any = func
            measure.name = name
            measure.asymmetric = asymmetric
            measure.applies_intrinsic_information_requirement = (
                applies_intrinsic_information_requirement
            )
            measure.partition_measure = partition_measure
            self.store[name] = func
            return func

        return register_func
