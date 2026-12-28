# models/cmp.py
"""How results are compared: equality, hashing and order.

All result classes follow the same rules.

Equality
    Two results are equal if they have the same content. Numbers are compared
    within a tolerance: φ at the configured precision, and repertoires within
    :data:`EQUALITY_TOLERANCE`. Labels, settings, provenance, recorded ties
    and margins are not compared. Neither is the form in which the content is
    stored, such as the order of the rows of a cut matrix.

    A part of a cause-effect structure, such as a Φ-fold, is not equal to a
    whole structure with the same content, and a cause is not equal to an
    effect. Resolved and unresolved distinctions with the same members are
    equal.

Hashing
    Equal results have the same hash. It is computed only from content that is
    compared exactly, such as indices, states and partitions.

Order
    ``<``, ``<=``, ``>`` and ``>=`` compare results of the same kind, such as
    two system irreducibility analyses, or a cause and an effect. For other
    results they raise :class:`TypeError`. The order is exact, without a
    tolerance; see :class:`Orderable`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from operator import attrgetter
from typing import Any
from typing import ClassVar
from typing import TypeVar

import numpy as np

from pyphi import numerics

# Rich comparison (ordering) helpers
# =============================================================================

T = TypeVar("T")


def sametype(func: Callable[[T, T], bool]) -> Callable[[T, object], bool | Any]:
    """Make a comparison method return ``NotImplemented`` for another type.

    Python then tries the comparison method of the other object.

    Parameters
    ----------
    func : Callable
        A comparison method, with the arguments ``self`` and ``other``.

    Returns
    -------
    Callable
        The decorated method.
    """

    @functools.wraps(func)
    def wrapper(self: T, other: object) -> bool | Any:  # pylint: disable=missing-docstring
        if type(other) is not type(self):
            return NotImplemented
        return func(self, other)

    return wrapper


class Orderable:
    """Base class of results that can be compared with ``<`` and ``>``.

    A subclass implements :meth:`order_by`, which gives the values to compare, and
    ``__eq__``. Results are of the same kind if their classes are the same or
    inherit from the same result class. Comparing results of different kinds raises
    :class:`TypeError`.

    Notes
    -----
    The order is exact, but equality allows a small difference. Two results that
    differ by less than the tolerance are therefore equal although one of them may
    be less than the other, and both ``<=`` and ``>=`` hold between them. When
    PyPhi chooses a maximum or a minimum itself, :mod:`pyphi.resolve_ties` handles
    such ties.
    """

    # The result class that an instance's kind is named after: the most
    # basal class in the ancestry that mixes in ``Orderable``. ``None`` on
    # the mixins themselves.
    _ordering_family: ClassVar[type | None] = None

    def __init_subclass__(cls, ordering_mixin: bool = False, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if ordering_mixin:
            cls._ordering_family = None
        elif cls._ordering_family is None:
            cls._ordering_family = cls

    def _same_kind(self, other: Orderable) -> bool:
        """Return whether ``other`` is a result of the same kind as this one."""
        family = type(self)._ordering_family
        return family is not None and type(other)._ordering_family is family

    def order_by(self) -> Any:
        """Return the values that comparison operators use.

        Returns
        -------
        Any
            One value, or a list in which each value matters only if all the
            values before it are equal.
        """
        raise NotImplementedError

    def is_orderable_with(self, other: object) -> bool:  # noqa: ARG002
        """Return whether a result of the same kind can be compared with this one.

        Parameters
        ----------
        other : object
            A result of the same kind.

        Returns
        -------
        bool
            True, unless a subclass has a further condition. Results of actual
            causation, for example, must have the same direction.
        """
        return True

    def _check_orderable(self, other: object) -> None:
        if not self.is_orderable_with(other):
            raise TypeError(
                f"Unorderable: {type(self).__name__} instances do not satisfy "
                f"the orderability constraint of this type."
            )

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Orderable) or not self._same_kind(other):
            return NotImplemented
        self._check_orderable(other)
        return self.order_by() < other.order_by()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Orderable) or not self._same_kind(other):
            return NotImplemented
        self._check_orderable(other)
        return self.order_by() < other.order_by() or self == other

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Orderable) or not self._same_kind(other):
            return NotImplemented
        self._check_orderable(other)
        return self.order_by() > other.order_by()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Orderable) or not self._same_kind(other):
            return NotImplemented
        self._check_orderable(other)
        return self.order_by() > other.order_by() or self == other

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError

    __hash__ = None  # pyright: ignore[reportAssignmentType]

    def __ne__(self, other: object) -> bool:
        return not self == other


class OrderableByPhi(Orderable, ordering_mixin=True):
    """Base class of results that are compared by their φ alone."""

    phi: float  # Must be provided by subclass

    def order_by(self) -> Any:
        """Return the value that comparison operators use, which is φ."""
        return self.phi


# Equality helpers
# =============================================================================


EQUALITY_TOLERANCE = 1e-13
"""The largest difference between repertoires that count as equal.

It is both a relative and an absolute tolerance, and allows for the rounding
that depends on the order of floating-point operations. It is separate from
``config.numerics.precision``, at which φ is compared.
"""


_EXACT_SCALAR_TYPES = frozenset((int, bool, str, bytes, bytearray, type(None)))


def numpy_aware_eq(a: Any, b: Any) -> bool:  # noqa: PLR0911
    """Return whether two objects are equal, with a tolerance for floats.

    Parameters
    ----------
    a : Any
        The first object. It can be an array, or contain arrays, floats and other
        containers.
    b : Any
        The second object.

    Returns
    -------
    bool
        True if both have the same structure and equal values. Floats and arrays
        are compared within :data:`EQUALITY_TOLERANCE`, sets without a tolerance,
        and anything else with ``==``. Arrays of different shapes are not equal.
    """
    ta = type(a)
    tb = type(b)
    if ta is float and tb is float:
        return math.isclose(a, b, rel_tol=EQUALITY_TOLERANCE, abs_tol=EQUALITY_TOLERANCE)
    if ta is tb and ta in _EXACT_SCALAR_TYPES:
        return a == b
    if ta is dict and tb is dict:
        if len(a) != len(b) or a.keys() != b.keys():
            return False
        return all(numpy_aware_eq(value, b[key]) for key, value in a.items())
    if (ta is tuple or ta is list) and (tb is tuple or tb is list):
        if len(a) != len(b):
            return False
        return all(numpy_aware_eq(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            if np.shape(a) != np.shape(b):
                return False
            # ``allclose`` is slow, and most arrays that are compared are identical.
            return np.array_equal(a, b) or np.allclose(
                a, b, rtol=EQUALITY_TOLERANCE, atol=EQUALITY_TOLERANCE
            )
        except (ValueError, TypeError):
            return False
    # Sets are unordered, so a positional ``zip`` is meaningless; compare by set
    # equality (which delegates element comparison to the elements' own ``__eq__``).
    if isinstance(a, (set, frozenset)) or isinstance(b, (set, frozenset)):
        return a == b
    # Mappings iterate over keys, so the positional ``zip`` below would compare
    # keys only and ignore values entirely; compare keys by set equality and
    # values recursively.
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        if not (isinstance(a, Mapping) and isinstance(b, Mapping)):
            return False
        if len(a) != len(b) or a.keys() != b.keys():
            return False
        return all(numpy_aware_eq(value, b[key]) for key, value in a.items())
    if (
        (isinstance(a, Iterable) and isinstance(b, Iterable))
        and not isinstance(a, (str, bytes, bytearray))
        and not isinstance(b, (str, bytes, bytearray))
    ):
        # Operands here are sized collections; an unsized iterable raises.
        if len(a) != len(b):  # pyright: ignore[reportArgumentType]
            return False
        return all(numpy_aware_eq(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        a_any: Any = a
        b_any: Any = b
        try:
            return math.isclose(
                float(a_any),
                float(b_any),
                rel_tol=EQUALITY_TOLERANCE,
                abs_tol=EQUALITY_TOLERANCE,
            )
        except (TypeError, ValueError):
            return False
    return a == b


@functools.cache
def _content(cls: type) -> tuple[Callable[[Any], Any], tuple[str, ...]]:
    """Return what is compared between two objects of a data class.

    This is a function that gets the values that must be identical, and the names of
    the fields that are compared within a tolerance.
    """
    compared = [f for f in dataclasses.fields(cls) if f.compare]
    exact = attrgetter(*(f.name for f in compared if f.hash is not False))
    return exact, tuple(f.name for f in compared if f.hash is False)


class EqualByFields:
    """Base class of data classes that are equal when their fields are.

    A subclass is declared with ``@dataclass(eq=False)``. A field that is not part
    of the content, such as a label, is declared with ``compare=False``.

    Numbers and arrays are declared with ``hash=False``. Two equal ones can differ by
    a rounding error, so they are not part of the hash. Numbers are compared at the
    configured precision, and arrays within :data:`EQUALITY_TOLERANCE`.

    The arrays of a copy are read-only.
    """

    def __setstate__(self, state: dict[str, Any]) -> None:
        # NumPy makes writable arrays when it copies or unpickles read-only ones.
        for value in state.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        vars(self).update(state)

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        exact, within_tolerance = _content(type(self))
        if exact(self) != exact(other):
            return False
        for name in within_tolerance:
            a, b = getattr(self, name), getattr(other, name)
            same = numerics.same if isinstance(a, float) else numpy_aware_eq
            if not same(a, b):
                return False
        return True

    def __hash__(self) -> int:
        exact, _ = _content(type(self))
        return hash(exact(self))
