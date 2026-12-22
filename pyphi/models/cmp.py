# models/cmp.py
"""Utilities for comparing phi-objects.

Result objects follow one policy for equality, hashing and ordering.

Equality
    Two results are equal when they have the same mathematical content.
    Numeric fields compare within a tolerance (``config.numerics.precision``
    for φ values, :data:`EQUALITY_TOLERANCE` for repertoires). Three things
    never affect equality: node labels, which are names for display; the
    representation in which the content is stored (the order of the rows of
    an edge cut's matrix, or relations held in closed form versus
    enumerated); and provenance (the configuration snapshot, timestamps,
    tie bookkeeping and selection margins).

    The class matters only where it changes what the object is. A view of a
    cause-effect structure (a Φ-fold or an induced substructure) is not
    equal to a complete structure with the same contents, and a cause is
    not equal to an effect. The marker classes of a collection of
    distinctions (resolved or unresolved) record how far the computation
    has progressed and are not part of the collection's value: two
    collections with equal members are equal.

Hashing
    ``a == b`` implies ``hash(a) == hash(b)``. A hash is therefore computed
    only from fields that equality compares exactly (indices, states,
    partitions), never from a field compared within a tolerance, and never
    from the representation.

Ordering
    ``<``, ``<=``, ``>`` and ``>=`` are defined between results of the same
    kind: two instances of one result class, or of classes that share a
    result base class (a system irreducibility analysis and its null
    variant; a cause and an effect). Between results of different kinds the
    comparison is undefined and raises :class:`TypeError`. Ordering compares
    :meth:`Orderable.order_by` values exactly, while equality is tolerant;
    see :class:`Orderable`.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from typing import Any
from typing import ClassVar
from typing import TypeVar

import numpy as np

# Rich comparison (ordering) helpers
# =============================================================================

T = TypeVar("T")


def sametype(func: Callable[[T, T], bool]) -> Callable[[T, object], bool | Any]:
    """Method decorator to return ``NotImplemented`` if the args of the wrapped
    method are of different types.

    When wrapping a rich model comparison method this will delegate (reflect)
    the comparison to the right-hand-side object, or fallback by passing it up
    the inheritance tree.
    """

    @functools.wraps(func)
    def wrapper(self: T, other: object) -> bool | Any:  # pylint: disable=missing-docstring
        if type(other) is not type(self):
            return NotImplemented
        return func(self, other)

    return wrapper


class Orderable:
    """Base mixin for implementing rich object comparisons on phi-objects.

    Both ``__eq__`` and ``order_by`` need to be implemented on the subclass.
    The ``order_by`` method returns a list of attributes which are compared
    to implement the ordering.

    Two objects can be ordered only when they are of the same kind: their
    classes are the same, or descend from the same result class (the first
    class in their ancestry that mixes in :class:`Orderable`). A comparison
    between objects of different kinds returns ``NotImplemented``, so Python
    raises :class:`TypeError`.

    Subclasses can optionally override ``is_orderable_with`` to enforce
    further constraints (for example, ``AcSystemIrreducibilityAnalysis``
    requires both operands to have the same ``direction``).

    Ordering (``<``/``>``) compares ``order_by()`` values exactly, while ``__eq__`` on
    phi-objects is typically tolerance-aware (see :func:`numpy_aware_eq`). Exact ordering
    keeps selection (max/min/sort) deterministic — with genuine ties handled explicitly
    by :mod:`pyphi.resolve_ties` — while tolerant equality absorbs float drift in
    structural comparison. A consequence is that ``<=``/``>=`` (defined as strict
    ordering *or* tolerant equality) can both hold for two objects whose values differ by
    less than the equality tolerance.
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
        """Whether ``other`` is a result of the same kind as ``self``."""
        family = type(self)._ordering_family
        return family is not None and type(other)._ordering_family is family

    def order_by(self) -> Any:
        """Return a list of values to compare for ordering.

        The first value in the list has the greatest priority; if the first
        objects are equal the second object is compared, etc.
        """
        raise NotImplementedError

    def is_orderable_with(self, other: object) -> bool:  # noqa: ARG002
        """Whether ``self`` and ``other`` are mutually orderable.

        Called only for two results of the same kind. Default: any two
        such instances are orderable. Override in subclasses that need
        cross-instance guards.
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

    def __ne__(self, other: object) -> bool:
        return not self == other


class OrderableByPhi(Orderable, ordering_mixin=True):
    """Mixin for implementing rich object comparisons on phi-objects that are
    ordered solely by their phi values.

    Inherits from Orderable.
    """

    phi: float  # Must be provided by subclass

    def order_by(self) -> Any:
        return self.phi


# Equality helpers
# =============================================================================


EQUALITY_TOLERANCE = 1e-13
"""Tolerance for structural equality on IIT quantities. Absorbs op-order
drift in float64 arithmetic on IIT measures while distinguishing real
math regressions. Used by `numpy_aware_eq` (model `__eq__`) and by
golden-fixture comparisons in the test suite. Independent of
`config.numerics.precision`, which governs user-configurable phi
comparison via `numerics.eq`."""


_EXACT_SCALAR_TYPES = frozenset((int, bool, str, bytes, bytearray, type(None)))


def numpy_aware_eq(a: Any, b: Any) -> bool:  # noqa: PLR0911
    """Return whether two objects are equal via recursion, with float
    leaves compared up to ``EQUALITY_TOLERANCE``.

    Arrays compare via :func:`numpy.allclose`; float scalars via
    :func:`math.isclose`; sets and frozensets by set equality; mappings by
    key-set equality with values compared recursively; other ordered
    iterables element-wise; remaining types via ``==``. Shape-mismatched or
    non-numeric arrays compare unequal rather than raising.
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
            return np.allclose(a, b, rtol=EQUALITY_TOLERANCE, atol=EQUALITY_TOLERANCE)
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
