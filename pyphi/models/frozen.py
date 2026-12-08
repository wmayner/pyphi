# models/frozen.py
"""Immutability for result objects.

A result object is a value: its fields are fixed when it is constructed, so
that its hash, its printed card and its saved form always agree.
:class:`Frozen` makes attribute assignment and deletion on an instance raise
:class:`dataclasses.FrozenInstanceError` (a subclass of
:class:`AttributeError`), which is the error a frozen dataclass raises.

Constructors of a frozen class, and the few places in the library that
complete a result after it is built (a tie family, a lazily computed value),
write with :func:`set_fields`, which names the write as deliberate.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any


def set_fields(obj: object, **fields: Any) -> None:
    """Set attributes on a frozen object, bypassing its assignment guard.

    Parameters
    ----------
    obj : object
        The object to write to.
    **fields : Any
        Attribute names and the values to store.

    Notes
    -----
    For use by the constructor of a frozen class and by code that completes
    a result it has just built. A value that takes part in equality or
    hashing must not be changed once the object is visible to a caller.
    """
    for name, value in fields.items():
        object.__setattr__(obj, name, value)


class Frozen:
    """Mixin for classes whose instances cannot be changed after construction.

    Assigning to or deleting any attribute of an instance raises
    :class:`dataclasses.FrozenInstanceError`. Values computed on first
    access by :func:`functools.cached_property` are unaffected, since they
    are stored without attribute assignment.

    Notes
    -----
    Instances remain picklable and copyable: :meth:`__setstate__` restores
    state without attribute assignment, for classes with and without
    ``__slots__``.
    """

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise FrozenInstanceError(
            f"cannot assign to field {name!r}: {type(self).__name__} is immutable"
        )

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(
            f"cannot delete field {name!r}: {type(self).__name__} is immutable"
        )

    def __setstate__(self, state: Any) -> None:
        # ``object.__reduce_ex__`` gives a dict for a class without slots and
        # a ``(dict or None, slots dict)`` pair for a class with them.
        parts: tuple[Any, ...]
        if isinstance(state, tuple) and len(state) == 2:
            parts = state
        else:
            parts = (state,)
        for part in parts:
            if part:
                set_fields(self, **part)
