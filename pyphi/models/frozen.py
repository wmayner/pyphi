# models/frozen.py
"""Base class of results that cannot be changed after they are created.

This keeps the hash, the printed form, and the saved form of a result in
agreement. :class:`Frozen` raises :class:`dataclasses.FrozenInstanceError`, a
subclass of :class:`AttributeError`, when an attribute is assigned or deleted.
Code that must complete a result after creating it, for example to record ties,
uses :func:`set_fields`.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any


def set_fields(obj: object, **fields: Any) -> None:
    """Set attributes of an object even if it is immutable.

    Parameters
    ----------
    obj : object
        The object to change.
    **fields : Any
        The names and new values of the attributes.

    Notes
    -----
    This is for constructors, and for code that completes a result that it has just
    created. Do not change a value that takes part in equality or hashing once
    other code can see the object.
    """
    for name, value in fields.items():
        object.__setattr__(obj, name, value)


class Frozen:
    """Base class of objects whose attributes cannot be assigned or deleted.

    Trying to do so raises :class:`dataclasses.FrozenInstanceError`. A
    :func:`functools.cached_property` still works, and so do copying and pickling.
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
