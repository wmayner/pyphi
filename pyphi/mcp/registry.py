# pyright: strict
"""Storage for the substrates and results that the server keeps between calls.

The server gives each object a short handle, by which later calls refer to it. A
:class:`Registry` limits the memory that this takes: it holds a fixed number of objects,
and drops the one that was used least recently to make room for a new one. It remembers
which call created each object, so that the error for a dropped handle says how to get
the object back. It also recognizes a repeated call, which gets the same handle again.
"""

from __future__ import annotations

import itertools
import os
import threading
from collections import OrderedDict
from collections.abc import Collection
from collections.abc import Hashable
from dataclasses import dataclass
from dataclasses import field
from typing import Any

#: How many dropped handles a registry remembers the origin of.
MAX_DROPPED_RECORDS = 1024

#: How many handles the error for an unknown handle lists.
RECENT_HANDLES_SHOWN = 5

#: Why an entry left a registry.
EVICTED = "evicted"
FORGOTTEN = "forgotten"


def limit_from_environment(variable: str, default: int) -> int:
    """Return the largest number of objects to hold, from an environment variable.

    Parameters
    ----------
    variable : str
        The name of the environment variable.
    default : int
        The number to return if the variable is not set or is empty.

    Returns
    -------
    int
        The number, at least 1.

    Raises
    ------
    ValueError
        If the variable is set to anything but a positive integer.
    """
    raw = os.environ.get(variable, "").strip()
    if not raw:
        return default
    try:
        limit = int(raw)
    except ValueError:
        limit = 0
    if limit < 1:
        raise ValueError(
            f"{variable} must be a positive integer (the most entries the "
            f"PyPhi MCP server holds), but it is set to {raw!r}"
        )
    return limit


class UnknownHandle(KeyError):
    """Raised for a handle that does not refer to any object that the server holds.

    The message says whether the handle never existed or was dropped, and in the second
    case how to get the object back. Unlike for other :class:`KeyError` exceptions,
    ``str()`` returns the message without quotation marks around it.
    """

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass
class Entry:
    """An object in a :class:`Registry`, with where it came from.

    Attributes
    ----------
    value : Any
        The object.
    origin : str
        The tool call that created it, as text.
    key : Hashable or None
        What identifies that call, so that a repeated one can be recognized. ``None`` if
        a repeated call must create a new object.
    info : dict
        Anything else that the server records about the object.
    """

    value: Any
    origin: str
    key: Hashable | None = None
    info: dict[str, Any] = field(default_factory=lambda: {})


class Registry:
    """A limited number of objects, each stored under a short handle.

    When there are more than the limit, the object that was used least recently is
    dropped. :meth:`entry` and :meth:`find` count as use. Several threads can use a
    registry at the same time.

    Parameters
    ----------
    prefix : str
        The beginning of each handle. A number follows, which is not used again before
        :meth:`reset`.
    noun : str
        What the objects are, for messages, such as ``"result"``.
    argument : str
        What the tools call a handle, for messages, such as ``"result_ref"``.
    hint : str
        What to do about a handle that never existed, for messages.
    recover : str
        The words before the call that created a dropped object, for messages, such as
        ``"Recompute it with"``.
    limit : int
        The largest number of objects to hold.
    variable : str
        The environment variable that sets ``limit``, for messages.
    """

    def __init__(
        self,
        *,
        prefix: str,
        noun: str,
        argument: str,
        hint: str,
        recover: str,
        limit: int,
        variable: str,
    ) -> None:
        self.prefix = prefix
        self.noun = noun
        self.argument = argument
        self.hint = hint
        self.recover = recover
        self.limit = limit
        self.variable = variable
        self._entries: OrderedDict[str, Entry] = OrderedDict()
        self._by_key: dict[Hashable, str] = {}
        self._dropped: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._counter = itertools.count(1)
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, handle: object) -> bool:
        return handle in self._entries

    def handles(self) -> list[str]:
        """Return the handles of all objects, the most recently used first."""
        with self._lock:
            return list(reversed(self._entries))

    def items(self) -> list[tuple[str, Entry]]:
        """Return the handle and entry of each object, the most recently used first.

        This does not count as use.
        """
        with self._lock:
            return list(reversed(self._entries.items()))

    def add(
        self,
        value: Any,
        origin: str,
        key: Hashable | None = None,
        pinned: Collection[str] = (),
        **info: Any,
    ) -> str:
        """Store an object and return its new handle.

        Parameters
        ----------
        value : Any
            The object.
        origin : str
            The tool call that created it, as text.
        key : Hashable, optional
            What identifies the call, for :meth:`find`. By default, a repeated call is
            not recognized.
        pinned : Collection[str], optional
            Handles of objects that must not be dropped to make room.
        **info
            Anything else to record in the :class:`Entry`.

        Returns
        -------
        str
            The handle.

        Notes
        -----
        The new object and the pinned ones are never dropped here, so there can be more
        objects than the limit if many are pinned.
        """
        with self._lock:
            handle = f"{self.prefix}{next(self._counter)}"
            self._entries[handle] = Entry(value, origin, key, dict(info))
            if key is not None:
                self._by_key[key] = handle
            excess = len(self._entries) - self.limit
            if excess > 0:
                candidates = [
                    held
                    for held in self._entries
                    if held != handle and held not in pinned
                ]
                for held in candidates[:excess]:
                    self.drop(held, EVICTED)
            return handle

    def find(self, key: Hashable) -> str | None:
        """Return the handle of the object that was stored with ``key``, or ``None``.

        This counts as use of the object.

        Parameters
        ----------
        key : Hashable
            What identifies the call that created it.
        """
        with self._lock:
            handle = self._by_key.get(key)
            if handle is not None:
                self._entries.move_to_end(handle)
            return handle

    def entry(self, handle: Any) -> Entry:
        """Return the entry for a handle, and count it as used.

        Parameters
        ----------
        handle : str
            The handle.

        Returns
        -------
        Entry
            The object with where it came from.

        Raises
        ------
        UnknownHandle
            If there is no such object. The message says whether it was dropped, and if
            so, how to get it back.
        """
        with self._lock:
            entry = self._entries.get(handle) if isinstance(handle, str) else None
            if entry is None:
                raise UnknownHandle(self._missing(handle))
            self._entries.move_to_end(handle)
            return entry

    def drop(self, handle: str, reason: str = FORGOTTEN) -> bool:
        """Drop an object, and remember how it was created.

        Parameters
        ----------
        handle : str
            The handle of the object.
        reason : str, optional
            Why it is dropped, for the message that a later request for it gets:
            ``"forgotten"``, the default, if this was requested, or ``"evicted"`` if it
            makes room for another.

        Returns
        -------
        bool
            Whether there was such an object.
        """
        with self._lock:
            entry = self._entries.pop(handle, None)
            if entry is None:
                return False
            if entry.key is not None and self._by_key.get(entry.key) == handle:
                del self._by_key[entry.key]
            self._dropped[handle] = (reason, entry.origin)
            while len(self._dropped) > MAX_DROPPED_RECORDS:
                self._dropped.popitem(last=False)
            return True

    def reset(self) -> None:
        """Drop all objects, forget how they were created, and start numbering again."""
        with self._lock:
            self._entries.clear()
            self._by_key.clear()
            self._dropped.clear()
            self._counter = itertools.count(1)

    def _missing(self, handle: Any) -> str:
        """Return the message for a handle that does not refer to any object."""
        record = self._dropped.get(handle) if isinstance(handle, str) else None
        if record is not None:
            reason, origin = record
            if reason == EVICTED:
                why = (
                    f"The {self.noun} {handle} is no longer held: the server "
                    f"keeps the {self.limit} most recently used {self.noun}s "
                    f"(set {self.variable} to change that) and dropped this "
                    "one to make room."
                )
            else:
                why = f"The {self.noun} {handle} was dropped with forget."
            return f"{why} {self.recover} {origin}."
        recent = self.handles()[:RECENT_HANDLES_SHOWN]
        if not recent:
            held = f"No {self.noun}s are held."
        elif len(self._entries) <= RECENT_HANDLES_SHOWN:
            held = f"Held: {', '.join(recent)}."
        else:
            held = (
                f"The most recently used of the {len(self._entries)} held: "
                f"{', '.join(recent)} (list_results shows all)."
            )
        return f"Unknown {self.argument} {handle!r}. {self.hint} {held}"
