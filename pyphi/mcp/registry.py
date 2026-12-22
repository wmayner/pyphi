# pyright: strict
"""Bounded stores for the objects the server holds between tool calls.

The server hands out short handles for the substrates it builds and the
results it computes, and keeps the objects in memory so that later calls can
refer to them. A :class:`Registry` bounds that memory: it holds a fixed number
of entries and drops the least recently used one to make room. It also
recognizes identical work, so that a repeated call gets the handle it was
given before, and it remembers where each dropped entry came from, so that a
request for one says how to get it back.
"""

from __future__ import annotations

import itertools
import os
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
    """Return a registry limit, read from an environment variable if set.

    Parameters
    ----------
    variable : str
        The name of the environment variable.
    default : int
        The limit when the variable is unset or empty.

    Returns
    -------
    int
        The limit, at least 1.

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
    """A handle that a registry does not hold.

    The message says whether the handle never existed or was dropped, and in
    the second case how to get the object back. ``str()`` gives the message
    as written; a plain :class:`KeyError` would wrap it in quotation marks.
    """

    def __str__(self) -> str:
        return str(self.args[0])


@dataclass
class Entry:
    """One object in a :class:`Registry`.

    Attributes
    ----------
    value : Any
        The object.
    origin : str
        The tool call that produced it, written as a caller would write it.
    key : Hashable or None
        What identifies the work that produced it, or None when a repeated
        call must not be answered with this entry.
    info : dict
        Whatever else the server keeps about the entry.
    """

    value: Any
    origin: str
    key: Hashable | None = None
    info: dict[str, Any] = field(default_factory=lambda: {})


class Registry:
    """Objects held under short handles, the least recently used dropped first.

    Parameters
    ----------
    prefix : str
        Handles are ``prefix`` followed by a running number, never reused.
    noun : str
        What the registry holds, for messages (``"result"``).
    argument : str
        What the tools call a handle of this registry (``"result_ref"``).
    hint : str
        What to do about a handle that never existed.
    recover : str
        The words that introduce an entry's origin in the message for a
        dropped handle (``"Recompute it with"``).
    limit : int
        The most entries held.
    variable : str
        The environment variable that sets ``limit``, named in the message
        for an evicted handle.

    Notes
    -----
    Use counts as recent: :meth:`entry` and :meth:`find` move an entry to the
    recent end, and :meth:`add` drops entries from the other end.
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

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, handle: object) -> bool:
        return handle in self._entries

    def handles(self) -> list[str]:
        """Return the held handles, most recently used first."""
        return list(reversed(self._entries))

    def items(self) -> list[tuple[str, Entry]]:
        """Return the held entries by handle, most recently used first.

        Listing does not count as use.
        """
        return list(reversed(self._entries.items()))

    def add(
        self,
        value: Any,
        origin: str,
        key: Hashable | None = None,
        pinned: Collection[str] = (),
        **info: Any,
    ) -> str:
        """Hold ``value`` and return its new handle.

        Parameters
        ----------
        value : Any
            The object to hold.
        origin : str
            The tool call that produced it.
        key : Hashable, optional
            What identifies the work, for :meth:`find`.
        pinned : Collection[str], optional
            Handles that must not be dropped to make room.
        **info
            Kept on the entry.

        Returns
        -------
        str
            The handle.

        Notes
        -----
        Entries beyond ``limit`` are dropped, least recently used first. The
        new entry and the pinned ones are never dropped, so the registry can
        exceed its limit by the number of pinned entries.
        """
        handle = f"{self.prefix}{next(self._counter)}"
        self._entries[handle] = Entry(value, origin, key, dict(info))
        if key is not None:
            self._by_key[key] = handle
        excess = len(self._entries) - self.limit
        if excess > 0:
            candidates = [
                held for held in self._entries if held != handle and held not in pinned
            ]
            for held in candidates[:excess]:
                self.drop(held, EVICTED)
        return handle

    def find(self, key: Hashable) -> str | None:
        """Return the handle of the entry added under ``key``, if it is held.

        Finding an entry counts as use.
        """
        handle = self._by_key.get(key)
        if handle is not None:
            self._entries.move_to_end(handle)
        return handle

    def entry(self, handle: Any) -> Entry:
        """Return the entry held under ``handle``, and count it as used.

        Raises
        ------
        UnknownHandle
            If the handle is not held. The message distinguishes a handle
            that was dropped, and says how to get the object back, from one
            that never existed.
        """
        entry = self._entries.get(handle) if isinstance(handle, str) else None
        if entry is None:
            raise UnknownHandle(self._missing(handle))
        self._entries.move_to_end(handle)
        return entry

    def drop(self, handle: str, reason: str = FORGOTTEN) -> bool:
        """Stop holding ``handle``, remembering its origin.

        Returns
        -------
        bool
            Whether the handle was held.
        """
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
        """Empty the registry and restart its numbering."""
        self._entries.clear()
        self._by_key.clear()
        self._dropped.clear()
        self._counter = itertools.count(1)

    def _missing(self, handle: Any) -> str:
        """The message for a handle that is not held."""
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
