# pyright: strict
# data_structures/frozen_map.py
"""A dictionary that cannot be changed."""

import typing

K = typing.TypeVar("K")
V = typing.TypeVar("V")


class FrozenMap(typing.Mapping[K, V]):
    """A mapping that cannot be changed, so it can be used as a dictionary key.

    It is created like a :class:`dict`, and is equal to a dictionary with the same
    items.

    Parameters
    ----------
    *args, **kwargs
        The items, as for :class:`dict`.

    Examples
    --------
    >>> FrozenMap({"a": 1}).replace(b=2)
    FrozenMap({'a': 1, 'b': 2})
    """

    __slots__ = ("_dict", "_hash")

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        # Type ignore needed because dict(*args, **kwargs) can create various key types
        # ``dict(*args, **kwargs)`` is inferred as ``dict[str, Any]``.
        self._dict: dict[K, V] = dict(*args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]
        self._hash: int | None = None

    def __getitem__(self, key: K) -> V:
        return self._dict[key]

    def __contains__(self, key: object) -> bool:
        return key in self._dict

    def __iter__(self) -> typing.Iterator[K]:
        return iter(self._dict)

    def __len__(self) -> int:
        return len(self._dict)

    def __repr__(self) -> str:
        return f"FrozenMap({self._dict!r})"

    def __eq__(self, other: object) -> bool:
        # Comparison against another FrozenMap is one dict comparison; the
        # inherited Mapping equality builds a dict from each operand through
        # __getitem__ first, which a cache lookup pays on every hit. Any other
        # mapping type falls through to that inherited comparison, so equality
        # with a plain dict is unchanged.
        if isinstance(other, FrozenMap):
            return self._dict == other._dict  # pyright: ignore[reportUnknownMemberType]
        return super().__eq__(other)

    # Defining __eq__ in a class body sets __hash__ to None unless __hash__ is
    # defined alongside it, which would make instances unusable as cache keys.
    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._dict.items()))
        return self._hash

    def __reduce__(self) -> tuple[typing.Any, ...]:
        # Without the hash, because strings have another one in another process.
        return type(self), (self._dict,)

    def replace(self, /, **changes: V) -> "FrozenMap[K, V]":
        """Return a copy with some values added or changed.

        Parameters
        ----------
        **changes
            The new values, by key. Only keys that are strings can be given.

        Returns
        -------
        FrozenMap
            The new mapping.
        """
        return self.__class__(self, **changes)
