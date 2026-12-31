# pyright: strict
"""The ``save`` and ``load`` methods that PyPhi's objects share."""

from __future__ import annotations

from typing import Any
from typing import Self


class Serializable:
    """Gives a class the methods ``save`` and ``load``.

    They use :func:`pyphi.save` and :func:`pyphi.load`, which describe the file
    formats.
    """

    def save(self, target: Any, *, format: str | None = None) -> None:
        """Save this object to a file.

        Parameters
        ----------
        target : str, os.PathLike, or binary file object
            Where to save it. A file that exists is replaced once the new one is
            complete.
        format : {"json", "msgpack"}, optional
            The format of the file. By default it follows from the name, as in
            :func:`pyphi.save`.
        """
        from pyphi import serialize

        serialize.save(self, target, format=format)

    @classmethod
    def load(cls, target: Any, *, format: str | None = None) -> Self:
        """Load an object of this class from a file.

        Parameters
        ----------
        target : str, os.PathLike, or binary file object
            The file to read.
        format : {"json", "msgpack"}, optional
            The format of the file. By default it follows from the name, as in
            :func:`pyphi.save`.

        Returns
        -------
        Self
            The object.

        Raises
        ------
        TypeError
            If the file holds an object of another type.
        ValueError
            If the file cannot be read. See :func:`pyphi.load`.
        """
        from pyphi import serialize

        obj = serialize.load(target, format=format)
        if not isinstance(obj, cls):
            raise TypeError(
                f"{target!r} contains an object of type {type(obj).__name__}, "
                f"not {cls.__name__}"
            )
        return obj
