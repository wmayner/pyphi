# pyright: strict
# registry.py
"""Lookup tables from names to functions and objects.

PyPhi's configuration refers to measures, partition schemes, and formalisms by
name. Each kind has a registry, a read-only mapping whose ``register`` method adds
an entry. ``list(registry)`` gives the available names.
"""

from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping


class _Registry[T](Mapping[str, T]):
    """A mapping from names to registered objects."""

    desc = ""

    def __init__(self) -> None:
        self.store: dict[str, T] = {}

    def all(self) -> list[str]:
        """Return the registered names, in the order in which they were registered."""
        return list(self)

    def __contains__(self, name: object) -> bool:
        # Measure resolution probes several registries. Only a failed
        # lookup needs to format the full list of available names.
        return name in self.store

    def __iter__(self) -> Iterator[str]:
        return iter(self.store)

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, name: str) -> T:
        try:
            return self.store[name]
        except KeyError as err:
            raise KeyError(
                f'"{name}" not found. Try using one of the installed '
                f"{self.desc} {self.all()} or register your own."
            ) from err


class Registry[T](_Registry[Callable[..., T]]):
    """A mapping from names to functions, such as measures or partition schemes.

    Examples
    --------
    >>> registry = Registry()
    >>> @registry.register("DOUBLE")
    ... def double(x):
    ...     return 2 * x
    >>> registry["DOUBLE"](3)
    6
    >>> list(registry)
    ['DOUBLE']
    """

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Register the decorated function under a name.

        Parameters
        ----------
        name : str
            The name. A function already registered under it is replaced.

        Returns
        -------
        callable
            The decorator, which returns the function itself.
        """

        def register_func(func: Callable[..., T]) -> Callable[..., T]:
            self.store[name] = func
            return func

        return register_func


class InstanceRegistry[T](_Registry[T]):
    """A mapping from names to objects, such as formalisms.

    A subclass can check each object when it is registered, as
    :class:`pyphi.formalism.base.FormalismRegistry` does.
    """

    def register(self, name: str, instance: T) -> T:
        """Register an object under a name.

        Parameters
        ----------
        name : str
            The name. An object already registered under it is replaced.
        instance : object
            The object.

        Returns
        -------
        object
            The same object.
        """
        self.store[name] = instance
        return instance
