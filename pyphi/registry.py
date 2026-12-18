# pyright: strict
# registry.py
"""Registries for named functions and instances."""

from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping


class _Registry[T](Mapping[str, T]):
    """Shared name lookup for measures, partition schemes and formalisms."""

    desc = ""

    def __init__(self) -> None:
        self.store: dict[str, T] = {}

    def all(self) -> list[str]:
        """Return a list of all registered names."""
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
    """Registry for functions returning ``T``, such as partition generators."""

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Return a decorator that registers a function under ``name``.

        Parameters
        ----------
        name : str
            The name to register the function under.
        """

        def register_func(func: Callable[..., T]) -> Callable[..., T]:
            self.store[name] = func
            return func

        return register_func


class InstanceRegistry[T](_Registry[T]):
    """Registry for instances of ``T``.

    Subclasses can validate each instance against a protocol when it is
    registered. See :class:`pyphi.formalism.base.FormalismRegistry`.
    """

    def register(self, name: str, instance: T) -> T:
        """Register ``instance`` under ``name`` and return it."""
        self.store[name] = instance
        return instance
