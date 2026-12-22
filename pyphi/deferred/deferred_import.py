# pyright: strict
# deferred_import.py
"""Lazy proxies for optional third-party modules."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from pyphi.exceptions import MissingOptionalDependenciesError


class _DeferredModule:
    """Import an optional module on first attribute access."""

    __slots__ = ("_extra", "_module", "_name")

    def __init__(self, name: str, *, extra: str) -> None:
        self._name = name
        self._extra = extra
        self._module: ModuleType | None = None

    def _load(self) -> ModuleType:
        if self._module is None:
            try:
                self._module = importlib.import_module(self._name)
            except ModuleNotFoundError as exc:
                if (exc.name or "").split(".")[0] != self._name:
                    raise
                raise MissingOptionalDependenciesError(
                    MissingOptionalDependenciesError.MSG.format(dependencies=self._extra)
                ) from exc
        return self._module

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._load(), attr)


plotly = _DeferredModule("plotly", extra="visualize")
networkx = _DeferredModule("networkx", extra="visualize")
