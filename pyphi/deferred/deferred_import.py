# pyright: strict
# deferred_import.py
"""Optional packages, which are imported when they are first used.

``plotly`` and ``networkx`` in this module can be used like the packages
themselves. They make it possible to import PyPhi without them. If a package is
not installed, using it raises
:class:`~pyphi.exceptions.MissingOptionalDependenciesError`.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from pyphi.exceptions import MissingOptionalDependenciesError


class _DeferredModule:
    """Takes the place of a package until one of its attributes is used.

    ``extra`` is the extra of PyPhi that installs the package.
    """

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
