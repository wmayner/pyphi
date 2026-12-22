"""Self-owning layered configuration global.

Three frozen dataclass layers (``formalism``, ``infrastructure``, ``numerics``)
form the process defaults and each active override snapshot. Top-level
field writes route through :data:`FIELD_TO_LAYER` and replace the owning
layer (or formalism sub-namespace) via :func:`dataclasses.replace`, so
each layer remains immutable.

Both flat (``config.precision``) and layered
(``config.numerics.precision``, ``config.formalism.iit.mechanism_phi_measure``)
forms work for reads. Writes use the flat form (``config.precision = 6``),
a dotted path (``config["iit.mechanism_phi_measure"] = ...``), or
:meth:`override` for scoped changes; wholesale layer replacement
(``config.numerics = NumericsConfig(precision=6)``) and sub-namespace
replacement (``config.iit = pyphi.iit3["iit"]``) are also supported. The
layer objects themselves are read-only.

Every write runs the cross-field checks of :mod:`pyphi.conf.constraints`
(unless ``validate_config`` is off) and leaves the configuration unchanged
when they fail. :meth:`override` and :meth:`load_yaml` apply all their
values first and check the result once, so options that must agree can
change together. ``install_snapshot``, which parallel
workers call with the parent's already-checked configuration, installs a
snapshot without checking it.

Uppercase access (``config.PRECISION``) is accepted as syntax sugar —
names are case-folded and routed to the appropriate layer.

Field names that collide between the formalism's IIT and AC
sub-namespaces (e.g. ``version``, ``mechanism_partition_scheme``) are
NOT flat-routable; reads and writes against the bare leaf name raise. Use
the qualified path or replace the sub-namespace as a whole.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from contextvars import ContextVar
from contextvars import Token
from dataclasses import asdict
from dataclasses import fields
from dataclasses import is_dataclass
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import RLock
from typing import Any
from typing import Literal

import yaml

from pyphi.conf._field_routing import _COLLIDING_FORMALISM_FIELDS
from pyphi.conf._field_routing import _LAYER_FIELD_NAMES
from pyphi.conf._field_routing import FIELD_TO_LAYER
from pyphi.conf._field_routing import FILE_VERSION_ADVICE
from pyphi.conf._field_routing import ConfigurationError
from pyphi.conf._field_routing import UnregisteredValueError
from pyphi.conf._field_routing import unknown_option_hint
from pyphi.conf._field_routing import version_advice
from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import FormalismConfig
from pyphi.conf.formalism import IITConfig
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.conf.numerics import NumericsConfig
from pyphi.conf.snapshot import ConfigSnapshot

_LAYER_NAMES = ("formalism", "infrastructure", "numerics")
_LAYER_TYPES: dict[str, type] = {
    "formalism": FormalismConfig,
    "infrastructure": InfrastructureConfig,
    "numerics": NumericsConfig,
}
_FORMALISM_SUBNAMESPACES: frozenset[str] = frozenset(
    f.name for f in fields(FormalismConfig)
)
"""Names of the formalism sub-namespaces ('iit', 'actual_causation') —
recognized as dotted-path roots that imply a leading 'formalism.'."""

_SUB_TYPES: dict[str, type] = {
    "iit": IITConfig,
    "actual_causation": ActualCausationConfig,
}
_NUM_LEAF_FIELDS: int = (
    len(_LAYER_FIELD_NAMES[NumericsConfig])
    + len(_LAYER_FIELD_NAMES[IITConfig])
    + len(_LAYER_FIELD_NAMES[ActualCausationConfig])
    + len(_LAYER_FIELD_NAMES[InfrastructureConfig])
)
_DIR_ENTRIES: list[str] = sorted(
    set(FIELD_TO_LAYER.keys())
    | {
        "formalism",
        "infrastructure",
        "numerics",
        "override",
        "snapshot",
        "install_snapshot",
        "load_yaml",
        "to_yaml",
    }
)


def _normalize_config_path(path: str) -> str:
    """Expand a sub-namespace-rooted dotted path to its full layer path.

    ``iit.version`` -> ``formalism.iit.version``;
    ``actual_causation.alpha_measure`` ->
    ``formalism.actual_causation.alpha_measure``. Paths already rooted at a
    top-level layer (or bare leaf names) are returned unchanged.
    """
    head, sep, _rest = path.partition(".")
    if sep and head in _FORMALISM_SUBNAMESPACES:
        return "formalism." + path
    return path


def _rebuild_nested(current: Any, parts: list[str], value: Any, full_path: str) -> Any:
    """Replace a leaf field inside a frozen nested dataclass via path."""
    if not is_dataclass(current) or isinstance(current, type):
        raise ConfigurationError(
            f"Unknown config path: {full_path!r}; "
            f"{full_path.rsplit('.', len(parts))[0]!r} is an option, not a section."
        )
    known = _LAYER_FIELD_NAMES.get(type(current))
    if known is None:
        known = frozenset(f.name for f in fields(current))
    if parts[0] not in known:
        raise ConfigurationError(
            f"Unknown config path: {full_path!r}. {unknown_option_hint(parts[0])}"
        )
    if len(parts) == 1:
        return replace(current, **{parts[0]: value})
    sub = getattr(current, parts[0])
    new_sub = _rebuild_nested(sub, parts[1:], value, full_path)
    return replace(current, **{parts[0]: new_sub})


def _require_section(name: str, value: Any) -> None:
    """Raise ``ConfigurationError`` unless a config-file section ``value`` is a
    mapping of options (or empty)."""
    if value is not None and not isinstance(value, Mapping):
        raise ConfigurationError(
            f"The {name!r} section of a config file must map option names to "
            f"values; got {type(value).__name__} {value!r}."
        )


def _read_via_target(
    cfg: _GlobalConfig, target: tuple[str, str | None], field_name: str
) -> Any:
    """Read ``field_name`` from the (layer[, sub-namespace]) path in ``target``."""
    layer_name, sub_namespace = target
    layer = getattr(cfg, layer_name)
    if sub_namespace is None:
        return getattr(layer, field_name)
    return getattr(getattr(layer, sub_namespace), field_name)


def _write_via_target(
    cfg: _GlobalConfig,
    target: tuple[str, str | None],
    field_name: str,
    value: Any,
) -> None:
    """Replace ``field_name`` on the resolved (layer[, sub-namespace]) immutably."""
    layer_name, sub_namespace = target
    current_layer = getattr(cfg, layer_name)
    if sub_namespace is None:
        new_layer = replace(current_layer, **{field_name: value})
    else:
        current_sub = getattr(current_layer, sub_namespace)
        new_sub = replace(current_sub, **{field_name: value})
        new_layer = replace(current_layer, **{sub_namespace: new_sub})
    cfg._replace_layer(layer_name, new_layer)


def _iter_leaf_paths(dc_instance: Any, prefix: str) -> Iterator[str]:
    """Yield dotted leaf paths under ``prefix`` for a dataclass instance.

    For a nested dataclass field (e.g. ``FormalismConfig.iit``), recurses
    one level into the sub-dataclass. For flat layers (numerics,
    infrastructure), yields one path per field directly.
    """
    for field in fields(dc_instance):
        attr = getattr(dc_instance, field.name)
        if is_dataclass(attr) and not isinstance(attr, type):
            sub_prefix = f"{prefix}.{field.name}"
            for sub_field in fields(attr):
                yield f"{sub_prefix}.{sub_field.name}"
        else:
            yield f"{prefix}.{field.name}"


_FORMALISM = "formalism"
_INFRASTRUCTURE = "infrastructure"
_NUMERICS = "numerics"

_initial_config = ConfigSnapshot(
    FormalismConfig(), InfrastructureConfig(), NumericsConfig()
)
_root_config = _initial_config
_root_lock = RLock()

# Bind a getter for each layer so hot reads only perform a ContextVar lookup.
# A root edit can replace a getter's fallback without disturbing any context.
_formalism_layer = ContextVar("pyphi_formalism", default=_initial_config.formalism)
_infrastructure_layer = ContextVar(
    "pyphi_infrastructure", default=_initial_config.infrastructure
)
_numerics_layer = ContextVar("pyphi_numerics", default=_initial_config.numerics)
_read_formalism: Callable[[], FormalismConfig] = _formalism_layer.get
_read_infrastructure: Callable[[], InfrastructureConfig] = _infrastructure_layer.get
_read_numerics: Callable[[], NumericsConfig] = _numerics_layer.get
_context_layers = {
    _FORMALISM: _formalism_layer,
    _INFRASTRUCTURE: _infrastructure_layer,
    _NUMERICS: _numerics_layer,
}

type _LayerTokens = tuple[
    Token[FormalismConfig], Token[InfrastructureConfig], Token[NumericsConfig]
]
_override_stack: ContextVar[tuple[tuple[_OverrideContext, _LayerTokens], ...]] = (
    ContextVar("pyphi_override_stack", default=())
)


def _set_active(snapshot: ConfigSnapshot) -> _LayerTokens:
    return (
        _formalism_layer.set(snapshot.formalism),
        _infrastructure_layer.set(snapshot.infrastructure),
        _numerics_layer.set(snapshot.numerics),
    )


def _restore_active(tokens: _LayerTokens) -> None:
    _formalism_layer.reset(tokens[0])
    _infrastructure_layer.reset(tokens[1])
    _numerics_layer.reset(tokens[2])


def _publish_root(snapshot: ConfigSnapshot) -> None:
    global _root_config, _read_formalism, _read_infrastructure, _read_numerics  # noqa: PLW0603

    with _root_lock:
        if snapshot.formalism is not _root_config.formalism:
            _read_formalism = (
                _formalism_layer.get
                if snapshot.formalism is _initial_config.formalism
                else partial(_formalism_layer.get, snapshot.formalism)
            )
        if snapshot.infrastructure is not _root_config.infrastructure:
            _read_infrastructure = (
                _infrastructure_layer.get
                if snapshot.infrastructure is _initial_config.infrastructure
                else partial(_infrastructure_layer.get, snapshot.infrastructure)
            )
        if snapshot.numerics is not _root_config.numerics:
            _read_numerics = (
                _numerics_layer.get
                if snapshot.numerics is _initial_config.numerics
                else partial(_numerics_layer.get, snapshot.numerics)
            )
        _root_config = snapshot


class _GlobalConfig:
    """Layered configuration global.

    Field writes replace the owning layer or formalism sub-namespace in the
    active configuration snapshot.
    """

    @property
    def formalism(self) -> FormalismConfig:
        return _read_formalism()

    @property
    def infrastructure(self) -> InfrastructureConfig:
        return _read_infrastructure()

    @property
    def numerics(self) -> NumericsConfig:
        return _read_numerics()

    def snapshot(self) -> ConfigSnapshot:
        formalism = _formalism_layer.get(None)
        if formalism is None:
            return _root_config
        return ConfigSnapshot(
            formalism, _infrastructure_layer.get(), _numerics_layer.get()
        )

    def install_snapshot(self, snapshot: ConfigSnapshot) -> None:
        """Replace the active configuration with an already validated snapshot.

        The replacement applies to the current override, or to the process
        defaults when there is no active override.
        """
        if _formalism_layer.get(None) is None:
            _publish_root(snapshot)
        else:
            _set_active(snapshot)

    def _replace_layer(self, name: str, layer: Any) -> None:
        _context_layers[name].set(layer)

    @contextlib.contextmanager
    def _use_snapshot(self, snapshot: ConfigSnapshot) -> Iterator[None]:
        """Run with an already validated snapshot in the current context."""
        tokens = _set_active(snapshot)
        try:
            yield
        finally:
            _restore_active(tokens)

    @contextlib.contextmanager
    def _edit(self) -> Iterator[ConfigSnapshot]:
        """Publish a complete validated edit to the active configuration."""
        lock = (
            _root_lock
            if _formalism_layer.get(None) is None
            else contextlib.nullcontext()
        )
        with lock:
            before = self.snapshot()
            with self._use_snapshot(before):
                yield before
                updated = self.snapshot()
            self.install_snapshot(updated)

    def override(
        self, _paths: Mapping[str, Any] | ConfigSnapshot | None = None, /, **kwargs: Any
    ) -> _OverrideContext:
        """Scoped override of one or more config fields.

        Returns a :class:`contextlib.ContextDecorator` — usable as
        ``with config.override(...):`` or ``@config.override(...)``.

        Accepts a :class:`~pyphi.conf.snapshot.ConfigSnapshot` (to reproduce
        a saved result's configuration directly), flat layered names
        (``precision=6``), and dotted paths via the positional mapping or
        kwargs (``override({"iit.version": "IIT_3_0"})`` or
        ``override(**{"iit.version": "IIT_3_0"})``). Dotted paths accept the
        sub-namespace shorthand (``iit.version``) or the full path
        (``formalism.iit.version``). Unknown names raise
        :class:`ConfigurationError`.

        Notes
        -----
        Overrides are local to the current execution context. Nested
        overrides inherit the active configuration and restore it on exit.
        Direct assignments outside an override update the process defaults.
        """
        if isinstance(_paths, ConfigSnapshot):
            # A snapshot already owns frozen layers. Apply only the caller's
            # edits, then run the same registry and cross-field checks.
            return _OverrideContext(self, kwargs, base=_paths)
        merged = dict(_paths) if _paths else {}
        merged.update(kwargs)
        return _OverrideContext(self, merged)

    def load_yaml(self, path: str | Path) -> None:
        """Load a nested-format YAML config file.

        Top-level ``infrastructure`` / ``numerics`` leaves are written by
        flat name. ``formalism`` is loaded from its nested ``iit`` and
        ``actual_causation`` sub-sections; each sub-namespace leaf is
        written by its qualified path (``iit.version``) so fields whose bare
        name collides between the two sub-namespaces (e.g. ``version``,
        ``mechanism_partition_scheme``) route to the sub-namespace the YAML
        nests them under.

        An empty file sets no options. A value that an option rejects raises
        :class:`ConfigurationError` naming the file and the option's dotted
        path, and leaves the configuration unchanged.
        """
        from pyphi.conf._io import load_yaml as _load

        def assign(option_path: str, write: Callable[[], None]) -> None:
            try:
                write()
            except ConfigurationError:
                raise
            except (ValueError, TypeError) as exc:
                raise ConfigurationError(
                    f"Config file '{path}' sets {option_path} to an invalid value: {exc}"
                ) from None

        data = _load(path)
        # An empty section (e.g. a bare ``numerics:`` key with nothing
        # nested under it) loads from YAML as ``None``, not ``{}``; treat it
        # as an empty section rather than failing with a bare AttributeError
        # on the ``.items()`` call below.
        data = {section: (fields_dict or {}) for section, fields_dict in data.items()}
        for section, fields_dict in data.items():
            _require_section(section, fields_dict)
        formalism_data = dict(data.pop("formalism", {}))
        for sub_name in ("iit", "actual_causation"):
            _require_section(f"formalism.{sub_name}", formalism_data.get(sub_name))
        with self._edit() as saved:
            for section_name, fields_dict in data.items():
                for field_name, value in fields_dict.items():
                    layer, _ = FIELD_TO_LAYER.get(field_name, (None, None))
                    if layer is None:
                        raise ConfigurationError(
                            f"Unknown config option {field_name!r} under "
                            f"{section_name!r}. {unknown_option_hint(field_name)}"
                        )
                    if layer != section_name:
                        raise ConfigurationError(
                            f"config field {field_name!r} is nested under "
                            f"{section_name!r} but belongs to {layer!r}"
                        )
                    assign(
                        f"{section_name}.{field_name}",
                        partial(self._assign, field_name, value),
                    )
            for sub_name in ("iit", "actual_causation"):
                sub_data = formalism_data.pop(sub_name, {}) or {}
                for field_name, value in sub_data.items():
                    option_path = f"{sub_name}.{field_name}"
                    assign(
                        f"formalism.{option_path}",
                        partial(self._assign_path, option_path, value),
                    )
            if formalism_data:
                raise ConfigurationError(
                    f"unrecognized keys under 'formalism': "
                    f"{sorted(formalism_data)}; expected 'iit' and/or "
                    f"'actual_causation' sub-sections"
                )
            # A file that changes no option leaves a configuration that needs
            # no further check, and checking would import every module that
            # holds a registry (see ``constraints.py``).
            if self.infrastructure.validate_config and self.snapshot() != saved:
                from pyphi.conf.constraints import check_config_constraints

                try:
                    check_config_constraints(self)
                except UnregisteredValueError:
                    raise
                except ConfigurationError as exc:
                    if self.formalism.iit.version == saved.formalism.iit.version:
                        raise
                    raise ConfigurationError(f"{exc} {FILE_VERSION_ADVICE}") from None

    def to_yaml(self, path: str | Path) -> None:
        """Write the current config as nested-format YAML."""
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._as_nested_dict(), f, sort_keys=False)

    def _as_nested_dict(self) -> dict[str, Any]:
        """Return the layered config as a nested dict of plain builtins.

        Immutable containers stored on the frozen layers (tuples,
        ``FrozenMap``) are converted to lists and dicts so the result is
        safe for ``yaml.safe_dump``.
        """
        from pyphi.conf._helpers import plain_builtins

        return plain_builtins(
            {
                "formalism": asdict(self.formalism),
                "infrastructure": asdict(self.infrastructure),
                "numerics": asdict(self.numerics),
            }
        )

    def __getitem__(self, path: str) -> Any:
        """Read a config field by dotted path or by bare leaf name.

        Dotted paths address layered fields:
        ``config["numerics.precision"]``,
        ``config["formalism.iit.mechanism_phi_measure"]``,
        ``config["infrastructure.parallel"]``.

        Bare leaf names route through ``FIELD_TO_LAYER`` to the owning
        layer: ``config["precision"]`` returns ``config.numerics.precision``.
        Sub-namespace-rooted paths (``config["iit.version"]``) are accepted
        as shorthand for the full path (``formalism.iit.version``).
        """
        path = _normalize_config_path(path)
        parts = path.split(".")
        if not parts or not all(parts):
            raise KeyError(f"Invalid config path: {path!r}")

        if len(parts) == 1:
            leaf = parts[0]
            if leaf in FIELD_TO_LAYER:
                return _read_via_target(self, FIELD_TO_LAYER[leaf], leaf)
            raise KeyError(f"Unknown config path: {path!r}")

        obj: Any = self
        for p in parts:
            try:
                obj = getattr(obj, p)
            except AttributeError as exc:
                raise KeyError(f"Unknown config path: {path!r}") from exc
        return obj

    def __setitem__(self, path: str, value: Any) -> None:
        """Write a config field by dotted path.

        ``config["numerics.precision"] = 6``,
        ``config["formalism.iit.mechanism_partition_scheme"] = "JOINT_BIPARTITION"``.
        Sub-namespace-rooted paths (``config["iit.shortcircuit_sia"] = ...``)
        are accepted as shorthand for the full path. The write is checked
        like an attribute write.
        """
        with self._edit() as before:
            self._assign_path(path, value)
            self._check(before)

    def _assign_path(self, path: str, value: Any) -> None:
        """Write a config field by dotted path without the cross-field check."""
        path = _normalize_config_path(path)
        parts = path.split(".")
        if len(parts) < 2 or not all(parts):
            raise ConfigurationError(
                f"Path must address a leaf field on a layer "
                f"(e.g. 'numerics.precision'): {path!r}"
            )
        layer_name = parts[0]
        if path == "formalism.iit" and isinstance(value, IITConfig):
            from pyphi.conf.presets import _keep_strategy

            value = _keep_strategy(value, self.formalism.iit)
        if layer_name not in _LAYER_NAMES:
            raise ConfigurationError(
                f"Unknown top-level layer {layer_name!r}; expected one of "
                f"{_LAYER_NAMES}. {unknown_option_hint(parts[-1])}"
            )
        new_layer = _rebuild_nested(getattr(self, layer_name), parts[1:], value, path)
        self._replace_layer(layer_name, new_layer)

    def _check(self, before: ConfigSnapshot) -> None:
        """Run the cross-field checks after one write; undo it if they fail.

        A constraint violation explains how to change options that must agree.
        """
        if not self.infrastructure.validate_config:
            return
        from pyphi.conf.constraints import check_config_constraints

        try:
            check_config_constraints(self)
        except UnregisteredValueError:
            raise
        except ConfigurationError as exc:
            attempted = self.formalism.iit.version
            if attempted != before.formalism.iit.version:
                advice = version_advice(attempted)
            else:
                advice = (
                    "Options that must agree cannot change one assignment at "
                    "a time; pass them together to one pyphi.config.override(...) "
                    "call."
                )
            raise ConfigurationError(f"{exc} {advice}") from None

    def __iter__(self) -> Iterator[str]:
        """Yield every leaf field as a dotted path in dataclass declaration order.

        Order: numerics fields, formalism fields (iit then actual_causation
        leaves, in declaration order), infrastructure fields.
        """
        yield from _iter_leaf_paths(self.numerics, "numerics")
        yield from _iter_leaf_paths(self.formalism, "formalism")
        yield from _iter_leaf_paths(self.infrastructure, "infrastructure")

    def __contains__(self, path: object) -> bool:
        """Return True if ``path`` resolves to a leaf via ``__getitem__``."""
        if not isinstance(path, str):
            return False
        try:
            self[path]
        except KeyError:
            return False
        return True

    def __len__(self) -> int:
        """Return the number of leaf fields across all layers."""
        return _NUM_LEAF_FIELDS

    def keys(self) -> list[str]:
        """Return a list of dotted leaf paths in declaration order."""
        return list(self)

    def values(self) -> list[Any]:
        """Return a list of leaf values in declaration order."""
        return [self[k] for k in self]

    def items(self) -> list[tuple[str, Any]]:
        """Return a list of ``(path, value)`` pairs in declaration order."""
        return [(k, self[k]) for k in self]

    def get(self, path: str, default: Any = None) -> Any:
        """Return ``self[path]`` or ``default`` if the path doesn't resolve."""
        try:
            return self[path]
        except KeyError:
            return default

    def __repr__(self) -> str:
        return yaml.safe_dump(
            self._as_nested_dict(), sort_keys=False, default_flow_style=False
        ).rstrip()

    def __dir__(self) -> list[str]:
        """Advertise leaf setting names for tab completion.

        ``pyphi.config.<TAB>`` shows leaf settings (``precision``,
        ``parallel``, ``mechanism_phi_measure``, …) directly, so users
        don't have to memorize which setting lives in which layer.
        Also includes the layer objects themselves and the methods.
        """
        return list(_DIR_ENTRIES)

    def __getattribute__(self, name: str) -> Any:
        # Normal attribute syntax uses interned names. The properties also
        # handle names supplied dynamically through getattr().
        if name is _FORMALISM:
            return _read_formalism()
        if name is _INFRASTRUCTURE:
            return _read_infrastructure()
        if name is _NUMERICS:
            return _read_numerics()
        return _read_config_attribute(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        with self._edit() as before:
            self._assign(name, value)
            self._check(before)

    def _assign(self, name: str, value: Any) -> None:
        """Write the option or layer ``name`` without the cross-field check."""
        field_name = name.lower() if name.isupper() else name
        if field_name != name and field_name in FIELD_TO_LAYER:
            _warn_uppercase(name, stacklevel=4)

        # Wholesale layer replacement (e.g. config.numerics = NumericsConfig(...))
        if field_name in _LAYER_NAMES and isinstance(value, _LAYER_TYPES[field_name]):
            self._replace_layer(field_name, value)
            return

        # Wholesale formalism sub-namespace replacement
        if field_name == "iit" and isinstance(value, IITConfig):
            from pyphi.conf.presets import _keep_strategy

            value = _keep_strategy(value, self.formalism.iit)
            new_formalism = replace(self.formalism, iit=value)
            self._replace_layer("formalism", new_formalism)
            return
        if field_name == "actual_causation" and isinstance(value, ActualCausationConfig):
            new_formalism = replace(self.formalism, actual_causation=value)
            self._replace_layer("formalism", new_formalism)
            return

        if field_name == "version":
            raise ConfigurationError(
                "Field 'version' is ambiguous (exists in both formalism.iit and "
                f"formalism.actual_causation). {version_advice(value)}"
            )
        if field_name in _COLLIDING_FORMALISM_FIELDS:
            raise ConfigurationError(
                f"Field {field_name!r} is ambiguous (exists in both "
                "formalism.iit and formalism.actual_causation). Qualify it: "
                f'config["iit.{field_name}"] = ... (or '
                f'"actual_causation.{field_name}"), '
                f'config.override({{"iit.{field_name}": ...}}), or set the '
                "sub-namespace wholesale via config.iit = "
                f"replace(config.formalism.iit, {field_name}=...)."
            )

        if field_name in FIELD_TO_LAYER:
            target = FIELD_TO_LAYER[field_name]
            _write_via_target(self, target, field_name, value)
            return

        if field_name in _LAYER_NAMES:
            expected = _LAYER_TYPES[field_name]
            raise ConfigurationError(
                f"Cannot replace layer {field_name!r} with "
                f"{type(value).__name__}; expected {expected.__name__}."
            )
        raise ConfigurationError(
            f"Unknown config option: {name!r}. {unknown_option_hint(name)}"
        )


def _read_config_attribute(config: _GlobalConfig, name: str) -> Any:
    """Resolve methods and flat fields, with diagnostics for unknown names."""
    try:
        return object.__getattribute__(config, name)
    except AttributeError:
        pass
    if name.isupper():
        field_name = name.lower()
        if field_name in FIELD_TO_LAYER:
            _warn_uppercase(name, stacklevel=4)
            return _read_via_target(config, FIELD_TO_LAYER[field_name], field_name)
    if name in FIELD_TO_LAYER:
        return _read_via_target(config, FIELD_TO_LAYER[name], name)
    if name in _COLLIDING_FORMALISM_FIELDS:
        raise AttributeError(
            f"{name!r} is ambiguous (exists in both formalism.iit and "
            "formalism.actual_causation). Use a qualified form: "
            f"config.formalism.iit.{name}, "
            f'config["iit.{name}"], or '
            f'config["actual_causation.{name}"].'
        )
    message = f"{type(config).__name__!r} object has no attribute {name!r}"
    if not name.startswith("_"):
        message += f". {unknown_option_hint(name)}"
    raise AttributeError(message)


def _warn_uppercase(name: str, stacklevel: int = 3) -> None:
    """Warn that ``name`` is the uppercase spelling PyPhi 1.x used."""
    warnings.warn(
        f"`{name}` is the PyPhi 1.x spelling of this option and will stop "
        f"working in a future release; use `{name.lower()}`.",
        FutureWarning,
        stacklevel=stacklevel,
    )


def _flush_pending(
    cfg: _GlobalConfig,
    pending: dict[tuple[str, str | None], dict[str, Any]],
    pending_subs: dict[str, Any],
) -> None:
    """Apply coalesced per-layer edits with at most one ``replace`` per layer."""
    infra_edits = pending.pop(("infrastructure", None), None)
    if infra_edits:
        cfg._replace_layer("infrastructure", replace(cfg.infrastructure, **infra_edits))
    numerics_edits = pending.pop(("numerics", None), None)
    if numerics_edits:
        cfg._replace_layer("numerics", replace(cfg.numerics, **numerics_edits))
    iit_edits = pending.pop(("formalism", "iit"), None)
    ac_edits = pending.pop(("formalism", "actual_causation"), None)
    if iit_edits or ac_edits or pending_subs:
        formalism = cfg.formalism
        formalism_updates: dict[str, Any] = {}
        if "iit" in pending_subs or iit_edits:
            base_iit = pending_subs.pop("iit", formalism.iit)
            formalism_updates["iit"] = (
                replace(base_iit, **iit_edits) if iit_edits else base_iit
            )
        if "actual_causation" in pending_subs or ac_edits:
            base_ac = pending_subs.pop("actual_causation", formalism.actual_causation)
            formalism_updates["actual_causation"] = (
                replace(base_ac, **ac_edits) if ac_edits else base_ac
            )
        cfg._replace_layer("formalism", replace(formalism, **formalism_updates))


def _apply_override_values(cfg: _GlobalConfig, new_values: Mapping[str, Any]) -> None:
    """Apply ``new_values`` in insertion order, coalescing same-layer edits."""
    pending: dict[tuple[str, str | None], dict[str, Any]] = {}
    pending_subs: dict[str, Any] = {}
    for name, value in new_values.items():
        if "." in name:
            norm = _normalize_config_path(name)
            parts = norm.split(".")
            if (
                len(parts) == 2
                and parts[0] in ("infrastructure", "numerics")
                and parts[1] in _LAYER_FIELD_NAMES[_LAYER_TYPES[parts[0]]]
            ):
                target: tuple[str, str | None] = (parts[0], None)
                leaf = parts[1]
            elif (
                len(parts) == 3
                and parts[0] == "formalism"
                and parts[1] in _FORMALISM_SUBNAMESPACES
                and parts[2] in _LAYER_FIELD_NAMES[_SUB_TYPES[parts[1]]]
            ):
                target = ("formalism", parts[1])
                leaf = parts[2]
            else:
                _flush_pending(cfg, pending, pending_subs)
                cfg._assign_path(name, value)
                continue
        else:
            field_name = name.lower() if name.isupper() else name
            if field_name != name and field_name in FIELD_TO_LAYER:
                _warn_uppercase(name, stacklevel=5)
            if field_name == "iit" and isinstance(value, IITConfig):
                from pyphi.conf.presets import _keep_strategy

                current_iit = pending_subs.get("iit", cfg.formalism.iit)
                iit_edits = pending.pop(("formalism", "iit"), None)
                if iit_edits:
                    current_iit = replace(current_iit, **iit_edits)
                pending_subs["iit"] = _keep_strategy(value, current_iit)
                continue
            if field_name == "actual_causation" and isinstance(
                value, ActualCausationConfig
            ):
                pending.pop(("formalism", "actual_causation"), None)
                pending_subs["actual_causation"] = value
                continue
            if field_name in FIELD_TO_LAYER:
                target = FIELD_TO_LAYER[field_name]
                leaf = field_name
            else:
                _flush_pending(cfg, pending, pending_subs)
                cfg._assign(name, value)
                continue
        bucket = pending.get(target)
        if bucket is not None and leaf in bucket:
            _flush_pending(cfg, pending, pending_subs)
            bucket = None
        if bucket is None:
            pending[target] = {leaf: value}
        else:
            bucket[leaf] = value
    _flush_pending(cfg, pending, pending_subs)


class _OverrideContext(contextlib.ContextDecorator):
    """Scoped override returned by :meth:`_GlobalConfig.override`.

    Nested entries keep their reset tokens in the current execution context.
    """

    def __init__(
        self,
        config: _GlobalConfig,
        kwargs: dict[str, Any],
        *,
        base: ConfigSnapshot | None = None,
    ) -> None:
        self._config = config
        self._new_values = kwargs
        self._base = base

    def __enter__(self) -> _OverrideContext:
        saved = self._config.snapshot()
        tokens = _set_active(self._base if self._base is not None else saved)
        try:
            if self._new_values:
                _apply_override_values(self._config, self._new_values)
            if self._config.infrastructure.validate_config:
                from pyphi.conf.constraints import check_config_constraints

                try:
                    check_config_constraints(self._config)
                except UnregisteredValueError:
                    raise
                except ConfigurationError as exc:
                    # Selecting a version without its preset is the usual cause.
                    attempted = self._config.formalism.iit.version
                    if attempted == saved.formalism.iit.version:
                        raise
                    raise ConfigurationError(
                        f"{exc} {version_advice(attempted)}"
                    ) from None
        except BaseException:
            _restore_active(tokens)
            raise
        _override_stack.set((*_override_stack.get(), (self, tokens)))
        return self

    def __exit__(self, *exc: Any) -> Literal[False]:
        del exc
        stack = _override_stack.get()
        if stack and stack[-1][0] is self:
            _restore_active(stack[-1][1])
            _override_stack.set(stack[:-1])
        return False
