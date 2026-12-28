"""The object behind ``pyphi.config``.

:class:`_GlobalConfig` holds three read-only groups of options, and replaces a
group when one of its options is set. An option that is set by name goes to the
group that contains it (see :mod:`~pyphi.conf._field_routing`).

Each write is checked by :mod:`pyphi.conf.constraints`, and a write that fails
changes nothing. ``override`` and ``load_yaml`` apply all their values before
the check, so that options that have to agree can change together.
``install_snapshot`` does not check.

An assignment changes the values that the whole process uses. An override
changes them only in the current execution context (:mod:`contextvars`), so it
does not affect other threads.

Uppercase names are those of PyPhi 1.x. They work, with a ``FutureWarning``.
"""

from __future__ import annotations

import contextlib
import inspect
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
    """Return the full path of an option, such as ``formalism.iit.version``.

    A path that starts at ``iit`` or ``actual_causation`` gets ``formalism.`` in
    front. Other paths are returned unchanged.
    """
    head, sep, _rest = path.partition(".")
    if sep and head in _FORMALISM_SUBNAMESPACES:
        return "formalism." + path
    return path


def _rebuild_nested(current: Any, parts: list[str], value: Any, full_path: str) -> Any:
    """Return a copy of ``current`` with the option at ``parts`` set to ``value``."""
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
    """Raise ``ConfigurationError`` unless a section of a file is a mapping or empty."""
    if value is not None and not isinstance(value, Mapping):
        raise ConfigurationError(
            f"The {name!r} section of a config file must map option names to "
            f"values; got {type(value).__name__} {value!r}."
        )


def _read_via_target(
    cfg: _GlobalConfig, target: tuple[str, str | None], field_name: str
) -> Any:
    """Return the value of an option, given the group and subgroup that contain it."""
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
    """Set an option, given the group and subgroup that contain it."""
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
    """Yield the path of each option in a group, in the order of definition."""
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
    """PyPhi's settings, available as ``pyphi.config``.

    The options are in three groups: ``formalism`` (what is computed),
    ``infrastructure`` (speed, memory, printed output and checks) and
    ``numerics`` (when two numbers count as equal). An option can be read by its
    name or in its group. It can be set in three ways:

    - by assignment, which lasts until the option is set again;
    - with :meth:`override`, which restores the earlier value at the end of a
      ``with`` block;
    - from a file, with :meth:`load_yaml`. A file called ``pyphi_config.yml`` in
      the working directory is loaded when PyPhi is imported.

    To compute with an earlier version of IIT, apply its preset, as in
    ``pyphi.config.override(**pyphi.iit4_2023)``.

    Two names, ``version`` and ``mechanism_partition_scheme``, are options of
    both IIT and actual causation. They are read and set by path, as in
    ``pyphi.config["iit.mechanism_partition_scheme"]``.

    A value that an option does not accept raises ``ValueError``, usually as a
    :class:`~pyphi.conf.ConfigurationError`, and changes nothing.

    See :doc:`/howto/configure` for a guide and :doc:`/reference/configuration`
    for every option.

    Examples
    --------
    >>> import pyphi
    >>> pyphi.config.precision
    13
    >>> pyphi.config.numerics.precision
    13
    >>> with pyphi.config.override(precision=6):
    ...     pyphi.config.precision
    6
    >>> pyphi.config.precision
    13
    >>> pyphi.config["iit.version"]
    'IIT_4_0_2026'
    """

    @property
    def formalism(self) -> FormalismConfig:
        """What is computed (:class:`~pyphi.conf.FormalismConfig`)."""
        return _read_formalism()

    @property
    def infrastructure(self) -> InfrastructureConfig:
        """How PyPhi runs (:class:`~pyphi.conf.InfrastructureConfig`)."""
        return _read_infrastructure()

    @property
    def numerics(self) -> NumericsConfig:
        """How numbers are compared (:class:`~pyphi.conf.NumericsConfig`)."""
        return _read_numerics()

    def snapshot(self) -> ConfigSnapshot:
        """Return a read-only copy of all the options.

        It is a :class:`~pyphi.conf.ConfigSnapshot`. Pass it to :meth:`override`
        to use the same settings again.
        """
        formalism = _formalism_layer.get(None)
        if formalism is None:
            return _root_config
        return ConfigSnapshot(
            formalism, _infrastructure_layer.get(), _numerics_layer.get()
        )

    def install_snapshot(self, snapshot: ConfigSnapshot) -> None:
        """Replace all the options with those of a snapshot, without checking them.

        PyPhi's parallel workers use it to take over the settings of the main
        process. Use :meth:`override` to apply a snapshot in other code.

        Parameters
        ----------
        snapshot : ConfigSnapshot
            The settings. Inside an :meth:`override` they last until it ends.
            Otherwise they apply to the whole process.
        """
        if _formalism_layer.get(None) is None:
            _publish_root(snapshot)
        else:
            _set_active(snapshot)

    def _replace_layer(self, name: str, layer: Any) -> None:
        _context_layers[name].set(layer)

    @contextlib.contextmanager
    def _use_snapshot(self, snapshot: ConfigSnapshot) -> Iterator[None]:
        """Return a context manager that applies a snapshot without checking it."""
        tokens = _set_active(snapshot)
        try:
            yield
        finally:
            _restore_active(tokens)

    @contextlib.contextmanager
    def _edit(self) -> Iterator[ConfigSnapshot]:
        """Apply the changes made in the block together, or none if there is an error."""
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
        """Set options for one ``with`` block or for the calls of one function.

        The earlier values are restored when the block ends, also after an
        error.

        Parameters
        ----------
        _paths : mapping or ConfigSnapshot, optional
            Options by path, such as
            ``{"iit.mechanism_partition_scheme": "WEDGE_TRIPARTITION"}``, or the
            settings that a result was computed with, ``sia.config``.
        **kwargs
            Options by name, such as ``precision=6``. A preset is given as
            ``**pyphi.iit3``. The options are applied in the order in which they
            are written, so changes to a preset or a snapshot come after it.

        Returns
        -------
        context manager
            It can also be used as a decorator,
            ``@pyphi.config.override(precision=6)``. The options then apply
            during each call of the function.

        Raises
        ------
        ConfigurationError
            When the block starts, if an option does not exist or the options do
            not agree with one another.
        ValueError
            When the block starts, if a value has the wrong type or is out of
            range.
        RuntimeError
            When the block ends, if a block that started later is still open.
        TypeError
            If it is used to decorate a generator function or an ``async``
            function, whose code runs after the call has returned.

        Notes
        -----
        The options also apply to the parallel workers that PyPhi starts in the
        block. They do not apply to a thread that you start yourself, which
        needs an override of its own.

        In a generator, end the block before each ``yield``. If the generator
        yields inside the block, the options also apply to the code that uses
        the generator, until the generator is finished or closed.

        Examples
        --------
        >>> import pyphi
        >>> with pyphi.config.override(precision=6, repr_verbosity=0):
        ...     pyphi.config.precision, pyphi.config.repr_verbosity
        (6, 0)
        >>> with pyphi.config.override(**pyphi.iit4_2023, shortcircuit_sia=False):
        ...     pyphi.config["iit.version"], pyphi.config.shortcircuit_sia
        ('IIT_4_0_2023', False)
        """
        if isinstance(_paths, ConfigSnapshot):
            # A snapshot already owns frozen layers. Apply only the caller's
            # edits, then run the same registry and cross-field checks.
            return _OverrideContext(self, kwargs, base=_paths)
        merged = dict(_paths) if _paths else {}
        merged.update(kwargs)
        return _OverrideContext(self, merged)

    def load_yaml(self, path: str | Path) -> None:
        """Set options from a YAML file.

        The file has the same groups as ``pyphi.config``, for example::

            infrastructure:
              parallel: true
            numerics:
              precision: 13

        Options that are not in the file keep their values. To select a version
        of IIT, the file has to contain every option that the preset of that
        version sets.

        Parameters
        ----------
        path : str or Path
            The file. :meth:`to_yaml` writes one with all the options.

        Raises
        ------
        ConfigurationError
            If the file is not in this form, or if an option in it does not
            exist, has a value that is not accepted, or does not agree with the
            others. No option is then changed.
        FileNotFoundError
            If there is no such file.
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
        """Write all the options to a YAML file, which :meth:`load_yaml` can read.

        Parameters
        ----------
        path : str or Path
            Where to write. An existing file is replaced.
        """
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._as_nested_dict(), f, sort_keys=False)

    def _as_nested_dict(self) -> dict[str, Any]:
        """Return the options as nested dictionaries that ``yaml.safe_dump`` accepts."""
        from pyphi.conf._helpers import plain_builtins

        return plain_builtins(
            {
                "formalism": asdict(self.formalism),
                "infrastructure": asdict(self.infrastructure),
                "numerics": asdict(self.numerics),
            }
        )

    def __getitem__(self, path: str) -> Any:
        """Return the value of an option, given its name or path.

        ``config["precision"]``, ``config["numerics.precision"]``,
        ``config["iit.version"]`` and ``config["formalism.iit.version"]`` all
        work. A name or path that does not exist raises ``KeyError``.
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
        """Set an option, given its path, as in ``config["numerics.precision"] = 6``.

        The path has to include the group. For the two groups in ``formalism``
        it can start at ``iit`` or ``actual_causation``. An assignment that is
        not accepted raises :class:`~pyphi.conf.ConfigurationError` or
        ``ValueError`` and changes nothing.
        """
        with self._edit() as before:
            self._assign_path(path, value)
            self._check(before)

    def _assign_path(self, path: str, value: Any) -> None:
        """Set an option by its path, without checking that the options agree."""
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
        """Check that the options agree after one of them is set.

        If they do not, the error also says how to change options that have to
        agree.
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
        """Yield the path of every option: numerics, formalism, infrastructure."""
        yield from _iter_leaf_paths(self.numerics, "numerics")
        yield from _iter_leaf_paths(self.formalism, "formalism")
        yield from _iter_leaf_paths(self.infrastructure, "infrastructure")

    def __contains__(self, path: object) -> bool:
        """Whether ``config[path]`` returns a value."""
        if not isinstance(path, str):
            return False
        try:
            self[path]
        except KeyError:
            return False
        return True

    def __len__(self) -> int:
        """The number of options."""
        return _NUM_LEAF_FIELDS

    def keys(self) -> list[str]:
        """Return the path of every option, such as ``numerics.precision``."""
        return list(self)

    def values(self) -> list[Any]:
        """Return the value of every option, in the order of :meth:`keys`."""
        return [self[k] for k in self]

    def items(self) -> list[tuple[str, Any]]:
        """Return the path and the value of every option."""
        return [(k, self[k]) for k in self]

    def get(self, path: str, default: Any = None) -> Any:
        """Return the value of an option, or ``default`` if it does not exist."""
        try:
            return self[path]
        except KeyError:
            return default

    def __repr__(self) -> str:
        return yaml.safe_dump(
            self._as_nested_dict(), sort_keys=False, default_flow_style=False
        ).rstrip()

    def __dir__(self) -> list[str]:
        """The names for tab completion: the options, the groups and the methods."""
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
        """Set an option or a group by name, without checking that the options agree."""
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
    """Return a method, or the value of an option, given its name."""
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
    """Apply the collected changes, replacing each group at most once."""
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
    """Apply the options in order, collecting changes to the same group."""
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
    """The context manager and decorator that :meth:`_GlobalConfig.override` returns."""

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

    def __call__(self, func: Callable[..., Any]) -> Callable[..., Any]:
        if (
            inspect.isgeneratorfunction(func)
            or inspect.iscoroutinefunction(func)
            or inspect.isasyncgenfunction(func)
        ):
            name = getattr(func, "__name__", func)
            raise TypeError(
                "pyphi.config.override cannot decorate the generator or async "
                f"function {name!r}, because a call returns before its code runs. "
                "Use a `with` block inside the function, and end it before each "
                "yield."
            )
        return super().__call__(func)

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

    def __exit__(self, exc_type: type[BaseException] | None, *_: Any) -> Literal[False]:
        stack = _override_stack.get()
        position = next(
            (i for i in reversed(range(len(stack))) if stack[i][0] is self), None
        )
        if position is None:
            return False
        tokens = stack[position][1]
        below, above = stack[:position], stack[position + 1 :]
        if not above:
            _restore_active(tokens)
            _override_stack.set(below)
            return False
        # A block that is still open keeps its settings, and restores at its end
        # what was active before this one.
        _override_stack.set((*below, (above[0][0], tokens), *above[1:]))
        if exc_type is None or exc_type is GeneratorExit:
            raise RuntimeError(
                "Two pyphi.config.override blocks ended in a different order than "
                "they started, so code in them may have run with the settings of "
                "the other block. A generator that yields inside such a block can "
                "cause this. End the block before each yield."
            )
        return False
