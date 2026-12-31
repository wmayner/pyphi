"""The object behind ``pyphi.config``.

:class:`Config` reads each option from the settings that apply where the code runs.
These are the settings of the innermost open :meth:`~Config.override`, or else those of
the whole process. A change makes new :class:`~pyphi.conf.settings.Settings` and checks
them (see :mod:`pyphi.conf.constraints`) before they replace the earlier ones. So a
change that fails has no effect, and options that have to agree can change together.

The open overrides are in a context variable (:mod:`contextvars`), so they do not affect
other threads.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NoReturn

from pyphi._files import write_text
from pyphi.conf import presets
from pyphi.conf._former_names import advice
from pyphi.conf._former_names import attribute_error
from pyphi.conf._io import as_yaml
from pyphi.conf._io import read_options
from pyphi.conf._option import checked_value
from pyphi.conf.constraints import CHECKED_OPTIONS
from pyphi.conf.constraints import check_settings
from pyphi.conf.settings import OPTIONS
from pyphi.conf.settings import Settings
from pyphi.exceptions import ConfigurationError
from pyphi.exceptions import UnregisteredValueError

_overrides: ContextVar[tuple[tuple[Override, Settings], ...]] = ContextVar(
    "pyphi_overrides", default=()
)
"""The overrides that are open here, the innermost last, each with its settings."""
_process_settings = Settings()
"""The settings where no override is open."""
_lock = RLock()


def _version_advice(settings: Settings, *, in_file: bool) -> str:
    """Return a sentence that says how to select a version of IIT with its preset."""
    names = ("iit3", "iit4_2023", "iit4_2026")
    selected = settings.iit_version
    name = next((n for n in names if presets.canonical(n) == selected), "iit4_2023")
    if in_file:
        # With such a file in the working directory, PyPhi cannot be imported to show
        # the preset.
        preset = getattr(presets, name)
        present = vars(settings)
        missing = {n: value for n, value in preset.items() if value != present[n]}
        return (
            "To select a version of IIT in a configuration file, write out every option "
            f"that its preset sets. For {preset['iit_version']}, these lines are "
            f"missing:\n{as_yaml(missing)}"
        )
    return (
        "To select a version of IIT, apply its preset, which also sets the measures and "
        f"schemes that the version requires: pyphi.config.override(pyphi.{name}) for a "
        f"block of code, pyphi.config.update(pyphi.{name}) from now on, or "
        f"pyphi.analyze(..., formalism={presets.canonical(name)!r}) for one call."
    )


def _changed(
    before: Settings,
    changes: Mapping[str, Any],
    source: Literal["call", "assignment", "file"] = "call",
) -> Settings:
    """Return settings with some options changed, or raise an error if not valid.

    If the options do not agree, the message also says how to change options that have
    to agree, which depends on where the change comes from.
    """
    unknown = [name for name in changes if name not in OPTIONS]
    if unknown:
        raise ConfigurationError(
            "\n".join(
                f"Unknown option {n!r}. {advice(str(n), OPTIONS)}" for n in unknown
            )
        )
    present = vars(before)
    given = {
        name: checked_value(OPTIONS[name], value)
        for name, value in changes.items()
        if value is not present[name]
    }
    changed = {name: value for name, value in given.items() if value != present[name]}
    if not changed:
        return before
    after = replace(before, **changed)
    # The check imports every module that has a registry, so a file that sets other
    # options skips it.
    if not after.validate_config or (
        before.validate_config and CHECKED_OPTIONS.isdisjoint(changed)
    ):
        return after
    try:
        check_settings(after)
    except ConfigurationError as error:
        if after.iit_version != before.iit_version:
            # The options that the version needs were probably not set with it.
            hint = _version_advice(after, in_file=source == "file")
        elif source == "assignment" and not isinstance(error, UnregisteredValueError):
            hint = (
                "Options that must agree cannot change one assignment at a time; pass "
                "them together to pyphi.config.update(...) or "
                "pyphi.config.override(...)."
            )
        else:
            raise
        raise type(error)(f"{error} {hint}") from None
    return after


def _merged(
    settings: Settings | Mapping[str, Any] | None, options: dict[str, Any]
) -> dict[str, Any]:
    """Return the arguments of :meth:`Config.override` as one dictionary."""
    if settings is None:
        return options
    if isinstance(settings, Settings):
        settings = settings.as_dict()
    elif not isinstance(settings, Mapping):
        raise TypeError(
            "Give options by name, as in precision=6, or a preset, such as pyphi.iit3, "
            "or settings from pyphi.config.snapshot() or from a result; got "
            f"{type(settings).__name__}"
        )
    return {**settings, **options}


class Override(contextlib.ContextDecorator):
    """The context manager and decorator that :meth:`Config.override` returns."""

    def __init__(self, changes: Mapping[str, Any]) -> None:
        self._changes = changes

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

    def __enter__(self) -> None:
        overrides = _overrides.get()
        before = overrides[-1][1] if overrides else _process_settings
        _overrides.set((*overrides, (self, _changed(before, self._changes))))

    def __exit__(self, exc_type: type[BaseException] | None, *_: Any) -> Literal[False]:
        overrides = _overrides.get()
        position = next(
            (i for i in reversed(range(len(overrides))) if overrides[i][0] is self), None
        )
        if position is None:
            return False
        # A block that is still open keeps its settings.
        _overrides.set(overrides[:position] + overrides[position + 1 :])
        last = position == len(overrides) - 1
        if not last and (exc_type is None or exc_type is GeneratorExit):
            raise RuntimeError(
                "Two pyphi.config.override blocks ended in a different order than "
                "they started, so code in them may have run with the settings of "
                "the other block. A generator that yields inside such a block can "
                "cause this. End the block before each yield."
            )
        return False


# So that type checkers and editors know the options.
_Options = Settings if TYPE_CHECKING else object


class Config(_Options):
    """PyPhi's settings, available as ``pyphi.config``.

    Each option is an attribute. It can be set in four ways:

    - by assignment, which lasts until the option is set again;
    - several at once, with :meth:`update`;
    - with :meth:`override`, which restores the earlier values at the end of a ``with``
      block;
    - from a file, with :meth:`load_yaml`. A file called ``pyphi_config.yml`` in the
      working directory is loaded when PyPhi is imported.

    To compute with an earlier version of IIT, apply its preset, as in
    ``pyphi.config.override(pyphi.iit4_2023)``.

    A value that an option does not accept raises
    :class:`~pyphi.exceptions.ConfigurationError` and changes nothing.

    See :doc:`/howto/configure` for a guide and :doc:`/reference/configuration` for every
    option.

    Examples
    --------
    >>> import pyphi
    >>> pyphi.config.precision
    13
    >>> with pyphi.config.override(precision=6):
    ...     pyphi.config.precision
    6
    >>> pyphi.config.precision
    13
    """

    __slots__ = ()

    def snapshot(self) -> Settings:
        """Return the current settings, which later changes do not affect.

        Pass them to :meth:`override` to use them again.
        """
        overrides = _overrides.get()
        return overrides[-1][1] if overrides else _process_settings

    def override(
        self, settings: Settings | Mapping[str, Any] | None = None, /, **options: Any
    ) -> Override:
        """Set options for one ``with`` block or for the calls of one function.

        The earlier values are restored when the block ends, also after an error.

        Parameters
        ----------
        settings : mapping or Settings, optional
            A preset, such as ``pyphi.iit3``, the settings that a result was computed
            with, ``sia.config``, or another dictionary of options.
        **options
            Options by name, such as ``precision=6``. They replace those in ``settings``.

        Returns
        -------
        context manager
            It can also be used as a decorator,
            ``@pyphi.config.override(precision=6)``. The options then apply
            during each call of the function.

        Raises
        ------
        ConfigurationError
            When the block starts, if an option does not exist or does not accept its
            value, or if the options do not agree with one another.
        RuntimeError
            When the block ends, if a block that started later is still open.
        TypeError
            If ``settings`` is anything else, or if the override is used to decorate a
            generator function or an ``async`` function, whose code runs after the call
            has returned.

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
        >>> with pyphi.config.override(pyphi.iit4_2023, shortcircuit_partitions=False):
        ...     pyphi.config.iit_version, pyphi.config.shortcircuit_partitions
        ('IIT_4_0_2023', False)
        """
        return Override(_merged(settings, options))

    def update(
        self, settings: Settings | Mapping[str, Any] | None = None, /, **options: Any
    ) -> None:
        """Set several options at once, until they are set again.

        Use this for options that have to agree with one another, as in
        ``pyphi.config.update(pyphi.iit3)``. Inside an :meth:`override`, the changes last
        until it ends. Otherwise they apply to the whole process.

        Parameters
        ----------
        settings, **options
            As for :meth:`override`.

        Raises
        ------
        ConfigurationError
            If an option does not exist or does not accept its value, or if the options
            do not agree with one another. No option is then changed.
        """
        self._change(_merged(settings, options))

    def load_yaml(self, path: str | Path) -> None:
        """Set options from a YAML file.

        The file has a line for each option, for example::

            parallel: true
            precision: 13

        Options that are not in the file keep their values. To select a version of IIT,
        the file has to contain every option that the preset of that version sets.

        Parameters
        ----------
        path : str or Path
            The file. :meth:`to_yaml` writes one with all the options.

        Raises
        ------
        ConfigurationError
            If the file is not in this form, or for the reasons that :meth:`update`
            gives. No option is then changed.
        FileNotFoundError
            If there is no such file.
        """
        try:
            self._change(read_options(path), "file")
        except ConfigurationError as error:
            raise type(error)(f"Config file '{path}': {error}") from None

    def to_yaml(self, path: str | Path) -> None:
        """Write all the options to a YAML file, which :meth:`load_yaml` can read.

        Parameters
        ----------
        path : str or Path
            Where to write. An existing file is replaced.
        """
        write_text(Path(path), f"{self!r}\n")

    def _change(
        self,
        changes: Mapping[str, Any],
        source: Literal["call", "assignment", "file"] = "call",
    ) -> None:
        """Set options in the innermost override, or for the process if none is open."""
        global _process_settings  # noqa: PLW0603

        overrides = _overrides.get()
        if overrides:
            innermost, before = overrides[-1]
            after = _changed(before, changes, source)
            _overrides.set((*overrides[:-1], (innermost, after)))
        else:
            with _lock:
                _process_settings = _changed(_process_settings, changes, source)

    def __setattr__(self, name: str, value: Any) -> None:
        self._change({name: value}, "assignment")

    def __repr__(self) -> str:
        return repr(self.snapshot())

    def __getitem__(self, name: Any) -> NoReturn:
        """Say how to read and set an option, for code from before PyPhi 2.0."""
        if name in OPTIONS:
            hint = f"Write pyphi.config.{name}."
        elif isinstance(name, str):
            hint = advice(name, OPTIONS)
        else:  # dict(pyphi.config), for example, begins with the item 0.
            hint = "pyphi.config.snapshot().as_dict() returns all of them by name."
        raise ConfigurationError(f"Options are not read or set by item. {hint}")

    def __setitem__(self, name: Any, _: Any) -> None:
        self[name]

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            raise attribute_error(self, name, OPTIONS)


def _reader(name: str) -> property:
    """Return the attribute of :class:`Config` that reads an option."""

    def read(_: Config) -> Any:
        # As in `snapshot`, without another call, because options are read often.
        overrides = _overrides.get()
        return getattr(overrides[-1][1] if overrides else _process_settings, name)

    return property(read)


for _name in OPTIONS:
    setattr(Config, _name, _reader(_name))
