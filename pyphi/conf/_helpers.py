"""Functions for arguments that take the place of an option."""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

import numpy as np
import yaml


def plain_builtins(value: Any) -> Any:
    """Return ``value`` with its mappings as dicts and its sequences as lists.

    ``yaml.safe_dump`` accepts the result. Other values are returned unchanged.
    """
    if isinstance(value, Mapping):
        return {key: plain_builtins(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_builtins(v) for v in value]
    return value


def yaml_repr(self: Any) -> str:
    """Return a group of options as YAML, which is how ``pyphi.config`` is printed."""
    return yaml.safe_dump(
        plain_builtins(asdict(self)), sort_keys=False, default_flow_style=False
    ).rstrip()


def read_only[T: type](cls: T) -> T:
    """Make an assignment to a frozen group of options explain how to set the option.

    It then raises :class:`~pyphi.conf.ConfigurationError` in place of
    ``dataclasses.FrozenInstanceError``. ``cls`` is the dataclass of the group.
    """

    def __setattr__(self: Any, name: str, value: Any) -> None:
        from pyphi.conf._field_routing import layer_write_error

        raise layer_write_error(self, name, value)

    # Replaces the class's ``__setattr__`` so that every write raises.
    cls.__setattr__ = __setattr__  # pyright: ignore[reportAttributeAccessIssue]
    return cls


def fallback(*args: Any) -> Any:
    """Return the first argument that is not ``None``, or ``None`` if every one is.

    It is used for arguments whose default is an option, as in
    ``fallback(precision, config.numerics.precision)``.

    Examples
    --------
    >>> from pyphi.conf import fallback
    >>> fallback(None, 6)
    6
    >>> fallback(3, 6)
    3
    """
    for arg in args:
        if arg is not None:
            return arg
    return None


PARALLEL_KWARGS = [
    "reduce_func",
    "reduce_kwargs",
    "parallel",
    "ordered",
    "total",
    "chunksize",
    "sequential_threshold",
    "shortcircuit_func",
    "shortcircuit_callback",
    "shortcircuit_callback_args",
    "progress",
    "desc",
    "map_kwargs",
    "size_func",
    "backend",
]
_PARALLEL_KWARGS_SET = frozenset(PARALLEL_KWARGS)


def parallel_kwargs(
    option_kwargs: Mapping[str, Any], **user_kwargs: Any
) -> dict[str, Any]:
    """Return the arguments of :func:`~pyphi.parallel.map_reduce` for one level.

    They come from the option for that level and from the arguments of the
    current call.

    Parameters
    ----------
    option_kwargs : mapping
        The value of the option, such as
        ``config.infrastructure.parallel_purview_evaluation``. Its ``parallel``
        and ``progress`` are replaced by ``False`` if ``config.parallel`` or
        ``config.progress_bars`` is off.
    **user_kwargs
        The arguments of the call, which take the place of those values.
        ``parallel`` and ``progress`` are left out if they are ``None``, and
        names that :func:`~pyphi.parallel.map_reduce` does not have are ignored.

    Returns
    -------
    dict[str, object]
        The arguments.

    Raises
    ------
    TypeError
        If ``parallel`` or ``progress`` is not a bool or ``None``.
    """
    from pyphi.conf import config

    if user_kwargs:
        if user_kwargs.get("parallel") is not None:
            user_kwargs["parallel"] = check_parallel_flag(user_kwargs["parallel"])
        if user_kwargs.get("progress") is not None:
            user_kwargs["progress"] = check_progress_flag(user_kwargs["progress"])
    kwargs = dict(option_kwargs)
    infra = config.infrastructure
    if not infra.progress_bars:
        kwargs["progress"] = False
    if not infra.parallel:
        kwargs["parallel"] = False
    if user_kwargs:
        kwargs.update(
            {
                k: v
                for k, v in user_kwargs.items()
                if k in _PARALLEL_KWARGS_SET
                and not (v is None and k in {"parallel", "progress"})
            }
        )
    return kwargs


# Level names mapped to the per-level parallelization options. A single
# analysis pays off at the analysis levels; relations and mechanism partitions
# are excluded because parallelizing them was measured not to pay (see
# docs/howto/parallel.md).
PARALLEL_LEVELS = {
    "partitions": "parallel_partition_evaluation",
    "purviews": "parallel_purview_evaluation",
    "distinctions": "parallel_distinction_evaluation",
    "complexes": "parallel_complex_evaluation",
    "mechanism_partitions": "parallel_mechanism_partition_evaluation",
    "relations": "parallel_relation_evaluation",
    "macro_systems": "parallel_macro_system_evaluation",
}
ANALYSIS_PARALLEL_LEVELS = ("partitions", "purviews", "distinctions")
DEFAULT_PARALLEL_LEVELS = (
    "partitions",
    "purviews",
    "distinctions",
    "complexes",
    "macro_systems",
)

ON_UNREACHABLE_MODES = ("skip", "raise")


def check_on_unreachable(value: Any, *, allow_none: bool = False) -> str | None:
    """Return an ``on_unreachable`` argument, or raise an error if it is not valid.

    Parameters
    ----------
    value : str or None
        ``"skip"`` or ``"raise"``, or ``None`` if ``allow_none`` is ``True``.
    allow_none : bool, optional
        Whether ``None`` is accepted, for functions such as :func:`pyphi.sweep`
        whose default depends on their other arguments.

    Raises
    ------
    ValueError
        If ``value`` is anything else.
    """
    if value is None and allow_none:
        return None
    if isinstance(value, str) and value in ON_UNREACHABLE_MODES:
        return value
    expected = (
        f"one of {ON_UNREACHABLE_MODES} or None"
        if allow_none
        else f"one of {ON_UNREACHABLE_MODES}"
    )
    raise ValueError(f"on_unreachable must be {expected}; got {value!r}")


def _check_flag(name: str, value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"{name} must be True, False or None, not {value!r}.")


def check_parallel_flag(parallel: Any) -> bool | None:
    """Return a ``parallel`` argument as a bool, or ``None`` if it is ``None``.

    Raises
    ------
    TypeError
        If ``parallel`` is anything but a bool, from Python or NumPy, or
        ``None``.
    """
    return _check_flag("parallel", parallel)


def check_progress_flag(progress: Any) -> bool | None:
    """Return a ``progress`` argument as a bool, or ``None`` if it is ``None``.

    Raises
    ------
    TypeError
        If ``progress`` is anything but a bool, from Python or NumPy, or
        ``None``.
    """
    return _check_flag("progress", progress)


def parallel_overrides(
    parallel: bool | list[str] | tuple[str, ...] | None,
    *,
    default_levels: tuple[str, ...] = ANALYSIS_PARALLEL_LEVELS,
) -> dict[str, Any]:
    """Return the options that a ``parallel`` argument of an analysis stands for.

    Parameters
    ----------
    parallel : bool, list or tuple of str, or None
        ``None`` changes nothing. ``False`` runs every level sequentially.
        ``True`` runs the levels in ``default_levels`` in parallel, and a list
        runs the levels that it names, which are keys of ``PARALLEL_LEVELS``.
        The other levels then run sequentially.
    default_levels : tuple of str, optional
        The levels for ``parallel=True``. By default, the partitions of a
        system, the purviews of a mechanism and the mechanisms of a system.

    Returns
    -------
    dict[str, object]
        Options for ``pyphi.config.override``.

    Raises
    ------
    TypeError
        If ``parallel`` is none of these, for example a string.
    ValueError
        If a level is not in ``PARALLEL_LEVELS``.
    """
    from pyphi.conf import config

    if isinstance(parallel, (list, tuple)):
        enabled = tuple(parallel)
    else:
        parallel = check_parallel_flag(parallel)
        if parallel is None:
            return {}
        if parallel is False:
            return {"parallel": False}
        enabled = default_levels
    unknown = [name for name in enabled if name not in PARALLEL_LEVELS]
    if unknown:
        raise ValueError(
            f"Unknown parallel level(s) {', '.join(map(repr, unknown))}. "
            f"Available levels: {', '.join(PARALLEL_LEVELS)}."
        )
    overrides: dict[str, Any] = {"parallel": True}
    for name, option in PARALLEL_LEVELS.items():
        overrides[option] = {
            **dict(getattr(config.infrastructure, option)),
            "parallel": name in enabled,
        }
    return overrides


# Names that PyPhi 1.x and the 2.0 release candidates used for the units of the
# candidate system, which every entry point now calls ``subset``.
_OLD_SUBSET_NAMES = frozenset({"indices", "nodes", "node_indices", "unit_indices"})


def reject_unknown_kwargs(
    caller: str,
    kwargs: Mapping[str, Any],
    allowed: Iterable[str] = PARALLEL_KWARGS,
) -> None:
    """Raise ``TypeError`` if a keyword argument is not one that a function accepts.

    A function whose ``**kwargs`` go to code that ignores unknown names calls
    this first, so that a misspelt argument raises an error. The message
    suggests a similar name.

    Parameters
    ----------
    caller : str
        The name of the function to show in the message, such as
        ``"Substrate.sia"``.
    kwargs : mapping
        The keyword arguments that it was given.
    allowed : iterable of str, optional
        The names that it accepts. By default, the arguments of
        :func:`~pyphi.parallel.map_reduce`.

    Raises
    ------
    TypeError
        If ``kwargs`` has a name that is not in ``allowed``.
    """
    if not kwargs:
        return
    allowed_set = (
        _PARALLEL_KWARGS_SET
        if allowed is PARALLEL_KWARGS
        else allowed
        if isinstance(allowed, (set, frozenset))
        else frozenset(allowed)
    )
    for name in kwargs:
        if name in allowed_set:
            continue
        message = f"{caller}() got an unexpected keyword argument {name!r}"
        close = difflib.get_close_matches(name, sorted(allowed_set), n=1)
        if name in _OLD_SUBSET_NAMES and "subset" in allowed_set:
            message += "; pass the units of the candidate system as subset=..."
        elif close:
            message += f". Did you mean {close[0]!r}?"
        raise TypeError(message)


__all__ = [
    "ANALYSIS_PARALLEL_LEVELS",
    "DEFAULT_PARALLEL_LEVELS",
    "ON_UNREACHABLE_MODES",
    "PARALLEL_KWARGS",
    "PARALLEL_LEVELS",
    "check_on_unreachable",
    "check_parallel_flag",
    "check_progress_flag",
    "fallback",
    "parallel_kwargs",
    "parallel_overrides",
    "reject_unknown_kwargs",
]
