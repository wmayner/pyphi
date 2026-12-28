# resolve_ties.py
"""How PyPhi chooses between candidates, and what it does when they tie.

At several points an analysis selects the best of many candidates, and small,
symmetric or deterministic systems often have more than one. Four options under
``config.formalism.iit`` control the choice:

- ``state_tie_resolution``: the state that a mechanism specifies for a purview.
  Keeps the candidates with the largest value.
- ``purview_tie_resolution``: the purview of a mechanism. Keeps the largest.
- ``mip_tie_resolution``: the minimum partition of a mechanism. Keeps the
  smallest.
- ``sia_tie_resolution``: the minimum partition of a system. Keeps the
  smallest.

The value that is compared comes from a named strategy, such as ``"PHI"`` for φ
or ``"PURVIEW_SIZE"`` for the number of units in the purview.
:class:`PhiObjectTieResolutionRegistry` lists them and shows how to add one. An
option can hold several names: the candidates that are best by the first are
compared by the second, and so on. If several remain at the end, the first in
PyPhi's fixed order is used, and the result records them all (for example in
``mice.purview_ties``). The exception is a minimum partition with φ = 0. One such
partition shows that the mechanism or system is reducible, so only the first is
recorded.

Other ties follow a fixed rule. Tied specified states of a system are compared
by φₛ and then by Φ. In a cause-effect structure, the causes or effects of a
mechanism that are still tied after these options are chosen so that the Φ of
the whole structure is largest (Albantakis et al. 2023, S1 Text).

See :doc:`/howto/tie-breaking` for worked examples.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from itertools import chain
from numbers import Integral
from numbers import Real
from typing import Any
from typing import Protocol
from typing import TypeVar
from typing import cast

from . import numerics
from .conf import config
from .conf import fallback
from .registry import Registry
from .utils import NO_DEFAULT
from .utils import iter_with_default

T = TypeVar("T")

POSITIVE_BEATS_ZERO = frozenset({"PHI", "NORMALIZED_PHI"})
"""Strategies for which a positive largest value never ties with zero in IIT 4.0."""


def _is_inexact(key: Any) -> bool:
    """Return whether ``key`` is a real number that is not an integer."""
    return isinstance(key, Real) and not isinstance(key, Integral)


def _tied_with_extremum[U](
    objects: Sequence[U], keys: Sequence[Any], extremum: Any
) -> tuple[U, ...]:
    """Return the objects whose key ties the extremum.

    Keys tie up to ``config.numerics.precision`` (via
    :func:`pyphi.numerics.eq`) when the extremum or any key is a
    floating-point number. When every key is exact (integers, bytes,
    tuples), keys compare exactly.

    Parameters
    ----------
    objects : Sequence
        The candidate objects, aligned with ``keys``.
    keys : Sequence
        The comparison key of each object.
    extremum : Any
        The extremal key against which each object's key is compared.

    Returns
    -------
    tuple
        The objects whose key ties ``extremum``.

    Notes
    -----
    The choice between the two comparisons depends on all the keys, not only on
    the type of the extremum. An integer extremum among floating-point keys (a
    literal ``0`` beside ``1e-15``) still ties within tolerance, so the result
    does not depend on which of two numerically equal keys happens to be the
    integer.

    Every key is compared with the exact extremum, so the result does not depend
    on the order of ``objects``, although equality within a tolerance is not
    transitive.
    """
    if _is_inexact(extremum) or any(_is_inexact(k) for k in keys):
        return tuple(
            o for o, k in zip(objects, keys, strict=True) if numerics.eq(k, extremum)
        )
    return tuple(o for o, k in zip(objects, keys, strict=True) if k == extremum)


class _CongruentMice(Protocol):
    """A cause or effect of a mechanism, with its purview and a congruence test."""

    @property
    def purview(self) -> Sequence[int]: ...

    def is_congruent(self, other: Any) -> bool: ...


def congruent_distinction_readings[V: _CongruentMice](
    state_ties: "Sequence[V] | None",
    purview_ties: "Sequence[V] | None",
    system_state_spec: Any,
) -> list[V]:
    """Return a mechanism's tied causes or effects that agree with the system's state.

    A mechanism can have several causes or several effects that tie: different
    states of one purview, or different purviews. Only those that specify a state
    congruent with the cause-effect state of the system can be part of its
    cause-effect structure (Albantakis et al. 2023, Eq. 48, S1 Text). If none is
    congruent, the structure does not contain a distinction for the mechanism. If
    several are,
    :meth:`~pyphi.models.distinctions.Distinctions.resolve_congruence` chooses
    among them.

    Parameters
    ----------
    state_ties : Sequence or None
        The tied causes (or effects) with the same purview and different specified
        states.
    purview_ties : Sequence or None
        Those with different purviews. Their own ``state_ties`` are considered
        too.
    system_state_spec : StateSpecification
        The cause state (or effect state) that the system specifies.

    Returns
    -------
    list
        The congruent causes (or effects), each listed once.
    """
    # The supplied state ties already enumerate one purview. Expanding
    # each of them again would create a quadratic number of MICE wrappers.
    peers = (
        reading
        for mice in purview_ties or ()
        for reading in getattr(mice, "state_ties", None) or (mice,)
    )
    candidates: dict[int, V] = {}
    for reading in chain(state_ties or (), peers):
        # Separate wrappers can refer to the same underlying analysis.
        # Keep the first representative, including its selection margins.
        candidates.setdefault(id(getattr(reading, "ria", reading)), reading)
    return [m for m in candidates.values() if m.is_congruent(system_state_spec)]


class PhiObjectTieResolutionRegistry(Registry):
    """The strategies for choosing between candidates, by name.

    :data:`phi_object_tie_resolution_strategies` holds the names that can be used
    in ``state_tie_resolution``, ``purview_tie_resolution``, ``mip_tie_resolution``
    and ``sia_tie_resolution`` under ``config.formalism.iit``. A strategy gives the
    value to compare for a candidate. The state and purview options keep the
    candidates with the largest value, and the two partition options those with
    the smallest:

    - ``"PHI"``: φ.
    - ``"NORMALIZED_PHI"``: φ divided by the largest value possible for the
      partition, which for binary units is the number of connections it cuts.
    - ``"SIGNED_NORMALIZED_PHI"``: normalized φ before negative values are set to
      zero. It distinguishes partitions that tie at zero.
    - ``"PURVIEW_SIZE"``: the number of units in the purview.
    - ``"PARTITION_LEX"``: the partition's place in a fixed order. Partitions tie
      only if they cut the same connections.
    - ``"NEGATIVE_PHI"``, ``"NEGATIVE_NORMALIZED_PHI"`` and
      ``"NEGATIVE_PURVIEW_SIZE"``: the same with the sign reversed, which reverses
      the preference.
    - ``"NONE"``: keeps every candidate. On its own it does not even select the
      best φ, so use it only after another name.

    To add a strategy, register a function of one candidate that returns the value
    to compare, and put its name in the option after the one that makes the main
    choice.

    Examples
    --------
    One mechanism of the basic example system has two effect purviews with the
    same φ. By default the first is used. This strategy prefers one that includes
    unit 0:

    >>> from pyphi import config, examples
    >>> system = examples.basic_system()
    >>> system.mie((2,)).purview
    (1,)
    >>> @phi_object_tie_resolution_strategies.register("INCLUDES_UNIT_0")
    ... def includes_unit_0(mice):
    ...     return 0 in mice.purview
    >>> with config.override(purview_tie_resolution=["PHI", "INCLUDES_UNIT_0"]):
    ...     system.mie((2,)).purview
    (0, 1)

    Remove it again:

    >>> del phi_object_tie_resolution_strategies.store["INCLUDES_UNIT_0"]
    """

    desc = "functions for resolving ties among phi-objects"


phi_object_tie_resolution_strategies = PhiObjectTieResolutionRegistry()
"""The rules for choosing among tied candidates, by name."""


@phi_object_tie_resolution_strategies.register("PURVIEW_SIZE")
def _(m):
    """The number of units in the purview."""
    return len(m.purview)


@phi_object_tie_resolution_strategies.register("NEGATIVE_PURVIEW_SIZE")
def _(m):
    """The number of units in the purview, with its sign reversed."""
    return -len(m.purview)


@phi_object_tie_resolution_strategies.register("PHI")
def _(m):
    """φ."""
    return m.phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_PHI")
def _(m):
    """φ with its sign reversed."""
    return -m.phi


@phi_object_tie_resolution_strategies.register("NORMALIZED_PHI")
def _(m):
    """φ divided by the largest value possible for the partition."""
    return m.normalized_phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_NORMALIZED_PHI")
def _(m):
    """Normalized φ with its sign reversed."""
    return -m.normalized_phi


@phi_object_tie_resolution_strategies.register("SIGNED_NORMALIZED_PHI")
def _(m):
    """Normalized φ before negative values are set to zero."""
    # Normalized φ before the positive-part clamp |·|⁺. Among partitions
    # whose clamped normalized φ is positive this key equals NORMALIZED_PHI,
    # so it only separates partitions tied at a clamped value of zero. An
    # object that records no value before the clamp is keyed by its
    # normalized φ, the same default the IIT 4.0 analysis applies.
    signed = getattr(m, "signed_normalized_phi", None)
    return m.normalized_phi if signed is None else signed


@phi_object_tie_resolution_strategies.register("NONE")
def _(m):
    """Keep every candidate. :func:`resolve` handles this name itself."""
    raise NotImplementedError(
        'tie resolution strategy "NONE" should never be called; '
        "it must be special-cased in the resolve() function"
    )


@phi_object_tie_resolution_strategies.register("PARTITION_LEX")
def _(m):
    """The partition's place in a fixed order."""
    return m.partition.lex_key()


def resolve[T](
    objects: Iterable[T],
    strategy: str | list[str],
    operation: Callable[..., Any],
    default: Any = NO_DEFAULT,
    *,
    partition_replay: Any = None,
    exact_partition: bool = False,
    lex_key: Callable[[Any], Any] | None = None,
) -> Iterator[T]:
    """Yield the candidates that are best by one or more strategies.

    :func:`states`, :func:`purviews`, :func:`partitions` and :func:`sias` call this
    with the configured strategies. The candidates that are best by the first
    strategy are compared by the second, and so on. The order of the candidates
    does not affect which are kept.

    Parameters
    ----------
    objects : Iterable
        The candidates.
    strategy : str or list of str
        One or more names from :data:`phi_object_tie_resolution_strategies`.
        ``"NONE"`` keeps every candidate.
    operation : callable
        :func:`max` to keep the largest values, or :func:`min` for the smallest.
    default : Any, optional
        What to yield when there are no candidates.
    partition_replay : callable, optional
        For fixed-state IIT 4.0 partitions, a function of a partition that returns
        the probabilities needed to compute its φ. When given, values too close to
        tell apart in floating point are compared from these.
    exact_partition : bool, optional
        Whether to compare as IIT 4.0 compares partitions of a given state. A value
        of exactly 0 then ties only with 0, and other values tie if they differ by no
        more than rounding explains, whatever ``config.numerics.precision`` is. By
        default, floating-point values tie at ``config.numerics.precision``.
    lex_key : callable, optional
        A function of a partition that returns its place in the order used by
        ``"PARTITION_LEX"``. By default this is the partition's own order, which
        depends on how the units are numbered.

    Raises
    ------
    ValueError
        If there are no candidates and no ``default``.

    Notes
    -----
    Under IIT 4.0, a positive value of ``"PHI"`` or ``"NORMALIZED_PHI"`` never ties
    with zero when the largest is kept.
    """
    if strategy == "NONE":
        yield from iter_with_default(objects, default=default)
        return
    if isinstance(strategy, str):
        strategy = [strategy]
    survivors = list(objects)
    if not survivors:
        yield from iter_with_default(survivors, default=default)
        return
    for name in strategy:
        if len(survivors) == 1:
            break
        if name == "NONE":
            # "NONE" filters nothing, as in the bare-string form.
            continue
        if name == "PARTITION_LEX" and lex_key is not None:

            def key_function(obj: Any, _lk: Callable[[Any], Any] = lex_key) -> Any:
                return _lk(obj.partition)

        else:
            key_function = phi_object_tie_resolution_strategies[name]
        keys = [key_function(obj) for obj in survivors]
        extremum = operation(keys)
        if (
            partition_replay is not None
            and name
            in {
                "PHI",
                "NEGATIVE_PHI",
                "NORMALIZED_PHI",
                "NEGATIVE_NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
            }
            and extremum is not None
        ):
            import numpy as np

            from .formalism.iit4._partition_scores import refine_minimum

            rows = refine_minimum(
                np.arange(len(keys)),
                np.asarray(keys, dtype=float),
                name,
                lambda row, pool=survivors: partition_replay(
                    cast(Any, pool[row]).partition
                ),
            )
            survivors = [survivors[i] for i in rows]
        elif exact_partition:
            if (
                operation is min
                and name
                in {
                    "PHI",
                    "NEGATIVE_PHI",
                    "NORMALIZED_PHI",
                    "NEGATIVE_NORMALIZED_PHI",
                    "SIGNED_NORMALIZED_PHI",
                }
                and isinstance(extremum, Real)
            ):
                from .formalism.iit4._partition_scores import float_ties_minimum

                min_val = float(extremum)
                survivors = [
                    obj
                    for obj, key in zip(survivors, keys, strict=True)
                    if isinstance(key, Real) and float_ties_minimum(float(key), min_val)
                ]
            else:
                survivors = [
                    obj
                    for obj, key in zip(survivors, keys, strict=True)
                    if key == extremum
                ]
        else:
            survivors = list(_tied_with_extremum(survivors, keys, extremum))
            if (
                operation is max
                and name in POSITIVE_BEATS_ZERO
                and config.formalism.iit.version != "IIT_3_0"
                and extremum > 0
            ):
                # An irreducible state or purview cannot tie a reducible one.
                survivors = [obj for obj in survivors if key_function(obj) > 0]
    yield from survivors


def states[T](
    rias: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the best analyses among those that specify different states.

    Parameters
    ----------
    rias : Iterable
        The analyses of one mechanism and purview, one for each candidate state.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to ``config.formalism.iit.state_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.state_tie_resolution)
    assert strategy is not None, "STATE_TIE_RESOLUTION config must be set"
    return resolve(rias, strategy, operation=max, **kwargs)


def one_if_reducible[T](ties: Iterable[T]) -> Iterator[T]:
    """Yield tied minimum partitions, or only the first if φ is 0.

    A single partition that makes no difference shows that a mechanism or system
    is reducible, however many others there are.

    Parameters
    ----------
    ties : Iterable
        The analyses of the partitions that tie. Each is true if its φ is positive.
    """
    for analysis in ties:
        yield analysis
        if not analysis:
            return


def partitions[T](
    mips: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum partition of a mechanism.

    If φ is 0, only the first is yielded.

    Parameters
    ----------
    mips : Iterable
        The analyses of one mechanism and purview, one for each partition.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The smallest
        values are kept. Defaults to ``config.formalism.iit.mip_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.mip_tie_resolution)
    assert strategy is not None, "MIP_TIE_RESOLUTION config must be set"
    return one_if_reducible(
        resolve(
            mips,
            strategy,
            operation=min,
            exact_partition=config.formalism.iit.version != "IIT_3_0",
            **kwargs,
        )
    )


def purviews[T](
    mice: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the best causes or effects of a mechanism among different purviews.

    Parameters
    ----------
    mice : Iterable
        The causes or the effects of one mechanism, one for each purview.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to
        ``config.formalism.iit.purview_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.purview_tie_resolution)
    assert strategy is not None, "purview_tie_resolution config must be set"
    return resolve(mice, strategy, operation=max, **kwargs)


def sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum partition of a system.

    If φ is 0, only the first is yielded. For IIT 3.0, use :func:`iit3_sias`.

    Parameters
    ----------
    analyses : Iterable
        The analyses of one system, one for each partition.
    strategy : str or list of str, optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The smallest
        values are kept. Defaults to ``config.formalism.iit.sia_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.
    """
    strategy = fallback(strategy, config.formalism.iit.sia_tie_resolution)
    assert strategy is not None, "sia_tie_resolution config must be set"
    return one_if_reducible(
        resolve(
            analyses,
            strategy,
            operation=min,
            exact_partition=config.formalism.iit.version != "IIT_3_0",
            **kwargs,
        )
    )


def iit3_sias[T](
    analyses: Iterable[T], strategy: str | list[str] | None = None, **kwargs: Any
) -> Iterator[T]:
    """Yield the analyses of the minimum information partition of an IIT 3.0 system.

    That is the partition whose Φ is smallest in absolute value. Partitions that
    tie at ``config.numerics.precision`` are then compared as in :func:`sias`.

    Parameters
    ----------
    analyses : Iterable
        The analyses of one system, one for each partition.
    strategy : str or list of str, optional
        How to choose among the partitions with the smallest absolute Φ; see
        :class:`PhiObjectTieResolutionRegistry`. Defaults to
        ``config.formalism.iit.sia_tie_resolution``.
    **kwargs
        Passed to :func:`resolve`.

    Notes
    -----
    Oizumi et al. (2014) define Φ as a distance between cause-effect structures,
    which is never negative. The absolute value matters only for
    ``ces_measure="SUM_SMALL_PHI"``, the summed φ of the whole system's
    cause-effect structure minus that of the partitioned one, which is negative when
    a partition increases the summed φ. This is the measure of Gómez et al. (2020,
    Section 5.2), who evaluate Φ from "the absolute sum of ϕ lost". A partition with
    Φ = 0 is then preferred to one with a negative Φ. The reported Φ keeps its sign.

    PyPhi 1.x minimized the signed value, so it can select a different partition
    for a system that has one with negative Φ.
    """
    survivors = list(analyses)
    if len(survivors) > 1:
        # The analyses are generic; every system analysis carries ``phi``.
        magnitudes = [abs(float(analysis.phi)) for analysis in survivors]  # pyright: ignore[reportAttributeAccessIssue]
        survivors = list(_tied_with_extremum(survivors, magnitudes, min(magnitudes)))
    return sias(survivors, strategy, **kwargs)
