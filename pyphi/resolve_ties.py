# resolve_ties.py
"""How PyPhi chooses between candidates, and what it does when they tie.

At several points an analysis selects the best of many candidates, and small,
symmetric or deterministic systems often have more than one. Four options under
``config.formalism.iit`` control the choice:

- ``purview_state_tie_resolution``: the state that a mechanism specifies for a purview.
  Keeps the candidates with the largest value.
- ``purview_tie_resolution``: the purview of a mechanism. Keeps the largest.
- ``mechanism_partition_tie_resolution``: the minimum partition of a mechanism. Keeps the
  smallest.
- ``system_partition_tie_resolution``: the minimum partition of a system. Keeps the
  smallest.

The value that is compared comes from a named strategy, such as ``"PHI"`` for φ
or ``"PURVIEW_SIZE"`` for the number of units in the purview.
:class:`PhiObjectTieResolutionRegistry` lists them and shows how to add one. An
option can hold several names: the candidates that are best by the first are
compared by the second, and so on. If several remain at the end, the first in
PyPhi's fixed order is used, and the result records them all (for example in
``mice.purview_ties``). There is an exception if φ = 0. One partition over which φ is
0 shows that the mechanism or system is reducible, so only one is recorded, and likewise
one purview if φ is 0 over all of them.

Other ties follow a fixed rule. Tied specified states of a system are compared
by φₛ and then by Φ. In a cause-effect structure, the causes or effects of a
mechanism that are still tied after these options are chosen so that the Φ of
the whole structure is largest (Albantakis et al. 2023, S1 Text).

See :doc:`/howto/tie-breaking` for worked examples.
"""

from collections.abc import Iterable
from collections.abc import Sequence
from numbers import Integral
from numbers import Real
from typing import Any

from . import numerics
from .conf import config
from .registry import Registry

PHI_STRATEGIES = frozenset(
    {
        "PHI",
        "NEGATIVE_PHI",
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
    }
)
"""Strategies that compare φ, so that rounding can decide whether two values tie."""

POSITIVE_BEATS_ZERO = frozenset({"PHI", "NORMALIZED_PHI"})
"""Strategies for which a positive largest value never ties with zero in IIT 4.0."""


def _is_inexact(key: Any) -> bool:
    """Return whether ``key`` is a real number that is not an integer."""
    return isinstance(key, Real) and not isinstance(key, Integral)


def _tied_with_extremum[U](
    objects: Sequence[U], keys: Sequence[Any], extremum: Any
) -> tuple[U, ...]:
    """Return the objects whose key ties the extremum.

    Keys tie up to ``config.precision`` (via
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


class PhiObjectTieResolutionRegistry(Registry):
    """The strategies for choosing between candidates, by name.

    :data:`phi_object_tie_resolution_strategies` holds the names that can be used
    in ``purview_state_tie_resolution``, ``purview_tie_resolution``,
    ``mechanism_partition_tie_resolution`` and ``system_partition_tie_resolution`` under
    ``config.formalism.iit``. A strategy gives the value to compare for a candidate. The
    state and purview options keep the candidates with the largest value, and the two
    partition options those with the smallest:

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

    The first one for partitions has to be ``"NORMALIZED_PHI"``,
    ``"SIGNED_NORMALIZED_PHI"`` or ``"PHI"``, because φ is that over the partition with
    the smallest value.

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
def _purview_size(m):
    """The number of units in the purview."""
    return len(m.purview)


@phi_object_tie_resolution_strategies.register("NEGATIVE_PURVIEW_SIZE")
def _negative_purview_size(m):
    """The number of units in the purview, with its sign reversed."""
    return -len(m.purview)


@phi_object_tie_resolution_strategies.register("PHI")
def _phi(m):
    """φ."""
    return m.phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_PHI")
def _negative_phi(m):
    """φ with its sign reversed."""
    return -m.phi


@phi_object_tie_resolution_strategies.register("NORMALIZED_PHI")
def _normalized_phi(m):
    """φ divided by the largest value possible for the partition."""
    return m.normalized_phi


@phi_object_tie_resolution_strategies.register("NEGATIVE_NORMALIZED_PHI")
def _negative_normalized_phi(m):
    """Normalized φ with its sign reversed."""
    return -m.normalized_phi


@phi_object_tie_resolution_strategies.register("SIGNED_NORMALIZED_PHI")
def _signed_normalized_phi(m):
    """Normalized φ before negative values are set to zero."""
    # Normalized φ before the positive-part clamp |·|⁺. Among partitions
    # whose clamped normalized φ is positive this key equals NORMALIZED_PHI,
    # so it only separates partitions tied at a clamped value of zero. An
    # object that records no value before the clamp is keyed by its
    # normalized φ, the same default the IIT 4.0 analysis applies.
    signed = getattr(m, "signed_normalized_phi", None)
    return m.normalized_phi if signed is None else signed


@phi_object_tie_resolution_strategies.register("PARTITION_LEX")
def _partition_lex(m):
    """The partition's place in a fixed order."""
    return m.partition.lex_key()


def rules(strategy: str | Sequence[str]) -> tuple[str, ...]:
    """Return the names in the value of an option, which can be a single name.

    Parameters
    ----------
    strategy : str or Sequence[str]
        The value of one of the options that this module describes.
    """
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def resolve[T](candidates: Iterable[T], strategy: str | Sequence[str]) -> tuple[T, ...]:
    """Return the candidates with the largest value by one or more strategies.

    :func:`states` and :func:`purviews` call this with the configured strategies. The
    candidates that are best by the first strategy are compared by the second, and so
    on. The order of the candidates does not affect which are kept.

    Parameters
    ----------
    candidates : Iterable
        The candidates.
    strategy : str or Sequence[str]
        One or more names from :data:`phi_object_tie_resolution_strategies`.

    Raises
    ------
    ValueError
        If there are no candidates.

    Notes
    -----
    Floating-point values tie up to ``config.precision``. Under IIT 4.0, a
    positive value of ``"PHI"`` or ``"NORMALIZED_PHI"`` never ties with zero.
    """
    best = tuple(candidates)
    for name in rules(strategy):
        if len(best) == 1:
            break
        value = phi_object_tie_resolution_strategies[name]
        values = [value(candidate) for candidate in best]
        largest = max(values)
        best = _tied_with_extremum(best, values, largest)
        if (
            name in POSITIVE_BEATS_ZERO
            and config.iit_version != "IIT_3_0"
            and largest > 0
        ):
            best = tuple(candidate for candidate in best if value(candidate) > 0)
    return best


def states[T](
    rias: Iterable[T], strategy: str | Sequence[str] | None = None
) -> tuple[T, ...]:
    """Return the best analyses among those that specify different states.

    Parameters
    ----------
    rias : Iterable
        The analyses of one mechanism and purview, one for each candidate state.
    strategy : str or Sequence[str], optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to ``config.purview_state_tie_resolution``.
    """
    if strategy is None:
        strategy = config.purview_state_tie_resolution
    return resolve(rias, strategy)


def purviews[T](
    mice: Iterable[T], strategy: str | Sequence[str] | None = None
) -> tuple[T, ...]:
    """Return the best causes or effects of a mechanism among different purviews.

    If φ is 0 over every purview, only the first is returned, because the mechanism then
    has no cause or effect that a tie could leave undecided.

    Parameters
    ----------
    mice : Iterable
        The causes or the effects of one mechanism, one for each purview. Each is true
        if its φ is positive.
    strategy : str or Sequence[str], optional
        How to choose; see :class:`PhiObjectTieResolutionRegistry`. The largest
        values are kept. Defaults to
        ``config.purview_tie_resolution``.
    """
    if strategy is None:
        strategy = config.purview_tie_resolution
    ties = resolve(mice, strategy)
    return ties if ties[0] else ties[:1]
