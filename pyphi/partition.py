# partition.py
"""Partitions of mechanisms and systems.

Integrated information is the difference that the minimum partition makes. To
find it, PyPhi evaluates every partition in a set, which depends on the version
of IIT and can be changed in the configuration:

- ``config.formalism.iit.mechanism_partition_scheme`` names the set for a
  mechanism and its purview. :class:`PartitionRegistry` lists the names.
- ``config.formalism.iit.system_partition_scheme`` names the set for a system.
  :class:`SystemPartitionRegistry` lists the names.

Both classes also show how to add your own. The remaining functions divide plain
sequences into parts.
"""

from __future__ import annotations

import functools
import inspect
import itertools
from collections.abc import Generator, Iterable, Iterator, Sequence
from itertools import chain, product
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import combinatorics
from .cache import cache
from .cache.policy import _FunctoolsCacheAdapter
from .cache.registry import register as _register_cache
from .conf import config, fallback
from .direction import Direction
from .models.partitions import (
    JointBipartition,
    TotalCut,
    EdgeCut,
    DirectedSetPartition,
    JointPartition,
    Part,
    DirectedBipartition,
    JointTripartition,
)
from .registry import Registry


@cache()
def bipartition_indices(N: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return every way to split ``range(N)`` into two parts.

    Exchanging the two parts does not give a new split.

    Parameters
    ----------
    N : int
        The number of elements.

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[int, ...]]]
        The two parts of each split. One part of the first split is empty.

    Examples
    --------
    >>> bipartition_indices(3)
    [((), (0, 1, 2)), ((0,), (1, 2)), ((1,), (0, 2)), ((0, 1), (2,))]
    """
    result = []
    if N <= 0:
        return result

    for i in range(2 ** (N - 1)):
        part = [[], []]
        for n in range(N):
            bit = (i >> n) & 1
            part[bit].append(n)
        result.append((tuple(part[1]), tuple(part[0])))
    return result


def bipartition(seq: Sequence, nontrivial: bool = False) -> list[tuple[tuple, tuple]]:
    """Return every way to split a sequence into two parts.

    Exchanging the two parts does not give a new split.
    :func:`directed_bipartition` includes both orders.

    Parameters
    ----------
    seq : Sequence
        The sequence to split.
    nontrivial : bool, optional
        Whether to leave out the split in which one part is empty.

    Returns
    -------
    list[tuple[tuple, tuple]]
        The two parts of each split.

    Examples
    --------
    >>> bipartition((1, 2, 3))
    [((), (1, 2, 3)), ((1,), (2, 3)), ((2,), (1, 3)), ((1, 2), (3,))]
    """
    indices = bipartition_indices(len(seq))
    if nontrivial:
        indices = indices[1:]
    return [
        (tuple(seq[i] for i in part0_idx), tuple(seq[j] for j in part1_idx))
        for part0_idx, part1_idx in indices
    ]


@cache()
def directed_bipartition_indices(
    N: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return every way to divide ``range(N)`` into a first and a second part.

    Parameters
    ----------
    N : int
        The number of elements.

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[int, ...]]]
        The first and second part of each split. One part is empty in the first
        and the last split.

    Examples
    --------
    >>> directed_bipartition_indices(2)
    [((), (0, 1)), ((0,), (1,)), ((1,), (0,)), ((0, 1), ())]
    """
    indices = bipartition_indices(N)
    # Reverse each bipartition to create directed versions
    # Type annotation: tuple slicing [::-1] creates proper 2-element tuples
    reversed_indices: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
        (idx[1], idx[0]) for idx in indices[::-1]
    ]
    return indices + reversed_indices


def directed_bipartition(
    seq: Sequence, nontrivial: bool = False
) -> list[tuple[tuple, tuple]]:
    """Return every way to divide a sequence into a first and a second part.

    Parameters
    ----------
    seq : Sequence
        The sequence to split.
    nontrivial : bool, optional
        Whether to leave out the two splits in which one part is empty.

    Returns
    -------
    list[tuple[tuple, tuple]]
        The first and second part of each split.

    Examples
    --------
    >>> directed_bipartition(("A", "B"))
    [((), ('A', 'B')), (('A',), ('B',)), (('B',), ('A',)), (('A', 'B'), ())]
    """
    indices = directed_bipartition_indices(len(seq))
    if nontrivial:
        # The first and last partitions have an empty part; skip them before
        # indexing into ``seq``.
        indices = indices[1:-1]
    return [
        (tuple(seq[i] for i in part0_idx), tuple(seq[j] for j in part1_idx))
        for part0_idx, part1_idx in indices
    ]


def bipartition_of_one(seq):
    """Yield every split of a sequence into one element and the others.

    Parameters
    ----------
    seq : Iterable
        The sequence to split.

    Yields
    ------
    tuple[tuple, tuple]
        The single element and the others.
    """
    seq = list(seq)
    for i, elt in enumerate(seq):
        yield ((elt,), tuple(seq[:i] + seq[(i + 1) :]))


def reverse_elements(seq):
    """Yield each element of a sequence with its own order reversed.

    For a sequence of splits, this exchanges the two parts of each one.

    Parameters
    ----------
    seq : Iterable[Sequence]
        The elements to reverse.
    """
    for elt in seq:
        yield elt[::-1]


def directed_bipartition_of_one(seq):
    """Return every split of a sequence into one element and the others, in both orders.

    Splits with an empty part are left out, so a sequence of one element has none.

    Parameters
    ----------
    seq : Iterable
        The sequence to split.

    Returns
    -------
    Iterator[tuple[tuple, tuple]]
        The first and second part of each split.

    Examples
    --------
    >>> list(directed_bipartition_of_one((1, 2, 3)))  # doctest: +NORMALIZE_WHITESPACE
    [((1,), (2, 3)), ((2,), (1, 3)), ((3,), (1, 2)),
     ((2, 3), (1,)), ((1, 3), (2,)), ((1, 2), (3,))]
    """
    bipartitions = [b for b in bipartition_of_one(seq) if b[0] and b[1]]
    # For two elements the reversed splits coincide with the originals;
    # yield each bipartition once.
    seen = set()
    return (
        b
        for b in chain(bipartitions, reverse_elements(bipartitions))
        if not (b in seen or seen.add(b))
    )


@cache()
def directed_tripartition_indices(
    N: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    """Return every way to divide ``range(N)`` into a first, second and third part.

    Parameters
    ----------
    N : int
        The number of elements.

    Returns
    -------
    list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]
        The three parts of each split. Parts can be empty.

    Examples
    --------
    >>> directed_tripartition_indices(1)
    [((0,), (), ()), ((), (0,), ()), ((), (), (0,))]
    """
    result = []
    if N <= 0:
        return result

    base = [0, 1, 2]
    for key in product(base, repeat=N):
        part = [[], [], []]
        for i, location in enumerate(key):
            part[location].append(i)

        result.append(tuple(tuple(p) for p in part))

    return result


def directed_tripartition(
    seq: Sequence,
) -> Generator[tuple[tuple, tuple, tuple], None, None]:
    """Yield every way to divide a sequence into a first, second and third part.

    Parameters
    ----------
    seq : Sequence
        The sequence to split.

    Yields
    ------
    tuple[tuple, tuple, tuple]
        The three parts of a split. Parts can be empty.

    Examples
    --------
    >>> list(directed_tripartition((2, 5)))  # doctest: +NORMALIZE_WHITESPACE
    [((2, 5), (), ()), ((2,), (5,), ()), ((2,), (), (5,)),
     ((5,), (2,), ()), ((), (2, 5), ()), ((), (2,), (5,)),
     ((5,), (), (2,)), ((), (5,), (2,)), ((), (), (2, 5))]
    """
    for a, b, c in directed_tripartition_indices(len(seq)):
        yield (
            tuple(seq[i] for i in a),
            tuple(seq[j] for j in b),
            tuple(seq[k] for k in c),
        )


# Knuth's algorithm for k-partitions of a set
# codereview.stackexchange.com/questions/1526/finding-all-k-subset-partitions
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def _visit(n, a, k, collection):
    # pylint: disable=missing-docstring
    ps = [[] for i in range(k)]
    for j in range(n):
        ps[a[j + 1]].append(collection[j])
    return ps


def _f(mu, nu, sigma, n, a, k, collection):
    # flake8: noqa
    # pylint: disable=missing-docstring
    if mu == 2:
        yield _visit(n, a, k, collection)
    else:
        yield from _f(mu - 1, nu - 1, (mu + sigma) % 2, n, a, k, collection)
    if nu == mu + 1:
        a[mu] = mu - 1
        yield _visit(n, a, k, collection)
        while a[nu] > 0:
            a[nu] = a[nu] - 1
            yield _visit(n, a, k, collection)
    elif nu > mu + 1:
        if (mu + sigma) % 2 == 1:
            a[nu - 1] = mu - 1
        else:
            a[mu] = mu - 1
        if (a[nu] + sigma) % 2 == 1:
            yield from _b(mu, nu - 1, 0, n, a, k, collection)
        else:
            yield from _f(mu, nu - 1, 0, n, a, k, collection)
        while a[nu] > 0:
            a[nu] = a[nu] - 1
            if (a[nu] + sigma) % 2 == 1:
                yield from _b(mu, nu - 1, 0, n, a, k, collection)
            else:
                yield from _f(mu, nu - 1, 0, n, a, k, collection)


def _b(mu, nu, sigma, n, a, k, collection):
    # flake8: noqa
    # pylint: disable=missing-docstring
    if nu == mu + 1:
        while a[nu] < mu - 1:
            yield _visit(n, a, k, collection)
            a[nu] = a[nu] + 1
        yield _visit(n, a, k, collection)
        a[mu] = 0
    elif nu > mu + 1:
        if (a[nu] + sigma) % 2 == 1:
            yield from _f(mu, nu - 1, 0, n, a, k, collection)
        else:
            yield from _b(mu, nu - 1, 0, n, a, k, collection)
        while a[nu] < mu - 1:
            a[nu] = a[nu] + 1
            if (a[nu] + sigma) % 2 == 1:
                yield from _f(mu, nu - 1, 0, n, a, k, collection)
            else:
                yield from _b(mu, nu - 1, 0, n, a, k, collection)
        if (mu + sigma) % 2 == 1:
            a[nu - 1] = 0
        else:
            a[mu] = 0
    if mu == 2:
        yield _visit(n, a, k, collection)
    else:
        yield from _b(mu - 1, nu - 1, (mu + sigma) % 2, n, a, k, collection)


def k_partitions(collection, k):
    """Return every way to divide a collection into ``k`` nonempty parts.

    The order of the parts does not matter: each division is given once.

    Parameters
    ----------
    collection : Iterable
        The elements to divide.
    k : int
        The number of parts.

    Returns
    -------
    Iterable[list[list]]
        The parts of each division. Empty if there are fewer than ``k`` elements.

    Examples
    --------
    >>> list(k_partitions(range(3), 2))
    [[[0, 1], [2]], [[0], [1, 2]], [[0, 2], [1]]]

    Notes
    -----
    The order in which the divisions are generated follows Knuth's algorithm for
    set partitions.
    """
    collection = list(collection)
    n = len(collection)

    # Special cases
    if n == 0 or k < 1 or k > n:
        return []
    if k == 1:
        return [[collection]]
    if k == n:
        return [[[item] for item in collection]]

    a = [0] * (n + 1)
    for j in range(1, k + 1):
        a[n - k + j] = j - 1
    return _f(k, n, 0, n, a, k, collection)


def _k_partition_key(blocks: tuple[tuple[int, ...], ...], n: int) -> tuple[int, ...]:
    """Return a lexicographic key in :func:`k_partitions` order for fixed k.

    Blocks and their elements must be sorted. Read Knuth's recursion
    from the last unit back. In the forward traversal a new block
    comes first, then attachments to blocks k−1 down to 0. A new block
    passes the parity of k on to the shorter prefix. An attachment
    uses that parity and its label to pick the next traversal direction.
    The backward traversal reverses every branch.
    """
    labels = [-1] * n
    for label, block in enumerate(blocks):
        for unit in block[1:]:
            labels[unit] = label
    k = len(blocks)
    parity = 0
    direction = 1
    key = []
    for label in reversed(labels):
        if label == -1:
            key.append(0)
            parity ^= k % 2
            k -= 1
        else:
            key.append(direction * (k - label))
            if (label + parity) % 2:
                direction = -direction
            parity = 0
    return tuple(key)


# Concrete partitions producing PyPhi models
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


# Distinction partitions
# ~~~~~~~~~~~~~~~~~~~~~~


def _check_scheme_signature(
    func: Any,
    dummy_args: tuple,
    what: str,
    expected: str,
    *,
    labels_by_keyword: bool = False,
) -> None:
    """Raise TypeError if a scheme cannot take the arguments it will be called with.

    The scheme itself is not called. One whose signature Python cannot determine
    is accepted.
    """
    try:
        sig = inspect.signature(func)
        # A bipartition wrapper consumes unit_labels before calling the
        # underlying generator. Its public signature hides that keyword.
        dispatch = inspect.signature(func, follow_wrapped=False)
    except (TypeError, ValueError):
        return
    try:
        sig.bind(*dummy_args)
        if labels_by_keyword:
            dispatch.bind(*dummy_args, unit_labels=None)
        else:
            dispatch.bind(*dummy_args, None)
    except TypeError as err:
        raise TypeError(
            f"Cannot register {func!r} as {what}: its signature {sig} does "
            f"not accept a {expected} call: {err}"
        ) from err


class PartitionRegistry(Registry):
    """The available sets of partitions of a mechanism and its purview, by name.

    :data:`partition_types` holds the names that
    ``config.formalism.iit.mechanism_partition_scheme`` accepts:

    - ``"JOINT_PARTITION_ALL"`` (default): any number of parts, as in IIT 4.0
      (:func:`all_joint_partitions`).
    - ``"JOINT_BIPARTITION"``: two parts, as in IIT 3.0
      (:func:`joint_bipartitions`).
    - ``"WEDGE_TRIPARTITION"``: two parts and, optionally, a third with purview
      units only (:func:`wedge_tripartitions`).

    IIT 3.0 accepts only the last two.
    ``config.formalism.actual_causation.mechanism_partition_scheme`` accepts the
    same names.

    To add a set, register a function that takes a mechanism, a purview and unit
    labels, and returns or yields
    :class:`~pyphi.models.partitions.JointPartition` objects. Then set the option to
    its name. A mechanism has φ = 0 over a purview without partitions. Registration
    applies only to the current process, so the new name cannot be used with
    ``config.infrastructure.parallel = True``.

    Examples
    --------
    Evaluate only the partition that severs the mechanism from its whole purview.
    Mechanisms that are reducible by some other partition then have φ > 0:

    >>> from pyphi import config, examples
    >>> from pyphi.models.partitions import JointPartition, Part
    >>> @partition_types.register("COMPLETE_ONLY")
    ... def complete_only(mechanism, purview, unit_labels=None):
    ...     yield JointPartition(
    ...         Part(mechanism, ()), Part((), purview), unit_labels=unit_labels
    ...     )
    >>> system = examples.basic_system()
    >>> system.distinctions().mechanisms
    ((1,), (2,))
    >>> with config.override({"iit.mechanism_partition_scheme": "COMPLETE_ONLY"}):
    ...     system.distinctions().mechanisms
    ((1,), (2,), (0, 1), (0, 1, 2))

    Remove it again:

    >>> del partition_types.store["COMPLETE_ONLY"]
    """

    desc = "distinction partitions"

    def register(self, name):
        """Return a decorator that adds a set of partitions.

        Parameters
        ----------
        name : str
            The name to use in the configuration.

        Raises
        ------
        TypeError
            If the decorated function cannot be called as
            ``function(mechanism, purview, unit_labels)``.
        """
        from .protocols import MechanismPartitionScheme

        def register_func(func):
            if not isinstance(func, MechanismPartitionScheme):
                raise TypeError(
                    f"Cannot register {func!r} as partition scheme {name!r}: "
                    f"object does not satisfy the MechanismPartitionScheme "
                    f"Protocol (must be callable)."
                )
            _check_scheme_signature(
                func,
                ((0,), (0,)),
                f"partition scheme {name!r}",
                "(mechanism, purview, unit_labels=None)",
            )
            self.store[name] = func
            return func

        return register_func


partition_types = PartitionRegistry()
"""The sets of partitions of a mechanism and its purview, by name."""


def mechanism_partitions(mechanism, purview, unit_labels=None):
    """Return the partitions of a mechanism and its purview.

    ``config.formalism.iit.mechanism_partition_scheme`` determines which; see
    :class:`PartitionRegistry`.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Returns
    -------
    Iterable[JointPartition]
        The partitions.
    """
    func = partition_types[config.formalism.iit.mechanism_partition_scheme]
    return func(mechanism, purview, unit_labels)


@partition_types.register("JOINT_BIPARTITION")
def joint_bipartitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[JointBipartition]:
    """Yield every partition of a mechanism and its purview into two parts.

    A part can have no mechanism units or no purview units, but not both. This is
    the set that IIT 3.0 uses.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    JointBipartition
        A partition.

    Examples
    --------
    Each part is shown as its mechanism units over its purview units:

    >>> from pyphi.models.partitions import concise_partition
    >>> for partition in joint_bipartitions((0,), (2, 3)):
    ...     print(concise_partition(partition))
    ∅/2 × 0/3
    ∅/3 × 0/2
    ∅/2,3 × 0/∅
    """
    numerators = bipartition(mechanism)
    denominators = directed_bipartition(purview)

    for n, d in product(numerators, denominators):
        if (n[0] or d[0]) and (n[1] or d[1]):
            yield JointBipartition(
                Part(n[0], d[0], unit_labels=unit_labels),
                Part(n[1], d[1], unit_labels=unit_labels),
                unit_labels=unit_labels,
            )


def _tripart_compressible(
    p0: tuple[tuple, tuple],
    p1: tuple[tuple, tuple],
    p2: tuple[tuple, tuple],
) -> bool:
    """Return whether two nonempty parts can be merged without changing the cut.

    For example, ``A/∅ × B/∅ × ∅/CD`` severs the same connections as
    ``AB/∅ × ∅/CD``.
    """
    for (xm, xp), (ym, yp) in ((p0, p1), (p0, p2), (p1, p2)):
        if (xm or xp) and (ym or yp) and (not (xm or ym) or not (xp or yp)):
            return True
    return False


@partition_types.register("WEDGE_TRIPARTITION")
def wedge_tripartitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[JointTripartition]:
    """Yield partitions that split a mechanism in two and can isolate purview units.

    A partition has up to three parts. The mechanism is split between two of them,
    and the third has only purview units, which are severed from the whole
    mechanism: in ``A/B × B/C × ∅/D``, for example, D is severed from both A and B.
    The partition that severs the mechanism from its whole purview is also
    included. Each set of severed connections is given once.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    JointTripartition
        A partition.
    """
    numerators = bipartition(mechanism)
    denominators = list(directed_tripartition(purview))

    @functools.lru_cache(maxsize=512)
    def pair(m: tuple, p: tuple) -> Part:
        return Part(m, p, unit_labels=unit_labels)

    seen: set[tuple[tuple[tuple, tuple], ...]] = set()
    for n0, n1 in numerators:
        both_m = bool(n0 and n1)
        for d0, d1, d2 in denominators:
            if not (n0 or d0) or not (n1 or d1):
                continue
            if not both_m and d0 and d1:
                continue
            # Sort raw (mechanism, purview) tuples to match JointTripartition.normalize()
            # and filter compressible or duplicate cuts before allocating models.
            p0, p1, p2 = sorted(((n0, d0), (n1, d1), ((), d2)))
            if _tripart_compressible(p0, p1, p2):
                continue
            key = (p0, p1, p2)
            if key not in seen:
                seen.add(key)
                yield JointTripartition(
                    pair(*p0), pair(*p1), pair(*p2), unit_labels=unit_labels
                )


@partition_types.register("JOINT_PARTITION_ALL")
def all_joint_partitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[JointPartition]:
    """Yield every partition of a mechanism and its purview into any number of parts.

    A partition either splits the mechanism or severs it from its whole purview.
    This is the set that IIT 4.0 uses (Albantakis et al. 2023, Eq. 38). Each set
    of severed connections is given once.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    JointPartition
        A partition.
    """
    mechanism, purview = tuple(mechanism), tuple(purview)
    if not mechanism or not purview:
        return

    # The same immutable blocks occur in many permutations. Keep the
    # cache local to this enumeration so it can never mix node labels.
    @functools.lru_cache(maxsize=1024)
    def pair(m, p):
        return Part(m, p, unit_labels=unit_labels)

    # An unsplit mechanism can only occur in the complete cut.
    yield JointPartition(pair(mechanism, ()), pair((), purview), unit_labels=unit_labels)
    # At most one mechanism block may have no purview. Prune the
    # recursion before it generates any larger partitions.
    for partition in combinatorics.set_partitions(
        mechanism, nontrivial=True, max_blocks=len(purview) + 1
    ):
        k = len(partition)
        blocks = (*map(tuple, partition), ())
        for assignment in _joint_assignments(purview, k):
            yield JointPartition(*map(pair, blocks, assignment), unit_labels=unit_labels)


def _joint_assignments(
    purview: tuple[int, ...], k: int
) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Assign the purview to k mechanism blocks and one empty block."""
    # At most one nonempty mechanism block can have no purview.
    # The extra empty mechanism block can take at most one purview
    # block. Thus only k-1, k and k+1 purview blocks are possible.
    for r in range(k - 1, min(k + 1, len(purview)) + 1):
        for grouping in k_partitions(purview, r):
            # Nonempty blocks are disjoint. Sorting them before
            # permuting preserves the original lexicographic order.
            choices = sorted(map(tuple, grouping))
            if r <= k:
                choices.insert(0, ())
            for assignment in itertools.permutations(choices):
                if r < k:
                    # Both empty purviews are needed. One must be
                    # paired with the final empty mechanism.
                    assignment += ((),)
                yield assignment


class CompleteJointPartition(JointPartition):
    """The partition that severs a mechanism from its whole purview."""


def complete_joint_partition(mechanism, purview):
    """Return the partition that severs a mechanism from its whole purview.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.

    Returns
    -------
    CompleteJointPartition
        The partition. Empty parts are added if the partitions of the configured
        scheme have more than two.

    Raises
    ------
    ValueError
        If the configured scheme has no partition of this mechanism and purview.
    """
    first = next(iter(mechanism_partitions(mechanism, purview)), None)
    if first is None:
        raise ValueError(
            "no mechanism partitions exist for "
            f"mechanism={mechanism!r}, purview={purview!r}"
        )
    n_parts = len(first)
    parts = [Part((), ())] * (n_parts - 2) + [Part((), purview), Part(mechanism, ())]
    return CompleteJointPartition(*parts)


class AtomicJointPartition(JointPartition):
    """The partition that severs every connection between different units."""


def atomic_joint_partition(elements):
    """Return the partition that severs every connection between different units.

    Parameters
    ----------
    elements : Iterable[int]
        The unit indices of both the mechanism and the purview.

    Returns
    -------
    AtomicJointPartition
        The partition, in which each part has one unit as mechanism and purview.
    """
    return AtomicJointPartition(*[Part((elt,), (elt,)) for elt in elements])


# System partitions
# ~~~~~~~~~~~~~~~~~


class SystemPartitionRegistry(Registry):
    """The available sets of partitions of a system, by name.

    :data:`system_partition_types` holds the names that
    ``config.formalism.iit.system_partition_scheme`` accepts:

    - ``"DIRECTED_SET_PARTITION"`` (default): any number of parts, each with a
      direction, as in IIT 4.0 (:func:`directed_set_partitions`).
    - ``"DIRECTED_BIPARTITION"``: two parts, severed in one direction, as in IIT
      3.0 (:func:`directed_bipartitions`).
    - ``"DIRECTED_BIPARTITION_CUT_ONE"``: only those in which one part is a single
      unit (:func:`directed_bipartitions_cut_one`).
    - ``"DIRECTED_BIPARTITION_SEQUENTIAL"``: only those that split the units at one
      point in their order (:func:`directed_bipartitions_sequential`).
    - ``"EDGE_CUT_ALL"``: any set of connections (:func:`all_edge_cuts`).
    - ``"EDGE_CUT_BIDIRECTIONAL"``: any set of pairs of units, severed in both
      directions (:func:`bidirectional_edge_cuts`).

    IIT 3.0 accepts only ``"DIRECTED_BIPARTITION"`` and
    ``"DIRECTED_BIPARTITION_CUT_ONE"``.

    To add a set, register a function that takes the unit indices of a system and
    the keyword argument ``unit_labels``, and returns or yields partitions such as
    :class:`~pyphi.models.partitions.DirectedBipartition` or
    :class:`~pyphi.models.partitions.EdgeCut` objects. Then set the option to its
    name. Registration applies only to the current process, so the new name cannot
    be used with ``config.infrastructure.parallel = True``.

    Notes
    -----
    Each partition must sever at least one connection. A system without partitions
    has φₛ = 0. This includes a single unit, unless the function yields a
    :class:`~pyphi.models.partitions.TotalCut` for it.

    Under IIT 4.0, the system must not be strongly connected after a partition: some
    part of it must have no outputs to the rest (Albantakis et al. 2023, Eqs.
    14-16). If your function can yield partitions that do not achieve this, set its
    attribute ``may_yield_non_disconnecting_cuts`` to True, and the search leaves
    them out.

    Examples
    --------
    Evaluate only the partitions that sever the outputs of one unit:

    >>> from pyphi import Direction, config, examples
    >>> from pyphi.models.partitions import DirectedBipartition
    >>> @system_partition_types.register("OUTPUTS_OF_ONE")
    ... def outputs_of_one(nodes, unit_labels=None):
    ...     for unit in nodes:
    ...         others = tuple(node for node in nodes if node != unit)
    ...         yield DirectedBipartition(
    ...             Direction.EFFECT, (unit,), others, unit_labels=unit_labels
    ...         )
    >>> with config.override({"iit.system_partition_scheme": "OUTPUTS_OF_ONE"}):
    ...     partition = examples.grid3_system().sia().partition
    >>> partition.from_units, partition.to_units
    ((2,), (0, 1))

    Remove it again:

    >>> del system_partition_types.store["OUTPUTS_OF_ONE"]
    """

    desc = "system partitions"

    def register(self, name):
        """Return a decorator that adds a set of partitions.

        Parameters
        ----------
        name : str
            The name to use in the configuration.

        Raises
        ------
        TypeError
            If the decorated function cannot be called as
            ``function(nodes, unit_labels=unit_labels)``.
        """
        from .protocols import SystemPartitionScheme

        def register_func(func):
            if not isinstance(func, SystemPartitionScheme):
                raise TypeError(
                    f"Cannot register {func!r} as system partition scheme "
                    f"{name!r}: object does not satisfy the "
                    f"SystemPartitionScheme Protocol (must be callable)."
                )
            _check_scheme_signature(
                func,
                ((0, 1),),
                f"system partition scheme {name!r}",
                "(nodes, unit_labels=None)",
                labels_by_keyword=True,
            )
            self.store[name] = func
            return func

        return register_func


system_partition_types = SystemPartitionRegistry()
"""The sets of partitions of a system, by name."""


def _bipartitions_to_directed_bipartitions(func):
    """Convert the pairs of parts that a function returns to partitions.

    Each partition severs the connections from the first part of a pair to the
    second. Its direction is always ``Direction.EFFECT``, which has no influence on
    the connections severed or on φ.
    """

    @functools.wraps(func)
    def wrapper(*args, unit_labels=None, **kwargs):
        bipartitions = func(*args, **kwargs)
        return [
            DirectedBipartition(
                Direction.EFFECT,
                bipartition[0],
                bipartition[1],
                unit_labels=unit_labels,
            )
            for bipartition in bipartitions
        ]

    return wrapper


@system_partition_types.register("DIRECTED_BIPARTITION")
@_bipartitions_to_directed_bipartitions
def directed_bipartitions(nodes):
    """Return the partitions that sever all connections from one part to the rest.

    There is one for each nonempty part that is not the whole system, 2ⁿ − 2 for n
    units. This is the set that IIT 3.0 uses. A single unit has none.

    Parameters
    ----------
    nodes : Sequence[int]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Returns
    -------
    list[DirectedBipartition]
        The partitions.
    """
    # Don't consider trivial partitions where one part is empty
    return directed_bipartition(nodes, nontrivial=True)


@system_partition_types.register("DIRECTED_BIPARTITION_CUT_ONE")
@_bipartitions_to_directed_bipartitions
def directed_bipartitions_cut_one(nodes):
    """Return the partitions that sever one unit's outputs to, or inputs from, the rest.

    These are the partitions of :func:`directed_bipartitions` in which one of the
    parts is a single unit.

    Parameters
    ----------
    nodes : Sequence[int]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Returns
    -------
    list[DirectedBipartition]
        The partitions.
    """
    return directed_bipartition_of_one(nodes)


@system_partition_types.register("DIRECTED_BIPARTITION_SEQUENTIAL")
def directed_bipartitions_sequential(
    nodes: Sequence[int],
    unit_labels: Any = None,
) -> list[DirectedBipartition]:
    """Return the partitions that split a system at one point in the order of its units.

    These are the partitions of :func:`directed_bipartitions` in which one of the
    parts comes entirely before the other. There are 2(n − 1) of them for n units.

    Parameters
    ----------
    nodes : Sequence[int]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Returns
    -------
    list[DirectedBipartition]
        The partitions.
    """
    # Use a list instead of generator for progress bar totals since it's linear
    # in the size of the system
    partitions: list[DirectedBipartition] = []
    nodes_t = tuple(nodes)
    for n in range(1, len(nodes_t)):
        part1, part2 = nodes_t[:n], nodes_t[n:]
        partitions.append(
            DirectedBipartition(Direction.EFFECT, part1, part2, unit_labels=unit_labels)
        )
        partitions.append(
            DirectedBipartition(Direction.EFFECT, part2, part1, unit_labels=unit_labels)
        )
    return partitions


def _cut_matrices(n, symmetric=False):
    """Yield every nonzero matrix of severed connections between ``n`` units.

    Parameters
    ----------
    n : int
        The number of units.
    symmetric : bool, optional
        Whether to sever each pair of units in both directions or in neither.

    Yields
    ------
    numpy.ndarray
        An ``n`` by ``n`` matrix with 1 for each severed connection and zeros on
        the diagonal.
    """
    repeat = n**2 - n
    if symmetric:
        repeat = repeat // 2
    mid = repeat // 2
    upper = np.triu_indices(n, k=1)
    lower = None if symmetric else np.tril_indices(n, k=-1)
    # Skip first all-zero combination since they are all zeros
    for combination in itertools.islice(product([0, 1], repeat=repeat), 1, None):
        cm = np.zeros((n, n), dtype=int)
        if symmetric:
            # Fill the upper triangle and mirror it: ``triu_indices`` and
            # ``tril_indices`` enumerate mirror-image cells at the same flat
            # position only for n <= 3, so assigning the same combination to
            # both would produce asymmetric matrices from n = 4 on.
            cm[upper] = combination
            cm += cm.T
        else:
            cm[upper] = combination[:mid]
            cm[lower] = combination[mid:]
        yield cm


@system_partition_types.register("EDGE_CUT_ALL")
def all_edge_cuts(
    unit_indices: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield every way to sever connections between the units of a system.

    The first partition severs all connections, including those of each unit to
    itself. The others sever one or more connections between different units.

    Under IIT 4.0, the search for the minimum partition leaves out those that keep
    the system strongly connected.

    Parameters
    ----------
    unit_indices : tuple[int, ...]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    EdgeCut
        A partition. There are :func:`num_edge_cuts` in total.
    """
    yield TotalCut(unit_indices, unit_labels=unit_labels)
    for cut_matrix in _cut_matrices(len(unit_indices)):
        yield EdgeCut(unit_indices, cut_matrix, unit_labels=unit_labels)


# Single-edge cuts need not disconnect the system, so SIA searches must
# filter these schemes' output to disconnecting cuts (IIT 4.0 Eqs. 14-16).
all_edge_cuts.may_yield_non_disconnecting_cuts = True  # pyright: ignore[reportAttributeAccessIssue]


def num_edge_cuts(n: int) -> int:
    """Return the number of partitions that :func:`all_edge_cuts` yields.

    This is 2 to the power n(n − 1) for n units.

    Parameters
    ----------
    n : int
        The number of units.
    """
    return 2 ** (n**2 - n)


@system_partition_types.register("EDGE_CUT_BIDIRECTIONAL")
def bidirectional_edge_cuts(
    unit_indices: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield every way to sever pairs of units in both directions.

    These are the partitions of :func:`all_edge_cuts` that sever a connection only
    together with the one in the opposite direction.

    Parameters
    ----------
    unit_indices : tuple[int, ...]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    EdgeCut
        A partition.
    """
    yield TotalCut(unit_indices, unit_labels=unit_labels)
    for cut_matrix in _cut_matrices(len(unit_indices), symmetric=True):
        yield EdgeCut(unit_indices, cut_matrix, unit_labels=unit_labels)


bidirectional_edge_cuts.may_yield_non_disconnecting_cuts = True  # pyright: ignore[reportAttributeAccessIssue]


_MAX_CACHED_PART_DIRECTIONS = 11
"""The largest number of parts for which the table of directions is cached whole.

All these tables together take about 3 MB.
"""


def _part_directions_chunk(n_parts: int, start: int, stop: int) -> NDArray[np.int8]:
    """Return the rows of :func:`_part_directions` for assignments ``start`` to ``stop``.

    Assignments are numbered in the order of
    ``itertools.product((0, 1, 2), repeat=n_parts)``. Consecutive ranges that cover
    ``[0, 3**n_parts)`` therefore give all of :func:`_part_directions` in order.
    """
    n_raw = stop - start
    if n_raw <= 0:
        return np.empty((0, n_parts), dtype=np.int8)
    assignments = np.empty((n_raw, n_parts), dtype=np.int8)
    rem = np.arange(start, stop, dtype=np.int64)
    for col in range(n_parts - 1, -1, -1):
        rem, digit = np.divmod(rem, 3)
        assignments[:, col] = digit
    keep = (assignments == Direction.CAUSE).any(axis=1) & (
        assignments == Direction.EFFECT
    ).any(axis=1)
    if start == 0:
        keep[0] = True
    return assignments[keep]


@functools.cache
def _part_directions(n_parts: int) -> NDArray[np.int8]:
    """Return the direction assignments that sever distinct connections.

    Parameters
    ----------
    n_parts : int
        The number of parts of a set partition.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(3**k − 2**(k + 1) + 2, k)`` of direction codes,
        in the order of ``itertools.product(Direction.all(), repeat=k)``.

    Notes
    -----
    A connection from a unit in part a to a unit in part b stays intact only
    when a's inputs alone are severed and b's outputs alone are severed. An
    assignment without both kinds of part therefore severs every connection
    between parts. The first such assignment (every part's inputs severed)
    stands for all of them; the assignments with both kinds of part sever
    pairwise different sets of connections.
    """
    result = _part_directions_chunk(n_parts, 0, 3**n_parts)
    result.setflags(write=False)
    return result


_register_cache(_FunctoolsCacheAdapter("partition.part_directions", _part_directions))


def _direction_chunks(
    n_parts: int, max_rows: int, *, cache_limit: int = _MAX_CACHED_PART_DIRECTIONS
) -> Iterator[NDArray[np.int8]]:
    """Yield the rows of :func:`_part_directions` in arrays of at most ``max_rows``.

    Up to ``cache_limit`` parts, the whole table is computed once and cached.
    """
    if n_parts <= cache_limit:
        directions = _part_directions(n_parts)
        for offset in range(0, len(directions), max_rows):
            yield directions[offset : offset + max_rows]
        return
    total_raw = 3**n_parts
    for start in range(0, total_raw, max_rows):
        chunk = _part_directions_chunk(n_parts, start, min(start + max_rows, total_raw))
        if len(chunk):
            yield chunk


@system_partition_types.register("DIRECTED_SET_PARTITION")
def directed_set_partitions(
    unit_indices: tuple[int, ...],
    unit_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield every partition of a system into parts with a direction for each part.

    The direction says whether the part's inputs from the other parts are severed,
    its outputs to them, or both. This is the set that IIT 4.0 uses (Albantakis et
    al. 2023, Eqs. 14-16). Each set of severed connections is given once.

    Parameters
    ----------
    unit_indices : tuple[int, ...]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.

    Yields
    ------
    EdgeCut
        A partition. For a single unit, the only one is the
        :class:`~pyphi.models.partitions.TotalCut`, which severs the unit's
        connection to itself. For larger systems, the total cut is included only
        if ``config.formalism.iit.system_partition_include_total`` is True.
    """
    n = len(unit_indices)
    if n == 1 or config.formalism.iit.system_partition_include_total:
        yield TotalCut(unit_indices, unit_labels=unit_labels)
    if n < 2:
        return

    # Keep about 2 MiB of integer matrices, or one matrix if larger.
    batch = max(1, 2**18 // (n * n))
    for blocks in combinatorics.set_partitions(range(n), nontrivial=True):
        owner = np.empty(n, dtype=np.intp)
        for i, block in enumerate(blocks):
            owner[block] = i
        separate = owner[:, None] != owner[None, :]
        for directions in _direction_chunks(len(blocks), batch):
            by_unit = directions[:, owner]
            outputs = by_unit != Direction.CAUSE
            inputs = by_unit != Direction.EFFECT
            matrices = separate & (outputs[:, :, None] | inputs[:, None, :])
            for matrix in matrices.astype(int):
                yield DirectedSetPartition(
                    unit_indices, matrix, set_partition=blocks, unit_labels=unit_labels
                )


def system_partitions(nodes, unit_labels=None, partition_scheme=None, filter_func=None):
    """Return the partitions of a system.

    Parameters
    ----------
    nodes : Sequence[int]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels to use when the partitions are displayed. By default, unit indices
        are shown.
    partition_scheme : str, optional
        Which partitions to return; :class:`SystemPartitionRegistry` lists the
        names. Defaults to ``config.formalism.iit.system_partition_scheme``.
    filter_func : Callable, optional
        A function of a partition that returns whether to keep it. By default, all
        are kept.

    Returns
    -------
    Iterable
        The partitions.
    """
    partition_scheme = fallback(
        partition_scheme, config.formalism.iit.system_partition_scheme
    )
    partitions = system_partition_types[partition_scheme](nodes, unit_labels=unit_labels)
    if filter_func is not None:
        return filter(filter_func, partitions)
    return partitions
