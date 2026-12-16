# partition.py
"""Utilities for generating partitions."""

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

# TODO: move purely combinatorial functions to `combinatorics`


@cache()
def bipartition_indices(N: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return indices for undirected bipartitions of a sequence.

    Parameters
    ----------
    N : int
        The length of the sequence.

    Returns
    -------
    list
        A list of tuples containing the indices for each of the two parts.

    Examples
    --------
    >>> N = 3
    >>> bipartition_indices(N)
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


# TODO? rename to `bipartitions`
def bipartition(seq: Sequence, nontrivial: bool = False) -> list[tuple[tuple, tuple]]:
    """Return a list of bipartitions for a sequence.

    Parameters
    ----------
    seq : Sequence
        The sequence to partition.
    nontrivial : bool, optional
        If ``True``, omit the first bipartition (the one with an empty part).

    Returns
    -------
    list[tuple[tuple, tuple]]
        A list of tuples containing each of the two parts.

    Examples
    --------
    >>> bipartition((1,2,3))
    [((), (1, 2, 3)), ((1,), (2, 3)), ((2,), (1, 3)), ((1, 2), (3,))]
    """
    bipartitions = [
        (tuple(seq[i] for i in part0_idx), tuple(seq[j] for j in part1_idx))
        for part0_idx, part1_idx in bipartition_indices(len(seq))
    ]
    if nontrivial:
        return bipartitions[1:]
    return bipartitions


@cache()
def directed_bipartition_indices(
    N: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return indices for directed bipartitions of a sequence.

    Parameters
    ----------
    N : int
        The length of the sequence.

    Returns
    -------
    list
        A list of tuples containing the indices for each of the two parts.

    Examples
    --------
    >>> N = 3
    >>> directed_bipartition_indices(N)  # doctest: +NORMALIZE_WHITESPACE
        [((), (0, 1, 2)),
         ((0,), (1, 2)),
         ((1,), (0, 2)),
         ((0, 1), (2,)),
         ((2,), (0, 1)),
         ((0, 2), (1,)),
         ((1, 2), (0,)),
         ((0, 1, 2), ())]
    """
    indices = bipartition_indices(N)
    # Reverse each bipartition to create directed versions
    # Type annotation: tuple slicing [::-1] creates proper 2-element tuples
    reversed_indices: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
        (idx[1], idx[0]) for idx in indices[::-1]
    ]
    return indices + reversed_indices


# TODO? [optimization] optimize this to use indices rather than nodes
def directed_bipartition(
    seq: Sequence, nontrivial: bool = False
) -> list[tuple[tuple, tuple]]:
    """Return a list of directed bipartitions for a sequence.

    Parameters
    ----------
    seq : Sequence
        The sequence to partition.
    nontrivial : bool, optional
        If ``True``, omit the two bipartitions that have an empty part (the
        first and last).

    Returns
    -------
    list[tuple[tuple, tuple]]
        A list of tuples containing each of the two parts.

    Examples
    --------
    >>> directed_bipartition((1, 2, 3))  # doctest: +NORMALIZE_WHITESPACE
        [((), (1, 2, 3)),
         ((1,), (2, 3)),
         ((2,), (1, 3)),
         ((1, 2), (3,)),
         ((3,), (1, 2)),
         ((1, 3), (2,)),
         ((2, 3), (1,)),
         ((1, 2, 3), ())]
    """
    bipartitions = [
        (tuple(seq[i] for i in part0_idx), tuple(seq[j] for j in part1_idx))
        for part0_idx, part1_idx in directed_bipartition_indices(len(seq))
    ]
    if nontrivial:
        # The first and last partitions have a part that is empty; skip them.
        # NOTE: This depends on the implementation of
        # `directed_partition_indices`.
        return bipartitions[1:-1]
    return bipartitions


def bipartition_of_one(seq):
    """Generate bipartitions where one part contains exactly one element.

    Parameters
    ----------
    seq : Iterable
        Sequence to partition.

    Yields
    ------
    tuple[tuple, tuple]
        Bipartitions ``(single, remainder)`` covering all elements of ``seq``.
    """
    seq = list(seq)
    for i, elt in enumerate(seq):
        yield ((elt,), tuple(seq[:i] + seq[(i + 1) :]))


def reverse_elements(seq):
    """Yield each element of ``seq`` reversed."""
    for elt in seq:
        yield elt[::-1]


def directed_bipartition_of_one(seq):
    """Generate directed bipartitions where one part is of length 1.

    Parameters
    ----------
    seq : Iterable
        The sequence to partition.

    Returns
    -------
    Iterator[tuple[tuple, tuple]]
        An iterator over each ``(single, remainder)`` bipartition and its
        reverse. Bipartitions with an empty part are excluded, so a
        single-element sequence yields nothing.

    Examples
    --------
    >>> partitions = directed_bipartition_of_one((1, 2, 3))
    >>> list(partitions)  # doctest: +NORMALIZE_WHITESPACE
        [((1,), (2, 3)),
         ((2,), (1, 3)),
         ((3,), (1, 2)),
         ((2, 3), (1,)),
         ((1, 3), (2,)),
         ((1, 2), (3,))]
    >>> list(directed_bipartition_of_one((1,)))
    []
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
    """Return indices for directed tripartitions of a sequence.

    Parameters
    ----------
    N : int
        The length of the sequence.

    Returns
    -------
    list[tuple]
        A list of tuples containing the indices for each partition.

    Examples
    --------
    >>> N = 1
    >>> directed_tripartition_indices(N)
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
    """Generator over all directed tripartitions of a sequence.

    Parameters
    ----------
    seq : Sequence
        A sequence.

    Yields
    ------
    tuple[tuple, tuple, tuple]
        A tripartition of ``seq``.

    Examples
    --------
    >>> seq = (2, 5)
    >>> list(directed_tripartition(seq))  # doctest: +NORMALIZE_WHITESPACE
        [((2, 5), (), ()),
         ((2,), (5,), ()),
         ((2,), (), (5,)),
         ((5,), (2,), ()),
         ((), (2, 5), ()),
         ((), (2,), (5,)),
         ((5,), (), (2,)),
         ((), (5,), (2,)),
         ((), (), (2, 5))]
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
        for v in _f(mu - 1, nu - 1, (mu + sigma) % 2, n, a, k, collection):
            yield v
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
            for v in _b(mu, nu - 1, 0, n, a, k, collection):
                yield v
        else:
            for v in _f(mu, nu - 1, 0, n, a, k, collection):
                yield v
        while a[nu] > 0:
            a[nu] = a[nu] - 1
            if (a[nu] + sigma) % 2 == 1:
                for v in _b(mu, nu - 1, 0, n, a, k, collection):
                    yield v
            else:
                for v in _f(mu, nu - 1, 0, n, a, k, collection):
                    yield v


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
            for v in _f(mu, nu - 1, 0, n, a, k, collection):
                yield v
        else:
            for v in _b(mu, nu - 1, 0, n, a, k, collection):
                yield v
        while a[nu] < mu - 1:
            a[nu] = a[nu] + 1
            if (a[nu] + sigma) % 2 == 1:
                for v in _f(mu, nu - 1, 0, n, a, k, collection):
                    yield v
            else:
                for v in _b(mu, nu - 1, 0, n, a, k, collection):
                    yield v
        if (mu + sigma) % 2 == 1:
            a[nu - 1] = 0
        else:
            a[mu] = 0
    if mu == 2:
        yield _visit(n, a, k, collection)
    else:
        for v in _b(mu - 1, nu - 1, (mu + sigma) % 2, n, a, k, collection):
            yield v


def k_partitions(collection, k):
    """Generate all ``k``-partitions of a collection.

    Uses Knuth's algorithm for set partitions into exactly ``k`` blocks.

    Examples
    --------
    >>> list(k_partitions(range(3), 2))
    [[[0, 1], [2]], [[0], [1, 2]], [[0, 2], [1]]]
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
    """Reject a scheme whose signature cannot accept the registry's call shape.

    Uses :func:`inspect.signature` binding as a static check — the scheme is
    not called. Callables whose signature cannot be introspected are accepted,
    since nothing can be proven about them.
    """
    try:
        sig = inspect.signature(func)
        # A bipartition wrapper consumes node_labels before calling the
        # underlying generator. Its public signature hides that keyword.
        dispatch = inspect.signature(func, follow_wrapped=False)
    except (TypeError, ValueError):
        return
    try:
        sig.bind(*dummy_args)
        if labels_by_keyword:
            dispatch.bind(*dummy_args, node_labels=None)
        else:
            dispatch.bind(*dummy_args, None)
    except TypeError as err:
        raise TypeError(
            f"Cannot register {func!r} as {what}: its signature {sig} does "
            f"not accept a {expected} call: {err}"
        ) from err


class PartitionRegistry(Registry):
    """Storage for mechanism-level partition schemes registered with PyPhi.

    Schemes registered here yield mechanism-level partitions
    (:class:`pyphi.protocols.MechanismPartition` instances) for each
    (mechanism, purview) pair. Used by ``System.find_mip`` to enumerate
    partitions during MIP search.

    A scheme accepts ``(mechanism, purview)`` with an optional third
    positional argument for node labels. Try a local registry before
    registering the scheme on ``partition_types`` and selecting it with
    ``pyphi.config["iit.mechanism_partition_scheme"]``.

    Examples
    --------
    >>> registry = PartitionRegistry()
    >>> @registry.register('NONE')
    ... def no_partitions(mechanism, purview, node_labels=None):
    ...     return []
    >>> registry['NONE']((0,), (1,), None)
    []
    """

    desc = "distinction partitions"

    def register(self, name):
        """Decorator that validates and registers a partition scheme."""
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
                "(mechanism, purview, node_labels=None)",
            )
            self.store[name] = func
            return func

        return register_func


partition_types = PartitionRegistry()


def mechanism_partitions(mechanism, purview, node_labels=None):
    """Return a generator over all mechanism-purview partitions, based on the
    current configuration.
    """
    func = partition_types[config.formalism.iit.mechanism_partition_scheme]
    return func(mechanism, purview, node_labels)


@partition_types.register("JOINT_BIPARTITION")
def joint_bipartitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[JointBipartition]:
    r"""Return a generator of all φ bipartitions of a mechanism over a purview.

    Excludes all bipartitions where one half is entirely empty, *e.g*::

         A     ∅
        ─── ✕ ───
         B     ∅

    is not valid, but ::

         A     ∅
        ─── ✕ ───
         ∅     B

    is.

    Parameters
    ----------
    mechanism : tuple[int]
        The mechanism to partition.
    purview : tuple[int]
        The purview to partition.
    node_labels : NodeLabels or None
        Labels for the nodes, attached to each bipartition and its parts and
        used when they are displayed. If ``None`` (the default), node indices
        are displayed.

    Yields
    ------
    JointBipartition
        Each bipartition, rendered as ``mech0/purview0 × mech1/purview1``
        (∅ denotes an empty set).

    Examples
    --------
    >>> from pyphi.models.partitions import concise_partition
    >>> mechanism = (0,)
    >>> purview = (2, 3)
    >>> for partition in joint_bipartitions(mechanism, purview):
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
                Part(n[0], d[0], node_labels=node_labels),
                Part(n[1], d[1], node_labels=node_labels),
                node_labels=node_labels,
            )


@partition_types.register("WEDGE_TRIPARTITION")
def wedge_tripartitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[JointTripartition]:
    """Return an iterator over all wedge partitions.

    These are partitions which strictly split the mechanism and allow a subset
    of the purview to be split into a third partition, e.g.::

         A     B     ∅
        ─── ✕ ─── ✕ ───
         B     C     D

    See ``config.formalism.iit.mechanism_partition_scheme`` for more information.

    Parameters
    ----------
    mechanism : tuple[int]
        A mechanism.
    purview : tuple[int]
        A purview.
    node_labels : NodeLabels or None
        Labels for the nodes, attached to each tripartition and its parts and
        used when they are displayed. If ``None`` (the default), node indices
        are displayed.

    Yields
    ------
    JointTripartition
        All unique tripartitions of this mechanism and purview.
    """
    numerators = bipartition(mechanism)
    denominators = directed_tripartition(purview)

    yielded = set()

    def valid(factoring):
        """Return whether the factoring should be considered."""
        # pylint: disable=too-many-boolean-expressions
        numerator, denominator = factoring
        return (
            (numerator[0] or denominator[0])
            and (numerator[1] or denominator[1])
            and (
                (numerator[0] and numerator[1])
                or not denominator[0]
                or not denominator[1]
            )
        )

    for n, d in filter(valid, product(numerators, denominators)):
        # Normalize order of parts to remove duplicates.
        tripart = JointTripartition(
            Part(n[0], d[0], node_labels=node_labels),
            Part(n[1], d[1], node_labels=node_labels),
            Part((), d[2], node_labels=node_labels),
            node_labels=node_labels,
        ).normalize()

        def nonempty(part):
            """Check that the part is not empty."""
            return part.mechanism or part.purview

        def compressible(tripart):
            """Check if the tripartition can be transformed into a causally
            equivalent partition by combing two of its parts; e.g., A/∅ × B/∅ ×
            ∅/CD is equivalent to AB/∅ × ∅/CD so we don't include it.
            """
            pairs = [
                (tripart[0], tripart[1]),
                (tripart[0], tripart[2]),
                (tripart[1], tripart[2]),
            ]
            for x, y in pairs:
                if (
                    nonempty(x)
                    and nonempty(y)
                    and (x.mechanism + y.mechanism == () or x.purview + y.purview == ())
                ):
                    return True
            return False

        if not compressible(tripart) and tripart not in yielded:
            yielded.add(tripart)
            yield tripart


@partition_types.register("JOINT_PARTITION_ALL")
def all_joint_partitions(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[JointPartition]:
    """Return all possible partitions of a mechanism and purview.

    Partitions can consist of any number of parts.

    Parameters
    ----------
    mechanism : tuple[int]
        A mechanism.
    purview : tuple[int]
        A purview.
    node_labels : NodeLabels or None
        Labels for the nodes, attached to each partition and its parts and
        used when they are displayed. If ``None`` (the default), node indices
        are displayed.

    Yields
    ------
    JointPartition
        A partition of this mechanism and purview into ``k`` parts. Each
        induced edge cut is yielded exactly once: structurally distinct
        part assignments that sever the same mechanism-purview edges (for
        example, the complete cut written as one mechanism part or as
        several, each over an empty purview) describe the same physical
        partition and produce the same partitioned repertoire, so only
        the first-generated form is yielded.
    """
    mechanism, purview = tuple(mechanism), tuple(purview)
    if not mechanism or not purview:
        return

    # The same immutable blocks occur in many permutations. Keep the
    # cache local to this enumeration so it can never mix node labels.
    @functools.lru_cache(maxsize=1024)
    def pair(m, p):
        return Part(m, p, node_labels=node_labels)

    # An unsplit mechanism can only occur in the complete cut.
    yield JointPartition(pair(mechanism, ()), pair((), purview), node_labels=node_labels)
    # At most one mechanism block may have no purview. Prune the
    # recursion before it generates any larger partitions.
    for partition in combinatorics.set_partitions(
        mechanism, nontrivial=True, max_blocks=len(purview) + 1
    ):
        k = len(partition)
        blocks = (*map(tuple, partition), ())
        for assignment in _joint_assignments(purview, k):
            yield JointPartition(*map(pair, blocks, assignment), node_labels=node_labels)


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
    """Represents the partition that completely separates mechanism and purview."""


def complete_joint_partition(mechanism, purview):
    """Return the partition that disconnects mechanism and purview entirely.

    Parameters
    ----------
    mechanism : tuple[int]
        Mechanism indices.
    purview : tuple[int]
        Purview indices.

    Returns
    -------
    CompleteJointPartition
        Partition with empty cross-connections.
    """
    n_parts = len(next(mechanism_partitions(mechanism, purview)))
    parts = [Part((), ())] * (n_parts - 2) + [Part((), purview), Part(mechanism, ())]
    return CompleteJointPartition(*parts)


class AtomicJointPartition(JointPartition):
    """Represents the partition that separates all inter-element connections."""


def atomic_joint_partition(elements):
    """Return the partition that isolates every element.

    Parameters
    ----------
    elements : Iterable[int]
        Elements to separate.

    Returns
    -------
    AtomicJointPartition
        Partition where each element is its own part.
    """
    return AtomicJointPartition(*[Part((elt,), (elt,)) for elt in elements])


# System partitions
# ~~~~~~~~~~~~~~~~~


class SystemPartitionRegistry(Registry):
    """Storage for system-level partition schemes registered with PyPhi.

    Schemes registered here yield system-level partitions
    (:class:`pyphi.protocols.SystemPartitionLike` instances) for a set of
    nodes. Used by SIA computations to enumerate cuts of the full system.

    A scheme accepts a sequence of nodes and an optional ``node_labels``
    keyword. Try a local registry before registering the scheme on
    ``system_partition_types`` and selecting it with
    ``pyphi.config["iit.system_partition_scheme"]``.

    Examples
    --------
    >>> registry = SystemPartitionRegistry()
    >>> @registry.register('NONE')
    ... def no_partitions(nodes, node_labels=None):
    ...     return []
    >>> registry['NONE']((0, 1), node_labels=None)
    []
    """

    desc = "system partitions"

    def register(self, name):
        """Decorator that validates and registers a system partition scheme."""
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
                "(nodes, node_labels=None)",
                labels_by_keyword=True,
            )
            self.store[name] = func
            return func

        return register_func


system_partition_types = SystemPartitionRegistry()


def _bipartitions_to_directed_bipartitions(func):
    """Wrap a bipartition generator to yield ``DirectedBipartition`` objects.

    Each plain bipartition tuple is wrapped with ``Direction.EFFECT``.  IIT 3.0
    system partitions are symmetric with respect to causal direction, so the
    default direction has no effect on phi values.
    """

    @functools.wraps(func)
    def wrapper(*args, node_labels=None, **kwargs):
        bipartitions = func(*args, **kwargs)
        return [
            DirectedBipartition(
                Direction.EFFECT,
                bipartition[0],
                bipartition[1],
                node_labels=node_labels,
            )
            for bipartition in bipartitions
        ]

    return wrapper


@system_partition_types.register("DIRECTED_BIPARTITION")
@_bipartitions_to_directed_bipartitions
def directed_bipartitions(nodes):
    """Yield every nontrivial directed bipartition of the given nodes."""
    # Don't consider trivial partitions where one part is empty
    return directed_bipartition(nodes, nontrivial=True)


@system_partition_types.register("DIRECTED_BIPARTITION_CUT_ONE")
@_bipartitions_to_directed_bipartitions
def directed_bipartitions_cut_one(nodes):
    """Yield directed bipartitions where one part has a single node."""
    return directed_bipartition_of_one(nodes)


@system_partition_types.register("DIRECTED_BIPARTITION_SEQUENTIAL")
def directed_bipartitions_sequential(
    nodes: Sequence[int],
    node_labels: Any = None,
) -> list[DirectedBipartition]:
    """Yield directed bipartitions by linearly splitting the node sequence.

    Produces ``2 * (n - 1)`` partitions for ``n`` nodes: each split point
    in ``range(1, n)`` yields one partition and its complement.
    """
    # Use a list instead of generator for progress bar totals since it's linear
    # in the size of the system
    partitions: list[DirectedBipartition] = []
    nodes_t = tuple(nodes)
    for n in range(1, len(nodes_t)):
        part1, part2 = nodes_t[:n], nodes_t[n:]
        partitions.append(
            DirectedBipartition(Direction.EFFECT, part1, part2, node_labels=node_labels)
        )
        partitions.append(
            DirectedBipartition(Direction.EFFECT, part2, part1, node_labels=node_labels)
        )
    return partitions


def _cut_matrices(n, symmetric=False):
    """Generate binary cut matrices for ``n`` nodes.

    Parameters
    ----------
    n : int
        Number of nodes.
    symmetric : bool, optional
        Whether to enforce symmetry (bidirectional cuts).

    Yields
    ------
    np.ndarray
        ``n x n`` binary matrices encoding disconnections. The all-zero matrix
        (no disconnection) is skipped.
    """
    repeat = n**2 - n
    if symmetric:
        repeat = repeat // 2
    mid = repeat // 2
    # Skip first all-zero combination since they are all zeros
    for combination in itertools.islice(product([0, 1], repeat=repeat), 1, None):
        cm = np.zeros([n, n], dtype=int)
        if symmetric:
            # Fill the upper triangle and mirror it: ``triu_indices`` and
            # ``tril_indices`` enumerate mirror-image cells at the same flat
            # position only for n <= 3, so assigning the same combination to
            # both would produce asymmetric matrices from n = 4 on.
            cm[np.triu_indices(n, k=1)] = combination
            cm += cm.T
        else:
            cm[np.triu_indices(n, k=1)] = combination[:mid]
            cm[np.tril_indices(n, k=-1)] = combination[mid:]
        yield cm


@system_partition_types.register("EDGE_CUT_ALL")
def all_edge_cuts(
    node_indices: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield every edge cut on the given nodes (with the complete cut)."""
    yield TotalCut(node_indices, node_labels=node_labels)
    for cut_matrix in _cut_matrices(len(node_indices)):
        yield EdgeCut(node_indices, cut_matrix, node_labels=node_labels)


# Single-edge cuts need not disconnect the system, so SIA searches must
# filter these schemes' output to disconnecting cuts (IIT 4.0 Eqs. 14-16).
all_edge_cuts.may_yield_non_disconnecting_cuts = True  # pyright: ignore[reportAttributeAccessIssue]


def num_edge_cuts(n: int) -> int:
    """Return the number of possible edge cuts on ``n`` nodes."""
    return 2 ** (n**2 - n)


@system_partition_types.register("EDGE_CUT_BIDIRECTIONAL")
def bidirectional_edge_cuts(
    node_indices: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield every bidirectional (symmetric) edge cut on the given nodes."""
    yield TotalCut(node_indices, node_labels=node_labels)
    for cut_matrix in _cut_matrices(len(node_indices), symmetric=True):
        yield EdgeCut(node_indices, cut_matrix, node_labels=node_labels)


bidirectional_edge_cuts.may_yield_non_disconnecting_cuts = True  # pyright: ignore[reportAttributeAccessIssue]


_MAX_CACHED_PART_DIRECTIONS = 11
"""Largest block count whose direction tables are cached in full (~15 MB total)."""


def _part_directions_chunk(n_parts: int, start: int, stop: int) -> NDArray[np.int8]:
    """Decode raw base-3 direction assignments in ``[start, stop)`` and filter.

    Raw indices follow the exact lexicographic order of
    ``itertools.product((0, 1, 2), repeat=n_parts)``, so concatenating chunks
    covering ``[0, 3**n_parts)`` reproduces :func:`_part_directions` in order.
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


def _direction_chunks(
    n_parts: int, max_rows: int, *, cache_limit: int = _MAX_CACHED_PART_DIRECTIONS
) -> Iterator[NDArray[np.int8]]:
    """Yield distinct direction assignments for ``n_parts`` in bounded chunks."""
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
    node_indices: tuple[int, ...],
    node_labels: Any = None,
) -> Iterable[EdgeCut]:
    """Yield each distinct directed set partition in first-occurrence order.

    A pair retains both directions exactly when it belongs to the same
    block, so different set partitions never duplicate one another.
    Within each partition, use the same distinct assignments as the
    vectorized system search. Generate a bounded batch of matrices at
    a time, without retaining the cuts already yielded.
    """
    n = len(node_indices)
    if n == 1 or config.formalism.iit.system_partition_include_total:
        yield TotalCut(node_indices, node_labels=node_labels)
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
                    node_indices, matrix, set_partition=blocks, node_labels=node_labels
                )


def system_partitions(nodes, node_labels=None, partition_scheme=None, filter_func=None):
    """Return the currently configured system partitions for the given nodes."""
    partition_scheme = fallback(
        partition_scheme, config.formalism.iit.system_partition_scheme
    )
    partitions = system_partition_types[partition_scheme](nodes, node_labels=node_labels)
    if filter_func is not None:
        return filter(filter_func, partitions)
    return partitions
