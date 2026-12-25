import pickle
from collections.abc import Hashable
from functools import partial
from itertools import tee as _tee

import numpy as np
from hypothesis import assume
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from pyphi.substrate import Substrate
from pyphi.system import System


def example_budget(local: int) -> int:
    """Honor the nightly profile while preserving small per-test smoke budgets."""
    if settings.get_current_profile_name() == "nightly":
        return settings.default.max_examples
    return local


class PrettyIter:
    """An iterator that displays its contents."""

    def __init__(self, values):
        self._values, _repr = _tee(values, 2)
        self._repr = list(_repr)
        self._iter = iter(self._values)

    def __iter__(self):
        return self._iter

    def __next__(self):
        return next(self._iter)

    def __repr__(self):
        return f"iter({self._repr!r})"


def everything_except(*excluded_types):
    return (
        st.from_type(type)
        .flatmap(st.from_type)
        .filter(lambda x: not isinstance(x, excluded_types))
    )


def anything():
    return everything_except()


def finite_floats(min_value=None, max_value=None):
    return st.floats(
        min_value=min_value,
        max_value=max_value,
        allow_nan=False,
        allow_infinity=False,
        width=64,
    )


@composite
def anything_comparable(draw):
    example = draw(anything())
    try:
        assume(example == example)  # noqa: PLR0124
    except Exception:
        assume(False)
    return example


@composite
def anything_pickleable(draw):
    example = draw(anything())
    try:
        assume(example == pickle.loads(pickle.dumps(example)))
    except Exception:
        assume(False)
    return example


@composite
def anything_pickleable_and_hashable(draw):
    example = draw(anything())
    try:
        assume(
            isinstance(example, Hashable)
            and example == pickle.loads(pickle.dumps(example))
        )
    except Exception:
        assume(False)
    return example


@composite
def list_and_index(draw, elements):
    items = draw(st.lists(elements))
    n = len(items)
    index = draw(st.integers(min_value=0, max_value=(n - 1) if n else 0))
    return (items, index)


def iterable_or_list(elements):
    return st.iterables(elements) | st.iterables(elements)


def tee(iterable, n=2):
    return tuple(map(PrettyIter, _tee(iterable, n)))


def teed(strategy, n=2):
    return strategy.map(partial(tee, n=n))


# ============================================================================
# PyPhi-specific strategies for property-based invariant testing
# ============================================================================
#
# Draw the law itself so that Hypothesis can shrink individual probabilities
# and edges. Dyadic entries give exact products on the small systems here.
BINARY_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
POSITIVE_LEVELS = (0.5, 0.25, 0.75, 0.125, 0.875)


def binary_state(n):
    return st.tuples(*([st.integers(0, 1)] * n))


@composite
def unit_subset(draw, units, *, allow_empty=False):
    """Draw a subset in the supplied unit order, including noncontiguous sets."""
    mask = draw(st.integers(0 if allow_empty else 1, (1 << len(units)) - 1))
    return tuple(unit for i, unit in enumerate(units) if mask & (1 << i))


@composite
def binary_transition(
    draw, min_size=2, max_size=3, *, fully_connected=True, levels=BINARY_LEVELS
):
    """Draw a substrate and a transition with positive joint probability.

    For each target, draw one probability per configuration of its parents.
    Replicating those entries over nonparents makes the declared connectivity
    valid even with no parents. A single predecessor witnesses reachability
    of the entire outcome, including deterministic transitions.
    """
    n = draw(st.integers(min_size, max_size))
    units = tuple(range(n))
    tpm = np.empty((1 << n, n))
    cm = np.zeros((n, n), dtype=int)
    rows = np.arange(len(tpm))
    for target in units:
        parents = (
            units if fully_connected else draw(unit_subset(units, allow_empty=True))
        )
        cm[list(parents), target] = 1
        size = 1 << len(parents)
        law = draw(st.lists(st.sampled_from(levels), min_size=size, max_size=size))
        index = np.zeros_like(rows)
        for bit, parent in enumerate(parents):
            index |= ((rows >> parent) & 1) << bit
        tpm[:, target] = np.asarray(law)[index]
    before = draw(binary_state(n))
    row = sum(x << i for i, x in enumerate(before))
    after = tuple(int(p) if p in (0, 1) else draw(st.integers(0, 1)) for p in tpm[row])
    return Substrate(tpm, cm=cm), before, after


@composite
def small_system(
    draw, min_size=2, max_size=3, *, fully_connected=True, levels=BINARY_LEVELS
):
    """A reachable binary system with validation enabled by the caller."""
    substrate, _, state = draw(
        binary_transition(
            min_size, max_size, fully_connected=fully_connected, levels=levels
        )
    )
    return System(substrate, state)


@composite
def mechanism_purview_pair(draw, system, allow_empty=False):
    """Draw two independently shrinking subsets of a system's units."""
    units = system.unit_indices
    return draw(unit_subset(units, allow_empty=allow_empty)), draw(unit_subset(units))


# Seeded random substrates for metamorphic and differential tests ----------

_LETTERS = "ABCDEFGH"


def random_substrate(seed, n, *, p_edge=0.6, alphabet=None, labels=False, extreme=0.0):
    """A random substrate whose TPM depends only on the edges of its cm.

    Each unit's next-state distribution comes from a table keyed by the
    states of its inputs, so the TPM agrees with the connectivity matrix.
    ``alphabet`` gives per-unit state counts (binary when None). ``extreme``
    is the fraction of table entries drawn near 0 or 1 (binary units) or
    concentrated on one state (k-ary units), which makes systems with
    φₛ > 0 more common. Deterministic in ``seed``.
    """
    rng = np.random.default_rng(seed)
    alphabet = tuple(alphabet) if alphabet is not None else (2,) * n
    if len(alphabet) != n:
        raise ValueError("alphabet needs one entry per unit")
    cm = (rng.random((n, n)) < p_edge).astype(int)
    factors = []
    for j in range(n):
        inputs = [i for i in range(n) if cm[i, j]]
        table = {}
        factor = np.zeros((*alphabet, alphabet[j]))
        for state in np.ndindex(*alphabet):
            key = tuple(state[i] for i in inputs)
            if key not in table:
                table[key] = _random_distribution(rng, alphabet[j], extreme)
            factor[state] = table[key]
        factors.append(factor)
    return Substrate(
        marginals=factors,
        state_space=tuple(tuple(range(k)) for k in alphabet),
        cm=cm,
        unit_labels=tuple(_LETTERS[:n]) if labels else None,
    )


def _random_distribution(rng, k, extreme):
    if rng.random() < extreme:
        if k == 2:
            p = rng.uniform(0.0, 0.05) if rng.random() < 0.5 else rng.uniform(0.95, 1.0)
            return np.array([1 - p, p])
        d = np.full(k, 0.02 / (k - 1))
        d[rng.integers(k)] = 0.98
        return d
    if k == 2:
        p = rng.uniform(0.05, 0.95)
        return np.array([1 - p, p])
    return rng.dirichlet(np.ones(k))


def permute_substrate(substrate, p):
    """The substrate with its units reordered: new unit i is old unit p[i]."""
    p = tuple(int(i) for i in p)
    n = substrate.size
    tpm = substrate.factored_tpm
    return Substrate(
        marginals=[np.transpose(np.asarray(tpm.factor(old)), (*p, n)) for old in p],
        state_space=tuple(tuple(tpm.state_space[old]) for old in p),
        cm=np.asarray(substrate.cm)[np.ix_(p, p)],
        unit_labels=tuple(substrate.unit_labels.labels[old] for old in p),
    )


def permute_state(state, p):
    """A state of the original substrate, read in the permuted unit order."""
    return tuple(state[old] for old in p)


def permute_units(units, p):
    """Indices of the original substrate, as indices of the permuted one."""
    position = {old: new for new, old in enumerate(p)}
    return tuple(sorted(position[u] for u in units))
