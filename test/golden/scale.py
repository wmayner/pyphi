"""Shared inputs and measured calls for large-system checks and ASV."""

from functools import partial
from unittest.mock import patch

import numpy as np

from pyphi import CESScope
from pyphi import Substrate
from pyphi import System
from pyphi import analyze
from pyphi import config
from pyphi.conf import presets
from pyphi.macro import MacroUnit
from pyphi.macro import coarse_grain
from pyphi.macro import macro_tpms
from pyphi.relations import AnalyticalRelations
from test.example_substrates import majority_ring_substrate
from test.example_substrates import noisy_copy_ring


def sparse_ring(n: int, noise: float = 0.05) -> Substrate:
    """Sparse N-unit directed noisy-copy ring (in-degree 2: self + predecessor)."""
    factors = []
    parents_list = []
    p_hi = 1.0 - noise
    p_lo = noise
    for i in range(n):
        pred = (i - 1) % n
        parents = tuple(sorted((pred, i)))
        parents_list.append(parents)
        bit = np.indices((2, 2))[parents.index(pred)]
        on = np.where(bit, p_hi, p_lo)
        factors.append(np.stack((1.0 - on, on), axis=-1))
    return Substrate.from_factors(
        factors,
        parents=parents_list,
        node_labels=tuple(f"u{i}" for i in range(n)),
    )


def pair_ring_substrate(n: int, k: float = 4.0) -> Substrate:
    """Ring of ``n // 2`` strongly coupled pairs with weak inter-pair links."""
    factors = []
    parents_list = []
    for i in range(n):
        partner = i ^ 1
        neighbor = (i + 2) % n if i % 2 == 1 else (i - 2) % n
        parents = tuple(sorted({i, partner, neighbor}))
        parents_list.append(parents)
        table = np.zeros((2,) * len(parents) + (2,), dtype=np.float64)
        for idx in np.ndindex((2,) * len(parents)):
            state_map = dict(zip(parents, idx, strict=True))
            logit = k * (
                state_map[partner] + 0.5 * state_map[i] + 0.3 * state_map[neighbor] - 0.9
            )
            p1 = 1.0 / (1.0 + np.exp(-logit))
            table[(*idx, 0)] = 1.0 - p1
            table[(*idx, 1)] = p1
        factors.append(table)
    return Substrate.from_factors(factors, parents=parents_list)


def pair_units(n):
    return tuple(
        MacroUnit((i, i + 1), 1, coarse_grain(2, on_counts={2})) for i in range(0, n, 2)
    )


def one_step_tpms(substrate, units, history):
    """Guard against allocating a 32 GiB transition matrix at 16 units."""

    def forbid_dense(*_args, **_kwargs):
        raise AssertionError("one micro update must bypass the dense transition matrix")

    with patch("pyphi.macro.tpm._full_transition_matrix", forbid_dense):
        return macro_tpms(substrate, units, history)


SCALE_CASES = ("macro_pairs", "compact_scope", "near_tie", "composition")


def scale_case(name):
    """Build a fresh workload, leaving substrate construction outside the timer."""
    if name == "macro_pairs":
        compute = partial(
            one_step_tpms, pair_ring_substrate(16), pair_units(16), ((0,) * 16,)
        )
    elif name == "compact_scope":
        compute = partial(
            analyze,
            sparse_ring(64, noise=0.0),
            (0,) * 64,
            compute="distinctions",
            scope=CESScope.up_to_order(1),
            congruent=False,
        )
    elif name == "near_tie":
        substrate, state = noisy_copy_ring(5, 1e-13)

        def compute():
            return System(substrate, state).sia()
    elif name == "composition":
        # Time resolution of 3,234,816 distinct combinations in isolation.
        with config.override(
            **presets.iit4_2026, parallel=False, progress_bars=False, precision=13
        ):
            system = System(majority_ring_substrate(5, beta=0.3), (0,) * 5)
            specified = system.sia().system_state
            raw = system.distinctions()

        def compute():
            with config.override(
                **presets.iit4_2026, parallel=False, progress_bars=False, precision=13
            ):
                resolved = raw.resolve_congruence(specified)
                return resolved, AnalyticalRelations(resolved).sum_phi()
    else:
        raise ValueError(name)

    def run():
        with config.override(
            **presets.iit4_2026,
            parallel=False,
            progress_bars=False,
            cache_macro_construction=False,
        ):
            return compute()

    return run
