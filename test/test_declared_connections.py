"""The connectivity matrix saves work and changes no result."""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.conf import presets


def random_sparse(seed):
    """Three noisy units with one or two inputs each."""
    rng = np.random.default_rng(seed)
    parents = [
        tuple(sorted(rng.choice(3, size=size, replace=False).tolist()))
        for size in rng.integers(1, 3, size=3)
    ]
    on = [rng.random((2,) * len(p)) for p in parents]
    return Substrate.from_factors([np.stack([1 - p, p], -1) for p in on], parents)


def structure(system, **options):
    """φₛ, Φ, and the φ of each distinction by its mechanism and purviews."""
    ces = system.ces(**options)
    phi_d = {
        (d.mechanism, d.cause.purview, d.effect.purview): d.phi for d in ces.distinctions
    }
    return {"phi_s": ces.sia.phi, "big_phi": ces.big_phi, **phi_d}


@pytest.mark.parametrize("preset", ["iit4_2023", "iit4_2026"])
def test_connections_can_be_declared_beyond_the_inputs_of_each_table(preset):
    substrate = random_sparse(1)
    tpm = substrate.factored_tpm
    extra = Substrate.from_factors(
        [tpm.compact_factor(i) for i in range(3)],
        [tpm.parents(i) for i in range(3)],
        cm=np.ones((3, 3)),
    )
    with config.override(**getattr(presets, preset)):
        expected = structure(System(substrate, (0, 0, 0)))
        assert structure(System(extra, (0, 0, 0))) == pytest.approx(expected)
