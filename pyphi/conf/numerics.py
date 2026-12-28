# pyright: strict
"""Numerics layer of the PyPhi config.

Holds knobs that govern numerical comparison (precision).
Frozen dataclass — replace via :func:`dataclasses.replace` or top-level
write on the global config.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyphi.conf._helpers import read_only
from pyphi.conf._helpers import yaml_repr


@read_only
@dataclass(frozen=True)
class NumericsConfig:
    """Numerical-comparison settings."""

    precision: int = 13
    """Decimal places of agreement required when φ, Φ, and α values are
    compared through :func:`pyphi.numerics.eq` and related predicates.
    Defaults to ``13`` in IIT 4.0 and ``6`` in IIT 3.0. This setting
    affects sensitivity flags and comparisons among positive states
    and purviews. Exact IIT 4.0 partition ranking for a fixed state
    separates exact zero from every nonzero loss and applies a fixed
    storage-noise tie band,
    ``max(1e-14 * |min|, min(5e-16 * selectivity, 1e-6 * |min|))``,
    to nonzero scores, independently of this setting."""

    __repr__ = yaml_repr

    def __post_init__(self) -> None:
        # NumPy integers are accepted wherever Python ones are.
        if isinstance(self.precision, np.integer):
            object.__setattr__(self, "precision", self.precision.item())
        # Checks the value given at runtime, which may not be an ``int``.
        if not isinstance(self.precision, int) or isinstance(self.precision, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(
                f"precision must be int; got {type(self.precision).__name__}"
            )
        if self.precision < 0:
            raise ValueError(f"precision must be >= 0; got {self.precision}")
