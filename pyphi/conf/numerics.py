# pyright: strict
"""The option for how close two numbers must be to count as equal.

It is in ``pyphi.config.numerics``. See :class:`NumericsConfig`, and
:doc:`/howto/configure` for how to set it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyphi.conf._helpers import read_only
from pyphi.conf._helpers import yaml_repr


@read_only
@dataclass(frozen=True)
class NumericsConfig:
    """The option for how close two numbers must be to count as equal.

    Read or set it as ``pyphi.config.precision``.
    """

    precision: int = 13
    """The number of decimal places to which two values of φ, Φ or α must agree to
    count as equal (default ``13``). A preset sets it as well: ``iit3`` to ``6``,
    and the others to ``13``. It decides which candidates tie. A lower value treats
    larger differences as ties, which helps when rounding in a TPM hides a tie that
    should be exact. When an exact IIT 4.0 search compares the partitions of a given
    state, it decides close cases from the probabilities themselves, whatever this
    value is: two partitions tie if their values differ by no more than the rounding
    of the stored probabilities can explain. See :func:`pyphi.numerics.eq`."""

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
