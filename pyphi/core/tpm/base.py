# pyright: strict
"""The interface that PyPhi's transition probability matrix (TPM) classes share."""

from __future__ import annotations

from typing import Protocol
from typing import runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ._unit_ops import FixedStates


@runtime_checkable
class TPM(Protocol):
    """The interface of a PyPhi transition probability matrix (TPM).

    :class:`~pyphi.core.tpm.factored.FactoredTPM`, with one table per unit, and
    :class:`~pyphi.core.tpm.joint.JointTPM`, with one dense array, both provide it.
    ``isinstance(x, TPM)`` is true of any object that has these members.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of states of each unit, followed by the sizes of any other axes."""
        ...

    @property
    def n_units(self) -> int:
        """The number of units."""
        ...

    @property
    def alphabet_sizes(self) -> tuple[int, ...]:
        """The number of states of each unit, in unit order."""
        ...

    def condition(self, fixed: FixedStates) -> TPM:
        """Return the TPM with some units held in given current states.

        Parameters
        ----------
        fixed : mapping of int or str to int
            The units to hold, as indices or labels, each with the index of the
            state it is held in.

        Returns
        -------
        TPM
            A TPM over the same units.
        """
        ...

    def to_array(self) -> NDArray[np.float64]:
        """Return the next-state distributions of all units as one array.

        Returns
        -------
        numpy.ndarray
            An array of shape ``(*alphabet_sizes, n_units, max(alphabet_sizes))``.
            Entry ``[*s, i, v]`` is the probability that unit ``i`` is in state
            ``v`` next when the current state is ``s``.
        """
        ...
