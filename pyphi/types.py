# pyright: strict
"""Names for the types that PyPhi uses in annotations."""

import numpy as np
from numpy.typing import NDArray

type UnitIndex = int
"""The index of a unit in its substrate, starting from 0."""

type UnitIndices = tuple[UnitIndex, ...]
"""The indices of a set of units."""

type State = tuple[int, ...]
"""The state of a substrate or a system, with one integer for each unit.

Each entry says which of its states the unit is in: 0 or 1 for a binary unit, and 0 to
k − 1 for a unit with k states.
"""

type Mechanism = tuple[UnitIndex, ...]
"""The indices of the units of a mechanism, which can specify a cause and an effect."""

type Purview = tuple[UnitIndex, ...]
"""The indices of the units of a purview, over which a repertoire is defined."""

type ConnectivityMatrix = NDArray[np.int_]
"""A connectivity matrix, as an array of 0s and 1s.

The entry ``cm[i, j]`` is 1 if there is a connection from unit ``i`` to unit ``j``.
"""

type Repertoire = NDArray[np.float64]
"""A probability distribution over the states of a purview, as an array.

It has one axis for each unit of the substrate. The axis of a unit outside the purview
has size 1.
"""
