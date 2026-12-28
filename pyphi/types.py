# pyright: strict
"""Names for the types that PyPhi uses in annotations."""

import numpy as np
from numpy.typing import NDArray

# =============================================================================
# Node and State Types
# =============================================================================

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

# =============================================================================
# NumPy Array Types
# =============================================================================

type TPMArray = NDArray[np.float64]
"""A transition probability matrix, as an array.

It gives the probabilities of the units' next states given their current states.
:mod:`pyphi.convert` describes its forms.
"""

type ConnectivityMatrix = NDArray[np.int_]
"""A connectivity matrix, as an array of 0s and 1s.

The entry ``cm[i, j]`` is 1 if there is a connection from unit ``i`` to unit ``j``.
"""

type Repertoire = NDArray[np.float64]
"""A probability distribution over the states of a purview, as an array.

It has one axis for each unit of the substrate. The axis of a unit outside the purview
has size 1.
"""

type StateArray = NDArray[np.int_]
"""The state of a substrate or a system, as an array instead of a tuple."""

# =============================================================================
# Phi Types
# =============================================================================

type Phi = float
"""An amount of integrated information, such as φ, φₛ or Φ."""

type SmallPhi = float
"""φ, the integrated information of a mechanism."""

type BigPhi = float
"""Φ, the structure integrated information of a cause-effect structure in IIT 4.0.

In IIT 3.0, Φ is the integrated information of a system. The integrated information of a
system in IIT 4.0 is φₛ.
"""

# =============================================================================
# Distance Measure Types
# =============================================================================

type Distance = float
"""The distance between two probability distributions or cause-effect structures."""

# =============================================================================
# Configuration Types
# =============================================================================

type Precision = int
"""The number of decimal places to which numbers are compared."""

# =============================================================================
# General Utility Types
# =============================================================================

# Note: Additional type aliases can be added here as the typing effort progresses.
# For example:
# - Partition types (once pyphi/partition.py is typed)
# - Cut types (once pyphi/models/cuts.py is fully typed)
# - Cache types (once pyphi/cache is typed)
