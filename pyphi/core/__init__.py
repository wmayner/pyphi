# pyright: strict
"""The lower-level objects and functions that PyPhi's main classes are built on.

Most analyses need only :class:`pyphi.Substrate <pyphi.substrate.Substrate>`
and :class:`pyphi.System <pyphi.system.System>`. Underneath them are

- :mod:`pyphi.core.tpm`, the transition probability matrix classes;
- :mod:`pyphi.core.repertoire_algebra`, the functions that compute
  repertoires;
- :class:`~pyphi.core.unit.Unit`, the description of one unit of a substrate.
"""

from .unit import Unit as Unit
