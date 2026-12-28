# pyright: strict
"""Transition probability matrices (TPMs).

A :class:`~pyphi.core.tpm.factored.FactoredTPM` holds one table per unit and is
what a :class:`~pyphi.substrate.Substrate` stores. A
:class:`~pyphi.core.tpm.joint.JointTPM` holds the same probabilities in one
dense array, for inspection and export. :class:`~pyphi.core.tpm.base.TPM` is
the interface they share. See :ref:`tpm-conventions` for the forms a TPM can be
given in.
"""

from .base import TPM as TPM
from .factored import FactoredTPM as FactoredTPM
from .joint import JointTPM as JointTPM
